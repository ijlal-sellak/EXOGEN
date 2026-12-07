"""Retrieve and process public TESS light curves from MAST."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest, sha256
import logging
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from astropy.config.paths import set_temp_cache
from astropy.io import fits
from astroquery.exceptions import RemoteServiceError, ResolverError, TimeoutError as MastTimeout
from astroquery.mast import Observations, Tesscut
import numpy as np
from requests.exceptions import RequestException

from exogen.config import Settings
from exogen.logging import configure_logging

from .models import ObservationMetadata, PreprocessingConfig, RawLightCurve
from .preprocessing import preprocess

logger = logging.getLogger("exogen.astronomy.data_loader")
NETWORK_ERRORS = (RequestException, RemoteServiceError, MastTimeout, TimeoutError)


class AcquisitionError(RuntimeError):
    """An observation could not be retrieved or validated."""


class MastUnavailable(AcquisitionError):
    """MAST did not complete an observation query."""


class SectorUnavailable(AcquisitionError):
    """No supported product was found for the requested sector."""


@dataclass(frozen=True)
class TessProduct:
    sector: int
    tic_id: int
    author: str
    cadence_seconds: float
    filename: str
    uri: str


@dataclass(frozen=True)
class TessAvailability:
    tic_id: int | None
    sectors: tuple[int, ...]
    products: tuple[TessProduct, ...]


def _light_curves(target: str, cache_dir: Path, *, compatible_only: bool):
    target = target.strip()
    if not target:
        raise ValueError("Target must be a star name or TIC ID.")
    if re.fullmatch(r"(?:TIC\s*)?\d+", target, flags=re.IGNORECASE):
        tic = int(re.sub(r"\D", "", target))
        if tic <= 0:
            raise ValueError("TIC ID must be positive.")
        target = f"TIC {tic}"

    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        with set_temp_cache(cache_dir):
            from lightkurve import search_lightcurve

            authors = {"author": ("SPOC", "TESS-SPOC")} if compatible_only else {}
            result = search_lightcurve(target, mission="TESS", **authors)
    except ResolverError as exc:
        raise AcquisitionError(f"MAST could not resolve target {target!r}: {exc}") from exc
    except NETWORK_ERRORS as exc:
        raise MastUnavailable(f"MAST search failed for {target!r}: {exc}") from exc
    return result


def _compatible_products(rows) -> list[TessProduct]:
    products = []
    for row in rows:
        if (str(row["author"]) not in ("SPOC", "TESS-SPOC")
                or not str(row["target_name"]).isdecimal()
                or not re.fullmatch(r"[a-zA-Z0-9_.-]+\.fits", str(row["productFilename"]))
                or not str(row["dataURI"]).startswith(("mast:TESS/", "mast:HLSP/"))):
            continue
        products.append(TessProduct(int(row["sequence_number"]), int(row["target_name"]), str(row["author"]),
                                    float(row["exptime"]), str(row["productFilename"]), str(row["dataURI"])))
    if len({product.tic_id for product in products}) > 1:
        raise AcquisitionError("Search matched multiple TIC IDs. Specify the intended TIC ID.")
    return sorted(set(products), key=lambda p: (
        p.author != "SPOC", p.cadence_seconds != 120, p.sector, p.cadence_seconds, p.filename
    ))


def search_tess(target: str, cache_dir: Path) -> list[TessProduct]:
    """List SPOC and TESS-SPOC light-curve products for a target."""
    result = _light_curves(target, cache_dir, compatible_only=True)
    match = re.fullmatch(r"(?:TIC\s*)?(\d+)", target.strip(), re.IGNORECASE)
    rows = (row for row in result.table if match is None or str(row["target_name"]) == str(int(match[1]))) if len(result) else ()
    products = _compatible_products(rows)
    if not products:
        raise AcquisitionError(f"No SPOC or TESS-SPOC products found for {target!r}.")
    return products


def discover_tess(target: str, cache_dir: Path, coordinates, tic_id: int | None = None) -> TessAvailability:
    """Distinguish TESS coverage from products the acquisition pipeline accepts."""
    result = _light_curves(f"TIC {tic_id}" if tic_id else target, cache_dir, compatible_only=False)
    rows = [row for row in result.table if tic_id is None or str(row["target_name"]) == str(tic_id)] if len(result) else []
    products = _compatible_products(rows)
    if products:
        tic_id = products[0].tic_id
        rows = [row for row in rows if str(row["target_name"]) == str(tic_id)]
    elif tic_id is None:
        identifiers = {int(str(row["target_name"])) for row in rows if str(row["target_name"]).isdecimal()}
        if len(identifiers) == 1:
            tic_id = identifiers.pop()
    sectors = {int(row["sequence_number"]) for row in rows if str(row["sequence_number"]).isdecimal()}
    if not sectors:
        try:
            with set_temp_cache(cache_dir):
                coverage = Tesscut.get_sectors(coordinates=coordinates)
        except NETWORK_ERRORS as exc:
            raise MastUnavailable(f"MAST TESSCut coverage lookup failed for {target!r}: {exc}") from exc
        sectors = {int(row["sector"]) for row in coverage}
    return TessAvailability(tic_id, tuple(sorted(sectors)), tuple(products))


def _read_fits(path: Path, product: TessProduct, target: str) -> RawLightCurve:
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    with fits.open(path, memmap=False) as hdus:
        primary, table = hdus[0].header, hdus["LIGHTCURVE"]
        header, data = table.header, table.data
        if str(primary["TELESCOP"]).upper() != "TESS":
            raise ValueError("FITS product is not from TESS.")
        if int(primary["TICID"]) != product.tic_id or int(primary["SECTOR"]) != product.sector:
            raise ValueError("FITS target or sector does not match the MAST product.")
        if str(header["TIMEUNIT"]).strip().lower() != "d":
            raise ValueError("Unsupported FITS TIMEUNIT.")
        if str(header.get("TIMEREF", "SOLARSYSTEM")).strip().upper() != "SOLARSYSTEM":
            raise ValueError("Unsupported FITS TIMEREF.")
        if float(header.get("TIMEZERO", 0)) != 0:
            raise ValueError("Unsupported nonzero FITS TIMEZERO.")
        flux_column = next(
            (name for name in ("PDCSAP_FLUX", "SAP_FLUX")
             if name in table.columns.names and f"{name}_ERR" in table.columns.names
             and np.any(np.isfinite(data[name]) & np.isfinite(data[f"{name}_ERR"])
                        & (data[f"{name}_ERR"] > 0))),
            None,
        )
        if flux_column is None:
            raise ValueError("FITS product has no usable PDCSAP or SAP flux and uncertainty pair.")
        flux_unit = table.columns[flux_column].unit
        if not flux_unit or table.columns[f"{flux_column}_ERR"].unit != flux_unit:
            raise ValueError("FITS flux and uncertainty units must be present and match.")
        quality = data["QUALITY"]
        if quality.dtype.kind not in "iu" or np.any(quality < 0) or np.any(quality > 2**32 - 1):
            raise ValueError("Invalid TESS quality flags.")
        metadata = ObservationMetadata(
            target=target, tic_id=product.tic_id, sector=product.sector, author=product.author,
            product_uri=product.uri, filename=product.filename, sha256=digest,
            pipeline_version=primary.get("PROCVER"), cadence_seconds=product.cadence_seconds,
            flux_column=flux_column, flux_unit=flux_unit,
            time_scale=str(header["TIMESYS"]).strip().lower(),
            bjd_reference_integer=int(header["BJDREFI"]),
            bjd_reference_fraction=float(header["BJDREFF"]),
        )
        return RawLightCurve(metadata, np.array(data["TIME"], dtype=np.float64),
                             np.array(data[flux_column], dtype=np.float64),
                             np.array(data[f"{flux_column}_ERR"], dtype=np.float64),
                             np.array(quality, dtype=np.uint32))


def download_tess(product: TessProduct, target: str, cache_dir: Path) -> RawLightCurve:
    """Read a complete cached FITS file or atomically cache a validated download."""
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+\.fits", product.filename):
        raise AcquisitionError("Unexpected MAST FITS filename.")
    if not product.uri.startswith(("mast:TESS/", "mast:HLSP/")):
        raise AcquisitionError("Unexpected MAST product URI.")
    directory = cache_dir.resolve() / sha256(product.uri.encode()).hexdigest()
    if os.name == "nt" and len(str(directory / product.filename)) >= 240:
        absolute = str(directory)
        if not absolute.startswith("\\\\?\\"):
            prefix = "\\\\?\\UNC\\" if absolute.startswith("\\\\") else "\\\\?\\"
            directory = Path(prefix + absolute.removeprefix("\\\\"))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / product.filename

    def read(source: Path) -> RawLightCurve:
        try:
            return _read_fits(source, product, target)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            raise AcquisitionError(f"Invalid FITS product {product.filename}: {exc}") from exc

    if path.is_file():
        logger.info("event=cache_hit product=%s", product.filename)
        try:
            return read(path)
        except AcquisitionError:
            logger.warning("event=invalid_cache product=%s", product.filename)

    with NamedTemporaryFile(dir=directory, suffix=".fits", delete=False) as staging:
        pending = Path(staging.name)
    try:
        try:
            status, message, _ = Observations.download_file(
                product.uri, local_path=pending, cache=False, force_on_prem=True, verbose=False,
            )
        except NETWORK_ERRORS as exc:
            raise MastUnavailable(f"MAST download failed for {product.filename}: {exc}") from exc
        if status != "COMPLETE":
            raise AcquisitionError(f"MAST download failed for {product.filename}: {message or status}")
        raw = read(pending)
        pending.replace(path)
        return raw
    finally:
        pending.unlink(missing_ok=True)


def acquire_tess(
    target: str, cache_dir: Path, sector: int | None = None,
) -> tuple[RawLightCurve, list[int]]:
    if sector is not None and sector <= 0:
        raise ValueError("Sector must be positive.")
    products = search_tess(target, cache_dir)
    sectors = sorted({product.sector for product in products})
    logger.info("event=search_complete target=%r sectors=%s", target, sectors)
    product = next((item for item in products if sector in (None, item.sector)), None)
    if product is None:
        raise SectorUnavailable(f"Sector {sector} is unavailable. Available sectors: {sectors}.")
    logger.info("event=product_selected sector=%s author=%s uri=%s",
                product.sector, product.author, product.uri)
    return download_tess(product, target.strip(), cache_dir / "fits"), sectors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, help="Star name or TIC ID")
    parser.add_argument("--sector", type=int, help="TESS sector to use")
    parser.add_argument("--list-sectors", action="store_true", help="List sectors and exit")
    parser.add_argument("--quality-bitmask", type=lambda value: int(value, 0))
    parser.add_argument("--no-detrend", action="store_true")
    args = parser.parse_args()

    try:
        settings = Settings()
        configure_logging(settings)
        workspace = Path.cwd().resolve()
        data, reports = settings.data_dir.resolve(), settings.reports_dir.resolve()
        if not all(path.is_relative_to(workspace) for path in (data, reports)):
            raise ValueError("Data and report paths must be inside the workspace.")
        cache = data / "cache"
        if args.list_sectors:
            print("Available sectors:", sorted({p.sector for p in search_tess(args.target, cache)}))
            return 0

        from lightkurve.utils import TessQualityFlags
        from .outputs import write_experiment

        config = PreprocessingConfig(
            quality_bitmask=(TessQualityFlags.DEFAULT_BITMASK if args.quality_bitmask is None
                             else args.quality_bitmask),
            trend_window_days=None if args.no_detrend else 1.0,
        )
        raw, sectors = acquire_tess(args.target, cache, args.sector)
        processed = preprocess(raw, config)
        csv_path, json_path = write_experiment(
            raw, processed, data / "processed", reports, sectors,
        )
        quality = processed.report
        print(f"{raw.metadata.target} (TIC {raw.metadata.tic_id}) | TESS sector {raw.metadata.sector}"
              f" | {raw.metadata.author} | {raw.metadata.flux_column}")
        print(f"{quality.valid_count}/{quality.raw_count} rows retained"
              f" ({quality.retention_percent:.2f}%), {quality.duration_days:.3f} days")
        print(f"CSV: {csv_path}\nQuality report: {json_path}\nFigures: {reports / 'figures'}")
        return 0
    except (AcquisitionError, OSError, ValueError) as exc:
        logger.error("event=pipeline_failed error=%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


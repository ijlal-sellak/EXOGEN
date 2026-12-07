"""Dashboard preflight backed by the EXOGEN acquisition product contract."""

from functools import lru_cache
from pathlib import Path
from time import monotonic
from typing import Literal

from astropy.coordinates import SkyCoord
from astropy.coordinates.name_resolve import NameResolveError
from pydantic import BaseModel
from requests import RequestException

from exogen.astronomy.data_loader import AcquisitionError, MastUnavailable, discover_tess

from .targets import Target, resolve_target

AvailabilityStatus = Literal["available", "no_tess_observations", "no_compatible_product"]


class ObservationProduct(BaseModel):
    sector: int
    author: str
    cadence_seconds: float
    filename: str


class ObservationAvailability(BaseModel):
    target: Target
    status: AvailabilityStatus
    sectors: list[int]
    compatible_sectors: list[int]
    products: list[ObservationProduct]
    automatic_sector: int | None


class ObservationIssue(Exception):
    def __init__(self, code: str, message: str, status_code: int):
        super().__init__(message)
        self.code, self.status_code = code, status_code


@lru_cache(maxsize=128)
def _lookup(name: str, cache: Path, window: int) -> ObservationAvailability:
    # The time bucket bounds reuse across target preview and job submission.
    try:
        target = resolve_target(name)
    except (LookupError, NameResolveError) as exc:
        raise ObservationIssue("target_not_found", "Astronomical target not found.", 404) from exc
    except (RequestException, OSError, RuntimeError, ValueError) as exc:
        raise ObservationIssue("target_service_unavailable", "The target resolution service is unavailable.", 503) from exc
    try:
        result = discover_tess(target.name, cache, SkyCoord(target.ra, target.dec, unit="deg"), target.tic)
    except MastUnavailable as exc:
        raise ObservationIssue("mast_network_failure", "MAST observation discovery failed. Retry the lookup.", 503) from exc
    except AcquisitionError as exc:
        raise ObservationIssue("target_ambiguous", "MAST did not identify one target. Try an exact TIC identifier.", 409) from exc
    products = [ObservationProduct(sector=p.sector, author=p.author, cadence_seconds=p.cadence_seconds,
                                   filename=p.filename) for p in result.products]
    status: AvailabilityStatus = ("available" if products else "no_compatible_product" if result.sectors
                                  else "no_tess_observations")
    return ObservationAvailability(
        target=target.model_copy(update={"tic": result.tic_id}), status=status, sectors=list(result.sectors),
        compatible_sectors=sorted({p.sector for p in products}), products=products,
        automatic_sector=products[0].sector if products else None,
    )


def observations(name: str, cache: Path) -> ObservationAvailability:
    return _lookup(name, cache, int(monotonic() // 120))


def require_compatible(result: ObservationAvailability, sector: int | None) -> None:
    if result.status == "no_tess_observations":
        raise ObservationIssue("no_tess_observations", "MAST reported no TESS observations for this target.", 409)
    if sector is not None and sector not in result.sectors:
        raise ObservationIssue("requested_sector_unavailable", f"TESS sector {sector} is unavailable for this target.", 409)
    if not result.products or (sector is not None and sector not in result.compatible_sectors):
        scope = f"in TESS sector {sector}" if sector is not None else "for this target"
        raise ObservationIssue("no_compatible_product", f"No compatible SPOC or TESS-SPOC light curve {scope}.", 409)

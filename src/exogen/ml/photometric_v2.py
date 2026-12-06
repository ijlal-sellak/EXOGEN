"""Checkpointed, single-sector TESS photometry pilot for Phase 6 V2."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from lightkurve.utils import TessQualityFlags
import numpy as np
import pandas as pd
import requests

from exogen.astronomy.data_loader import AcquisitionError, TessProduct, download_tess, search_tess
from exogen.astronomy.detection_models import Candidate, DetectionSeries, SearchConfig
from exogen.astronomy.models import PreprocessingConfig
from exogen.astronomy.preprocessing import preprocess
from exogen.astronomy.transit_detection import detect_transits
from exogen.verification.models import TrialData, VerificationConfig
from exogen.verification.pipeline import verify

from .benchmark import EB_TIC, UNRESOLVED_TIC
from .dataset import LABELS, TAP, WASP18_TIC, workspace_path

VERSION = "exogen-tess-bls-v2-pilot-1"
RESERVED = {WASP18_TIC, EB_TIC, UNRESOLVED_TIC}
QUERY = ("select tid,toi,tfopwg_disp,pl_orbper,pl_tranmid,pl_tranmiderr1,pl_tranmiderr2,"
         "pl_orbpererr1,pl_orbpererr2,rowupdate from toi order by tid,toi,rowupdate")
PREPROCESS = PreprocessingConfig(quality_bitmask=TessQualityFlags.DEFAULT_BITMASK)
SEARCH = SearchConfig(bootstrap_iterations=0)
VERIFY = VerificationConfig()
FEATURES = (
    "period_days", "depth_ppm", "duration_hours", "duty_cycle", "depth_snr",
    "observed_events", "odd_even_depth_difference_ppm", "secondary_formal_snr",
    "relative_depth_mad", "duration_beta", "variability_semiamplitude",
    "harmonic_power_ratio", "robustness_stable_fraction",
)


def atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(content)
        except OSError:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save(path: Path, value: dict) -> None:
    atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def catalog(cache: Path) -> tuple[pd.DataFrame, str]:
    path = cache / "toi_ephemerides.csv"
    if not path.exists():
        response = requests.get(TAP, params={"query": QUERY, "format": "csv"}, timeout=(10, 50))
        response.raise_for_status()
        atomic_bytes(path, response.content)
    frame = pd.read_csv(path, dtype={"toi": str})
    required = QUERY.split(" from ")[0].removeprefix("select ").split(",")
    if frame.empty or not set(required).issubset(frame.columns):
        raise ValueError("Invalid NASA ephemeris snapshot.")
    return frame.drop_duplicates(), sha256(path.read_bytes()).hexdigest()


def select_hosts(frame: pd.DataFrame, limit: int, seed: int, exclude: set[int]) -> list[dict]:
    clean = frame.loc[~frame["tid"].isin(exclude) & ~frame["toi"].duplicated(keep=False)]
    # One planned TOI per TIC. Exclude mixed-label hosts from sampling, but keep
    # all candidates on sampled hosts for the post-search identity check.
    eligible = clean.loc[clean["tfopwg_disp"].isin(LABELS)].copy()
    eligible["label"] = eligible["tfopwg_disp"].map(LABELS)
    pure = eligible.groupby("tid")["label"].transform("nunique").eq(1)
    eligible = eligible.loc[pure & (eligible["pl_orbper"] >= SEARCH.min_period_days)
                            & (eligible["pl_orbper"] <= 10)
                            & (eligible["pl_tranmid"] > 2400000)]
    eligible = eligible.sort_values(["tid", "toi"]).drop_duplicates("tid")
    rng = np.random.default_rng(seed)
    queues = [list(rng.permutation(eligible.loc[eligible["label"].eq(label)].index))
              for label in (0, 1)]
    plan = []
    while len(plan) < limit and any(queues):
        for queue in queues:
            if queue and len(plan) < limit:
                row = eligible.loc[queue.pop()]
                plan.append({"tid": int(row["tid"]), "toi": row["toi"], "label": int(row["label"]),
                             "disposition": row["tfopwg_disp"]})
    return plan


def match_signal(candidate: Candidate, rows: pd.DataFrame, midpoint: float, span: float) -> dict:
    """Check direct-period identity and phase at the observing midpoint in BJD TDB."""
    matches, uncertain, comparisons = [], [], []
    width = candidate.duration_hours / 24
    for row in rows.itertuples(index=False):
        p, epoch = row.pl_orbper, row.pl_tranmid
        if not np.isfinite(p) or p <= 0:
            uncertain.append(row.toi)
            continue
        delta = abs(p - candidate.period_days)
        # Require both a fractional-period bound and less than half a transit
        # of differential phase drift across the observation.
        if delta > min(.005 * p, .5 * width * p / span):
            continue
        errors = (row.pl_orbpererr1, row.pl_orbpererr2, row.pl_tranmiderr1, row.pl_tranmiderr2)
        if not np.isfinite(epoch) or epoch < 2400000 or not np.isfinite(errors).all() or not any(errors):
            uncertain.append(row.toi)
            continue
        n = round((midpoint - epoch) / p)
        expected = epoch + n * p
        observed = candidate.epoch_bjd_tdb + round(
            (expected - candidate.epoch_bjd_tdb) / candidate.period_days
        ) * candidate.period_days
        uncertainty = 3 * np.hypot(max(abs(errors[2]), abs(errors[3])),
                                  abs(n) * max(abs(errors[0]), abs(errors[1])))
        residual = abs(observed - expected)
        comparisons.append({"toi": row.toi, "period_difference_days": delta,
                            "epoch_residual_days": residual, "propagated_3sigma_days": float(uncertainty)})
        if uncertainty > .5 * width:
            uncertain.append(row.toi)
        elif residual <= .5 * width + uncertainty:
            matches.append(row.toi)
    status = "ambiguous" if len(matches) > 1 or uncertain else "matched" if matches else "unmatched"
    return {"status": status, "matches": matches, "uncertain": uncertain, "comparisons": comparisons}


def extract_features(candidate: Candidate, alternatives: tuple[Candidate, ...], investigations) -> dict:
    measurements = {r.identifier: r.measurements for r in investigations
                    if r.status not in ("error", "insufficient_data")}
    parity = next(iter(measurements.get("odd_even", {}).get("trials", [])), {})
    even, odd = parity.get("even_depth"), parity.get("odd_depth")
    secondary = measurements.get("secondary_eclipse", {}).get("strongest") or {}
    consistency = measurements.get("transit_consistency", {})
    median, mad = consistency.get("median_depth"), consistency.get("depth_mad")
    robust = measurements.get("robustness", {})
    tested = robust.get("tested_variants")
    harmonic_powers = [c.bls_power for c in alternatives if c.harmonic_of_best]
    values = (
        candidate.period_days, candidate.depth_ppm, candidate.duration_hours,
        candidate.duration_hours / (24 * candidate.period_days),
        candidate.depth_snr, candidate.observed_events,
        None if even is None or odd is None else abs(even - odd) * 1e6,
        secondary.get("formal_snr"), None if not median or mad is None else mad / median,
        measurements.get("noise_analysis", {}).get("duration_beta"),
        measurements.get("stellar_variability", {}).get("sinusoidal_semiamplitude"),
        max(harmonic_powers, default=0) / candidate.bls_power if alternatives and candidate.bls_power > 0 else None,
        robust["stable_variants"] / tested if tested else None,
    )
    return {name: float(value) if value is not None and np.isfinite(value) else None
            for name, value in zip(FEATURES, values, strict=True)}


def blind_extract(tic: int, directory: Path, cache: Path) -> dict:
    target = f"TIC {tic}"
    path = directory / "product.json"
    if not path.exists():
        products = search_tess(target, cache)
        product = products[0]
        if product.tic_id != tic:
            raise AcquisitionError("MAST returned a different TIC.")
        save(path, asdict(product))
    raw = download_tess(TessProduct(**load(path)), target, cache / "fits")
    save(directory / "download.json", {"metadata": raw.metadata.model_dump(mode="json")})
    processed_path = directory / "processed.npz"
    quality_path = directory / "quality.json"
    if not processed_path.exists() or not quality_path.exists() or load(quality_path)["sha256"] != raw.metadata.sha256:
        processed = preprocess(raw, PREPROCESS)
        buffer = BytesIO()
        np.savez_compressed(buffer, time=processed.time, flux=processed.detrended_flux,
                            error=processed.flux_error, normalized=processed.normalized_flux,
                            normalized_error=processed.normalized_flux_error)
        atomic_bytes(processed_path, buffer.getvalue())
        save(quality_path, {"sha256": raw.metadata.sha256, "quality": processed.report.model_dump(mode="json")})
    with np.load(processed_path) as columns:
        series = DetectionSeries(raw.metadata, columns["time"], columns["flux"], columns["error"])
        normalized = DetectionSeries(raw.metadata, columns["time"], columns["normalized"],
                                     columns["normalized_error"])
    detection = detect_transits(series, SEARCH)
    buffer = BytesIO()
    np.savez_compressed(buffer, periods_days=detection.periods, power=detection.power)
    atomic_bytes(directory / "periodogram.npz", buffer.getvalue())
    best = detection.best
    alternatives = tuple(c for c in detection.candidates if c != best)
    features = None
    if best:
        evidence = verify(TrialData(series, normalized, PREPROCESS.gap_cadences), best, alternatives, VERIFY)
        features = extract_features(best, alternatives, evidence.investigations)
        save(directory / "diagnostics.json", {"measurements": {
            r.identifier: r.measurements for r in evidence.investigations}})
    reference = raw.metadata.bjd_reference_integer + raw.metadata.bjd_reference_fraction
    return {"metadata": raw.metadata.model_dump(mode="json"),
            "midpoint_bjd_tdb": float(reference + (series.time[0] + series.time[-1]) / 2),
            "span_days": float(series.time[-1] - series.time[0]),
            "best": best.model_dump(mode="json") if best else None,
            "candidates": [c.model_dump(mode="json") for c in detection.candidates],
            "features": features}


def summarize(plan: list[dict], records: list[dict], downloaded: int, contract: dict) -> dict:
    planned = {r["tid"]: r for r in plan}
    # Normalize checkpoints written before planned and verified labels were split.
    records = [{**{k: v for k, v in r.items() if k not in ("label", "disposition")},
                "planned_disposition": planned[r["tid"]]["disposition"],
                **({"label": planned[r["tid"]]["label"]} if r["status"] == "matched" else {})}
               for r in records]
    matched = [r for r in records if r["status"] == "matched"]
    return {"contract": contract, "planned": len(plan), "attempted": len(records),
            "downloaded": downloaded,
            "processed": sum(r["status"] not in ("acquisition_error", "processing_error") for r in records),
            "outcomes": dict(Counter(r["status"] for r in records)),
            "outcomes_by_planned_class": {
                str(label): dict(Counter(r["status"] for r in records if planned[r["tid"]]["label"] == label))
                for label in (0, 1)},
            "planned_classes": dict(Counter(str(r["label"]) for r in plan)),
            "matched_classes": dict(Counter(str(r["label"]) for r in matched)),
            "missing_features": {f: sum(r["features"][f] is None for r in matched) for f in FEATURES},
            "features": list(FEATURES), "records": records}


def run(limit: int, max_attempts: int, seed: int, retry_errors: bool, exclude: set[int]) -> dict:
    cache = workspace_path(Path("data/cache/ml_v2"))
    report = workspace_path(Path("reports/ml_v2/pilot.json"))
    frame, digest = catalog(cache)
    contract = {"version": VERSION, "catalog_sha256": digest, "catalog_query": QUERY,
                "seed": seed, "excluded_tics": sorted(exclude | RESERVED),
                "preprocess": PREPROCESS.model_dump(mode="json"), "search": SEARCH.model_dump(mode="json"),
                "verification": VERIFY.model_dump(mode="json")}
    root = cache / sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:12]
    plan = select_hosts(frame, limit, seed, exclude | RESERVED)
    save(root / "plan.json", {"contract": contract, "targets": plan})
    records = {}
    attempted = 0
    for item in plan:
        directory = root / str(item["tid"])
        checkpoint = directory / "outcome.json"
        prior = load(checkpoint) if checkpoint.exists() else None
        if prior:
            records[item["tid"]] = prior
        if prior and (not retry_errors or prior["status"] not in ("acquisition_error", "processing_error")):
            continue
        if attempted >= max_attempts:
            continue
        attempted += 1
        blind_path = directory / "blind.json"
        record = {"tid": item["tid"], "toi": item["toi"], "planned_disposition": item["disposition"]}
        try:
            blind = load(blind_path) if blind_path.exists() else blind_extract(item["tid"], directory, cache)
            if not blind_path.exists():
                save(blind_path, blind)
            if blind["best"] is None:
                record.update(status="no_screened_signal")
            else:
                result = match_signal(Candidate.model_validate(blind["best"]),
                                      frame.loc[frame["tid"].eq(item["tid"])],
                                      blind["midpoint_bjd_tdb"], blind["span_days"])
                record.update(result)
                if result["status"] == "matched":
                    if result["matches"] != [item["toi"]]:
                        record["status"] = "different_candidate"
                    else:
                        record["features"] = blind["features"]
                        record["label"] = item["label"]
        except AcquisitionError as exc:
            record.update(status="acquisition_error", error=str(exc))
        except (ValueError, ArithmeticError, OSError, np.linalg.LinAlgError) as exc:
            record.update(status="processing_error", error=str(exc))
        save(checkpoint, record)
        records[item["tid"]] = record
        print(item["tid"], record["status"], flush=True)
    downloaded = sum((root / str(item["tid"]) / "quality.json").exists() or
                     (root / str(item["tid"]) / "download.json").exists() for item in plan)
    summary = summarize(plan, list(records.values()), downloaded, contract)
    save(report, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--max-attempts", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--exclude-tic", type=int, action="append", default=[])
    args = parser.parse_args()
    if args.limit < 1 or args.max_attempts < 0:
        parser.error("limit must be positive and max-attempts nonnegative")
    result = run(args.limit, args.max_attempts, args.seed, args.retry_errors, set(args.exclude_tic))
    print({key: result[key] for key in ("planned", "attempted", "downloaded", "processed", "outcomes")})

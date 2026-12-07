"""Production adapters. The worker exchanges artifacts and small JSON payloads."""

from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from exogen.agents.schemas import ResearchState, ToolResult
from exogen.astronomy.data_loader import acquire_tess, download_tess, search_tess
from exogen.astronomy.detection_models import DetectionSeries, SearchConfig, load_detection_series
from exogen.astronomy.detection_validation import Benchmark, compare_reference
from exogen.astronomy.models import ObservationMetadata, PreprocessingConfig, RawLightCurve
from exogen.astronomy.outputs import write_experiment
from exogen.astronomy.preprocessing import preprocess
from exogen.astronomy.transit_detection import detect_transits
from exogen.config import Settings
from exogen.verification.evidence import evaluate
from exogen.verification.models import Investigation, TrialData, VerificationConfig
from exogen.verification.pipeline import load_inputs
from exogen.verification.registry import TOOLS as VERIFICATION_TOOLS


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(path: Path, value: dict) -> str:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return str(path)


def read(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _product_set(raw: RawLightCurve, sectors: list[int], directory: Path) -> dict[str, str]:
    from lightkurve.utils import TessQualityFlags

    config = PreprocessingConfig(quality_bitmask=TessQualityFlags.DEFAULT_BITMASK)
    processed = preprocess(raw, config)
    csv_path, report = write_experiment(raw, processed, directory / "processed", directory, sectors)
    return {"csv": str(csv_path), "quality": str(report)}


def _trial(references: dict[str, str]) -> TrialData:
    csv, quality = Path(references["csv"]), Path(references["quality"])
    series = load_detection_series(csv, quality)
    table = np.genfromtxt(csv, names=True, delimiter=",", ndmin=1)
    norm = None
    if {"normalized_flux", "flux_error"}.issubset(table.dtype.names or ()):
        norm = DetectionSeries(series.metadata, series.time, table["normalized_flux"], table["flux_error"])
    gap = read(str(quality))["quality"]["config"]["gap_cadences"]
    return TrialData(series, norm, gap)


def _stored(state: ResearchState, name: str) -> Investigation | None:
    path = state.verification_results.get(name)
    return Investigation.model_validate(read(path)) if path else None


def _detection(state: ResearchState, artifacts: dict[str, str], directory: Path) -> ToolResult:
    products = {}
    if "source_detection" in state.initial_files and directory.name != "independent":
        _, candidate, alternatives, source = load_inputs(
            Path(artifacts["csv"]), Path(artifacts["quality"]),
            Path(state.initial_files["source_detection"]), state.target,
        )
        # Deliberate allowlist. The archive comparison is copied only after freezing.
        uncertainty = {k: source.get("uncertainty", {}).get(k) for k in
                       ("status", "successful", "interval_68_days", "interval_95_days")}
    else:
        series = load_detection_series(Path(artifacts["csv"]), Path(artifacts["quality"]))
        result = detect_transits(series, SearchConfig())
        periodogram = directory / "bls_periodogram.npz"
        np.savez_compressed(periodogram, periods_days=result.periods, power=result.power)
        products["bls_periodogram"] = str(periodogram)
        candidate = result.best
        alternatives = tuple(c for c in result.candidates if c != candidate)
        uncertainty = result.uncertainty.model_dump(mode="json", exclude={"samples_days"})
    allowed = {"best": candidate.model_dump(mode="json") if candidate else None,
               "alternatives": [item.model_dump(mode="json") for item in alternatives],
               "uncertainty": uncertainty}
    return ToolResult(
        candidate=candidate, alternatives=list(alternatives), measurements={
            "period_days": candidate.period_days if candidate else None,
            "depth_ppm": candidate.depth_ppm if candidate else None,
            "duration_hours": candidate.duration_hours if candidate else None,
            "observed_events": candidate.observed_events if candidate else None,
            "predicted_events": candidate.predicted_events if candidate else None,
            "formal_depth_snr": candidate.depth_snr if candidate else None,
            "period_interval_95_days": uncertainty.get("interval_95_days"),
        },
        units={"period_days": "days", "depth_ppm": "ppm", "duration_hours": "hours",
               "period_interval_95_days": "days"},
        uncertainty="Bootstrapped period interval conditional on the selected peak, when available.",
        artifacts={**products, "blind_detection": save(directory / "blind_detection.json", allowed)},
        interpretation="A screened periodic dip was found." if candidate else "No candidate passed screening.",
    )


def _compact(investigation: Investigation) -> tuple[dict, dict]:
    m = investigation.measurements
    if investigation.identifier == "odd_even":
        rows = m.get("trials", [])
        fields = ("period_days", "even_depth", "odd_depth", "even_error", "odd_error",
                  "significance", "alternating", "both_groups_dip")
        return {"trials": [{k: row.get(k) for k in fields} for row in rows[:4]]}, {
            "trials.period_days": "days", "trials.even_depth": "fraction", "trials.odd_depth": "fraction",
            "trials.even_error": "fraction", "trials.odd_error": "fraction",
            "trials.significance": "formal sigma",
        }
    if investigation.identifier == "harmonics":
        return {k: m.get(k) for k in ("duplicate_count", "primary_rank", "viable_harmonics")}, {}
    keys, units = {
        "secondary_eclipse": (("targeted", "exploratory", "comparable_to_primary", "repeatable_secondary",
                               "planet_screen", "phase_coverage_fraction"),
                              {f"{family}.{field}": unit for family in ("targeted", "exploratory")
                               for field, unit in (("phase", "cycles"), ("duration_hours", "hours"),
                                                   ("depth", "fraction"), ("error", "fraction"))}),
        "transit_consistency": (("predicted", "measured_dips", "missing", "partial",
                                 "median_depth", "depth_mad", "timing_rms_minutes", "shape_profile", "shape_counts"),
                                {"median_depth": "fraction", "depth_mad": "fraction",
                                 "timing_rms_minutes": "minutes"}),
        "stellar_variability": (("dominant_period_days", "sinusoidal_semiamplitude", "orbit_related"),
                                {"dominant_period_days": "days", "sinusoidal_semiamplitude": "fraction"}),
        "noise_analysis": (("rms", "mad", "duration_beta", "noise_adjusted_snr_proxy", "formal_depth_snr"),
                           {"rms": "fraction", "mad": "fraction"}),
        "robustness": (("stable_variants", "tested_variants", "unavailable"), {}),
    }[investigation.identifier]
    return {key: m.get(key) for key in keys}, units


def run_science(state: ResearchState, directory: Path, name: str) -> ToolResult:
    refs = state.astronomical_data_references
    # Bind investigations to the exact bytes checkpointed by preceding experiments.
    for path, expected in state.artifacts_sha256.items():
        if digest(Path(path)) != expected:
            raise ValueError("A trusted input or scientific artifact changed since checkpointing.")
    settings = Settings()
    cache = (settings.data_dir / "cache").resolve()
    if name in ("acquire_observations", "acquire_additional_sector") and not cache.is_relative_to(Path.cwd()):
        raise ValueError("Archive cache must be inside the workspace.")
    if name == "acquire_observations":
        if "csv" in state.initial_files:
            series = load_detection_series(Path(state.initial_files["csv"]), Path(state.initial_files["quality"]))
            metadata = series.metadata
            if state.target.casefold() not in (metadata.target.casefold(), str(metadata.tic_id),
                                              f"tic {metadata.tic_id}"):
                raise ValueError("Target does not match supplied data.")
            if state.sector is not None and state.sector != metadata.sector:
                raise ValueError("Requested sector disagrees with supplied data.")
            sectors = read(state.initial_files["quality"]).get("available_sectors", [metadata.sector])
            return ToolResult(artifacts={k: state.initial_files[k] for k in ("csv", "quality")},
                              target_identifier=metadata.tic_id, sector=metadata.sector, sectors=sectors,
                              measurements={"samples": series.time.size, "source": metadata.product_uri},
                              interpretation="Validated the supplied public TESS observation product.")
        acquisition_target = f"TIC {state.target_identifier}" if state.target_identifier else state.target
        raw, sectors = acquire_tess(acquisition_target, cache, state.sector)
        arrays = directory / "raw.npz"
        np.savez(arrays, time=raw.time, flux=raw.flux, flux_error=raw.flux_error, quality=raw.quality)
        return ToolResult(artifacts={"raw_arrays": str(arrays), "raw_metadata": save(
            directory / "raw_metadata.json", raw.metadata.model_dump(mode="json"))},
            target_identifier=raw.metadata.tic_id, sector=raw.metadata.sector, sectors=sectors,
            measurements={"samples": raw.time.size, "source": raw.metadata.product_uri},
            interpretation="Retrieved a public MAST TESS light curve, reusing cached FITS when available.")
    if name == "preprocess_observations":
        if "csv" in refs:
            paths = {k: refs[k] for k in ("csv", "quality")}
        else:
            meta = ObservationMetadata.model_validate(read(refs["raw_metadata"]))
            with np.load(refs["raw_arrays"], allow_pickle=False) as arrays:
                raw = RawLightCurve(meta, arrays["time"], arrays["flux"], arrays["flux_error"], arrays["quality"])
            paths = _product_set(raw, state.observation_sectors, directory)
        quality = read(paths["quality"])["quality"]
        return ToolResult(artifacts=paths, measurements={k: quality.get(k) for k in
                          ("valid_count", "removed_count", "duration_days")},
                          units={"duration_days": "days"},
                          interpretation="Validated the retained photometry and errors.")
    if name == "detect_transits":
        return _detection(state, refs, directory)
    best = state.detection_results
    if best is None:
        raise ValueError("No screened candidate.")
    if name == "ml_candidate_assessment":
        try:
            from exogen.ml.features import from_candidate
            from exogen.ml.inference import compare_to_science, predict
        except ImportError:
            return ToolResult(status="insufficient_data",
                              measurements={"status": "insufficient_ml_evidence", "abstained": True},
                              interpretation="Optional ML dependencies are unavailable.")
        mission = read(refs["quality"])["metadata"]["mission"]
        prediction = predict(from_candidate(best, mission))
        values = prediction.model_dump(mode="json", exclude={"limitations"})
        values["scientific_comparison"] = compare_to_science(prediction, state.provisional_assessment)
        return ToolResult(status="insufficient_data" if prediction.abstained else "ok", measurements=values,
                          interpretation=(prediction.reasons[0] if prediction.reasons else
                                          "Complementary assessment using shared photometric features."),
                          limitations=list(prediction.limitations), units={"entropy_bits": "bits"})
    if name == "compare_published_reference":
        source = state.initial_files.get("source_detection")
        cached = Benchmark.model_validate(read(source)["benchmark"]) if source else None
        if cached and cached.status == "compared" and cached.detected_period_days == best.period_days:
            benchmark, origin = cached, "verified Phase 3 archive response"
        else:
            host = _trial(refs).detrended.metadata.target
            benchmark, origin = compare_reference(best, f"{host} b"), "NASA Exoplanet Archive TAP"
        data = {**benchmark.model_dump(mode="json"), "origin": origin}
        return ToolResult(measurements=data, interpretation="Separate post-freeze catalog comparison.",
                          status=benchmark.status, units={"absolute_error_seconds": "seconds",
                          "published_period_days": "days", "absolute_error_days": "days",
                          "relative_error_percent": "percent"})
    if name == "aggregate_evidence":
        investigations = tuple(_stored(state, n) for n in state.verification_results)
        verdict, hypotheses, _ = evaluate(investigations)
        return ToolResult(measurements={"assessment": verdict, "hypotheses": len(hypotheses)},
                          interpretation="Applied the Phase 4 qualitative rules to measured evidence.")
    if name == "acquire_additional_sector":
        products = search_tess(f"TIC {state.target_identifier}", cache)
        product = next((p for p in products if p.sector != state.sector), None)
        if product is None:
            return ToolResult(status="insufficient_data", interpretation="No second sector is available.")
        other = directory / "independent"
        other.mkdir(exist_ok=True)
        raw = download_tess(product, state.target, cache / "fits")
        paths = _product_set(raw, state.observation_sectors, other)
        independent = _detection(state, paths, other)
        candidate = independent.candidate
        values = dict(independent.measurements)
        if candidate:
            values.update(period_difference_days=abs(candidate.period_days - best.period_days),
                          depth_difference_ppm=candidate.depth_ppm - best.depth_ppm)
        return ToolResult(measurements=values, units={**independent.units, "period_difference_days": "days",
                          "depth_difference_ppm": "ppm"}, sector=raw.metadata.sector,
                          status="ok" if candidate else "insufficient_data",
                          interpretation="Analyzed a separate sector independently; no joint fit was made.",
                          artifacts={"independent_csv": paths["csv"], "independent_quality": paths["quality"],
                                     "independent_detection": independent.artifacts["blind_detection"]})
    series = _trial(refs)
    config = VerificationConfig()
    spec = VERIFICATION_TOOLS[name]
    if name == "robustness":
        result = spec.function(series, best, tuple(state.alternatives), config)
    elif name == "odd_even":
        result = spec.function(series.detrended, best, config, tuple(state.alternatives))
    elif name == "harmonics":
        result = spec.function(series.detrended, best, tuple(state.alternatives), config,
                               _stored(state, "odd_even"))
    elif name in ("noise_analysis", "stellar_variability"):
        result = spec.function(series.detrended, best, config, _stored(state, "secondary_eclipse"))
    else:
        result = spec.function(series.detrended, best, config)
    measurements, units = _compact(result)
    return ToolResult(measurements=measurements, units=units, uncertainty=result.uncertainty,
                      interpretation=result.interpretation, limitations=list(result.limitations),
                      status=result.status, hypothesis=result.hypothesis,
                      artifacts={"investigation": save(directory / f"{name}.json", result.model_dump(mode="json"))})


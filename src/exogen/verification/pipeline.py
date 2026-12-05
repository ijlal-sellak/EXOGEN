"""Deterministic scientific verification of a Phase 3 detection report."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np

from exogen.astronomy.detection_models import Candidate, DetectionSeries, load_detection_series
from exogen.config import Settings
from exogen.logging import configure_logging

from .evidence import evaluate
from .models import Assessment, HypothesisEvaluation, Investigation, TrialData, VerificationConfig
from .photometry import outcome
from .registry import TOOLS

logger = logging.getLogger("exogen.verification.pipeline")


@dataclass(frozen=True)
class VerificationResult:
    investigations: tuple[Investigation, ...]
    hypotheses: tuple[HypothesisEvaluation, ...]
    assessment: Assessment
    reasons: tuple[str, ...]
    elapsed_seconds: float


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_inputs(csv_path: Path, quality_path: Path, detection_path: Path,
                target: str) -> tuple[TrialData, Candidate | None, tuple[Candidate, ...], dict]:
    """Verify report hashes, target, fitted metadata and the matching Phase 2 products."""
    data = load_detection_series(csv_path, quality_path)
    report = json.loads(detection_path.read_text(encoding="utf-8"))
    meta = data.metadata
    names = (meta.target.casefold(), str(meta.tic_id), f"tic {meta.tic_id}")
    if target.strip().casefold() not in names or report["metadata"] != meta.model_dump(mode="json"):
        raise ValueError("Target or observation metadata does not match Phase 3.")
    provenance = report["provenance"]
    if (provenance["phase2_csv_sha256"] != _digest(csv_path)
            or provenance["phase2_quality_report_sha256"] != _digest(quality_path)
            or report["row_count"] != data.time.size):
        raise ValueError("Phase 2 CSV, quality report, or row count does not match Phase 3 provenance.")
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    gap = quality["quality"]["config"]["gap_cadences"]
    columns = np.genfromtxt(csv_path, names=True, delimiter=",", ndmin=1)
    normalized = None
    if {"normalized_flux", "flux_error"}.issubset(columns.dtype.names or ()):
        normalized = DetectionSeries(meta, data.time, columns["normalized_flux"], columns["flux_error"])
    candidate = Candidate.model_validate(report["best"]) if report["best"] is not None else None
    candidates = tuple(Candidate.model_validate(c) for c in report["candidates"])
    alternatives = tuple(c for c in candidates if candidate is None
                         or abs(candidate.period_days - c.period_days) > 1e-10)
    return TrialData(data, normalized, gap), candidate, alternatives, report


def verify(data: TrialData, candidate: Candidate | None, alternatives: tuple[Candidate, ...],
           config: VerificationConfig) -> VerificationResult:
    """Run local tools without accessing a catalog benchmark."""
    started = perf_counter()
    if candidate is None:
        assessment, hypotheses, reasons = evaluate(())
        return VerificationResult((), hypotheses, assessment, reasons, perf_counter() - started)

    def call(name: str, hypothesis, *args, **kwargs) -> Investigation:
        began = perf_counter()
        try:
            result = TOOLS[name].function(*args, **kwargs)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            result = outcome(name, hypothesis, began, TOOLS[name].scientific_purpose,
                             {"period_days": candidate.period_days}, {}, str(exc), "error",
                             (TOOLS[name].failure_conditions,))
        logger.info("event=verification tool=%s status=%s seconds=%.3f",
                    name, result.status, result.elapsed_seconds)
        return result

    series = data.detrended
    parity = call("odd_even", "H2", series, candidate, config, alternatives)
    secondary = call("secondary_eclipse", "H2", series, candidate, config)
    results = (
        parity, secondary,
        call("transit_consistency", "H1", series, candidate, config),
        call("stellar_variability", "H3", series, candidate, config, secondary),
        call("harmonics", "H5", series, candidate, alternatives, config, parity),
        call("noise_analysis", "H4", series, candidate, config, secondary),
        call("robustness", "H4", data, candidate, alternatives, config),
    )
    assessment, hypotheses, reasons = evaluate(results)
    return VerificationResult(results, hypotheses, assessment, reasons, perf_counter() - started)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--detection", type=Path, required=True)
    parser.add_argument("--quality-report", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--figures-dir", type=Path)
    parser.add_argument("--odd-even-sigma", type=float, default=5)
    parser.add_argument("--odd-even-min-fraction", type=float, default=.15)
    parser.add_argument("--secondary-alpha", type=float, default=.001)
    parser.add_argument("--event-min-coverage", type=float, default=.6)
    parser.add_argument("--red-beta-threshold", type=float, default=1.5)
    parser.add_argument("--robustness-windows-days", type=float, nargs="*", default=(.75, 1.5, 2.))
    parser.add_argument("--robustness-max-event-trials", type=int, default=10)
    parser.add_argument("--robustness-period-tolerance", type=float, default=.003)
    parser.add_argument("--robustness-depth-tolerance", type=float, default=.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    started = perf_counter()
    try:
        settings = Settings()
        configure_logging(settings)
        quality = args.quality_report or settings.reports_dir / f"{args.input.stem}_quality.json"
        output = (args.output_dir or settings.reports_dir / "verification").resolve()
        figures = (args.figures_dir or (output / "figures" if args.output_dir else
                                      settings.reports_dir / "figures" / "verification")).resolve()
        if not all(path.is_relative_to(Path.cwd().resolve()) for path in (output, figures)):
            raise ValueError("Outputs must stay inside the workspace.")
        config = VerificationConfig(
            odd_even_sigma=args.odd_even_sigma, odd_even_min_fraction=args.odd_even_min_fraction,
            secondary_alpha=args.secondary_alpha, event_min_coverage=args.event_min_coverage,
            red_beta_threshold=args.red_beta_threshold,
            robustness_windows_days=tuple(args.robustness_windows_days),
            robustness_max_event_trials=args.robustness_max_event_trials,
            robustness_period_tolerance=args.robustness_period_tolerance,
            robustness_depth_tolerance=args.robustness_depth_tolerance, seed=args.seed,
        )
        data, candidate, alternatives, detection = load_inputs(args.input, quality, args.detection, args.target)
        result = verify(data, candidate, alternatives, config)
        from .outputs import write_verification

        paths = write_verification(data, candidate, detection, result, config, output, figures,
                                   {"csv": str(args.input), "quality": str(quality),
                                    "detection": str(args.detection),
                                    "detection_sha256": _digest(args.detection)})
        print(f"{data.detrended.metadata.target}: {result.assessment}")
        print(f"Reports: {paths[0]} and {paths[1]}\nFigures: {figures}")
        print(f"Investigations: {result.elapsed_seconds:.2f} s | Total: {perf_counter() - started:.2f} s")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.error("event=verification_failed error=%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


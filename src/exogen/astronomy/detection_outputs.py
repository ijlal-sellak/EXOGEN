"""Detection report and scientific figures for a single observing sector."""

from hashlib import file_digest
import json
from pathlib import Path
import re

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from .detection_models import DetectionResult, DetectionSeries
from .detection_validation import Benchmark
from .transit_detection import fold_transit

BLUE = "#175579"
ORANGE = "#AE5124"
LIMITATIONS = (
    "BLS power measures a likelihood improvement. The SNR and event-count screen does "
    "not calibrate the false-alarm probability of a search over many trials.",
    "The box assumes two flux levels and a constant ephemeris. Limb darkening, grazing "
    "geometry, blending, dilution, stellar variability and preprocessing can bias its parameters.",
    "The radius ratio is sqrt(depth), assuming an opaque, small, non-grazing companion, "
    "a uniform stellar disk and negligible contaminating light.",
    "The depth error is the formal weighted-box error. Local bootstrap period intervals "
    "are conditional on the selected peak, trapezoid shape, detrending and residual block length.",
    "Sampling-window power and odd/even depth differences are diagnostics. "
    "Single-sector photometry alone cannot establish the astrophysical origin of the dips.",
)


def _figures(series: DetectionSeries, result: DetectionResult, directory: Path) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    title = f"{series.metadata.target} | TESS sector {series.metadata.sector}"
    filenames: list[str] = []

    def panel(label: str) -> tuple[Figure, Axes]:
        figure = Figure(figsize=(8.5, 3.8), layout="constrained")
        FigureCanvasAgg(figure)
        figure.suptitle(title, fontsize=11, fontweight="bold")
        axis = figure.subplots()
        axis.set_title(label, loc="left", fontsize=10)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
        return figure, axis

    def save(figure: Figure, name: str) -> None:
        figure.savefig(directory / name, dpi=220)
        figure.clear()
        filenames.append(name)

    figure, axis = panel("Weighted Box Least Squares periodogram")
    axis.plot(result.periods, result.power, lw=0.75, color=BLUE)
    if result.best is not None:
        axis.axvline(result.best.period_days, color=ORANGE, ls="--", label="Selected candidate")
        axis.legend(frameon=False)
    axis.set(xscale="log", xlabel="Trial period (days)", ylabel="BLS log-likelihood improvement")
    save(figure, "01_bls_periodogram.png")

    figure, axis = panel("Ranked and locally refined period peaks")
    ranks = np.arange(len(result.candidates))
    axis.barh(ranks, [c.bls_power for c in result.candidates],
              color=[ORANGE if c is result.best else BLUE for c in result.candidates])
    labels = [f"{c.period_days:.7f} d" + (f" ({c.harmonic_of_best})" if c.harmonic_of_best else "")
              for c in result.candidates]
    axis.set_yticks(ranks, labels=labels)
    axis.invert_yaxis()
    axis.set_xlabel("BLS log-likelihood improvement")
    save(figure, "02_top_period_candidates.png")

    model_files = ("03_phase_folded_light_curve.png", "04_binned_transit_model.png",
                   "05_detected_transits.png", "06_transit_residuals.png")
    bootstrap_file = "07_period_uncertainty.png"
    best = result.best
    if best is None:
        for name in (*model_files, bootstrap_file):
            (directory / name).unlink(missing_ok=True)
        return filenames

    folded = fold_transit(series, best)
    width = best.duration_hours / (24 * best.period_days * 2)
    center = float(np.median(folded.model[~folded.in_transit]))
    phase = folded.phase
    figure, axis = panel(f"Phase-folded cadences | P = {best.period_days:.8f} d")
    axis.scatter(phase, folded.flux, s=3, alpha=.25, color=BLUE, linewidths=0)
    axis.axvspan(-width, width, color=ORANGE, alpha=.16, label="Fitted transit window")
    axis.set(xlabel="Orbital phase (cycles)", ylabel="Detrended relative flux", xlim=(-.5, .5))
    axis.legend(frameon=False)
    save(figure, model_files[0])

    figure, axis = panel("Inverse-variance phase bins and weighted box")
    axis.errorbar(folded.bin_phase, folded.bin_flux, yerr=folded.bin_error, fmt=".",
                  ms=4, lw=.65, color=BLUE, label="Weighted mean ± formal error")
    axis.plot([-.5, -width, -width, width, width, .5],
              [center, center, center-best.depth_fraction, center-best.depth_fraction, center, center],
              color=ORANGE, lw=1.3, label="Weighted BLS box")
    zoom = min(.5, width * 4)
    axis.set(xlabel="Orbital phase (cycles)", ylabel="Detrended relative flux", xlim=(-zoom, zoom))
    axis.legend(frameon=False)
    save(figure, model_files[1])

    figure, axis = panel("In-transit cadences across the observation")
    axis.scatter(series.time, folded.flux, s=3, alpha=.25, color=BLUE, linewidths=0,
                 label="Detrended cadence")
    axis.scatter(series.time[folded.in_transit], folded.flux[folded.in_transit], s=5,
                 color=ORANGE, linewidths=0, label="Inside fitted box")
    reference = series.metadata.bjd_reference_integer + series.metadata.bjd_reference_fraction
    offset = f"{reference:.8f}".rstrip("0").rstrip(".")
    axis.set(xlabel=f"BJD (TDB) − {offset} (days)", ylabel="Detrended relative flux")
    axis.legend(frameon=False)
    save(figure, model_files[2])

    figure, axis = panel("Residuals after the fitted box")
    axis.scatter(phase, folded.residuals * 1e6, s=3, alpha=.25, color=BLUE, linewidths=0)
    axis.axhline(0, color=ORANGE, lw=1)
    axis.set(xlabel="Orbital phase (cycles)", ylabel="Flux residual (ppm)", xlim=(-.5, .5))
    save(figure, model_files[3])

    uncertainty = result.uncertainty
    if uncertainty.status == "ok" and uncertainty.interval_95_days is not None:
        figure, axis = panel("Local residual-block bootstrap period estimates")
        axis.hist((np.asarray(uncertainty.samples_days) - best.period_days) * 86400, bins=20,
                  color=BLUE, alpha=.85, label="Bootstrap periods")
        low, high = (86400 * (v - best.period_days) for v in uncertainty.interval_95_days)
        axis.axvspan(low, high, color=ORANGE, alpha=.2, label="95% percentile interval")
        axis.axvline(0, color=ORANGE, ls="--", lw=1, label="Blind best fit")
        axis.set(xlabel="Period offset from blind best fit (seconds)", ylabel="Replicates")
        axis.legend(frameon=False)
        save(figure, bootstrap_file)
    else:
        (directory / bootstrap_file).unlink(missing_ok=True)
    return filenames


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_detection(
    series: DetectionSeries, result: DetectionResult, benchmark: Benchmark, input_path: Path,
    quality_path: Path, output: Path, figures_dir: Path,
) -> tuple[Path, Path]:
    """Save the evidence, configuration and independent catalog comparison."""
    output.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "", series.metadata.target.lower()) or f"tic{series.metadata.tic_id}"
    json_path = output / f"{slug}_detection.json"
    markdown_path = output / f"{slug}_detection_report.md"
    figures = _figures(series, result, figures_dir)
    best, uncertainty = result.best, result.uncertainty
    document = {
        "metadata": series.metadata.model_dump(mode="json"),
        "provenance": {"phase2_csv": str(input_path), "phase2_csv_sha256": _digest(input_path),
                       "phase2_quality_report": str(quality_path),
                       "phase2_quality_report_sha256": _digest(quality_path)},
        "row_count": series.time.size,
        "baseline_days": float(series.time[-1] - series.time[0]),
        "configuration": result.config.model_dump(mode="json"),
        "grid": {"trials": result.periods.size, "min_period_days": float(result.periods[0]),
                 "max_period_days": float(result.periods[-1]), "spacing": "geometric"},
        "blind_search_seconds": result.elapsed_seconds,
        "screening_status": "candidate" if best else "no_candidate",
        "best": best.model_dump(mode="json") if best else None,
        "candidates": [candidate.model_dump(mode="json") for candidate in result.candidates],
        "uncertainty": uncertainty.model_dump(mode="json"),
        "benchmark": benchmark.model_dump(mode="json"),
        "figures": [str(figures_dir / name) for name in figures],
        "limitations": LIMITATIONS,
    }
    json_path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        f"# {series.metadata.target} transit search", "",
        f"TESS sector {series.metadata.sector}, TIC {series.metadata.tic_id}. "
        f"The blind search used {series.time.size:,} detrended cadences and their corresponding errors.",
        "", f"MAST product: `{series.metadata.product_uri}`",
        f"FITS SHA-256: `{series.metadata.sha256}`",
        f"Phase 2 input: `{input_path}`", "",
        "## Blind search configuration", "",
        f"Weighted likelihood BLS evaluated {result.periods.size:,} periods from "
        f"{result.periods[0]:.4f} to {result.periods[-1]:.4f} days, with trial durations "
        f"{', '.join(f'{d:g}' for d in result.config.durations_hours)} h. "
        f"Blind search and uncertainty run time was {result.elapsed_seconds:.2f} seconds.",
        "", "## Ranked evidence", "",
        "| Period (days) | BLS power | Depth SNR | Observed events | Harmonic | Window power | Screen |",
        "| ---: | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    for candidate in result.candidates:
        lines.append(f"| {candidate.period_days:.9f} | {candidate.bls_power:.2f} | "
                     f"{candidate.depth_snr:.2f} | {candidate.observed_events} | "
                     f"{candidate.harmonic_of_best or '—'} | {candidate.sampling_window_power:.5g} | "
                     f"{'Pass' if candidate.passes_screen else 'Below threshold'} |")
    lines.extend(("", "## Selected candidate", ""))
    if best is None:
        lines.append("No peak passed the configured SNR and observed-event screen.")
    else:
        lines.extend((
            f"- Period {best.period_days:.10f} days ({best.period_method})",
            f"- First fitted center {best.epoch_btjd:.9f} BTJD "
            f"({best.epoch_bjd_tdb:.9f} BJD TDB)",
            f"- Duration {best.duration_hours:.4f} hours",
            f"- Depth {best.depth_fraction:.8f} ({best.depth_percent:.4f}%, {best.depth_ppm:.1f} ppm), "
            f"with formal uncertainty {best.depth_uncertainty_fraction * 1e6:.1f} ppm",
            f"- BLS power {best.bls_power:.2f} and depth SNR {best.depth_snr:.2f}",
            f"- {best.in_transit_observations:,} in-box cadences and "
            f"{best.observed_events} of {best.predicted_events} predicted events sampled "
            f"({best.transit_coverage:.1%})",
        ))
        if best.radius_ratio is not None:
            lines.append(f"- Approximate planet-to-star radius ratio {best.radius_ratio:.5f}")
        if best.odd_even_difference_sigma is not None:
            lines.append(f"- Odd/even depth difference {best.odd_even_difference_sigma:.2f} formal sigma")
    lines.extend(("", "## Period uncertainty", "",
                  f"Bootstrap status **{uncertainty.status}**. "
                  f"{uncertainty.successful}/{uncertainty.requested} successful draws, "
                  f"{uncertainty.boundary_hits} boundary fits, "
                  f"{uncertainty.block_cadences} cadences per block. Seed {result.config.seed}."))
    for label, interval in (("68%", uncertainty.interval_68_days), ("95%", uncertainty.interval_95_days)):
        if interval is not None:
            lines.append(f"- {label} percentile interval [{interval[0]:.10f}, {interval[1]:.10f}] days")
    if uncertainty.reason:
        lines.append(uncertainty.reason)
    lines.extend(("", "## Independent NASA Exoplanet Archive benchmark", ""))
    if benchmark.status == "compared":
        lines.extend((
            f"Catalog period for {benchmark.planet} is {benchmark.published_period_days:.10f} days. "
            f"The absolute difference is {benchmark.absolute_error_days:.10f} days "
            f"({benchmark.absolute_error_seconds:.3f} seconds), or {benchmark.relative_error_percent:.5f}%. "
            f"Retrieved {benchmark.retrieval_date} after the blind fit.",
            f"[NASA Exoplanet Archive TAP response]({benchmark.reference_url})",
        ))
    else:
        lines.append(f"Validation **{benchmark.status}**. {benchmark.reason or ''}")
    lines.extend(("", "## Limitations", "", *(f"- {item}" for item in LIMITATIONS)))
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path


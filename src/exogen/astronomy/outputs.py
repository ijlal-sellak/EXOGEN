"""CSV, JSON, and publication-style figures for a single observation."""

import csv
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from .models import ProcessedLightCurve, RawLightCurve


def write_experiment(
    raw: RawLightCurve, processed: ProcessedLightCurve, data_dir: Path,
    reports_dir: Path, available_sectors: list[int],
) -> tuple[Path, Path]:
    """Export numeric results and all six figures, returning the CSV and JSON paths."""
    data_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    meta = processed.metadata
    stem = f"tic{meta.tic_id}_sector{meta.sector:02d}"
    csv_path = data_dir / f"{stem}.csv"
    json_path = reports_dir / f"{stem}_quality.json"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time", "normalized_flux", "flux_error", "quality", "sector",
                         "detrended_flux", "detrended_flux_error"))
        for t, norm, err, flag, det, det_err in zip(
            processed.time, processed.normalized_flux, processed.normalized_flux_error,
            processed.quality, processed.detrended_flux, processed.flux_error, strict=True,
        ):
            writer.writerow((t, norm, err, flag, meta.sector, det, det_err))

    report = {
        "metadata": meta.model_dump(mode="json"),
        "quality": processed.report.model_dump(mode="json"),
        "available_sectors": available_sectors,
        "csv_column_units": {"time": "d", "normalized_flux": "dimensionless",
                             "flux_error": "dimensionless", "detrended_flux": "dimensionless",
                             "detrended_flux_error": "dimensionless"},
    }
    write_figures(raw, processed, reports_dir / "figures")
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return csv_path, json_path


def write_figures(raw: RawLightCurve, processed: ProcessedLightCurve, directory: Path) -> None:
    """Plot the archived measurements and preprocessing comparisons."""
    directory.mkdir(parents=True, exist_ok=True)
    meta = raw.metadata
    reference = f"{meta.bjd_reference_integer + meta.bjd_reference_fraction:.8f}".rstrip("0").rstrip(".")
    time_label = f"BJD$_{{TDB}}$ − {reference} (days)"
    title = f"{meta.target}  |  TESS sector {meta.sector}  |  {meta.author}"
    blue, orange = "#13567A", "#A94E1A"
    finite = np.isfinite(raw.time) & np.isfinite(raw.flux)

    def figure(rows: int = 1):
        fig = Figure(figsize=(9, 3.5 if rows == 1 else 6.2), layout="constrained")
        FigureCanvasAgg(fig)
        fig.suptitle(title, fontsize=12, fontweight="bold")
        return fig, fig.subplots(rows, 1, sharex=True, squeeze=False)[:, 0]

    def save(fig: Figure, filename: str) -> None:
        for ax in fig.axes:
            ax.grid(axis="y", color="#DDE4EB", linewidth=0.5)
            ax.set_axisbelow(True)
        fig.savefig(directory / filename, dpi=240)
        fig.clear()

    def points(ax, time, flux, label, color=blue):
        ax.scatter(time, flux, s=4, linewidths=0, alpha=0.65, color=color, label=label)
        ax.legend(loc="best", frameon=False, markerscale=2)

    stages = [
        ("01_raw_light_curve.png", raw.time[finite], raw.flux[finite],
         meta.flux_column, f"Flux ({meta.flux_unit})"),
        ("02_normalized_light_curve.png", processed.time, processed.normalized_flux,
         "Normalized", "Relative flux"),
        ("03_detrended_light_curve.png", processed.time, processed.detrended_flux,
         "Detrended", "Relative flux"),
    ]
    for filename, time, flux, label, ylabel in stages:
        fig, (ax,) = figure()
        points(ax, time, flux, label)
        ax.set(xlabel=time_label, ylabel=ylabel)
        save(fig, filename)

    fig, (top, bottom) = figure(2)
    points(top, processed.time, processed.normalized_flux, "Normalized")
    points(top, processed.time, processed.trend, "Estimated baseline", orange)
    points(bottom, processed.time, processed.detrended_flux, "Detrended")
    for ax in (top, bottom):
        ax.set_ylabel("Relative flux")
    bottom.set_xlabel(time_label)
    save(fig, "04_preprocessing_comparison.png")

    fig, (ax,) = figure()
    bins = np.histogram_bin_edges(
        np.concatenate((processed.normalized_flux, processed.detrended_flux)), bins=60)
    ax.hist(processed.normalized_flux, bins=bins, histtype="step", color=blue, label="Normalized")
    ax.hist(processed.detrended_flux, bins=bins, histtype="step", color=orange, label="Detrended")
    ax.set(xlabel="Relative flux", ylabel="Cadences per bin")
    ax.legend(frameon=False)
    save(fig, "05_flux_distribution.png")

    fig, (ax,) = figure()
    report = processed.report
    labels = ("Retained", "Invalid", "Quality mask", "Duplicates", "Positive outliers")
    counts = (report.valid_count, report.invalid_removed, report.quality_removed,
              report.duplicate_removed, report.positive_outlier_removed)
    bars = ax.bar(labels, counts, color=(blue, orange, orange, orange, orange))
    ax.bar_label(bars, fmt="%d", padding=3)
    ax.margins(y=0.15)
    ax.set_ylabel("Cadences")
    save(fig, "06_observation_quality.png")


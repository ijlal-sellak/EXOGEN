"""Publication-style figures and verification evidence reports."""

import json
from pathlib import Path
import re
from typing import TYPE_CHECKING

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from exogen.astronomy.detection_models import Candidate
from exogen.astronomy.transit_detection import orbital_phase

from .models import TrialData, VerificationConfig
from .photometry import event_indices
from .registry import TOOLS

if TYPE_CHECKING:
    from .pipeline import VerificationResult

BLUE, ORANGE = "#165778", "#AF4B27"


def write_figures(data: TrialData, candidate: Candidate, result: "VerificationResult",
                  directory: Path) -> list[str]:
    """Render actual photometry or derived diagnostics with explicit units."""
    directory.mkdir(parents=True, exist_ok=True)
    series = data.detrended
    metrics = {tool.identifier: tool.measurements for tool in result.investigations}
    files: list[str] = []

    def panel(title: str, height: float = 4) -> tuple[Figure, Axes]:
        fig = Figure(figsize=(8.5, height), layout="constrained")
        FigureCanvasAgg(fig)
        axis = fig.subplots()
        fig.suptitle(f"{series.metadata.target} | TESS sector {series.metadata.sector}",
                     fontweight="bold")
        axis.set_title(title, loc="left", fontsize=10)
        axis.grid(alpha=.22)
        axis.set_axisbelow(True)
        return fig, axis

    def save(fig: Figure, name: str) -> None:
        fig.savefig(directory / name, dpi=220)
        fig.clear()
        files.append(name)

    def missing(axis: Axes) -> None:
        axis.text(.5, .5, "Diagnostic unavailable", ha="center", va="center", transform=axis.transAxes)

    phase = orbital_phase(series.time, candidate.period_days, candidate.epoch_offset_days)
    minutes = phase * candidate.period_days * 1440
    wanted = abs(minutes) < candidate.duration_hours * 60
    parity = event_indices(series.time, candidate) % 2
    fig, axis = panel("Primary ephemeris by event parity")
    for group, color, label in ((0, BLUE, "Even events"), (1, ORANGE, "Odd events")):
        where = wanted & (parity == group)
        axis.scatter(minutes[where], (series.flux[where] - 1) * 1e6, s=3, alpha=.24,
                     c=color, linewidths=0, label=label)
        bins = np.linspace(-candidate.duration_hours * 60, candidate.duration_hours * 60, 51)
        ids = np.clip(np.searchsorted(bins, minutes[where]) - 1, 0, bins.size-2)
        weights = 1 / series.flux_error[where]**2
        sums = np.bincount(ids, weights=weights, minlength=bins.size-1)
        flux = np.bincount(ids, weights=weights * (series.flux[where]-1) * 1e6, minlength=bins.size-1)
        valid = sums > 0
        axis.plot(((bins[:-1]+bins[1:])/2)[valid], flux[valid]/sums[valid], color=color, lw=1.1)
    axis.set(xlabel="Minutes from fitted center", ylabel="Relative flux offset (ppm)")
    axis.legend(frameon=False)
    save(fig, "01_odd_even_transits.png")

    fig, axis = panel("Secondary search with primary masked")
    secondary = metrics.get("secondary_eclipse", {})
    scanned = secondary.get("phase_trials", [])
    if scanned:
        axis.scatter([row["phase"] for row in scanned], [row["formal_snr"] for row in scanned],
                     color=BLUE, s=8, alpha=.45, label="Phase-duration trials")
        axis.axvline(.5, color=ORANGE, ls="--", label="Targeted phase 0.5")
        axis.legend(frameon=False)
    else:
        missing(axis)
    axis.set(xlabel="Orbital phase (cycles)", ylabel="Formal depth SNR", xlim=(0, 1))
    save(fig, "02_secondary_eclipse_search.png")

    events = metrics.get("transit_consistency", {}).get("events", [])
    fitted = [r for r in events if r["state"] in ("fit", "boundary")]
    fig, axis = panel("Individual in- and near-transit cadences")
    if events:
        near = event_indices(series.time, candidate)
        for row in events:
            select = wanted & (near == row["index"])
            axis.scatter(minutes[select], np.full(np.count_nonzero(select), row["index"]),
                         c=(series.flux[select] - 1) * 1e6, vmin=-1.1 * candidate.depth_ppm,
                         vmax=.15 * candidate.depth_ppm, cmap="viridis", s=5, linewidths=0)
        fig.colorbar(axis.collections[0], ax=axis, label="Relative flux offset (ppm)")
    else:
        missing(axis)
    axis.set(xlabel="Minutes from fitted center", ylabel="Event index")
    save(fig, "03_individual_transits.png")

    fig, axis = panel("Individual event depths with formal errors")
    if fitted:
        axis.errorbar([r["index"] for r in fitted], [r["depth"] * 1e6 for r in fitted],
                      yerr=[r["depth_error"] * 1e6 for r in fitted], fmt="o", color=BLUE, ms=3)
        axis.axhline(candidate.depth_ppm, color=ORANGE, ls="--", label="Phase 3 depth")
        axis.legend(frameon=False)
    else:
        missing(axis)
    axis.set(xlabel="Event index", ylabel="Depth (ppm)")
    save(fig, "04_transit_depth_consistency.png")

    fig, axis = panel("Timing residuals for non-boundary event fits")
    timed = [r for r in fitted if r["timing_residual_minutes"] is not None]
    if timed:
        axis.scatter([r["index"] for r in timed], [r["timing_residual_minutes"] for r in timed], c=BLUE, s=16)
        axis.axhline(0, color=ORANGE, ls="--")
    else:
        missing(axis)
    axis.set(xlabel="Event index", ylabel="Observed minus predicted (min)")
    save(fig, "05_transit_timing_residuals.png")

    fig, axis = panel("Out-of-eclipse Lomb–Scargle periodogram")
    variability = metrics.get("stellar_variability", {})
    if variability.get("frequency_per_day"):
        axis.plot(1 / np.asarray(variability["frequency_per_day"]), variability["power"], color=BLUE, lw=.8)
        axis.axvline(candidate.period_days, color=ORANGE, ls="--", label="Transit period")
        axis.set_xscale("log")
        axis.legend(frameon=False)
    else:
        missing(axis)
    axis.set(xlabel="Trial period (days)", ylabel="Lomb–Scargle power")
    save(fig, "06_stellar_variability_periodogram.png")

    ranking = metrics.get("harmonics", {}).get("ranking", [])
    fig, axis = panel("Candidate ranking and harmonic relationships")
    if ranking:
        labels = [f'{r["period_days"]:.6f} d' +
                  (f' ({r["relationship"]})' if r["relationship"] else "") for r in ranking]
        axis.barh(labels, [r["bls_power"] for r in ranking],
                  color=[ORANGE if r["duplicate_explanation"] else BLUE for r in ranking])
        axis.invert_yaxis()
    else:
        missing(axis)
    axis.set_xlabel("Phase 3 BLS likelihood improvement")
    save(fig, "07_harmonic_comparison.png")

    fig, axis = panel("Out-of-eclipse time-binned scatter")
    binned = metrics.get("noise_analysis", {}).get("time_binned", [])
    if binned:
        axis.plot([r["hours"] for r in binned], [r["rms"] * 1e6 for r in binned], "-o",
                  label="Measured", color=BLUE)
        axis.plot([r["hours"] for r in binned], [r["white_rms"] * 1e6 for r in binned], "--o",
                  label="White-noise scaling", color=ORANGE)
        axis.legend(frameon=False)
    else:
        missing(axis)
    axis.set(xlabel="Bin width (hours)", ylabel="RMS (ppm)")
    save(fig, "08_noise_diagnostics.png")

    fig, axis = panel("Perturbation refits by case", 5)
    cases = metrics.get("robustness", {}).get("cases", [])
    if cases:
        names = [r["case"] for r in cases]
        axis.barh(names, [r["depth"] * 1e6 for r in cases],
                  color=[BLUE if r["stable"] else ORANGE for r in cases])
        axis.axvline(cases[0]["depth"] * 1e6, color="#263039", ls="--")
        axis.invert_yaxis()
    else:
        missing(axis)
    axis.set_xlabel("Refitted transit depth (ppm)")
    save(fig, "09_robustness_analysis.png")
    return files


def write_verification(
    data: TrialData, candidate: Candidate | None, detection: dict, result: "VerificationResult",
    config: VerificationConfig, output: Path, figures: Path, provenance: dict,
) -> tuple[Path, Path]:
    """Write the blind evidence first and attach the Phase 3 catalog benchmark separately."""
    output.mkdir(parents=True, exist_ok=True)
    metadata = data.detrended.metadata
    slug = re.sub(r"[^a-z0-9]+", "", metadata.target.lower()) or f"tic{metadata.tic_id}"
    json_path = output / f"{slug}_verification.json"
    md_path = output / f"{slug}_verification_report.md"
    files = write_figures(data, candidate, result, figures) if candidate is not None else []
    diagnostic = {r.identifier: r for r in result.investigations}
    ranking = diagnostic["harmonics"].measurements.get("ranking", []) if "harmonics" in diagnostic else []
    benchmark = detection.get("benchmark", {})
    body = {
        "metadata": metadata.model_dump(mode="json"), "provenance": {**detection["provenance"], **provenance},
        "detection_parameters": candidate.model_dump(mode="json") if candidate else None,
        "configuration": config.model_dump(mode="json"), "assessment": result.assessment,
        "assessment_reasons": result.reasons, "execution_seconds": result.elapsed_seconds,
        "investigations": [r.model_dump(mode="json") for r in result.investigations],
        "evidence_matrix": [h.model_dump(mode="json") for h in result.hypotheses],
        "candidate_ranking": ranking, "benchmark": benchmark,
        "figures": [str(figures / name) for name in files],
        "tool_registry": [tool.describe() for tool in TOOLS.values()],
        "limitations": ["One sector of aperture photometry cannot independently confirm a companion.",
                        "No pixel centroiding, dilution fit, multi-sector modeling or spectroscopy."],
    }
    json_path.write_text(json.dumps(body, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def concise(tool: str) -> dict:
        return diagnostic[tool].measurements if tool in diagnostic else {}

    def number(value, fmt: str = ".3g", scale: float = 1) -> str:
        return format(value * scale, fmt) if value is not None else "unavailable"

    lines = [f"# {metadata.target} scientific verification", "",
             f"Blind assessment **{result.assessment}**. " + " ".join(result.reasons), "",
             f"TESS sector {metadata.sector}, TIC {metadata.tic_id}, {data.detrended.time.size:,} cadences.",
             f"MAST product `{metadata.product_uri}` with FITS SHA-256 `{metadata.sha256}`.",
             f"Verification tools took {result.elapsed_seconds:.3f} seconds.", ""]
    if candidate:
        lines += [f"The Phase 3 fit gave {candidate.period_days:.10f} d, {candidate.duration_hours:g} h, "
                  f"and {candidate.depth_ppm:.1f} ppm depth. The epoch was "
                  f"{candidate.epoch_bjd_tdb:.9f} BJD TDB.", ""]
    lines += ["## Investigations", "", "| Tool | Hypothesis | Status | Interpretation | Runtime (s) |",
              "| --- | --- | --- | --- | ---: |"]
    for tool in result.investigations:
        interpretation = " ".join(tool.interpretation.split()).replace("|", "/")
        lines.append(f"| {tool.identifier} | {tool.hypothesis} | {tool.status} | "
                     f"{interpretation} | {tool.elapsed_seconds:.3f} |")
    parity = concise("odd_even").get("trials", [])
    sec = concise("secondary_eclipse")
    events = concise("transit_consistency")
    var = concise("stellar_variability")
    noise = concise("noise_analysis")
    robust = concise("robustness")
    lines += ["", "## Measurements", ""]
    if parity:
        pair = parity[0]
        lines.append(f"- Primary even/odd depths {number(pair.get('even_depth'), '.1f', 1e6)} / "
                     f"{number(pair.get('odd_depth'), '.1f', 1e6)} ppm. Difference "
                     f"{number(pair['significance'])} formal sigma.")
    for key in ("targeted", "exploratory"):
        trial = sec.get(key)
        if trial:
            lines.append(f"- {key.title()} secondary at phase {trial['phase']:.4f}, "
                         f"{trial['duration_hours']:.2f} h, {trial['depth']*1e6:.1f} ± "
                         f"{trial['error']*1e6:.1f} ppm, {trial['formal_snr']:.2f} formal SNR across "
                         f"{trial['trials']} tested boxes (family-adjusted white-noise tail "
                         f"{trial['adjusted_white_noise_p']:.3g}).")
    if events:
        lines.append(f"- {events['measured_dips']} measured dips among {events['predicted']} predicted events, "
                     f"{events['missing']} missing and {events['partial']} partial. Depth MAD "
                     f"{number(events['depth_mad'], '.1f', 1e6)} ppm. Timing RMS "
                     f"{number(events['timing_rms_minutes'])} min on a "
                     f"{diagnostic['transit_consistency'].parameters['timing_grid_step_minutes']:.2g}-min grid.")
    if "dominant_period_days" in var:
        lines.append(f"- Strongest off-eclipse period {var['dominant_period_days']:.6f} d, with "
                     f"{var['sinusoidal_semiamplitude']*1e6:.1f} ppm semiamplitude.")
    if "rms" in noise:
        lines.append(f"- Off-eclipse RMS {noise['rms']*1e6:.1f} ppm, MAD {noise['mad']*1e6:.1f} ppm, "
                     f"duration-scale beta {number(noise['duration_beta'])}, noise-adjusted SNR proxy "
                     f"{number(noise['noise_adjusted_snr_proxy'])}.")
    if robust:
        lines.append(f"- {robust['stable_variants']}/{robust['tested_variants']} perturbations passed.")
        cases = robust["cases"]
        if cases:
            lines.extend(("", "| Perturbation | Period (d) | Depth (ppm) | Formal SNR | BLS power | Rank |",
                          "| --- | ---: | ---: | ---: | ---: | ---: |"))
            for case in cases:
                lines.append(f"| {case['case']} | {case['period_days']:.9f} | {case['depth']*1e6:.1f} | "
                             f"{case['formal_snr']:.1f} | {case['power']:.1f} | {case['rank']} |")
    lines += ["", "## Candidate ranking", "",
              "| Rank | Period (d) | Relation | Measured dip fraction | Odd/even sigma | Residual SNR | Duplicate |",
              "| ---: | ---: | --- | ---: | ---: | ---: | --- |"]
    for row in ranking:
        lines.append(f"| {row['rank']} | {row['period_days']:.9f} | {row['relationship'] or '—'} | "
                     f"{row['dip_fraction']:.2f} | {number(row['odd_even_significance'])} | "
                     f"{number(row['residual_formal_snr'])} | "
                     f"{'yes' if row['duplicate_explanation'] else 'no'} |")
    lines += ["", "## Hypotheses and follow-up", ""]
    for h in result.hypotheses:
        lines += [f"### {h.hypothesis} {h.title}", "",
                  f"- Supporting evidence — {', '.join(h.supporting_evidence) or 'none resolved'}.",
                  f"- Contradictory evidence — {', '.join(h.contradictory_evidence) or 'none resolved'}.",
                  f"- Missing or unresolved evidence — {', '.join(h.missing_evidence)}.",
                  *[f"- Follow-up — {item}" for item in h.follow_up], ""]
    lines += ["## Published benchmark (separate from blind assessment)", ""]
    if benchmark.get("status") == "compared":
        lines.extend((f"Phase 3 recovered the period of the known planet {benchmark['planet']} to "
                      f"within {benchmark['absolute_error_seconds']:.3f} seconds of the published value.",
                      f"[NASA Exoplanet Archive reference]({benchmark['reference_url']})"))
    else:
        lines.append("No published benchmark comparison is available.")
    lines += ["", "## Scientific limitations", "", *[f"- {note}" for note in body["limitations"]],
              *[f"- {tool.identifier} — {' '.join(tool.limitations)}" for tool in result.investigations]]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


"""Synthetic verification scenarios. No fixture represents real observations."""

import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import lfilter

from exogen.astronomy.detection_models import Candidate, DetectionSeries
from exogen.astronomy.models import ObservationMetadata
from exogen.astronomy.transit_detection import orbital_phase
from exogen.verification.alternatives import harmonics, robustness
from exogen.verification.diagnostics import noise_analysis, secondary_eclipse, stellar_variability
from exogen.verification.evidence import evaluate
from exogen.verification.events import odd_even, transit_consistency
from exogen.verification.models import TrialData, VerificationConfig
from exogen.verification.pipeline import load_inputs, verify
from exogen.verification.registry import TOOLS

PERIOD, EPOCH, DURATION = 1.3, .37, .11


def candidate(period=PERIOD, depth=.012, power=900.) -> Candidate:
    return Candidate(period_days=period, epoch_offset_days=EPOCH, epoch_btjd=EPOCH,
                     epoch_bjd_tdb=2457000 + EPOCH, duration_hours=DURATION * 24,
                     depth_fraction=depth, depth_percent=100*depth, depth_ppm=1e6*depth,
                     depth_uncertainty_fraction=.0001, depth_snr=depth/.0001, bls_power=power,
                     observed_events=9, predicted_events=10, in_transit_observations=150,
                     transit_coverage=.9, radius_ratio=np.sqrt(depth), sampling_window_power=.001,
                     passes_screen=True)


def synthetic(
    mode: str = "planet", *, secondary: float = 0, gaps: bool = False,
) -> DetectionSeries:
    time = np.arange(0., 14., 1/144)
    index = np.floor((time - EPOCH) / PERIOD + .5).astype(int)
    distance = time - (EPOCH + index * PERIOD)
    if gaps:
        keep = ~(((index == 3) & (abs(distance) < .22))
                 | ((index == 6) & (distance > -.01) & (distance < .16)))
        time, index, distance = time[keep], index[keep], distance[keep]
    rng = np.random.default_rng(8)
    err = np.full(time.size, .0006)
    flux = 1 + rng.normal(scale=err)
    phase = orbital_phase(time, PERIOD, EPOCH)
    if mode == "planet":
        flux -= .012 * (abs(distance) < DURATION/2)
    if mode == "binary":
        flux -= np.where(index % 2, .008, .018) * (abs(distance) < DURATION/2)
    if mode == "variability":
        flux += .015 * np.sin(2*np.pi*time/2.1)
    if mode == "red":
        flux += lfilter([.0005], [1, -.94], rng.normal(size=time.size))
    if secondary:
        sep = (phase - .5 + .5) % 1 - .5
        flux -= secondary * (abs(sep) < DURATION/(2*PERIOD))
    metadata = ObservationMetadata(
        target="Synthetic only", tic_id=1, sector=1, author="SPOC",
        cadence_seconds=600, product_uri="mast:TESS/product/synthetic_lc.fits",
        filename="synthetic_lc.fits", sha256="a"*64, flux_column="PDCSAP_FLUX",
        flux_unit="e-/s", bjd_reference_integer=2457000, bjd_reference_fraction=0,
    )
    return DetectionSeries(metadata, time, flux, err)


@pytest.fixture(scope="module")
def configuration() -> VerificationConfig:
    return VerificationConfig(secondary_phase_steps=48, robustness_max_event_trials=3,
                              robustness_windows_days=(.8, 1.6))


def test_equal_parity_and_binary_parity(configuration) -> None:
    even = odd_even(synthetic(), candidate(), configuration)
    alternating = odd_even(synthetic("binary"), candidate(), configuration)
    assert even.status == "contradicts"
    assert even.measurements["trials"][0]["even_depth"] == pytest.approx(.012, abs=.001)
    assert alternating.status == "supports"
    assert alternating.measurements["trials"][0]["significance"] > 20


def test_secondary_presence_and_absence(configuration) -> None:
    found = secondary_eclipse(synthetic(secondary=.004), candidate(), configuration)
    targeted = found.measurements["targeted"]
    assert targeted["phase"] == .5
    assert targeted["depth"] == pytest.approx(.004, abs=.0007)
    assert targeted["passes_formal_screen"] is True
    absent = secondary_eclipse(synthetic(), candidate(), configuration)
    assert not absent.measurements["targeted"]["passes_formal_screen"]
    assert absent.status == "inconclusive"


def test_off_center_secondary_must_repeat_across_orbits(configuration) -> None:
    series = synthetic()
    phase = orbital_phase(series.time, PERIOD, EPOCH)
    displaced = ((phase - .3125 + .5) % 1) - .5
    eclipse = abs(displaced) < DURATION / (2 * PERIOD)
    repeated = secondary_eclipse(replace(series, flux=series.flux - .003 * eclipse), candidate(), configuration)
    assert repeated.measurements["repeatable_secondary"]
    assert repeated.measurements["strongest"]["phase"] == pytest.approx(.3125, abs=.025)
    assert not repeated.measurements["planet_screen"]

    single = eclipse & (series.time < PERIOD)
    artifact = secondary_eclipse(replace(series, flux=series.flux - .03 * single), candidate(), configuration)
    assert artifact.measurements["exploratory"]["passes_formal_screen"]
    assert not artifact.measurements["repeatable_secondary"]


def test_shallow_repeatable_secondary_keeps_binary_interpretation_open(configuration) -> None:
    series = synthetic(secondary=.001)
    result = verify(TrialData(series, series), candidate(), (candidate(PERIOD / 2, .006, 480.),), configuration)
    secondary = next(tool for tool in result.investigations if tool.identifier == "secondary_eclipse")
    assert secondary.measurements["repeatable_secondary"]
    assert secondary.status == "inconclusive"
    assert result.assessment == "inconclusive"


def test_resolved_triangle_blocks_planet_like_shape(configuration) -> None:
    series = synthetic()
    phase = abs(orbital_phase(series.time, PERIOD, EPOCH)) * PERIOD
    triangle = np.maximum(1 - 2 * phase / DURATION, 0)
    flux = series.flux + .012 * (phase < DURATION / 2) - .022 * triangle
    result = transit_consistency(replace(series, flux=flux), candidate(), configuration)
    assert result.measurements["shape_profile"] == "pointed"


def test_consistency_keeps_event_indices_across_gaps(configuration) -> None:
    result = transit_consistency(synthetic(gaps=True), candidate(), configuration)
    events = {r["index"]: r for r in result.measurements["events"]}
    assert events[3]["state"] == "missing"
    assert events[6]["state"] == "partial"
    assert events[4]["state"] == "fit"
    assert events[4]["duration_hours"] == pytest.approx(DURATION*24, abs=.7)
    assert result.measurements["median_depth"] == pytest.approx(.012, abs=.001)
    assert result.status == "supports"


def test_harmonic_does_not_supply_independent_signal(configuration) -> None:
    result = harmonics(synthetic(), candidate(), (candidate(PERIOD/2, .006, 480.),), configuration)
    rows = result.measurements["ranking"]
    assert rows[0]["period_days"] == PERIOD
    assert rows[1]["relationship"] == "1/2x"
    assert rows[1]["duplicate_explanation"]
    assert rows[1]["dip_fraction"] < .7


def test_out_of_eclipse_variability(configuration) -> None:
    result = stellar_variability(synthetic("variability"), candidate(), configuration)
    assert result.status == "supports"
    assert result.measurements["dominant_period_days"] == pytest.approx(2.1, abs=.08)


def test_red_noise(configuration) -> None:
    white = noise_analysis(synthetic("noise"), candidate(), configuration)
    red = noise_analysis(synthetic("red"), candidate(), configuration)
    assert red.measurements["lag_one_correlation"] > .65
    assert red.measurements["duration_beta"] > white.measurements["duration_beta"]
    assert red.status == "supports"


def test_robustness_is_repeatable_and_covers_processing(configuration) -> None:
    series = synthetic()
    data = TrialData(series, series)
    alternatives = (candidate(PERIOD/2, .006, 480.),)
    first = robustness(data, candidate(), alternatives, configuration)
    second = robustness(data, candidate(), alternatives, configuration)
    assert first.measurements == second.measurements
    names = {row["case"] for row in first.measurements["cases"]}
    assert {"normalized", "detrend_0.8d", "duration_grid", "first_half", "second_half"} <= names
    assert sum(name.startswith("leave_event_") for name in names) == 3
    assert first.status == "contradicts"


def test_insufficient_and_invalid_input(configuration) -> None:
    series = synthetic()
    sparse = replace(series, time=series.time[:20], flux=series.flux[:20],
                     flux_error=series.flux_error[:20])
    assert odd_even(sparse, candidate(), configuration).status == "insufficient_data"
    assert verify(TrialData(sparse), None, (), configuration).assessment == "insufficient_evidence"
    with pytest.raises(ValueError, match="duration"):
        odd_even(series, candidate(.1), configuration)
    with pytest.raises(ValueError, match="share"):
        TrialData(series, sparse)


@pytest.mark.parametrize("scenario,sec,expected", [
    ("planet", 0., "planet_like_candidate"),
    ("binary", .006, "suspected_false_positive"),
    ("variability", 0., "inconclusive"),
    ("noise", 0., "insufficient_evidence"),
])
def test_synthetic_assessments(scenario, sec, expected, configuration) -> None:
    series = synthetic(scenario, secondary=sec)
    trial = candidate()
    result = verify(TrialData(series, series), trial, (candidate(PERIOD/2, .006, 480.),), configuration)
    assert result.assessment == expected
    assert len(result.investigations) == 7
    if scenario == "binary":
        h2 = next(h for h in result.hypotheses if h.hypothesis == "H2")
        assert set(h2.supporting_evidence) == {"odd_even", "secondary_eclipse"}
    if scenario == "planet":
        parity = next(r for r in result.investigations if r.identifier == "odd_even")
        h2 = next(h for h in result.hypotheses if h.hypothesis == "H2")
        assert parity.status == "contradicts"
        assert "odd_even" not in h2.contradictory_evidence


def test_conflicting_investigations_are_visible(configuration) -> None:
    series = synthetic("binary", secondary=.006)
    results = verify(TrialData(series, series), candidate(), (candidate(PERIOD/2),), configuration)
    assess, evidence, _ = evaluate(results.investigations)
    assert assess == "suspected_false_positive"
    assert any(h.supporting_evidence for h in evidence if h.hypothesis == "H2")
    simple = synthetic()
    both = evaluate((odd_even(series, candidate(), configuration),
                     secondary_eclipse(simple, candidate(), configuration),
                     transit_consistency(simple, candidate(), configuration)))
    assert both[0] == "inconclusive"


def test_registry_exposes_typed_tools(configuration) -> None:
    assert len(TOOLS) == 7
    for tool in TOOLS.values():
        description = tool.describe()
        assert description["output_schema"]["title"] == "Investigation"
        assert description["required_inputs"] and description["preconditions"]
    assert TOOLS["odd_even"].function(synthetic(), candidate(), configuration).identifier == "odd_even"


def test_phase2_hash_and_target_validation(tmp_path: Path) -> None:
    series = synthetic()
    csv_path, quality_path, detection_path = (tmp_path / name for name in
                                              ("synthetic.csv", "quality.json", "detection.json"))
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time", "detrended_flux", "detrended_flux_error", "sector"))
        writer.writerows(zip(series.time, series.flux, series.flux_error,
                             np.ones_like(series.time), strict=True))
    metadata = series.metadata.model_dump(mode="json")
    quality_path.write_text(json.dumps({"metadata": metadata, "quality": {
        "valid_count": series.time.size, "config": {"gap_cadences": 10}}}))
    detection_path.write_text(json.dumps({
        "metadata": metadata, "row_count": series.time.size,
        "provenance": {"phase2_csv_sha256": sha256(csv_path.read_bytes()).hexdigest(),
                       "phase2_quality_report_sha256": sha256(quality_path.read_bytes()).hexdigest()},
        "best": candidate().model_dump(mode="json"), "candidates": [],
    }))
    data, best, *_ = load_inputs(csv_path, quality_path, detection_path, "TIC 1")
    assert best == candidate() and data.normalized is None
    with pytest.raises(ValueError, match="Target"):
        load_inputs(csv_path, quality_path, detection_path, "Different target")
    with quality_path.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="provenance"):
        load_inputs(csv_path, quality_path, detection_path, "TIC 1")


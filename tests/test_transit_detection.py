"""Offline transit tests. All observations and catalog responses here are synthetic."""

import csv
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from requests import Timeout

from exogen.astronomy import detection_validation
from exogen.astronomy.detection_models import DetectionSeries, SearchConfig, load_detection_series
from exogen.astronomy.models import ObservationMetadata
from exogen.astronomy.transit_detection import detect_transits, fold_transit, harmonic_label, orbital_phase

SYNTHETIC_PERIOD = 1.217
SYNTHETIC_DURATION = .095
SYNTHETIC_EPOCH = .44
SYNTHETIC_DEPTH = .012


@pytest.fixture(scope="module")
def synthetic_series() -> DetectionSeries:
    metadata = ObservationMetadata(
        target="Synthetic", tic_id=1, sector=1, author="SPOC",
        product_uri="mast:TESS/product/synthetic_lc.fits", filename="synthetic_lc.fits",
        sha256="a" * 64, cadence_seconds=600, flux_column="PDCSAP_FLUX", flux_unit="e-/s",
        bjd_reference_integer=2457001, bjd_reference_fraction=.25,
    )
    rng = np.random.default_rng(11)
    time = np.arange(0., 14., 1 / 144)
    keep = ((time < 4) | (time > 6.3)) & (rng.random(time.size) > .12)
    time = time[keep]
    phase = orbital_phase(time, SYNTHETIC_PERIOD, SYNTHETIC_EPOCH)
    error = np.full_like(time, .0014)
    flux = 1 + rng.normal(scale=error) - SYNTHETIC_DEPTH * (
        abs(phase) < SYNTHETIC_DURATION / (2 * SYNTHETIC_PERIOD))
    return DetectionSeries(metadata, time, flux, error)


@pytest.fixture(scope="module")
def config() -> SearchConfig:
    return SearchConfig(min_period_days=.55, max_period_days=4.1,
                        durations_hours=(1.8, 2.1, 2.28, 2.5, 3), bootstrap_iterations=20, seed=727)


@pytest.fixture(scope="module")
def synthetic_result(synthetic_series: DetectionSeries, config: SearchConfig):
    return detect_transits(synthetic_series, config)


def test_synthetic_parameter_recovery(synthetic_result) -> None:
    best = synthetic_result.best
    assert best is not None
    assert best.period_days == pytest.approx(SYNTHETIC_PERIOD, abs=.002)
    assert best.duration_hours == pytest.approx(SYNTHETIC_DURATION * 24, abs=.35)
    assert best.depth_fraction == pytest.approx(SYNTHETIC_DEPTH, abs=.0015)
    assert best.epoch_offset_days == pytest.approx(SYNTHETIC_EPOCH, abs=.012)
    assert best.radius_ratio == pytest.approx(np.sqrt(best.depth_fraction))
    assert best.epoch_btjd == pytest.approx(best.epoch_offset_days + 1.25)
    assert best.epoch_bjd_tdb == pytest.approx(best.epoch_offset_days + 2457001.25, abs=1e-9)
    assert best.observed_events < best.predicted_events
    assert best.in_transit_observations > 50


def test_phase_folding_and_uncertainties(synthetic_series, synthetic_result) -> None:
    best = synthetic_result.best
    folded = fold_transit(synthetic_series, best, bins=48)
    assert np.all((folded.phase >= -.5) & (folded.phase < .5))
    np.testing.assert_allclose(folded.residuals, folded.flux - folded.model)
    assert np.all(folded.bin_error > 0)
    assert np.median(folded.model[folded.in_transit]) < np.median(folded.model[~folded.in_transit])
    np.testing.assert_allclose(orbital_phase(np.array([0., 1., 2., 3.]), 2., 1.), [-.5, 0, -.5, 0])


def test_blind_peak_includes_harmonic(synthetic_result) -> None:
    assert any(candidate.harmonic_of_best in {"2x", "3x", "1/2x"}
               for candidate in synthetic_result.candidates)
    assert harmonic_label(2.43, SYNTHETIC_PERIOD, 14.) == "2x"
    assert harmonic_label(1.6, SYNTHETIC_PERIOD, 14.) is None


def test_noise_only_is_not_screened_as_signal(synthetic_series, config) -> None:
    rng = np.random.default_rng(253)
    noise = DetectionSeries(synthetic_series.metadata, synthetic_series.time,
                            1 + rng.normal(scale=synthetic_series.flux_error),
                            synthetic_series.flux_error)
    result = detect_transits(noise, config)
    assert result.best is None
    assert result.uncertainty.status == "no_candidate"


def test_reproducibility_and_unstable_uncertainty(synthetic_series, config, synthetic_result) -> None:
    second = detect_transits(synthetic_series, config)
    assert second.best == synthetic_result.best
    assert second.uncertainty == synthetic_result.uncertainty
    assert len(second.uncertainty.samples_days) == 20
    few = detect_transits(synthetic_series, config.model_copy(update={"bootstrap_iterations": 5}))
    assert few.uncertainty.status == "unstable"
    assert few.uncertainty.interval_95_days is None


def test_invalid_series_and_configuration(synthetic_series) -> None:
    series = synthetic_series
    with pytest.raises(ValueError, match="increase"):
        DetectionSeries(series.metadata, series.time[::-1], series.flux, series.flux_error)
    with pytest.raises(ValueError, match="positive"):
        DetectionSeries(series.metadata, series.time, series.flux, np.zeros_like(series.flux))
    with pytest.raises(ValueError, match="finite"):
        DetectionSeries(series.metadata, series.time, np.full_like(series.flux, np.nan), series.flux_error)
    with pytest.raises(ValueError, match="shorter"):
        SearchConfig(min_period_days=.2, durations_hours=(8,))
    with pytest.raises(ValueError, match="observation span"):
        detect_transits(series, SearchConfig(max_period_days=200))


def test_phase2_loader_preserves_reference(tmp_path: Path, synthetic_series: DetectionSeries) -> None:
    path, quality = tmp_path / "synthetic.csv", tmp_path / "quality.json"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time", "detrended_flux", "detrended_flux_error", "sector"))
        writer.writerows(zip(synthetic_series.time, synthetic_series.flux, synthetic_series.flux_error,
                             np.ones_like(synthetic_series.time), strict=True))
    quality.write_text(json.dumps({"metadata": synthetic_series.metadata.model_dump(),
                                  "quality": {"valid_count": synthetic_series.time.size}}))
    loaded = load_detection_series(path, quality)
    assert loaded.metadata == synthetic_series.metadata
    np.testing.assert_array_equal(loaded.time, synthetic_series.time)
    np.testing.assert_array_equal(loaded.flux_error, synthetic_series.flux_error)


def test_archive_validation_failure_is_pending(monkeypatch, synthetic_result) -> None:
    monkeypatch.setattr(detection_validation.requests, "get", Mock(side_effect=Timeout("offline")))
    unfetched = detection_validation.compare_reference(synthetic_result.best, "Synthetic b")
    assert unfetched.status == "pending"
    assert unfetched.published_period_days is None


def test_archive_validation_computes_absolute_difference(monkeypatch, synthetic_result) -> None:
    response = Mock()
    response.json.return_value = [{"pl_orbper": 1.25, "pl_orbper_reflink": "synthetic source"}]
    monkeypatch.setattr(detection_validation.requests, "get", Mock(return_value=response))
    result = detection_validation.compare_reference(synthetic_result.best, "Synthetic b")
    assert result.status == "compared"
    assert result.absolute_error_seconds == pytest.approx(abs(synthetic_result.best.period_days - 1.25) * 86400)


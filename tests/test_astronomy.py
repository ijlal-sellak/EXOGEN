"""Offline tests. All in-memory observation rows are synthetic test fixtures."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from pydantic import ValidationError
import pytest
from requests.exceptions import ConnectionError, Timeout

from exogen.astronomy import data_loader
from exogen.astronomy.models import ObservationMetadata, PreprocessingConfig, RawLightCurve
from exogen.astronomy.preprocessing import preprocess


@pytest.fixture
def synthetic_metadata() -> ObservationMetadata:
    return ObservationMetadata(
        target="Synthetic fixture", tic_id=1, sector=1, author="SPOC",
        product_uri="mast:TESS/product/synthetic_lc.fits", filename="synthetic_lc.fits",
        sha256="a" * 64, cadence_seconds=120, flux_column="PDCSAP_FLUX",
        flux_unit="e-/s", bjd_reference_integer=2457000, bjd_reference_fraction=0,
    )


def test_metadata_validation(synthetic_metadata: ObservationMetadata) -> None:
    with pytest.raises(ValidationError, match="sector"):
        ObservationMetadata.model_validate({**synthetic_metadata.model_dump(), "sector": 0})
    with pytest.raises(ValidationError, match="quality_bitmask"):
        PreprocessingConfig(quality_bitmask=-1)


def test_misaligned_columns(synthetic_metadata: ObservationMetadata) -> None:
    with pytest.raises(ValueError, match="aligned"):
        RawLightCurve(synthetic_metadata, np.ones(2), np.ones(1), np.ones(2),
                      np.zeros(2, dtype=np.uint32))


def test_cleaning_normalization_and_accounting(synthetic_metadata: ObservationMetadata) -> None:
    time = np.array([3., 2., 1., 2., 4., 5., np.nan, 6., 7.])
    flux = np.array([120., 200., 80., 100., 100., np.nan, 100., 100., 100.])
    error = np.array([3., 9., 1., 2., 4., 1., 1., np.inf, 0.])
    quality = np.array([8, 0, 0, 0, 2, 0, 0, 0, 0], dtype=np.uint32)
    raw = RawLightCurve(synthetic_metadata, time, flux, error, quality)

    result = preprocess(raw, PreprocessingConfig(quality_bitmask=2, trend_window_days=None))

    np.testing.assert_array_equal(result.time, [1, 2, 3])
    np.testing.assert_allclose(result.normalized_flux, [.8, 1., 1.2])
    np.testing.assert_allclose(result.normalized_flux_error, [.01, .02, .03])
    np.testing.assert_allclose(result.flux_error, result.normalized_flux_error)
    np.testing.assert_array_equal(result.quality, [0, 0, 8])
    assert result.report.raw_count == 9
    assert result.report.invalid_removed == 4
    assert result.report.quality_removed == result.report.duplicate_removed == 1
    assert result.report.missing_time == result.report.missing_flux == 1
    assert result.report.missing_flux_error == result.report.nonpositive_flux_error == 1
    assert raw.flux[1] == 200 and np.isnan(raw.time[6])


@pytest.mark.parametrize("flux, mask", [(100., 1), (-1., 0)])
def test_no_valid_flux(synthetic_metadata: ObservationMetadata, flux: float, mask: int) -> None:
    raw = RawLightCurve(synthetic_metadata, np.array([0.]), np.array([flux]), np.ones(1),
                        np.ones(1, dtype=np.uint32))
    with pytest.raises(ValueError, match="usable observations|Median usable flux"):
        preprocess(raw, PreprocessingConfig(quality_bitmask=mask))


def test_detrending_preserves_synthetic_transits(synthetic_metadata: ObservationMetadata) -> None:
    time = np.concatenate((np.arange(0, 4, 1 / 720), np.arange(6, 10, 1 / 720)))
    transit = (np.abs(time - 2.2) < .06) | (np.abs(time - 7.2) < .06)
    stellar_flux = 1000 * (1 + .005 * time + .025 * (time >= 6))
    flux = stellar_flux * (1 - .012 * transit)
    raw = RawLightCurve(synthetic_metadata, time, flux, np.full(time.size, 2.),
                        np.zeros(time.size, dtype=np.uint32))
    result = preprocess(raw, PreprocessingConfig(quality_bitmask=0, positive_outlier_sigma=8))
    assert result.report.gap_count == 1
    assert result.report.median_cadence_seconds == pytest.approx(120)
    assert result.report.valid_count == time.size
    assert 1 - np.median(result.detrended_flux[transit]) == pytest.approx(.012, abs=.001)
    np.testing.assert_allclose(result.flux_error, result.normalized_flux_error / result.trend)
    assert result.trend[2880] - result.trend[2879] > .025


def test_optional_clipping_filters_only_isolated_positive_spike(
    synthetic_metadata: ObservationMetadata,
) -> None:
    time = np.arange(7, dtype=float) / 720
    flux = np.array([100., 100., 120., 100., 80., 100., 100.])
    raw = RawLightCurve(synthetic_metadata, time, flux, np.ones(7), np.zeros(7, dtype=np.uint32))
    result = preprocess(raw, PreprocessingConfig(quality_bitmask=0, positive_outlier_sigma=8))
    assert result.report.positive_outlier_removed == 1
    assert result.normalized_flux.min() == pytest.approx(.8)
    assert result.normalized_flux.max() == pytest.approx(1.)


@pytest.mark.parametrize("error", [ConnectionError("offline"), Timeout("slow")])
def test_search_network_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                error: Exception) -> None:
    import lightkurve

    monkeypatch.setattr(lightkurve, "search_lightcurve", Mock(side_effect=error))
    with pytest.raises(data_loader.AcquisitionError, match="MAST search failed"):
        data_loader.search_tess("WASP-18", tmp_path)


def test_unavailable_target_and_tic_normalization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    import lightkurve

    search = Mock(return_value=[])
    monkeypatch.setattr(lightkurve, "search_lightcurve", search)
    with pytest.raises(data_loader.AcquisitionError, match="No SPOC"):
        data_loader.search_tess("100100827", tmp_path)
    assert search.call_args.args == ("TIC 100100827",)


def test_product_preference(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import lightkurve

    entries = [
        dict(sequence_number=sector, target_name="123", author=author, exptime=cadence,
             productFilename=f"{index}_lc.fits", dataURI=f"mast:TESS/product/{index}_lc.fits")
        for index, (sector, author, cadence) in enumerate(
            [(1, "TESS-SPOC", 600), (29, "SPOC", 20), (2, "SPOC", 120)]
        )
    ]

    class MockResult(SimpleNamespace):
        def __len__(self) -> int:
            return len(self.table)

    monkeypatch.setattr(lightkurve, "search_lightcurve", Mock(return_value=MockResult(table=entries)))
    assert [p.sector for p in data_loader.search_tess("TIC 123", tmp_path)] == [2, 29, 1]


def test_download_network_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    product = data_loader.TessProduct(1, 1, "SPOC", 120, "synthetic_lc.fits",
                                      "mast:TESS/product/synthetic_lc.fits")
    monkeypatch.setattr(data_loader.Observations, "download_file",
                        Mock(side_effect=Timeout("download timed out")))
    with pytest.raises(data_loader.AcquisitionError, match="MAST download failed"):
        data_loader.download_tess(product, "Synthetic fixture", tmp_path)
    assert not list(tmp_path.rglob("*.fits"))


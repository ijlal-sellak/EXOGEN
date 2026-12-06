"""Offline Phase 6 checks with synthetic fixtures only."""

from hashlib import sha256
import importlib.metadata
from pathlib import Path

import numpy as np
from pydantic import ValidationError
import pytest
from sklearn.linear_model import LogisticRegression

from exogen.ml.calibration import calibrated, calibrators, conformal_threshold, prediction_sets
from exogen.ml.dataset import WASP18_TIC, cohort, parse_csv, write_json
from exogen.ml.features import CONTRACT, TransitMeasurements, input_matrix
from exogen.ml.inference import Prediction, compare_to_science, predict


def test_catalog_labels_units_dedup_and_missing():
    rows = [
        f"{WASP18_TIC},185.01,KP,1,1000,2,2026-01-01", "2,22.01,CP,2,1000,3,2026-01-01",
        "3,33.01,FP,2,5000,4,2026-01-01", "3,33.01,FP,2,5000,4,2026-01-01",
        "4,44.01,PC,2,1000,3,2026-01-01", "5,55.01,FA,2,1000,3,2026-01-01",
        "6,66.01,FP,2,,3,2026-01-01", "7,77.01,KP,2,1000,3,2026-01-01",
        "7,77.01,FP,2,1000,3,2026-01-01",
    ]
    raw = parse_csv(("tid,toi,tfopwg_disp,pl_orbper,pl_trandep,pl_trandurh,rowupdate\n" +
                     "\n".join(rows)).encode())
    cleaned, stats = cohort(raw, set())
    assert cleaned["tid"].tolist() == [2, 3]
    assert cleaned["label"].tolist() == [1, 0]
    assert stats["exact_duplicate_copies_removed"] == 1
    assert stats["conflicting_duplicate_rows_removed"] == 2
    assert stats["missing_raw"]["pl_trandep"] == 1


def test_schema_and_measurement_contract():
    with pytest.raises(ValueError, match="NASA columns"):
        parse_csv(b"tid,toi\n8,12.01\n")
    with pytest.raises(ValidationError):
        TransitMeasurements(mission="TESS", origin="nasa_toi", period_days=float("inf"))
    with pytest.raises(ValidationError):
        TransitMeasurements(mission="TESS", origin="nasa_toi", depth_percent=.01)
    good = TransitMeasurements(mission="TESS", origin="nasa_toi", period_days=2.,
                               depth_ppm=10000., duration_hours=2.4)
    np.testing.assert_allclose(input_matrix(good)[0], np.log10([2., .01, .05]))
    bad = good.model_copy(update={"duration_hours": 30})
    assert not np.isfinite(input_matrix(bad)).any()


def test_group_splits_are_reproducible_and_disjoint():
    pytest.importorskip("skops")
    pytest.importorskip("xgboost")
    from exogen.ml.training import grouped_splits

    hosts = np.repeat(np.arange(120), 2)
    labels = np.repeat(np.arange(120) % 2, 2)
    splits = grouped_splits(labels, hosts, 42)
    second = grouped_splits(labels, hosts, 42)
    groups = set()
    for name, indices in splits.items():
        np.testing.assert_array_equal(indices, second[name])
        found = set(hosts[indices])
        assert not groups & found
        groups |= found
    assert len(groups) == 120


def test_calibration_and_group_conformal_are_numeric():
    raw = np.linspace(.001, .999, 160)
    labels = (raw >= .5).astype(int)
    trained = calibrators(raw, labels)
    assert set(trained) == {"sigmoid", "isotonic", "uncalibrated"}
    probs = calibrated(trained["sigmoid"], raw)
    assert np.all(np.diff(probs) >= 0)
    assert probs[0] < .5 < probs[-1]
    y = np.array([1, 1, 0, 0])
    test_p = np.array([.91, .05, .09, .1])
    assert conformal_threshold(y, test_p, np.array([0, 0, 1, 2]), alpha=.3) == pytest.approx(.95)
    assert prediction_sets(np.array([.95, .5]), .8).tolist() == [[False, True], [True, True]]


def test_model_roundtrip_missing_ood_and_tamper(tmp_path: Path, monkeypatch):
    io = pytest.importorskip("skops.io")
    monkeypatch.chdir(tmp_path)
    good = TransitMeasurements(mission="TESS", origin="nasa_toi", period_days=2.,
                               depth_ppm=10000., duration_hours=2.4)
    missing = predict(good, Path("artifacts"))
    assert missing.status == "insufficient_ml_evidence"
    folder = tmp_path / "artifacts"
    folder.mkdir()
    x = input_matrix(good)
    model = LogisticRegression().fit(np.concatenate([x - .2, x + .2]), [0, 1])
    artifact = folder / "model.skops"
    io.dump(model, artifact)
    meta = {"version": "synthetic-test", "feature_contract": CONTRACT, "model": "Logistic",
            "artifact": "model.skops", "artifact_sha256": sha256(artifact.read_bytes()).hexdigest(),
            "dependencies": {"scikit-learn": importlib.metadata.version("scikit-learn")},
            "support_lower": (x[0] - .5).tolist(), "support_upper": (x[0] + .5).tolist(),
            "calibration": {"kind": "uncalibrated"}, "conformal_threshold": .8, "background": x.tolist()}
    write_json(folder / "manifest.json", meta)
    center = predict(good, folder, explain_prediction=False)
    assert center.status == "abstained" and len(center.conformal_set) == 2
    assert center.planet_like_probability == pytest.approx(model.predict_proba(x)[0][1])
    assert center.entropy_bits == pytest.approx(1)
    ood = predict(good.model_copy(update={"depth_ppm": 10}), folder)
    assert ood.out_of_distribution and ood.planet_like_probability is None
    bls = predict(good.model_copy(update={"origin": "exogen_bls"}), folder)
    assert bls.status == "insufficient_ml_evidence" and bls.out_of_distribution
    meta["artifact"] = "../other.skops"
    write_json(folder / "manifest.json", meta)
    assert predict(good, folder).status == "insufficient_ml_evidence"


def test_conflict_is_complementary_and_abstention_has_no_vote():
    predicted = Prediction(status="prediction", predicted_class="false_positive",
                           feature_completeness=1, abstained=False, reasons=())
    assert compare_to_science(predicted, "planet_like_candidate") == "conflict"
    assert compare_to_science(predicted, "suspected_false_positive") == "agreement_not_independent"
    assert compare_to_science(predicted.model_copy(update={"abstained": True}),
                             "planet_like_candidate") == "insufficient_ml_evidence"


"""Regression checks for V2 signal identity and the small-pilot training gate."""

import json

import pandas as pd

from exogen.astronomy.detection_models import Candidate
from exogen.ml.photometric_v2 import RESERVED, VERSION, match_signal, select_hosts
from exogen.ml import train_photometric_v2 as training


def signal():
    return Candidate(
        period_days=2, epoch_offset_days=0, epoch_btjd=1500, epoch_bjd_tdb=2458500,
        duration_hours=2, depth_fraction=.01, depth_percent=1, depth_ppm=10000,
        depth_uncertainty_fraction=.001, depth_snr=10, bls_power=50, observed_events=8,
        predicted_events=9, in_transit_observations=60, transit_coverage=.9, radius_ratio=.1,
        sampling_window_power=0, passes_screen=True,
    )


def ephemeris(toi, *, period=2, epoch=2458500, epoch_error=.001):
    return {"toi": toi, "pl_orbper": period, "pl_tranmid": epoch,
            "pl_orbpererr1": .00001, "pl_orbpererr2": -.00001,
            "pl_tranmiderr1": epoch_error, "pl_tranmiderr2": -epoch_error}


def test_signal_match_compares_epoch_and_competing_catalog_candidates():
    match = match_signal(signal(), pd.DataFrame([
        ephemeris("1.01", epoch=2458400), ephemeris("1.02", epoch=2458500.5),
        ephemeris("1.03", period=4),
    ]), 2458508, 18)
    assert match["status"] == "matched"
    assert match["matches"] == ["1.01"]
    assert match_signal(signal(), pd.DataFrame([ephemeris("1.02", epoch=2458500.5)]),
                        2458508, 18)["status"] == "unmatched"


def test_signal_match_rejects_uncertain_or_multiple_identities():
    assert match_signal(signal(), pd.DataFrame([ephemeris("1.01", epoch_error=.25)]),
                        2458508, 18)["status"] == "ambiguous"
    assert match_signal(signal(), pd.DataFrame([ephemeris("1.01"), ephemeris("1.02")]),
                        2458508, 18)["status"] == "ambiguous"


def test_cohort_is_host_unique_reserved_free_and_stable_when_extended():
    entries = [{**ephemeris(f"{i}.01"), "tid": tic, "tfopwg_disp": "FP" if i % 2 else "CP"}
               for i, tic in enumerate([7, 8, 9, 10, *sorted(RESERVED)])]
    frame = pd.DataFrame(entries)
    large = select_hosts(frame, 20, 42, RESERVED)
    assert select_hosts(frame, 2, 42, RESERVED) == large[:2]
    assert {r["tid"] for r in large} == {7, 8, 9, 10}


def test_small_pilot_does_not_train_or_emit_performance(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(training, "PILOT", tmp_path / "pilot.json")
    monkeypatch.setattr(training, "REPORT", tmp_path / "evaluation.json")
    training.PILOT.write_text(json.dumps({
        "contract": {"version": VERSION},
        "records": [{"tid": 1, "label": 1, "status": "matched"}],
    }), encoding="utf-8")
    result = training.evaluate()
    assert result["status"] == "experimental_no_model"
    assert result["test"] is result["shap"] is result["calibration"] is None

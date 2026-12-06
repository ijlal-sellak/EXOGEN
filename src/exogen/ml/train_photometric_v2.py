"""Evaluate an experimental V2 only after a sufficiently large photometric cohort."""

import argparse
from hashlib import sha256
import importlib.metadata
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from .calibration import calibrated, calibration_metrics, calibrators, conformal_threshold, prediction_sets, reliability
from .dataset import LABELS, snapshot
from .evaluation import classifier_metrics, group_intervals
from .features import measured_matrix
from .inference import load_model
from .photometric_v2 import FEATURES, RESERVED, VERSION, load, save
from .training import _fit, grouped_splits, models

PILOT = Path("reports/ml_v2/pilot.json")
REPORT = Path("reports/ml_v2/evaluation.json")
MIN_PER_CLASS = {"train": 30, "calibration_fit": 10, "calibration_select": 10, "conformal": 10, "test": 10}


def fit(prototype, x, y):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(x)
    return imputer, _fit(clone(prototype), imputer.transform(x), y)


def catalog_transfer(records) -> dict:
    """Describe paired measurement differences without fitting or scoring a classifier."""
    cache = Path("data/cache/ml")
    if not all((cache / name).is_file() for name in ("toi.csv", "toi_manifest.json")):
        return {"status": "missing_v1_catalog_snapshot"}
    try:
        catalog, source = snapshot(cache)
    except (ValueError, OSError, KeyError) as exc:
        return {"status": "unavailable", "reason": type(exc).__name__}
    unique = catalog.drop_duplicates()
    ref = unique.loc[~unique["toi"].duplicated(keep=False)].set_index(["tid", "toi"])
    pairs = []
    for row in records:
        key = (row["tid"], row["toi"])
        if key not in ref.index:
            continue
        catalog_row = ref.loc[key]
        if LABELS.get(catalog_row["tfopwg_disp"]) != row["label"]:
            continue
        ratios = {}
        for feature, column in (
            ("period_days", "pl_orbper"), ("depth_ppm", "pl_trandep"),
            ("duration_hours", "pl_trandurh"),
        ):
            value = catalog_row[column]
            measured = row["features"][feature]
            if measured is not None and np.isfinite(value) and value > 0:
                ratios[feature] = float(measured / value)
        if ratios:
            pairs.append({"tid": key[0], "toi": key[1], "label": row["label"], "bls_over_catalog": ratios})
    return {"status": "descriptive_only", "v1_catalog_sha256": source["sha256"], "pairs": pairs}


def fair_comparison(records, y, p, v2_accept) -> dict:
    """Score a paired subset only when it was held out by both experiments."""
    directory = Path("models/trained")
    assignments_path = Path("reports/ml/split_assignments.csv")
    cache = Path("data/cache/ml")
    if not all((cache / name).is_file() for name in ("toi.csv", "toi_manifest.json")):
        return {"status": "missing_v1_catalog_snapshot"}
    try:
        model, manifest = load_model(directory)
        assignments = pd.read_csv(assignments_path, dtype={"toi": str})
        evaluation = load(directory / "evaluation.json")
        catalog, source = snapshot(cache)
    except (OSError, ImportError, ValueError, KeyError) as exc:
        return {"status": "unavailable", "reason": type(exc).__name__}
    if (source["sha256"] != manifest["dataset"]["sha256"]
            or evaluation["model_version"] != manifest["version"] or assignments.empty
            or assignments.groupby("tid")["split"].nunique().max() != 1):
        return {"status": "unavailable", "reason": "V1 snapshot or split provenance mismatch"}
    reference = catalog.drop_duplicates()
    reference = reference.loc[~reference["toi"].duplicated(keep=False)].set_index(["tid", "toi"])
    held_out = set(assignments.loc[assignments["split"].eq("test"), ["tid", "toi"]]
                   .itertuples(index=False, name=None))
    indices, v1_matrix, ids = [], [], []
    for i, row in enumerate(records):
        key = (row["tid"], row["toi"])
        if key not in held_out or key not in reference.index:
            continue
        ref = reference.loc[[key]]
        matrix = measured_matrix(ref)[0]
        if np.isfinite(matrix).all() and LABELS.get(ref.iloc[0]["tfopwg_disp"]) == y[i]:
            indices.append(i)
            v1_matrix.append(matrix)
            ids.append({"tid": key[0], "toi": key[1]})
    if len(indices) < 20 or np.bincount(y[indices], minlength=2).min() < 5:
        return {"status": "insufficient_paired_test_hosts", "hosts": len(indices)}
    matrix = np.asarray(v1_matrix)
    v1_p = calibrated(manifest["calibration"], model.predict_proba(matrix)[:, 1])
    v1_support = ((matrix >= manifest["support_lower"]) & (matrix <= manifest["support_upper"])).all(axis=1)
    v1_accept = v1_support & (prediction_sets(v1_p, manifest["conformal_threshold"]).sum(axis=1) == 1)
    return {"status": "evaluated", "scope": "Same held-out targets; V1 native catalog vs V2 native photometry",
            "targets": ids, "v1_catalog": classifier_metrics(y[indices], v1_p),
            "v2_photometry": classifier_metrics(y[indices], p[indices]),
            "v1_coverage": float(v1_accept.mean()),
            "v2_coverage": float(v2_accept[indices].mean()),
            "v1_accepted_accuracy": float(((v1_p[v1_accept] >= .5) == y[indices][v1_accept]).mean())
            if v1_accept.any() else None,
            "v2_accepted_accuracy": float(((p[indices][v2_accept[indices]] >= .5)
                                           == y[indices][v2_accept[indices]]).mean())
            if v2_accept[indices].any() else None,
            "v1_blind_bls": "Incompatible input provenance; production safeguard abstains"}


def evaluate() -> dict:
    pilot = load(PILOT)
    report = {"status": "experimental_no_model", "pilot_sha256": sha256(PILOT.read_bytes()).hexdigest(),
              "minimum_hosts_per_class_by_split": MIN_PER_CLASS,
              "calibration": None, "test": None, "uncertainty": None, "shap": None,
              "v1_comparison": {"status": "no_v2_model"}}
    if pilot["contract"]["version"] != VERSION:
        raise ValueError("Incompatible photometric feature contract.")
    records = [r for r in pilot["records"] if r["status"] == "matched"]
    hosts = np.asarray([r["tid"] for r in records], dtype=int)
    y = np.asarray([r["label"] for r in records], dtype=int)
    if len(hosts) != len(set(hosts)) or set(hosts) & RESERVED or set(y) - {0, 1}:
        raise ValueError("Expected unique, non-reserved hosts with binary labels.")
    counts = np.bincount(y, minlength=2)
    report["matched_hosts_by_class"] = counts.tolist()
    report["measurement_transfer"] = catalog_transfer(records)
    if counts.min() < sum(MIN_PER_CLASS.values()):
        report["reason"] = "Too few independently labeled hosts for training, calibration, conformal and test."
        save(REPORT, report)
        return report

    x = np.asarray([[r["features"][name] for name in FEATURES] for r in records], dtype=float)
    seed = pilot["contract"]["seed"]
    try:
        splits = grouped_splits(y, hosts, seed)
        if any(np.bincount(y[idx], minlength=2).min() < MIN_PER_CLASS[name] for name, idx in splits.items()):
            raise ValueError("Fixed grouped partitions fail the per-class host counts.")
        train = splits["train"]
        t, c, v, q, test = (splits[key] for key in ("train", "calibration_fit", "calibration_select",
                                                    "conformal", "test"))
        cv = list(StratifiedGroupKFold(4, shuffle=True, random_state=seed).split(x[train], y[train], hosts[train]))
        if any(len(set(y[train[a]])) != 2 or len(set(y[train[b]])) != 2
               or np.intersect1d(hosts[train[a]], hosts[train[b]]).size for a, b in cv):
            raise ValueError("Invalid inner host-group folds.")
    except ValueError as exc:
        report["reason"] = str(exc)
        save(REPORT, report)
        return report

    # Each fold derives availability from its own fitting hosts.
    fixed = np.arange(len(FEATURES)) < 6

    def available_at(indices):
        return np.logical_and.reduce([
            np.isfinite(x[indices[y[indices] == label]]).mean(axis=0) >= .8 for label in (0, 1)
        ])

    masks = [available_at(t[a]) for a, _ in cv]
    available = available_at(t)
    if any(not mask[fixed].all() for mask in [available, *masks]):
        report["reason"] = "Insufficient training coverage of core photometric measurements."
        save(REPORT, report)
        return report
    names = list(np.asarray(FEATURES)[available])
    comparison = []
    for name, prototype, parameters in models(seed):
        if name == "Dummy":
            continue
        fold_train, fold_validation = [], []
        for (a, b), mask in zip(cv, masks, strict=True):
            fold_x = x[:, mask]
            imputer, estimator = fit(prototype, fold_x[t[a]], y[t[a]])
            for fold, idx in ((fold_train, t[a]), (fold_validation, t[b])):
                fold.append(classifier_metrics(
                    y[idx], estimator.predict_proba(imputer.transform(fold_x[idx]))[:, 1]))
        metrics = {key: float(np.mean([r[key] for r in fold_validation]))
                   for key, value in fold_validation[0].items() if isinstance(value, float)}
        train_ap = float(np.mean([r["pr_auc"] for r in fold_train]))
        comparison.append(({"model": name, "parameters": parameters, "cv": metrics,
                            "cv_train_pr_auc": train_ap, "cv_pr_auc_gap": train_ap - metrics["pr_auc"]}, prototype))
    chosen, prototype = max(comparison, key=lambda pair: pair[0]["cv"]["pr_auc"])
    x = x[:, available]
    imputer, estimator = fit(prototype, x[t], y[t])
    filled = imputer.transform(x)

    def raw(idx):
        return estimator.predict_proba(filled[idx])[:, 1]

    candidates = calibrators(raw(c), y[c])
    scores = {name: calibration_metrics(y[v], calibrated(mapping, raw(v)))
              for name, mapping in candidates.items()}
    mapping = candidates[min(scores, key=lambda name: scores[name]["log_loss"])]
    threshold = conformal_threshold(y[q], calibrated(mapping, raw(q)), hosts[q])
    lower, upper = np.nanquantile(x[t], [.005, .995], axis=0)
    p = calibrated(mapping, raw(test))
    sets = prediction_sets(p, threshold)
    covered = sets[np.arange(len(test)), y[test]]
    missing = ~np.isfinite(x[test])
    out = ((x[test] < lower) | (x[test] > upper)).any(axis=1) | missing[:, :6].any(axis=1)
    out |= missing.sum(axis=1) > 2
    accepted = (sets.sum(axis=1) == 1) & ~out
    correct = (p >= .5) == y[test]
    coverage_curve = []
    for margin in (0, .1, .2, .3, .4):
        keep = accepted & (abs(p - .5) >= margin)
        coverage_curve.append({"minimum_probability_margin": margin, "coverage": float(keep.mean()),
                               "accuracy": float(correct[keep].mean()) if keep.any() else None})

    import shap

    rng = np.random.default_rng(seed)
    background = filled[rng.choice(t, min(24, len(t)), replace=False)]
    explainer = shap.Explainer(lambda a: calibrated(mapping, estimator.predict_proba(a)[:, 1]),
                               background, algorithm="permutation", feature_names=names, seed=seed)
    explained = test[:20]
    values = explainer(filled[explained], max_evals=8 * (2 * len(names) + 1), silent=True)
    explanations = {"mean_absolute_shap": dict(zip(names, np.abs(values.values).mean(axis=0).tolist(), strict=True)),
                    "examples": [{"tid": int(hosts[idx]), "base": float(values.base_values[i]),
                                  "contributions": dict(zip(names, values.values[i].tolist(), strict=True)),
                                  "imputed_features": [name for name, val in zip(names, x[idx], strict=True)
                                                       if not np.isfinite(val)]} for i, idx in enumerate(explained)]}
    output = Path("models/photometric_v2") / report["pilot_sha256"][:12]
    output.mkdir(parents=True, exist_ok=True)
    if isinstance(estimator, XGBClassifier):
        artifact = output / "model.ubj"
        estimator.save_model(artifact)
    else:
        artifact = output / "model.skops"
        skops.io.dump(estimator, artifact)
    save(output / "experimental_manifest.json", {
        "status": "experimental_offline_only", "contract": pilot["contract"], "features": names,
        "model": chosen, "artifact": artifact.name, "artifact_sha256": sha256(artifact.read_bytes()).hexdigest(),
        "impute_medians": imputer.statistics_.tolist(), "calibration": mapping, "conformal_threshold": threshold,
        "support_lower": lower.tolist(), "support_upper": upper.tolist(),
        "background": background.tolist(), "pilot_sha256": report["pilot_sha256"],
        "dependencies": {lib: importlib.metadata.version(lib)
                         for lib in ("scikit-learn", "xgboost", "numpy", "skops", "shap")},
    })
    report.update(status="experimental_evaluated", features=names, selected=chosen,
                  comparison=[entry for entry, _ in comparison],
                  splits={key: hosts[idx].tolist() for key, idx in splits.items()},
                  calibration={"selection": scores, "selected": mapping["kind"],
                               "test_raw": calibration_metrics(y[test], raw(test)),
                               "test_calibrated": calibration_metrics(y[test], p),
                               "test_reliability": reliability(y[test], p)},
                  test=classifier_metrics(y[test], p),
                  test_group_bootstrap_95=group_intervals(y[test], p, hosts[test], seed),
                  uncertainty={"host_conformal_coverage": float(covered.mean()), "out_of_domain": int(out.sum()),
                               "conformal_threshold": threshold, "accepted": int(accepted.sum()),
                               "prediction_coverage": float(accepted.mean()),
                               "abstention_rate": float((~accepted).mean()),
                               "accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else None,
                               "accuracy_by_coverage": coverage_curve},
                  shap=explanations, model_directory=output.as_posix(),
                  v1_comparison=fair_comparison([records[i] for i in test], y[test], p, accepted))
    save(REPORT, report)
    return report


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    result = evaluate()
    print(result["status"], result.get("reason", result.get("selected")))

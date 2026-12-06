"""Train and evaluate transit classifiers with host-disjoint splits."""

import argparse
import importlib.metadata
from hashlib import sha256
from pathlib import Path

import numpy as np
import skops.io
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .calibration import calibrated, calibrators, calibration_metrics, conformal_threshold, prediction_sets
from .dataset import cohort, snapshot, workspace_path, write_json
from .evaluation import classifier_metrics, group_intervals
from .features import CONTRACT, measured_matrix
from .inference import TRUSTED_SKOPS_TYPES


def grouped_splits(y: np.ndarray, hosts: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = [valid for _, valid in splitter.split(np.zeros(len(y)), y, hosts)]
    splits = dict(zip(("train", "calibration_fit", "calibration_select", "conformal", "test"),
                      (np.concatenate(folds[:6]), *folds[6:]), strict=True))
    seen: set[int] = set()
    for indices in splits.values():
        groups = set(hosts[indices])
        if seen & groups or len(np.unique(y[indices])) != 2:
            raise ValueError("Grouped split is overlapping or lacks one of the classes.")
        seen |= groups
    return splits


def models(seed: int):
    yield "Dummy", DummyClassifier(strategy="prior"), {}
    for c in (.1, 1., 10.):
        yield "Logistic", make_pipeline(StandardScaler(), LogisticRegression(
            C=c, class_weight="balanced", max_iter=1000, random_state=seed)), {"C": c}
    for depth in (5, None):
        yield "Random forest", RandomForestClassifier(
            n_estimators=120, max_depth=depth, min_samples_leaf=4, class_weight="balanced",
            random_state=seed, n_jobs=2), {"max_depth": depth}
    for depth in (2, 4):
        yield ("XGBoost", XGBClassifier(n_estimators=120, max_depth=depth, learning_rate=.08,
                                        n_jobs=2, random_state=seed, tree_method="hist"),
               {"max_depth": depth})


def _fit(model, x, y):
    weights = {"sample_weight": compute_sample_weight("balanced", y)} if isinstance(model, XGBClassifier) else {}
    return model.fit(x, y, **weights)


def train(cache: Path, model_dir: Path, report_dir: Path, seed: int = 42,
          reserved: set[int] | None = None) -> dict:
    from .benchmark import EB_TIC, UNRESOLVED_TIC
    from .evaluation import write_figures
    from .explainability import write_explanations

    model_dir, report_dir = workspace_path(model_dir), workspace_path(report_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    raw, source = snapshot(cache)
    data, quality = cohort(raw, set(reserved or ()) | {EB_TIC, UNRESOLVED_TIC})
    x, y, hosts = measured_matrix(data), data["label"].to_numpy(), data["tid"].to_numpy()
    splits = grouped_splits(y, hosts, seed)
    assignment = data[["tid", "toi"]].copy()
    for name, indices in splits.items():
        assignment.loc[indices, "split"] = name
    assignment.to_csv(report_dir / "split_assignments.csv", index=False)
    t, c, v, q, test = (splits[key] for key in ("train", "calibration_fit", "calibration_select",
                                                "conformal", "test"))
    cv = list(StratifiedGroupKFold(4, shuffle=True, random_state=seed).split(x[t], y[t], hosts[t]))
    comparison = {}
    for name, prototype, params in models(seed):
        fold_values, train_values = [], []
        for train_fold, valid_fold in cv:
            a, b = t[train_fold], t[valid_fold]
            if np.intersect1d(hosts[a], hosts[b]).size:
                raise ValueError("Host leakage in cross-validation.")
            fitted = _fit(clone(prototype), x[a], y[a])
            fold_values.append(classifier_metrics(y[b], fitted.predict_proba(x[b])[:, 1]))
            train_values.append(classifier_metrics(y[a], fitted.predict_proba(x[a])[:, 1]))
        scalars = [metric for metric, value in fold_values[0].items() if isinstance(value, float)]
        row = {"parameters": params, "validation": {metric: {
                   "mean": float(np.mean([fold[metric] for fold in fold_values])),
                   "std": float(np.std([fold[metric] for fold in fold_values], ddof=1))}
                   for metric in scalars},
               "train_pr_auc_mean": float(np.mean([fold["pr_auc"] for fold in train_values]))}
        score = row["validation"]["pr_auc"]["mean"]
        if name not in comparison or score > comparison[name][0]["validation"]["pr_auc"]["mean"]:
            comparison[name] = (row, prototype)
    selected = max(comparison, key=lambda name: comparison[name][0]["validation"]["pr_auc"]["mean"])
    fitted = _fit(clone(comparison[selected][1]), x[t], y[t])
    raw_prob = lambda idx: fitted.predict_proba(x[idx])[:, 1]
    calibrations = calibrators(raw_prob(c), y[c])
    validation = {name: calibration_metrics(y[v], calibrated(cal, raw_prob(v)))
                  for name, cal in calibrations.items()}
    chosen = min(validation, key=lambda name: validation[name]["log_loss"])
    calibration = calibrations[chosen]
    probability = lambda idx: calibrated(calibration, raw_prob(idx))
    threshold = conformal_threshold(y[q], probability(q), hosts[q])
    lower, upper = np.quantile(x[t], [.005, .995], axis=0)
    test_p = probability(test)
    sets = prediction_sets(test_p, threshold)
    in_domain = ((x[test] >= lower) & (x[test] <= upper)).all(axis=1)
    accepted = (sets.sum(axis=1) == 1) & in_domain
    coverage = sets[np.arange(len(test)), y[test]]
    group_coverage = [bool(coverage[hosts[test] == host].all()) for host in np.unique(hosts[test])]

    # Save only data-only XGBoost or safe sklearn serialization. Calibration is numeric JSON.
    if isinstance(fitted, XGBClassifier):
        name = "model.ubj"
        fitted.save_model(model_dir / name)
    else:
        name = "model.skops"
        skops.io.dump(fitted, model_dir / name)
        if set(skops.io.get_untrusted_types(file=model_dir / name)) - TRUSTED_SKOPS_TYPES.get(selected, set()):
            raise ValueError("Selected model contains unexpected serialization types.")
    rng = np.random.default_rng(seed)
    background = x[rng.choice(t, min(24, len(t)), replace=False)]
    manifest = {"version": f"{source['version']}-{seed}", "dataset": source, "feature_contract": CONTRACT,
                "model": selected, "artifact": name, "artifact_sha256": sha256((model_dir / name).read_bytes()).hexdigest(),
                "calibration": calibration, "conformal_alpha": .1, "conformal_threshold": threshold,
                "support_lower": lower.tolist(), "support_upper": upper.tolist(), "background": background.tolist(),
                "training": {"seed": seed, "model_parameters": comparison[selected][0]["parameters"],
                             "selection_metric": "grouped CV average precision (PR-AUC)",
                             "calibration_selection_metric": "calibration-selection log loss",
                             "reserved_tics": quality["reserved_tics"]},
                "dependencies": {lib: importlib.metadata.version(lib) for lib in
                                 ("scikit-learn", "xgboost", "numpy", "skops", "shap")}}
    report = {"dataset": source, "quality": quality, "selected": selected, "model_version": manifest["version"],
              "split": {key: {"rows": len(idx), "hosts": len(set(hosts[idx])),
                              "positives": int(y[idx].sum())} for key, idx in splits.items()},
              "comparison": {key: val[0] for key, val in comparison.items()}, "calibration_selected": chosen,
              "calibration_validation": validation,
              "test_calibration": {"uncalibrated": calibration_metrics(y[test], raw_prob(test)),
                                   "selected": calibration_metrics(y[test], test_p)},
              "test": classifier_metrics(y[test], test_p),
              "test_group_bootstrap_95": group_intervals(y[test], test_p, hosts[test], seed),
              "uncertainty": {"test_marginal_coverage": float(coverage.mean()),
                              "test_host_simultaneous_coverage": float(np.mean(group_coverage)),
                              "test_out_of_support": int((~in_domain).sum()), "test_accepted": int(accepted.sum()),
                              "test_abstained": int((~accepted).sum()),
                              "test_accepted_error": float(np.mean((test_p[accepted] >= .5) != y[test][accepted]))
                              if accepted.any() else None, "conformal_threshold": threshold}}

    # A learning curve uses only an inner training split, never the outer held-out data.
    a, b = (t[indices] for indices in cv[0])
    permuted = rng.permutation(np.unique(hosts[a]))
    learning = []
    for fraction in (.25, .5, 1.):
        included = a[np.isin(hosts[a], permuted[:max(1, int(len(permuted) * fraction))])]
        if np.unique(y[included]).size == 2:
            learner = _fit(clone(comparison[selected][1]), x[included], y[included])
            learning.append({"rows": len(included),
                             "train_pr_auc": classifier_metrics(y[included], learner.predict_proba(x[included])[:, 1])["pr_auc"],
                             "validation_pr_auc": classifier_metrics(y[b], learner.predict_proba(x[b])[:, 1])["pr_auc"]})
    report["learning_curve"] = learning
    write_json(model_dir / "manifest.json", manifest)
    write_json(report_dir / "evaluation.json", report)
    write_json(model_dir / "evaluation.json", report)
    write_figures(raw, data, x[t], y[t], y[test], raw_prob(test), test_p, report, report_dir / "figures")
    write_explanations(fitted, manifest, x[test], y[test], report_dir)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/cache/ml"))
    parser.add_argument("--models", type=Path, default=Path("models/trained"))
    parser.add_argument("--reports", type=Path, default=Path("reports/ml"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-tic", type=int, action="append", default=[])
    args = parser.parse_args()
    result = train(args.cache, args.models, args.reports, args.seed, set(args.exclude_tic))
    print(result["dataset"]["version"], result["quality"]["cohort_labels"], result["selected"], result["test"])


"""Classification metrics, group bootstrap intervals, and diagnostic plots."""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, matthews_corrcoef, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)

from .calibration import reliability
from .features import ARCHIVE_FIELDS, FEATURES


def classifier_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    pred = p >= .5
    return {"accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)), "roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)), "mcc": float(matthews_corrcoef(y, pred)),
            "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
            "per_class": classification_report(y, pred, labels=[0, 1],
                                               target_names=["false_positive", "planet_like"],
                                               zero_division=0, output_dict=True)}


def group_intervals(y: np.ndarray, p: np.ndarray, hosts: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(hosts == host) for host in np.unique(hosts)]
    scores = []
    for _ in range(250):
        indices = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if len(np.unique(y[indices])) == 2:
            scores.append((average_precision_score(y[indices], p[indices]), roc_auc_score(y[indices], p[indices]),
                           balanced_accuracy_score(y[indices], p[indices] >= .5)))
    return {"replicates": len(scores), **dict(zip(("pr_auc", "roc_auc", "balanced_accuracy"),
            np.quantile(scores, [.025, .975], axis=0).T.tolist(), strict=True))}


def write_figures(raw, cohort, x, y, test_y, uncal, calibrated, report: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    blue, orange = "#185c80", "#ab4922"

    def plot(title):
        fig = Figure(figsize=(7.2, 4), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.set_title(title)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        return fig, ax

    def save(fig, name):
        fig.savefig(directory / f"{name}.png", dpi=220)

    fig, ax = plot("NASA TOI dispositions before cohort selection")
    counts = raw["tfopwg_disp"].fillna("missing").value_counts()
    ax.bar(counts.index, counts.values, color=blue)
    ax.set_ylabel("Catalog rows")
    save(fig, "01_class_distribution")
    fig, ax = plot("Missing raw transit measurements")
    ax.bar(list(ARCHIVE_FIELDS), raw[list(ARCHIVE_FIELDS)].isna().mean() * 100, color=orange)
    ax.set_ylabel("Missing rows (%)")
    save(fig, "02_missing_values")
    fig = Figure(figsize=(10.2, 3.5), layout="constrained")
    FigureCanvasAgg(fig)
    for i, ax in enumerate(fig.subplots(1, 3)):
        for label, name, color in [(0, "FP", orange), (1, "CP/KP", blue)]:
            ax.hist(x[y == label, i], bins=26, alpha=.55, density=True, color=color, label=name)
        ax.set_xlabel(FEATURES[i])
    fig.axes[0].set_ylabel("Training density")
    fig.axes[-1].legend(frameon=False)
    save(fig, "03_feature_distribution")
    fig, ax = plot("Training feature Pearson correlations")
    corr = ax.imshow(np.corrcoef(x.T), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(3), FEATURES, rotation=20, ha="right")
    ax.set_yticks(range(3), FEATURES)
    fig.colorbar(corr, ax=ax)
    save(fig, "04_feature_correlation")
    fig, ax = plot("Host-grouped cross-validation")
    for i, (name, row) in enumerate(report["comparison"].items()):
        ap = row["validation"]["pr_auc"]
        ax.errorbar(ap["mean"], i, xerr=ap["std"], fmt="o", color=blue)
    ax.set_yticks(range(len(report["comparison"])), list(report["comparison"]))
    ax.set_xlabel("Average precision (mean ± fold SD)")
    save(fig, "05_model_comparison")
    fig, ax = plot("Untouched test set confusion matrix")
    counts = report["test"]["confusion"]
    ax.imshow(counts, cmap="Blues")
    for i, row in enumerate(counts):
        for j, count in enumerate(row):
            ax.text(j, i, str(count), ha="center", va="center",
                    color="white" if count > max(map(max, counts)) * .6 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["FP", "planet-like"],
           yticklabels=["FP", "planet-like"], xlabel="Predicted", ylabel="Catalog label")
    save(fig, "06_confusion_matrix")
    for filename, title, method, reverse, xlab, ylab in [
        ("07_roc", "Receiver operating characteristic", roc_curve, False, "False-positive rate", "True-positive rate"),
        ("08_precision_recall", "Precision–recall", precision_recall_curve, True, "Recall", "Precision")
    ]:
        fig, ax = plot(title + " on untouched test hosts")
        for name, p in (("Uncalibrated", uncal), ("Selected calibration", calibrated)):
            a, b, _ = method(test_y, p)
            ax.plot(b if reverse else a, a if reverse else b, label=name)
        ax.set(xlabel=xlab, ylabel=ylab)
        ax.legend(frameon=False)
        save(fig, filename)
    fig, ax = plot("Reliability on untouched test hosts")
    ax.plot([0, 1], [0, 1], ls="--", color="#888888")
    for name, p in (("Uncalibrated", uncal), ("Selected calibration", calibrated)):
        bins = reliability(test_y, p)
        ax.plot([r["forecast"] for r in bins], [r["observed"] for r in bins], "-o", label=name)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed positive fraction")
    ax.legend(frameon=False)
    save(fig, "09_reliability")
    fig, ax = plot("Learning curve within training hosts")
    for key, label in (("train_pr_auc", "Training"), ("validation_pr_auc", "Inner validation")):
        curve = report["learning_curve"]
        ax.plot([r["rows"] for r in curve], [r[key] for r in curve], "-o", label=label)
    ax.set(xlabel="Fitted rows (whole host groups)", ylabel="Average precision")
    ax.legend(frameon=False)
    save(fig, "10_learning_curve")


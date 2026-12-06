"""Exact three-feature SHAP explanations on the calibrated probability scale."""

from pathlib import Path

import numpy as np

from .calibration import calibrated
from .dataset import write_json
from .features import FEATURES


def explain(model, manifest: dict, matrix: np.ndarray):
    import shap

    probability = lambda x: calibrated(manifest["calibration"], model.predict_proba(x)[:, 1])
    explainer = shap.Explainer(probability, np.asarray(manifest["background"]), algorithm="exact",
                               feature_names=list(FEATURES))
    return explainer(matrix)


def write_explanations(model, manifest: dict, test_x: np.ndarray, test_y: np.ndarray, directory: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    indices = np.random.default_rng(42).choice(len(test_y), min(80, len(test_y)), replace=False)
    values = explain(model, manifest, test_x[indices])
    figures = directory / "figures"
    shap.plots.bar(values, show=False)
    plt.savefig(figures / "11_shap_importance.png", dpi=220, bbox_inches="tight")
    plt.close()
    shap.plots.beeswarm(values, show=False)
    plt.savefig(figures / "12_shap_beeswarm.png", dpi=220, bbox_inches="tight")
    plt.close()
    examples = {}
    for label in (0, 1):
        candidates = np.flatnonzero(test_y[indices] == label)
        if candidates.size:
            picked = candidates[0]
            row = values[picked]
            shap.plots.waterfall(row, show=False)
            plt.savefig(figures / f"13_shap_waterfall_class_{label}.png", dpi=220, bbox_inches="tight")
            plt.close()
            examples[str(label)] = {"base_probability": float(row.base_values),
                                    "contributions": dict(zip(FEATURES, row.values.tolist(), strict=True)),
                                    "explained_probability": float(row.base_values + row.values.sum())}
    write_json(directory / "explanations.json", {"scope": "associations on calibrated probability scale",
              "test_examples_explained": len(indices),
              "mean_absolute_shap": dict(zip(FEATURES, np.mean(abs(values.values), axis=0).tolist(), strict=True)),
              "examples": examples})


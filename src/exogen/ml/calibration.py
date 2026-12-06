"""Numerical probability calibrators and host-block conformal sets."""

import numpy as np
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


def clipped(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)


def calibrators(prob: np.ndarray, labels: np.ndarray) -> dict:
    sigmoid = LogisticRegression(C=10).fit(logit(clipped(prob))[:, None], labels)
    models = {"uncalibrated": {"kind": "uncalibrated"},
              "sigmoid": {"kind": "sigmoid", "slope": float(sigmoid.coef_[0, 0]),
                          "intercept": float(sigmoid.intercept_[0])}}
    if min(np.bincount(labels)) >= 40 and np.unique(prob).size >= 20:
        isotonic = IsotonicRegression(out_of_bounds="clip").fit(prob, labels)
        models["isotonic"] = {"kind": "isotonic", "x": isotonic.X_thresholds_.tolist(),
                              "y": isotonic.y_thresholds_.tolist()}
    return models


def calibrated(model: dict, probability: np.ndarray) -> np.ndarray:
    match model["kind"]:
        case "uncalibrated":
            return clipped(probability)
        case "sigmoid":
            return clipped(expit(model["slope"] * logit(clipped(probability)) + model["intercept"]))
        case "isotonic":
            return clipped(np.interp(probability, model["x"], model["y"]))
    raise ValueError("Unknown calibration method.")


def reliability(y: np.ndarray, prob: np.ndarray) -> list[dict]:
    ids = np.minimum((prob * 10).astype(int), 9)
    return [{"n": int(keep.sum()), "forecast": float(np.mean(prob[keep])),
             "observed": float(np.mean(y[keep]))}
            for k in range(10) if (keep := ids == k).any()]


def calibration_metrics(y: np.ndarray, prob: np.ndarray) -> dict:
    return {"brier": float(brier_score_loss(y, prob)), "log_loss": float(log_loss(y, clipped(prob), labels=[0, 1])),
            "ece": sum(row["n"] / len(y) * abs(row["forecast"] - row["observed"])
                       for row in reliability(y, prob))}


def conformal_threshold(y: np.ndarray, prob: np.ndarray, hosts: np.ndarray, alpha: float = .1) -> float:
    errors = np.where(y == 1, 1 - prob, prob)
    _, group = np.unique(hosts, return_inverse=True)
    maxima = np.zeros(group.max() + 1)
    np.maximum.at(maxima, group, errors)
    rank = int(np.ceil((len(maxima) + 1) * (1 - alpha)))
    return float(np.partition(maxima, rank - 1)[rank - 1]) if rank <= len(maxima) else 1.


def prediction_sets(p: np.ndarray, threshold: float) -> np.ndarray:
    return np.column_stack((p <= threshold, 1 - p <= threshold))


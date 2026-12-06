"""Safe local model loading and explicit domain-aware candidate predictions."""

import argparse
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from exogen.astronomy.detection_models import Candidate
from exogen.astronomy.models import Record

from . import MODEL_DIRECTORY
from .calibration import calibrated, prediction_sets
from .dataset import workspace_path
from .features import CONTRACT, FEATURES, TransitMeasurements, from_candidate, input_matrix

CLASS_NAMES = ("false_positive", "planet_like")
TRUSTED_SKOPS_TYPES = {"Random forest": {"sklearn.tree._tree.Tree"}}


class Prediction(Record):
    status: Literal["prediction", "abstained", "insufficient_ml_evidence"]
    predicted_class: str | None = None
    planet_like_probability: float | None = Field(default=None, ge=0, le=1)
    entropy_bits: float | None = Field(default=None, ge=0, le=1)
    conformal_set: tuple[str, ...] = ()
    feature_completeness: float = Field(ge=0, le=1)
    out_of_distribution: bool | None = None
    abstained: bool
    reasons: tuple[str, ...]
    explanation: dict[str, float] = Field(default_factory=dict)
    explanation_base_probability: float | None = None
    model_version: str | None = None
    limitations: tuple[str, ...] = (
        "Probability concerns CP/KP versus FP within the labeled TESS TOI cohort.",
        "Catalog selection and measurement methods limit generalization.",
        "SHAP values describe model associations and do not identify astrophysical causes.",
        "ML reuses photometric evidence and cannot confirm or override scientific verification.",
    )


def load_model(directory: Path):
    directory = workspace_path(directory)
    manifest = (directory / "manifest.json").resolve()
    if manifest.parent != directory:
        raise ValueError("Unexpected model manifest path.")
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if meta["feature_contract"] != json.loads(json.dumps(CONTRACT)):
        raise ValueError("Incompatible feature contract.")
    if meta["model"] not in {"Dummy", "Logistic", "Random forest", "XGBoost"}:
        raise ValueError("Unknown estimator family.")
    expected = "model.ubj" if meta["model"] == "XGBoost" else "model.skops"
    artifact = (directory / expected).resolve()
    if artifact.parent != directory or meta["artifact"] != expected:
        raise ValueError("Unexpected model artifact path.")
    if sha256(artifact.read_bytes()).hexdigest() != meta["artifact_sha256"]:
        raise ValueError("Model artifact digest mismatch.")
    package = "xgboost" if expected.endswith(".ubj") else "scikit-learn"
    if meta["dependencies"][package] != importlib.metadata.version(package):
        raise ValueError("Model was trained with a different estimator library version.")
    if package == "xgboost":
        from xgboost import XGBClassifier

        model = XGBClassifier(n_jobs=2)
        model.load_model(artifact)
    else:
        import skops.io

        declared = set(skops.io.get_untrusted_types(file=artifact))
        if declared - TRUSTED_SKOPS_TYPES.get(meta["model"], set()):
            raise ValueError("Unexpected serialized model types.")
        model = skops.io.load(artifact, trusted=sorted(declared))
        if meta["model"] == "Random forest":
            model.set_params(n_jobs=1)
    return model, meta


def predict(measurements: TransitMeasurements, model_dir: Path = MODEL_DIRECTORY,
            *, explain_prediction: bool = True) -> Prediction:
    values = (measurements.period_days, measurements.depth_ppm, measurements.duration_hours)
    completeness = sum(v is not None for v in values) / len(values)
    matrix = input_matrix(measurements)
    if not np.isfinite(matrix).all():
        return Prediction(status="insufficient_ml_evidence", feature_completeness=completeness,
                          abstained=True, reasons=("Missing or physically invalid period, depth or duration.",))
    try:
        model, meta = load_model(model_dir)
    except (OSError, ValueError, ImportError, KeyError, TypeError) as exc:
        return Prediction(status="insufficient_ml_evidence", feature_completeness=completeness,
                          abstained=True, reasons=(f"Trusted compatible model unavailable ({type(exc).__name__}).",))
    if measurements.mission != "TESS" or measurements.origin != "nasa_toi":
        return Prediction(status="insufficient_ml_evidence", feature_completeness=completeness,
                          abstained=True, out_of_distribution=True, model_version=meta["version"],
                          reasons=("Model is calibrated for NASA TOI measurements only; other missions or single-sector "
                                   "EXOGEN BLS measurements have unvalidated measurement transfer.",))
    outside = bool(((matrix < meta["support_lower"]) | (matrix > meta["support_upper"])).any())
    if outside:
        return Prediction(status="abstained", feature_completeness=completeness, abstained=True,
                          out_of_distribution=True, model_version=meta["version"],
                          reasons=("Transformed features fall outside the central training support box.",))
    p = float(calibrated(meta["calibration"], model.predict_proba(matrix)[:, 1])[0])
    selected = tuple(label for label, member in zip(
        CLASS_NAMES, prediction_sets(np.array([p]), meta["conformal_threshold"])[0], strict=True) if member)
    entropy = float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))
    values, base = {}, None
    if explain_prediction:
        from .explainability import explain

        local = explain(model, meta, matrix)[0]
        values = dict(zip(FEATURES, local.values.tolist(), strict=True))
        base = float(local.base_values)
    abstain = len(selected) != 1
    return Prediction(status="abstained" if abstain else "prediction",
                      predicted_class=None if abstain else selected[0], planet_like_probability=p,
                      entropy_bits=entropy, conformal_set=selected, feature_completeness=completeness,
                      out_of_distribution=False, abstained=abstain, model_version=meta["version"],
                      reasons=("Host-block conformal set is not a singleton.",) if abstain else (),
                      explanation=values, explanation_base_probability=base)


def compare_to_science(prediction: Prediction, disposition: str) -> str:
    """Describe disagreement while leaving the independently computed disposition intact."""
    if prediction.abstained:
        return "insufficient_ml_evidence"
    expected = {"planet_like_candidate": "planet_like", "suspected_false_positive": "false_positive"}
    if disposition not in expected:
        return "science_inconclusive"
    return "agreement_not_independent" if prediction.predicted_class == expected[disposition] else "conflict"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detection", required=True, type=Path)
    parser.add_argument("--models", type=Path, default=MODEL_DIRECTORY)
    args = parser.parse_args()
    document = json.loads(workspace_path(args.detection).read_text(encoding="utf-8"))
    if document.get("best") is None:
        result = Prediction(status="insufficient_ml_evidence", feature_completeness=0, abstained=True,
                            reasons=("No screened transit candidate.",))
    else:
        result = predict(from_candidate(Candidate.model_validate(document["best"]),
                                       document["metadata"]["mission"]), args.models)
    print(result.model_dump_json(indent=2))


"""Read-only catalog of research artifacts and session-derived plot data."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
from pydantic import BaseModel

DEMO = "4d17e08aa2df"
ID = re.compile(r"[a-f0-9]{12}")
REPORTS = ("research_report.md", "research_report.json", "decision_trace.json", "evidence_ledger.json",
           "hypotheses.json")
TOOLS = ("odd_even", "secondary_eclipse", "stellar_variability", "noise_analysis", "harmonics",
         "robustness", "transit_consistency")
ML_NAMES = {
    "01_class_distribution.png", "05_model_comparison.png", "06_confusion_matrix.png",
    "07_roc.png", "08_precision_recall.png", "09_reliability.png", "11_shap_importance.png",
    "12_shap_beeswarm.png", "13_shap_waterfall_class_0.png", "13_shap_waterfall_class_1.png",
}


class Session(BaseModel):
    id: str
    target: str
    created_at: datetime
    provider: str
    assessment: str | None
    runtime: float
    tool_calls: int
    status: str
    mode: str
    sector: int | None = None
    tic: int | None = None


def inside(root: Path, path: Path) -> Path:
    path = path.resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise LookupError("Artifact unavailable.")
    return path


def document(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class Archive:
    def __init__(self, root: Path):
        self.root = root
        self.sources = (root / "reports/ml_v2/agent", root / "reports/agent", root / "reports/dashboard/live")

    def directory(self, identifier: str) -> Path:
        if not ID.fullmatch(identifier):
            raise LookupError("Unknown research session.")
        for base in self.sources:
            path = base / identifier
            resolved = path.resolve()
            if resolved == base.resolve() / identifier and resolved.is_relative_to(self.root) and path.is_dir():
                return path
        raise LookupError("Unknown research session.")

    def known_file(self, path: Path) -> Path:
        return inside(self.root, path)

    def report(self, directory: Path) -> dict:
        return document(inside(directory, directory / "research_report.json"))

    def summary(self, directory: Path) -> Session:
        report = self.report(directory)
        modified = (directory / "research_report.json").stat().st_mtime
        return Session(
            id=directory.name, target=report["target"], created_at=datetime.fromtimestamp(modified, timezone.utc),
            provider=report["provider"], assessment=report["blind_assessment"],
            runtime=report["elapsed_seconds"], tool_calls=report["tool_calls"], status=report["stopping_reason"],
            mode="archived", sector=report.get("sector"), tic=report.get("tic_id"),
        )

    def list(self) -> list[Session]:
        responses = {}
        for base in self.sources:
            if not base.exists():
                continue
            for path in base.iterdir():
                if path.name in responses or not ID.fullmatch(path.name) or path.resolve() != base.resolve() / path.name:
                    continue
                try:
                    responses[path.name] = self.summary(path)
                except (LookupError, OSError, ValueError, KeyError):
                    continue
        return sorted(responses.values(), key=lambda row: row.created_at, reverse=True)

    def artifacts(self, directory: Path) -> dict[str, Path]:
        candidates = {name: directory / name for name in REPORTS}
        candidates.update({f"{name}.json": directory / "artifacts" / f"{name}.json" for name in TOOLS})
        candidates["blind_detection.json"] = directory / "artifacts/blind_detection.json"
        files = {}
        for label, path in candidates.items():
            try:
                files[label] = inside(directory, path)
            except LookupError:
                continue
        if directory.name == DEMO:
            for sub in ("", "detection", "verification"):
                base = self.root / "reports/figures" / sub
                if base.is_dir():
                    for path in base.glob("*.png"):
                        try:
                            files[f"{sub or 'photometry'}-{path.name}"] = inside(base, path)
                        except LookupError:
                            continue
        return files

    def chart(self, directory: Path, kind: str) -> dict:
        report = self.report(directory)
        provenance = "Session photometry and measured BLS solution"
        if kind == "periodogram":
            path = inside(directory, directory / "artifacts/bls_periodogram.npz")
            with np.load(path, allow_pickle=False) as values:
                return {"x": values["periods_days"].tolist(), "y": values["power"].tolist(),
                        "x_label": "Trial period (d)", "y_label": "Weighted BLS log likelihood gain",
                        "provenance": "EXOGEN blind weighted BLS periodogram"}
        if kind == "raw":
            artifacts = directory / "artifacts"
            if directory.name == DEMO:
                artifacts = self.root / "reports/agent/f2bb11c6f628/artifacts"
            trusted_root = self.root if directory.name == DEMO else directory
            metadata = document(inside(trusted_root, artifacts / "raw_metadata.json"))
            if (metadata.get("tic_id"), metadata.get("sector")) != (report.get("tic_id"), report.get("sector")):
                raise LookupError("Photometry does not match the session identity.")
            with np.load(inside(trusted_root, artifacts / "raw.npz"), allow_pickle=False) as raw:
                time, flux, error = raw["time"], raw["flux"], raw["flux_error"]
            finite = np.isfinite(time) & np.isfinite(flux) & np.isfinite(error)
            return {"x": time[finite].tolist(), "y": flux[finite].tolist(), "error": error[finite].tolist(),
                    "x_label": "Time (offset BJD TDB)", "y_label": f"{metadata['flux_column']} ({metadata['flux_unit']})",
                    "provenance": metadata["product_uri"]}
        if kind not in ("cleaned", "detrended", "folded", "model"):
            raise LookupError("Interactive samples are unavailable.")
        directory_root = directory / "artifacts/processed"
        candidate_files = sorted(directory_root.glob("*.csv"))
        expected = f"tic{report['tic_id']}_sector{report['sector']:02d}.csv" if (
            report.get("tic_id") and report.get("sector")) else ""
        if expected and any(p.name == expected for p in candidate_files):
            path = inside(directory, directory_root / expected)
        elif report.get("tic_id") == 100100827 and report.get("sector") == 2:
            path = self.known_file(self.root / "data/processed/tic100100827_sector02.csv")
            provenance = "WASP-18 TESS SPOC sector 2 cached Phase 2 photometry"
        else:
            raise LookupError("Session photometry is unavailable.")
        with path.open(encoding="utf-8", newline="") as stream:
            records = list(csv.DictReader(stream))
        time = np.array([float(row["time"]) for row in records])
        key, err = ("normalized_flux", "flux_error") if kind == "cleaned" else (
            "detrended_flux", "detrended_flux_error")
        flux = np.array([float(row[key]) for row in records])
        error = np.array([float(row[err]) for row in records])
        result = {"provenance": provenance, "x_label": "Time (BTJD)", "y_label": "Relative flux"}
        if kind in ("folded", "model"):
            detection = report.get("detection")
            if not detection:
                raise LookupError("No fitted transit is available.")
            period = detection["period_days"]
            time = ((time - detection["epoch_offset_days"] + period / 2) % period) / period - .5
            result["x_label"] = "Orbital phase"
            result["period_days"] = period
            blind_path = self.artifacts(directory).get("blind_detection.json")
            blind = document(blind_path) if blind_path else {}
            result["period_interval"] = blind.get("uncertainty", {}).get("interval_95_days")
            if kind == "model":
                width = detection["duration_hours"] / (48 * period)
                result["model_x"] = [-.5, -width, -width, width, width, .5]
                depth = detection["depth_fraction"]
                result["model_y"] = [1, 1, 1-depth, 1-depth, 1, 1]
        return {**result, "x": time.tolist(), "y": flux.tolist(), "error": error.tolist()}

    def machine_learning(self) -> dict:
        payload = {}
        for key, path in {
            "v1": "reports/ml/evaluation.json", "shap": "reports/ml/explanations.json",
            "v2": "reports/ml_v2/pilot.json", "v2_evaluation": "reports/ml_v2/evaluation.json",
        }.items():
            try:
                payload[key] = document(self.known_file(self.root / path))
            except LookupError:
                payload[key] = None
        if payload["v2"]:
            payload["v2"] = {k: payload["v2"][k] for k in ("planned", "attempted", "processed", "matched_classes",
                                                          "outcomes", "missing_features")}
        payload["figures"] = sorted(name for name in ML_NAMES if (self.root / "reports/ml/figures" / name).is_file())
        return payload

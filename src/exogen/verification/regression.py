"""Run the pre-Phase-8 photometric validation with a separate catalog audit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from exogen.ml.dataset import workspace_path

DEVELOPMENT = {
    "WASP-18": "29eb4981653a", "WASP-19": "4c61e6cacc70", "WASP-12": "b64645c0a5cc",
    "HD 189733": "a26365ea223b", "TIC 9727392": "da8fc42da68f",
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_case(case: dict, output: Path, replay: Path | None = None) -> dict:
    directory = output / str(case["tic"])
    directory.mkdir()
    args = [sys.executable, "-m", "exogen.agents.runner", "--target", f"TIC {case['tic']}",
            "--objective", "Blindly detect and investigate periodic dips and competing photometric explanations.",
            "--sector", str(case["sector"]), "--provider", "deterministic", "--skip-reference",
            "--output-dir", str(directory), "--max-tool-calls", "18", "--max-iterations", "20",
            "--max-runtime", "360", "--tool-timeout", "120"]
    source = None
    if case.get("source"):
        source = Path("reports/dashboard/live") / case["source"] / "artifacts"
    elif replay is not None:
        matches = list((replay / str(case["tic"])).glob("*/artifacts"))
        if len(matches) != 1:
            return {**case, "error": "Expected one archived holdout artifact directory."}
        source = matches[0]
    if source is not None:
        basename = f"tic{case['tic']}_sector{case['sector']:02}"
        args += ["--input", str(source / "processed" / f"{basename}.csv"),
                 "--quality-report", str(source / f"{basename}_quality.json")]
    with (directory / "runner.log").open("wb") as log:
        result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=False)
    reports = list(directory.glob("*/research_report.json"))
    if result.returncode or len(reports) != 1:
        return {**case, "error": "Runner did not publish a unique report."}
    path = reports[0]
    session = load(path)
    evidence = path.parent / "artifacts"

    def investigation(name):
        file = evidence / f"{name}.json"
        return load(file)["measurements"] if file.exists() else {}

    detection_file = evidence / "blind_detection.json"
    uncertainty = load(detection_file)["uncertainty"] if detection_file.exists() else {}
    secondary = investigation("secondary_eclipse")
    shape = investigation("transit_consistency")
    summary = {**case, "research_id": session["research_id"], "report": path.as_posix(),
               "detection": session["detection"], "uncertainty": uncertainty,
               "assessment": session["blind_assessment"], "stopping_reason": session["stopping_reason"],
               "shape_profile": shape.get("shape_profile"), "shape_counts": shape.get("shape_counts"),
               "secondary": secondary.get("strongest"), "secondary_phase_coverage": secondary.get("phase_coverage_fraction"),
               "tool_calls": session["tool_calls"], "blind_frozen": session["blind_frozen"]}
    print(case["name"], summary["assessment"], summary["stopping_reason"], flush=True)
    return summary


def compare_reference(result: dict, reference: dict) -> dict:
    candidate = result.get("detection")
    catalog_period = float(reference["period"])
    audit = {"catalog_period_days": catalog_period, "catalog_epoch_btjd": float(reference["bjd0"])}
    if not candidate or not result.get("blind_frozen"):
        return {**audit, "match": "unavailable"}
    ratio = candidate["period_days"] / catalog_period
    phase_error = abs((candidate["epoch_btjd"] - audit["catalog_epoch_btjd"]) / catalog_period
                      - round((candidate["epoch_btjd"] - audit["catalog_epoch_btjd"]) / catalog_period))
    ratios = {"direct": 1., "half_period": .5, "double_period": 2.}
    compatible = next((key for key, value in ratios.items() if abs(ratio / value - 1) <= .005), None)
    return {**audit, "detected_to_catalog_period": ratio, "primary_epoch_phase_difference": phase_error,
            "match": compatible or "unmatched_period"}


def run(output: Path, catalog: Path, workers: int, replay: Path | None = None) -> None:
    output, catalog = workspace_path(output), workspace_path(catalog)
    if replay is not None:
        replay = workspace_path(replay)
    output.mkdir(parents=True)
    known = []
    for name, identifier in DEVELOPMENT.items():
        archive = load(Path("reports/dashboard/live") / identifier / "research_report.json")
        known.append({"name": name, "tic": archive["tic_id"], "sector": archive["sector"],
                      "source": identifier, "cohort": "development"})
    excluded = {case["tic"] for case in known}
    with catalog.open(encoding="utf-8", newline="") as stream:
        heldout = sorted((row for row in csv.DictReader(stream)
                          if "2" in row["sectors"].split(",") and .6 <= float(row["period"]) <= 5
                          and int(row["tess_id"]) not in excluded), key=lambda row: int(row["tess_id"]))
    references = {}
    for row in heldout:
        references.setdefault(int(row["tess_id"]), row)
        if len(references) == 3:
            break
    cases = known + [{"name": f"TIC {tic}", "tic": tic, "sector": 2, "cohort": "held_out_binary"}
                     for tic in references]
    (output / "cohort.json").write_text(json.dumps({"cases": cases, "catalog_sha256": sha256(catalog.read_bytes()).hexdigest()},
                                                  indent=2), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda case: run_case(case, output, replay), cases))
    for result in results:
        if result["tic"] in references:
            result["post_freeze_reference"] = compare_reference(result, references[result["tic"]])
    (output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=Path("data/cache/ml/tess_ebs.csv"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--replay-holdouts", type=Path, help="Reuse photometry from a prior validation directory.")
    options = parser.parse_args()
    run(options.output, options.catalog, options.workers, options.replay_holdouts)

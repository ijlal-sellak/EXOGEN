"""Reserved TESS benchmarks matched against separate public catalog records."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import requests

from .dataset import TAP, WASP18_TIC, snapshot, workspace_path, write_json
from .features import TransitMeasurements, from_candidate

EB_TIC = 9727392
UNRESOLVED_TIC = 17361
EB_URL = ("https://archive.stsci.edu/hlsps/tess-ebs/"
          "hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv")
PS_QUERY = ("select tic_id,pl_name,pl_orbper,disc_refname from ps where default_flag=1 "
            "and tic_id in ('TIC 100100827','TIC 17361')")


def select_examples(frame: pd.DataFrame) -> list[dict]:
    targets = ((WASP18_TIC, "185.01"), (EB_TIC, "236.01"), (UNRESOLVED_TIC, "3127.01"))
    return [dict(row.to_dict()) for tic, toi in targets
            for _, row in frame.loc[frame["tid"].eq(tic) & frame["toi"].eq(toi)].iterrows()]


def run(cache: Path, directory: Path, models: Path, detection: Path, refresh: bool = False) -> dict:
    from exogen.astronomy.detection_models import Candidate
    from .inference import predict

    cache, directory = workspace_path(cache), workspace_path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    raw, _ = snapshot(cache)
    files = {"tess_ebs.csv": (EB_URL, None), "benchmark_ps.json": (TAP, {"query": PS_QUERY, "format": "json"})}
    for name, (url, params) in files.items():
        destination = cache / name
        if refresh or not destination.exists():
            response = requests.get(url, params=params, timeout=(12, 90))
            response.raise_for_status()
            destination.write_bytes(response.content)
    planets = json.loads((cache / "benchmark_ps.json").read_text(encoding="utf-8"))
    ebs = pd.read_csv(cache / "tess_ebs.csv")
    examples = []
    for row in select_examples(raw):
        tic = int(row["tid"])
        value = TransitMeasurements(mission="TESS", origin="nasa_toi", period_days=row["pl_orbper"],
                                    depth_ppm=row["pl_trandep"], duration_hours=row["pl_trandurh"])
        result = predict(value, models)
        if tic == EB_TIC:
            match = ebs.loc[ebs["tess_id"].eq(tic) & ((ebs["period"] / row["pl_orbper"] - 1).abs() < .001)]
            reference = {"source": EB_URL, "matched_eclipsing_binary": not match.empty,
                         "independent_period_days": float(match.iloc[0]["period"]) if not match.empty else None}
        else:
            reference = {"source": TAP, "query": PS_QUERY,
                         "planetary_systems_rows": [r for r in planets if r["tic_id"] == f"TIC {tic}"]}
        examples.append({"tic": tic, "toi": row["toi"], "catalog_disposition": row["tfopwg_disp"],
                         "resolved_reference_label": ("false_positive" if tic == EB_TIC and not match.empty
                                                      else "planet_like" if tic == WASP18_TIC and
                                                      any(r["pl_name"] == "WASP-18 b"
                                                          for r in reference["planetary_systems_rows"]) else None),
                         "independent_reference": reference, "prediction": result.model_dump(mode="json")})
    document = json.loads(workspace_path(detection).read_text(encoding="utf-8"))
    if document["metadata"]["tic_id"] != WASP18_TIC:
        raise ValueError("The external BLS benchmark requires the WASP-18 detection report.")
    bls = predict(from_candidate(Candidate.model_validate(document["best"]), document["metadata"]["mission"]), models)
    report = {"examples": examples, "wasp18_exogen_bls": bls.model_dump(mode="json"),
              "reference_hashes": {name: sha256((cache / name).read_bytes()).hexdigest() for name in files}}
    write_json(directory / "benchmark.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    result = run(Path("data/cache/ml"), Path("reports/ml"), Path("models/trained"),
                 Path("reports/detection/wasp18_detection.json"), args.refresh)
    print(json.dumps(result, indent=2))


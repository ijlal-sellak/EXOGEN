"""Versioned NASA TAP snapshots and a strict TOI training cohort."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .features import ARCHIVE_FIELDS, measured_matrix

TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
QUERY = ("select tid,toi,tfopwg_disp,pl_orbper,pl_trandep,pl_trandurh,rowupdate "
         "from toi order by tid,toi,rowupdate")
LABELS = {"CP": 1, "KP": 1, "FP": 0}
WASP18_TIC = 100100827


def workspace_path(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(Path.cwd().resolve()):
        raise ValueError("ML inputs and outputs must be inside the workspace.")
    return resolved


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def parse_csv(content: bytes) -> pd.DataFrame:
    frame = pd.read_csv(BytesIO(content), dtype={"toi": "string", "tfopwg_disp": "string"})
    required = {"tid", "toi", "tfopwg_disp", "rowupdate", *ARCHIVE_FIELDS}
    if frame.empty or not required.issubset(frame.columns):
        raise ValueError("Empty TOI snapshot or missing required NASA columns.")
    ids = pd.to_numeric(frame["tid"], errors="coerce")
    if not (np.isfinite(ids) & (ids > 0) & (ids % 1 == 0)).all():
        raise ValueError("Invalid TIC host identifiers.")
    frame["tid"] = ids.astype("int64")
    if not frame["toi"].str.fullmatch(r"\d+\.\d+").fillna(False).all():
        raise ValueError("Invalid TOI identifiers.")
    frame["tfopwg_disp"] = frame["tfopwg_disp"].str.strip().str.upper()
    for column in ARCHIVE_FIELDS:
        parsed = pd.to_numeric(frame[column], errors="coerce")
        if (parsed.isna() & frame[column].notna()).any():
            raise ValueError(f"Non-numeric NASA measurement in {column}.")
        frame[column] = parsed
    return frame


def snapshot(directory: Path, refresh: bool = False) -> tuple[pd.DataFrame, dict]:
    directory = workspace_path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    csv, manifest = directory / "toi.csv", directory / "toi_manifest.json"
    if not refresh and csv.exists() and manifest.exists():
        data = csv.read_bytes()
        provenance = json.loads(manifest.read_text(encoding="utf-8"))
        if provenance["sha256"] != sha256(data).hexdigest() or provenance["query"] != QUERY:
            raise ValueError("Cached TOI snapshot does not match its manifest.")
        return parse_csv(data), provenance

    response = requests.get(TAP, params={"query": QUERY, "format": "csv"}, timeout=(12, 120))
    response.raise_for_status()
    frame = parse_csv(response.content)
    digest = sha256(response.content).hexdigest()
    provenance = {"table": "toi", "version": f"toi-{digest[:12]}", "sha256": digest,
                  "acquired_at_utc": datetime.now(timezone.utc).isoformat(), "query": QUERY,
                  "url": response.url, "latest_row_update": str(frame["rowupdate"].max())}
    csv.write_bytes(response.content)
    write_json(manifest, provenance)
    return frame, provenance


def cohort(frame: pd.DataFrame, exclude: set[int]) -> tuple[pd.DataFrame, dict]:
    duplicates = frame.duplicated("toi", keep=False)
    # Drop every ambiguous duplicate; retain just one copy of an identical catalog row.
    unique = frame.drop_duplicates()
    conflicts = unique.duplicated("toi", keep=False)
    clean = unique.loc[~conflicts].copy()
    matrix = measured_matrix(clean)
    complete = np.isfinite(matrix).all(axis=1)
    label = clean["tfopwg_disp"].map(LABELS)
    reserved = clean["tid"].isin(exclude | {WASP18_TIC})
    keep = complete & label.notna() & ~reserved
    selected = clean.loc[keep].copy()
    selected["label"] = label[keep].astype(int)
    selected.reset_index(drop=True, inplace=True)
    summary = {"raw_rows": len(frame), "dispositions": frame["tfopwg_disp"].fillna("missing").value_counts().to_dict(),
               "duplicate_rows": int(duplicates.sum()), "exact_duplicate_copies_removed": len(frame) - len(unique),
               "conflicting_duplicate_rows_removed": int(conflicts.sum()),
               "missing_raw": frame[list(ARCHIVE_FIELDS)].isna().sum().to_dict(),
               "missing_or_invalid_eligible": int((~complete & label.notna()).sum()),
               "reserved_tics": sorted(exclude | {WASP18_TIC}), "reserved_rows": int(reserved.sum()),
               "cohort_rows": len(selected), "cohort_hosts": selected["tid"].nunique(),
               "cohort_labels": {str(k): int(v) for k, v in selected["label"].value_counts().items()}}
    return selected, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/cache/ml"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    data, source = snapshot(args.cache, args.refresh)
    print(json.dumps({"rows": len(data), **source}, indent=2))


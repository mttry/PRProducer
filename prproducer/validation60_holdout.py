#!/usr/bin/env python3
"""Frozen Validation60 case-ID denylist for Qwen3.5 training exports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DATA = ROOT / "eval_data/validation60-compact-v3-unfiltered/input/train.ms_swift.jsonl"
MANIFEST = Path(__file__).with_name("validation60_holdout_case_ids.json")


def load_holdout() -> tuple[set[str], dict]:
    manifest = json.loads(MANIFEST.read_text())
    ids = manifest.get("caseIds")
    if (manifest.get("schema") != "validation60-case-id-holdout-v1"
            or not isinstance(ids, list) or len(ids) != 60
            or len(set(ids)) != 60 or not all(isinstance(item, str) and item for item in ids)):
        raise ValueError(f"Invalid frozen Validation60 holdout: {MANIFEST}")
    return set(ids), manifest


def freeze() -> None:
    if MANIFEST.exists():
        raise FileExistsError(f"Holdout is already frozen: {MANIFEST}")
    digest = hashlib.sha256()
    ids = set()
    rows = 0
    with EVAL_DATA.open("rb") as handle:
        for raw in handle:
            digest.update(raw)
            metadata = json.loads(raw)["metadata"]
            ids.add(str(metadata["case_id"]))
            rows += 1
    if len(ids) != 60:
        raise ValueError(f"Expected 60 Validation60 cases, found {len(ids)}")
    document = {
        "schema": "validation60-case-id-holdout-v1",
        "evaluationDataset": str(EVAL_DATA),
        "evaluationDatasetSha256": digest.hexdigest(),
        "evaluationRows": rows,
        "caseIds": sorted(ids),
        "policy": "Exclude every listed case ID from every Qwen3.5 training export, irrespective of source or sequence.",
    }
    MANIFEST.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"manifest": str(MANIFEST), "cases": len(ids), "rows": rows}))


def verify_ready(dataset: Path) -> None:
    ids, holdout = load_holdout()
    ready_file = dataset / "VALIDATION60_ISOLATED_READY"
    if not ready_file.is_file():
        raise ValueError(f"Training dataset has no Validation60 isolation marker: {dataset}")
    ready = json.loads(ready_file.read_text())
    metadata = json.loads((dataset / "version_metadata.json").read_text())
    if (ready.get("schema") != "validation60-isolated-training-v1"
            or ready.get("holdoutSha256") != holdout["evaluationDatasetSha256"]
            or ready.get("holdoutCaseCount") != len(ids)
            or ready.get("datasetSha256") != metadata.get("sha256")
            or ready.get("rows") != metadata.get("rows")
            or ready.get("cases") != metadata.get("cases")
            or ready.get("overlapCaseCount") != 0
            or (dataset / "train.ms_swift.jsonl").stat().st_size != metadata.get("bytes")):
        raise ValueError(f"Training dataset isolation marker or metadata mismatch: {dataset}")
    print(json.dumps({"dataset": str(dataset), "cases": ready["cases"],
                      "rows": ready["rows"], "validationOverlapCases": 0}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "verify-ready"))
    parser.add_argument("dataset", type=Path, nargs="?")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
    else:
        if args.dataset is None:
            parser.error("verify-ready requires a dataset directory")
        verify_ready(args.dataset)


if __name__ == "__main__":
    main()

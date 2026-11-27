#!/usr/bin/env python3
"""Export v3 model-facing target/state clocks from the frozen flatten export.

This writes a new dataset; it never edits the input rows or the Premiere GT.
Rows that cannot be converted exactly go to exceptions.jsonl for a separate
inclusion decision.  CoT and semantic plan are intentionally untouched.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import re
from collections import Counter
from pathlib import Path

from compact_v2_codec import decode_local_ids
from v3_timebase_transform import ConversionError, convert_state, convert_target


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "single_object_flatten_20261026_targets_state/targets_and_states.jsonl"
DEFAULT_NATIVE = ROOT / "single_object_flatten_20261026_v2"
DEFAULT_OUTPUT = ROOT / "v3_timebase_20261026"
LOCAL = re.compile(r"<\|L([0-9A-F]+)\|>")


def actual_id(alias: str | None, local_ids: list[str]) -> str | None:
    if not alias:
        return None
    expanded = json.loads(decode_local_ids(json.dumps(alias), local_ids))
    return expanded.rsplit(":", 1)[-1]


def case_item_kinds(rows: list[dict]) -> dict[str, str]:
    result = {}
    for row in rows:
        asset = row["source_asset_json"] or {}
        node = actual_id(asset.get("projectItemAlias"), row["localIdMap"])
        if node:
            kind = asset.get("kind")
            if node in result and result[node] != kind:
                raise ConversionError(f"source item {node} changes kind: {result[node]} -> {kind}")
            result[node] = kind
    return result


def final_sequence_durations(case: str, native_root: Path) -> dict[str, float]:
    case_dir = native_root / "cases" / case
    report = json.loads((case_dir / "report.json").read_text())
    if report.get("merged_instances"):
        with gzip.open(case_dir / "flattened_project.native.json.gz", "rt") as handle:
            project = json.load(handle)
    else:
        project = json.loads(Path(report["original_project"]).read_text())
    durations = {}
    for sequence in project["project"]["sequences"]:
        node = sequence["project_item"]["node_id"]
        ends = [float(c["end"]["seconds"])
                for track_key in ("video_tracks", "audio_tracks")
                for track in sequence.get(track_key, [])
                for c in track.get("clips", []) if "end" in c]
        durations[node] = round(max(ends, default=0.0), 4)
    return durations


def convert_case(rows: list[dict], native_root: Path) -> tuple[list[dict], list[dict], Counter]:
    if not rows:
        return [], [], Counter()
    case = str(rows[0]["case_id"])
    kinds = case_item_kinds(rows)
    durations = final_sequence_durations(case, native_root)
    converted, exceptions, counts = [], [], Counter(input_rows=len(rows))
    for row in rows:
        try:
            local = row["localIdMap"]
            token_kinds = {}
            for sequence in row["project_state_json"]["project"].get("sequences", []):
                for tracks_key in ("video_tracks", "audio_tracks"):
                    for track in sequence.get(tracks_key, []):
                        for clip in track.get("clips", []):
                            token = (clip.get("project_item") or {}).get("node_id")
                            native = actual_id(token, local)
                            if native in kinds:
                                token_kinds[token] = kinds[native]
            state, state_counts = convert_state(row["project_state_json"], token_kinds)
            calls, call_counts = convert_target(
                row["target_tool_calls"]["ToolCalls"], (row["source_asset_json"] or {}).get("kind", "none"),
                row["project_state_json"])
            active = actual_id(row["project_state_json"]["project"]["active_sequence_alias"], local)
            if active not in durations:
                raise ConversionError(f"missing final active sequence {active}")
            updated = dict(row, project_state_json=state,
                           target_tool_calls={"ToolCalls": calls},
                           sequence_duration_seconds=durations[active],
                           timebase="v3-absolute-20261026")
            converted.append(updated)
            counts.update(state_counts)
            counts.update(call_counts)
            counts["output_rows"] += 1
            if durations[active] == 0:
                counts["empty_sequence_rows"] += 1
        except (ConversionError, KeyError, TypeError, ValueError) as exc:
            exceptions.append({"case_id": case, "step_index": row.get("step_index"),
                               "reason": f"{type(exc).__name__}: {exc}"})
            counts["exception_rows"] += 1
    return converted, exceptions, counts


def export(input_path: Path, native_root: Path, output: Path, max_cases: int | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    cases_dir = output / "cases"
    cases_dir.mkdir(exist_ok=True)
    hash_input = hashlib.sha256()
    counts = Counter()
    errors = Counter()
    with input_path.open("rb") as source, (output / "targets_and_states.jsonl").open("w") as all_out, \
            (output / "exceptions.jsonl").open("w") as failed:
        def lines():
            for line in source:
                hash_input.update(line)
                yield json.loads(line)
        for case_index, (case, group) in enumerate(itertools.groupby(lines(), lambda row: str(row["case_id"]))):
            if max_cases is not None and case_index >= max_cases:
                break
            rows = list(group)
            good, bad, tally = convert_case(rows, native_root)
            counts.update(tally)
            case_file = cases_dir / f"{case}.jsonl"
            with case_file.open("w") as case_out:
                for row in good:
                    value = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                    case_out.write(value)
                    all_out.write(value)
            for row in bad:
                failed.write(json.dumps(row, ensure_ascii=False) + "\n")
                errors[row["reason"]] += 1
            if (case_index + 1) % 100 == 0:
                (output / "progress.json").write_text(json.dumps({"cases": case_index + 1,
                    "counts": dict(counts)}, ensure_ascii=False, indent=2) + "\n")
    report = {"version": "v3-absolute-20261026", "input": str(input_path),
              "input_sha256": hash_input.hexdigest() if max_cases is None else None,
              "native_root": str(native_root), "counts": dict(counts),
              "exception_counts": dict(errors), "exceptions": str(output / "exceptions.jsonl"),
              "partial_case_limit": max_cases}
    (output / "REPORT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--native-root", type=Path, default=DEFAULT_NATIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-cases", type=int)
    args = parser.parse_args()
    print(json.dumps(export(args.input, args.native_root, args.output, args.max_cases), ensure_ascii=False, indent=2))

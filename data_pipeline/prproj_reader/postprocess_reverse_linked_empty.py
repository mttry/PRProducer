#!/usr/bin/env python3
"""Patch existing reverse manifests for linked video/audio empty-sequence steps."""

from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prproj_reverse_steps_to_video import (  # type: ignore
    compute_post_delete_effective_range,
    count_sequence_clips_excluding,
    removed_entity_aliases_from_reverse_step,
)


DEFAULT_DATASET_ROOT = Path(os.environ.get("PRPRODUCER_CREATIVEPR_ROOT", "data/creativepr"))


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def resolve_dataset_dirs(args: argparse.Namespace) -> list[Path]:
    root = Path(args.dataset_root).expanduser().resolve()
    raw_inputs = list(args.inputs or [])
    if args.input_list:
        list_path = Path(args.input_list).expanduser().resolve()
        raw_inputs.extend(line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip())
    if raw_inputs:
        result = []
        for raw in raw_inputs:
            value = Path(raw).expanduser()
            if value.exists():
                path = value.resolve()
                if path.is_file() and path.name.endswith(".reverse.tool_calls.json"):
                    result.append(path.parents[2])
                else:
                    result.append(path)
            else:
                case_id = str(raw).removesuffix("_training_dataset")
                result.append(root / f"{case_id}_training_dataset")
        paths = [path for path in result if path.is_dir()]
    else:
        paths = sorted(root.glob("*_training_dataset"))
    if args.limit is not None:
        paths = paths[: args.limit]
    return paths


def find_reverse_tool_calls(reverse_dir: Path) -> Path | None:
    candidates = sorted(reverse_dir.glob("*.reverse.tool_calls.json"))
    return candidates[0] if candidates else None


def make_synthetic_empty_patch(reverse_step: dict[str, Any]) -> dict[str, Any] | None:
    aliases = removed_entity_aliases_from_reverse_step(reverse_step)
    if len(aliases) <= 1:
        return None
    snapshot = reverse_step.get("currentSequenceSnapshotBeforeDelete")
    if not isinstance(snapshot, dict):
        return None
    remaining_after = count_sequence_clips_excluding(snapshot, aliases)
    post_delete_range = compute_post_delete_effective_range(
        snapshot,
        removed_entity_aliases=aliases,
    )
    if remaining_after != 0 or post_delete_range is not None:
        return None
    return {
        "removedEntityAliases": sorted(aliases),
        "remainingClipCountAfterStep": remaining_after,
        "postDeleteEffectiveStartSeconds": None,
        "postDeleteEffectiveEndSeconds": None,
        "exportRangeStartSeconds": None,
        "exportRangeEndSeconds": None,
        "renderMode": "synthetic_empty",
        "rawRenderVideoPath": None,
        "rawRenderDurationSeconds": None,
        "rawUseStartSeconds": None,
        "rawUseEndSeconds": None,
    }


def patch_reverse_steps(doc: dict[str, Any], patch_by_index: dict[int, dict[str, Any]]) -> int:
    patched = 0
    for reverse_step in doc.get("reverseSteps") or []:
        reverse_index = reverse_step.get("reverseIndex")
        if not isinstance(reverse_index, int) or reverse_index not in patch_by_index:
            continue
        patch = patch_by_index[reverse_index]
        changed = False
        for key, value in patch.items():
            if reverse_step.get(key) != value:
                reverse_step[key] = copy.deepcopy(value)
                changed = True
        if changed:
            patched += 1
    return patched


def process_dataset(dataset_dir: Path, *, in_place: bool) -> dict[str, Any]:
    reverse_dir = dataset_dir / "pipeline" / "reverse"
    report: dict[str, Any] = {
        "caseId": dataset_dir.name.removesuffix("_training_dataset"),
        "datasetDir": str(dataset_dir),
        "patched": False,
        "patchCount": 0,
        "files": [],
        "skipReason": None,
    }
    if not reverse_dir.is_dir():
        report["skipReason"] = "missing_reverse_dir"
        return report

    reverse_tool_calls_path = find_reverse_tool_calls(reverse_dir)
    if reverse_tool_calls_path is None:
        report["skipReason"] = "missing_reverse_tool_calls"
        return report
    try:
        reverse_tool_text = reverse_tool_calls_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        reverse_tool_text = reverse_tool_calls_path.read_text(encoding="utf-8", errors="ignore")
    if "linkedAudioClipAlias" not in reverse_tool_text and "linkedVideoClipAlias" not in reverse_tool_text:
        report["skipReason"] = "no_linked_aliases"
        return report

    try:
        reverse_tool_doc = json.loads(reverse_tool_text)
    except json.JSONDecodeError as error:
        report["skipReason"] = f"invalid_reverse_tool_calls_json: {error}"
        return report
    patch_by_index: dict[int, dict[str, Any]] = {}
    for reverse_step in reverse_tool_doc.get("reverseSteps") or []:
        reverse_index = reverse_step.get("reverseIndex")
        if not isinstance(reverse_index, int):
            continue
        patch = make_synthetic_empty_patch(reverse_step)
        if patch is not None:
            patch_by_index[reverse_index] = patch

    if not patch_by_index:
        report["skipReason"] = "no_linked_empty_patches"
        return report

    targets = [
        reverse_tool_calls_path,
        reverse_dir / "reverse_pipeline_manifest.json",
        reverse_dir / "headless_compose_manifest.json",
    ]
    for path in targets:
        if not path.exists():
            continue
        doc = load_json(path)
        patched_steps = patch_reverse_steps(doc, patch_by_index)
        if patched_steps:
            report["files"].append({"path": str(path), "patchedSteps": patched_steps})
            if in_place:
                write_json(path, doc)

    report["patchCount"] = len(patch_by_index)
    report["patched"] = bool(report["files"]) and in_place
    report["patches"] = [
        {"reverseIndex": reverse_index, **patch}
        for reverse_index, patch in sorted(patch_by_index.items())
    ]
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", help="Case ids or *_training_dataset directories. Defaults to all cases.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--input-list", help="Text file containing case ids, dataset dirs, or .reverse.tool_calls.json paths.")
    parser.add_argument("--in-place", action="store_true", help="Write patches to manifest files. Default is dry-run.")
    parser.add_argument("--limit", type=int, help="Process at most this many resolved dataset directories.")
    parser.add_argument("--patched-only-report", action="store_true", help="Only include datasets with patches in stdout/report.")
    parser.add_argument("--output-report", help="Optional JSON report path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reports: list[dict[str, Any]] = []
    dataset_count = 0
    patched_dataset_count = 0
    for dataset_dir in resolve_dataset_dirs(args):
        dataset_count += 1
        report = process_dataset(dataset_dir, in_place=args.in_place)
        if report.get("patchCount"):
            patched_dataset_count += 1
        if not args.patched_only_report or report.get("patchCount"):
            reports.append(report)
    payload = {
        "generatedAt": now_iso(),
        "inPlace": bool(args.in_place),
        "datasetCount": dataset_count,
        "reportedDatasetCount": len(reports),
        "patchedDatasetCount": patched_dataset_count,
        "reports": reports,
    }
    if args.output_report:
        write_json(Path(args.output_report).expanduser().resolve(), payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

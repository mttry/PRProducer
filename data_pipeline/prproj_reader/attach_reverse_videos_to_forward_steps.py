#!/usr/bin/env python3
"""Attach reverse-rendered videos to editing training steps.

Mapping rule:
- reverse step i is the pre-action video for the matching clip insertion step
- sequence_complete steps do not currently get a reverse-rendered pre-action video
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Join editing training steps with reverse-rendered videos so each clip step "
            "can point to the previous-state video."
        )
    )
    parser.add_argument("training_steps", help="Path to *.training_steps.json")
    parser.add_argument("reverse_manifest", help="Path to reverse_pipeline_manifest.json")
    parser.add_argument(
        "-o",
        "--output",
        help="Output path. Defaults to <training_steps>.with_videos.json",
    )
    parser.add_argument("--indent", type=int, default=2, help="JSON indentation. Defaults to 2.")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any, indent: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=indent)
        handle.write("\n")


def relativize_value(value: Any, *, base_dir: Path) -> Any:
    if isinstance(value, dict):
        return {key: relativize_value(child, base_dir=base_dir) for key, child in value.items()}
    if isinstance(value, list):
        return [relativize_value(child, base_dir=base_dir) for child in value]
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("/"):
            try:
                return os.path.relpath(text, base_dir)
            except Exception:
                return value
    return value


def main() -> int:
    args = parse_args()
    steps_path = Path(args.training_steps).expanduser().resolve()
    reverse_path = Path(args.reverse_manifest).expanduser().resolve()
    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else steps_path.with_suffix(".with_videos.json")
    )

    steps_doc = load_json(steps_path)
    reverse_doc = load_json(reverse_path)

    reverse_by_clip_key: dict[tuple[str | None, str | None], dict[str, Any]] = {}
    reverse_steps = reverse_doc.get("reverseSteps") or []
    for reverse_step in reverse_steps:
        render_video_path = reverse_step.get("renderVideoPath")
        key = (reverse_step.get("sequenceName"), reverse_step.get("entityAlias"))
        reverse_by_clip_key[key] = {
            "reverseIndex": reverse_step.get("reverseIndex"),
            "renderVideoPath": render_video_path,
            "renderMode": reverse_step.get("renderMode"),
            "sequenceAlias": reverse_step.get("sequenceAlias"),
            "sequenceName": reverse_step.get("sequenceName"),
            "entityAlias": reverse_step.get("entityAlias"),
            "remainingClipCountBeforeStep": reverse_step.get("remainingClipCountBeforeStep"),
        }

    output = copy.deepcopy(steps_doc)
    attached_count = 0
    for step in output.get("steps") or []:
        if step.get("stepType") != "clip_insert":
            step["currentRenderVideo"] = None
            step["reverseRenderMetadata"] = None
            continue

        gt_calls = step.get("gtToolCalls") or []
        head_call = gt_calls[0] if gt_calls else {}
        head_args = head_call.get("args") if isinstance(head_call, dict) else {}
        clip_alias = head_args.get("clipAlias") if isinstance(head_args, dict) else None
        reverse_meta = reverse_by_clip_key.get((step.get("sequenceName"), clip_alias))
        if reverse_meta:
            step["currentRenderVideo"] = reverse_meta.get("renderVideoPath")
            step["reverseRenderMetadata"] = reverse_meta
            attached_count += 1
        else:
            step["currentRenderVideo"] = None
            step["reverseRenderMetadata"] = None

    output["reverseVideoAttachmentStats"] = {
        "clipInsertStepCount": sum(1 for step in output.get("steps") or [] if step.get("stepType") == "clip_insert"),
        "attachedClipRenderCount": attached_count,
        "reverseStepCount": len(reverse_steps),
    }
    output["reversePipelineManifestPath"] = str(reverse_path)
    output = relativize_value(output, base_dir=output_path.parent)

    write_json(output_path, output, indent=args.indent)
    print(
        json.dumps(
            {
                "outputPath": str(output_path),
                "attachmentStats": output["reverseVideoAttachmentStats"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

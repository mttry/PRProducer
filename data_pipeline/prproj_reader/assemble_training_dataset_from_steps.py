#!/usr/bin/env python3
"""Assemble a portable training dataset folder from step metadata and rendered videos."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Assemble a trainable dataset folder containing step.json, step videos, "
            "and original assets, with all paths stored relative to the output folder."
        )
    )
    parser.add_argument("training_steps_with_videos", help="Path to *.training_steps.with_videos.json")
    parser.add_argument("reverse_manifest", help="Path to reverse_pipeline_manifest.json")
    parser.add_argument("-o", "--output-dir", required=True, help="Dataset output directory.")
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


def safe_name(value: str) -> str:
    import re

    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return cleaned or "item"


def resolve_input_path(value: str | Path, *, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (base_dir / path).resolve()


def copy_file_once(src: Path, dest_root: Path, relative_target: Path, copied: dict[Path, str]) -> str:
    src = src.expanduser().resolve()
    if src in copied:
        return copied[src]
    dest_path = dest_root / relative_target
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest_path)
    rel = str(relative_target.as_posix())
    copied[src] = rel
    return rel


def hash_path(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]


def build_sequence_full_render_index(reverse_manifest: dict[str, Any], *, base_dir: Path) -> dict[str, Path]:
    index: dict[str, str] = {}
    for step in reverse_manifest.get("reverseSteps") or []:
        sequence_alias = step.get("sequenceAlias")
        render_video = step.get("renderVideoPath")
        if not sequence_alias or not render_video:
            continue
        if sequence_alias in index:
            continue
        index[sequence_alias] = resolve_input_path(render_video, base_dir=base_dir)
    return index


def normalize_source_asset(
    asset: dict[str, Any] | None,
    *,
    dataset_root: Path,
    input_base_dir: Path,
    copied_files: dict[Path, str],
    sequence_full_render_index: dict[str, Path],
) -> dict[str, Any] | None:
    if asset is None:
        return None
    normalized = copy.deepcopy(asset)
    kind = normalized.get("kind")

    if kind in {"video", "image", "audio"}:
        file_path = normalized.get("filePath")
        if file_path:
            src = resolve_input_path(file_path, base_dir=input_base_dir)
            rel = copy_file_once(
                src,
                dataset_root,
                Path("assets/original") / f"{hash_path(str(src))}_{safe_name(src.name)}",
                copied_files,
            )
            normalized["relativePath"] = rel

    if kind == "sequence_render":
        sequence_alias = normalized.get("sequenceAlias")
        render_path = sequence_full_render_index.get(str(sequence_alias))
        if render_path:
            src = render_path
            rel = copy_file_once(
                src,
                dataset_root,
                Path("assets/sequence_renders") / f"{safe_name(str(sequence_alias))}.mp4",
                copied_files,
            )
            normalized["relativeRenderPath"] = rel

    return normalized


def main() -> int:
    args = parse_args()
    steps_path = Path(args.training_steps_with_videos).expanduser().resolve()
    reverse_path = Path(args.reverse_manifest).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    steps_doc = load_json(steps_path)
    reverse_doc = load_json(reverse_path)
    copied_files: dict[Path, str] = {}
    sequence_full_render_index = build_sequence_full_render_index(reverse_doc, base_dir=reverse_path.parent)

    assembled_steps = []
    for step in steps_doc.get("steps") or []:
        step_type = step.get("stepType")
        sequence_alias = step.get("sequenceAlias")
        sequence_name = step.get("sequenceName")

        current_render_rel = None
        current_render = step.get("currentRenderVideo")
        if current_render:
            current_render_rel = copy_file_once(
                resolve_input_path(current_render, base_dir=steps_path.parent),
                output_dir,
                Path("videos/steps") / f"step_{int(step['index']):04d}.mp4",
                copied_files,
            )

        assembled = {
            "index": step.get("index"),
            "stepType": step_type,
            "sequenceAlias": sequence_alias,
            "sequenceName": sequence_name,
            "input": {
                "sourceAsset": normalize_source_asset(
                    step.get("sourceAsset"),
                    dataset_root=output_dir,
                    input_base_dir=steps_path.parent,
                    copied_files=copied_files,
                    sequence_full_render_index=sequence_full_render_index,
                ),
                "currentProjectStateMetadata": step.get("currentProjectStateMetadata"),
                "currentSequenceStateMetadata": step.get("currentSequenceStateMetadata"),
                "currentStateSummary": step.get("currentStateSummary"),
                "currentRenderVideo": current_render_rel,
            },
            "gt": {},
        }

        if step_type == "clip_insert":
            assembled["gt"]["toolCalls"] = step.get("gtToolCalls") or []
            assembled["gt"]["toolSteps"] = step.get("gtToolSteps") or []
        elif step_type == "sequence_complete":
            assembled["gt"]["renderTarget"] = step.get("gtRenderTarget")
            full_render_src = sequence_full_render_index.get(str(sequence_alias))
            if full_render_src:
                full_render_rel = copy_file_once(
                    full_render_src,
                    output_dir,
                    Path("videos/sequence_complete") / f"{safe_name(str(sequence_alias))}.mp4",
                    copied_files,
                )
                assembled["gt"]["renderedSequenceVideo"] = full_render_rel
            else:
                assembled["gt"]["renderedSequenceVideo"] = None

        assembled_steps.append(assembled)

    dataset = {
        "version": 1,
        "sourceTrainingStepsPath": str(steps_path),
        "sourceReverseManifestPath": str(reverse_path),
        "project": copy.deepcopy(steps_doc.get("project") or {}),
        "stats": {
            "stepCount": len(assembled_steps),
            "clipInsertStepCount": sum(1 for step in assembled_steps if step["stepType"] == "clip_insert"),
            "sequenceCompleteStepCount": sum(1 for step in assembled_steps if step["stepType"] == "sequence_complete"),
        },
        "steps": assembled_steps,
    }

    write_json(output_dir / "step.json", dataset, indent=args.indent)
    print(
        json.dumps(
            {
                "outputDir": str(output_dir),
                "stepJson": str(output_dir / "step.json"),
                "stats": dataset["stats"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

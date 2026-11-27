#!/usr/bin/env python3
"""Postprocess existing Motion Array datasets with legacy blob text decoding.

The original pipeline wrote exporter JSON, tool_calls, step metadata, and
optionally final training data before ImporterPrefs title blobs were decoded.
This script patches the exporter JSON in place (or into suffixed sidecars) and
regenerates downstream JSON artifacts from the patched exporter output.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prproj_to_json import parse_importer_prefs_title


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = Path(os.environ.get("PRPRODUCER_CREATIVEPR_ROOT", "data/creativepr"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Patch existing *_training_dataset artifacts with ImporterPrefs "
            "legacy title text decoded by prproj_to_json.py."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Case ids or *_training_dataset directories. Defaults to all datasets under --dataset-root.",
    )
    parser.add_argument(
        "--dataset-root",
        default=str(DEFAULT_DATASET_ROOT),
        help=f"Root containing *_training_dataset directories. Defaults to {DEFAULT_DATASET_ROOT}.",
    )
    parser.add_argument(
        "--selected-case-ids",
        help="Optional JSON list of case ids used to filter candidate datasets.",
    )
    parser.add_argument(
        "--require-blob-text",
        action="store_true",
        help="Skip datasets where no ImporterPrefs blob decodes to non-empty text.",
    )
    parser.add_argument("--limit", type=int, help="Stop after this many processed datasets.")
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite existing JSON artifacts. The default writes .blob_text sidecars.",
    )
    parser.add_argument(
        "--suffix",
        default=".blob_text",
        help="Sidecar suffix used when not running --in-place. Defaults to .blob_text.",
    )
    parser.add_argument(
        "--no-regenerate-derived",
        action="store_true",
        help="Only write patched exporter JSON; do not regenerate tool_calls or step artifacts.",
    )
    parser.add_argument(
        "--overwrite-existing-sidecars",
        action="store_true",
        help="Allow replacing existing sidecar outputs.",
    )
    parser.add_argument("--indent", type=int, default=2, help="JSON indentation. Defaults to 2.")
    return parser.parse_args()


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any, *, indent: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=indent)
        handle.write("\n")


def sidecar_path(path: Path, suffix: str) -> Path:
    return path.with_name(f"{path.stem}{suffix}{path.suffix}")


def derive_output_path(path: Path, args: argparse.Namespace) -> Path:
    return path if args.in_place else sidecar_path(path, args.suffix)


def require_writable_output(path: Path, args: argparse.Namespace) -> None:
    if args.in_place or args.overwrite_existing_sidecars:
        return
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing sidecar {path}. "
            "Use --overwrite-existing-sidecars or --in-place."
        )


def load_selected_ids(path_text: str | None) -> set[str] | None:
    if not path_text:
        return None
    payload = load_json(Path(path_text).expanduser().resolve())
    if not isinstance(payload, list):
        raise ValueError("--selected-case-ids must point to a JSON list.")
    return {str(item) for item in payload}


def dataset_id(dataset_dir: Path) -> str:
    name = dataset_dir.name
    return name.removesuffix("_training_dataset")


def resolve_dataset_dirs(args: argparse.Namespace) -> list[Path]:
    root = Path(args.dataset_root).expanduser().resolve()
    selected_ids = load_selected_ids(args.selected_case_ids)
    candidates: list[Path] = []

    if args.inputs:
        for raw in args.inputs:
            value = Path(raw).expanduser()
            if value.exists():
                path = value.resolve()
            else:
                case_id = str(raw).removesuffix("_training_dataset")
                path = root / f"{case_id}_training_dataset"
            candidates.append(path)
    else:
        candidates = sorted(root.glob("*_training_dataset"))

    result = []
    for path in candidates:
        if not path.is_dir():
            continue
        case_id = dataset_id(path)
        if selected_ids is not None and case_id not in selected_ids:
            continue
        result.append(path)
    return result


def is_exporter_project_json(path: Path, *, sidecar_suffix: str) -> bool:
    if path.name.startswith("_"):
        return False
    if path.name == "blob_text_postprocess_manifest.json":
        return False
    if sidecar_suffix and sidecar_suffix in path.stem:
        return False
    if any(token in path.name for token in [".tool_calls", ".steps", ".training_steps"]):
        return False
    try:
        payload = load_json(path)
    except Exception:
        return False
    return isinstance(payload, dict) and isinstance(payload.get("project"), dict) and "exporter" in payload


def find_exporter_jsons(dataset_dir: Path, *, sidecar_suffix: str) -> list[Path]:
    reverse_dir = dataset_dir / "pipeline" / "reverse"
    if not reverse_dir.is_dir():
        return []
    return [
        path
        for path in sorted(reverse_dir.glob("*.json"))
        if is_exporter_project_json(path, sidecar_suffix=sidecar_suffix)
    ]


def text_list_from_parsed(parsed: dict[str, Any]) -> list[Any]:
    values = parsed.get("text")
    if isinstance(values, list):
        return copy.deepcopy(values)
    return []


def should_set_text(target: dict[str, Any], parsed: dict[str, Any], *, overwrite: bool) -> bool:
    if overwrite:
        return True
    existing = target.get("text_content")
    return not isinstance(existing, list) or len(existing) == 0


def apply_parsed_title(
    target: dict[str, Any],
    parsed: dict[str, Any],
    *,
    overwrite: bool,
    stats: dict[str, Any],
    location: str,
) -> None:
    texts = text_list_from_parsed(parsed)
    if not texts:
        return

    stats["decodedBlobCount"] += 1
    stats["decodedTextValueCount"] += len(texts)
    if len(stats["samples"]) < 8:
        stats["samples"].append(
            {
                "location": location,
                "text": [str(item) for item in texts[:4]],
            }
        )

    if should_set_text(target, parsed, overwrite=overwrite):
        before = copy.deepcopy(target.get("text_content"))
        target["text_content"] = texts
        stats["textContentUpdatedCount"] += 1
        if before:
            stats["nonEmptyTextContentReplacedCount"] += 1

    if overwrite or target.get("legacy_title_text") is None:
        target["legacy_title_text"] = copy.deepcopy(parsed)
        stats["legacyTitleTextUpdatedCount"] += 1


def patch_blob_text_inplace(payload: Any, *, overwrite: bool) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "importerPrefsBlobCount": 0,
        "decodedBlobCount": 0,
        "decodedTextValueCount": 0,
        "textContentUpdatedCount": 0,
        "legacyTitleTextUpdatedCount": 0,
        "nonEmptyTextContentReplacedCount": 0,
        "samples": [],
    }

    def walk(value: Any, location: str) -> None:
        if isinstance(value, dict):
            spec = value.get("synthetic_spec")
            if isinstance(spec, dict):
                token = spec.get("importer_prefs_base64")
                if isinstance(token, str) and token.strip():
                    stats["importerPrefsBlobCount"] += 1
                    parsed = parse_importer_prefs_title(token)
                    if parsed:
                        apply_parsed_title(
                            value,
                            parsed,
                            overwrite=overwrite,
                            stats=stats,
                            location=f"{location}/synthetic_spec",
                        )

            token = value.get("importer_prefs_base64")
            if (
                isinstance(token, str)
                and token.strip()
                and "synthetic_spec" not in value
                and not location.endswith("/synthetic_spec")
            ):
                stats["importerPrefsBlobCount"] += 1
                parsed = parse_importer_prefs_title(token)
                if parsed:
                    apply_parsed_title(
                        value,
                        parsed,
                        overwrite=overwrite,
                        stats=stats,
                        location=location,
                    )

            for key, child in value.items():
                walk(child, f"{location}/{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, f"{location}[{index}]")

    walk(payload, "")
    return stats


def run_command(command: list[str], *, cwd: Path) -> dict[str, Any]:
    completed = subprocess.run(
        command,
        cwd=str(cwd),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return {
        "command": command,
        "returnCode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def json_stats(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = load_json(path)
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    stats = payload.get("stats")
    if isinstance(stats, dict):
        return copy.deepcopy(stats)
    calls = payload.get("toolCalls")
    if isinstance(calls, list):
        return {"toolCallCount": len(calls)}
    steps = payload.get("steps")
    if isinstance(steps, list):
        return {"stepCount": len(steps)}
    return {}


def build_project_item_text_index(exporter_payload: Any) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            node_id = value.get("node_id")
            text_content = value.get("text_content")
            if isinstance(node_id, str) and isinstance(text_content, list) and text_content:
                index[f"project-item:{node_id}"] = {
                    "textContent": copy.deepcopy(text_content),
                    "legacyTitleText": copy.deepcopy(value.get("legacy_title_text")),
                    "projectItemName": value.get("name"),
                    "generatedType": value.get("generated_type"),
                    "blobTextSource": "importer_prefs_title_xml",
                }
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(exporter_payload)
    return index


def first_present(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def legacy_title_line_summary(line: dict[str, Any]) -> dict[str, Any]:
    run = (line.get("runs") or [{}])[0]
    if not isinstance(run, dict):
        run = {}
    font_name = first_present(line.get("font_full_name"), line.get("font_family"), run.get("font_full_name"), run.get("font_family"))
    summary = {
        "text": line.get("text") or "",
        "position": copy.deepcopy(line.get("position") or {}),
        "fontName": font_name,
        "fontSize": first_present(line.get("font_size"), run.get("font_size")),
        "fillColor": first_present(line.get("fill_color"), run.get("fill_color")),
        "alignment": line.get("alignment"),
    }
    return {key: value for key, value in summary.items() if value is not None and value != {}}


def normalize_legacy_position(line: dict[str, Any], layout_dimension: dict[str, Any] | None) -> list[float] | None:
    position = line.get("position")
    if not isinstance(position, dict):
        return None
    x = position.get("x")
    y = position.get("baseline")
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        return None
    width = (layout_dimension or {}).get("width")
    height = (layout_dimension or {}).get("height")
    if isinstance(width, (int, float)) and width > 0 and isinstance(height, (int, float)) and height > 0:
        return [float(x) / float(width), float(y) / float(height)]
    return [float(x), float(y)]


def style_value(value: Any) -> dict[str, Any]:
    return {"value": value, "runs": [{"start": 0, "value": value}]}


def build_legacy_title_graphic_spec(
    *,
    source_name: str | None,
    text_payload: dict[str, Any],
) -> dict[str, Any]:
    legacy_title = text_payload.get("legacyTitleText")
    if not isinstance(legacy_title, dict):
        legacy_title = {}
    lines = [line for line in (legacy_title.get("lines") or []) if isinstance(line, dict) and line.get("text")]
    layout_dimension = legacy_title.get("layout_dimension") if isinstance(legacy_title.get("layout_dimension"), dict) else {}
    text_layers = []
    summaries = []
    for index, line in enumerate(lines):
        summary = legacy_title_line_summary(line)
        summary["textMode"] = "legacy_block_text"
        summary["textModeExecution"] = "box_text"
        if line.get("enclosing_object_type") is not None:
            summary["enclosingObjectType"] = line.get("enclosing_object_type")
        summaries.append(summary)
        run = (line.get("runs") or [{}])[0]
        if not isinstance(run, dict):
            run = {}
        font_name = summary.get("fontName")
        font_size = summary.get("fontSize")
        fill_color = summary.get("fillColor")
        alignment = summary.get("alignment")
        style: dict[str, Any] = {}
        if font_name is not None:
            style["font_name"] = style_value(font_name)
        if font_size is not None:
            style["font_size"] = style_value(font_size)
        if fill_color is not None:
            style["fill_color"] = style_value(fill_color)
        if run.get("bold") is not None:
            style["faux_bold"] = style_value(bool(run.get("bold")))
        if run.get("italic") is not None:
            style["faux_italic"] = style_value(bool(run.get("italic")))
        if run.get("leading") is not None:
            style["leading"] = style_value(run.get("leading"))

        source_text = {
            "format": "legacy_importer_prefs_title",
            "text": line.get("text") or "",
            "position": copy.deepcopy(summary.get("position") or {}),
            "font_size": font_size,
            "fill_color": fill_color,
            "alignment": alignment,
            "text_mode": "legacy_block_text",
            "text_mode_source": "legacy_importer_prefs.EnclosingObjectType=block",
            "text_mode_execution": "box_text",
            "text_mode_confidence": "medium",
            "style": style,
        }
        source_text = {key: value for key, value in source_text.items() if value is not None and value != {}}
        layer = {
            "index": index,
            "componentIndex": index,
            "displayName": f"Legacy Title Text {index + 1}",
            "matchName": "AE.ADBE Text",
            "text": line.get("text") or "",
            "sourceText": source_text,
            "position": normalize_legacy_position(line, layout_dimension),
            "alignment": alignment,
            "fill_color": fill_color,
            "font_size": font_size,
            "textMode": "legacy_block_text",
            "textModeSource": "legacy_importer_prefs.EnclosingObjectType=block",
            "textModeExecution": "box_text",
            "textModeConfidence": "medium",
            "legacyTitleLine": summary,
        }
        text_layers.append({key: value for key, value in layer.items() if value is not None})

    return {
        "sourceClipName": source_name,
        "sourceKind": "legacy_importer_prefs_title",
        "textContent": copy.deepcopy(text_payload.get("textContent") or []),
        "authoringComponents": [],
        "textLayers": text_layers,
        "shapeLayers": [],
        "legacyTitle": {
            "source": "importer_prefs_title_xml",
            "lines": summaries,
            "layoutDimension": copy.deepcopy(layout_dimension),
        },
    }


def graphic_cache_key(graphic_spec: dict[str, Any]) -> str:
    encoded = json.dumps(graphic_spec, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:16]


def clip_duration_seconds(args: dict[str, Any]) -> float | None:
    duration = args.get("durationSeconds")
    if isinstance(duration, (int, float)):
        return float(duration)
    source_in = args.get("sourceInSeconds")
    source_out = args.get("sourceOutSeconds")
    if isinstance(source_in, (int, float)) and isinstance(source_out, (int, float)) and source_out >= source_in:
        return float(source_out) - float(source_in)
    return None


def patch_tool_calls_with_blob_text(path: Path, text_index: dict[str, dict[str, Any]], *, indent: int) -> dict[str, Any]:
    if not text_index or not path.is_file():
        return {"patchedCallCount": 0, "convertedGraphicClipCount": 0}
    payload = load_json(path)
    patched = 0
    converted = 0
    for call in payload.get("toolCalls") or []:
        if not isinstance(call, dict):
            continue
        args = call.get("args")
        if not isinstance(args, dict):
            continue
        project_item_alias = args.get("projectItemAlias")
        if not isinstance(project_item_alias, str):
            continue
        text_payload = text_index.get(project_item_alias)
        if not text_payload:
            continue
        if call.get("tool") == "create_clip_from_project_item":
            source_name = args.get("name") or text_payload.get("projectItemName")
            graphic_spec = build_legacy_title_graphic_spec(source_name=source_name, text_payload=text_payload)
            cache_key = graphic_cache_key(graphic_spec)
            source_material = {
                "kind": "legacy_title_project_item",
                "projectItemAlias": project_item_alias,
                "name": source_name,
                "sourceType": args.get("sourceType"),
                "generatedType": text_payload.get("generatedType"),
            }
            call["tool"] = "create_graphic_clip"
            call["args"] = {
                "clipAlias": args.get("clipAlias"),
                "sequenceAlias": args.get("sequenceAlias"),
                "trackIndex": args.get("trackIndex"),
                "startTimeSeconds": args.get("startTimeSeconds"),
                "durationSeconds": clip_duration_seconds(args),
                "name": source_name,
                "textContent": copy.deepcopy(text_payload["textContent"]),
                "disabled": bool(args.get("disabled", False)),
                "graphicCacheKey": cache_key,
                "aeProjectPath": str(path.parent / "legacy-title-graphics" / f"{cache_key}.aep"),
                "mogrtPath": str(path.parent / "legacy-title-graphics" / f"{cache_key}.mogrt"),
                "graphicSpec": graphic_spec,
                "aeBuilderMode": "legacy_importer_prefs_title",
                "sourceProjectItemAlias": project_item_alias,
                "sourceMaterial": source_material,
                "graphicSourceKind": "legacy_importer_prefs_title_project_item",
                "blobTextSource": text_payload["blobTextSource"],
            }
            call["args"] = {key: value for key, value in call["args"].items() if value is not None}
            patched += 1
            converted += 1
        elif args.get("textContent") != text_payload["textContent"]:
            args["textContent"] = copy.deepcopy(text_payload["textContent"])
            args["blobTextSource"] = text_payload["blobTextSource"]
            patched += 1
    if patched:
        write_json(path, payload, indent=indent)
    return {"patchedCallCount": patched, "convertedGraphicClipCount": converted}


def patch_steps_with_blob_text(path: Path, text_index: dict[str, dict[str, Any]], *, indent: int) -> dict[str, Any]:
    if not text_index or not path.is_file():
        return {"patchedContainerCount": 0}
    payload = load_json(path)
    patched = 0

    def maybe_patch(container: dict[str, Any], alias: Any) -> None:
        nonlocal patched
        if not isinstance(alias, str):
            return
        text_payload = text_index.get(alias)
        if not text_payload:
            return
        if container.get("textContent") != text_payload["textContent"]:
            container["textContent"] = copy.deepcopy(text_payload["textContent"])
            container["blobTextSource"] = text_payload["blobTextSource"]
            patched += 1

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            args = value.get("args")
            if isinstance(args, dict):
                maybe_patch(args, args.get("projectItemAlias"))
            maybe_patch(value, value.get("projectItemAlias"))
            maybe_patch(value, value.get("alias"))
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(payload)
    if patched:
        write_json(path, payload, indent=indent)
    return {"patchedContainerCount": patched}


def regenerate_derived(
    exporter_json: Path,
    original_exporter_json: Path,
    dataset_dir: Path,
    args: argparse.Namespace,
    text_index: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    reverse_dir = original_exporter_json.parent
    stem = original_exporter_json.stem
    operations: list[dict[str, Any]] = []

    original_tool_calls = reverse_dir / f"{stem}.tool_calls.json"
    if not original_tool_calls.is_file():
        return operations

    output_tool_calls = derive_output_path(original_tool_calls, args)
    require_writable_output(output_tool_calls, args)

    old_plan = load_json(original_tool_calls)
    old_target = old_plan.get("targetProjectPath") if isinstance(old_plan, dict) else None
    old_graphic_dir = old_plan.get("graphicArtifactsDirectory") if isinstance(old_plan, dict) else None
    command = [
        sys.executable,
        str(SCRIPT_DIR / "json_to_tool_calls.py"),
        str(exporter_json),
        "-o",
        str(output_tool_calls),
        "--synthetic-assets-dir",
        str(reverse_dir / f"{stem}.synthetic-assets"),
        "--sequence-presets-dir",
        str(reverse_dir / f"{stem}.sequence-presets"),
        "--indent",
        str(args.indent),
    ]
    if isinstance(old_target, str) and old_target:
        command.extend(["--target-project", old_target])
    if isinstance(old_graphic_dir, str) and old_graphic_dir:
        command.extend(["--graphic-artifacts-dir", old_graphic_dir])

    result = run_command(command, cwd=SCRIPT_DIR)
    result["artifact"] = str(output_tool_calls)
    result["artifactKind"] = "tool_calls"
    result["oldStats"] = json_stats(original_tool_calls)
    result["newStats"] = json_stats(output_tool_calls)
    if result["returnCode"] == 0:
        result["blobTextPatchStats"] = patch_tool_calls_with_blob_text(
            output_tool_calls,
            text_index,
            indent=args.indent,
        )
    operations.append(result)
    if result["returnCode"] != 0:
        return operations

    original_legacy_steps = reverse_dir / f"{stem}.tool_calls.steps.json"
    if original_legacy_steps.is_file():
        output_legacy_steps = derive_output_path(original_legacy_steps, args)
        require_writable_output(output_legacy_steps, args)
        result = run_command(
            [
                sys.executable,
                str(SCRIPT_DIR / "tool_calls_to_steps.py"),
                str(output_tool_calls),
                "-o",
                str(output_legacy_steps),
                "--indent",
                str(args.indent),
            ],
            cwd=SCRIPT_DIR,
        )
        result["artifact"] = str(output_legacy_steps)
        result["artifactKind"] = "legacy_tool_call_steps"
        result["oldStats"] = json_stats(original_legacy_steps)
        result["newStats"] = json_stats(output_legacy_steps)
        if result["returnCode"] == 0:
            result["blobTextPatchStats"] = patch_steps_with_blob_text(
                output_legacy_steps,
                text_index,
                indent=args.indent,
            )
        operations.append(result)

    original_training_steps = reverse_dir / f"{stem}.training_steps.json"
    output_training_steps: Path | None = None
    if original_training_steps.is_file():
        output_training_steps = derive_output_path(original_training_steps, args)
        require_writable_output(output_training_steps, args)
        result = run_command(
            [
                sys.executable,
                str(SCRIPT_DIR / "tool_calls_to_forward_training_steps.py"),
                str(output_tool_calls),
                "-o",
                str(output_training_steps),
                "--indent",
                str(args.indent),
            ],
            cwd=SCRIPT_DIR,
        )
        result["artifact"] = str(output_training_steps)
        result["artifactKind"] = "forward_training_steps"
        result["oldStats"] = json_stats(original_training_steps)
        result["newStats"] = json_stats(output_training_steps)
        if result["returnCode"] == 0:
            result["blobTextPatchStats"] = patch_steps_with_blob_text(
                output_training_steps,
                text_index,
                indent=args.indent,
            )
        operations.append(result)

    reverse_manifest = reverse_dir / "reverse_pipeline_manifest.json"
    original_with_videos = reverse_dir / f"{stem}.training_steps.with_videos.json"
    output_with_videos: Path | None = None
    if output_training_steps is not None and original_with_videos.is_file() and reverse_manifest.is_file():
        output_with_videos = derive_output_path(original_with_videos, args)
        require_writable_output(output_with_videos, args)
        result = run_command(
            [
                sys.executable,
                str(SCRIPT_DIR / "attach_reverse_videos_to_forward_steps.py"),
                str(output_training_steps),
                str(reverse_manifest),
                "-o",
                str(output_with_videos),
                "--indent",
                str(args.indent),
            ],
            cwd=SCRIPT_DIR,
        )
        result["artifact"] = str(output_with_videos)
        result["artifactKind"] = "forward_training_steps_with_videos"
        result["oldStats"] = json_stats(original_with_videos)
        result["newStats"] = json_stats(output_with_videos)
        if result["returnCode"] == 0:
            result["blobTextPatchStats"] = patch_steps_with_blob_text(
                output_with_videos,
                text_index,
                indent=args.indent,
            )
        operations.append(result)

    dataset_json = dataset_dir / "dataset" / "step.json"
    if output_with_videos is not None and dataset_json.is_file() and reverse_manifest.is_file():
        output_dataset_dir = dataset_json.parent if args.in_place else dataset_dir / f"dataset{args.suffix}"
        result = run_command(
            [
                sys.executable,
                str(SCRIPT_DIR / "assemble_training_dataset_from_steps.py"),
                str(output_with_videos),
                str(reverse_manifest),
                "-o",
                str(output_dataset_dir),
                "--indent",
                str(args.indent),
            ],
            cwd=SCRIPT_DIR,
        )
        result["artifact"] = str(output_dataset_dir / "step.json")
        result["artifactKind"] = "final_training_dataset"
        result["oldStats"] = json_stats(dataset_json)
        result["newStats"] = json_stats(output_dataset_dir / "step.json")
        if result["returnCode"] == 0:
            result["blobTextPatchStats"] = patch_steps_with_blob_text(
                output_dataset_dir / "step.json",
                text_index,
                indent=args.indent,
            )
        operations.append(result)

    return operations


def process_dataset(dataset_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    exporter_jsons = find_exporter_jsons(dataset_dir, sidecar_suffix=args.suffix)
    report: dict[str, Any] = {
        "caseId": dataset_id(dataset_dir),
        "datasetDir": str(dataset_dir),
        "exporterJsonCount": len(exporter_jsons),
        "patchedExporterJsons": [],
        "derivedOperations": [],
        "skipped": False,
        "skipReason": None,
    }
    if not exporter_jsons:
        report["skipped"] = True
        report["skipReason"] = "no_exporter_json"
        return report

    total_decoded = 0
    for exporter_json in exporter_jsons:
        payload = load_json(exporter_json)
        stats = patch_blob_text_inplace(payload, overwrite=args.in_place)
        total_decoded += int(stats["decodedBlobCount"])
        if stats["decodedBlobCount"] == 0:
            report["patchedExporterJsons"].append(
                {
                    "sourcePath": str(exporter_json),
                    "outputPath": None,
                    "stats": stats,
                    "written": False,
                }
            )
            continue

        output_json = derive_output_path(exporter_json, args)
        require_writable_output(output_json, args)
        write_json(output_json, payload, indent=args.indent)
        text_index = build_project_item_text_index(payload)
        report["patchedExporterJsons"].append(
            {
                "sourcePath": str(exporter_json),
                "outputPath": str(output_json),
                "stats": stats,
                "projectItemTextIndexCount": len(text_index),
                "written": True,
            }
        )

        if not args.no_regenerate_derived:
            report["derivedOperations"].extend(
                regenerate_derived(output_json, exporter_json, dataset_dir, args, text_index)
            )

    if args.require_blob_text and total_decoded == 0:
        report["skipped"] = True
        report["skipReason"] = "no_decodable_blob_text"
    return report


def main() -> int:
    args = parse_args()
    dataset_dirs = resolve_dataset_dirs(args)
    reports = []
    processed_count = 0

    for dataset_dir in dataset_dirs:
        report = process_dataset(dataset_dir, args)
        if report["skipped"] and report["skipReason"] == "no_decodable_blob_text":
            continue
        reports.append(report)
        if not report["skipped"]:
            processed_count += 1
        manifest_path = dataset_dir / "pipeline" / "blob_text_postprocess_manifest.json"
        write_json(
            manifest_path,
            {
                "generatedAt": now_iso(),
                "script": str(Path(__file__).resolve()),
                "inPlace": bool(args.in_place),
                "suffix": args.suffix,
                "report": report,
            },
            indent=args.indent,
        )
        if args.limit is not None and processed_count >= args.limit:
            break

    summary = {
        "generatedAt": now_iso(),
        "candidateDatasetCount": len(dataset_dirs),
        "reportedDatasetCount": len(reports),
        "processedDatasetCount": processed_count,
        "reports": reports,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=args.indent))

    failed = [
        op
        for report in reports
        for op in report.get("derivedOperations") or []
        if op.get("returnCode") not in (None, 0)
    ]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

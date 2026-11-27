#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any


TRUNCATION_MARKER = "<truncated_for_training>"
STATE_FORBIDDEN_KEYS = {
    "bakedCurve",
    "baked_curve",
    "path",
    "target_project_path",
    "tree_path",
    "media_path",
    "ticks",
    "synthetic_spec",
    "sequence_id",
    "source",
    "importer_prefs_base64",
    "importer_prefs_binary_hash",
    "modification_state_binary_hash",
    "file_path_token",
    "media_uid",
    "video_stream_object_id",
    "raw_base64",
    "source_base64_token",
    "text_base64",
    "source_binary_hash",
    "BinaryHash",
    "serialized",
}
TARGET_FORBIDDEN_KEYS = {"bakedCurve", "baked_curve"}
PROJECT_ITEM_ALLOWED_KEYS = {"name", "node_id", "is_sequence", "generated_type"}
ROOT_ITEM_ALLOWED_KEYS = {"name", "node_id", "is_sequence", "children"}
SOURCE_ASSET_ALLOWED_KEYS = {
    "kind",
    "name",
    "projectItemAlias",
    "durationSeconds",
    "sourceDisplaySize",
    "textContent",
}
SOURCE_KINDS_WITH_INTRINSIC_DURATION = {"audio", "video", "sequence_render"}
COMPACT_CODEC_VERSION = "compact-v1"
FORBIDDEN_TEXT_PATTERNS = {
    "bakedCurve",
    "baked_curve",
    "MZ.Sequence.PreviewFrameSizeWidth",
    "MZ.Sequence.PreviewFrameSizeHeight",
    "the full project tree is kept so you can see all sequence introductions and hierarchy.",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check exported ms-swift Qwen-Omni training jsonl quality.")
    parser.add_argument("jsonl", nargs="+", type=Path)
    parser.add_argument("--max-examples", type=int, default=20)
    parser.add_argument("--warn-dense-keyframes", type=int, default=64)
    parser.add_argument("--allow-prompt-truncation", action="store_true")
    parser.add_argument("--allow-target-truncation", action="store_true")
    parser.add_argument("--require-codec", choices=[COMPACT_CODEC_VERSION])
    parser.add_argument("--summary-json", type=Path)
    return parser.parse_args()


def add_example(examples: list[dict[str, Any]], limit: int, item: dict[str, Any]) -> None:
    if len(examples) < limit:
        examples.append(item)


def first_message(messages: list[dict[str, Any]], role: str) -> dict[str, Any] | None:
    for message in messages:
        if isinstance(message, dict) and message.get("role") == role:
            return message
    return None


def decode_json_text(text: str) -> Any:
    return json.loads(text, strict=False)


def extract_json_after_label(text: str, label: str) -> Any:
    marker = f"{label}:"
    start = text.find(marker)
    if start < 0:
        raise ValueError(f"missing label {label!r}")
    start += len(marker)
    while start < len(text) and text[start] in " \t\r\n":
        start += 1
    decoder = json.JSONDecoder(strict=False)
    payload, _end = decoder.raw_decode(text[start:])
    return payload


def walk_json(value: Any, path: str = "$"):
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            yield child_path, key, child
            yield from walk_json(child, child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from walk_json(child, f"{path}[{index}]")


def count_forbidden_keys(payload: Any, forbidden: set[str]) -> tuple[Counter[str], list[str]]:
    counts: Counter[str] = Counter()
    paths: list[str] = []
    for path, key, _value in walk_json(payload):
        if key in forbidden:
            counts[key] += 1
            if len(paths) < 10:
                paths.append(path)
    return counts, paths


def source_asset_duration_issues(source_asset: Any) -> list[dict[str, Any]]:
    if not isinstance(source_asset, dict):
        return []
    kind = source_asset.get("kind")
    if kind not in SOURCE_KINDS_WITH_INTRINSIC_DURATION:
        return []
    duration = source_asset.get("durationSeconds")
    valid = False
    if not isinstance(duration, bool) and isinstance(duration, (int, float)):
        try:
            numeric_duration = float(duration)
        except (OverflowError, ValueError):
            pass
        else:
            valid = math.isfinite(numeric_duration) and numeric_duration > 0
    if valid:
        return []
    return [
        {
            "path": "$.source_asset_json.durationSeconds",
            "issue": "missing_or_invalid_intrinsic_duration",
            "kind": kind,
            "durationSeconds": duration,
        }
    ]


def dense_keyframe_paths(payload: Any, threshold: int) -> list[tuple[str, int]]:
    if threshold <= 0:
        return []
    results: list[tuple[str, int]] = []
    for path, key, value in walk_json(payload):
        if key == "keyframes" and isinstance(value, list) and len(value) > threshold:
            results.append((path, len(value)))
            if len(results) >= 10:
                break
        if key == "keyframes" and isinstance(value, dict):
            times = value.get("timeSeconds")
            if isinstance(times, list) and len(times) > threshold:
                results.append((path, len(times)))
            if len(results) >= 10:
                break
    return results


def _time_seconds(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("seconds")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def columnar_keyframe_issues(value: Any, path: str) -> list[dict[str, Any]]:
    if not isinstance(value, dict):
        return [{"path": path, "issue": "keyframes_not_columnar_object"}]
    times = value.get("timeSeconds")
    values = value.get("values")
    if not isinstance(times, list) or not isinstance(values, list):
        return [{"path": path, "issue": "missing_timeSeconds_or_values_array"}]
    issues: list[dict[str, Any]] = []
    count = len(times)
    if len(values) != count:
        issues.append(
            {
                "path": path,
                "issue": "time_value_length_mismatch",
                "timeCount": count,
                "valueCount": len(values),
            }
        )
    for key, column in value.items():
        if key in {"timeSeconds", "values"} or not isinstance(column, list):
            continue
        if len(column) != count:
            issues.append(
                {
                    "path": f"{path}.{key}",
                    "issue": "metadata_column_length_mismatch",
                    "expected": count,
                    "actual": len(column),
                }
            )
    return issues


def compact_property_issues(value: Any, path: str) -> list[dict[str, Any]]:
    if not isinstance(value, dict):
        return [{"path": path, "issue": "properties_not_compact_object"}]
    issues: list[dict[str, Any]] = []
    indexes: set[int] = set()
    for key, prop in value.items():
        index_text, separator, display_name = key.partition(":")
        if not separator or not index_text.isdigit() or not display_name:
            issues.append({"path": f"{path}.{key}", "issue": "invalid_property_key"})
            continue
        index = int(index_text)
        if index in indexes:
            issues.append({"path": f"{path}.{key}", "issue": "duplicate_property_index", "index": index})
        indexes.add(index)
        if isinstance(prop, dict) and not prop:
            issues.append({"path": f"{path}.{key}", "issue": "empty_property_payload"})
    return issues


def compact_codec_issues(payload: Any, *, prompt_state: bool) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []

    def is_legacy_property_array(value: Any) -> bool:
        return isinstance(value, list) and bool(value) and all(
            isinstance(item, dict)
            and isinstance(item.get("index"), int)
            and not isinstance(item.get("index"), bool)
            and isinstance(item.get("display_name", item.get("displayName")), str)
            and bool(item.get("display_name", item.get("displayName")))
            for item in value
        )

    def visit(value: Any, path: str) -> None:
        if len(issues) >= 20:
            return
        if isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]")
            return
        if not isinstance(value, dict):
            return

        for forbidden in ("styleRuns", "parameterControlType"):
            if forbidden in value:
                issues.append({"path": f"{path}.{forbidden}", "issue": "forbidden_legacy_codec_field"})

        if value.get("tool") == "set_clip_effect_param" and isinstance(value.get("args"), dict):
            if is_legacy_property_array(value["args"].get("value")):
                issues.append({"path": f"{path}.args.value", "issue": "legacy_property_array"})

        if "properties" in value:
            if prompt_state and isinstance(value.get("component"), str) and value["component"]:
                properties = value["properties"]
                if not isinstance(properties, dict):
                    issues.append({"path": f"{path}.properties", "issue": "properties_not_compact_object"})
                else:
                    for name, prop in properties.items():
                        if not isinstance(name, str) or not name:
                            issues.append({"path": f"{path}.properties", "issue": "invalid_property_key"})
                        if isinstance(prop, dict) and not prop:
                            issues.append({"path": f"{path}.properties.{name}", "issue": "empty_property_payload"})
            else:
                issues.extend(compact_property_issues(value["properties"], f"{path}.properties"))
        if "timeSeconds" in value and "values" in value:
            issues.extend(columnar_keyframe_issues(value, path))
        if "keyframes" in value:
            issues.extend(columnar_keyframe_issues(value["keyframes"], f"{path}.keyframes"))
        keyframes_by_property = value.get("keyframesByProperty")
        if keyframes_by_property is not None:
            if not isinstance(keyframes_by_property, dict):
                issues.append({"path": f"{path}.keyframesByProperty", "issue": "not_object"})
            else:
                for property_name, columns in keyframes_by_property.items():
                    issues.extend(
                        columnar_keyframe_issues(columns, f"{path}.keyframesByProperty.{property_name}")
                    )

        if prompt_state and (
            value.get("kind") == "clip" or "project_item" in value or "components" in value
        ):
            start = _time_seconds(value.get("startTimeSeconds", value.get("start")))
            end = _time_seconds(value.get("endTimeSeconds", value.get("end")))
            if start is not None and end is not None:
                if "duration" in value:
                    issues.append({"path": f"{path}.duration", "issue": "derived_clip_duration_must_be_omitted"})
                if end < start:
                    issues.append({"path": path, "issue": "negative_derived_clip_duration"})

        for key, child in value.items():
            visit(child, f"{path}.{key}")

    visit(payload, "$")
    return issues[:20]


def project_item_extra_key_paths(payload: Any) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for path, key, value in walk_json(payload):
        if key != "project_item" or not isinstance(value, dict):
            continue
        extra_keys = sorted(set(value) - PROJECT_ITEM_ALLOWED_KEYS)
        if extra_keys:
            results.append({"path": path, "keys": extra_keys})
            if len(results) >= 10:
                break
    return results


def compact_root_item_issues(payload: Any) -> list[dict[str, Any]]:
    project = payload.get("project") if isinstance(payload, dict) else None
    root = project.get("root_item") if isinstance(project, dict) else None
    if root is None:
        return []
    results: list[dict[str, Any]] = []

    def visit(node: Any, path: str, *, is_root: bool) -> None:
        if len(results) >= 10:
            return
        if not isinstance(node, dict):
            results.append({"path": path, "issue": "not_object"})
            return
        extra_keys = sorted(set(node) - ROOT_ITEM_ALLOWED_KEYS)
        if extra_keys:
            results.append({"path": path, "issue": "extra_keys", "keys": extra_keys})
        children = node.get("children") or []
        if not isinstance(children, list):
            results.append({"path": f"{path}.children", "issue": "not_list"})
            children = []
        for index, child in enumerate(children):
            visit(child, f"{path}.children[{index}]", is_root=False)

    visit(root, "$.project.root_item", is_root=True)
    return results


def effect_semantic_issues(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return [{"path": "$", "issue": "target_not_object"}]
    calls = payload.get("gtToolCalls")
    if not isinstance(calls, list):
        return [{"path": "$.gtToolCalls", "issue": "not_list"}]
    allowed = {
        ("set_clip_opacity", "blendMode"): {
            "normal",
            "dissolve",
            "darken",
            "multiply",
            "color_burn",
            "linear_burn",
            "darker_color",
            "lighten",
            "screen",
            "color_dodge",
            "linear_dodge_add",
            "lighter_color",
            "overlay",
            "soft_light",
            "hard_light",
            "vivid_light",
            "linear_light",
            "pin_light",
            "hard_mix",
            "difference",
            "exclusion",
            "subtract",
            "divide",
            "hue",
            "saturation",
            "color",
            "luminosity",
        },
        ("apply_transform_effect", "sampling"): {"bilinear", "bicubic"},
        ("apply_track_matte_component", "compositeUsing"): {"matte_alpha", "matte_luma"},
        ("apply_ramp_effect", "rampShape"): {"linear_ramp", "radial_ramp"},
    }
    issues: list[dict[str, Any]] = []
    for index, call in enumerate(calls):
        if not isinstance(call, dict):
            continue
        tool = call.get("tool")
        args = call.get("args")
        if not isinstance(tool, str) or not isinstance(args, dict):
            continue
        for (expected_tool, field), semantic_values in allowed.items():
            if tool != expected_tool or field not in args:
                continue
            value = args[field]
            if not isinstance(value, str) or value not in semantic_values:
                issues.append(
                    {
                        "path": f"$.gtToolCalls[{index}].args.{field}",
                        "issue": "effect_value_not_semantic",
                        "value": value,
                    }
                )
        if tool == "set_clip_opacity":
            keyframes = args.get("keyframesByProperty")
            blend_frames = keyframes.get("blendMode") if isinstance(keyframes, dict) else None
            if isinstance(blend_frames, dict):
                values = blend_frames.get("values")
                values = values if isinstance(values, list) else []
            elif isinstance(blend_frames, list):
                values = [frame.get("value") for frame in blend_frames if isinstance(frame, dict)]
            else:
                values = []
            for value_index, value in enumerate(values):
                if not isinstance(value, str) or value not in allowed[("set_clip_opacity", "blendMode")]:
                    issues.append(
                        {
                            "path": (
                                f"$.gtToolCalls[{index}].args.keyframesByProperty."
                                f"blendMode.values[{value_index}]"
                            ),
                            "issue": "effect_keyframe_value_not_semantic",
                            "value": value,
                        }
                    )
        if tool == "apply_track_matte_component":
            if "matteReference" in args:
                issues.append(
                    {
                        "path": f"$.gtToolCalls[{index}].args.matteReference",
                        "issue": "raw_track_matte_reference_forbidden",
                    }
                )
            if "matteVideoTrackIndex" not in args:
                issues.append(
                    {
                        "path": f"$.gtToolCalls[{index}].args.matteVideoTrackIndex",
                        "issue": "missing_matte_video_track_index",
                    }
                )
            track_index = args.get("matteVideoTrackIndex")
            if track_index is not None and (
                isinstance(track_index, bool) or not isinstance(track_index, int) or track_index < 0
            ):
                issues.append(
                    {
                        "path": f"$.gtToolCalls[{index}].args.matteVideoTrackIndex",
                        "issue": "invalid_matte_video_track_index",
                        "value": track_index,
                    }
                )
    return issues


def text_conditioning_issues(source_asset: Any, target: Any) -> list[dict[str, Any]]:
    if not isinstance(target, dict):
        return []
    target_texts: list[str] = []
    for index, call in enumerate(target.get("gtToolCalls") or []):
        if not isinstance(call, dict) or call.get("tool") != "add_graphic_text_layer":
            continue
        args = call.get("args")
        text_document = args.get("textDocument") if isinstance(args, dict) else None
        text = text_document.get("text") if isinstance(text_document, dict) else None
        if not isinstance(text, str):
            return [
                {
                    "path": f"$.gtToolCalls[{index}].args.textDocument.text",
                    "issue": "missing_target_text",
                }
            ]
        if text:
            target_texts.append(text)
    if not target_texts:
        return []
    if not isinstance(source_asset, dict):
        return [{"path": "$.source_asset_json", "issue": "text_target_without_source_asset"}]
    source_texts = source_asset.get("textContent")
    if not isinstance(source_texts, list) or any(not isinstance(item, str) for item in source_texts):
        return [{"path": "$.source_asset_json.textContent", "issue": "missing_text_conditioning"}]
    source_texts = [item for item in source_texts if item]
    if source_texts != target_texts:
        return [
            {
                "path": "$.source_asset_json.textContent",
                "issue": "text_conditioning_mismatch",
                "source": source_texts,
                "target": target_texts,
            }
        ]
    return []


def active_sequence_issues(payload: Any) -> list[dict[str, Any]]:
    project = payload.get("project") if isinstance(payload, dict) else None
    if not isinstance(project, dict):
        return [{"path": "$.project", "issue": "missing_project"}]
    sequences = project.get("sequences") or []
    if not isinstance(sequences, list):
        return [{"path": "$.project.sequences", "issue": "not_list"}]
    if len(sequences) > 1:
        return [{"path": "$.project.sequences", "issue": "multiple_detailed_sequences", "count": len(sequences)}]
    return []


def is_truncated(metadata: dict[str, Any], name: str) -> bool:
    truncation = metadata.get("truncation")
    if not isinstance(truncation, dict):
        return False
    item = truncation.get(name)
    return isinstance(item, dict) and bool(item.get("truncated"))


def check_file(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    stats: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    forbidden_counts: Counter[str] = Counter()
    case_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            stats["rows"] += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                stats["bad_row_json"] += 1
                add_example(examples, args.max_examples, {"line": line_number, "issue": "bad_row_json", "error": str(error)})
                continue

            metadata = row.get("metadata") if isinstance(row, dict) else {}
            if not isinstance(metadata, dict):
                metadata = {}
            case_id = metadata.get("case_id")
            if case_id is not None:
                case_ids.add(str(case_id))
            codec = metadata.get("codec")
            if args.require_codec and codec != args.require_codec:
                stats["codec_mismatch"] += 1
                add_example(
                    examples,
                    args.max_examples,
                    {
                        "line": line_number,
                        "case_id": case_id,
                        "issue": "codec_mismatch",
                        "expected": args.require_codec,
                        "actual": codec,
                    },
                )
            elif codec not in (None, COMPACT_CODEC_VERSION):
                stats["codec_mismatch"] += 1
                add_example(
                    examples,
                    args.max_examples,
                    {"line": line_number, "case_id": case_id, "issue": "unknown_codec", "actual": codec},
                )

            messages = row.get("messages") if isinstance(row, dict) else None
            if not isinstance(messages, list):
                stats["missing_messages"] += 1
                add_example(examples, args.max_examples, {"line": line_number, "issue": "missing_messages"})
                continue

            user = first_message(messages, "user")
            assistant = first_message(messages, "assistant")
            if user is None or assistant is None:
                stats["missing_user_or_assistant"] += 1
                add_example(examples, args.max_examples, {"line": line_number, "issue": "missing_user_or_assistant"})
                continue

            user_text = user.get("content")
            assistant_text = assistant.get("content")
            if not isinstance(user_text, str) or not isinstance(assistant_text, str):
                stats["non_string_content"] += 1
                add_example(examples, args.max_examples, {"line": line_number, "issue": "non_string_content"})
                continue

            for pattern in FORBIDDEN_TEXT_PATTERNS:
                if pattern in user_text or pattern in assistant_text:
                    stats["forbidden_text_pattern"] += 1
                    forbidden_counts[pattern] += 1
                    add_example(
                        examples,
                        args.max_examples,
                        {"line": line_number, "case_id": case_id, "issue": "forbidden_text_pattern", "pattern": pattern},
                    )

            if TRUNCATION_MARKER in user_text or (is_truncated(metadata, "promptState") and not args.allow_prompt_truncation):
                stats["prompt_truncated"] += 1
                add_example(examples, args.max_examples, {"line": line_number, "case_id": case_id, "issue": "prompt_truncated"})

            if TRUNCATION_MARKER in assistant_text or (is_truncated(metadata, "target") and not args.allow_target_truncation):
                stats["target_truncated"] += 1
                add_example(examples, args.max_examples, {"line": line_number, "case_id": case_id, "issue": "target_truncated"})

            try:
                target_payload = decode_json_text(assistant_text)
                stats["target_json_ok"] += 1
            except json.JSONDecodeError as error:
                stats["bad_target_json"] += 1
                add_example(
                    examples,
                    args.max_examples,
                    {"line": line_number, "case_id": case_id, "issue": "bad_target_json", "error": str(error)},
                )
                target_payload = None

            if target_payload is not None:
                counts, paths = count_forbidden_keys(target_payload, TARGET_FORBIDDEN_KEYS)
                if counts:
                    stats["target_forbidden_keys"] += 1
                    forbidden_counts.update(counts)
                    add_example(
                        examples,
                        args.max_examples,
                        {"line": line_number, "case_id": case_id, "issue": "target_forbidden_keys", "counts": dict(counts), "paths": paths},
                    )
                dense = dense_keyframe_paths(target_payload, args.warn_dense_keyframes)
                if dense:
                    stats["target_dense_keyframes_warn"] += 1
                    add_example(
                        examples,
                        args.max_examples,
                        {"line": line_number, "case_id": case_id, "issue": "target_dense_keyframes_warn", "paths": dense},
                    )
                if codec == COMPACT_CODEC_VERSION or args.require_codec == COMPACT_CODEC_VERSION:
                    codec_issues = compact_codec_issues(target_payload, prompt_state=False)
                    if codec_issues:
                        stats["target_compact_codec_issues"] += 1
                        add_example(
                            examples,
                            args.max_examples,
                            {
                                "line": line_number,
                                "case_id": case_id,
                                "issue": "target_compact_codec_issues",
                                "paths": codec_issues,
                            },
                        )
                semantic_issues = effect_semantic_issues(target_payload)
                if semantic_issues:
                    stats["effect_values_not_semantic"] += 1
                    add_example(
                        examples,
                        args.max_examples,
                        {
                            "line": line_number,
                            "case_id": case_id,
                            "issue": "effect_values_not_semantic",
                            "paths": semantic_issues,
                        },
                    )

            try:
                state_payload = extract_json_after_label(user_text, "project_state_json")
                stats["project_state_json_ok"] += 1
            except Exception as error:  # noqa: BLE001
                stats["bad_project_state_json"] += 1
                add_example(
                    examples,
                    args.max_examples,
                    {"line": line_number, "case_id": case_id, "issue": "bad_project_state_json", "error": str(error)},
                )
                state_payload = None

            if state_payload is not None:
                counts, paths = count_forbidden_keys(state_payload, STATE_FORBIDDEN_KEYS)
                if counts:
                    stats["state_forbidden_keys"] += 1
                    forbidden_counts.update(counts)
                    add_example(
                        examples,
                        args.max_examples,
                        {"line": line_number, "case_id": case_id, "issue": "state_forbidden_keys", "counts": dict(counts), "paths": paths},
                    )
                dense = dense_keyframe_paths(state_payload, args.warn_dense_keyframes)
                if dense:
                    stats["state_dense_keyframes_warn"] += 1
                    add_example(
                        examples,
                        args.max_examples,
                        {"line": line_number, "case_id": case_id, "issue": "state_dense_keyframes_warn", "paths": dense},
                    )
                project_item_issues = project_item_extra_key_paths(state_payload)
                if project_item_issues:
                    stats["project_item_extra_keys"] += 1
                    add_example(
                        examples,
                        args.max_examples,
                        {
                            "line": line_number,
                            "case_id": case_id,
                            "issue": "project_item_extra_keys",
                            "paths": project_item_issues,
                        },
                    )
                root_issues = compact_root_item_issues(state_payload)
                if root_issues:
                    stats["root_item_not_compact"] += 1
                    add_example(
                        examples,
                        args.max_examples,
                        {
                            "line": line_number,
                            "case_id": case_id,
                            "issue": "root_item_not_compact",
                            "paths": root_issues,
                        },
                    )
                sequence_issues = active_sequence_issues(state_payload)
                if sequence_issues:
                    stats["multiple_detailed_sequences"] += 1
                    add_example(
                        examples,
                        args.max_examples,
                        {
                            "line": line_number,
                            "case_id": case_id,
                            "issue": "multiple_detailed_sequences",
                            "paths": sequence_issues,
                        },
                    )
                if codec == COMPACT_CODEC_VERSION or args.require_codec == COMPACT_CODEC_VERSION:
                    codec_issues = compact_codec_issues(state_payload, prompt_state=True)
                    if codec_issues:
                        stats["state_compact_codec_issues"] += 1
                        add_example(
                            examples,
                            args.max_examples,
                            {
                                "line": line_number,
                                "case_id": case_id,
                                "issue": "state_compact_codec_issues",
                                "paths": codec_issues,
                            },
                        )

            try:
                source_payload = extract_json_after_label(user_text, "source_asset_json")
                stats["source_asset_json_ok"] += 1
                if isinstance(source_payload, dict):
                    noisy_source_keys = {
                        key
                        for key in source_payload
                        if key not in SOURCE_ASSET_ALLOWED_KEYS
                    }
                    if noisy_source_keys:
                        stats["source_asset_extra_keys"] += 1
                        add_example(
                            examples,
                            args.max_examples,
                            {
                                "line": line_number,
                                "case_id": case_id,
                                "issue": "source_asset_extra_keys",
                                "keys": sorted(noisy_source_keys),
                            },
                        )
                    duration_issues = source_asset_duration_issues(source_payload)
                    if duration_issues:
                        stats["source_asset_invalid_intrinsic_duration"] += 1
                        add_example(
                            examples,
                            args.max_examples,
                            {
                                "line": line_number,
                                "case_id": case_id,
                                "issue": "source_asset_invalid_intrinsic_duration",
                                "paths": duration_issues,
                            },
                        )
                text_issues = text_conditioning_issues(source_payload, target_payload)
                if text_issues:
                    stats["text_conditioning_invalid"] += 1
                    add_example(
                        examples,
                        args.max_examples,
                        {
                            "line": line_number,
                            "case_id": case_id,
                            "issue": "text_conditioning_invalid",
                            "paths": text_issues,
                        },
                    )
            except Exception as error:  # noqa: BLE001
                stats["bad_source_asset_json"] += 1
                add_example(
                    examples,
                    args.max_examples,
                    {"line": line_number, "case_id": case_id, "issue": "bad_source_asset_json", "error": str(error)},
                )

    hard_failure_keys = [
        "bad_row_json",
        "missing_messages",
        "missing_user_or_assistant",
        "non_string_content",
        "codec_mismatch",
        "forbidden_text_pattern",
        "prompt_truncated",
        "target_truncated",
        "bad_target_json",
        "target_forbidden_keys",
        "target_compact_codec_issues",
        "effect_values_not_semantic",
        "bad_project_state_json",
        "state_forbidden_keys",
        "project_item_extra_keys",
        "root_item_not_compact",
        "multiple_detailed_sequences",
        "state_compact_codec_issues",
        "bad_source_asset_json",
        "source_asset_extra_keys",
        "source_asset_invalid_intrinsic_duration",
        "text_conditioning_invalid",
    ]
    hard_failures = sum(stats[key] for key in hard_failure_keys)
    return {
        "path": str(path),
        "rows": stats["rows"],
        "cases": len(case_ids),
        "hardFailures": hard_failures,
        "stats": dict(sorted(stats.items())),
        "forbiddenCounts": dict(sorted(forbidden_counts.items())),
        "examples": examples,
    }


def main() -> int:
    args = parse_args()
    summaries = [check_file(path, args) for path in args.jsonl]
    total_failures = sum(summary["hardFailures"] for summary in summaries)
    output = {
        "ok": total_failures == 0,
        "totalHardFailures": total_failures,
        "files": summaries,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if total_failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
from __future__ import annotations

from prp_config import CREATIVEPR_ROOT, CREATIVEPR_SOURCE_ROOT
import argparse
import copy
import functools
import json
import math
import re
import time
from pathlib import Path
from typing import Any

from keyframe_interpolation import map_interpolation

from media_input_utils import (
    _run_ffprobe_json,
    current_state_video_audio_path,
    ensure_max_audio_duration,
    ensure_minimum_video_frames,
    image_dimensions,
    media_duration_seconds,
    video_dimensions,
)
from implicit_tool_call_bindings import strip_implicit_create_bindings
from atomic_tool_call_converter import convert_tool_call_to_atomic_v1, simplify_single_keyframes, single_keyframe_value
from adaptive_keyframe_reduction import reduce_dense_linear_keyframes
from motion_array_dataset import MotionArrayOmniDataset


SPATIAL_MERGE_SIZE = 2

DEFAULT_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)
DEFAULT_TASK_INSTRUCTION = (
    "You are training an editing agent for Adobe Premiere Pro. "
    "Given the current project video state, the full project state JSON, and the source asset, "
    "predict the exact JSON tool calls needed for this editing step. "
    "Return JSON only."
)
OPAQUE_STATE_KEYS_TO_DROP = {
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
PROMPT_STATE_KEYS_TO_DROP = {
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
}
TARGET_FORBIDDEN_KEYS = {"bakedCurve", "baked_curve"}
ROOT_ITEM_ALLOWED_KEYS = {"name", "node_id", "is_sequence", "children"}
PIL_SAFE_IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".webp",
}
FLOAT_DECIMALS = 4
SOURCE_KINDS_WITH_INTRINSIC_DURATION = {"audio", "video", "sequence_render"}
COMPACT_CODEC_VERSION = "compact-v1"
TARGET_ENVELOPE_VERSION = "gt-tool-calls-wrapper-v1"
COMPACT_CODEC_FORBIDDEN_KEYS = {"styleRuns", "parameterControlType"}


class InvalidIntrinsicDurationError(ValueError):
    def __init__(self, kind: Any) -> None:
        self.kind = kind
        super().__init__(
            f"time-based source asset kind={kind!r} is missing a finite positive intrinsic duration"
        )


STYLE_RUN_FIELD_MAP = {
    "text": "text",
    "font_name": "fontName",
    "font_size": "fontSize",
    "fill_color": "fillColor",
    "fill_visible": "fillVisible",
    "stroke_color": "strokeColor",
    "stroke_width": "strokeWidth",
    "stroke_visible": "strokeVisible",
    "tracking": "tracking",
    "leading": "leading",
    "alignment": "alignment",
    "faux_bold": "fauxBold",
    "faux_italic": "fauxItalic",
    "caps_option": "capsOption",
}


def _style_run_scalar(style_runs: dict[str, Any], key: str) -> tuple[bool, Any]:
    entry = style_runs.get(key)
    if isinstance(entry, dict):
        if "value" in entry:
            return True, entry["value"]
        runs = entry.get("runs")
        if isinstance(runs, list) and runs and isinstance(runs[0], dict) and "value" in runs[0]:
            return True, runs[0]["value"]
        return False, None
    if key in style_runs:
        return True, entry
    return False, None


def _normalize_style_scalar(source_key: str, value: Any) -> Any:
    if source_key in {"fill_color", "stroke_color"}:
        if not isinstance(value, bool) and isinstance(value, int) and 0 <= value <= 0xFFFFFF:
            return f"#{value:06X}"
    return value


def _same_json_value(left: Any, right: Any) -> bool:
    return json.dumps(left, ensure_ascii=False, sort_keys=True, separators=(",", ":")) == json.dumps(
        right,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def encode_keyframe_rows(rows: list[Any]) -> dict[str, Any]:
    rows = map_interpolation(rows, names=True)
    if not rows:
        return {"timeSeconds": [], "values": []}
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("keyframes must be objects")
    required = {"timeSeconds", "value"}
    for index, row in enumerate(rows):
        missing = sorted(required - set(row))
        if missing:
            raise ValueError(f"keyframe {index} is missing required fields {missing}")
    schema = set(rows[0])
    for index, row in enumerate(rows[1:], 1):
        if set(row) != schema:
            raise ValueError(f"keyframe {index} has inconsistent fields")

    encoded: dict[str, Any] = {
        "timeSeconds": [row["timeSeconds"] for row in rows],
        "values": [row["value"] for row in rows],
    }
    for key in rows[0]:
        if key in required:
            continue
        column = [row[key] for row in rows]
        first = column[0]
        # Lists always remain columns so a constant vector cannot be confused
        # with a varying column during deterministic decoding.
        if not isinstance(first, list) and all(_same_json_value(first, item) for item in column[1:]):
            encoded[key] = first
        else:
            encoded[key] = column
    return encoded


def decode_keyframe_columns(columns: dict[str, Any]) -> list[dict[str, Any]]:
    times = columns.get("timeSeconds")
    values = columns.get("values")
    if not isinstance(times, list) or not isinstance(values, list):
        raise ValueError("columnar keyframes require timeSeconds and values arrays")
    if len(times) != len(values):
        raise ValueError("columnar keyframe timeSeconds/values length mismatch")
    count = len(times)
    rows = [{"timeSeconds": times[index], "value": values[index]} for index in range(count)]
    for key, encoded in columns.items():
        if key in {"timeSeconds", "values"}:
            continue
        if isinstance(encoded, list):
            if len(encoded) != count:
                raise ValueError(f"columnar keyframe field {key!r} has length {len(encoded)}, expected {count}")
            for index, value in enumerate(encoded):
                rows[index][key] = value
        else:
            for row in rows:
                row[key] = encoded
    return map_interpolation(rows, names=False)


def _is_keyframe_columns(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("timeSeconds"), list)
        and isinstance(value.get("values"), list)
    )


def encode_property_array(properties: list[Any]) -> dict[str, Any]:
    encoded: dict[str, Any] = {}
    seen_indexes: set[int] = set()
    for position, prop in enumerate(properties):
        if not isinstance(prop, dict):
            raise ValueError(f"property {position} must be an object")
        index = prop.get("index")
        display_name = prop.get("display_name")
        if display_name is None:
            display_name = prop.get("displayName")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f"property {position} has invalid index {index!r}")
        if not isinstance(display_name, str) or not display_name:
            raise ValueError(f"property {position} has no display_name")
        if index in seen_indexes:
            raise ValueError(f"duplicate property index {index}")
        seen_indexes.add(index)
        key = f"{index}:{display_name}"
        if key in encoded:
            raise ValueError(f"duplicate compact property key {key!r}")
        has_value = "value" in prop

        metadata: dict[str, Any] = {}
        for metadata_key, metadata_value in prop.items():
            if metadata_key in {"index", "display_name", "displayName", "value"}:
                continue
            if metadata_key == "parameterControlType":
                if metadata_value not in (None, 0):
                    if "controlType" in prop:
                        raise ValueError(f"property {position} contains both parameterControlType and controlType")
                    metadata["controlType"] = metadata_value
                continue
            metadata[metadata_key] = metadata_value

        if not has_value:
            if not metadata:
                raise ValueError(f"property {position} has neither value nor metadata")
            encoded[key] = metadata
        else:
            value = prop["value"]
            if metadata or isinstance(value, dict):
                encoded[key] = {"value": value, **metadata}
            else:
                encoded[key] = value
    return encoded


def _is_property_array(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    for prop in value:
        if not isinstance(prop, dict):
            return False
        index = prop.get("index")
        display_name = prop.get("display_name", prop.get("displayName"))
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            return False
        if not isinstance(display_name, str) or not display_name:
            return False
    return True


def _is_compact_property_map(value: Any) -> bool:
    if not isinstance(value, dict) or not value:
        return False
    for key in value:
        index_text, separator, display_name = key.partition(":")
        if not separator or not index_text.isdigit() or not display_name:
            return False
    return True


def decode_property_map(properties: dict[str, Any]) -> list[dict[str, Any]]:
    decoded: list[dict[str, Any]] = []
    seen_indexes: set[int] = set()
    for key, encoded in properties.items():
        index_text, separator, display_name = key.partition(":")
        if not separator or not index_text.isdigit() or not display_name:
            raise ValueError(f"invalid compact property key {key!r}")
        index = int(index_text)
        if index in seen_indexes:
            raise ValueError(f"duplicate compact property index {index}")
        seen_indexes.add(index)
        prop: dict[str, Any] = {"index": index, "display_name": display_name}
        if isinstance(encoded, dict):
            if "value" in encoded:
                prop["value"] = encoded["value"]
            for metadata_key, metadata_value in encoded.items():
                if metadata_key == "value":
                    continue
                if metadata_key == "controlType":
                    prop["parameterControlType"] = metadata_value
                else:
                    prop[metadata_key] = metadata_value
        else:
            prop["value"] = encoded
        decoded.append(prop)
    decoded.sort(key=lambda item: item["index"])
    return decoded


def expand_compact_model_payload(payload: Any) -> Any:
    """Expand compact property/keyframe structures for legacy tool executors."""
    if isinstance(payload, list):
        return [expand_compact_model_payload(item) for item in payload]
    if not isinstance(payload, dict):
        return payload
    if "interpolation" in payload:
        payload = {**payload, "interpolation": map_interpolation(
            {"interpolation": payload["interpolation"]}, names=False)["interpolation"]}
    source = payload
    if payload.get("component") == "fast_blur" and isinstance(payload.get("properties"), dict):
        source = {
            **{key: value for key, value in payload.items() if key not in {"component", "properties"}},
            "tool": "apply_fast_blur_effect",
            "args": payload["properties"],
        }
    if payload.get("tool") and isinstance(payload.get("args"), dict):
        args = payload["args"]
        flattened_keyframes = {
            key: value for key, value in args.items() if _is_keyframe_columns(value)
        }
        if flattened_keyframes:
            source = dict(payload)
            source["args"] = {
                key: value for key, value in args.items() if key not in flattened_keyframes
            }
            existing = source["args"].get("keyframesByProperty")
            merged = dict(existing) if isinstance(existing, dict) else {}
            merged.update(flattened_keyframes)
            source["args"]["keyframesByProperty"] = merged
    if payload.get("tool") == "set_clip_effect_param" and isinstance(payload.get("args"), dict):
        args = payload["args"]
        if _is_compact_property_map(args.get("value")):
            source = dict(payload)
            source["args"] = dict(args)
            source["args"]["value"] = decode_property_map(args["value"])
    expanded: dict[str, Any] = {}
    for key, value in source.items():
        if key == "properties" and isinstance(value, dict):
            value = decode_property_map(value)
        elif key == "keyframes" and isinstance(value, dict):
            value = decode_keyframe_columns(value)
        elif key == "keyframesByProperty" and isinstance(value, dict):
            value = {
                property_name: decode_keyframe_columns(columns) if isinstance(columns, dict) else columns
                for property_name, columns in value.items()
            }
        expanded[key] = expand_compact_model_payload(value)
    return expanded


def _time_seconds(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("seconds")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _is_timeline_clip(payload: dict[str, Any]) -> bool:
    start = payload.get("startTimeSeconds", payload.get("start"))
    end = payload.get("endTimeSeconds", payload.get("end"))
    return (
        _time_seconds(start) is not None
        and _time_seconds(end) is not None
        and (payload.get("kind") == "clip" or "project_item" in payload or "components" in payload)
    )


def compact_model_payload(payload: Any, *, omit_clip_duration: bool) -> Any:
    if isinstance(payload, dict) and "interpolation" in payload:
        payload = map_interpolation(payload, names=True)
    if isinstance(payload, dict):
        single, value = single_keyframe_value(payload)
        if single:
            return compact_model_payload(value, omit_clip_duration=omit_clip_duration)
        if "keyframes" in payload or "keyframesByProperty" in payload:
            simplified = simplify_single_keyframes(payload)
            if not isinstance(simplified, dict):
                return compact_model_payload(simplified, omit_clip_duration=omit_clip_duration)
            payload = simplified
    if isinstance(payload, list):
        return [compact_model_payload(item, omit_clip_duration=omit_clip_duration) for item in payload]
    if not isinstance(payload, dict):
        return payload

    source = dict(payload)
    if source.get("tool") == "set_clip_effect_param" and isinstance(source.get("args"), dict):
        args = source["args"]
        if _is_property_array(args.get("value")):
            source["args"] = dict(args)
            source["args"]["value"] = encode_property_array(args["value"])
    style_runs = source.get("styleRuns")
    if "styleRuns" in source:
        if not isinstance(style_runs, dict):
            raise ValueError("styleRuns must be an object before compact removal")
        for source_key, target_key in STYLE_RUN_FIELD_MAP.items():
            if target_key in source:
                continue
            found, value = _style_run_scalar(style_runs, source_key)
            if found and value is not None:
                source[target_key] = _normalize_style_scalar(source_key, value)
        del source["styleRuns"]

    omit_duration = omit_clip_duration and _is_timeline_clip(source)
    if omit_duration:
        start = _time_seconds(source.get("startTimeSeconds", source.get("start")))
        end = _time_seconds(source.get("endTimeSeconds", source.get("end")))
        if start is None or end is None or end < start:
            raise ValueError(f"timeline clip has invalid range: start={start!r}, end={end!r}")

    compacted: dict[str, Any] = {}
    flattened_keyframes: dict[str, Any] = {}
    for key, value in source.items():
        if omit_duration and key == "duration":
            continue
        if key == "properties" and isinstance(value, list):
            value = encode_property_array(value)
        elif key == "keyframes" and isinstance(value, list):
            value = encode_keyframe_rows(value)
        elif key == "keyframesByProperty" and isinstance(value, dict):
            flattened_keyframes = {
                property_name: encode_keyframe_rows(rows) if isinstance(rows, list) else rows
                for property_name, rows in value.items()
            }
            continue
        compacted[key] = compact_model_payload(value, omit_clip_duration=omit_clip_duration)
    for property_name, columns in flattened_keyframes.items():
        compacted[property_name] = compact_model_payload(
            columns,
            omit_clip_duration=omit_clip_duration,
        )
    return compacted


def compact_text_param_payload(payload: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    scalar_mappings = {
        "text": "text",
        "font_name": "fontName",
        "font_size": "fontSize",
        "fill_color": "fillColor",
        "fill_visible": "fillVisible",
        "stroke_color": "strokeColor",
        "stroke_width": "strokeWidth",
        "stroke_visible": "strokeVisible",
        "tracking": "tracking",
        "alignment": "alignment",
        "leading": "leading",
        "is_bold": "isBold",
        "faux_bold": "fauxBold",
        "faux_italic": "fauxItalic",
        "caps_option": "capsOption",
        "text_mode": "textMode",
        "text_mode_source": "textModeSource",
        "text_mode_execution": "textModeExecution",
        "text_mode_confidence": "textModeConfidence",
    }
    for source_key, target_key in scalar_mappings.items():
        value = payload.get(source_key)
        if value is not None:
            summary[target_key] = _normalize_style_scalar(source_key, value)

    position = payload.get("position")
    if isinstance(position, dict):
        compact_position = {
            key: position[key]
            for key in ("x", "baseline", "angle", "object_leading", "vertical_text")
            if position.get(key) is not None
        }
        if compact_position:
            summary["position"] = compact_position

    bounds = payload.get("bounds")
    if not isinstance(bounds, dict):
        bounds = ((payload.get("inferred_layout") or {}).get("bounds") or {})
    if isinstance(bounds, dict):
        compact_bounds = {k: bounds[k] for k in ("width", "height") if bounds.get(k) is not None}
        if compact_bounds:
            summary["bounds"] = compact_bounds

    shadow = payload.get("shadow")
    if not isinstance(shadow, dict):
        shadow = ((payload.get("inferred_layout") or {}).get("shadow") or {})
    if isinstance(shadow, dict):
        compact_shadow = {k: shadow[k] for k in ("opacity", "distance", "spread") if shadow.get(k) is not None}
        if compact_shadow:
            summary["shadow"] = compact_shadow

    runs = payload.get("runs") or []
    if runs and isinstance(runs[0], dict):
        inferred_style = runs[0].get("inferred_style") or {}
        if isinstance(inferred_style, dict):
            for source_key, target_key in STYLE_RUN_FIELD_MAP.items():
                value = inferred_style.get(source_key)
                if value is not None:
                    summary.setdefault(target_key, _normalize_style_scalar(source_key, value))
            if inferred_style.get("is_bold") is not None:
                summary.setdefault("isBold", inferred_style["is_bold"])
    return summary


def compact_gt_tool_call_payload(payload: Any) -> Any:
    if isinstance(payload, dict):
        if payload.get("format") == "text_param_flatbuffer":
            return compact_text_param_payload(payload)
        compacted: dict[str, Any] = {}
        raw_source_text = payload.get("rawSourceText")
        for key, value in payload.items():
            if key == "step" and "tool" in payload and "args" in payload:
                continue
            if key == "rawSourceText" and isinstance(value, dict):
                continue
            compacted[key] = compact_gt_tool_call_payload(value)
        if isinstance(raw_source_text, dict):
            for key, value in compact_text_param_payload(raw_source_text).items():
                compacted.setdefault(key, value)
        return compacted
    if isinstance(payload, list):
        return [compact_gt_tool_call_payload(item) for item in payload]
    return payload


def compact_numeric_precision(payload: Any, *, decimals: int = FLOAT_DECIMALS) -> Any:
    if isinstance(payload, bool) or payload is None:
        return payload
    if isinstance(payload, float):
        rounded = round(payload, decimals)
        if rounded.is_integer():
            return int(rounded)
        return rounded
    if isinstance(payload, dict):
        return {key: compact_numeric_precision(value, decimals=decimals) for key, value in payload.items()}
    if isinstance(payload, list):
        return [compact_numeric_precision(item, decimals=decimals) for item in payload]
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export MotionArray Qwen-Omni samples to ms-swift jsonl.")
    parser.add_argument("--case-id", action="append", default=None, help="Case id(s) to export.")
    parser.add_argument("--case-list", type=Path, help="Text file with one case id per line.")
    parser.add_argument("--dataset-root", default=str(CREATIVEPR_ROOT))
    parser.add_argument("--download-root", default=str(CREATIVEPR_SOURCE_ROOT))
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-prompt-state-chars", type=int, default=10000)
    parser.add_argument("--max-target-chars", type=int, default=1000)
    parser.add_argument(
        "--skip-truncated-targets",
        action="store_true",
        help="Skip samples whose target tool-call JSON exceeds --max-target-chars instead of writing truncated labels.",
    )
    parser.add_argument(
        "--skip-truncated-prompts",
        action="store_true",
        help="Skip samples whose prompt state JSON exceeds --max-prompt-state-chars instead of writing truncated inputs.",
    )
    parser.add_argument("--video-fps", type=float, default=None)
    parser.add_argument("--video-num-frames", type=int)
    parser.add_argument("--vision-max-pixels", type=int, default=None)
    parser.add_argument("--vision-min-pixels", type=int, default=None)
    parser.add_argument("--max-ratio", type=int, default=200)
    parser.add_argument("--audio-max-seconds", type=float)
    parser.add_argument("--audio-max-samples", type=int)
    parser.add_argument(
        "--skip-media-checks",
        action="store_true",
        help="Skip per-sample media validation/repair/probing and emit paths directly.",
    )
    parser.add_argument(
        "--prefer-clean-training-steps",
        action="store_true",
        help="Use *.training_clean.forward_steps.json sidecars when present.",
    )
    parser.add_argument(
        "--require-clean-training-steps",
        action="store_true",
        help="Fail when a requested case has no *.training_clean.forward_steps.json sidecar.",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=100,
        help="Print export progress every N emitted/skipped samples. Use 0 to disable.",
    )
    return parser.parse_args()


def read_case_list(path: Path | None) -> list[str]:
    if path is None:
        return []
    case_ids: list[str] = []
    with path.expanduser().open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text and not text.startswith("#"):
                case_ids.append(text)
    return case_ids


def round_by_factor(number: float, factor: int) -> int:
    return round(number / factor) * factor


def ceil_by_factor(number: float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def floor_by_factor(number: float, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize_with_ratio(
    height: int,
    width: int,
    *,
    factor: int,
    min_pixels: int | None,
    max_pixels: int | None,
    max_ratio: int,
) -> tuple[int, int]:
    if min(height, width) <= 0:
        raise ValueError(f"non-positive dimensions: {width}x{height}")
    ratio = max(height, width) / min(height, width)
    if ratio > max_ratio:
        raise ValueError(f"absolute aspect ratio must be smaller than {max_ratio}, got {ratio}")
    resolved_min_pixels = min_pixels if min_pixels is not None else 4 * factor * factor
    resolved_max_pixels = max_pixels if max_pixels is not None else 16384 * factor * factor
    if resolved_max_pixels < resolved_min_pixels:
        raise ValueError("max_pixels must be >= min_pixels")
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > resolved_max_pixels:
        beta = math.sqrt((height * width) / resolved_max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < resolved_min_pixels:
        beta = math.sqrt(resolved_min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def compact_state_for_prompt(
    payload: Any,
    *,
    in_root_tree: bool = False,
    in_project_item: bool = False,
    video_tracks: list[dict[str, Any]] | None = None,
) -> Any:
    if isinstance(payload, dict):
        compacted = {}
        is_timeline_clip = _is_timeline_clip(payload)
        clip_time_fields = {
            "start": "startTimeSeconds",
            "end": "endTimeSeconds",
            "in_point": "sourceInSeconds",
            "out_point": "sourceOutSeconds",
        }
        local_video_tracks = payload.get("video_tracks") if isinstance(payload.get("video_tracks"), list) else video_tracks
        for key, value in payload.items():
            if key in OPAQUE_STATE_KEYS_TO_DROP or key in PROMPT_STATE_KEYS_TO_DROP:
                continue
            if in_project_item and key in {"in_point", "out_point"}:
                continue
            # Enforce compact root-item output at the final compaction boundary as
            # well as in build_prompt_state_view(). This makes it impossible for a
            # precomputed prompt_state_json to bypass root pruning again.
            if key == "root_item":
                pruned_root = prune_root_item_for_prompt(value)
                if pruned_root is not None:
                    compacted[key] = compact_state_for_prompt(pruned_root, in_root_tree=True)
                continue
            if key == "type":
                continue
            if is_timeline_clip and key in clip_time_fields:
                seconds_value = _time_seconds(value)
                if seconds_value is not None:
                    compacted[clip_time_fields[key]] = seconds_value
                continue
            if is_timeline_clip and key == "components" and isinstance(value, list):
                clip_node_id = payload.get("node_id")
                clip_alias = f"clip:{clip_node_id}" if clip_node_id is not None else None
                compacted_components = []
                for component in value:
                    canonical = compact_component_for_prompt(
                        component,
                        clip_alias=clip_alias,
                        video_tracks=local_video_tracks,
                    )
                    if canonical is not None:
                        compacted_components.append(
                            compact_state_for_prompt(
                                canonical,
                                video_tracks=local_video_tracks,
                            )
                        )
                if compacted_components:
                    compacted[key] = compacted_components
                continue
            if key == "is_offline" and value is False:
                continue
            if key == "disabled" and value is False:
                continue
            if key == "match_name" and value == "":
                continue
            compacted_value = compact_state_for_prompt(
                value,
                in_root_tree=in_root_tree or key == "root_item",
                in_project_item=key == "project_item",
                video_tracks=local_video_tracks,
            )
            if isinstance(compacted_value, list) and not compacted_value:
                continue
            compacted[key] = compacted_value
        return compacted
    if isinstance(payload, list):
        return [
            compact_state_for_prompt(
                item,
                in_root_tree=in_root_tree,
                in_project_item=in_project_item,
                video_tracks=video_tracks,
            )
            for item in payload
        ]
    return payload


def _converter_property(prop: Any) -> Any:
    if not isinstance(prop, dict):
        return copy.deepcopy(prop)
    result = copy.deepcopy(prop)
    if "displayName" not in result and result.get("display_name") is not None:
        result["displayName"] = result.pop("display_name")
    nested = result.get("properties")
    if isinstance(nested, list):
        result["properties"] = [_converter_property(item) for item in nested]
    return result


def state_component_payload(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """Name state components independently of the executable target envelope."""
    if tool == "ensure_clip_effect":
        identity = str(args.get("matchName") or args.get("displayName") or "unknown_effect")
        identity = re.sub(r"^(?:AE|PR)\.ADBE\s+", "", identity)
        name = re.sub(r"[^\w]+", "_", identity).strip("_").lower()
    else:
        name = tool
        for prefix in ("apply_", "set_clip_", "set_", "add_"):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        for suffix in ("_effect", "_component"):
            if name.endswith(suffix):
                name = name[:-len(suffix)]
                break
    return {"component": name, "properties": args}


def compact_component_for_prompt(
    component: Any,
    *,
    clip_alias: str | None,
    video_tracks: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Use target parameter names inside a state-only component envelope."""
    if not isinstance(component, dict) or not clip_alias:
        return None
    if isinstance(component.get("component"), str) and isinstance(component.get("properties"), dict):
        return copy.deepcopy(component)
    if isinstance(component.get("tool"), str) and isinstance(component.get("args"), dict):
        return state_component_payload(component["tool"], copy.deepcopy(component["args"]))
    properties = component.get("properties")
    if isinstance(properties, dict):
        args: dict[str, Any] = {}
        for key, value in properties.items():
            _index, separator, logical_name = str(key).partition(":")
            args[logical_name if separator else str(key)] = copy.deepcopy(value)
        tool = component.get("tool")
        if not isinstance(tool, str) or not tool:
            tool = {
                "AE.ADBE Motion": "set_clip_motion",
                "AE.ADBE Opacity": "set_clip_opacity",
            }.get(str(component.get("match_name") or component.get("matchName") or ""), "ensure_clip_effect")
        if tool == "ensure_clip_effect":
            match_name = component.get("match_name", component.get("matchName"))
            display_name = component.get("display_name", component.get("displayName"))
            if match_name is not None:
                args.setdefault("matchName", match_name)
            if display_name is not None:
                args.setdefault("displayName", display_name)
        return state_component_payload(tool, args)
    snapshot = copy.deepcopy(component)
    if "displayName" not in snapshot and snapshot.get("display_name") is not None:
        snapshot["displayName"] = snapshot.pop("display_name")
    if "matchName" not in snapshot and snapshot.get("match_name") is not None:
        snapshot["matchName"] = snapshot.pop("match_name")
    if isinstance(snapshot.get("properties"), list):
        snapshot["properties"] = [_converter_property(item) for item in snapshot["properties"]]
    converted = convert_tool_call_to_atomic_v1(
        {
            "tool": "apply_clip_component_snapshot",
            "args": {"clipAlias": clip_alias, "componentSnapshot": snapshot},
        },
        video_tracks=video_tracks,
    )
    if not converted:
        return None
    call = copy.deepcopy(converted[0])
    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    args.pop("clipAlias", None)
    args.pop("componentAlias", None)
    call["args"] = args
    call.pop("step", None)
    return state_component_payload(str(call.get("tool") or "unknown_effect"), args)


def prune_root_item_for_prompt(
    node: dict[str, Any] | None,
    *,
    is_root: bool = True,
) -> dict[str, Any] | None:
    """Keep created sequences, used assets, and only their folder ancestry.

    ``materialize_prompt_project_state_json`` first removes future/unused project
    items. This final boundary strips metadata while preserving the selected
    type-1 project-item leaves. Empty folders are not retained.
    """
    if not isinstance(node, dict):
        return None
    children: list[dict[str, Any]] = []
    for child in node.get("children") or []:
        pruned_child = prune_root_item_for_prompt(child, is_root=False)
        if pruned_child is not None:
            children.append(pruned_child)
    node_type = node.get("type")
    compact_leaf = node_type is None and not children
    asset_leaf = node_type == 1 and not children
    keep = is_root or bool(node.get("is_sequence")) or bool(children) or asset_leaf or compact_leaf
    if not keep:
        return None
    payload = {key: node.get(key) for key in ("name", "node_id", "is_sequence") if node.get(key) is not None}
    if children:
        payload["children"] = children
    return payload


def forbidden_key_paths(payload: Any, forbidden_keys: set[str], *, path: str = "$") -> list[str]:
    paths: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            child_path = f"{path}.{key}"
            if key in forbidden_keys:
                paths.append(child_path)
            paths.extend(forbidden_key_paths(value, forbidden_keys, path=child_path))
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            paths.extend(forbidden_key_paths(value, forbidden_keys, path=f"{path}[{index}]"))
    return paths


def validate_compact_root_item(node: Any, *, path: str = "$.project.root_item", is_root: bool = True) -> list[str]:
    issues: list[str] = []
    if node is None:
        return issues
    if not isinstance(node, dict):
        return [f"{path}: expected object or null"]
    extra_keys = sorted(set(node) - ROOT_ITEM_ALLOWED_KEYS)
    if extra_keys:
        issues.append(f"{path}: forbidden keys {extra_keys}")
    children = node.get("children") or []
    if not isinstance(children, list):
        issues.append(f"{path}.children: expected list")
        children = []
    for index, child in enumerate(children):
        issues.extend(validate_compact_root_item(child, path=f"{path}.children[{index}]", is_root=False))
    return issues


def build_prompt_state_view(sample: dict[str, Any]) -> dict[str, Any]:
    precomputed_prompt_state = sample["input"].get("prompt_state_json")
    if isinstance(precomputed_prompt_state, dict):
        # Export samples normally take this path. The old early return bypassed
        # prune_root_item_for_prompt() entirely and leaked full leaf metadata.
        prompt_state = copy.deepcopy(precomputed_prompt_state)
        project = prompt_state.get("project")
        if isinstance(project, dict):
            project["root_item"] = prune_root_item_for_prompt(project.get("root_item"))
            sequences = project.get("sequences")
            if isinstance(sequences, list) and len(sequences) > 1:
                project["sequences"] = sequences[:1]
        return prompt_state
    full_state = sample["input"]["state_json"]
    current_sequence_state = sample["input"].get("current_sequence_state_json")
    project = full_state.get("project") or {}
    prompt_project = {
        "name": project.get("name"),
        "path": project.get("path"),
        "target_project_path": project.get("target_project_path"),
        "active_sequence_alias": project.get("active_sequence_alias"),
        # Keep only already-created sequences and already-used assets.
        "root_item": prune_root_item_for_prompt(project.get("root_item")),
        # Only include the active sequence's detailed timeline state in the prompt.
        "sequences": [current_sequence_state] if isinstance(current_sequence_state, dict) else [],
    }
    return {"project": prompt_project}


def source_asset_duration_seconds(source_asset: dict[str, Any]) -> float | None:
    # Only time-based media have an intrinsic source duration. Still images and
    # generated matte/title snapshots must not inherit the target clip length.
    if source_asset.get("kind") not in SOURCE_KINDS_WITH_INTRINSIC_DURATION:
        return None
    for key in ("durationSeconds", "sourceDurationSeconds"):
        value = source_asset.get(key)
        if not isinstance(value, bool) and isinstance(value, (int, float)):
            try:
                numeric_value = float(value)
            except (OverflowError, ValueError):
                continue
            if math.isfinite(numeric_value) and numeric_value > 0:
                return numeric_value
    path_text = None
    if source_asset.get("kind") == "sequence_render":
        path_text = source_asset.get("resolvedRenderVideoPath")
    if path_text is None:
        path_text = source_asset.get("resolvedFilePath")
    if isinstance(path_text, str):
        duration = media_duration_seconds(path_text)
        if duration is not None and math.isfinite(duration) and duration > 0:
            return duration
    return None


def source_asset_project_item_alias(source_asset: dict[str, Any]) -> str | None:
    value = source_asset.get("projectItemAlias")
    if isinstance(value, str):
        return value
    return None


def video_display_dimensions(path: str | Path) -> tuple[int, int] | None:
    payload = _run_ffprobe_json(Path(path).expanduser().resolve()) or {}
    for stream in payload.get("streams") or []:
        if not isinstance(stream, dict) or stream.get("codec_type") != "video":
            continue
        try:
            width = int(stream.get("width"))
            height = int(stream.get("height"))
        except (TypeError, ValueError):
            return None
        ratio_text = str(stream.get("sample_aspect_ratio") or "1:1")
        try:
            numerator, denominator = (int(part) for part in ratio_text.split(":", 1))
        except (TypeError, ValueError):
            numerator, denominator = 1, 1
        if width <= 0 or height <= 0 or numerator <= 0 or denominator <= 0:
            return None
        return round(width * numerator / denominator), height
    return None


def source_asset_display_size(source_asset: dict[str, Any]) -> list[int] | None:
    existing = source_asset.get("sourceDisplaySize")
    if isinstance(existing, (list, tuple)) and len(existing) == 2:
        try:
            width, height = (int(existing[0]), int(existing[1]))
        except (TypeError, ValueError):
            pass
        else:
            if width > 0 and height > 0:
                return [width, height]

    kind = source_asset.get("kind")
    if kind == "image":
        path = source_asset.get("resolvedFilePath")
        dimensions = image_dimensions(path) if isinstance(path, str) else None
    elif kind in {"video", "sequence_render"}:
        path = (
            source_asset.get("resolvedRenderVideoPath")
            if kind == "sequence_render"
            else source_asset.get("resolvedFilePath")
        )
        dimensions = video_display_dimensions(path) if isinstance(path, str) else None
    else:
        dimensions = None
    return [int(dimensions[0]), int(dimensions[1])] if dimensions else None


def target_added_text_content(sample: dict[str, Any]) -> list[str]:
    text_content: list[str] = []
    for call in sample.get("output", {}).get("gt_tool_calls") or []:
        if not isinstance(call, dict) or call.get("tool") != "add_graphic_text_layer":
            continue
        args = call.get("args")
        text_document = args.get("textDocument") if isinstance(args, dict) else None
        text = text_document.get("text") if isinstance(text_document, dict) else None
        if not isinstance(text, str):
            raise ValueError("add_graphic_text_layer is missing args.textDocument.text")
        if text:
            text_content.append(text)
    return text_content


def source_text_content(source_asset: dict[str, Any], *, sample: dict[str, Any]) -> list[str] | None:
    source_value = source_asset.get("textContent")
    if source_value is None:
        source_texts: list[str] = []
    elif isinstance(source_value, list) and all(isinstance(item, str) for item in source_value):
        source_texts = [item for item in source_value if item]
    else:
        raise ValueError("text source asset textContent must be a string array")

    target_texts = target_added_text_content(sample)
    if target_texts:
        if not source_texts:
            raise ValueError("text-creation target has no sourceAsset.textContent conditioning")
        if source_texts != target_texts:
            raise ValueError(
                "sourceAsset.textContent does not match add_graphic_text_layer targets: "
                f"source={source_texts!r} target={target_texts!r}"
            )
        return source_texts
    return source_texts or None


def compact_source_asset_for_prompt(
    source_asset: dict[str, Any] | None,
    *,
    sample: dict[str, Any],
) -> dict[str, Any] | None:
    if not isinstance(source_asset, dict):
        return None
    project_item_alias = source_asset_project_item_alias(source_asset)
    if project_item_alias is None:
        for call in sample.get("output", {}).get("gt_tool_calls") or []:
            if not isinstance(call, dict) or call.get("tool") != "create_clip_from_project_item":
                continue
            args = call.get("args") if isinstance(call.get("args"), dict) else {}
            candidate = args.get("projectItemAlias")
            if isinstance(candidate, str) and candidate:
                project_item_alias = candidate
                break
    compacted = {
        "kind": source_asset.get("kind"),
        "name": source_asset.get("name"),
        "projectItemAlias": project_item_alias,
    }
    duration = source_asset_duration_seconds(source_asset)
    kind = source_asset.get("kind")
    sequence_policy = source_asset.get("_sequenceRenderPolicy")
    render_required = not (
        kind == "sequence_render"
        and isinstance(sequence_policy, dict)
        and sequence_policy.get("base_render_required") is False
    )
    if kind in SOURCE_KINDS_WITH_INTRINSIC_DURATION and duration is None and render_required:
        raise InvalidIntrinsicDurationError(kind)
    if duration is not None:
        compacted["durationSeconds"] = duration
    display_size = source_asset_display_size(source_asset)
    if display_size is not None:
        compacted["sourceDisplaySize"] = display_size
    text_content = source_text_content(source_asset, sample=sample)
    if text_content is not None:
        compacted["textContent"] = text_content
    return compacted


def truncate_text(text: str, max_chars: int) -> tuple[str, dict[str, Any]]:
    original_chars = len(text)
    if max_chars <= 0 or original_chars <= max_chars:
        return text, {
            "truncated": False,
            "originalChars": original_chars,
            "finalChars": original_chars,
            "maxChars": max_chars,
        }
    truncated_text = text[: max_chars - 32] + "\n...<truncated_for_training>..."
    return truncated_text, {
        "truncated": True,
        "originalChars": original_chars,
        "finalChars": len(truncated_text),
        "maxChars": max_chars,
    }


def build_target_json(sample: dict[str, Any], max_target_chars: int) -> tuple[str, dict[str, Any]]:
    target = {
        "gtToolCalls": compact_numeric_precision(
            compact_model_payload(
                compact_gt_tool_call_payload(
                    reduce_dense_linear_keyframes(
                        strip_implicit_create_bindings(sample["output"]["gt_tool_calls"])
                    )
                ),
                omit_clip_duration=False,
            )
        )
    }
    forbidden_paths = forbidden_key_paths(target, TARGET_FORBIDDEN_KEYS | COMPACT_CODEC_FORBIDDEN_KEYS)
    if forbidden_paths:
        raise ValueError(
            "training target violates raw-curve contract; forbidden baked curve fields: "
            + ", ".join(forbidden_paths[:20])
        )
    return truncate_text(json.dumps(target, ensure_ascii=False, separators=(",", ":")), max_target_chars)


def implicit_create_bindings_for_sample(sample: dict[str, Any]) -> list[dict[str, str]]:
    bindings: list[dict[str, str]] = []
    for call in sample.get("output", {}).get("gt_tool_calls") or []:
        if not isinstance(call, dict) or call.get("tool") != "create_clip_from_project_item":
            continue
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        bindings.append({
            key: args[key]
            for key in ("clipAlias", "sequenceAlias", "projectItemAlias")
            if isinstance(args.get(key), str) and args.get(key)
        })
    return bindings


def build_user_text(sample: dict[str, Any], max_prompt_state_chars: int) -> tuple[str, dict[str, Any]]:
    compact_state = compact_numeric_precision(
        compact_model_payload(
            compact_state_for_prompt(
                reduce_dense_linear_keyframes(build_prompt_state_view(sample))
            ),
            omit_clip_duration=True,
        )
    )
    project = compact_state.get("project") if isinstance(compact_state, dict) else None
    root_item = project.get("root_item") if isinstance(project, dict) else None
    root_issues = validate_compact_root_item(root_item)
    if root_issues:
        raise ValueError("training prompt violates compact root-item contract: " + "; ".join(root_issues[:20]))
    forbidden_paths = forbidden_key_paths(
        compact_state,
        PROMPT_STATE_KEYS_TO_DROP | OPAQUE_STATE_KEYS_TO_DROP | COMPACT_CODEC_FORBIDDEN_KEYS,
    )
    if forbidden_paths:
        raise ValueError(
            "training prompt contains forbidden state fields after compaction: " + ", ".join(forbidden_paths[:20])
        )
    state_json_text, state_truncation = truncate_text(
        json.dumps(compact_state, ensure_ascii=False, separators=(",", ":")),
        max_prompt_state_chars,
    )
    source_asset_text = json.dumps(
        compact_numeric_precision(compact_source_asset_for_prompt(sample["input"].get("source_asset"), sample=sample)),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return (
        "\n".join(
            [
                DEFAULT_TASK_INSTRUCTION,
                "",
                f"case_id: {sample['case_id']}",
                f"step_index: {sample['step_index']}",
                f"sequence_name: {sample['sequence_name']}",
                "",
                "Media role guide:",
                "- 'Current state video' means the rendered timeline state before this editing step.",
                "- 'Source asset ...' means the asset that should be inserted or manipulated in this step.",
                "- In project_state_json below, the project tree includes only already-created sequences, already-used assets, and their folder ancestry.",
                "- In project_state_json below, only the active sequence listed in active_sequence_alias has detailed timeline state under project.sequences.",
                "",
                "source_asset_json:",
                source_asset_text,
                "",
                "project_state_json:",
                state_json_text,
                "",
                "Return the exact JSON tool calls for this step.",
            ]
        ),
        state_truncation,
    )


def build_media_prefix_and_payloads(
    sample: dict[str, Any],
    *,
    vision_min_pixels: int | None,
    vision_max_pixels: int | None,
    max_ratio: int,
    audio_max_seconds: float | None,
    audio_max_samples: int | None,
    skip_media_checks: bool = False,
) -> tuple[str, list[str], list[str], list[str], bool, list[dict[str, Any]]]:
    media_prompt_lines: list[str] = []
    images: list[str] = []
    videos: list[str] = []
    audios: list[str] = []
    has_valid_primary_video = False
    skipped_media: list[dict[str, Any]] = []

    current_render_video_path = sample["input"].get("current_render_video_path")
    current_render_is_empty = bool(sample["input"].get("current_render_is_empty"))
    repaired_current_render_video_path = None
    if current_render_is_empty:
        media_prompt_lines.extend(["Current state video omitted: active sequence is empty.", ""])
        has_valid_primary_video = True
    elif skip_media_checks and isinstance(current_render_video_path, str):
        media_prompt_lines.extend(["Current state video:", "<video>", ""])
        videos.append(current_render_video_path)
        has_valid_primary_video = True
    elif isinstance(current_render_video_path, str):
        repaired_current_render_video_path = ensure_minimum_video_frames(current_render_video_path)
    if isinstance(repaired_current_render_video_path, str):
        current_video_check = explain_video_path_validity(
            Path(repaired_current_render_video_path),
            vision_min_pixels=vision_min_pixels,
            vision_max_pixels=vision_max_pixels,
            max_ratio=max_ratio,
        )
        if current_video_check["valid"]:
            media_prompt_lines.extend(["Current state video:", "<video>", ""])
            videos.append(repaired_current_render_video_path)
            has_valid_primary_video = True
            current_state_audio_path = current_state_video_audio_path(current_render_video_path)
            if current_state_audio_path:
                current_state_audio_path = ensure_max_audio_duration(
                    current_state_audio_path,
                    max_seconds=audio_max_seconds,
                    max_samples=audio_max_samples,
                )
                media_prompt_lines.extend(["Current state video audio:", "<audio>", ""])
                audios.append(current_state_audio_path)
        else:
            skipped_media.append(
                {
                    "role": "current_state_video",
                    "path": repaired_current_render_video_path,
                    **current_video_check,
                }
            )

    source_asset = sample["input"].get("source_asset") or {}
    source_kind = source_asset.get("kind")
    if source_kind == "image":
        path_text = source_asset.get("resolvedFilePath")
        if skip_media_checks and isinstance(path_text, str):
            media_prompt_lines.extend(["Source asset image:", "<image>", ""])
            images.append(path_text)
        elif isinstance(path_text, str):
            image_check = explain_image_path_validity(
                Path(path_text),
                vision_min_pixels=vision_min_pixels,
                vision_max_pixels=vision_max_pixels,
                max_ratio=max_ratio,
            )
            if image_check["valid"]:
                media_prompt_lines.extend(["Source asset image:", "<image>", ""])
                images.append(path_text)
            else:
                skipped_media.append({"role": "source_asset_image", "path": path_text, **image_check})
    elif source_kind in {"video", "sequence_render"}:
        path_text = source_asset.get("resolvedFilePath") or source_asset.get("resolvedRenderVideoPath")
        if skip_media_checks and isinstance(path_text, str):
            if source_kind == "sequence_render":
                media_prompt_lines.extend(["Source asset sequence render video:", "<video>", ""])
            else:
                media_prompt_lines.extend(["Source asset video:", "<video>", ""])
            videos.append(path_text)
            repaired_path_text = None
        else:
            repaired_path_text = ensure_minimum_video_frames(path_text) if isinstance(path_text, str) else None
        if isinstance(repaired_path_text, str):
            source_video_check = explain_video_path_validity(
                Path(repaired_path_text),
                vision_min_pixels=vision_min_pixels,
                vision_max_pixels=vision_max_pixels,
                max_ratio=max_ratio,
            )
            if source_video_check["valid"]:
                if source_kind == "sequence_render":
                    media_prompt_lines.extend(["Source asset sequence render video:", "<video>", ""])
                else:
                    media_prompt_lines.extend(["Source asset video:", "<video>", ""])
                videos.append(repaired_path_text)
            else:
                skipped_media.append(
                    {
                        "role": "source_asset_sequence_render_video" if source_kind == "sequence_render" else "source_asset_video",
                        "path": repaired_path_text,
                        **source_video_check,
                    }
                )
    elif source_kind == "audio":
        path_text = source_asset.get("resolvedFilePath")
        if skip_media_checks and isinstance(path_text, str):
            media_prompt_lines.extend(["Source asset audio:", "<audio>", ""])
            audios.append(path_text)
        elif isinstance(path_text, str) and Path(path_text).exists():
            path_text = ensure_max_audio_duration(
                path_text,
                max_seconds=audio_max_seconds,
                max_samples=audio_max_samples,
            )
            media_prompt_lines.extend(["Source asset audio:", "<audio>", ""])
            audios.append(path_text)

    media_prompt = "\n".join(media_prompt_lines).strip()
    if media_prompt:
        media_prompt += "\n\n"
    return media_prompt, images, videos, audios, has_valid_primary_video, skipped_media


def is_valid_image_path(
    path: Path,
    *,
    vision_min_pixels: int | None,
    vision_max_pixels: int | None,
    max_ratio: int,
    image_patch_size: int = 14,
) -> bool:
    if not path.exists() or path.suffix.lower() not in PIL_SAFE_IMAGE_EXTENSIONS:
        return False
    dimensions = image_dimensions(path)
    if dimensions is None:
        return False
    width, height = dimensions
    factor = image_patch_size * SPATIAL_MERGE_SIZE
    try:
        resized_height, resized_width = smart_resize_with_ratio(
            height,
            width,
            factor=factor,
            min_pixels=vision_min_pixels,
            max_pixels=vision_max_pixels,
            max_ratio=max_ratio,
        )
    except Exception:  # noqa: BLE001
        return False
    return resized_height > 0 and resized_width > 0


def explain_image_path_validity(
    path: Path,
    *,
    vision_min_pixels: int | None,
    vision_max_pixels: int | None,
    max_ratio: int,
    image_patch_size: int = 14,
) -> dict[str, Any]:
    return _explain_image_path_validity_cached(
        str(path.expanduser().resolve()),
        vision_min_pixels=vision_min_pixels,
        vision_max_pixels=vision_max_pixels,
        max_ratio=max_ratio,
        image_patch_size=image_patch_size,
    )


@functools.lru_cache(maxsize=32768)
def _explain_image_path_validity_cached(
    path_text: str,
    *,
    vision_min_pixels: int | None,
    vision_max_pixels: int | None,
    max_ratio: int,
    image_patch_size: int = 14,
) -> dict[str, Any]:
    path = Path(path_text)
    if not path.exists():
        return {"valid": False, "reason": "missing_path"}
    if path.suffix.lower() not in PIL_SAFE_IMAGE_EXTENSIONS:
        return {"valid": False, "reason": "unsupported_extension"}
    dimensions = image_dimensions(path)
    if dimensions is None:
        return {"valid": False, "reason": "probe_failed"}
    width, height = dimensions
    if width <= 0 or height <= 0:
        return {"valid": False, "reason": "non_positive_dimensions", "width": width, "height": height}
    try:
        factor = image_patch_size * SPATIAL_MERGE_SIZE
        resized_height, resized_width = smart_resize_with_ratio(
            height,
            width,
            factor=factor,
            min_pixels=vision_min_pixels,
            max_pixels=vision_max_pixels,
            max_ratio=max_ratio,
        )
    except Exception as error:  # noqa: BLE001
        return {"valid": False, "reason": type(error).__name__, "message": str(error)}
    if resized_height <= 0 or resized_width <= 0:
        return {
            "valid": False,
            "reason": "resize_zero",
            "width": width,
            "height": height,
            "resized_height": resized_height,
            "resized_width": resized_width,
        }
    return {
        "valid": True,
        "width": width,
        "height": height,
        "resized_height": resized_height,
        "resized_width": resized_width,
    }


def is_valid_video_path(
    path: Path,
    *,
    vision_min_pixels: int | None,
    vision_max_pixels: int | None,
    max_ratio: int,
    image_patch_size: int = 14,
) -> bool:
    if not path.exists():
        return False
    dimensions = video_dimensions(path)
    if dimensions is None:
        return False
    width, height = dimensions
    factor = image_patch_size * SPATIAL_MERGE_SIZE
    try:
        resized_height, resized_width = smart_resize_with_ratio(
            height,
            width,
            factor=factor,
            min_pixels=vision_min_pixels,
            max_pixels=vision_max_pixels,
            max_ratio=max_ratio,
        )
    except Exception:  # noqa: BLE001
        return False
    return resized_height > 0 and resized_width > 0


def explain_video_path_validity(
    path: Path,
    *,
    vision_min_pixels: int | None,
    vision_max_pixels: int | None,
    max_ratio: int,
    image_patch_size: int = 14,
) -> dict[str, Any]:
    return _explain_video_path_validity_cached(
        str(path.expanduser().resolve()),
        vision_min_pixels=vision_min_pixels,
        vision_max_pixels=vision_max_pixels,
        max_ratio=max_ratio,
        image_patch_size=image_patch_size,
    )


@functools.lru_cache(maxsize=32768)
def _explain_video_path_validity_cached(
    path_text: str,
    *,
    vision_min_pixels: int | None,
    vision_max_pixels: int | None,
    max_ratio: int,
    image_patch_size: int = 14,
) -> dict[str, Any]:
    path = Path(path_text)
    if not path.exists():
        return {"valid": False, "reason": "missing_path"}
    dimensions = video_dimensions(path)
    if dimensions is None:
        return {"valid": False, "reason": "probe_failed"}
    width, height = dimensions
    factor = image_patch_size * SPATIAL_MERGE_SIZE
    try:
        resized_height, resized_width = smart_resize_with_ratio(
            height,
            width,
            factor=factor,
            min_pixels=vision_min_pixels,
            max_pixels=vision_max_pixels,
            max_ratio=max_ratio,
        )
    except Exception as error:  # noqa: BLE001
        return {
            "valid": False,
            "reason": type(error).__name__,
            "message": str(error),
            "width": width,
            "height": height,
        }
    if resized_height <= 0 or resized_width <= 0:
        return {
            "valid": False,
            "reason": "resize_zero",
            "width": width,
            "height": height,
            "resized_height": resized_height,
            "resized_width": resized_width,
        }
    return {
        "valid": True,
        "width": width,
        "height": height,
        "resized_height": resized_height,
        "resized_width": resized_width,
    }


def build_record(
    sample: dict[str, Any],
    *,
    max_prompt_state_chars: int,
    max_target_chars: int,
    video_fps: float | None,
    video_num_frames: int | None,
    vision_min_pixels: int | None,
    vision_max_pixels: int | None,
    max_ratio: int,
    audio_max_seconds: float | None,
    audio_max_samples: int | None,
    skip_media_checks: bool = False,
    skip_truncated_targets: bool = False,
    skip_truncated_prompts: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    media_prefix, images, videos, audios, has_valid_primary_video, skipped_media = build_media_prefix_and_payloads(
        sample,
        vision_min_pixels=vision_min_pixels,
        vision_max_pixels=vision_max_pixels,
        max_ratio=max_ratio,
        audio_max_seconds=audio_max_seconds,
        audio_max_samples=audio_max_samples,
        skip_media_checks=skip_media_checks,
    )
    if not has_valid_primary_video:
        return None, {
            "caseId": str(sample["case_id"]),
            "stepIndex": int(sample["step_index"]),
            "sequenceName": sample["sequence_name"],
            "reason": "invalid_current_state_video",
            "skippedMedia": skipped_media,
        }
    assistant_text, target_truncation = build_target_json(sample, max_target_chars)
    if skip_truncated_targets and target_truncation["truncated"]:
        return None, {
            "caseId": str(sample["case_id"]),
            "stepIndex": int(sample["step_index"]),
            "sequenceName": sample["sequence_name"],
            "reason": "target_too_long",
            "target": target_truncation,
        }
    try:
        user_body_text, prompt_state_truncation = build_user_text(sample, max_prompt_state_chars)
    except InvalidIntrinsicDurationError as exc:
        return None, {
            "caseId": str(sample["case_id"]),
            "stepIndex": int(sample["step_index"]),
            "sequenceName": sample["sequence_name"],
            "reason": "invalid_source_asset_intrinsic_duration",
            "sourceAssetKind": exc.kind,
            "error": str(exc),
        }
    if skip_truncated_prompts and prompt_state_truncation["truncated"]:
        return None, {
            "caseId": str(sample["case_id"]),
            "stepIndex": int(sample["step_index"]),
            "sequenceName": sample["sequence_name"],
            "reason": "prompt_state_too_long",
            "promptState": prompt_state_truncation,
            "target": target_truncation,
        }
    user_text = media_prefix + user_body_text
    chat_template_kwargs: dict[str, Any] = {}
    if video_fps is not None:
        chat_template_kwargs["fps"] = video_fps
    if video_num_frames is not None:
        chat_template_kwargs["nframes"] = video_num_frames
    if vision_min_pixels is not None:
        chat_template_kwargs["min_pixels"] = vision_min_pixels
    if vision_max_pixels is not None:
        chat_template_kwargs["max_pixels"] = vision_max_pixels
    implicit_create_bindings = implicit_create_bindings_for_sample(sample)
    record: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ],
        "metadata": {
            "case_id": sample["case_id"],
            "step_index": sample["step_index"],
            "step_type": sample.get("step_type"),
            "sequence_name": sample["sequence_name"],
            "codec": COMPACT_CODEC_VERSION,
            "target_envelope": TARGET_ENVELOPE_VERSION,
            "implicitCreateBindings": implicit_create_bindings,
            "truncation": {
                "promptState": prompt_state_truncation,
                "target": target_truncation,
            },
        },
        "chat_template_kwargs": chat_template_kwargs,
    }
    if images:
        record["images"] = images
    if videos:
        record["videos"] = videos
    if audios:
        record["audios"] = audios
    if skipped_media:
        return None, {
            "caseId": str(sample["case_id"]),
            "stepIndex": int(sample["step_index"]),
            "sequenceName": sample["sequence_name"],
            "reason": "invalid_media_resize",
            "skippedMedia": skipped_media,
        }
    truncation_info = None
    if prompt_state_truncation["truncated"] or target_truncation["truncated"]:
        truncation_info = {
            "caseId": str(sample["case_id"]),
            "stepIndex": int(sample["step_index"]),
            "sequenceName": sample["sequence_name"],
            "reason": "text_truncation",
            "promptState": prompt_state_truncation,
            "target": target_truncation,
        }
    return record, truncation_info


def main() -> int:
    args = parse_args()
    case_ids = (args.case_id or []) + read_case_list(args.case_list)
    if not case_ids:
        case_ids = ["15691"]
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_started_at = time.perf_counter()
    total_load_seconds = 0.0
    total_build_seconds = 0.0
    total_write_seconds = 0.0
    total_seen = 0
    kept_count = 0
    skipped_count = 0
    skipped_details: list[dict[str, Any]] = []

    with output_path.open("w", encoding="utf-8") as output_file:
        for case_offset, case_id in enumerate(case_ids, 1):
            case_started_at = time.perf_counter()
            dataset = MotionArrayOmniDataset(
                dataset_root=args.dataset_root,
                download_root=args.download_root,
                case_ids=[case_id],
                convert_context_tool_calls_to_atomic_v1=False,
                include_context_tool_calls=False,
                prefer_clean_training_steps=args.prefer_clean_training_steps,
                require_clean_training_steps=args.require_clean_training_steps,
            )
            case_load_seconds = time.perf_counter() - case_started_at
            total_load_seconds += case_load_seconds
            case_seen = 0
            case_kept = 0
            case_skipped = 0
            print(
                json.dumps(
                    {
                        "event": "case_loaded",
                        "caseIndex": case_offset,
                        "caseTotal": len(case_ids),
                        "caseId": case_id,
                        "steps": len(dataset),
                        "loadSeconds": round(case_load_seconds, 3),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

            for sample in dataset.iter_export_samples_for_case(case_id):
                total_seen += 1
                case_seen += 1
                build_started_at = time.perf_counter()
                record, skip_info = build_record(
                    sample,
                    max_prompt_state_chars=args.max_prompt_state_chars,
                    max_target_chars=args.max_target_chars,
                    video_fps=args.video_fps,
                    video_num_frames=args.video_num_frames,
                    vision_min_pixels=args.vision_min_pixels,
                    vision_max_pixels=args.vision_max_pixels,
                    max_ratio=args.max_ratio,
                    audio_max_seconds=args.audio_max_seconds,
                    audio_max_samples=args.audio_max_samples,
                    skip_media_checks=args.skip_media_checks,
                    skip_truncated_targets=args.skip_truncated_targets,
                    skip_truncated_prompts=args.skip_truncated_prompts,
                )
                total_build_seconds += time.perf_counter() - build_started_at
                if record is None:
                    skipped_count += 1
                    case_skipped += 1
                    if skip_info is not None:
                        skipped_details.append(skip_info)
                else:
                    write_started_at = time.perf_counter()
                    output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total_write_seconds += time.perf_counter() - write_started_at
                    kept_count += 1
                    case_kept += 1

                if args.progress_interval > 0 and total_seen % args.progress_interval == 0:
                    elapsed = time.perf_counter() - total_started_at
                    print(
                        json.dumps(
                            {
                                "event": "export_progress",
                                "seen": total_seen,
                                "kept": kept_count,
                                "skipped": skipped_count,
                                "elapsedSeconds": round(elapsed, 3),
                                "loadSeconds": round(total_load_seconds, 3),
                                "buildRecordSeconds": round(total_build_seconds, 3),
                                "writeSeconds": round(total_write_seconds, 3),
                                "samplesPerSecond": round(total_seen / elapsed, 3) if elapsed > 0 else None,
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )

            print(
                json.dumps(
                    {
                        "event": "case_done",
                        "caseIndex": case_offset,
                        "caseTotal": len(case_ids),
                        "caseId": case_id,
                        "seen": case_seen,
                        "kept": case_kept,
                        "skipped": case_skipped,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    if skipped_details:
        skipped_path = output_path.with_suffix(output_path.suffix + ".skipped.jsonl")
        with skipped_path.open("w", encoding="utf-8") as handle:
            for item in skipped_details:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Wrote skipped sample details to {skipped_path}")

    elapsed = time.perf_counter() - total_started_at
    print(
        json.dumps(
            {
                "event": "export_done",
                "output": str(output_path),
                "seen": total_seen,
                "kept": kept_count,
                "skipped": skipped_count,
                "elapsedSeconds": round(elapsed, 3),
                "loadSeconds": round(total_load_seconds, 3),
                "buildRecordSeconds": round(total_build_seconds, 3),
                "writeSeconds": round(total_write_seconds, 3),
                "samplesPerSecond": round(total_seen / elapsed, 3) if elapsed > 0 else None,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

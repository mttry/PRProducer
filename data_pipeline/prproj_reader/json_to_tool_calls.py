#!/usr/bin/env python3
"""Convert exported PRPROJ JSON into a reconstruction tool-call sequence."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from adaptive_keyframe_reduction import reduce_dense_linear_keyframes


ROOT_ALIAS = "project:root"

DEFAULT_OPACITY_PROPERTIES = [
    ("不透明度", 100),
    ("混合模式", 18),
    ("混合模式", 0),
]

DEFAULT_MOTION_PROPERTIES = [
    ("位置", [0.5, 0.5]),
    ("缩放", 100),
    ("缩放宽度", 100),
    ("等比缩放", True),
    ("旋转", 0),
    ("锚点", [0.5, 0.5]),
    ("防闪烁滤镜", 0),
    ("裁剪左侧", 0),
    ("裁剪顶部", 0),
    ("裁剪右侧", 0),
    ("裁剪底部", 0),
]

STRUCTURAL_PARAMETER_CONTROL_TYPES = {11, 12}
GRAPHIC_MOGRT_COMPONENT_MATCH_NAMES = {
    "AE.ADBE Graphic Group",
    "AE.ADBE Text",
    "AE.ADBE Shape",
}
TRACK_MATTE_COMPONENT_MATCH_NAMES = {
    "AE.ADBE Legacy Key Track Matte",
}
TRACK_MATTE_TARGET_PROPERTY_DISPLAY_NAMES = {
    "遮罩:",
    "遮罩",
    "Matte:",
    "Matte",
}

IGNORED_PROPERTY_DISPLAY_NAMES = {
    "Error occurred",
    "Curve Graph",
    "Applied Version",
    "Old Applied Version",
    "Source B Layer",
    "Overlays Enabled",
    "Sequence Width",
    "Sequence Height",
    "Sequence Pixel Ratio",
    "User Interactions",
}

KEYFRAME_LINEAR_TOLERANCE = 1e-4
KEYFRAME_PIXEL_TOLERANCE = 0.25
MAX_EMITTED_KEYFRAMES_PER_PROPERTY = 128
BAKED_CURVE_MAX_DEPTH = 12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert official-like Premiere project JSON into an ordered "
            "UXP/QE reconstruction tool-call plan."
        )
    )
    parser.add_argument("input", help="Path to the exported JSON file.")
    parser.add_argument(
        "-o",
        "--output",
        help="Output path. Defaults to <input>.tool_calls.json",
    )
    parser.add_argument(
        "--target-project",
        help=(
            "Path to the reconstructed .prproj the generated calls should create. "
            "Defaults to <input>.reconstructed.prproj"
        ),
    )
    parser.add_argument(
        "--tool-definitions",
        help=(
            "Path to the tool definition file to reference in the plan metadata. "
            "Defaults to uxp_reconstruction_tool_definitions.json next to this script."
        ),
    )
    parser.add_argument(
        "--include-default-components",
        action="store_true",
        help="Emit Motion/Opacity default component snapshots for media-backed clips too.",
    )
    parser.add_argument(
        "--curve-encoding",
        choices=("baked", "raw"),
        default="baked",
        help=(
            "How to encode keyframe curves in component snapshots. "
            "Defaults to baked to preserve legacy reconstruction behavior; raw keeps original curve params."
        ),
    )
    parser.add_argument(
        "--graphic-artifacts-dir",
        help=(
            "Directory where create_graphic_clip should point its generated .aep/.mogrt artifacts. "
            "Defaults to <input stem>.graphic-assets next to the input JSON."
        ),
    )
    parser.add_argument(
        "--synthetic-assets-dir",
        help=(
            "Directory where synthetic generated assets such as color matte PNGs should be written. "
            "Defaults to <input stem>.synthetic-assets next to the input JSON."
        ),
    )
    parser.add_argument(
        "--sequence-presets-dir",
        help=(
            "Directory where generated sequence .sqpreset files should be written. "
            "Defaults to <input stem>.sequence-presets next to the input JSON."
        ),
    )
    parser.add_argument(
        "--sequence-preset-template",
        help=(
            "Template .sqpreset to clone when creating size-matched sequence presets. "
            "Defaults to an installed Premiere Pro HD 1080p 29.97 preset when found."
        ),
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="Indentation for the generated JSON output. Defaults to 2.",
    )
    return parser.parse_args()


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def seconds(time_value: Any, default: float = 0.0) -> float:
    if time_value is None:
        return default
    if isinstance(time_value, (int, float)):
        return float(time_value)
    if isinstance(time_value, dict):
        raw = time_value.get("seconds")
        if raw is None:
            return default
        return float(raw)
    return default


def positive_int(value: Any) -> int | None:
    try:
        parsed = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def sanitize_path_part(value: str | None, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value or "").strip("._-")
    return cleaned or fallback


def detect_sequence_preset_template() -> Path | None:
    exact_candidates = [
        Path(
            "/Applications/Adobe Premiere Pro 2026/Adobe Premiere Pro 2026.app/"
            "Contents/Settings/SequencePresets/HD 1080p/HD 1080p 29.97 fps.sqpreset"
        ),
        Path(
            "/Applications/Adobe Premiere Pro 2025/Adobe Premiere Pro 2025.app/"
            "Contents/Settings/SequencePresets/HD 1080p/HD 1080p 29.97 fps.sqpreset"
        ),
    ]
    for candidate in exact_candidates:
        if candidate.is_file():
            return candidate

    applications = Path("/Applications")
    if applications.is_dir():
        matches = sorted(
            applications.glob(
                "Adobe Premiere Pro */Adobe Premiere Pro *.app/"
                "Contents/Settings/SequencePresets/HD 1080p/HD 1080p 29.97 fps.sqpreset"
            )
        )
        if matches:
            return matches[-1]
    return None


def write_sequence_preset_from_template(
    *,
    template_path: Path,
    output_path: Path,
    name: str,
    width: int,
    height: int,
) -> None:
    tree = ET.parse(template_path)
    root = tree.getroot()
    frame_rect = f"0,0,{width},{height}"
    for tag_name in ("VideoFrameSize", "PreviewVideoFrameSize"):
        element = root.find(f".//{tag_name}")
        if element is not None:
            element.text = frame_rect

    for parent_tag, child_tag in (
        ("Names", "NameItem"),
        ("Descriptions", "DescriptionItem"),
    ):
        parent = root.find(f".//{parent_tag}")
        if parent is None:
            continue
        first_item = parent.find(f"./{child_tag}")
        if first_item is None:
            continue
        second = first_item.find("./Second")
        if second is not None:
            if parent_tag == "Names":
                second.text = name
            else:
                second.text = f"Generated reconstruction preset for {width}x{height}."

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_path, encoding="UTF-8", xml_declaration=True)


def project_item_alias(node_id: str) -> str:
    return f"project-item:{node_id}"


def bin_alias(node_id: str) -> str:
    return f"bin:{node_id}"


def sequence_alias(node_id: str) -> str:
    return f"sequence:{node_id}"


def clip_alias(node_id: str) -> str:
    return f"clip:{node_id}"


def transition_alias(
    node_id: str | None,
    sequence_node_id: str,
    track_type: str,
    track_index: int,
    transition_index: int,
) -> str:
    if node_id:
        return f"transition:{node_id}"
    return f"transition:{sequence_node_id}:{track_type}:{track_index}:{transition_index}"


def normalize_generated_item_type(item: dict[str, Any]) -> str:
    generated_type = str(item.get("generated_type") or "").strip().lower()
    return generated_type or "generated_item"


def is_adjustment_layer_item(item: dict[str, Any] | None) -> bool:
    if not isinstance(item, dict):
        return False
    return item.get("generated_type") == "adjustment_layer"


def normalize_project_name(raw_name: Any, fallback_stem: str) -> str:
    name = str(raw_name or fallback_stem).strip()
    if name.lower().endswith(".prproj"):
        return name[:-7]
    return name or fallback_stem


def should_emit_property(prop: dict[str, Any], feature_counts: Counter[str]) -> bool:
    parameter_control_type = prop.get("parameter_control_type")
    if parameter_control_type in STRUCTURAL_PARAMETER_CONTROL_TYPES:
        feature_counts["filteredStructuralProperties"] += 1
        return False

    display_name = str(prop.get("display_name") or "")
    if display_name in IGNORED_PROPERTY_DISPLAY_NAMES:
        feature_counts["filteredInternalProperties"] += 1
        return False

    return True


def numeric_tuple(value: Any) -> tuple[float, ...] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return (float(value),)
    if isinstance(value, list) and value and all(
        isinstance(item, (int, float)) and not isinstance(item, bool) for item in value
    ):
        return tuple(float(item) for item in value)
    return None


def keyframe_value_tolerance(keyframes: list[dict[str, Any]]) -> float:
    numeric_values = [numeric_tuple(frame.get("value")) for frame in keyframes]
    numeric_values = [value for value in numeric_values if value is not None]
    if not numeric_values:
        return KEYFRAME_LINEAR_TOLERANCE

    max_abs = max(abs(channel) for value in numeric_values for channel in value)
    if max_abs > 10:
        return KEYFRAME_PIXEL_TOLERANCE
    return KEYFRAME_LINEAR_TOLERANCE


def interpolated_value(
    left: dict[str, Any],
    right: dict[str, Any],
    time_seconds: float,
) -> tuple[float, ...] | None:
    left_value = numeric_tuple(left.get("value"))
    right_value = numeric_tuple(right.get("value"))
    if left_value is None or right_value is None or len(left_value) != len(right_value):
        return None

    left_time = float(left["timeSeconds"])
    right_time = float(right["timeSeconds"])
    if abs(right_time - left_time) < 1e-12:
        return left_value

    ratio = (time_seconds - left_time) / (right_time - left_time)
    return tuple(
        left_channel + (right_channel - left_channel) * ratio
        for left_channel, right_channel in zip(left_value, right_value)
    )


def keyframe_linear_error(
    left: dict[str, Any],
    right: dict[str, Any],
    candidate: dict[str, Any],
) -> float:
    candidate_value = numeric_tuple(candidate.get("value"))
    if candidate_value is None:
        return float("inf")

    predicted = interpolated_value(left, right, float(candidate["timeSeconds"]))
    if predicted is None or len(predicted) != len(candidate_value):
        return float("inf")

    return max(
        abs(actual_channel - predicted_channel)
        for actual_channel, predicted_channel in zip(candidate_value, predicted)
    )


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def cubic_bezier_point(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    ratio: float,
) -> tuple[float, float]:
    inverse = 1.0 - ratio
    a = inverse * inverse * inverse
    b = 3.0 * inverse * inverse * ratio
    c = 3.0 * inverse * ratio * ratio
    d = ratio * ratio * ratio
    return (
        a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
        a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1],
    )


def curve_point_linear_error(
    left: tuple[float, float],
    right: tuple[float, float],
    point: tuple[float, float],
) -> float:
    if abs(right[0] - left[0]) < 1e-12:
        return abs(point[1] - left[1])
    ratio = (point[0] - left[0]) / (right[0] - left[0])
    predicted = left[1] + (right[1] - left[1]) * ratio
    return abs(point[1] - predicted)


def adaptive_sample_bezier_curve(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    start_ratio: float,
    end_ratio: float,
    tolerance: float,
    depth: int = 0,
) -> list[tuple[float, float]]:
    left = cubic_bezier_point(p0, p1, p2, p3, start_ratio)
    right = cubic_bezier_point(p0, p1, p2, p3, end_ratio)
    sample_ratios = (
        start_ratio + (end_ratio - start_ratio) * 0.25,
        start_ratio + (end_ratio - start_ratio) * 0.5,
        start_ratio + (end_ratio - start_ratio) * 0.75,
    )
    max_error = max(
        curve_point_linear_error(
            left,
            right,
            cubic_bezier_point(p0, p1, p2, p3, sample_ratio),
        )
        for sample_ratio in sample_ratios
    )
    if max_error <= tolerance or depth >= BAKED_CURVE_MAX_DEPTH:
        return [left, right]

    midpoint = start_ratio + (end_ratio - start_ratio) * 0.5
    before = adaptive_sample_bezier_curve(
        p0,
        p1,
        p2,
        p3,
        start_ratio,
        midpoint,
        tolerance,
        depth + 1,
    )
    after = adaptive_sample_bezier_curve(
        p0,
        p1,
        p2,
        p3,
        midpoint,
        end_ratio,
        tolerance,
        depth + 1,
    )
    return before[:-1] + after


def curve_handle_value(frame: dict[str, Any], name: str) -> float | None:
    curve = frame.get("curve")
    if not isinstance(curve, dict):
        return None
    return finite_number(curve.get(name))


def build_scalar_bezier_segment(
    left: dict[str, Any],
    right: dict[str, Any],
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
] | None:
    left_value = numeric_tuple(left.get("value"))
    right_value = numeric_tuple(right.get("value"))
    if (
        left_value is None
        or right_value is None
        or len(left_value) != 1
        or len(right_value) != 1
    ):
        return None

    left_time = finite_number(left.get("timeSeconds"))
    right_time = finite_number(right.get("timeSeconds"))
    if left_time is None or right_time is None or right_time <= left_time:
        return None

    out_velocity = curve_handle_value(left, "out_velocity")
    out_influence = curve_handle_value(left, "out_influence")
    in_velocity = curve_handle_value(right, "in_velocity")
    in_influence = curve_handle_value(right, "in_influence")
    if (
        out_velocity is None
        or out_influence is None
        or in_velocity is None
        or in_influence is None
    ):
        return None

    duration = right_time - left_time
    out_influence = max(0.0, min(1.0, out_influence))
    in_influence = max(0.0, min(1.0, in_influence))
    p0 = (left_time, left_value[0])
    p3 = (right_time, right_value[0])
    p1_time = left_time + duration * out_influence
    p2_time = right_time - duration * in_influence
    p1 = (p1_time, left_value[0] + out_velocity * (p1_time - left_time))
    p2 = (p2_time, right_value[0] - in_velocity * (right_time - p2_time))
    return p0, p1, p2, p3


def bake_keyframe_curves(
    keyframes: list[dict[str, Any]],
    feature_counts: Counter[str],
) -> list[dict[str, Any]]:
    if len(keyframes) < 2:
        return keyframes

    tolerance = keyframe_value_tolerance(keyframes)
    baked: list[dict[str, Any]] = []
    baked_segment_count = 0

    for index in range(len(keyframes) - 1):
        left = keyframes[index]
        right = keyframes[index + 1]
        bezier = build_scalar_bezier_segment(left, right)
        if bezier is None:
            segment = [left, right]
        else:
            points = adaptive_sample_bezier_curve(*bezier, 0.0, 1.0, tolerance)
            segment = [
                {
                    "timeSeconds": point_time,
                    "value": point_value,
                    "bakedCurve": True,
                }
                for point_time, point_value in points
            ]
            segment[0]["value"] = left.get("value")
            segment[-1]["value"] = right.get("value")
            baked_segment_count += 1

        if baked:
            segment = segment[1:]
        baked.extend(segment)

    if baked_segment_count:
        feature_counts["bakedCurveSegments"] += baked_segment_count
        feature_counts["bakedCurveKeyframes"] += max(0, len(baked) - len(keyframes))
    return baked


def rdp_simplify_keyframes(
    keyframes: list[dict[str, Any]],
    tolerance: float,
) -> list[dict[str, Any]]:
    if len(keyframes) <= 2:
        return keyframes

    best_index = -1
    best_error = -1.0
    left = keyframes[0]
    right = keyframes[-1]

    for index in range(1, len(keyframes) - 1):
        error = keyframe_linear_error(left, right, keyframes[index])
        if error > best_error:
            best_error = error
            best_index = index

    if best_error <= tolerance:
        return [left, right]

    before = rdp_simplify_keyframes(keyframes[: best_index + 1], tolerance)
    after = rdp_simplify_keyframes(keyframes[best_index:], tolerance)
    return before[:-1] + after


def cap_keyframes_uniformly(
    keyframes: list[dict[str, Any]],
    max_count: int,
) -> list[dict[str, Any]]:
    if len(keyframes) <= max_count or max_count < 2:
        return keyframes

    last_index = len(keyframes) - 1
    selected_indexes = {
        round(index * last_index / (max_count - 1))
        for index in range(max_count)
    }
    selected_indexes.add(0)
    selected_indexes.add(last_index)
    return [keyframes[index] for index in sorted(selected_indexes)]


def cap_keyframes_by_importance(
    keyframes: list[dict[str, Any]],
    max_count: int,
) -> list[dict[str, Any]]:
    if len(keyframes) <= max_count or max_count < 2:
        return keyframes

    scored_indexes: list[tuple[float, int]] = []
    for index in range(1, len(keyframes) - 1):
        score = keyframe_linear_error(
            keyframes[index - 1],
            keyframes[index + 1],
            keyframes[index],
        )
        scored_indexes.append((score, index))

    selected_indexes = {0, len(keyframes) - 1}
    for _score, index in sorted(scored_indexes, reverse=True)[: max_count - 2]:
        selected_indexes.add(index)
    return [keyframes[index] for index in sorted(selected_indexes)]


def optimize_keyframes_for_reconstruction(
    keyframes: list[dict[str, Any]],
    feature_counts: Counter[str],
) -> list[dict[str, Any]]:
    if len(keyframes) <= 2:
        return keyframes
    if any(numeric_tuple(frame.get("value")) is None for frame in keyframes):
        return keyframes

    if any(frame.get("bakedCurve") for frame in keyframes):
        capped = cap_keyframes_by_importance(keyframes, MAX_EMITTED_KEYFRAMES_PER_PROPERTY)
        if len(capped) < len(keyframes):
            feature_counts["curvePreservingCappedKeyframes"] += len(keyframes) - len(capped)
        return capped

    tolerance = keyframe_value_tolerance(keyframes)
    simplified = rdp_simplify_keyframes(keyframes, tolerance)
    if len(simplified) < len(keyframes):
        feature_counts["simplifiedKeyframes"] += len(keyframes) - len(simplified)

    capped = cap_keyframes_uniformly(simplified, MAX_EMITTED_KEYFRAMES_PER_PROPERTY)
    if len(capped) < len(simplified):
        feature_counts["cappedKeyframes"] += len(simplified) - len(capped)

    return capped


def normalized_property_snapshot(
    prop: dict[str, Any],
    feature_counts: Counter[str],
    *,
    curve_encoding: str = "baked",
) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}

    if "index" in prop:
        snapshot["index"] = prop["index"]
    if "display_name" in prop:
        snapshot["displayName"] = prop["display_name"]
    if "kind" in prop:
        snapshot["kind"] = prop["kind"]
    if "parameter_control_type" in prop:
        snapshot["parameterControlType"] = prop["parameter_control_type"]
    if "text" in prop:
        snapshot["text"] = prop["text"]
    if "value" in prop:
        snapshot["value"] = prop["value"]
        if isinstance(prop.get("value"), dict):
            feature_counts["dictValueProperties"] += 1
    if "color_value" in prop and prop["color_value"] is not None:
        snapshot["colorValue"] = prop["color_value"]
    if "keyframes_supported" in prop:
        snapshot["keyframesSupported"] = bool(prop["keyframes_supported"])
    if "is_time_varying" in prop:
        snapshot["isTimeVarying"] = bool(prop["is_time_varying"])

    keyframes = prop.get("keyframes") or []
    if keyframes:
        feature_counts["keyframedProperties"] += 1
        normalized_keyframes = []
        has_raw_curve = False
        for keyframe in keyframes:
            normalized_keyframe = {
                "timeSeconds": seconds(keyframe.get("time")),
                "value": keyframe.get("value"),
            }
            if isinstance(keyframe.get("curve"), dict):
                normalized_keyframe["curve"] = keyframe["curve"]
                has_raw_curve = True
                feature_counts["rawCurveKeyframes"] += 1
            normalized_keyframes.append(normalized_keyframe)
        sorted_keyframes = sorted(normalized_keyframes, key=lambda frame: frame["timeSeconds"])
        if curve_encoding == "raw":
            if has_raw_curve:
                feature_counts["rawCurveProperties"] += 1
            capped_keyframes = cap_keyframes_uniformly(
                sorted_keyframes,
                MAX_EMITTED_KEYFRAMES_PER_PROPERTY,
            )
            if len(capped_keyframes) < len(sorted_keyframes):
                if has_raw_curve:
                    feature_counts["curvePreservingCappedKeyframes"] += (
                        len(sorted_keyframes) - len(capped_keyframes)
                    )
                else:
                    feature_counts["cappedKeyframes"] += len(sorted_keyframes) - len(capped_keyframes)
            snapshot["keyframes"] = capped_keyframes
        else:
            baked_keyframes = bake_keyframe_curves(sorted_keyframes, feature_counts)
            snapshot["keyframes"] = optimize_keyframes_for_reconstruction(
                baked_keyframes,
                feature_counts,
            )

    nested_properties = prop.get("properties") or []
    if nested_properties:
        feature_counts["groupProperties"] += 1
        kept_nested_properties = []
        for child in nested_properties:
            if not should_emit_property(child, feature_counts):
                continue
            kept_nested_properties.append(
                normalized_property_snapshot(child, feature_counts, curve_encoding=curve_encoding)
            )
        if kept_nested_properties:
            snapshot["properties"] = kept_nested_properties

    return snapshot


def normalized_component_snapshot(
    component: dict[str, Any],
    feature_counts: Counter[str],
    *,
    curve_encoding: str = "baked",
) -> dict[str, Any]:
    component = reduce_dense_linear_keyframes(component, feature_counts)
    snapshot: dict[str, Any] = {}

    if "index" in component:
        snapshot["index"] = component["index"]
    if "display_name" in component:
        snapshot["displayName"] = component["display_name"]
    if "match_name" in component:
        snapshot["matchName"] = component["match_name"]

    properties = component.get("properties") or []
    if properties:
        kept_properties = []
        for prop in properties:
            if not should_emit_property(prop, feature_counts):
                continue
            kept_properties.append(
                normalized_property_snapshot(prop, feature_counts, curve_encoding=curve_encoding)
            )
        if kept_properties:
            snapshot["properties"] = kept_properties

    subcomponents = component.get("subcomponents") or []
    if subcomponents:
        feature_counts["subcomponents"] += len(subcomponents)
        snapshot["subcomponents"] = [
            normalized_component_snapshot(
                subcomponent,
                feature_counts,
                curve_encoding=curve_encoding,
            )
            for subcomponent in subcomponents
        ]

    internal_properties = component.get("internal_properties") or []
    if internal_properties:
        kept_internal_properties = []
        for prop in internal_properties:
            if not should_emit_property(prop, feature_counts):
                continue
            kept_internal_properties.append(
                normalized_property_snapshot(prop, feature_counts, curve_encoding=curve_encoding)
            )
        if kept_internal_properties:
            feature_counts["internalProperties"] += len(kept_internal_properties)
            snapshot["internalProperties"] = kept_internal_properties

    return snapshot


def rebase_property_snapshot_keyframes(prop: dict[str, Any], delta_seconds: float) -> None:
    keyframes = prop.get("keyframes")
    if isinstance(keyframes, list):
        for keyframe in keyframes:
            time_seconds = keyframe.get("timeSeconds")
            if not isinstance(time_seconds, int | float):
                continue
            rebased = float(time_seconds) + delta_seconds
            if abs(rebased) < 1e-9:
                rebased = 0.0
            keyframe["timeSeconds"] = rebased

    for child in prop.get("properties") or []:
        if isinstance(child, dict):
            rebase_property_snapshot_keyframes(child, delta_seconds)


def rebase_component_snapshot_keyframes(
    component_snapshot: dict[str, Any],
    delta_seconds: float,
) -> dict[str, Any]:
    if abs(delta_seconds) < 1e-9:
        return component_snapshot

    for prop in component_snapshot.get("properties") or []:
        if isinstance(prop, dict):
            rebase_property_snapshot_keyframes(prop, delta_seconds)
    for prop in component_snapshot.get("internalProperties") or []:
        if isinstance(prop, dict):
            rebase_property_snapshot_keyframes(prop, delta_seconds)
    for subcomponent in component_snapshot.get("subcomponents") or []:
        if isinstance(subcomponent, dict):
            rebase_component_snapshot_keyframes(subcomponent, delta_seconds)
    return component_snapshot


def component_matches_template(component: dict[str, Any], template: list[tuple[str, Any]]) -> bool:
    properties = component.get("properties") or []
    if len(properties) != len(template):
        return False

    for prop, (expected_name, expected_value) in zip(properties, template):
        if prop.get("display_name") != expected_name:
            return False
        if prop.get("kind") == "group":
            return False
        if prop.get("keyframes"):
            return False
        if prop.get("value") != expected_value:
            return False

    return True


def should_emit_component(
    clip: dict[str, Any],
    component: dict[str, Any],
    include_default_components: bool,
) -> bool:
    if include_default_components:
        return True
    if clip.get("project_item") is None:
        return True

    match_name = component.get("match_name")
    if match_name == "AE.ADBE Opacity":
        return not component_matches_template(component, DEFAULT_OPACITY_PROPERTIES)
    if match_name == "AE.ADBE Motion":
        return not component_matches_template(component, DEFAULT_MOTION_PROPERTIES)

    return True


def component_property_by_display_name(
    component: dict[str, Any],
    *candidate_names: str,
) -> dict[str, Any] | None:
    candidate_set = {name for name in candidate_names if name}
    for prop in component.get("properties") or []:
        if prop.get("display_name") in candidate_set:
            return prop
    return None


def property_by_display_name(
    properties: list[dict[str, Any]] | None,
    *candidate_names: str,
) -> dict[str, Any] | None:
    candidate_set = {name for name in candidate_names if name}
    for prop in properties or []:
        if prop.get("display_name") in candidate_set:
            return prop
    return None


def nested_component_property_value(
    component: dict[str, Any],
    *candidate_names: str,
) -> Any:
    direct_match = component_property_by_display_name(component, *candidate_names)
    if direct_match is not None:
        return direct_match.get("value")

    for prop in component.get("properties") or []:
        nested_match = property_by_display_name(prop.get("properties"), *candidate_names)
        if nested_match is not None:
            return nested_match.get("value")

    return None


def build_transform_spec(component: dict[str, Any]) -> dict[str, Any]:
    return {
        "position": nested_component_property_value(component, "位置", "Position"),
        "scale": nested_component_property_value(component, "缩放", "Scale"),
        "horizontalScale": nested_component_property_value(
            component,
            "水平缩放",
            "Horizontal Scale",
        ),
        "uniformScale": nested_component_property_value(
            component,
            "等比缩放",
            "Uniform Scale",
        ),
        "rotation": nested_component_property_value(component, "旋转", "Rotation"),
        "opacity": nested_component_property_value(component, "不透明度", "Opacity"),
        "anchorPoint": nested_component_property_value(component, "锚点", "Anchor Point"),
    }


def build_clip_motion_spec(clip: dict[str, Any]) -> dict[str, Any] | None:
    for component in clip.get("components") or []:
        if component.get("match_name") != "AE.ADBE Motion":
            continue
        transform = build_transform_spec(component)
        return {
            key: value
            for key, value in transform.items()
            if value is not None
        }
    return None


def default_motion_component_snapshot() -> dict[str, Any]:
    return {
        "index": 1,
        "display_name": "运动",
        "match_name": "AE.ADBE Motion",
        "properties": [
            {
                "index": index,
                "display_name": display_name,
                "value": copy.deepcopy(value),
            }
            for index, (display_name, value) in enumerate(DEFAULT_MOTION_PROPERTIES)
        ],
    }


def find_motion_component(components: list[dict[str, Any]]) -> dict[str, Any] | None:
    for component in components:
        if component.get("match_name") == "AE.ADBE Motion":
            return component
    return None


def set_property_value_by_display_name(
    component: dict[str, Any],
    display_name: str,
    value: Any,
) -> None:
    prop = component_property_by_display_name(component, display_name)
    if prop is None:
        prop = {
            "index": len(component.get("properties") or []),
            "display_name": display_name,
        }
        component.setdefault("properties", []).append(prop)
    prop["value"] = value


def multiply_numeric_property(component: dict[str, Any], display_name: str, factor: float) -> None:
    prop = component_property_by_display_name(component, display_name)
    if prop is None:
        return
    value = prop.get("value")
    if isinstance(value, int | float):
        prop["value"] = value * factor
    for keyframe in prop.get("keyframes") or []:
        frame_value = keyframe.get("value")
        if isinstance(frame_value, int | float):
            keyframe["value"] = frame_value * factor


def maybe_compensate_synthetic_color_matte_motion(
    clip: dict[str, Any],
    sequence: dict[str, Any],
    components: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    project_item = clip.get("project_item")
    if not is_synthetic_color_matte_item(project_item):
        return components

    clip_frame_size = clip.get("frame_size") or {}
    sequence_frame_size = sequence.get("frame_size") or {}
    source_width = clip_frame_size.get("width")
    source_height = clip_frame_size.get("height")
    inserted_width = sequence_frame_size.get("width")
    inserted_height = sequence_frame_size.get("height")
    if not all(isinstance(value, int | float) and value > 0 for value in (
        source_width,
        source_height,
        inserted_width,
        inserted_height,
    )):
        return components

    width_factor = float(source_width) / float(inserted_width)
    height_factor = float(source_height) / float(inserted_height)
    if abs(width_factor - 1.0) < 1e-6 and abs(height_factor - 1.0) < 1e-6:
        return components

    motion = copy.deepcopy(find_motion_component(components) or default_motion_component_snapshot())
    multiply_numeric_property(motion, "缩放", height_factor)
    multiply_numeric_property(motion, "缩放宽度", width_factor)
    if abs(width_factor - height_factor) > 1e-6:
        set_property_value_by_display_name(motion, "等比缩放", False)
    motion["reconstruction_adjustment"] = {
        "reason": "synthetic_color_matte_insert_conformed_to_sequence_frame",
        "sourceFrameSize": {
            "width": source_width,
            "height": source_height,
        },
        "assumedInsertedFrameSize": {
            "width": inserted_width,
            "height": inserted_height,
        },
        "scaleWidthFactor": width_factor,
        "scaleHeightFactor": height_factor,
    }

    adjusted_components: list[dict[str, Any]] = []
    replaced = False
    for component in components:
        if component.get("match_name") == "AE.ADBE Motion":
            adjusted_components.append(motion)
            replaced = True
        else:
            adjusted_components.append(component)
    if not replaced:
        adjusted_components.append(motion)
    return adjusted_components


def extract_text_value_from_source_text_payload(value: Any) -> str | None:
    if isinstance(value, dict):
        text = value.get("text")
        if text is not None:
            return str(text)
    if isinstance(value, str):
        return value
    return None


def numeric_pair(value: Any) -> list[float] | None:
    if not isinstance(value, list | tuple) or len(value) < 2:
        return None
    try:
        return [float(value[0]), float(value[1])]
    except (TypeError, ValueError):
        return None


def bounds_size(bounds: Any) -> tuple[float | None, float | None]:
    if not isinstance(bounds, dict):
        return None, None
    try:
        width = float(bounds.get("width"))
        height = float(bounds.get("height"))
    except (TypeError, ValueError):
        return None, None
    if width <= 0 or height <= 0:
        return None, None
    return width, height


def text_anchor_point_pixels(anchor_point: Any, bounds: Any) -> list[float] | None:
    anchor = numeric_pair(anchor_point)
    width, height = bounds_size(bounds)
    if anchor is None or width is None or height is None:
        return None
    return [anchor[0] * width, anchor[1] * height]


def text_layer_mode(bounds: Any) -> str:
    width, height = bounds_size(bounds)
    if width is not None and height is not None:
        return "box_text"
    return "point_text"


def normalize_text_mode(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    lowered = value.strip().lower()
    if lowered in {"box_text", "box"}:
        return "box_text"
    if lowered in {"point_text", "point"}:
        return "point_text"
    return None


def build_text_layer_spec(component: dict[str, Any], component_snapshot: dict[str, Any]) -> dict[str, Any]:
    source_text_prop = component_property_by_display_name(component, "源文本", "Source Text")
    source_value = source_text_prop.get("value") if source_text_prop else None
    text_transform = build_transform_spec(component)

    text_layer_spec: dict[str, Any] = {
        "componentIndex": component.get("index"),
        "displayName": component.get("display_name"),
        "matchName": component.get("match_name"),
        "text": extract_text_value_from_source_text_payload(source_value),
        "sourceText": source_value,
        **text_transform,
        "textTransform": text_transform,
        "componentSnapshot": component_snapshot,
    }

    if isinstance(source_value, dict):
        for field_name in (
            "font_name",
            "font_size",
            "tracking",
            "kerning",
            "leading",
            "baseline_shift",
            "tsume",
            "alignment_index",
            "alignment",
            "alignment_label",
            "alignment_source",
            "fill_color",
            "fill_visible",
            "fill_over_stroke",
            "fill_style_index",
            "fill_style_payload",
            "fill_color_source",
            "fill_color_confidence",
            "stroke_color",
            "stroke_visible",
            "stroke_width",
            "bounds",
            "background",
            "shadow",
            "source_base64_token",
            "source_binary_hash",
            "text_mode",
            "text_mode_source",
        ):
            if field_name in source_value:
                text_layer_spec[field_name] = source_value[field_name]

    raw_anchor_point = text_transform.get("anchorPoint")
    text_anchor_position = text_transform.get("position")
    declared_mode = normalize_text_mode(text_layer_spec.get("text_mode"))
    mode = declared_mode or text_layer_mode(text_layer_spec.get("bounds"))
    text_layer_spec["textMode"] = mode
    text_layer_spec["textModeSource"] = (
        text_layer_spec.get("text_mode_source")
        if declared_mode
        else "inferred_from_bounds"
    )
    if raw_anchor_point is not None:
        text_layer_spec["anchorPointLocal"] = raw_anchor_point
        if mode == "box_text":
            text_layer_spec["anchorPointCoordinateSpace"] = "text_box_normalized"
            anchor_pixels = text_anchor_point_pixels(raw_anchor_point, text_layer_spec.get("bounds"))
            text_layer_spec["anchorPointPixels"] = anchor_pixels
            text_layer_spec["visualAnchorPointSource"] = "ae_sourceRectAtTime"
        else:
            text_layer_spec["anchorPointCoordinateSpace"] = "point_text_layer_space"
            raw_anchor = numeric_pair(raw_anchor_point)
            if raw_anchor is not None:
                text_layer_spec["anchorPointPixels"] = raw_anchor
            text_layer_spec["visualAnchorPointSource"] = "ae_sourceRectAtTime"
    if text_anchor_position is not None:
        text_layer_spec["textAnchorPosition"] = text_anchor_position
        text_layer_spec["textAnchorPositionSource"] = "text_component_transform.position"
        if mode == "box_text":
            text_layer_spec["textBoxAnchorPosition"] = text_anchor_position
            text_layer_spec["textBoxAnchorPositionSource"] = "text_component_transform.position"

    return text_layer_spec


def build_shape_layer_spec(component: dict[str, Any], component_snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "componentIndex": component.get("index"),
        "displayName": component.get("display_name"),
        "matchName": component.get("match_name"),
        "path": (component_property_by_display_name(component, "路径", "Path") or {}).get("value"),
        "appearance": (
            component_property_by_display_name(component, "外观", "Appearance") or {}
        ).get("value"),
        "position": (
            component_property_by_display_name(component, "位置", "Position") or {}
        ).get("value"),
        "scale": (
            component_property_by_display_name(component, "缩放", "Scale") or {}
        ).get("value"),
        "horizontalScale": (
            component_property_by_display_name(component, "水平缩放", "Horizontal Scale") or {}
        ).get("value"),
        "rotation": (
            component_property_by_display_name(component, "旋转", "Rotation") or {}
        ).get("value"),
        "opacity": (
            component_property_by_display_name(component, "不透明度", "Opacity") or {}
        ).get("value"),
        "anchorPoint": (
            component_property_by_display_name(component, "锚点", "Anchor Point") or {}
        ).get("value"),
        "componentSnapshot": component_snapshot,
    }


def build_graphic_spec_from_components(
    source_name: str | None,
    text_content: list[Any] | None,
    components: list[dict[str, Any]] | None,
    feature_counts: Counter[str],
    clip_transform: dict[str, Any] | None = None,
    *,
    curve_encoding: str = "baked",
) -> dict[str, Any]:
    graphic_components = [
        component
        for component in (components or [])
        if component.get("match_name") in GRAPHIC_MOGRT_COMPONENT_MATCH_NAMES
    ]
    authoring_components: list[dict[str, Any]] = []
    text_layers: list[dict[str, Any]] = []
    shape_layers: list[dict[str, Any]] = []
    vector_motion: dict[str, Any] | None = None

    for component in graphic_components:
        component_snapshot = normalized_component_snapshot(
            component,
            feature_counts,
            curve_encoding=curve_encoding,
        )
        authoring_components.append(component_snapshot)

        match_name = component.get("match_name")
        if match_name == "AE.ADBE Text":
            text_layers.append(build_text_layer_spec(component, component_snapshot))
        elif match_name == "AE.ADBE Shape":
            shape_layers.append(build_shape_layer_spec(component, component_snapshot))
        elif match_name == "AE.ADBE Graphic Group" and vector_motion is None:
            vector_motion = component_snapshot

    spec: dict[str, Any] = {
        "sourceClipName": source_name,
        "textContent": text_content or [],
        "authoringComponents": authoring_components,
        "textLayers": text_layers,
        "shapeLayers": shape_layers,
    }
    if clip_transform:
        spec["clipTransform"] = clip_transform
    if vector_motion is not None:
        spec["vectorMotion"] = vector_motion

    return spec


def build_graphic_spec(
    clip: dict[str, Any],
    feature_counts: Counter[str],
    *,
    curve_encoding: str = "baked",
) -> dict[str, Any]:
    return build_graphic_spec_from_components(
        clip.get("name"),
        clip.get("text_content") or [],
        clip.get("components") or [],
        feature_counts,
        build_clip_motion_spec(clip),
        curve_encoding=curve_encoding,
    )


def build_project_item_graphic_spec(
    project_item: dict[str, Any],
    feature_counts: Counter[str],
    clip: dict[str, Any] | None = None,
    *,
    curve_encoding: str = "baked",
) -> dict[str, Any]:
    spec = build_graphic_spec_from_components(
        project_item.get("name"),
        project_item.get("text_content") or [],
        project_item.get("generated_components") or [],
        feature_counts,
        build_clip_motion_spec(clip or {}),
        curve_encoding=curve_encoding,
    )
    # Generated-item authoring omits clip-instance Vector Motion in some
    # projects. The later clip-component loop skips it as graphic authoring,
    # so recover the missing instance component here before that skip.
    if "vectorMotion" not in spec and clip:
        for component in clip.get("components") or []:
            if component.get("match_name") != "AE.ADBE Graphic Group":
                continue
            snapshot = normalized_component_snapshot(
                component, feature_counts, curve_encoding=curve_encoding,
            )
            # Reconstructed generated graphics start at source time zero,
            # just like _component_snapshot_for_emitted_clip().
            rebase_component_snapshot_keyframes(snapshot, -seconds(clip.get("in_point")))
            spec["vectorMotion"] = snapshot
            spec["authoringComponents"].append(snapshot)
            break
    return spec


def is_graphic_generated_project_item(item: dict[str, Any] | None) -> bool:
    if not isinstance(item, dict):
        return False
    if item.get("generated_type") != "graphic_generated_item":
        return False
    components = item.get("generated_components")
    if not isinstance(components, list) or not components:
        return False
    return any(
        component.get("match_name") in GRAPHIC_MOGRT_COMPONENT_MATCH_NAMES
        for component in components
    )


def graphic_spec_cache_key(graphic_spec: dict[str, Any]) -> str:
    encoded = json.dumps(
        graphic_spec,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:16]


def synthetic_item_asset_name(item: dict[str, Any], extension: str = ".png") -> str:
    safe_name = "".join(
        char if char.isalnum() or char in {"-", "_"} else "_"
        for char in str(item.get("name") or "synthetic")
    ).strip("_")
    safe_name = safe_name or "synthetic"
    return f"{item.get('node_id') or 'unknown'}-{safe_name}{extension}"


def is_synthetic_color_matte_item(item: dict[str, Any] | None) -> bool:
    if not isinstance(item, dict):
        return False
    synthetic_spec = item.get("synthetic_spec")
    return isinstance(synthetic_spec, dict) and synthetic_spec.get("kind") == "color_matte"


class ToolCallBuilder:
    def __init__(
        self,
        payload: dict[str, Any],
        *,
        input_path: Path,
        target_project_path: str,
        tool_definition_path: str,
        graphic_artifacts_dir: Path,
        synthetic_assets_dir: Path,
        sequence_presets_dir: Path,
        sequence_preset_template: Path | None,
        include_default_components: bool,
        curve_encoding: str = "baked",
    ) -> None:
        self.payload = payload
        self.input_path = input_path
        self.target_project_path = target_project_path
        self.tool_definition_path = tool_definition_path
        self.graphic_artifacts_dir = graphic_artifacts_dir
        self.synthetic_assets_dir = synthetic_assets_dir
        self.sequence_presets_dir = sequence_presets_dir
        self.sequence_preset_template = sequence_preset_template
        self.include_default_components = include_default_components
        self.curve_encoding = curve_encoding

        self.project = payload["project"]
        self.root_item = self.project["root_item"]
        self.calls: list[dict[str, Any]] = []
        self.item_by_node_id: dict[str, dict[str, Any]] = {}
        self.parent_alias_by_node_id: dict[str, str] = {}
        self.sequence_by_project_item_node_id: dict[str, dict[str, Any]] = {}
        self.sequence_dependencies: dict[str, set[str]] = defaultdict(set)
        self.sequence_depth_cache: dict[str, int] = {}
        self.sequence_preset_by_size: dict[tuple[int, int], Path] = {}
        self.sequence_preset_warning_emitted = False
        self.linked_sequence_primary_clip_pairs: dict[str, dict[str, Any]] = {}
        self.linked_sequence_secondary_clip_node_ids: set[str] = set()
        self.feature_counts: Counter[str] = Counter()
        self.warnings: list[str] = []
        self._track_matte_warning_keys: set[tuple[str, str, int]] = set()

    def build(self) -> dict[str, Any]:
        self._index_root_tree(self.root_item, ROOT_ALIAS)
        self._index_sequences()
        build_order = self._sequence_build_order()

        self._append_call(
            "create_project",
            {
                "projectName": normalize_project_name(self.project.get("name"), self.input_path.stem),
                "projectPath": self.target_project_path,
            },
        )

        self._emit_project_tree(self.root_item)

        for sequence_node_id in build_order:
            sequence = self.sequence_by_project_item_node_id[sequence_node_id]
            self._emit_sequence(sequence)

        self._append_call("save_project", {})

        self._emit_warning_summary()
        tool_counts = Counter(call["tool"] for call in self.calls)
        sequence_order_metadata = [
            {
                "sequenceAlias": sequence_alias(sequence_node_id),
                "projectItemAlias": project_item_alias(sequence_node_id),
                "nodeId": sequence_node_id,
                "name": self.sequence_by_project_item_node_id[sequence_node_id]["name"],
                "depth": self._sequence_depth(sequence_node_id),
                "frameSize": self._sequence_frame_size_metadata(
                    self.sequence_by_project_item_node_id[sequence_node_id]
                ),
                "childSequenceNodeIds": sorted(self.sequence_dependencies[sequence_node_id]),
            }
            for sequence_node_id in build_order
        ]

        return {
            "version": 1,
            "generatedAt": now_iso(),
            "sourceJsonPath": str(self.input_path),
            "toolDefinitionPath": self.tool_definition_path,
            "targetProjectPath": self.target_project_path,
            "sequencePresetsDirectory": str(self.sequence_presets_dir),
            "sequencePresetTemplatePath": (
                str(self.sequence_preset_template) if self.sequence_preset_template else None
            ),
            "project": {
                "name": self.project.get("name"),
                "sourceProjectPath": self.project.get("path"),
            },
            "sequenceBuildOrder": sequence_order_metadata,
            "featureCounts": dict(sorted(self.feature_counts.items())),
            "warnings": self.warnings,
            "toolCounts": dict(sorted(tool_counts.items())),
            "toolCalls": self.calls,
        }

    def _append_call(self, tool: str, args: dict[str, Any]) -> None:
        self.calls.append(
            {
                "step": len(self.calls) + 1,
                "tool": tool,
                "args": {key: value for key, value in args.items() if value is not None},
            }
        )

    def _sequence_frame_size(self, sequence: dict[str, Any]) -> tuple[int | None, int | None]:
        frame_size = sequence.get("frame_size") or {}
        return positive_int(frame_size.get("width")), positive_int(frame_size.get("height"))

    def _sequence_frame_size_metadata(self, sequence: dict[str, Any]) -> dict[str, int] | None:
        width, height = self._sequence_frame_size(sequence)
        if width is None or height is None:
            return None
        return {"width": width, "height": height}

    def _sequence_preset_path(self, sequence: dict[str, Any]) -> str | None:
        width, height = self._sequence_frame_size(sequence)
        if width is None or height is None:
            return None

        if self.sequence_preset_template is None:
            if not self.sequence_preset_warning_emitted:
                self.warnings.append(
                    "Could not find a Premiere .sqpreset template. create_sequence_asset still "
                    "carries frameWidth/frameHeight, but Premiere may create default-sized sequences."
                )
                self.sequence_preset_warning_emitted = True
            return None

        cache_key = (width, height)
        cached = self.sequence_preset_by_size.get(cache_key)
        if cached is not None:
            return str(cached)

        preset_name = f"Reconstruct {width}x{height} 29.97"
        filename = f"{sanitize_path_part(preset_name, f'reconstruct_{width}x{height}')}.sqpreset"
        preset_path = (self.sequence_presets_dir / filename).resolve()
        write_sequence_preset_from_template(
            template_path=self.sequence_preset_template,
            output_path=preset_path,
            name=preset_name,
            width=width,
            height=height,
        )
        self.sequence_preset_by_size[cache_key] = preset_path
        self.feature_counts["sequencePresets"] += 1
        return str(preset_path)

    def _index_root_tree(self, item: dict[str, Any], parent_alias: str) -> None:
        node_id = item.get("node_id")
        if node_id:
            self.item_by_node_id[node_id] = item
            self.parent_alias_by_node_id[node_id] = parent_alias

        item_alias = parent_alias
        if item.get("type") == 2 and node_id:
            item_alias = bin_alias(node_id)
        elif item.get("type") == 1 and node_id and item.get("is_sequence"):
            item_alias = project_item_alias(node_id)
        elif item.get("type") == 1 and node_id:
            item_alias = project_item_alias(node_id)

        for child in item.get("children") or []:
            self._index_root_tree(child, item_alias)

    def _index_sequences(self) -> None:
        for sequence in self.project.get("sequences") or []:
            project_item = sequence.get("project_item") or {}
            node_id = project_item.get("node_id")
            if not node_id:
                raise ValueError(f"Sequence missing project_item.node_id: {sequence.get('name')!r}")
            self.sequence_by_project_item_node_id[node_id] = sequence

        for node_id, sequence in self.sequence_by_project_item_node_id.items():
            for track_type_key in ("video_tracks", "audio_tracks"):
                for track in sequence.get(track_type_key) or []:
                    for clip in track.get("clips") or []:
                        project_item = clip.get("project_item") or {}
                        if not project_item.get("is_sequence"):
                            continue
                        child_node_id = project_item.get("node_id")
                        if not child_node_id:
                            continue
                        if child_node_id == node_id:
                            continue
                        self.sequence_dependencies[node_id].add(child_node_id)
                        self.feature_counts["nestedSequenceClips"] += 1
                        if child_node_id not in self.sequence_by_project_item_node_id:
                            self.warnings.append(
                                "Missing child sequence definition for sequence project item "
                                f"{child_node_id} referenced by {sequence.get('name')!r}."
                            )

    def _sequence_build_order(self) -> list[str]:
        order: list[str] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node_id: str) -> None:
            if node_id in visited:
                return
            if node_id in visiting:
                raise ValueError(f"Sequence dependency cycle detected at {node_id}.")

            visiting.add(node_id)
            for child_node_id in sorted(self.sequence_dependencies.get(node_id, set())):
                if child_node_id in self.sequence_by_project_item_node_id:
                    visit(child_node_id)
            visiting.remove(node_id)
            visited.add(node_id)
            order.append(node_id)

        for node_id in sorted(self.sequence_by_project_item_node_id):
            visit(node_id)

        return order

    def _sequence_depth(self, node_id: str) -> int:
        cached = self.sequence_depth_cache.get(node_id)
        if cached is not None:
            return cached

        children = [
            child
            for child in self.sequence_dependencies.get(node_id, set())
            if child in self.sequence_by_project_item_node_id
        ]
        if not children:
            depth = 0
        else:
            depth = 1 + max(self._sequence_depth(child) for child in children)

        self.sequence_depth_cache[node_id] = depth
        return depth

    def _emit_project_tree(self, root_item: dict[str, Any]) -> None:
        for child in root_item.get("children") or []:
            self._emit_project_tree_item(child)

    def _emit_project_tree_item(self, item: dict[str, Any]) -> None:
        item_type = item.get("type")
        node_id = item.get("node_id")
        if not node_id:
            return

        if item_type == 2:
            self._append_call(
                "create_bin",
                {
                    "itemAlias": bin_alias(node_id),
                    "name": item.get("name"),
                    "parentAlias": self.parent_alias_by_node_id.get(node_id, ROOT_ALIAS),
                },
            )
            for child in item.get("children") or []:
                self._emit_project_tree_item(child)
            return

        if item.get("is_sequence"):
            return

        parent_alias = self.parent_alias_by_node_id.get(node_id, ROOT_ALIAS)
        media_path = item.get("media_path")
        if media_path:
            self._append_call(
                "import_media_item",
                {
                    "projectItemAlias": project_item_alias(node_id),
                    "filePath": media_path,
                    "parentAlias": parent_alias,
                    "allowOffline": bool(item.get("is_offline")),
                },
            )
            return

        if is_graphic_generated_project_item(item):
            self.feature_counts["graphicGeneratedProjectItems"] += 1
            return

        if is_adjustment_layer_item(item):
            self.feature_counts["adjustmentLayerProjectItems"] += 1
            self.feature_counts["generatedProjectItems"] += 1
            self._append_call(
                "create_generated_project_item",
                {
                    "projectItemAlias": project_item_alias(node_id),
                    "generatorType": "adjustment_layer",
                    "name": item.get("name"),
                    "parentAlias": parent_alias,
                    "durationSecondsHint": seconds(item.get("out_point")) - seconds(item.get("in_point")),
                },
            )
            return

        if is_synthetic_color_matte_item(item):
            self.feature_counts["syntheticColorMattes"] += 1
            self._append_call(
                "import_media_item",
                {
                    "projectItemAlias": project_item_alias(node_id),
                    "filePath": str((self.synthetic_assets_dir / synthetic_item_asset_name(item)).resolve()),
                    "parentAlias": parent_alias,
                    "allowOffline": False,
                },
            )
            return

        self.feature_counts["generatedProjectItems"] += 1
        self._append_call(
            "create_generated_project_item",
            {
                "projectItemAlias": project_item_alias(node_id),
                "generatorType": normalize_generated_item_type(item),
                "name": item.get("name"),
                "parentAlias": parent_alias,
                "durationSecondsHint": seconds(item.get("out_point")) - seconds(item.get("in_point")),
            },
        )

    def _emit_sequence(self, sequence: dict[str, Any]) -> None:
        project_item = sequence.get("project_item") or {}
        node_id = project_item["node_id"]
        seq_alias = sequence_alias(node_id)
        seq_project_item_alias = project_item_alias(node_id)
        frame_width, frame_height = self._sequence_frame_size(sequence)

        self._append_call(
            "create_sequence_asset",
            {
                "sequenceAlias": seq_alias,
                "projectItemAlias": seq_project_item_alias,
                "name": sequence.get("name"),
                "parentAlias": self.parent_alias_by_node_id.get(node_id, ROOT_ALIAS),
                "frameWidth": frame_width,
                "frameHeight": frame_height,
                "presetPath": self._sequence_preset_path(sequence),
            },
        )
        self._append_call("activate_sequence", {"sequenceAlias": seq_alias})

        video_track_count = self._track_count(sequence.get("video_tracks") or [])
        audio_track_count = self._track_count(sequence.get("audio_tracks") or [])
        self._append_call(
            "ensure_sequence_track_count",
            {
                "sequenceAlias": seq_alias,
                "videoTrackCount": video_track_count,
                "audioTrackCount": audio_track_count,
            },
        )

        self.feature_counts["sequences"] += 1
        self.feature_counts["videoTracks"] += video_track_count
        self.feature_counts["audioTracks"] += audio_track_count

        self._index_linked_sequence_clip_pairs(sequence)
        video_tracks_by_index = {
            int(track.get("index", 0)): track for track in sequence.get("video_tracks") or []
        }
        audio_tracks_by_index = {
            int(track.get("index", 0)): track for track in sequence.get("audio_tracks") or []
        }
        for track_index in range(video_track_count):
            video_track = video_tracks_by_index.get(track_index)
            if video_track is None:
                continue
            self._emit_track_clips(sequence, video_track, "video")
            self._emit_track_transitions(sequence, video_track, "video")

        # Emit audio after all video content for the same sequence so reverse-delete
        # order can safely peel audio first against a fully constructed timeline.
        for track_index in range(audio_track_count):
            audio_track = audio_tracks_by_index.get(track_index)
            if audio_track is None:
                continue
            self._emit_track_clips(sequence, audio_track, "audio")
            self._emit_track_transitions(sequence, audio_track, "audio")

        for marker in sequence.get("markers") or []:
            start_seconds = seconds(marker.get("start"))
            end_seconds = seconds(marker.get("end"), start_seconds)
            self.feature_counts["markers"] += 1
            self._append_call(
                "add_sequence_marker",
                {
                    "sequenceAlias": seq_alias,
                    "name": marker.get("name") or "",
                    "comments": marker.get("comments") or "",
                    "markerType": marker.get("type") or "Comment",
                    "startTimeSeconds": start_seconds,
                    "durationSeconds": max(0.0, end_seconds - start_seconds),
                },
            )

    def _track_count(self, tracks: list[dict[str, Any]]) -> int:
        if not tracks:
            return 0
        return max(int(track.get("index", 0)) for track in tracks) + 1

    def _linked_sequence_clip_key(self, clip: dict[str, Any]) -> tuple[Any, ...] | None:
        project_item = clip.get("project_item") or {}
        if not project_item.get("is_sequence") or not project_item.get("node_id"):
            return None
        return (
            project_item.get("node_id"),
            seconds(clip.get("start")),
            seconds(clip.get("in_point")),
            seconds(clip.get("out_point")),
            seconds(clip.get("duration")),
            bool(clip.get("disabled")),
        )

    def _index_linked_sequence_clip_pairs(self, sequence: dict[str, Any]) -> None:
        video_candidates: dict[tuple[Any, ...], list[tuple[dict[str, Any], int]]] = defaultdict(list)
        audio_candidates: dict[tuple[Any, ...], list[tuple[dict[str, Any], int]]] = defaultdict(list)

        for track_type_key, candidates in (
            ("video_tracks", video_candidates),
            ("audio_tracks", audio_candidates),
        ):
            for track in sequence.get(track_type_key) or []:
                track_index = int(track.get("index", 0))
                for clip in track.get("clips") or []:
                    key = self._linked_sequence_clip_key(clip)
                    if key is not None:
                        candidates[key].append((clip, track_index))

        for key, video_entries in video_candidates.items():
            audio_entries = audio_candidates.get(key) or []
            if len(video_entries) != 1 or len(audio_entries) != 1:
                continue
            video_clip, video_track_index = video_entries[0]
            audio_clip, audio_track_index = audio_entries[0]
            video_node_id = video_clip.get("node_id")
            audio_node_id = audio_clip.get("node_id")
            if not video_node_id or not audio_node_id:
                continue
            self.linked_sequence_primary_clip_pairs[video_node_id] = {
                "audioClip": audio_clip,
                "audioTrackIndex": audio_track_index,
                "videoTrackIndex": video_track_index,
            }
            self.linked_sequence_secondary_clip_node_ids.add(audio_node_id)
            self.feature_counts["linkedSequenceClipPairs"] += 1

    def _clip_time_range(self, clip: dict[str, Any]) -> tuple[float, float]:
        start_seconds = seconds(clip.get("start"))
        duration_seconds = seconds(clip.get("duration"))
        end_seconds = seconds(clip.get("end"), start_seconds + duration_seconds)
        if end_seconds < start_seconds:
            end_seconds = start_seconds
        return start_seconds, end_seconds

    def _sequence_video_track_number_by_id(self, sequence: dict[str, Any]) -> dict[int, int]:
        mapping: dict[int, int] = {}
        for track in sequence.get("video_tracks") or []:
            track_id = positive_int(track.get("id"))
            if track_id is None:
                continue
            mapping[track_id] = int(track.get("index", 0)) + 1
        return mapping

    def _warn_invalid_track_matte_reference(
        self,
        sequence: dict[str, Any],
        clip: dict[str, Any] | None,
        raw_value: int,
    ) -> None:
        sequence_name = sequence.get("name") or sequence.get("project_item", {}).get("node_id") or "<unknown>"
        clip_name = (
            (clip or {}).get("name")
            or (clip or {}).get("node_id")
            or "<unknown>"
        )
        warning_key = (str(sequence_name), str(clip_name), raw_value)
        if warning_key in self._track_matte_warning_keys:
            return
        self._track_matte_warning_keys.add(warning_key)
        self.warnings.append(
            "Track Matte on clip {} in sequence {} referenced track value {}, but no matching video "
            "track id or track number exists in the reconstructed sequence.".format(
                clip_name,
                sequence_name,
                raw_value,
            )
        )

    def _rewrite_track_matte_component_snapshot(
        self,
        component_snapshot: dict[str, Any],
        sequence: dict[str, Any],
        clip: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if component_snapshot.get("matchName") not in TRACK_MATTE_COMPONENT_MATCH_NAMES:
            return component_snapshot

        matte_property: dict[str, Any] | None = None
        for prop in component_snapshot.get("properties") or []:
            if prop.get("displayName") in TRACK_MATTE_TARGET_PROPERTY_DISPLAY_NAMES:
                matte_property = prop
                break
        if matte_property is None:
            return component_snapshot

        raw_value = positive_int(matte_property.get("value"))
        if raw_value is None:
            return component_snapshot

        track_id_to_number = self._sequence_video_track_number_by_id(sequence)
        if raw_value in track_id_to_number:
            resolved_track_number = track_id_to_number[raw_value]
            if resolved_track_number != raw_value:
                matte_property["value"] = resolved_track_number
                self.feature_counts["trackMatteTrackIdRemaps"] += 1
            return component_snapshot

        valid_track_numbers = set(track_id_to_number.values())
        if raw_value in valid_track_numbers:
            return component_snapshot

        self._warn_invalid_track_matte_reference(sequence, clip, raw_value)
        return component_snapshot

    def _normalized_component_snapshot_for_sequence(
        self,
        component: dict[str, Any],
        sequence: dict[str, Any],
        clip: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        component_snapshot = normalized_component_snapshot(
            component,
            self.feature_counts,
            curve_encoding=self.curve_encoding,
        )
        return self._rewrite_track_matte_component_snapshot(component_snapshot, sequence, clip)

    def _reconstructed_clip_source_in_seconds(
        self,
        clip: dict[str, Any],
    ) -> float:
        project_item = clip.get("project_item")
        if project_item is None or is_graphic_generated_project_item(project_item):
            return 0.0
        if is_synthetic_color_matte_item(project_item):
            return 0.0
        return seconds(clip.get("in_point"))

    def _component_snapshot_for_emitted_clip(
        self,
        component: dict[str, Any],
        sequence: dict[str, Any],
        clip: dict[str, Any],
    ) -> dict[str, Any]:
        component_snapshot = self._normalized_component_snapshot_for_sequence(component, sequence, clip)
        delta_seconds = self._reconstructed_clip_source_in_seconds(clip) - seconds(clip.get("in_point"))
        return rebase_component_snapshot_keyframes(component_snapshot, delta_seconds)

    def _emit_track_clips(
        self,
        sequence: dict[str, Any],
        track: dict[str, Any],
        track_type: str,
    ) -> None:
        sequence_node_id = sequence["project_item"]["node_id"]
        seq_alias = sequence_alias(sequence_node_id)
        track_index = int(track.get("index", 0))
        clips = sorted(
            track.get("clips") or [],
            key=lambda clip: (seconds(clip.get("start")), int(clip.get("index", 0))),
        )

        for clip in clips:
            self.feature_counts["clips"] += 1
            if clip.get("node_id") in self.linked_sequence_secondary_clip_node_ids:
                continue

            project_item = clip.get("project_item")
            project_item_is_graphic = is_graphic_generated_project_item(project_item)
            project_item_is_synthetic_color_matte = is_synthetic_color_matte_item(project_item)
            project_item_is_adjustment_layer = bool(
                clip.get("is_adjustment_layer")
                or is_adjustment_layer_item(project_item)
            )
            alias = clip_alias(clip["node_id"])
            sequence_frame_size = sequence.get("frame_size") or {}

            if project_item_is_adjustment_layer:
                self.feature_counts["adjustmentLayerClips"] += 1
            if project_item is None or project_item_is_graphic:
                self.feature_counts["graphicClips"] += 1
                if project_item_is_graphic:
                    self.feature_counts["graphicProjectItemClips"] += 1
                    graphic_spec = build_project_item_graphic_spec(
                        project_item,
                        self.feature_counts,
                        clip,
                        curve_encoding=self.curve_encoding,
                    )
                else:
                    graphic_spec = build_graphic_spec(
                        clip,
                        self.feature_counts,
                        curve_encoding=self.curve_encoding,
                    )
                graphic_key = graphic_spec_cache_key(graphic_spec)
                self._append_call(
                    "create_graphic_clip",
                    {
                        "clipAlias": alias,
                        "sequenceAlias": seq_alias,
                        "trackIndex": track_index,
                        "startTimeSeconds": seconds(clip.get("start")),
                        "durationSeconds": seconds(clip.get("duration")),
                        "name": clip.get("name"),
                        "textContent": (
                            clip.get("text_content")
                            or (project_item.get("text_content") if isinstance(project_item, dict) else None)
                            or []
                        ),
                        "disabled": bool(clip.get("disabled")),
                        "playBackwards": True if clip.get("play_backwards") else None,
                        "graphicCacheKey": graphic_key,
                        "aeProjectPath": str((self.graphic_artifacts_dir / f"{graphic_key}.aep").resolve()),
                        "mogrtPath": str((self.graphic_artifacts_dir / f"{graphic_key}.mogrt").resolve()),
                        "graphicSpec": graphic_spec,
                        "aeBuilderMode": "rebuild_text_shape_mogrt",
                        "frameWidth": sequence_frame_size.get("width"),
                        "frameHeight": sequence_frame_size.get("height"),
                        "sourceProjectItemAlias": (
                            project_item_alias(project_item["node_id"])
                            if project_item_is_graphic and project_item.get("node_id")
                            else None
                        ),
                        "graphicSourceKind": (
                            "project_item_generated_graphic"
                            if project_item_is_graphic
                            else "clip_local_graphic"
                        ),
                    },
                )
            elif project_item_is_adjustment_layer:
                self._append_call(
                    "create_clip_from_project_item",
                    {
                        "clipAlias": alias,
                        "sequenceAlias": seq_alias,
                        "projectItemAlias": project_item_alias(project_item["node_id"]),
                        "trackType": track_type,
                        "trackIndex": track_index,
                        "startTimeSeconds": seconds(clip.get("start")),
                        "sourceInSeconds": 0.0,
                        "sourceOutSeconds": seconds(clip.get("duration")),
                        "originalSourceInSeconds": seconds(clip.get("in_point")),
                        "originalSourceOutSeconds": seconds(clip.get("out_point")),
                        "disabled": bool(clip.get("disabled")),
                        "playBackwards": True if clip.get("play_backwards") else None,
                        "name": clip.get("name"),
                        "sourceType": "generated_item",
                    },
                )
            else:
                source_type = "sequence" if project_item.get("is_sequence") else "project_item"
                call_args = {
                    "clipAlias": alias,
                    "sequenceAlias": seq_alias,
                    "projectItemAlias": project_item_alias(project_item["node_id"]),
                    "trackType": track_type,
                    "trackIndex": track_index,
                    "startTimeSeconds": seconds(clip.get("start")),
                    "sourceInSeconds": seconds(clip.get("in_point")),
                    "sourceOutSeconds": seconds(clip.get("out_point")),
                    "disabled": bool(clip.get("disabled")),
                    "playBackwards": True if clip.get("play_backwards") else None,
                    "name": clip.get("name"),
                    "sourceType": source_type,
                }
                if source_type == "sequence":
                    linked_pair = self.linked_sequence_primary_clip_pairs.get(clip.get("node_id"))
                    if linked_pair:
                        audio_clip = linked_pair["audioClip"]
                        call_args.update(
                            {
                                "videoTrackIndex": linked_pair["videoTrackIndex"],
                                "audioTrackIndex": linked_pair["audioTrackIndex"],
                                "linkedAudioClipAlias": clip_alias(audio_clip["node_id"]),
                                "linkedAudioTrackIndex": linked_pair["audioTrackIndex"],
                                "linkedInsertMode": "video_audio",
                            }
                        )
                    elif track_type == "video":
                        call_args.update(
                            {
                                "videoTrackIndex": track_index,
                                "audioTrackIndex": -1,
                                "suppressLinkedAudio": True,
                            }
                        )
                    elif track_type == "audio":
                        call_args.update(
                            {
                                "videoTrackIndex": -1,
                                "audioTrackIndex": track_index,
                                "suppressLinkedVideo": True,
                            }
                        )
                self._append_call("create_clip_from_project_item", call_args)
                if project_item_is_synthetic_color_matte:
                    self.calls[-1]["args"]["sourceInSeconds"] = 0.0
                    self.calls[-1]["args"]["sourceOutSeconds"] = seconds(clip.get("duration"))
                    self.calls[-1]["args"]["sourceType"] = "synthetic_color_matte"

            components_for_reconstruction = maybe_compensate_synthetic_color_matte_motion(
                clip,
                sequence,
                list(clip.get("components") or []),
            )
            for component in components_for_reconstruction:
                if (
                    (project_item is None or project_item_is_graphic)
                    and component.get("match_name") in GRAPHIC_MOGRT_COMPONENT_MATCH_NAMES
                ):
                    continue
                if not should_emit_component(clip, component, self.include_default_components):
                    continue
                self.feature_counts["componentSnapshots"] += 1
                self._append_call(
                    "apply_clip_component_snapshot",
                    {
                        "clipAlias": alias,
                        "componentSnapshot": self._component_snapshot_for_emitted_clip(
                            component,
                            sequence,
                            clip,
                        ),
                    },
                )

    def _emit_track_transitions(
        self,
        sequence: dict[str, Any],
        track: dict[str, Any],
        track_type: str,
    ) -> None:
        sequence_node_id = sequence["project_item"]["node_id"]
        seq_alias = sequence_alias(sequence_node_id)
        track_index = int(track.get("index", 0))

        for index, transition in enumerate(track.get("transitions") or []):
            self.feature_counts["transitions"] += 1
            if track_type == "audio":
                self.feature_counts["audioTransitions"] += 1
            else:
                self.feature_counts["videoTransitions"] += 1

            transition_snapshot = {
                "index": transition.get("index"),
                "name": transition.get("name"),
                "matchName": transition.get("match_name"),
                "mediaType": transition.get("media_type"),
                "startTimeSeconds": seconds(transition.get("start")),
                "endTimeSeconds": seconds(transition.get("end")),
                "durationSeconds": seconds(transition.get("duration")),
                "disabled": bool(transition.get("disabled")),
                "components": [
                    self._normalized_component_snapshot_for_sequence(component, sequence)
                    for component in transition.get("components") or []
                ],
            }

            self._append_call(
                "create_transition_from_snapshot",
                {
                    "transitionAlias": transition_alias(
                        transition.get("node_id"),
                        sequence_node_id,
                        track_type,
                        track_index,
                        index,
                    ),
                    "sequenceAlias": seq_alias,
                    "trackType": track_type,
                    "trackIndex": track_index,
                    "nearTimeSeconds": (
                        seconds(transition.get("start")) + seconds(transition.get("end"))
                    )
                    / 2.0,
                    "snapshot": transition_snapshot,
                },
            )

    def _emit_warning_summary(self) -> None:
        if self.feature_counts["graphicClips"]:
            self.warnings.append(
                "Encountered graphic clips or generated graphic project items that require MOGRT reconstruction. "
                "These now emit an AE-oriented graphicSpec plus deterministic .aep/.mogrt artifact paths. "
                "A separate AE scripting builder is expected to rebuild Text/Shape/Graphic Group authoring and export the MOGRT before Premiere executes create_graphic_clip."
            )
        if self.feature_counts["generatedProjectItems"]:
            self.warnings.append(
                "Encountered generated project items without media_path. "
                "These require create_generated_project_item and a QE/internal creation path."
            )
        if self.feature_counts["adjustmentLayerProjectItems"]:
            self.warnings.append(
                "Encountered adjustment-layer project items. Tool-call generation preserves that "
                "original semantic via create_generated_project_item(generatorType=adjustment_layer). "
                "Public UXP executors must use QE/internal fallback or another explicit equivalent implementation."
            )
        if self.feature_counts["syntheticColorMattes"]:
            self.warnings.append(
                "Encountered synthetic color-matte project items. "
                "These were normalized into deterministic PNG assets under synthetic-assets and then imported as normal still media."
            )
        if self.feature_counts["subcomponents"] or self.feature_counts["groupProperties"]:
            self.warnings.append(
                "Encountered nested component structures (subcomponents or grouped properties). "
                "apply_clip_component_snapshot must recursively hydrate those trees."
            )
        if self.feature_counts["dictValueProperties"]:
            self.warnings.append(
                "Encountered complex structured parameter payloads such as Source Text flatbuffers "
                "or binary/arb blobs. Those usually need QE/internal fallback handling."
            )
        if self.feature_counts["audioTransitions"]:
            self.warnings.append(
                "Encountered audio transitions. Public UXP does not expose a generic audio-transition "
                "write API, so QE fallback is required."
            )


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input JSON not found: {input_path}")

    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else input_path.with_suffix(".tool_calls.json")
    )
    tool_definition_path = (
        str(Path(args.tool_definitions).expanduser().resolve())
        if args.tool_definitions
        else str((Path(__file__).resolve().parent / "uxp_reconstruction_tool_definitions.json").resolve())
    )
    target_project_path = (
        str(Path(args.target_project).expanduser().resolve())
        if args.target_project
        else str(input_path.with_suffix(".reconstructed.prproj"))
    )
    graphic_artifacts_dir = (
        Path(args.graphic_artifacts_dir).expanduser().resolve()
        if args.graphic_artifacts_dir
        else (input_path.parent / f"{input_path.stem}.graphic-assets").resolve()
    )
    synthetic_assets_dir = (
        Path(args.synthetic_assets_dir).expanduser().resolve()
        if args.synthetic_assets_dir
        else (input_path.parent / f"{input_path.stem}.synthetic-assets").resolve()
    )
    sequence_presets_dir = (
        Path(args.sequence_presets_dir).expanduser().resolve()
        if args.sequence_presets_dir
        else (input_path.parent / f"{input_path.stem}.sequence-presets").resolve()
    )
    sequence_preset_template = (
        Path(args.sequence_preset_template).expanduser().resolve()
        if args.sequence_preset_template
        else detect_sequence_preset_template()
    )
    if sequence_preset_template is not None and not sequence_preset_template.is_file():
        raise FileNotFoundError(f"Sequence preset template not found: {sequence_preset_template}")

    with input_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict) or "project" not in payload:
        raise ValueError("Input JSON does not look like the expected official-like exporter output.")

    builder = ToolCallBuilder(
        payload,
        input_path=input_path,
        target_project_path=target_project_path,
        tool_definition_path=tool_definition_path,
        graphic_artifacts_dir=graphic_artifacts_dir,
        synthetic_assets_dir=synthetic_assets_dir,
        sequence_presets_dir=sequence_presets_dir,
        sequence_preset_template=sequence_preset_template,
        include_default_components=args.include_default_components,
        curve_encoding=args.curve_encoding,
    )
    plan = builder.build()

    output_path.write_text(
        json.dumps(plan, ensure_ascii=False, indent=args.indent) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote tool-call plan to {output_path}")
    print(
        "Summary:",
        json.dumps(
            {
                "sequenceCount": len(plan["sequenceBuildOrder"]),
                "toolCallCount": len(plan["toolCalls"]),
                "featureCounts": plan["featureCounts"],
            },
            ensure_ascii=False,
        ),
    )


if __name__ == "__main__":
    main()

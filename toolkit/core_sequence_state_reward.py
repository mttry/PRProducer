#!/usr/bin/env python3
"""Semantic terminal-state reward for a single Premiere core sequence.

The reward deliberately ignores raw track numbers and tool-call history.  It
matches the clips that exist in the final predicted and GT states, compares
their placement, overlap-order/dependency graph, static effect values and
keyframed parameter curves, and returns an auditable breakdown.

This module does not render media.  It is the JSON-only reward used by the
first online-RL experiment; FFmpeg observations are produced independently by
``ffmpeg_online_rl_env.py``.
"""

from __future__ import annotations

from keyframe_interpolation import interpolation_code
from weighted_state_reward import REWARD_WEIGHTS, weighted_state_reward

import argparse
import copy
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Sequence


REWARD_VERSION = "core-sequence-state-json-v9-arithmetic-relation20"
PROCESS_REWARD_VERSION = "core-sequence-process-potential-v1"
EPSILON = 1e-9
EFFECT_CATEGORIES = ("layout", "opacity", "other_effect")
LAYOUT_PARAMETER_WEIGHTS = {
    "position": 0.44,
    "scale": 0.20,
    "rotation": 0.12,
    "skew": 0.04,
    "crop": 0.20,
}
LAYOUT_HALF_SCORE_TOLERANCES = {
    "position": 0.15,
    "scale": math.log(1.20),
    "rotation": 15.0,
    "skew": 10.0,
    "crop": 0.15,
}


def _number(value: Any, default: float = 0.0) -> float:
    if isinstance(value, dict):
        value = value.get("seconds", value.get("value", default))
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _seconds(value: Any) -> float:
    return _number(value, 0.0)


def _normalized_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().casefold())


def _sequence_alias(sequence: dict[str, Any]) -> str:
    node_id = str((sequence.get("project_item") or {}).get("node_id") or "")
    return f"sequence:{node_id}" if node_id else f"sequence-name:{sequence.get('name') or ''}"


def find_sequence(state: dict[str, Any], selector: str) -> dict[str, Any]:
    sequences = (state.get("project") or {}).get("sequences") or []
    selector_node = selector.rsplit(":", 1)[-1] if ":" in selector else selector
    candidates = []
    for sequence in sequences:
        if not isinstance(sequence, dict):
            continue
        item = sequence.get("project_item") or {}
        values = {
            str(sequence.get("name") or ""),
            str(sequence.get("sequence_id") or ""),
            str(item.get("node_id") or ""),
            _sequence_alias(sequence),
        }
        if selector in values or selector_node in values:
            candidates.append(sequence)
    if not candidates:
        raise KeyError(f"sequence not found: {selector}")
    if len(candidates) > 1:
        exact_alias = [sequence for sequence in candidates if _sequence_alias(sequence) == selector]
        if len(exact_alias) == 1:
            return exact_alias[0]
        raise ValueError(f"ambiguous sequence selector {selector!r}: {len(candidates)} matches")
    return candidates[0]


def _component_name(component: dict[str, Any]) -> str:
    return str(component.get("match_name") or component.get("matchName") or component.get("display_name") or "")


def _properties(component: dict[str, Any]) -> list[dict[str, Any]]:
    value = component.get("properties") or []
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        result = []
        for key, item in value.items():
            label = str(key).partition(":")[2] or str(key)
            if isinstance(item, dict) and ("value" in item or "keyframes" in item):
                payload = copy.deepcopy(item)
                payload.setdefault("display_name", label)
            else:
                payload = {"display_name": label, "value": copy.deepcopy(item)}
            result.append(payload)
        return result
    return []


def _property_name(prop: dict[str, Any], ordinal: int) -> str:
    value = prop.get("display_name") or prop.get("displayName") or prop.get("name")
    return _normalized_text(value if value is not None else f"index:{prop.get('index', ordinal)}")


def _property_key(prop: dict[str, Any], ordinal: int) -> str:
    if prop.get("index") is not None:
        try:
            return f"index:{int(prop['index'])}"
        except (TypeError, ValueError):
            pass
    return _property_name(prop, ordinal)


def _source_text(components: Iterable[dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    fallback: tuple[str, dict[str, Any]] | None = None
    for component in components:
        name = _normalized_text(_component_name(component))
        if "text" not in name:
            continue
        for ordinal, prop in enumerate(_properties(component)):
            prop_name = _property_name(prop, ordinal)
            value = prop.get("value")
            if "source text" not in prop_name and not (isinstance(value, dict) and "text" in value):
                continue
            if isinstance(value, dict):
                result = str(value.get("text") or ""), copy.deepcopy(value.get("style") or {})
                if result[0]:
                    return result
                fallback = fallback or result
            if isinstance(value, str):
                if value:
                    return value, {}
                fallback = fallback or (value, {})
    return fallback


@dataclass
class ClipView:
    ordinal: int
    track_type: str
    track_index: int
    clip_index: int
    node_id: str
    name: str
    source_node_id: str
    source_name: str
    is_sequence: bool
    start: float
    end: float
    components: list[dict[str, Any]]
    text: str
    text_style: dict[str, Any]
    frame_width: float
    frame_height: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def weight(self) -> float:
        duration_weight = math.sqrt(max(self.duration, 1.0 / 30.0))
        return max(0.25, min(4.0, duration_weight)) * (0.5 if self.track_type == "audio" else 1.0)

    @property
    def identity(self) -> str:
        if self.source_node_id:
            return f"node:{self.source_node_id}"
        if self.text:
            return f"text:{_normalized_text(self.text)}"
        return f"name:{_normalized_text(self.source_name or self.name)}"


def _clip_detail(clip: ClipView) -> dict[str, Any]:
    """Serialize a clip without traversing large generated-component payloads."""
    return {
        "ordinal": clip.ordinal,
        "track_type": clip.track_type,
        "track_index": clip.track_index,
        "clip_index": clip.clip_index,
        "node_id": clip.node_id,
        "name": clip.name,
        "source_node_id": clip.source_node_id,
        "source_name": clip.source_name,
        "is_sequence": clip.is_sequence,
        "start": clip.start,
        "end": clip.end,
        "components": [_component_name(item) for item in clip.components],
        "text": clip.text,
        "text_style": copy.deepcopy(clip.text_style),
        "frame_width": clip.frame_width,
        "frame_height": clip.frame_height,
    }


def sequence_clips(sequence: dict[str, Any]) -> list[ClipView]:
    result: list[ClipView] = []
    ordinal = 0
    for track_type, key in (("video", "video_tracks"), ("audio", "audio_tracks")):
        for track_ordinal, track in enumerate(sequence.get(key) or []):
            if not isinstance(track, dict):
                continue
            try:
                track_index = int(track.get("index", track_ordinal))
            except (TypeError, ValueError):
                track_index = track_ordinal
            for clip_ordinal, clip in enumerate(track.get("clips") or []):
                if not isinstance(clip, dict) or clip.get("disabled") is True:
                    continue
                components = [item for item in clip.get("components") or [] if isinstance(item, dict)]
                item = clip.get("project_item") or {}
                # Premiere stores an untouched generated graphic's Text/Shape
                # layers on its project item.  Once a rollout emits explicit
                # graphic-layer tools those clip-local components take over.
                # Mirror the FFmpeg renderer's precedence so GT and predicted
                # states expose the same effective transform hierarchy.
                if not any(
                    _normalized_text(_component_name(component))
                    in {"ae.adbe text", "ae.adbe shape"}
                    for component in components
                ):
                    components.extend(
                        component
                        for component in item.get("generated_components") or []
                        if isinstance(component, dict)
                    )
                text_payload = _source_text(components)
                frame_size = clip.get("frame_size") or sequence.get("frame_size") or {}
                result.append(
                    ClipView(
                        ordinal=ordinal,
                        track_type=track_type,
                        track_index=track_index,
                        clip_index=int(clip.get("index", clip_ordinal) or 0),
                        node_id=str(clip.get("node_id") or ""),
                        name=str(clip.get("name") or ""),
                        source_node_id=str(item.get("node_id") or ""),
                        source_name=str(item.get("name") or clip.get("name") or ""),
                        is_sequence=bool(item.get("is_sequence")),
                        start=_seconds(clip.get("start")),
                        end=_seconds(clip.get("end")),
                        components=components,
                        text=text_payload[0] if text_payload else "",
                        text_style=text_payload[1] if text_payload else {},
                        frame_width=max(_number(frame_size.get("width"), 1920.0), 1.0),
                        frame_height=max(_number(frame_size.get("height"), 1080.0), 1.0),
                    )
                )
                ordinal += 1
    return result


def interval_iou(left: tuple[float, float], right: tuple[float, float]) -> float:
    intersection = max(0.0, min(left[1], right[1]) - max(left[0], right[0]))
    union = max(left[1], right[1]) - min(left[0], right[0])
    if union <= EPSILON:
        return 1.0 if abs(left[0] - right[0]) <= EPSILON else 0.0
    return max(0.0, min(1.0, intersection / union))


def identity_score(gt: ClipView, pred: ClipView) -> float:
    if gt.track_type != pred.track_type:
        return 0.0
    if gt.source_node_id and pred.source_node_id:
        return 1.0 if gt.source_node_id == pred.source_node_id else 0.0
    if gt.text or pred.text:
        if not (gt.text and pred.text):
            return 0.0
        return SequenceMatcher(None, _normalized_text(gt.text), _normalized_text(pred.text)).ratio()
    gt_name = _normalized_text(gt.source_name or gt.name)
    pred_name = _normalized_text(pred.source_name or pred.name)
    if gt_name == pred_name and gt_name:
        return 0.95
    if not gt_name or not pred_name:
        return 0.0
    return 0.75 * SequenceMatcher(None, gt_name, pred_name).ratio()


def match_clips(gt_clips: Sequence[ClipView], pred_clips: Sequence[ClipView]) -> list[tuple[int, int, float]]:
    """Deterministic maximum-first matching with identity as the hard signal."""
    candidates: list[tuple[float, float, int, int]] = []
    for gt_index, gt in enumerate(gt_clips):
        for pred_index, pred in enumerate(pred_clips):
            identity = identity_score(gt, pred)
            if identity < 0.45:
                continue
            timing = interval_iou((gt.start, gt.end), (pred.start, pred.end))
            candidates.append((identity, timing, gt_index, pred_index))
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    result = []
    for identity, _timing, gt_index, pred_index in candidates:
        if gt_index in used_gt or pred_index in used_pred:
            continue
        used_gt.add(gt_index)
        used_pred.add(pred_index)
        result.append((gt_index, pred_index, identity))
    return sorted(result)


def _weighted_mean(items: Iterable[tuple[float, float]], default: float = 1.0) -> float:
    pairs = [(max(0.0, weight), max(0.0, min(1.0, score))) for weight, score in items]
    mass = sum(weight for weight, _score in pairs)
    if mass <= EPSILON:
        return default
    return sum(weight * score for weight, score in pairs) / mass


def _matched_clip_mean(
    gt_clips: Sequence[ClipView],
    pred_clips: Sequence[ClipView],
    values: Iterable[tuple[int, int, float]],
) -> float:
    """Average matched values while treating missing/extra clips as zero.

    This follows the useful part of PSDesigner's parameter-denominated reward:
    only matched names receive a value reward, while unmatched expected items
    remain in the denominator.  We additionally include predicted mass in a
    symmetric denominator so hallucinated clips are not free.
    """
    gt_mass = sum(clip.weight for clip in gt_clips)
    pred_mass = sum(clip.weight for clip in pred_clips)
    denominator = gt_mass + pred_mass
    if denominator <= EPSILON:
        return 1.0
    numerator = 0.0
    for gt_index, pred_index, score in values:
        matched_mass = min(gt_clips[gt_index].weight, pred_clips[pred_index].weight)
        numerator += 2.0 * matched_mass * max(0.0, min(1.0, score))
    return max(0.0, min(1.0, numerator / denominator))


def time_score(gt: ClipView, pred: ClipView, fps: float) -> dict[str, float]:
    iou = interval_iou((gt.start, gt.end), (pred.start, pred.end))
    tau = max(2.0 / max(fps, EPSILON), 0.05 * max(gt.duration, 1.0 / max(fps, EPSILON)))
    boundary_error = abs(pred.start - gt.start) + abs(pred.end - gt.end)
    boundary = math.exp(-boundary_error / max(tau, EPSILON))
    return {
        "iou": iou,
        "boundary": boundary,
        "startErrorSeconds": abs(pred.start - gt.start),
        "endErrorSeconds": abs(pred.end - gt.end),
        "score": 0.7 * iou + 0.3 * boundary,
    }


def _hex_color(value: Any) -> tuple[float, float, float] | None:
    if isinstance(value, dict):
        for key in ("value", "hex", "rgb_hex"):
            if key in value:
                return _hex_color(value[key])
        if all(key in value for key in ("r", "g", "b")):
            channels = [_number(value[key]) for key in ("r", "g", "b")]
            scale = 255.0 if max(channels) > 1.0 else 1.0
            return tuple(channel / scale for channel in channels)  # type: ignore[return-value]
    if not isinstance(value, str):
        return None
    text = value.strip().lstrip("#")
    if len(text) == 8:
        text = text[:6]
    if len(text) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", text):
        return None
    return tuple(int(text[index : index + 2], 16) / 255.0 for index in (0, 2, 4))  # type: ignore[return-value]


def _flatten_numeric(value: Any) -> list[float] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return [_number(value)]
    if isinstance(value, (list, tuple)):
        flattened: list[float] = []
        for item in value:
            child = _flatten_numeric(item)
            if child is None:
                return None
            flattened.extend(child)
        return flattened
    return None


def _circular_error(left: float, right: float) -> float:
    return abs((left - right + 180.0) % 360.0 - 180.0)


def normalized_value_distance(name: str, gt: Any, pred: Any) -> float:
    """Return a dimensionless error where roughly one unit is noticeable."""
    gt_color = _hex_color(gt)
    pred_color = _hex_color(pred)
    if gt_color is not None or pred_color is not None:
        if gt_color is None or pred_color is None:
            return 10.0
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(gt_color, pred_color))) / 0.02
    if isinstance(gt, bool) or isinstance(pred, bool):
        return 0.0 if bool(gt) == bool(pred) else 10.0
    gt_values = _flatten_numeric(gt)
    pred_values = _flatten_numeric(pred)
    if gt_values is not None or pred_values is not None:
        if gt_values is None or pred_values is None or len(gt_values) != len(pred_values):
            return 10.0
        lowered = _normalized_text(name)
        if "rotation" in lowered or "direction" in lowered:
            return _circular_error(gt_values[0], pred_values[0]) / 3.0
        if "scale" in lowered and len(gt_values) == 1:
            gt_scale = max(abs(gt_values[0]), 1e-4)
            pred_scale = max(abs(pred_values[0]), 1e-4)
            return abs(math.log(pred_scale / gt_scale)) / 0.02
        vector_error = math.sqrt(sum((a - b) ** 2 for a, b in zip(gt_values, pred_values)))
        if any(token in lowered for token in ("position", "anchor", "point", "center")):
            return vector_error / 0.01
        if any(token in lowered for token in ("opacity", "crop", "completion", "percent", "amount")):
            return vector_error / 2.0
        gt_norm = math.sqrt(sum(value * value for value in gt_values))
        tolerance = max(0.02 * gt_norm, 0.01 if gt_norm <= 1.0 else 0.5)
        return vector_error / tolerance
    if isinstance(gt, str) or isinstance(pred, str):
        return 0.0 if _normalized_text(gt) == _normalized_text(pred) else 10.0
    return 0.0 if gt == pred else 10.0


def _keyframe_time(frame: dict[str, Any]) -> float:
    value = frame.get("time", frame.get("timeSeconds", 0.0))
    return _seconds(value)


def _keyframe_curve(frame: dict[str, Any]) -> dict[str, Any]:
    curve = frame.get("curve") or {}
    interpolation = curve.get("interpolation", frame.get("interpolation"))
    try:
        interpolation = int(interpolation_code(interpolation))
    except (TypeError, ValueError):
        pass
    return {"interpolation": interpolation}


def _curve_frames(prop: dict[str, Any]) -> list[dict[str, Any]]:
    frames = [frame for frame in prop.get("keyframes") or [] if isinstance(frame, dict)]
    return sorted(frames, key=_keyframe_time)


def _interpolate_value(left: Any, right: Any, ratio: float) -> Any:
    left_values = _flatten_numeric(left)
    right_values = _flatten_numeric(right)
    if left_values is not None and right_values is not None and len(left_values) == len(right_values):
        values = [a + (b - a) * ratio for a, b in zip(left_values, right_values)]
        if isinstance(left, (list, tuple)):
            return values
        return values[0]
    return left if ratio < 0.5 else right


def _curve_value(prop: dict[str, Any], u: float, clip_duration: float) -> Any:
    frames = _curve_frames(prop)
    if not frames:
        return prop.get("value")
    times = [_keyframe_time(frame) for frame in frames]
    minimum = times[0]
    maximum = times[-1]
    duration = max(clip_duration, maximum - minimum, EPSILON)
    target = minimum + max(0.0, min(1.0, u)) * duration
    if target <= times[0]:
        return frames[0].get("value")
    if target >= times[-1]:
        return frames[-1].get("value")
    for index in range(len(frames) - 1):
        left, right = frames[index], frames[index + 1]
        start, end = times[index], times[index + 1]
        if not start <= target <= end:
            continue
        ratio = (target - start) / max(end - start, EPSILON)
        interpolation = _keyframe_curve(left).get("interpolation")
        if interpolation == 4:
            ratio = 0.0
        elif interpolation == 5:
            ratio = ratio * ratio * (3.0 - 2.0 * ratio)
        return _interpolate_value(left.get("value"), right.get("value"), ratio)
    return frames[-1].get("value")


def curve_score(name: str, gt: dict[str, Any], pred: dict[str, Any], gt_duration: float, pred_duration: float) -> float:
    """Compare parameter functions by numerical integration over clip progress."""
    # Composite Simpson integration is deterministic and independent of the
    # number or placement of exported keyframes.  Keyframe count is never a
    # reward term.
    intervals = 64
    values = []
    for index in range(intervals + 1):
        u = index / intervals
        distance = normalized_value_distance(
            name,
            _curve_value(gt, u, gt_duration),
            _curve_value(pred, u, pred_duration),
        )
        coefficient = 1 if index in {0, intervals} else (4 if index % 2 else 2)
        values.append(coefficient * min(distance, 20.0))
    integrated = sum(values) / (3.0 * intervals)
    return math.exp(-integrated)


Affine = tuple[float, float, float, float, float, float]


def _affine_multiply(left: Affine, right: Affine) -> Affine:
    """Compose two 2D affines, returning ``left @ right``."""
    la, lb, lc, ld, ltx, lty = left
    ra, rb, rc, rd, rtx, rty = right
    return (
        la * ra + lc * rb,
        lb * ra + ld * rb,
        la * rc + lc * rd,
        lb * rc + ld * rd,
        la * rtx + lc * rty + ltx,
        lb * rtx + ld * rty + lty,
    )


def _translation(x: float, y: float) -> Affine:
    return (1.0, 0.0, 0.0, 1.0, x, y)


def _linear_affine(a: float, b: float, c: float, d: float) -> Affine:
    return (a, b, c, d, 0.0, 0.0)


def _point(value: Any, default: tuple[float, float]) -> tuple[float, float]:
    flattened = _flatten_numeric(value)
    if flattened is None or len(flattened) < 2:
        return default
    return flattened[0], flattened[1]


def _layout_curve_value(prop: dict[str, Any] | None, u: float, default: Any) -> Any:
    """Evaluate a keyframed layout property by semantic keyframe phase.

    Layout compares the shape of entry/hold/exit motion. Absolute keyframe
    times belong to timing, so corresponding keyframe intervals are aligned by
    ordinal instead of being sampled at their raw timestamps.
    """
    if prop is None:
        return default
    frames = _curve_frames(prop)
    if not frames:
        return prop.get("value", default)
    if len(frames) == 1:
        return frames[0].get("value", default)
    phase = max(0.0, min(1.0, u)) * (len(frames) - 1)
    index = min(int(math.floor(phase)), len(frames) - 2)
    ratio = phase - index
    interpolation = _keyframe_curve(frames[index]).get("interpolation")
    if interpolation == 4:
        ratio = 0.0
    elif interpolation == 5:
        ratio = ratio * ratio * (3.0 - 2.0 * ratio)
    return _interpolate_value(
        frames[index].get("value", default),
        frames[index + 1].get("value", default),
        ratio,
    )


def _component_kind(component: dict[str, Any]) -> str | None:
    name = _normalized_text(_component_name(component))
    if name == "ae.adbe motion" or name == "motion":
        return "motion"
    if name in {"ae.adbe geometry", "ae.adbe geometry2"}:
        return "geometry"
    if name in {"ae.adbe graphic group", "vector motion"}:
        return "group"
    if name in {"ae.adbe text", "text", "文本"}:
        return "text"
    if name in {"ae.adbe shape", "shape", "形状"}:
        return "shape"
    return None


def _is_crop_component(component: dict[str, Any]) -> bool:
    name = _normalized_text(_component_name(component))
    return name in {"ae.adbe aecrop", "crop", "裁剪"}


def _transform_properties(component: dict[str, Any]) -> list[dict[str, Any]]:
    kind = _component_kind(component)
    props = _properties(component)
    if kind not in {"text", "shape"}:
        return props
    for prop in props:
        children = prop.get("properties")
        if isinstance(children, list) and (
            prop.get("kind") == "group"
            or "transform" in _normalized_text(prop.get("display_name"))
            or "变换" in str(prop.get("display_name") or "")
        ):
            return [child for child in children if isinstance(child, dict)]
    return []


_TRANSFORM_INDEXES = {
    "motion": {
        "position": 0,
        "scale_y": 1,
        "scale_x": 2,
        "uniform": 3,
        "rotation": 4,
        "anchor": 5,
    },
    "group": {
        "position": 0,
        "scale_y": 1,
        "scale_x": 2,
        "uniform": 3,
        "rotation": 4,
        "anchor": 5,
    },
    "text": {
        "position": 2,
        "scale_y": 3,
        "scale_x": 4,
        "uniform": 5,
        "rotation": 6,
        "anchor": 8,
    },
    "shape": {
        "position": 2,
        "scale_y": 3,
        "scale_x": 4,
        "uniform": 5,
        "rotation": 6,
        "anchor": 8,
    },
    "geometry": {
        "anchor": 0,
        "position": 1,
        "uniform": 2,
        "scale_y": 3,
        "scale_x": 4,
        "skew": 5,
        "skew_axis": 6,
        "rotation": 7,
    },
}


_TRANSFORM_NAME_TOKENS = {
    "position": ("position", "位置"),
    "scale_y": ("scale height", "scale", "缩放高度", "缩放"),
    "scale_x": ("scale width", "horizontal scale", "缩放宽度", "水平缩放"),
    "uniform": ("uniform scale", "等比缩放"),
    "rotation": ("rotation", "旋转"),
    "anchor": ("anchor point", "anchor", "锚点"),
    "skew": ("skew", "倾斜"),
    "skew_axis": ("skew axis", "倾斜轴"),
}


def _transform_property(component: dict[str, Any], role: str) -> dict[str, Any] | None:
    kind = _component_kind(component)
    if kind is None:
        return None
    props = _transform_properties(component)
    expected_index = _TRANSFORM_INDEXES[kind].get(role)
    if expected_index is not None:
        for prop in props:
            try:
                if int(prop.get("index")) == expected_index:
                    return prop
            except (TypeError, ValueError):
                continue
    tokens = _TRANSFORM_NAME_TOKENS.get(role, ())
    for prop in props:
        name = _property_name(prop, 0)
        if any(token in name for token in tokens):
            # Avoid accepting Scale Width as the generic vertical Scale.
            if role == "scale_y" and any(
                token in name for token in ("width", "horizontal", "宽度", "水平")
            ):
                continue
            if role == "skew" and any(token in name for token in ("axis", "轴")):
                continue
            return prop
    return None


def _component_affine(
    component: dict[str, Any], u: float, width: float, height: float
) -> Affine:
    kind = _component_kind(component)
    if kind is None:
        return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    position = _point(
        _layout_curve_value(_transform_property(component, "position"), u, [0.5, 0.5]),
        (0.5, 0.5),
    )
    anchor = _point(
        _layout_curve_value(_transform_property(component, "anchor"), u, [0.5, 0.5]),
        (0.5, 0.5),
    )
    scale_y = _number(
        _layout_curve_value(_transform_property(component, "scale_y"), u, 100.0),
        100.0,
    ) / 100.0
    uniform_default = kind == "geometry"
    uniform = bool(
        _layout_curve_value(
            _transform_property(component, "uniform"), u, uniform_default
        )
    )
    scale_x = scale_y if uniform else _number(
        _layout_curve_value(_transform_property(component, "scale_x"), u, 100.0),
        100.0,
    ) / 100.0
    rotation = math.radians(
        _number(_layout_curve_value(_transform_property(component, "rotation"), u, 0.0))
    )
    skew = math.radians(
        _number(_layout_curve_value(_transform_property(component, "skew"), u, 0.0))
    )
    skew_axis = math.radians(
        _number(_layout_curve_value(_transform_property(component, "skew_axis"), u, 0.0))
    )

    cosine, sine = math.cos(rotation), math.sin(rotation)
    rotation_matrix = _linear_affine(cosine, sine, -sine, cosine)
    scale_matrix = _linear_affine(scale_x, 0.0, 0.0, scale_y)
    tangent = math.tan(skew)
    axis_cosine, axis_sine = math.cos(skew_axis), math.sin(skew_axis)
    axis_rotation = _linear_affine(axis_cosine, axis_sine, -axis_sine, axis_cosine)
    inverse_axis = _linear_affine(axis_cosine, -axis_sine, axis_sine, axis_cosine)
    skew_matrix = _affine_multiply(
        _affine_multiply(axis_rotation, _linear_affine(1.0, 0.0, tangent, 1.0)),
        inverse_axis,
    )
    linear = _affine_multiply(
        rotation_matrix, _affine_multiply(skew_matrix, scale_matrix)
    )
    return _affine_multiply(
        _translation(position[0] * width, position[1] * height),
        _affine_multiply(linear, _translation(-anchor[0] * width, -anchor[1] * height)),
    )


def _component_text(component: dict[str, Any]) -> str:
    for ordinal, prop in enumerate(_properties(component)):
        if "source text" not in _property_name(prop, ordinal) and "源文本" not in str(
            prop.get("display_name") or ""
        ):
            continue
        value = prop.get("value")
        if isinstance(value, dict):
            return str(value.get("text") or "")
        return str(value or "")
    return ""


def _layout_subjects(clip: ClipView) -> list[tuple[str, list[dict[str, Any]]]]:
    leaves = [
        component
        for component in clip.components
        if _component_kind(component) in {"text", "shape"}
        and (_component_kind(component) != "text" or bool(_component_text(component)))
    ]
    groups = [component for component in clip.components if _component_kind(component) == "group"]
    geometries = [
        component for component in clip.components if _component_kind(component) == "geometry"
    ]
    motions = [component for component in clip.components if _component_kind(component) == "motion"]
    outer = groups + geometries + motions
    if not leaves:
        return [("clip", outer)] if outer else []
    result = []
    for ordinal, leaf in enumerate(leaves):
        label = _component_text(leaf) if _component_kind(leaf) == "text" else f"shape:{ordinal}"
        result.append((label or f"layer:{ordinal}", [leaf] + outer))
    return result


def _composed_affine(components: Sequence[dict[str, Any]], u: float, clip: ClipView) -> Affine:
    result: Affine = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    for component in components:
        result = _affine_multiply(
            _component_affine(component, u, clip.frame_width, clip.frame_height),
            result,
        )
    return result


_CROP_SIDES = ("left", "top", "right", "bottom")
_CROP_NAME_TOKENS = {
    "left": ("crop left", "left", "左侧", "左边"),
    "top": ("crop top", "top", "顶部", "上边"),
    "right": ("crop right", "right", "右侧", "右边"),
    "bottom": ("crop bottom", "bottom", "底部", "下边"),
}


def _crop_property(component: dict[str, Any], side: str) -> dict[str, Any] | None:
    kind = _component_kind(component)
    if kind != "motion" and not _is_crop_component(component):
        return None
    expected_index = (7 if kind == "motion" else 0) + _CROP_SIDES.index(side)
    props = _properties(component)
    for prop in props:
        try:
            if int(prop.get("index")) == expected_index:
                return prop
        except (TypeError, ValueError):
            continue
    for ordinal, prop in enumerate(props):
        name = _property_name(prop, ordinal)
        if any(token in name for token in _CROP_NAME_TOKENS[side]):
            return prop
    return None


def _effective_crop_rect(clip: ClipView, u: float) -> tuple[float, float, float, float]:
    """Return the intersection of Motion crop and every Crop effect.

    Premiere Crop effects preserve the canvas and mask pixels. Stacking them,
    or combining them with Motion's crop controls, therefore intersects their
    visible edge ranges. Redundant zero-valued effects have no semantic cost.
    """
    edges = {side: 0.0 for side in _CROP_SIDES}
    for component in clip.components:
        if _component_kind(component) != "motion" and not _is_crop_component(component):
            continue
        for side in _CROP_SIDES:
            prop = _crop_property(component, side)
            value = _number(_layout_curve_value(prop, u, 0.0), 0.0)
            edges[side] = max(edges[side], max(0.0, min(99.0, value)) / 100.0)
    return (
        edges["left"],
        edges["top"],
        1.0 - edges["right"],
        1.0 - edges["bottom"],
    )


def _apply_affine(matrix: Affine, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, tx, ty = matrix
    return a * x + c * y + tx, b * x + d * y + ty


def _crop_layout_points(clip: ClipView, u: float) -> list[tuple[float, float]]:
    """Return the visible mask aperture in normalized canvas coordinates.

    Premiere Crop acts as a canvas-aligned visibility mask for these clips. The
    subject's Geometry/Motion transforms move content underneath the aperture;
    they must not move the aperture itself.
    """
    left, top, right, bottom = _effective_crop_rect(clip, u)
    return [
        (left, top),
        (right, top),
        (right, bottom),
        (left, bottom),
    ]


def _decompose_affine(matrix: Affine, width: float, height: float) -> dict[str, Any]:
    a, b, c, d, tx, ty = matrix
    scale_x = math.hypot(a, b)
    determinant = a * d - b * c
    if scale_x <= EPSILON:
        rotation = math.degrees(math.atan2(-c, d))
        scale_y = math.hypot(c, d)
        skew = 0.0
    else:
        rotation = math.degrees(math.atan2(b, a))
        scale_y = determinant / scale_x
        skew = math.degrees(math.atan2(a * c + b * d, scale_x * scale_x))
    return {
        "position": (tx / width, ty / height),
        "scale": (scale_x, scale_y),
        "rotation": rotation,
        "skew": skew,
    }


def _rms_p95(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"rms": 0.0, "p95": 0.0, "combined": 0.0}
    rms = math.sqrt(sum(value * value for value in values) / len(values))
    ordered = sorted(values)
    rank = 0.95 * (len(ordered) - 1)
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    p95 = ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)
    return {"rms": rms, "p95": p95, "combined": 0.7 * rms + 0.3 * p95}


def _parameter_score(error: float, tolerance: float) -> float:
    exponent = math.log(2.0) * (error / max(tolerance, EPSILON)) ** 2
    return math.exp(-min(exponent, 50.0))


def _subject_layout_score(
    gt_clip: ClipView,
    pred_clip: ClipView,
    gt_components: Sequence[dict[str, Any]],
    pred_components: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    errors = {name: [] for name in LAYOUT_PARAMETER_WEIGHTS}
    nonidentity = {name: False for name in LAYOUT_PARAMETER_WEIGHTS}
    for index in range(65):
        u = index / 64.0
        gt = _decompose_affine(
            _composed_affine(gt_components, u, gt_clip),
            gt_clip.frame_width,
            gt_clip.frame_height,
        )
        pred = _decompose_affine(
            _composed_affine(pred_components, u, pred_clip),
            pred_clip.frame_width,
            pred_clip.frame_height,
        )
        errors["position"].append(
            math.hypot(
                pred["position"][0] - gt["position"][0],
                pred["position"][1] - gt["position"][1],
            )
        )
        scale_error = 0.0
        for gt_scale, pred_scale in zip(gt["scale"], pred["scale"]):
            if gt_scale * pred_scale < 0.0:
                scale_error = max(scale_error, math.log(10.0))
            else:
                scale_error = max(
                    scale_error,
                    abs(math.log(max(abs(pred_scale), 1e-6) / max(abs(gt_scale), 1e-6))),
                )
        errors["scale"].append(scale_error)
        errors["rotation"].append(_circular_error(gt["rotation"], pred["rotation"]))
        errors["skew"].append(_circular_error(gt["skew"], pred["skew"]))
        gt_crop = _crop_layout_points(gt_clip, u)
        pred_crop = _crop_layout_points(pred_clip, u)
        errors["crop"].append(
            math.sqrt(
                sum(
                    (pred_point[0] - gt_point[0]) ** 2
                    + (pred_point[1] - gt_point[1]) ** 2
                    for gt_point, pred_point in zip(gt_crop, pred_crop)
                )
                / len(gt_crop)
            )
        )
        nonidentity["position"] |= any(
            math.hypot(*value["position"]) > 1e-7 for value in (gt, pred)
        )
        nonidentity["scale"] |= any(
            max(abs(value["scale"][0] - 1.0), abs(value["scale"][1] - 1.0)) > 1e-7
            for value in (gt, pred)
        )
        nonidentity["rotation"] |= any(abs(value["rotation"]) > 1e-7 for value in (gt, pred))
        nonidentity["skew"] |= any(abs(value["skew"]) > 1e-7 for value in (gt, pred))
        nonidentity["crop"] |= any(
            any(abs(actual - default) > 1e-7 for actual, default in zip(rect, (0, 0, 1, 1)))
            for rect in (_effective_crop_rect(gt_clip, u), _effective_crop_rect(pred_clip, u))
        )

    parameters = {}
    applicable = [name for name, value in nonidentity.items() if value]
    for name in LAYOUT_PARAMETER_WEIGHTS:
        aggregate = _rms_p95(errors[name])
        parameters[name] = aggregate | {
            "applicable": nonidentity[name],
            "halfScoreTolerance": LAYOUT_HALF_SCORE_TOLERANCES[name],
            "score": _parameter_score(
                aggregate["combined"], LAYOUT_HALF_SCORE_TOLERANCES[name]
            ),
        }
    if not applicable:
        score = 1.0
    else:
        mass = sum(LAYOUT_PARAMETER_WEIGHTS[name] for name in applicable)
        score = math.prod(
            parameters[name]["score"] ** (LAYOUT_PARAMETER_WEIGHTS[name] / mass)
            for name in applicable
        )
    return {
        "score": score,
        "aggregation": "weighted_geometric_mean_of_equivalent_transforms_and_visible_crop",
        "samples": 65,
        "curveAlignment": "keyframe_ordinal_phase",
        "parameters": parameters,
    }


def composed_layout_score(gt: ClipView, pred: ClipView) -> dict[str, Any]:
    gt_subjects = _layout_subjects(gt)
    pred_subjects = _layout_subjects(pred)
    applicable = bool(gt_subjects or pred_subjects)
    if not applicable:
        return {
            "applicable": False,
            "score": 1.0,
            "subjectSetScore": 1.0,
            "matchedSubjects": 0,
            "missingSubjects": 0,
            "extraSubjects": 0,
            "subjects": [],
        }
    matched_count = min(len(gt_subjects), len(pred_subjects))
    subject_details = []
    for index in range(matched_count):
        gt_label, gt_components = gt_subjects[index]
        pred_label, pred_components = pred_subjects[index]
        details = _subject_layout_score(gt, pred, gt_components, pred_components)
        subject_details.append(
            {"gtLabel": gt_label, "predLabel": pred_label} | details
        )
    denominator = len(gt_subjects) + len(pred_subjects)
    subject_set_score = 2.0 * matched_count / denominator if denominator else 1.0
    value_score = (
        sum(details["score"] for details in subject_details) / matched_count
        if matched_count
        else 0.0
    )
    return {
        "applicable": True,
        "score": subject_set_score * value_score,
        "subjectSetScore": subject_set_score,
        "matchedSubjects": matched_count,
        "missingSubjects": len(gt_subjects) - matched_count,
        "extraSubjects": len(pred_subjects) - matched_count,
        "subjects": subject_details,
    }


def _match_named_items(
    gt_items: Sequence[dict[str, Any]],
    pred_items: Sequence[dict[str, Any]],
    name_fn,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], int, int]:
    pred_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in pred_items:
        pred_by_name[name_fn(item)].append(item)
    matched = []
    missing = 0
    for item in gt_items:
        name = name_fn(item)
        candidates = pred_by_name.get(name) or []
        if candidates:
            matched.append((item, candidates.pop(0)))
        else:
            missing += 1
    extra = sum(len(items) for items in pred_by_name.values())
    return matched, missing, extra


def _effect_property_category(
    component: dict[str, Any], prop: dict[str, Any], ordinal: int
) -> str | None:
    component_name = _normalized_text(_component_name(component))
    try:
        property_index = int(prop.get("index", ordinal))
    except (TypeError, ValueError):
        property_index = ordinal
    kind = _component_kind(component)
    if _is_crop_component(component):
        # Crop is compared after cross-layer visible-region composition by the
        # layout scorer, including Motion's built-in crop controls.
        return None
    if kind in {"text", "shape", "group"}:
        # Text/shape content is scored separately and its nested transform is
        # consumed by the composed layout scorer.
        return None
    if kind == "motion" and property_index in set(range(11)):
        return None
    if kind == "geometry" and property_index in {0, 1, 2, 3, 4, 5, 6, 7}:
        return None
    if kind == "geometry" and property_index == 8:
        return "opacity"
    # AE.ADBE Opacity index 0 is opacity and index 1 is the visible blend mode.
    # Premiere also exports a fixed internal index-2 property with the same
    # localized display name; it is not controlled by the tool or renderer and
    # therefore must not receive reward weight.
    if "opacity" in component_name:
        return "opacity" if property_index in {0, 1} else None
    return "other_effect"


def _categorized_properties(component: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    categorized = {name: [] for name in EFFECT_CATEGORIES}
    for ordinal, prop in enumerate(_properties(component)):
        # The first Track Matte property is a display-track reference. Its
        # resolved target->source edge belongs to relation, not other_effect.
        if ordinal == 0 and "matte" in _normalized_text(_component_name(component)):
            continue
        category = _effect_property_category(component, prop, ordinal)
        if category is not None:
            categorized[category].append(prop)
    return categorized


def _clip_effect_categories(clip: ClipView) -> set[str]:
    result: set[str] = set()
    if _layout_subjects(clip):
        result.add("layout")
    for component in clip.components:
        categorized = _categorized_properties(component)
        result.update(name for name, props in categorized.items() if props)
    return result


def _effect_category_score(
    gt_components: Sequence[dict[str, Any]],
    pred_components: Sequence[dict[str, Any]],
    category: str,
    gt_duration: float,
    pred_duration: float,
) -> dict[str, Any]:
    gt_relevant = [
        component
        for component in gt_components
        if _categorized_properties(component)[category]
    ]
    pred_relevant = [
        component
        for component in pred_components
        if _categorized_properties(component)[category]
    ]
    matched_components, missing_components, extra_components = _match_named_items(
        gt_relevant,
        pred_relevant,
        lambda item: _normalized_text(_component_name(item)),
    )
    component_denominator = len(gt_relevant) + len(pred_relevant)
    if component_denominator == 0:
        return {
            "applicable": False,
            "score": 1.0,
            "componentSetScore": 1.0,
            "valueScore": 1.0,
            "matchedComponents": 0,
            "missingComponents": 0,
            "extraComponents": 0,
            "properties": [],
        }

    component_set_score = 2.0 * len(matched_components) / component_denominator
    property_scores: list[tuple[float, float]] = []
    property_details = []
    for gt_component, pred_component in matched_components:
        gt_props = _categorized_properties(gt_component)[category]
        pred_props = _categorized_properties(pred_component)[category]
        matched_props, missing_props, extra_props = _match_named_items(
            gt_props,
            pred_props,
            lambda item: _property_key(item, int(item.get("index", 0) or 0)),
        )
        scores = []
        for gt_prop, pred_prop in matched_props:
            name = _property_name(gt_prop, int(gt_prop.get("index", 0) or 0))
            if _curve_frames(gt_prop) or _curve_frames(pred_prop):
                score = curve_score(
                    name, gt_prop, pred_prop, gt_duration, pred_duration
                )
                kind = "curve"
            else:
                score = math.exp(
                    -min(
                        normalized_value_distance(
                            name, gt_prop.get("value"), pred_prop.get("value")
                        ),
                        20.0,
                    )
                )
                kind = "static"
            scores.append(score)
            property_details.append(
                {
                    "component": _component_name(gt_component),
                    "property": name,
                    "kind": kind,
                    "score": score,
                }
            )
        denominator = len(gt_props) + len(pred_props)
        property_match_score = (
            1.0 if denominator == 0 else 2.0 * len(matched_props) / denominator
        )
        value_score = (
            sum(scores) / len(scores)
            if scores
            else (1.0 if denominator == 0 else 0.0)
        )
        component_score = property_match_score * value_score
        property_scores.append((max(1.0, float(len(gt_props))), component_score))
        property_details.append(
            {
                "component": _component_name(gt_component),
                "propertyMatchScore": property_match_score,
                "missingProperties": missing_props,
                "extraProperties": extra_props,
                "score": component_score,
            }
        )
    value_score = _weighted_mean(property_scores, default=0.0)
    return {
        "applicable": True,
        "score": component_set_score * value_score,
        "componentSetScore": component_set_score,
        "valueScore": value_score,
        "matchedComponents": len(matched_components),
        "missingComponents": missing_components,
        "extraComponents": extra_components,
        "properties": property_details,
    }


def _legacy_layout_properties(component: dict[str, Any]) -> list[dict[str, Any]]:
    if _component_kind(component) != "motion":
        return []
    result = []
    for ordinal, prop in enumerate(_properties(component)):
        try:
            index = int(prop.get("index", ordinal))
        except (TypeError, ValueError):
            index = ordinal
        name = _property_name(prop, ordinal)
        if index in {0, 1, 2, 4} or any(
            token in name
            for token in ("position", "scale", "rotation", "位置", "缩放", "旋转")
        ):
            result.append(prop)
    return result


def legacy_motion_layout_score(gt: ClipView, pred: ClipView) -> dict[str, Any]:
    """Retain the v4 Motion-only layout score for metric migration audits."""
    gt_components = [component for component in gt.components if _legacy_layout_properties(component)]
    pred_components = [
        component for component in pred.components if _legacy_layout_properties(component)
    ]
    matched, missing, extra = _match_named_items(
        gt_components,
        pred_components,
        lambda item: _normalized_text(_component_name(item)),
    )
    denominator = len(gt_components) + len(pred_components)
    if denominator == 0:
        return {"applicable": False, "score": 1.0}
    component_set_score = 2.0 * len(matched) / denominator
    component_scores = []
    for gt_component, pred_component in matched:
        gt_props = _legacy_layout_properties(gt_component)
        pred_props = _legacy_layout_properties(pred_component)
        matched_props, _missing_props, _extra_props = _match_named_items(
            gt_props,
            pred_props,
            lambda item: _property_key(item, int(item.get("index", 0) or 0)),
        )
        scores = []
        for gt_prop, pred_prop in matched_props:
            name = _property_name(gt_prop, int(gt_prop.get("index", 0) or 0))
            if _curve_frames(gt_prop) or _curve_frames(pred_prop):
                score = curve_score(name, gt_prop, pred_prop, gt.duration, pred.duration)
            else:
                score = math.exp(
                    -min(
                        normalized_value_distance(
                            name, gt_prop.get("value"), pred_prop.get("value")
                        ),
                        20.0,
                    )
                )
            scores.append(score)
        prop_denominator = len(gt_props) + len(pred_props)
        prop_set_score = (
            2.0 * len(matched_props) / prop_denominator if prop_denominator else 1.0
        )
        component_scores.append(
            prop_set_score * (sum(scores) / len(scores) if scores else 0.0)
        )
    value_score = sum(component_scores) / len(component_scores) if component_scores else 0.0
    return {
        "applicable": True,
        "score": component_set_score * value_score,
        "componentSetScore": component_set_score,
        "matchedComponents": len(matched),
        "missingComponents": missing,
        "extraComponents": extra,
    }


def _has_legacy_layout(clip: ClipView) -> bool:
    return any(_legacy_layout_properties(component) for component in clip.components)


def effect_score(gt: ClipView, pred: ClipView) -> dict[str, Any]:
    categories = {
        name: (
            composed_layout_score(gt, pred)
            if name == "layout"
            else _effect_category_score(
                gt.components, pred.components, name, gt.duration, pred.duration
            )
        )
        for name in EFFECT_CATEGORIES
    }
    applicable = [details["score"] for details in categories.values() if details["applicable"]]
    if not applicable:
        score = 1.0
    elif any(value <= 0.0 for value in applicable):
        score = 0.0
    else:
        score = math.prod(applicable) ** (1.0 / len(applicable))
    return {
        "score": score,
        "aggregation": "equal_geometric_mean_of_applicable_categories",
        "categories": categories,
        "layoutLegacy": legacy_motion_layout_score(gt, pred),
    }


def _sequence_effect_category_score(
    gt_clips: Sequence[ClipView],
    pred_clips: Sequence[ClipView],
    matches: Sequence[tuple[int, int, float]],
    effect_details: dict[tuple[int, int], dict[str, Any]],
    category: str,
) -> dict[str, Any]:
    gt_indices = {
        index
        for index, clip in enumerate(gt_clips)
        if category in _clip_effect_categories(clip)
    }
    pred_indices = {
        index
        for index, clip in enumerate(pred_clips)
        if category in _clip_effect_categories(clip)
    }
    gt_mass = sum(gt_clips[index].weight for index in gt_indices)
    pred_mass = sum(pred_clips[index].weight for index in pred_indices)
    denominator = gt_mass + pred_mass
    if denominator <= EPSILON:
        return {
            "applicable": False,
            "score": 1.0,
            "gtClips": 0,
            "predClips": 0,
            "matchedClips": 0,
        }

    numerator = 0.0
    matched_count = 0
    for gt_index, pred_index, _identity in matches:
        if gt_index not in gt_indices and pred_index not in pred_indices:
            continue
        details = effect_details[(gt_index, pred_index)]["categories"][category]
        matched_mass = min(gt_clips[gt_index].weight, pred_clips[pred_index].weight)
        numerator += 2.0 * matched_mass * float(details["score"])
        matched_count += 1
    return {
        "applicable": True,
        "score": max(0.0, min(1.0, numerator / denominator)),
        "gtClips": len(gt_indices),
        "predClips": len(pred_indices),
        "matchedClips": matched_count,
    }


def _sequence_legacy_layout_score(
    gt_clips: Sequence[ClipView],
    pred_clips: Sequence[ClipView],
    matches: Sequence[tuple[int, int, float]],
    effect_details: dict[tuple[int, int], dict[str, Any]],
) -> dict[str, Any]:
    gt_indices = {
        index
        for index, clip in enumerate(gt_clips)
        if _has_legacy_layout(clip)
    }
    pred_indices = {
        index
        for index, clip in enumerate(pred_clips)
        if _has_legacy_layout(clip)
    }
    denominator = sum(gt_clips[index].weight for index in gt_indices) + sum(
        pred_clips[index].weight for index in pred_indices
    )
    if denominator <= EPSILON:
        return {"applicable": False, "score": 1.0}
    numerator = 0.0
    matched_count = 0
    for gt_index, pred_index, _identity in matches:
        if gt_index not in gt_indices and pred_index not in pred_indices:
            continue
        mass = min(gt_clips[gt_index].weight, pred_clips[pred_index].weight)
        numerator += 2.0 * mass * float(
            effect_details[(gt_index, pred_index)]["layoutLegacy"]["score"]
        )
        matched_count += 1
    return {
        "applicable": True,
        "score": max(0.0, min(1.0, numerator / denominator)),
        "matchedClips": matched_count,
        "note": "v4 Motion-only layout; audit only, excluded from reward",
    }


def text_score(gt: ClipView, pred: ClipView) -> float | None:
    if not gt.text and not pred.text:
        return None
    content = SequenceMatcher(None, _normalized_text(gt.text), _normalized_text(pred.text)).ratio()
    if not gt.text_style and not pred.text_style:
        return content
    keys = sorted(set(gt.text_style) | set(pred.text_style))
    style = _weighted_mean(
        (1.0, math.exp(-min(normalized_value_distance(key, gt.text_style.get(key), pred.text_style.get(key)), 20.0)))
        for key in keys
    )
    return 0.7 * content + 0.3 * style


def _overlap(left: ClipView, right: ClipView) -> bool:
    return min(left.end, right.end) - max(left.start, right.start) > 1e-6


def _matte_edges(clips: Sequence[ClipView]) -> set[tuple[int, int]]:
    """Resolve Premiere's one-based matte display track into clip edges."""
    edges: set[tuple[int, int]] = set()
    for target_index, target in enumerate(clips):
        if target.track_type != "video":
            continue
        for component in target.components:
            if "matte" not in _normalized_text(_component_name(component)):
                continue
            props = _properties(component)
            if not props:
                continue
            display_track = int(round(_number(props[0].get("value"), 0.0)))
            if display_track <= 0:
                continue
            source_track = display_track - 1
            candidates = [
                (index, clip)
                for index, clip in enumerate(clips)
                if clip.track_type == "video"
                and clip.track_index == source_track
                and _overlap(target, clip)
            ]
            if candidates:
                # Multiple clips on one matte track are disambiguated by the
                # largest temporal overlap with the target.
                source_index, _source = max(
                    candidates,
                    key=lambda item: interval_iou(
                        (target.start, target.end),
                        (item[1].start, item[1].end),
                    ),
                )
                edges.add((target_index, source_index))
    return edges


def relation_score(
    gt_clips: Sequence[ClipView],
    pred_clips: Sequence[ClipView],
    matches: Sequence[tuple[int, int, float]],
) -> dict[str, Any]:
    pred_for_gt = {gt_index: pred_index for gt_index, pred_index, _identity in matches}
    checks = []
    for left_index in range(len(gt_clips)):
        for right_index in range(left_index + 1, len(gt_clips)):
            left, right = gt_clips[left_index], gt_clips[right_index]
            if left.track_type != right.track_type or not _overlap(left, right):
                continue
            if left.track_index == right.track_index:
                continue
            if left_index not in pred_for_gt or right_index not in pred_for_gt:
                checks.append(0.0)
                continue
            pred_left = pred_clips[pred_for_gt[left_index]]
            pred_right = pred_clips[pred_for_gt[right_index]]
            gt_order = left.track_index > right.track_index
            pred_order = pred_left.track_index > pred_right.track_index
            checks.append(1.0 if gt_order == pred_order and pred_left.track_index != pred_right.track_index else 0.0)
    gt_edges = _matte_edges(gt_clips)
    pred_edges = _matte_edges(pred_clips)
    matte_checks = []
    for gt_target, gt_source in gt_edges:
        pred_target = pred_for_gt.get(gt_target)
        pred_source = pred_for_gt.get(gt_source)
        if pred_target is None or pred_source is None:
            matte_checks.append(0.0)
        else:
            matte_checks.append(1.0 if (pred_target, pred_source) in pred_edges else 0.0)
    total_checks = checks + matte_checks
    return {
        "score": sum(total_checks) / len(total_checks) if total_checks else 1.0,
        "overlapOrderChecks": len(checks),
        "correctOverlapOrders": int(sum(checks)),
        "matteEdgeChecks": len(matte_checks),
        "correctMatteEdges": int(sum(matte_checks)),
    }


def score_core_sequence_states(
    predicted_state: dict[str, Any],
    gt_state: dict[str, Any],
    sequence: str,
    *,
    fps: float = 30.0,
) -> dict[str, Any]:
    pred_sequence = find_sequence(predicted_state, sequence)
    gt_sequence = find_sequence(gt_state, sequence)
    pred_clips = sequence_clips(pred_sequence)
    gt_clips = sequence_clips(gt_sequence)
    matches = match_clips(gt_clips, pred_clips)

    times = []
    effect_details: dict[tuple[int, int], dict[str, Any]] = {}
    match_details = []
    for gt_index, pred_index, identity in matches:
        gt_clip = gt_clips[gt_index]
        pred_clip = pred_clips[pred_index]
        timing = time_score(gt_clip, pred_clip, fps)
        effect = effect_score(gt_clip, pred_clip)
        text = text_score(gt_clip, pred_clip)
        times.append((gt_index, pred_index, timing["score"]))
        effect_details[(gt_index, pred_index)] = effect
        match_details.append(
            {
                "gt": _clip_detail(gt_clip),
                "pred": _clip_detail(pred_clip),
                "identityScore": identity,
                "time": timing,
                "effect": effect,
                "textScore": text,
            }
        )

    relation = relation_score(gt_clips, pred_clips, matches)
    effect_categories = {
        name: _sequence_effect_category_score(
            gt_clips, pred_clips, matches, effect_details, name
        )
        for name in EFFECT_CATEGORIES
    }
    layout_legacy = _sequence_legacy_layout_score(
        gt_clips, pred_clips, matches, effect_details
    )
    applicable_effect_scores = [
        float(details["score"])
        for details in effect_categories.values()
        if details["applicable"]
    ]
    if not applicable_effect_scores:
        aggregate_effect = 1.0
    elif any(value <= 0.0 for value in applicable_effect_scores):
        aggregate_effect = 0.0
    else:
        aggregate_effect = math.prod(applicable_effect_scores) ** (
            1.0 / len(applicable_effect_scores)
        )
    scores: dict[str, float] = {
        "time": _matched_clip_mean(gt_clips, pred_clips, times),
        "relation": relation["score"],
        "effect": aggregate_effect,
    }
    scores.update(
        {
            name: float(details["score"])
            for name, details in effect_categories.items()
            if details["applicable"]
        }
    )
    # Keep the existing process potential independent of terminal aggregation.
    applicable_process_effects = [
        scores[name] for name in EFFECT_CATEGORIES if name in scores
    ]
    process_effect = (
        sum(applicable_process_effects) / len(applicable_process_effects)
        if applicable_process_effects
        else 1.0
    )
    process_potential = (
        scores["time"] + scores["relation"] + process_effect
    ) / 3.0
    weights = dict(REWARD_WEIGHTS)
    reward = weighted_state_reward(scores)
    matched_gt = {gt_index for gt_index, _pred_index, _identity in matches}
    matched_pred = {pred_index for _gt_index, pred_index, _identity in matches}
    return {
        "rewardVersion": REWARD_VERSION,
        "sequence": sequence,
        "reward": reward,
        "scores": scores,
        "weights": weights,
        "aggregation": "weighted_arithmetic_mean_of_applicable_categories",
        "processPotential": {
            "version": PROCESS_REWARD_VERSION,
            "value": max(0.0, min(1.0, process_potential)),
            "aggregation": "equal_arithmetic_mean",
            "components": {
                "time": scores["time"],
                "relation": scores["relation"],
                "effect": process_effect,
            },
            "effectAggregation": "equal_arithmetic_mean_of_applicable_categories",
        },
        "effectBreakdown": {
            "aggregation": "equal_geometric_mean_of_applicable_categories",
            "categories": effect_categories,
            "layoutLegacy": layout_legacy,
        },
        "counts": {
            "gtClips": len(gt_clips),
            "predClips": len(pred_clips),
            "matchedClips": len(matches),
            "missingClips": len(gt_clips) - len(matches),
            "extraClips": len(pred_clips) - len(matches),
        },
        "relation": relation,
        "matches": match_details,
        "missing": [_clip_detail(clip) for index, clip in enumerate(gt_clips) if index not in matched_gt],
        "extra": [_clip_detail(clip) for index, clip in enumerate(pred_clips) if index not in matched_pred],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-state", type=Path, required=True)
    parser.add_argument("--gt-state", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = score_core_sequence_states(
        json.loads(args.pred_state.read_text(encoding="utf-8")),
        json.loads(args.gt_state.read_text(encoding="utf-8")),
        args.sequence,
        fps=args.fps,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

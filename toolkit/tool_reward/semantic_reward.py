from __future__ import annotations

import json
import math
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from .compact_codec import expand_compact_model_payload


DEFAULT_CONFIG_PATH = Path(__file__).with_name("reward_config.json")
CREATE_TOOLS = {"create_clip_from_project_item", "create_graphic_clip", "insert_graphic_clip"}
STRUCTURAL_ALIAS_KEYS = {"clipAlias", "componentAlias", "transitionAlias", "linkedAudioClipAlias"}
MOTION_KEYS = {
    "position",
    "scale",
    "scaleWidth",
    "uniformScale",
    "rotation",
    "anchorPoint",
    "antiFlicker",
    "cropLeft",
    "cropTop",
    "cropRight",
    "cropBottom",
    "keyframesByProperty",
}


def load_reward_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    return json.loads(config_path.read_text(encoding="utf-8"))


def parse_json_fragment(text: str) -> tuple[Any | None, str | None]:
    stripped = text.strip()
    if not stripped:
        return None, "empty_prediction"
    # Qwen3.5 emits reasoning inside <think>...</think>.  Arrays such as
    # positions in that prose must not be mistaken for the final ToolCalls
    # envelope, so parse the answer portion first when the closing tag exists.
    if "</think>" in stripped:
        stripped = stripped.rsplit("</think>", 1)[1].strip()
    decoder = json.JSONDecoder(strict=False)
    last_error = "no_json_object_found"
    starts = sorted({start for char in ("{", "[") if (start := stripped.find(char)) >= 0})
    for start in starts:
        try:
            value, _ = decoder.raw_decode(stripped[start:])
            return value, None
        except json.JSONDecodeError as error:
            last_error = f"{type(error).__name__}: {error}"
    return None, last_error


def normalize_tool_calls(payload_or_text: Any) -> tuple[list[dict[str, Any]] | None, str | None]:
    if isinstance(payload_or_text, str):
        payload, error = parse_json_fragment(payload_or_text)
        if error is not None:
            return None, error
    else:
        payload = deepcopy(payload_or_text)
    try:
        payload = expand_compact_model_payload(payload)
    except (TypeError, ValueError) as error:
        return None, f"compact_v1_decode_error: {type(error).__name__}: {error}"

    if isinstance(payload, dict) and isinstance(payload.get("ToolCalls"), list):
        calls = payload["ToolCalls"]
    elif isinstance(payload, dict) and isinstance(payload.get("gtToolCalls"), list):
        calls = payload["gtToolCalls"]
    elif isinstance(payload, dict) and isinstance(payload.get("toolCalls"), list):
        calls = payload["toolCalls"]
    elif isinstance(payload, dict) and isinstance(payload.get("tool_calls"), list):
        calls = payload["tool_calls"]
    elif isinstance(payload, list):
        calls = payload
    else:
        return None, "missing_tool_call_list"

    normalized: list[dict[str, Any]] = []
    for index, call in enumerate(calls):
        if not isinstance(call, dict):
            return None, f"tool_call_{index}_is_not_object"
        tool = call.get("tool", call.get("name"))
        args = call.get("args", call.get("parameters", {}))
        if not isinstance(tool, str) or not tool:
            return None, f"tool_call_{index}_has_no_tool_name"
        if not isinstance(args, dict):
            return None, f"tool_call_{index}_args_is_not_object"
        normalized.append({"tool": tool, "args": args})
    return normalized, None


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _number(value: Any) -> float | None:
    if _is_number(value):
        return float(value)
    if isinstance(value, str):
        try:
            parsed = float(value)
        except ValueError:
            return None
        return parsed if math.isfinite(parsed) else None
    return None


def numeric_similarity(left: Any, right: Any, tolerance: float) -> float:
    left_number = _number(left)
    right_number = _number(right)
    if left_number is None or right_number is None:
        return 0.0
    if left_number == right_number:
        return 1.0
    return math.exp(-abs(left_number - right_number) / max(float(tolerance), 1e-12))


def point_similarity(left: Any, right: Any, tolerance: float) -> float:
    if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right) or not left:
        return 0.0
    left_values = [_number(item) for item in left]
    right_values = [_number(item) for item in right]
    if any(item is None for item in left_values + right_values):
        return 0.0
    distance = math.sqrt(
        sum((float(a) - float(b)) ** 2 for a, b in zip(left_values, right_values))
    )
    return 1.0 if distance == 0 else math.exp(-distance / max(float(tolerance), 1e-12))


def interval_iou(left: tuple[float, float] | None, right: tuple[float, float] | None) -> float | None:
    if left is None and right is None:
        return None
    if left is None or right is None:
        return 0.0
    left_start, left_end = left
    right_start, right_end = right
    if left_end < left_start or right_end < right_start:
        return 0.0
    intersection = max(0.0, min(left_end, right_end) - max(left_start, right_start))
    union = max(left_end, right_end) - min(left_start, right_start)
    if union == 0:
        return 1.0 if left == right else 0.0
    return intersection / union


def _source_interval(args: dict[str, Any]) -> tuple[float, float] | None:
    source_in = _number(args.get("sourceInSeconds"))
    source_out = _number(args.get("sourceOutSeconds"))
    if source_in is None or source_out is None:
        return None
    return source_in, source_out


def _timeline_interval(args: dict[str, Any]) -> tuple[float, float] | None:
    start = _number(args.get("startTimeSeconds"))
    if start is None:
        return None
    duration = _number(args.get("durationSeconds"))
    if duration is None:
        source = _source_interval(args)
        if source is None:
            return None
        duration = source[1] - source[0]
    return start, start + duration


def _audio_signature(args: dict[str, Any]) -> tuple[Any, ...] | None:
    keys = (
        "audioTrackIndex",
        "linkedInsertMode",
        "linkedAudioTrackIndex",
        "suppressLinkedAudio",
    )
    if not any(key in args for key in keys):
        return None
    return tuple(args.get(key) for key in keys)


def _exact_optional(left: Any, right: Any) -> float | None:
    if left is None and right is None:
        return None
    return 1.0 if left == right else 0.0


def _weighted_mean(values: dict[str, float | None], weights: dict[str, float]) -> float:
    applicable = [(weights[key], value) for key, value in values.items() if value is not None and key in weights]
    total_weight = sum(weight for weight, _ in applicable)
    if total_weight <= 0:
        return 1.0
    return sum(weight * float(value) for weight, value in applicable) / total_weight


def create_clip_score(
    gt_call: dict[str, Any],
    pred_call: dict[str, Any],
    config: dict[str, Any],
) -> tuple[float, dict[str, float | None]]:
    if gt_call["tool"] != pred_call["tool"]:
        return 0.0, {}
    gt = gt_call["args"]
    pred = pred_call["args"]
    track_type = _exact_optional(gt.get("trackType"), pred.get("trackType"))
    gt_track_index = _number(gt.get("trackIndex"))
    pred_track_index = _number(pred.get("trackIndex"))
    if gt_track_index is None and pred_track_index is None:
        track_index = None
    elif gt_track_index is None or pred_track_index is None:
        track_index = 0.0
    else:
        track_index = 0.5 ** abs(gt_track_index - pred_track_index)
    timeline = interval_iou(_timeline_interval(gt), _timeline_interval(pred))
    source = interval_iou(_source_interval(gt), _source_interval(pred))
    gt_audio = _audio_signature(gt)
    pred_audio = _audio_signature(pred)
    audio = None if gt_audio is None and pred_audio is None else float(gt_audio == pred_audio)

    fields: dict[str, float | None] = {
        "trackType": track_type,
        "trackIndex": track_index,
        "projectItemAlias": _exact_optional(gt.get("projectItemAlias"), pred.get("projectItemAlias")),
        "sequenceAlias": _exact_optional(gt.get("sequenceAlias"), pred.get("sequenceAlias")),
        "timelineInterval": timeline,
        "sourceInterval": source,
        "audioLinking": audio,
    }
    create_config = config["createClip"]
    score = _weighted_mean(fields, create_config["fields"])
    caps = create_config["caps"]
    if gt.get("trackType") is not None and pred.get("trackType") is None:
        score = min(score, float(caps["missingTrackType"]))
    elif gt.get("trackType") != pred.get("trackType"):
        score = min(score, float(caps["wrongTrackType"]))
    if gt.get("projectItemAlias") is not None and gt.get("projectItemAlias") != pred.get("projectItemAlias"):
        score = min(score, float(caps["wrongProjectItemAlias"]))
    if gt.get("sequenceAlias") is not None and gt.get("sequenceAlias") != pred.get("sequenceAlias"):
        score = min(score, float(caps["wrongSequenceAlias"]))
    return score, fields


def _generic_tolerance(key: str, config: dict[str, Any]) -> float:
    tolerances = config["numericTolerances"]
    if key in tolerances:
        return float(tolerances[key])
    lowered = key.lower()
    if "position" in lowered or "anchor" in lowered:
        return float(tolerances["position"])
    if "scale" in lowered:
        return float(tolerances["scale"])
    if "rotation" in lowered:
        return float(tolerances["rotation"])
    if "opacity" in lowered:
        return float(tolerances["opacity"])
    return float(tolerances["generic"])


def generic_value_similarity(left: Any, right: Any, config: dict[str, Any], key: str = "generic") -> float:
    if type(left) is bool or type(right) is bool:
        return float(type(left) is bool and type(right) is bool and left == right)
    if _is_number(left) or _is_number(right):
        return numeric_similarity(left, right, _generic_tolerance(key, config))
    if isinstance(left, str) or isinstance(right, str) or left is None or right is None:
        return float(left == right)
    if isinstance(left, list) and isinstance(right, list):
        if not left and not right:
            return 1.0
        shared = min(len(left), len(right))
        mass = sum(generic_value_similarity(left[i], right[i], config, key) for i in range(shared))
        return 2.0 * mass / (len(left) + len(right)) if left or right else 1.0
    if isinstance(left, dict) and isinstance(right, dict):
        left_keys = set(left)
        right_keys = set(right)
        if not left_keys and not right_keys:
            return 1.0
        mass = sum(
            generic_value_similarity(left[field], right[field], config, field)
            for field in left_keys & right_keys
        )
        return 2.0 * mass / (len(left_keys) + len(right_keys))
    return float(left == right)


def _keyframe_sequence_score(gt_rows: Any, pred_rows: Any, config: dict[str, Any]) -> float:
    if not isinstance(gt_rows, list) or not isinstance(pred_rows, list):
        return 0.0
    if not gt_rows and not pred_rows:
        return 1.0
    gt_valid = [row for row in gt_rows if isinstance(row, dict) and _number(row.get("timeSeconds")) is not None]
    pred_valid = [row for row in pred_rows if isinstance(row, dict) and _number(row.get("timeSeconds")) is not None]
    if len(gt_valid) != len(gt_rows) or len(pred_valid) != len(pred_rows):
        return 0.0

    candidates: list[tuple[float, int, int]] = []
    time_tolerance = float(config["numericTolerances"]["keyframeTimeSeconds"])
    for gt_index, gt_row in enumerate(gt_valid):
        for pred_index, pred_row in enumerate(pred_valid):
            time_score = numeric_similarity(gt_row["timeSeconds"], pred_row["timeSeconds"], time_tolerance)
            candidates.append((time_score, gt_index, pred_index))
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for time_score, gt_index, pred_index in sorted(candidates, reverse=True):
        if gt_index in matched_gt or pred_index in matched_pred:
            continue
        matched_gt.add(gt_index)
        matched_pred.add(pred_index)
        pairs.append((gt_index, pred_index, time_score))

    count_score = 2.0 * len(pairs) / (len(gt_valid) + len(pred_valid)) if gt_valid or pred_valid else 1.0
    if not pairs:
        return 0.2 * count_score
    time_score = sum(pair[2] for pair in pairs) / len(pairs)
    value_score = sum(
        generic_value_similarity(gt_valid[i].get("value"), pred_valid[j].get("value"), config, "keyframeValue")
        for i, j, _ in pairs
    ) / len(pairs)
    metadata_score = sum(
        generic_value_similarity(
            {key: value for key, value in gt_valid[i].items() if key not in {"timeSeconds", "value"}},
            {key: value for key, value in pred_valid[j].items() if key not in {"timeSeconds", "value"}},
            config,
            "keyframeMetadata",
        )
        for i, j, _ in pairs
    ) / len(pairs)
    return 0.2 * count_score + 0.25 * time_score + 0.35 * value_score + 0.2 * metadata_score


def keyframes_by_property_score(gt: Any, pred: Any, config: dict[str, Any]) -> float:
    if not isinstance(gt, dict) or not isinstance(pred, dict):
        return 0.0
    gt_keys = set(gt)
    pred_keys = set(pred)
    if not gt_keys and not pred_keys:
        return 1.0
    mass = sum(_keyframe_sequence_score(gt[key], pred[key], config) for key in gt_keys & pred_keys)
    return 2.0 * mass / (len(gt_keys) + len(pred_keys))


def _mapped_alias_matches(gt_alias: Any, pred_alias: Any, alias_map: dict[str, str]) -> bool:
    if gt_alias is None and pred_alias is None:
        return True
    if not isinstance(gt_alias, str) or not isinstance(pred_alias, str):
        return False
    return alias_map.get(pred_alias, pred_alias) == gt_alias


def motion_score(
    gt_call: dict[str, Any], pred_call: dict[str, Any], alias_map: dict[str, str], config: dict[str, Any]
) -> float:
    gt = gt_call["args"]
    pred = pred_call["args"]
    if not _mapped_alias_matches(gt.get("clipAlias"), pred.get("clipAlias"), alias_map):
        return 0.0
    tolerances = config["numericTolerances"]
    values: dict[str, float | None] = {}
    for field in ("position", "anchorPoint"):
        if field not in gt and field not in pred:
            values[field] = None
        elif field not in gt or field not in pred:
            values[field] = 0.0
        else:
            values[field] = point_similarity(gt[field], pred[field], float(tolerances[field]))
    for field in ("scale", "scaleWidth", "rotation", "antiFlicker"):
        if field not in gt and field not in pred:
            values[field] = None
        elif field not in gt or field not in pred:
            values[field] = 0.0
        else:
            values[field] = numeric_similarity(gt[field], pred[field], float(tolerances[field]))
    values["uniformScale"] = _exact_optional(gt.get("uniformScale"), pred.get("uniformScale"))

    crop_fields = ("cropLeft", "cropTop", "cropRight", "cropBottom")
    crop_scores = []
    for field in crop_fields:
        if field not in gt and field not in pred:
            continue
        crop_scores.append(
            numeric_similarity(gt.get(field), pred.get(field), float(tolerances["crop"]))
            if field in gt and field in pred
            else 0.0
        )
    values["crop"] = sum(crop_scores) / len(crop_scores) if crop_scores else None
    static_score = _weighted_mean(values, config["motionFields"])

    gt_keyframes = gt.get("keyframesByProperty")
    pred_keyframes = pred.get("keyframesByProperty")
    if gt_keyframes is None and pred_keyframes is None:
        return static_score
    keyframe_score = keyframes_by_property_score(gt_keyframes, pred_keyframes, config)
    static_present = any(key in gt or key in pred for key in MOTION_KEYS - {"keyframesByProperty"})
    return 0.7 * static_score + 0.3 * keyframe_score if static_present else keyframe_score


def opacity_score(
    gt_call: dict[str, Any], pred_call: dict[str, Any], alias_map: dict[str, str], config: dict[str, Any]
) -> float:
    gt = gt_call["args"]
    pred = pred_call["args"]
    if not _mapped_alias_matches(gt.get("clipAlias"), pred.get("clipAlias"), alias_map):
        return 0.0
    values = {
        "opacity": (
            None
            if "opacity" not in gt and "opacity" not in pred
            else numeric_similarity(gt.get("opacity"), pred.get("opacity"), config["numericTolerances"]["opacity"])
        ),
        "blendMode": _exact_optional(gt.get("blendMode"), pred.get("blendMode")),
    }
    static_score = _weighted_mean(values, config["opacityFields"])
    gt_keyframes = gt.get("keyframesByProperty")
    pred_keyframes = pred.get("keyframesByProperty")
    if gt_keyframes is None and pred_keyframes is None:
        return static_score
    return 0.7 * static_score + 0.3 * keyframes_by_property_score(gt_keyframes, pred_keyframes, config)


def _effect_name(args: dict[str, Any]) -> Any:
    return args.get("matchName", args.get("displayName"))


def ensure_effect_score(
    gt_call: dict[str, Any], pred_call: dict[str, Any], alias_map: dict[str, str], config: dict[str, Any]
) -> float:
    gt = gt_call["args"]
    pred = pred_call["args"]
    if not _mapped_alias_matches(gt.get("clipAlias"), pred.get("clipAlias"), alias_map):
        return 0.0
    effect_score = _exact_optional(_effect_name(gt), _effect_name(pred))
    if effect_score is None:
        effect_score = 1.0
    gt_rest = {key: value for key, value in gt.items() if key not in STRUCTURAL_ALIAS_KEYS | {"matchName", "displayName"}}
    pred_rest = {key: value for key, value in pred.items() if key not in STRUCTURAL_ALIAS_KEYS | {"matchName", "displayName"}}
    rest_score = generic_value_similarity(gt_rest, pred_rest, config)
    return 0.8 * effect_score + 0.2 * rest_score


def _generic_call_score(
    gt_call: dict[str, Any],
    pred_call: dict[str, Any],
    clip_alias_map: dict[str, str],
    component_alias_map: dict[str, str],
    config: dict[str, Any],
) -> float:
    gt = gt_call["args"]
    pred = pred_call["args"]
    if "clipAlias" in gt or "clipAlias" in pred:
        if not _mapped_alias_matches(gt.get("clipAlias"), pred.get("clipAlias"), clip_alias_map):
            return 0.0
    if "componentAlias" in gt and "componentAlias" in pred and component_alias_map:
        if not _mapped_alias_matches(gt.get("componentAlias"), pred.get("componentAlias"), component_alias_map):
            return 0.0
    gt_args = {key: value for key, value in gt.items() if key not in STRUCTURAL_ALIAS_KEYS}
    pred_args = {key: value for key, value in pred.items() if key not in STRUCTURAL_ALIAS_KEYS}
    return generic_value_similarity(gt_args, pred_args, config)


def effect_param_score(
    gt_call: dict[str, Any],
    pred_call: dict[str, Any],
    clip_alias_map: dict[str, str],
    component_alias_map: dict[str, str],
    config: dict[str, Any],
) -> float:
    gt = gt_call["args"]
    pred = pred_call["args"]
    if "clipAlias" in gt or "clipAlias" in pred:
        if not _mapped_alias_matches(gt.get("clipAlias"), pred.get("clipAlias"), clip_alias_map):
            return 0.0
    gt_component = gt.get("componentAlias")
    pred_component = pred.get("componentAlias")
    if isinstance(gt_component, str) and isinstance(pred_component, str) and component_alias_map:
        if not _mapped_alias_matches(gt_component, pred_component, component_alias_map):
            return 0.0
    gt_param = gt.get("paramName", gt.get("propertyName"))
    pred_param = pred.get("paramName", pred.get("propertyName"))
    if gt_param != pred_param:
        return 0.0
    if gt_call["tool"] == "set_clip_effect_param_keyframes":
        return _keyframe_sequence_score(gt.get("keyframes"), pred.get("keyframes"), config)
    return generic_value_similarity(gt.get("value"), pred.get("value"), config, str(gt_param or "value"))


def _tool_weight(call: dict[str, Any], config: dict[str, Any]) -> float:
    weights = config["toolWeights"]
    return float(weights.get(call["tool"], weights["default"]))


def _greedy_match(
    gt_indices: list[int],
    pred_indices: list[int],
    score_fn: Callable[[int, int], float],
) -> list[tuple[int, int, float]]:
    candidates = [
        (score_fn(gt_index, pred_index), gt_index, pred_index)
        for gt_index in gt_indices
        for pred_index in pred_indices
    ]
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for score, gt_index, pred_index in sorted(candidates, reverse=True):
        if score <= 0 or gt_index in used_gt or pred_index in used_pred:
            continue
        used_gt.add(gt_index)
        used_pred.add(pred_index)
        matches.append((gt_index, pred_index, score))
    return matches


V2_GEOMETRY_TOOLS = {"set_clip_motion", "add_graphic_text_layer"}
V2_STAGE_ONLY_KEYS = {"referenceSize", "positionSpace"}


def _is_v2_geometry(args: dict[str, Any]) -> bool:
    keyframes = args.get("keyframesByProperty")
    return "size" in args or "layouts" in args or (isinstance(keyframes, dict) and "size" in keyframes)


def _size_reference(args: dict[str, Any]) -> tuple[float, float] | None:
    """First static or keyframed [width, height] of a v2 size, if any."""
    size = args.get("size")
    if isinstance(size, list) and len(size) == 2:
        axes = []
        for axis in size:
            if isinstance(axis, dict):
                values = axis.get("values") or [row.get("value") for row in axis.get("keyframes") or []]
                axis = values[0] if values else None
            axes.append(_number(axis))
        if all(value is not None and value > 0 for value in axes):
            return axes[0], axes[1]
    rows = (args.get("keyframesByProperty") or {}).get("size") if isinstance(args.get("keyframesByProperty"), dict) else None
    if isinstance(rows, list) and rows and isinstance(rows[0].get("value"), list):
        width, height = (_number(value) for value in rows[0]["value"][:2])
        if width and height and width > 0 and height > 0:
            return width, height
    return None


def _size_as_scale(args: dict[str, Any], reference: tuple[float, float]) -> dict[str, Any]:
    """v2 size written as scale/scaleWidth percent of the GT size (100 = same size).

    Scoring then uses the existing scale tolerance and keyframe matching; when the
    GT scale was 100 this equals the legacy score of the same edit.
    """
    result = {key: deepcopy(value) for key, value in args.items() if key not in V2_STAGE_ONLY_KEYS | {"size"}}
    ref_width, ref_height = reference
    keyframes = deepcopy(result.get("keyframesByProperty")) if isinstance(result.get("keyframesByProperty"), dict) else {}

    def percent(value: Any, ref: float) -> Any:
        number = _number(value)
        return None if number is None else 100.0 * number / ref

    def axis_rows(axis: dict[str, Any], ref: float) -> list[dict[str, Any]]:
        if isinstance(axis.get("keyframes"), list):
            rows = deepcopy(axis["keyframes"])
        else:
            rows = [{"timeSeconds": t, "value": v} for t, v in zip(axis.get("timeSeconds") or [], axis.get("values") or [])]
        for row in rows:
            row["value"] = percent(row.get("value"), ref)
        return rows

    size = args.get("size")
    if isinstance(size, list) and len(size) == 2:
        for key, axis, ref in (("scaleWidth", size[0], ref_width), ("scale", size[1], ref_height)):
            if isinstance(axis, dict):
                keyframes[key] = axis_rows(axis, ref)
            else:
                result[key] = percent(axis, ref)
    rows = keyframes.pop("size", None)
    if isinstance(rows, list):
        for key, axis, ref in (("scaleWidth", 0, ref_width), ("scale", 1, ref_height)):
            converted = deepcopy(rows)
            for row in converted:
                value = row.get("value")
                row["value"] = percent(value[axis], ref) if isinstance(value, list) and len(value) == 2 else None
            keyframes[key] = converted
    if keyframes:
        result["keyframesByProperty"] = keyframes
    else:
        result.pop("keyframesByProperty", None)
    return result


def _v2_scoring_view(gt_args: dict[str, Any], pred_args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Both calls with every v2 size expressed relative to the matching GT size."""
    if "layouts" not in gt_args and "layouts" not in pred_args:
        reference = _size_reference(gt_args) or _size_reference(pred_args) or (1.0, 1.0)
        return _drop_uniform_width(_size_as_scale(gt_args, reference), _size_as_scale(pred_args, reference))
    gt_stages, pred_stages = _stages(gt_args), _stages(pred_args)
    count = min(len(gt_stages), len(pred_stages))
    # Stages run inner to outer; align them from the outer (Motion) end.
    gt_pairs = dict(zip(range(len(gt_stages) - count, len(gt_stages)), pred_stages[len(pred_stages) - count:]))
    pred_pairs = dict(zip(range(len(pred_stages) - count, len(pred_stages)), gt_stages[len(gt_stages) - count:]))

    def layouts(stages: list[dict[str, Any]], pairs: dict[int, dict[str, Any]], gt_side: bool) -> list[dict[str, Any]]:
        result = []
        for index, stage in enumerate(stages):
            pair = pairs.get(index)
            reference = ((_size_reference(stage) if gt_side else None)
                         or (pair is not None and _size_reference(pair)) or _size_reference(stage) or (1.0, 1.0))
            result.append(_size_as_scale(stage, reference))
        return result

    gt_layouts, pred_layouts = layouts(gt_stages, gt_pairs, True), layouts(pred_stages, pred_pairs, False)
    for index in range(count):
        gi, pi = len(gt_layouts) - count + index, len(pred_layouts) - count + index
        gt_layouts[gi], pred_layouts[pi] = _drop_uniform_width(gt_layouts[gi], pred_layouts[pi])

    outer = MOTION_KEYS | {"layouts", "size"} | V2_STAGE_ONLY_KEYS
    return ({**{k: v for k, v in gt_args.items() if k not in outer}, "layouts": gt_layouts},
            {**{k: v for k, v in pred_args.items() if k not in outer}, "layouts": pred_layouts})


def _drop_uniform_width(gt: dict[str, Any], pred: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Uniform sizes on both sides score as one legacy uniform scale, as legacy calls did."""
    def uniform(args: dict[str, Any]) -> bool:
        keyframes = args.get("keyframesByProperty") or {}
        if "scale" in keyframes or "scaleWidth" in keyframes:
            rows_h, rows_w = keyframes.get("scale") or [], keyframes.get("scaleWidth") or []
            return len(rows_h) == len(rows_w) and all(
                a.get("timeSeconds") == b.get("timeSeconds") and _number(a.get("value")) is not None
                and _number(b.get("value")) is not None and abs(a["value"] - b["value"]) <= 1e-6
                for a, b in zip(rows_h, rows_w))
        height, width = _number(args.get("scale")), _number(args.get("scaleWidth"))
        return height is not None and width is not None and abs(height - width) <= 1e-6

    if not (uniform(gt) and uniform(pred)):
        return gt, pred
    result = []
    for args in (gt, pred):
        args = deepcopy(args)
        args.pop("scaleWidth", None)
        if isinstance(args.get("keyframesByProperty"), dict):
            args["keyframesByProperty"].pop("scaleWidth", None)
        result.append(args)
    return result[0], result[1]


def _stages(args: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(args.get("layouts"), list):
        return [stage for stage in args["layouts"] if isinstance(stage, dict)]
    return [{key: value for key, value in args.items() if key in MOTION_KEYS | {"size"} | V2_STAGE_ONLY_KEYS}]


def _layouts_motion_score(
    gt_call: dict[str, Any], pred_call: dict[str, Any], alias_map: dict[str, str], config: dict[str, Any]
) -> float:
    """Mean stage score, outer stages aligned; missing or extra stages score zero."""
    gt_stages, pred_stages = gt_call["args"]["layouts"], pred_call["args"]["layouts"]
    if not gt_stages and not pred_stages:
        return 1.0
    count = min(len(gt_stages), len(pred_stages))
    binding = lambda call: {key: call["args"][key] for key in ("clipAlias",) if key in call["args"]}  # noqa: E731
    total = 0.0
    for gt_stage, pred_stage in zip(gt_stages[len(gt_stages) - count:], pred_stages[len(pred_stages) - count:]):
        total += motion_score({"args": {**gt_stage, **binding(gt_call)}},
                              {"args": {**pred_stage, **binding(pred_call)}}, alias_map, config)
    return total / max(len(gt_stages), len(pred_stages))


def _score_for_tool(
    tool: str,
    gt_call: dict[str, Any],
    pred_call: dict[str, Any],
    clip_alias_map: dict[str, str],
    component_alias_map: dict[str, str],
    config: dict[str, Any],
) -> float:
    if tool in V2_GEOMETRY_TOOLS and (_is_v2_geometry(gt_call["args"]) or _is_v2_geometry(pred_call["args"])):
        gt_args, pred_args = _v2_scoring_view(gt_call["args"], pred_call["args"])
        gt_call, pred_call = {**gt_call, "args": gt_args}, {**pred_call, "args": pred_args}
        if tool == "set_clip_motion" and "layouts" in gt_args:
            return _layouts_motion_score(gt_call, pred_call, clip_alias_map, config)
    if tool in CREATE_TOOLS:
        return create_clip_score(gt_call, pred_call, config)[0]
    if tool == "set_clip_motion":
        return motion_score(gt_call, pred_call, clip_alias_map, config)
    if tool == "set_clip_opacity":
        return opacity_score(gt_call, pred_call, clip_alias_map, config)
    if tool == "ensure_clip_effect":
        return ensure_effect_score(gt_call, pred_call, clip_alias_map, config)
    if tool in {"set_clip_effect_param", "set_clip_effect_param_keyframes"}:
        return effect_param_score(gt_call, pred_call, clip_alias_map, component_alias_map, config)
    return _generic_call_score(gt_call, pred_call, clip_alias_map, component_alias_map, config)


def score_normalized_tool_calls(
    gt_calls: list[dict[str, Any]],
    pred_calls: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = config or load_reward_config()
    clip_alias_map: dict[str, str] = {}
    component_alias_map: dict[str, str] = {}
    matches: list[tuple[int, int, float]] = []
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()

    gt_create = [index for index, call in enumerate(gt_calls) if call["tool"] in CREATE_TOOLS]
    pred_create = [index for index, call in enumerate(pred_calls) if call["tool"] in CREATE_TOOLS]
    create_matches = _greedy_match(
        gt_create,
        pred_create,
        lambda i, j: _score_for_tool(
            gt_calls[i]["tool"], gt_calls[i], pred_calls[j], clip_alias_map, component_alias_map, config
        )
        if gt_calls[i]["tool"] == pred_calls[j]["tool"]
        else 0.0,
    )
    for gt_index, pred_index, score in create_matches:
        gt_alias = gt_calls[gt_index]["args"].get("clipAlias")
        pred_alias = pred_calls[pred_index]["args"].get("clipAlias")
        if isinstance(gt_alias, str) and isinstance(pred_alias, str):
            clip_alias_map[pred_alias] = gt_alias
        matches.append((gt_index, pred_index, score))
        matched_gt.add(gt_index)
        matched_pred.add(pred_index)

    gt_ensure = [
        index for index, call in enumerate(gt_calls) if call["tool"] == "ensure_clip_effect" and index not in matched_gt
    ]
    pred_ensure = [
        index
        for index, call in enumerate(pred_calls)
        if call["tool"] == "ensure_clip_effect" and index not in matched_pred
    ]
    ensure_matches = _greedy_match(
        gt_ensure,
        pred_ensure,
        lambda i, j: ensure_effect_score(gt_calls[i], pred_calls[j], clip_alias_map, config),
    )
    for gt_index, pred_index, score in ensure_matches:
        gt_alias = gt_calls[gt_index]["args"].get("componentAlias")
        pred_alias = pred_calls[pred_index]["args"].get("componentAlias")
        if isinstance(gt_alias, str) and isinstance(pred_alias, str):
            component_alias_map[pred_alias] = gt_alias
        matches.append((gt_index, pred_index, score))
        matched_gt.add(gt_index)
        matched_pred.add(pred_index)

    gt_by_tool: dict[str, list[int]] = defaultdict(list)
    pred_by_tool: dict[str, list[int]] = defaultdict(list)
    for index, call in enumerate(gt_calls):
        if index not in matched_gt:
            gt_by_tool[call["tool"]].append(index)
    for index, call in enumerate(pred_calls):
        if index not in matched_pred:
            pred_by_tool[call["tool"]].append(index)
    for tool in sorted(set(gt_by_tool) & set(pred_by_tool)):
        tool_matches = _greedy_match(
            gt_by_tool[tool],
            pred_by_tool[tool],
            lambda i, j, tool=tool: _score_for_tool(
                tool, gt_calls[i], pred_calls[j], clip_alias_map, component_alias_map, config
            ),
        )
        for gt_index, pred_index, score in tool_matches:
            matches.append((gt_index, pred_index, score))
            matched_gt.add(gt_index)
            matched_pred.add(pred_index)

    gt_weight = sum(_tool_weight(call, config) for call in gt_calls)
    pred_weight = sum(_tool_weight(call, config) for call in pred_calls)
    matched_mass = sum(
        min(_tool_weight(gt_calls[gt_index], config), _tool_weight(pred_calls[pred_index], config)) * score
        for gt_index, pred_index, score in matches
    )
    denominator = gt_weight + pred_weight
    reward = 2.0 * matched_mass / denominator if denominator > 0 else 1.0

    family_mass: dict[str, float] = defaultdict(float)
    family_weight: dict[str, float] = defaultdict(float)
    match_records = []
    for gt_index, pred_index, score in sorted(matches):
        tool = gt_calls[gt_index]["tool"]
        weight = min(_tool_weight(gt_calls[gt_index], config), _tool_weight(pred_calls[pred_index], config))
        family_mass[tool] += weight * score
        family_weight[tool] += weight
        match_records.append(
            {
                "gtIndex": gt_index,
                "predIndex": pred_index,
                "tool": tool,
                "score": score,
                "weight": weight,
            }
        )

    return {
        "reward": max(0.0, min(1.0, reward)),
        "matchedSimilarityMass": matched_mass,
        "gtWeight": gt_weight,
        "predWeight": pred_weight,
        "matches": match_records,
        "familyScores": {
            tool: family_mass[tool] / family_weight[tool]
            for tool in sorted(family_mass)
            if family_weight[tool] > 0
        },
        "unmatchedGt": [
            {"index": index, "tool": call["tool"]} for index, call in enumerate(gt_calls) if index not in matched_gt
        ],
        "extraPred": [
            {"index": index, "tool": call["tool"]}
            for index, call in enumerate(pred_calls)
            if index not in matched_pred
        ],
        "clipAliasMap": clip_alias_map,
        "componentAliasMap": component_alias_map,
    }


def score_tool_call_pair(
    gt_payload_or_text: Any,
    pred_payload_or_text: Any,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    gt_calls, gt_error = normalize_tool_calls(gt_payload_or_text)
    if gt_error is not None:
        raise ValueError(f"invalid GT tool-call payload: {gt_error}")
    pred_calls, pred_error = normalize_tool_calls(pred_payload_or_text)
    if pred_error is not None:
        return {
            "reward": 0.0,
            "parseError": pred_error,
            "matches": [],
            "familyScores": {},
            "unmatchedGt": [
                {"index": index, "tool": call["tool"]} for index, call in enumerate(gt_calls or [])
            ],
            "extraPred": [],
        }
    result = score_normalized_tool_calls(gt_calls or [], pred_calls or [], config=config)
    result["parseError"] = None
    return result

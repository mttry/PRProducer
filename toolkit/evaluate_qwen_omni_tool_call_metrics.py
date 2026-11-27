#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ascend_env import bootstrap_ascend_env

bootstrap_ascend_env()

import torch

from compact_v2_codec import LocalIdRowCodec
from compact_v2_ms_swift_runtime import add_manifest_tokens, load_manifest
from effect_aware_tool_metrics import (
    empty_effect_aware_raw,
    finalize_effect_aware,
    merge_effect_aware_raw,
)
from export_ms_swift_qwen_omni_dataset import expand_compact_model_payload
from vllm_omni_client import chat_completion, to_openai_messages


@dataclass
class ParsedToolCall:
    tool: str | None
    args: Any


def patch_qwen_omni_embedding_accessors() -> None:
    """Expose the Omni thinker's embeddings to PEFT trainable-token adapters."""
    from transformers import Qwen2_5OmniForConditionalGeneration

    cls = Qwen2_5OmniForConditionalGeneration
    if getattr(cls, "_filmediting_embedding_patch", False):
        return

    def thinker_for(model: Any) -> Any:
        thinker = getattr(model, "thinker", None)
        if thinker is None:
            raise AttributeError("Qwen2.5-Omni model has no thinker module")
        return thinker

    def get_input_embeddings(model: Any) -> Any:
        thinker = thinker_for(model)
        getter = getattr(thinker, "get_input_embeddings", None)
        return getter() if callable(getter) else thinker.model.embed_tokens

    def set_input_embeddings(model: Any, value: Any) -> None:
        thinker = thinker_for(model)
        setter = getattr(thinker, "set_input_embeddings", None)
        if callable(setter):
            setter(value)
        else:
            thinker.model.embed_tokens = value

    def get_output_embeddings(model: Any) -> Any:
        thinker = thinker_for(model)
        getter = getattr(thinker, "get_output_embeddings", None)
        output = getter() if callable(getter) else None
        return output if output is not None else thinker.lm_head

    def set_output_embeddings(model: Any, value: Any) -> None:
        thinker = thinker_for(model)
        setter = getattr(thinker, "set_output_embeddings", None)
        if callable(setter):
            setter(value)
        else:
            thinker.lm_head = value

    cls.get_input_embeddings = get_input_embeddings
    cls.set_input_embeddings = set_input_embeddings
    cls.get_output_embeddings = get_output_embeddings
    cls.set_output_embeddings = set_output_embeddings
    cls._filmediting_embedding_patch = True


def patch_qwen_omni_video_kwargs_compat() -> None:
    """Prefer explicit nframes when exported media kwargs also contain fps."""
    import qwen_omni_utils.v2_5.vision_process as vision_process

    original = vision_process.smart_nframes
    if getattr(original, "_filmediting_video_kwargs_patch", False):
        return

    def smart_nframes_compat(ele: dict[str, Any], *args: Any, **kwargs: Any) -> int:
        if "fps" in ele and "nframes" in ele:
            ele = copy.deepcopy(ele)
            ele.pop("fps", None)
        total_frames = kwargs.get("total_frames")
        requested = ele.get("nframes")
        if isinstance(total_frames, int) and isinstance(requested, int) and requested > total_frames:
            ele = copy.deepcopy(ele)
            factor = int(getattr(vision_process, "FRAME_FACTOR", 2) or 2)
            ele["nframes"] = max(factor, total_frames - (total_frames % factor))
        return original(ele, *args, **kwargs)

    smart_nframes_compat._filmediting_video_kwargs_patch = True
    vision_process.smart_nframes = smart_nframes_compat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate semantic tool-call metrics for Qwen Omni predictions.")
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--compact-v2-manifest")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--vllm-base-url")
    parser.add_argument("--vllm-model")
    parser.add_argument("--vllm-timeout-seconds", type=float, default=240.0)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--skip-audio", action="store_true")
    parser.add_argument("--output-json")
    parser.add_argument("--output-jsonl")
    parser.add_argument("--float-abs-tol", type=float, default=1e-4)
    parser.add_argument("--float-rel-tol", type=float, default=1e-3)
    parser.add_argument("--max-input-tokens", type=int, default=24576)
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--fps-min-frames", type=int, default=4)
    parser.add_argument("--fps-max-frames", type=int, default=64)
    parser.add_argument("--min-pixels", type=int, default=37632)
    parser.add_argument("--max-pixels", type=int, default=99568)
    parser.add_argument("--video-min-pixels", type=int, default=37632)
    parser.add_argument("--video-max-pixels", type=int, default=99568)
    parser.add_argument("--video-total-pixels", type=int, default=5880000)
    parser.add_argument("--max-ratio", type=int, default=300)
    parser.add_argument("--skip-generation-errors", action="store_true")
    parser.add_argument("--progress-every", type=int, default=0)
    return parser.parse_args()


def active_sequence_alias_from_row(row: dict[str, Any]) -> str | None:
    """Return the original active sequence alias from a compact-v2 row."""
    user = row.get("messages", [{}, {}])[1].get("content", "")
    marker = "\nproject_state_json:\n"
    if marker not in user:
        return None
    state_text = user.split(marker, 1)[1].lstrip()
    try:
        # Input-enhanced prompts append guidance after project_state_json.
        # Decode only the first JSON value instead of depending on a fixed suffix.
        state, _ = json.JSONDecoder().raw_decode(state_text)
    except json.JSONDecodeError:
        return None
    alias = (state.get("project") or {}).get("active_sequence_alias")
    if not isinstance(alias, str):
        return None
    id_map = (row.get("metadata") or {}).get("localIdMap")
    if isinstance(id_map, list):
        return LocalIdRowCodec([str(item) for item in id_map]).decode(alias)
    return alias


def build_structured_user_content(row: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    user = row["messages"][1]["content"]
    videos = copy.deepcopy(row.get("videos") or [])
    images = copy.deepcopy(row.get("images") or [])
    audios = copy.deepcopy(row.get("audios") or [])
    media_kwargs = copy.deepcopy(row.get("chat_template_kwargs") or {})
    content: list[dict[str, Any]] = []
    cursors = {"video": 0, "image": 0, "audio": 0}
    media = {"video": videos, "image": images, "audio": audios}
    parts = re.split(r"(<video>|<image>|<audio>)", user)
    for part in parts:
        if part not in ("<video>", "<image>", "<audio>"):
            if part:
                content.append({"type": "text", "text": part})
            continue
        kind = part[1:-1]
        index = cursors[kind]
        if index >= len(media[kind]):
            raise ValueError(
                f"media placeholder count exceeds {kind} bindings: "
                f"placeholder_index={index}, bindings={len(media[kind])}"
            )
        value = media[kind][index]
        cursors[kind] += 1
        entry = {"type": kind, kind: value}
        if kind in ("image", "video"):
            entry.update(media_kwargs)
        content.append(entry)

    for kind, values in media.items():
        if cursors[kind] != len(values):
            raise ValueError(
                f"{kind} binding count does not match placeholders: "
                f"placeholders={cursors[kind]}, bindings={len(values)}"
            )
    return content, user


def build_prompt_conversation(row: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    user_content, plain_user = build_structured_user_content(row)
    prompt_conversation = [
        {"role": "system", "content": [{"type": "text", "text": row["messages"][0]["content"]}]},
        {"role": "user", "content": user_content},
    ]
    return prompt_conversation, plain_user


def normalize_processor_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in kwargs.items() if key != "nframes" and value is not None}


def maybe_parse_json(text: str) -> tuple[Any | None, str | None]:
    stripped = text.strip()
    if not stripped:
        return None, "empty"
    try:
        return json.loads(stripped, strict=False), None
    except Exception as error:  # noqa: BLE001
        last_error = f"{type(error).__name__}: {error}"
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(stripped[start : end + 1], strict=False), None
        except Exception as error:  # noqa: BLE001
            last_error = f"{type(error).__name__}: {error}"
    start = stripped.find("[")
    end = stripped.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(stripped[start : end + 1], strict=False), None
        except Exception as error:  # noqa: BLE001
            last_error = f"{type(error).__name__}: {error}"
    return None, last_error


def normalize_tool_calls(payload: Any) -> list[ParsedToolCall]:
    if payload is None:
        return []
    calls_obj: Any
    if isinstance(payload, dict):
        if isinstance(payload.get("ToolCalls"), list):
            calls_obj = payload["ToolCalls"]
        elif isinstance(payload.get("gtToolCalls"), list):
            calls_obj = payload["gtToolCalls"]
        elif isinstance(payload.get("tool_calls"), list):
            calls_obj = payload["tool_calls"]
        elif isinstance(payload.get("toolCalls"), list):
            calls_obj = payload["toolCalls"]
        elif ("tool" in payload or "name" in payload) and ("args" in payload or "parameters" in payload):
            calls_obj = [payload]
        else:
            calls_obj = []
    elif isinstance(payload, list):
        calls_obj = payload
    else:
        calls_obj = []

    normalized: list[ParsedToolCall] = []
    for call in calls_obj:
        if not isinstance(call, dict):
            normalized.append(ParsedToolCall(tool=None, args=None))
            continue
        tool = call.get("tool")
        if tool is None:
            tool = call.get("name")
        args = call.get("args")
        if args is None:
            args = call.get("parameters")
        normalized.append(
            ParsedToolCall(
                tool=str(tool) if tool is not None else None,
                args=args if args is not None else {},
            )
        )
    return normalized


def flatten_args(value: Any, prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    if isinstance(value, dict):
        for key in sorted(value.keys()):
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            flat.update(flatten_args(value[key], child_prefix))
        return flat
    if isinstance(value, list):
        for idx, item in enumerate(value):
            child_prefix = f"{prefix}[{idx}]"
            flat.update(flatten_args(item, child_prefix))
        return flat
    flat[prefix or "$"] = value
    return flat


def values_equal(a: Any, b: Any, *, abs_tol: float, rel_tol: float) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)
    return a == b


def lcs_alignment(gt_tools: list[str | None], pred_tools: list[str | None]) -> list[tuple[int, int]]:
    m = len(gt_tools)
    n = len(pred_tools)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m - 1, -1, -1):
        for j in range(n - 1, -1, -1):
            if gt_tools[i] == pred_tools[j] and gt_tools[i] is not None:
                dp[i][j] = dp[i + 1][j + 1] + 1
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    i = 0
    j = 0
    pairs: list[tuple[int, int]] = []
    while i < m and j < n:
        if gt_tools[i] == pred_tools[j] and gt_tools[i] is not None:
            pairs.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


STRUCTURAL_ARG_KEYS = {
    "clipAlias",
    "componentAlias",
    "sequenceAlias",
    "linkedAudioClipAlias",
    "sourceProjectItemAlias",
    "variant",
}
CREATE_CLIP_AUDIO_KEYS = {
    "audioTrackIndex",
    "linkedInsertMode",
    "linkedAudioTrackIndex",
    "linkedAudioClipAlias",
    "suppressLinkedAudio",
}


def call_args(call: ParsedToolCall) -> dict[str, Any]:
    return call.args if isinstance(call.args, dict) else {}


def is_apply_effect_tool(tool: str | None) -> bool:
    if tool is None:
        return False
    return tool.startswith("apply_") and tool.endswith("_effect")


def same_nonempty(a: Any, b: Any) -> bool:
    return a not in (None, "") and b not in (None, "") and a == b


def coerce_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def coerce_int(value: Any) -> int | None:
    numeric = coerce_float(value)
    if numeric is None:
        return None
    return int(round(numeric))


def coerce_point(value: Any) -> tuple[float, float] | None:
    if isinstance(value, list | tuple) and len(value) >= 2:
        x = coerce_float(value[0])
        y = coerce_float(value[1])
        if x is not None and y is not None:
            return (x, y)
    return None


def coerce_rgb(value: Any) -> tuple[int, int, int] | None:
    if isinstance(value, str):
        stripped = value.strip()
        if len(stripped) == 7 and stripped.startswith("#"):
            try:
                return (int(stripped[1:3], 16), int(stripped[3:5], 16), int(stripped[5:7], 16))
            except ValueError:
                return None
    if isinstance(value, list | tuple) and len(value) >= 3:
        channels = []
        for item in value[:3]:
            channel = coerce_int(item)
            if channel is None:
                return None
            channels.append(max(0, min(255, channel)))
        return (channels[0], channels[1], channels[2])
    if isinstance(value, dict):
        channels = []
        for key in ("red", "green", "blue"):
            channel = coerce_int(value.get(key))
            if channel is None:
                return None
            channels.append(max(0, min(255, channel)))
        return (channels[0], channels[1], channels[2])
    return None


def point_l2(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def interval_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    left = max(a_start, b_start)
    right = min(a_end, b_end)
    intersection = max(0.0, right - left)
    union = max(a_end, b_end) - min(a_start, b_start)
    return safe_div(intersection, union)


def source_duration_seconds(args: dict[str, Any]) -> float | None:
    source_in = coerce_float(args.get("sourceInSeconds"))
    source_out = coerce_float(args.get("sourceOutSeconds"))
    if source_in is not None and source_out is not None and source_out >= source_in:
        return source_out - source_in
    duration = coerce_float(args.get("durationSeconds"))
    if duration is not None and duration >= 0:
        return duration
    return None


def timeline_interval(args: dict[str, Any]) -> tuple[float, float] | None:
    start = coerce_float(args.get("startTimeSeconds"))
    duration = source_duration_seconds(args)
    if start is None or duration is None:
        return None
    return (start, start + duration)


def source_interval(args: dict[str, Any]) -> tuple[float, float] | None:
    source_in = coerce_float(args.get("sourceInSeconds"))
    source_out = coerce_float(args.get("sourceOutSeconds"))
    if source_in is None or source_out is None or source_out < source_in:
        return None
    return (source_in, source_out)


def create_clip_match_score(gt_call: ParsedToolCall, pred_call: ParsedToolCall) -> float:
    gt_args = call_args(gt_call)
    pred_args = call_args(pred_call)
    score = 0.0
    if same_nonempty(gt_args.get("projectItemAlias"), pred_args.get("projectItemAlias")):
        score += 10.0
    elif same_nonempty(gt_args.get("name"), pred_args.get("name")):
        score += 3.0
    if same_nonempty(gt_args.get("sequenceAlias"), pred_args.get("sequenceAlias")):
        score += 5.0
    if same_nonempty(gt_args.get("trackType"), pred_args.get("trackType")):
        score += 2.0
    gt_track_index = coerce_int(gt_args.get("trackIndex"))
    pred_track_index = coerce_int(pred_args.get("trackIndex"))
    if gt_track_index is not None and pred_track_index is not None:
        score += max(0.0, 2.0 - 0.25 * abs(gt_track_index - pred_track_index))
    gt_start = coerce_float(gt_args.get("startTimeSeconds"))
    pred_start = coerce_float(pred_args.get("startTimeSeconds"))
    if gt_start is not None and pred_start is not None:
        score += max(0.0, 3.0 - abs(gt_start - pred_start))
    if same_nonempty(gt_args.get("sourceType"), pred_args.get("sourceType")):
        score += 1.0
    return score


def resolved_pred_clip_alias(pred_call: ParsedToolCall, clip_alias_map: dict[str, str]) -> str | None:
    clip_alias = call_args(pred_call).get("clipAlias")
    if not isinstance(clip_alias, str):
        return None
    return clip_alias_map.get(clip_alias, clip_alias)


def clip_target_match_score(gt_call: ParsedToolCall, pred_call: ParsedToolCall, clip_alias_map: dict[str, str]) -> float:
    gt_alias = call_args(gt_call).get("clipAlias")
    pred_alias = resolved_pred_clip_alias(pred_call, clip_alias_map)
    score = 0.0
    if isinstance(gt_alias, str) and isinstance(pred_alias, str) and gt_alias == pred_alias:
        score += 10.0
    if gt_call.tool == pred_call.tool:
        score += 5.0
    return score


def ensure_effect_identity(args: dict[str, Any]) -> str | None:
    for key in ("matchName", "displayName"):
        value = args.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def ensure_effect_match_score(gt_call: ParsedToolCall, pred_call: ParsedToolCall, clip_alias_map: dict[str, str]) -> float:
    gt_identity = ensure_effect_identity(call_args(gt_call))
    pred_identity = ensure_effect_identity(call_args(pred_call))
    if not same_nonempty(gt_identity, pred_identity):
        return -1.0
    score = 5.0
    score += clip_target_match_score(gt_call, pred_call, clip_alias_map) - 5.0
    return score


def apply_effect_match_score(gt_call: ParsedToolCall, pred_call: ParsedToolCall, clip_alias_map: dict[str, str]) -> float:
    if gt_call.tool != pred_call.tool:
        return -1.0
    return clip_target_match_score(gt_call, pred_call, clip_alias_map)


def greedy_match_calls(
    gt_calls: list[ParsedToolCall],
    pred_calls: list[ParsedToolCall],
    score_fn,
    *,
    min_score: float,
) -> list[tuple[int, int]]:
    candidates: list[tuple[float, int, int]] = []
    for gt_index, gt_call in enumerate(gt_calls):
        for pred_index, pred_call in enumerate(pred_calls):
            score = score_fn(gt_call, pred_call)
            if score >= min_score:
                candidates.append((score, gt_index, pred_index))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _score, gt_index, pred_index in candidates:
        if gt_index in used_gt or pred_index in used_pred:
            continue
        used_gt.add(gt_index)
        used_pred.add(pred_index)
        matches.append((gt_index, pred_index))
    return matches


def audio_link_signature(args: dict[str, Any]) -> tuple[Any, ...] | None:
    values = tuple(args.get(key) for key in sorted(CREATE_CLIP_AUDIO_KEYS))
    if any(value is not None for value in values):
        return values
    return None


def compare_keyframe_sequences(raw: dict[str, Any], gt_keyframes: Any, pred_keyframes: Any) -> None:
    if not isinstance(gt_keyframes, list) or not isinstance(pred_keyframes, list):
        return
    raw["keyframeCountAbsErrorSum"] += abs(len(gt_keyframes) - len(pred_keyframes))
    raw["keyframeCountAbsErrorCount"] += 1
    shared_count = min(len(gt_keyframes), len(pred_keyframes))
    for idx in range(shared_count):
        gt_item = gt_keyframes[idx]
        pred_item = pred_keyframes[idx]
        if not isinstance(gt_item, dict) or not isinstance(pred_item, dict):
            continue
        gt_time = coerce_float(gt_item.get("timeSeconds"))
        pred_time = coerce_float(pred_item.get("timeSeconds"))
        if gt_time is not None and pred_time is not None:
            raw["keyframeTimeAbsErrorSum"] += abs(gt_time - pred_time)
            raw["keyframeTimeAbsErrorCount"] += 1
        accumulate_keyframe_value_error(raw, gt_item.get("value"), pred_item.get("value"))


def compare_keyframes_by_property(raw: dict[str, Any], gt_payload: Any, pred_payload: Any) -> None:
    if not isinstance(gt_payload, dict) or not isinstance(pred_payload, dict):
        return
    for property_name in sorted(set(gt_payload.keys()) & set(pred_payload.keys())):
        compare_keyframe_sequences(raw, gt_payload[property_name], pred_payload[property_name])


def accumulate_keyframe_value_error(raw: dict[str, Any], gt_value: Any, pred_value: Any) -> None:
    gt_numeric = coerce_float(gt_value)
    pred_numeric = coerce_float(pred_value)
    if gt_numeric is not None and pred_numeric is not None:
        raw["keyframeValueAbsErrorSum"] += abs(gt_numeric - pred_numeric)
        raw["keyframeValueAbsErrorCount"] += 1
        return
    gt_point = coerce_point(gt_value)
    pred_point = coerce_point(pred_value)
    if gt_point is not None and pred_point is not None:
        raw["keyframeValueAbsErrorSum"] += point_l2(gt_point, pred_point)
        raw["keyframeValueAbsErrorCount"] += 1
        return
    gt_rgb = coerce_rgb(gt_value)
    pred_rgb = coerce_rgb(pred_value)
    if gt_rgb is not None and pred_rgb is not None:
        raw["keyframeValueAbsErrorSum"] += (
            abs(gt_rgb[0] - pred_rgb[0]) + abs(gt_rgb[1] - pred_rgb[1]) + abs(gt_rgb[2] - pred_rgb[2])
        ) / 3.0
        raw["keyframeValueAbsErrorCount"] += 1
        return
    if gt_value is not None and pred_value is not None:
        raw["keyframeValueAbsErrorSum"] += 0.0 if gt_value == pred_value else 1.0
        raw["keyframeValueAbsErrorCount"] += 1


def accumulate_generic_value_metrics(raw: dict[str, Any], gt_value: Any, pred_value: Any) -> None:
    gt_numeric = coerce_float(gt_value)
    pred_numeric = coerce_float(pred_value)
    if gt_numeric is not None and pred_numeric is not None:
        raw["numericAbsErrorSum"] += abs(gt_numeric - pred_numeric)
        raw["numericAbsErrorCount"] += 1
        raw["numericRelErrorSum"] += safe_div(abs(gt_numeric - pred_numeric), max(abs(gt_numeric), 1.0))
        raw["numericRelErrorCount"] += 1
        return

    gt_point = coerce_point(gt_value)
    pred_point = coerce_point(pred_value)
    if gt_point is not None and pred_point is not None:
        raw["pointL2ErrorSum"] += point_l2(gt_point, pred_point)
        raw["pointL2ErrorCount"] += 1
        return

    gt_rgb = coerce_rgb(gt_value)
    pred_rgb = coerce_rgb(pred_value)
    if gt_rgb is not None and pred_rgb is not None:
        raw["colorChannelAbsErrorSum"] += (
            abs(gt_rgb[0] - pred_rgb[0]) + abs(gt_rgb[1] - pred_rgb[1]) + abs(gt_rgb[2] - pred_rgb[2])
        ) / 3.0
        raw["colorChannelAbsErrorCount"] += 1
        return

    if isinstance(gt_value, bool) and isinstance(pred_value, bool):
        raw["boolCorrectCount"] += int(gt_value == pred_value)
        raw["boolComparableCount"] += 1
        return

    if isinstance(gt_value, str) and isinstance(pred_value, str):
        raw["enumCorrectCount"] += int(gt_value == pred_value)
        raw["enumComparableCount"] += 1
        return


def compare_generic_arg_dicts(raw: dict[str, Any], gt_args: dict[str, Any], pred_args: dict[str, Any], *, ignore_keys: set[str]) -> None:
    common_keys = sorted(set(gt_args.keys()) & set(pred_args.keys()) - ignore_keys)
    for key in common_keys:
        if key == "keyframesByProperty":
            compare_keyframes_by_property(raw, gt_args[key], pred_args[key])
            continue
        if key == "keyframes":
            compare_keyframe_sequences(raw, gt_args[key], pred_args[key])
            continue
        accumulate_generic_value_metrics(raw, gt_args[key], pred_args[key])


def build_component_semantics(calls: list[ParsedToolCall], clip_alias_map: dict[str, str] | None = None) -> dict[str, tuple[str, str, str]]:
    semantics: dict[str, tuple[str, str, str]] = {}
    for call in calls:
        args = call_args(call)
        component_alias = args.get("componentAlias")
        if not isinstance(component_alias, str) or not component_alias:
            continue
        clip_alias = args.get("clipAlias")
        if isinstance(clip_alias, str) and clip_alias_map is not None:
            clip_alias = clip_alias_map.get(clip_alias, clip_alias)
        semantic_kind: tuple[str, str, str] | None = None
        if call.tool == "ensure_clip_effect":
            effect_identity = ensure_effect_identity(args)
            if effect_identity is not None:
                semantic_kind = ("ensure", str(clip_alias or ""), effect_identity)
        elif is_apply_effect_tool(call.tool):
            semantic_kind = ("apply", str(clip_alias or ""), str(call.tool))
        elif call.tool == "set_clip_motion":
            semantic_kind = ("builtin", str(clip_alias or ""), "set_clip_motion")
        elif call.tool == "set_clip_opacity":
            semantic_kind = ("builtin", str(clip_alias or ""), "set_clip_opacity")
        if semantic_kind is not None:
            semantics[component_alias] = semantic_kind
    return semantics


def effect_param_target_key(
    call: ParsedToolCall,
    component_semantics: dict[str, tuple[str, str, str]],
    clip_alias_map: dict[str, str] | None = None,
) -> tuple[Any, str]:
    args = call_args(call)
    component_alias = args.get("componentAlias")
    semantic_key = None
    if isinstance(component_alias, str):
        semantic_key = component_semantics.get(component_alias)
    if semantic_key is None:
        clip_alias = args.get("clipAlias")
        if isinstance(clip_alias, str) and clip_alias_map is not None:
            clip_alias = clip_alias_map.get(clip_alias, clip_alias)
        semantic_key = ("component", str(clip_alias or ""), str(component_alias or ""))
    return (semantic_key, str(args.get("paramName") or ""))


def effect_param_value_quality_key(
    call: ParsedToolCall,
    component_semantics: dict[str, tuple[str, str, str]],
) -> str:
    semantic_key, param_name = effect_param_target_key(call, component_semantics)
    if isinstance(semantic_key, tuple) and len(semantic_key) == 3:
        # Ignore clip alias so value ranges are learned per effect/tool parameter, not per clip instance.
        normalized_semantic_key = (semantic_key[0], semantic_key[2])
    else:
        normalized_semantic_key = ("unknown", str(semantic_key))
    return json.dumps([normalized_semantic_key, param_name], ensure_ascii=False, sort_keys=True)


def match_calls_by_exact_key(
    gt_calls: list[ParsedToolCall],
    pred_calls: list[ParsedToolCall],
    gt_key_fn,
    pred_key_fn,
) -> list[tuple[int, int]]:
    gt_by_key: dict[Any, list[int]] = {}
    pred_by_key: dict[Any, list[int]] = {}
    for index, call in enumerate(gt_calls):
        gt_by_key.setdefault(gt_key_fn(call), []).append(index)
    for index, call in enumerate(pred_calls):
        pred_by_key.setdefault(pred_key_fn(call), []).append(index)
    matches: list[tuple[int, int]] = []
    for key in sorted(set(gt_by_key.keys()) & set(pred_by_key.keys()), key=str):
        gt_indices = gt_by_key[key]
        pred_indices = pred_by_key[key]
        for offset in range(min(len(gt_indices), len(pred_indices))):
            matches.append((gt_indices[offset], pred_indices[offset]))
    return matches


def evaluate_create_clip_metrics(
    gt_calls: list[ParsedToolCall],
    pred_calls: list[ParsedToolCall],
    effect_aware_raw: dict[str, Any],
) -> dict[str, str]:
    raw = effect_aware_raw["createClip"]
    gt_family = [call for call in gt_calls if call.tool == "create_clip_from_project_item"]
    pred_family = [call for call in pred_calls if call.tool == "create_clip_from_project_item"]
    raw["gtCount"] += len(gt_family)
    raw["predCount"] += len(pred_family)

    clip_alias_map: dict[str, str] = {}
    for gt_index, pred_index in greedy_match_calls(gt_family, pred_family, create_clip_match_score, min_score=4.0):
        raw["matchedCount"] += 1
        gt_args = call_args(gt_family[gt_index])
        pred_args = call_args(pred_family[pred_index])

        gt_clip_alias = gt_args.get("clipAlias")
        pred_clip_alias = pred_args.get("clipAlias")
        if isinstance(gt_clip_alias, str) and isinstance(pred_clip_alias, str):
            clip_alias_map[pred_clip_alias] = gt_clip_alias

        gt_linked_audio = gt_args.get("linkedAudioClipAlias")
        pred_linked_audio = pred_args.get("linkedAudioClipAlias")
        if isinstance(gt_linked_audio, str) and isinstance(pred_linked_audio, str):
            clip_alias_map[pred_linked_audio] = gt_linked_audio

        raw["assetCorrectCount"] += int(
            (
                gt_args.get("projectItemAlias") in (None, "")
                and pred_args.get("projectItemAlias") in (None, "")
            )
            or same_nonempty(gt_args.get("projectItemAlias"), pred_args.get("projectItemAlias"))
            or same_nonempty(gt_args.get("name"), pred_args.get("name"))
        )
        raw["sequenceCorrectCount"] += int(
            (
                gt_args.get("sequenceAlias") in (None, "")
                and pred_args.get("sequenceAlias") in (None, "")
            )
            or same_nonempty(gt_args.get("sequenceAlias"), pred_args.get("sequenceAlias"))
        )
        raw["trackTypeCorrectCount"] += int(same_nonempty(gt_args.get("trackType"), pred_args.get("trackType")))

        gt_track_index = coerce_int(gt_args.get("trackIndex"))
        pred_track_index = coerce_int(pred_args.get("trackIndex"))
        if gt_track_index is not None and pred_track_index is not None:
            raw["trackIndexExactCount"] += int(gt_track_index == pred_track_index)
            raw["trackIndexAbsErrorSum"] += abs(gt_track_index - pred_track_index)
            raw["trackIndexAbsErrorCount"] += 1

        gt_start = coerce_float(gt_args.get("startTimeSeconds"))
        pred_start = coerce_float(pred_args.get("startTimeSeconds"))
        if gt_start is not None and pred_start is not None:
            raw["startTimeAbsErrorSum"] += abs(gt_start - pred_start)
            raw["startTimeAbsErrorCount"] += 1

        gt_timeline = timeline_interval(gt_args)
        pred_timeline = timeline_interval(pred_args)
        if gt_timeline is not None and pred_timeline is not None:
            raw["timelineIoUSum"] += interval_iou(gt_timeline[0], gt_timeline[1], pred_timeline[0], pred_timeline[1])
            raw["timelineIoUCount"] += 1

        gt_source = source_interval(gt_args)
        pred_source = source_interval(pred_args)
        if gt_source is not None and pred_source is not None:
            raw["sourceInAbsErrorSum"] += abs(gt_source[0] - pred_source[0])
            raw["sourceInAbsErrorCount"] += 1
            raw["sourceOutAbsErrorSum"] += abs(gt_source[1] - pred_source[1])
            raw["sourceOutAbsErrorCount"] += 1
            raw["sourceRangeIoUSum"] += interval_iou(gt_source[0], gt_source[1], pred_source[0], pred_source[1])
            raw["sourceRangeIoUCount"] += 1

        gt_audio_signature = audio_link_signature(gt_args)
        pred_audio_signature = audio_link_signature(pred_args)
        if gt_audio_signature is not None or pred_audio_signature is not None:
            raw["audioLinkCorrectCount"] += int(gt_audio_signature == pred_audio_signature)
            raw["audioLinkComparableCount"] += 1

    return clip_alias_map


def evaluate_clip_motion_metrics(
    gt_calls: list[ParsedToolCall],
    pred_calls: list[ParsedToolCall],
    clip_alias_map: dict[str, str],
    effect_aware_raw: dict[str, Any],
) -> None:
    raw = effect_aware_raw["clipMotion"]
    gt_family = [call for call in gt_calls if call.tool == "set_clip_motion"]
    pred_family = [call for call in pred_calls if call.tool == "set_clip_motion"]
    raw["gtCount"] += len(gt_family)
    raw["predCount"] += len(pred_family)

    for gt_index, pred_index in greedy_match_calls(
        gt_family,
        pred_family,
        lambda gt_call, pred_call: clip_target_match_score(gt_call, pred_call, clip_alias_map),
        min_score=8.0,
    ):
        raw["matchedCount"] += 1
        gt_args = call_args(gt_family[gt_index])
        pred_args = call_args(pred_family[pred_index])

        gt_position = coerce_point(gt_args.get("position"))
        pred_position = coerce_point(pred_args.get("position"))
        if gt_position is not None and pred_position is not None:
            raw["positionL2ErrorSum"] += point_l2(gt_position, pred_position)
            raw["positionL2ErrorCount"] += 1

        gt_scale = coerce_float(gt_args.get("scale"))
        pred_scale = coerce_float(pred_args.get("scale"))
        if gt_scale is not None and pred_scale is not None:
            raw["scaleAbsErrorSum"] += abs(gt_scale - pred_scale)
            raw["scaleAbsErrorCount"] += 1

        gt_scale_width = coerce_float(gt_args.get("scaleWidth"))
        pred_scale_width = coerce_float(pred_args.get("scaleWidth"))
        if gt_scale_width is not None and pred_scale_width is not None:
            raw["scaleWidthAbsErrorSum"] += abs(gt_scale_width - pred_scale_width)
            raw["scaleWidthAbsErrorCount"] += 1

        gt_rotation = coerce_float(gt_args.get("rotation"))
        pred_rotation = coerce_float(pred_args.get("rotation"))
        if gt_rotation is not None and pred_rotation is not None:
            raw["rotationAbsErrorSum"] += abs(gt_rotation - pred_rotation)
            raw["rotationAbsErrorCount"] += 1

        gt_anchor = coerce_point(gt_args.get("anchorPoint"))
        pred_anchor = coerce_point(pred_args.get("anchorPoint"))
        if gt_anchor is not None and pred_anchor is not None:
            raw["anchorPointL2ErrorSum"] += point_l2(gt_anchor, pred_anchor)
            raw["anchorPointL2ErrorCount"] += 1

        gt_uniform = gt_args.get("uniformScale")
        pred_uniform = pred_args.get("uniformScale")
        if isinstance(gt_uniform, bool) and isinstance(pred_uniform, bool):
            raw["uniformScaleCorrectCount"] += int(gt_uniform == pred_uniform)
            raw["uniformScaleComparableCount"] += 1

        for crop_key in ("cropLeft", "cropTop", "cropRight", "cropBottom"):
            gt_crop = coerce_float(gt_args.get(crop_key))
            pred_crop = coerce_float(pred_args.get(crop_key))
            if gt_crop is not None and pred_crop is not None:
                raw["cropEdgeAbsErrorSum"] += abs(gt_crop - pred_crop)
                raw["cropEdgeAbsErrorCount"] += 1

        compare_keyframes_by_property(raw, gt_args.get("keyframesByProperty"), pred_args.get("keyframesByProperty"))


def evaluate_clip_opacity_metrics(
    gt_calls: list[ParsedToolCall],
    pred_calls: list[ParsedToolCall],
    clip_alias_map: dict[str, str],
    effect_aware_raw: dict[str, Any],
) -> None:
    raw = effect_aware_raw["clipOpacity"]
    gt_family = [call for call in gt_calls if call.tool == "set_clip_opacity"]
    pred_family = [call for call in pred_calls if call.tool == "set_clip_opacity"]
    raw["gtCount"] += len(gt_family)
    raw["predCount"] += len(pred_family)

    for gt_index, pred_index in greedy_match_calls(
        gt_family,
        pred_family,
        lambda gt_call, pred_call: clip_target_match_score(gt_call, pred_call, clip_alias_map),
        min_score=8.0,
    ):
        raw["matchedCount"] += 1
        gt_args = call_args(gt_family[gt_index])
        pred_args = call_args(pred_family[pred_index])

        gt_opacity = coerce_float(gt_args.get("opacity"))
        pred_opacity = coerce_float(pred_args.get("opacity"))
        if (
            gt_opacity is not None
            and pred_opacity is not None
            and 0.0 <= gt_opacity <= 100.0
        ):
            # Premiere uses float32 max as the scalar placeholder for some
            # time-varying opacity properties. The keyframes are compared
            # separately; that placeholder is not a meaningful opacity value.
            pred_opacity = min(100.0, max(0.0, pred_opacity))
            raw["opacityAbsErrorSum"] += abs(gt_opacity - pred_opacity)
            raw["opacityAbsErrorCount"] += 1

        gt_blend = gt_args.get("blendMode")
        pred_blend = pred_args.get("blendMode")
        if gt_blend is not None and pred_blend is not None:
            raw["blendModeCorrectCount"] += int(gt_blend == pred_blend)
            raw["blendModeComparableCount"] += 1

        compare_keyframes_by_property(raw, gt_args.get("keyframesByProperty"), pred_args.get("keyframesByProperty"))


def evaluate_ensure_effect_metrics(
    gt_calls: list[ParsedToolCall],
    pred_calls: list[ParsedToolCall],
    clip_alias_map: dict[str, str],
    effect_aware_raw: dict[str, Any],
) -> None:
    raw = effect_aware_raw["ensureEffect"]
    gt_family = [call for call in gt_calls if call.tool == "ensure_clip_effect"]
    pred_family = [call for call in pred_calls if call.tool == "ensure_clip_effect"]
    raw["gtCount"] += len(gt_family)
    raw["predCount"] += len(pred_family)

    matches = greedy_match_calls(
        gt_family,
        pred_family,
        lambda gt_call, pred_call: ensure_effect_match_score(gt_call, pred_call, clip_alias_map),
        min_score=5.0,
    )
    raw["matchedCount"] += len(matches)
    for gt_index, pred_index in matches:
        compare_generic_arg_dicts(
            raw,
            call_args(gt_family[gt_index]),
            call_args(pred_family[pred_index]),
            ignore_keys=STRUCTURAL_ARG_KEYS | {"matchName", "displayName"},
        )


def evaluate_apply_effect_metrics(
    gt_calls: list[ParsedToolCall],
    pred_calls: list[ParsedToolCall],
    clip_alias_map: dict[str, str],
    effect_aware_raw: dict[str, Any],
) -> None:
    raw = effect_aware_raw["applyEffect"]
    gt_family = [call for call in gt_calls if is_apply_effect_tool(call.tool)]
    pred_family = [call for call in pred_calls if is_apply_effect_tool(call.tool)]
    raw["gtCount"] += len(gt_family)
    raw["predCount"] += len(pred_family)

    for gt_index, pred_index in greedy_match_calls(
        gt_family,
        pred_family,
        lambda gt_call, pred_call: apply_effect_match_score(gt_call, pred_call, clip_alias_map),
        min_score=8.0,
    ):
        raw["matchedCount"] += 1
        gt_args = call_args(gt_family[gt_index])
        pred_args = call_args(pred_family[pred_index])
        compare_generic_arg_dicts(raw, gt_args, pred_args, ignore_keys=STRUCTURAL_ARG_KEYS)


def evaluate_effect_param_metrics(
    gt_calls: list[ParsedToolCall],
    pred_calls: list[ParsedToolCall],
    gt_component_semantics: dict[str, tuple[str, str, str]],
    pred_component_semantics: dict[str, tuple[str, str, str]],
    effect_aware_raw: dict[str, Any],
) -> None:
    raw = effect_aware_raw["effectParam"]
    gt_family = [call for call in gt_calls if call.tool == "set_clip_effect_param"]
    pred_family = [call for call in pred_calls if call.tool == "set_clip_effect_param"]
    raw["gtCount"] += len(gt_family)
    raw["predCount"] += len(pred_family)

    matches = match_calls_by_exact_key(
        gt_family,
        pred_family,
        lambda call: effect_param_target_key(call, gt_component_semantics),
        lambda call: effect_param_target_key(call, pred_component_semantics),
    )
    raw["matchedCount"] += len(matches)
    for gt_index, pred_index in matches:
        gt_value = call_args(gt_family[gt_index]).get("value")
        pred_value = call_args(pred_family[pred_index]).get("value")
        accumulate_generic_value_metrics(raw, gt_value, pred_value)
        gt_numeric = coerce_float(gt_value)
        pred_numeric = coerce_float(pred_value)
        if gt_numeric is not None and pred_numeric is not None:
            raw.setdefault("numericComparisons", []).append(
                {
                    "key": effect_param_value_quality_key(gt_family[gt_index], gt_component_semantics),
                    "gt": gt_numeric,
                    "pred": pred_numeric,
                    "absError": abs(gt_numeric - pred_numeric),
                }
            )


def evaluate_effect_param_keyframe_metrics(
    gt_calls: list[ParsedToolCall],
    pred_calls: list[ParsedToolCall],
    gt_component_semantics: dict[str, tuple[str, str, str]],
    pred_component_semantics: dict[str, tuple[str, str, str]],
    effect_aware_raw: dict[str, Any],
) -> None:
    raw = effect_aware_raw["effectParamKeyframes"]
    gt_family = [call for call in gt_calls if call.tool == "set_clip_effect_param_keyframes"]
    pred_family = [call for call in pred_calls if call.tool == "set_clip_effect_param_keyframes"]
    raw["gtCount"] += len(gt_family)
    raw["predCount"] += len(pred_family)

    matches = match_calls_by_exact_key(
        gt_family,
        pred_family,
        lambda call: effect_param_target_key(call, gt_component_semantics),
        lambda call: effect_param_target_key(call, pred_component_semantics),
    )
    raw["matchedCount"] += len(matches)
    for gt_index, pred_index in matches:
        gt_keyframes = call_args(gt_family[gt_index]).get("keyframes")
        pred_keyframes = call_args(pred_family[pred_index]).get("keyframes")
        compare_keyframe_sequences(raw, gt_keyframes, pred_keyframes)


def main() -> int:
    from peft import PeftModel
    from qwen_omni_utils import process_mm_info
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    args = parse_args()
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")

    os.environ.pop("FORCE_QWENVL_VIDEO_READER", None)
    os.environ["ENABLE_AUDIO_OUTPUT"] = "False"
    os.environ["USE_AUDIO_IN_VIDEO"] = "False"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["MAX_RATIO"] = str(args.max_ratio)
    os.environ["FPS"] = str(args.fps)
    os.environ["FPS_MIN_FRAMES"] = str(args.fps_min_frames)
    os.environ["FPS_MAX_FRAMES"] = str(args.fps_max_frames)
    os.environ["MIN_PIXELS"] = str(args.min_pixels)
    os.environ["MAX_PIXELS"] = str(args.max_pixels)
    os.environ["VIDEO_MIN_PIXELS"] = str(args.video_min_pixels)
    os.environ["VIDEO_MAX_PIXELS"] = str(args.video_max_pixels)
    os.environ["VIDEO_TOTAL_PIXELS"] = str(args.video_total_pixels)
    patch_qwen_omni_embedding_accessors()
    patch_qwen_omni_video_kwargs_compat()

    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(Path(args.jsonl).open("r", encoding="utf-8")):
        if idx < args.start_index:
            continue
        if args.num_shards > 1 and (idx % args.num_shards) != args.shard_index:
            continue
        row = json.loads(line)
        if args.skip_audio and len(row.get("audios") or []) > 0:
            continue
        rows.append(row)
        if args.limit is not None and len(rows) >= args.limit:
            break

    processor = Qwen2_5OmniProcessor.from_pretrained(args.base_model)
    compact_v2_manifest = None
    if args.compact_v2_manifest:
        compact_v2_manifest = load_manifest(args.compact_v2_manifest)
        token_ids = add_manifest_tokens(processor, compact_v2_manifest)
        print(
            json.dumps(
                {
                    "compactV2AddedTokenCount": len(token_ids),
                    "compactV2TokenIdRange": [min(token_ids), max(token_ids)],
                }
            ),
            flush=True,
        )
    eos_token_ids = processor.tokenizer.eos_token_id
    if eos_token_ids is None:
        eos_token_ids_set: set[int] = set()
    elif isinstance(eos_token_ids, int):
        eos_token_ids_set = {eos_token_ids}
    else:
        eos_token_ids_set = {int(token_id) for token_id in eos_token_ids}
    model = None
    if args.vllm_base_url:
        if not args.vllm_model:
            raise ValueError("--vllm-model is required with --vllm-base-url")
    else:
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            args.base_model,
            dtype=torch.bfloat16,
            device_map=args.device,
            attn_implementation=args.attn_implementation,
        )
        model = PeftModel.from_pretrained(model, args.adapter)
        if hasattr(model.get_base_model(), "disable_talker"):
            model.get_base_model().disable_talker()
        model.eval()

    total_samples = 0
    evaluated_samples = 0
    skipped_long_input_count = 0
    skipped_generation_error_count = 0
    skipped_gt_parse_error_count = 0
    parse_success_count = 0
    empty_pred_count = 0
    full_exact_match_count = 0
    tool_exact_seq_count = 0

    total_gt_tools = 0
    total_pred_tools = 0
    total_matched_tools = 0

    total_gt_param_keys = 0
    total_pred_param_keys = 0
    total_matched_param_keys = 0
    total_exact_param_values = 0
    total_matched_calls = 0
    exact_param_call_count = 0
    effect_aware_raw = empty_effect_aware_raw()

    per_sample: list[dict[str, Any]] = []
    jsonl_handle = None
    if args.output_jsonl:
        output_jsonl_path = Path(args.output_jsonl).expanduser().resolve()
        output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_handle = output_jsonl_path.open("w", encoding="utf-8")

    for local_index, row in enumerate(rows, start=args.start_index):
        active_sequence_alias = active_sequence_alias_from_row(row)
        prompt_conversation, _ = build_prompt_conversation(row)
        prompt_conversations = [prompt_conversation]
        prompt = processor.apply_chat_template(prompt_conversations, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(prompt_conversations, use_audio_in_video=False)
        inputs = processor(
            text=prompt,
            videos=copy.deepcopy(videos),
            images=copy.deepcopy(images),
            audio=copy.deepcopy(audios),
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
            **normalize_processor_kwargs(copy.deepcopy(row.get("chat_template_kwargs") or {})),
        )
        input_token_len = int(inputs["input_ids"].shape[1])
        total_samples += 1
        if args.max_input_tokens > 0 and input_token_len > args.max_input_tokens:
            skipped_long_input_count += 1
            sample_record = {
                "sampleIndex": local_index,
                "metadata": row["metadata"],
                "activeSequenceAlias": active_sequence_alias,
                "skippedLongInput": True,
                "inputTokenLen": input_token_len,
                "maxInputTokens": args.max_input_tokens,
                "predText": "",
                "gtText": row["messages"][2]["content"],
            }
            per_sample.append(sample_record)
            if jsonl_handle is not None:
                jsonl_handle.write(json.dumps(sample_record, ensure_ascii=False) + "\n")
                jsonl_handle.flush()
            continue

        if not args.vllm_base_url:
            inputs = {k: (v.to(args.device) if hasattr(v, "to") else v) for k, v in inputs.items()}

        try:
            if args.vllm_base_url:
                result = chat_completion(
                    base_url=args.vllm_base_url,
                    model=args.vllm_model,
                    messages=to_openai_messages(
                        prompt_conversation,
                        preprocessed_videos=videos,
                    ),
                    max_tokens=args.max_new_tokens,
                    timeout_seconds=args.vllm_timeout_seconds,
                    mm_processor_kwargs={
                        "fps": args.fps,
                        "min_pixels": args.min_pixels,
                        "max_pixels": args.max_pixels,
                        "use_audio_in_video": False,
                    },
                    temperature=0.0,
                    top_p=1.0,
                    seed=42,
                )
                pred_text = str(result["text"])
                pred_token_len = int((result.get("usage") or {}).get("completion_tokens") or 0)
                finish_reason = result.get("finish_reason")
                ended_with_eos = finish_reason == "stop"
                hit_generation_cap = finish_reason == "length"
            else:
                assert model is not None
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        thinker_max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        return_audio=False,
                        use_audio_in_video=False,
                    )
                input_len = int(inputs["input_ids"].shape[1])
                gen_ids = outputs[0][input_len:].detach().cpu()
                pred_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
                pred_token_len = int(len(gen_ids))
                ended_with_eos = pred_token_len > 0 and int(gen_ids[-1]) in eos_token_ids_set
                hit_generation_cap = pred_token_len >= args.max_new_tokens and not ended_with_eos
        except Exception as error:  # noqa: BLE001
            if not args.skip_generation_errors:
                raise
            skipped_generation_error_count += 1
            sample_record = {
                "sampleIndex": local_index,
                "metadata": row["metadata"],
                "activeSequenceAlias": active_sequence_alias,
                "skippedLongInput": False,
                "skippedGenerationError": True,
                "generationError": f"{type(error).__name__}: {error}",
                "inputTokenLen": input_token_len,
                "maxNewTokens": args.max_new_tokens,
                "predText": "",
                "gtText": row["messages"][2]["content"],
            }
            per_sample.append(sample_record)
            if jsonl_handle is not None:
                jsonl_handle.write(json.dumps(sample_record, ensure_ascii=False) + "\n")
                jsonl_handle.flush()
            continue

        input_len = int(inputs["input_ids"].shape[1])
        gt_text = row["messages"][2]["content"]

        evaluated_samples += 1
        if pred_token_len == 0:
            empty_pred_count += 1

        pred_payload, parse_error = maybe_parse_json(pred_text)
        gt_payload, gt_parse_error = maybe_parse_json(gt_text)
        if compact_v2_manifest is not None:
            if gt_parse_error is None:
                try:
                    gt_payload = expand_compact_model_payload(gt_payload)
                except Exception as error:  # noqa: BLE001
                    gt_parse_error = f"compact-v2 expansion failed: {type(error).__name__}: {error}"
            if parse_error is None:
                try:
                    pred_payload = expand_compact_model_payload(pred_payload)
                except Exception as error:  # noqa: BLE001
                    parse_error = f"compact-v2 expansion failed: {type(error).__name__}: {error}"
                    pred_payload = None
        if gt_parse_error is not None:
            skipped_gt_parse_error_count += 1
            sample_record = {
                "sampleIndex": local_index,
                "metadata": row["metadata"],
                "activeSequenceAlias": active_sequence_alias,
                "skippedLongInput": False,
                "skippedGenerationError": False,
                "skippedGtParseError": True,
                "gtParseError": gt_parse_error,
                "inputTokenLen": input_len,
                "predTokenLen": pred_token_len,
                "maxNewTokens": args.max_new_tokens,
                "endedWithEos": ended_with_eos,
                "hitGenerationCap": hit_generation_cap,
                "parseSuccess": False,
                "parseError": parse_error,
                "emptyPrediction": pred_token_len == 0,
                "predText": pred_text,
                "gtText": gt_text,
            }
            per_sample.append(sample_record)
            if jsonl_handle is not None:
                jsonl_handle.write(json.dumps(sample_record, ensure_ascii=False) + "\n")
                jsonl_handle.flush()
            if args.progress_every > 0 and total_samples % args.progress_every == 0:
                print(
                    json.dumps(
                        {
                            "progress": total_samples,
                            "evaluated": evaluated_samples,
                            "parseSuccess": parse_success_count,
                            "lastSampleIndex": local_index,
                            "lastPredTokenLen": pred_token_len,
                            "lastHitGenerationCap": hit_generation_cap,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            continue
        if parse_error is None:
            parse_success_count += 1

        pred_calls = normalize_tool_calls(pred_payload)
        gt_calls = normalize_tool_calls(gt_payload)
        pred_tools = [call.tool for call in pred_calls]
        gt_tools = [call.tool for call in gt_calls]

        sample_effect_aware_raw = empty_effect_aware_raw()
        clip_alias_map = evaluate_create_clip_metrics(gt_calls, pred_calls, sample_effect_aware_raw)
        evaluate_clip_motion_metrics(gt_calls, pred_calls, clip_alias_map, sample_effect_aware_raw)
        evaluate_clip_opacity_metrics(gt_calls, pred_calls, clip_alias_map, sample_effect_aware_raw)
        evaluate_ensure_effect_metrics(gt_calls, pred_calls, clip_alias_map, sample_effect_aware_raw)
        evaluate_apply_effect_metrics(gt_calls, pred_calls, clip_alias_map, sample_effect_aware_raw)
        gt_component_semantics = build_component_semantics(gt_calls)
        pred_component_semantics = build_component_semantics(pred_calls, clip_alias_map)
        evaluate_effect_param_metrics(
            gt_calls,
            pred_calls,
            gt_component_semantics,
            pred_component_semantics,
            sample_effect_aware_raw,
        )
        evaluate_effect_param_keyframe_metrics(
            gt_calls,
            pred_calls,
            gt_component_semantics,
            pred_component_semantics,
            sample_effect_aware_raw,
        )
        merge_effect_aware_raw(effect_aware_raw, sample_effect_aware_raw)

        if pred_tools == gt_tools:
            tool_exact_seq_count += 1

        alignment = lcs_alignment(gt_tools, pred_tools)
        matched_tools = len(alignment)
        total_gt_tools += len(gt_calls)
        total_pred_tools += len(pred_calls)
        total_matched_tools += matched_tools

        sample_exact = parse_error is None and len(pred_calls) == len(gt_calls)
        sample_matched_param_keys = 0
        sample_exact_param_values = 0
        sample_gt_param_keys = 0
        sample_pred_param_keys = 0
        sample_exact_param_calls = 0

        for gt_index, pred_index in alignment:
            gt_flat = flatten_args(gt_calls[gt_index].args)
            pred_flat = flatten_args(pred_calls[pred_index].args)
            gt_keys = set(gt_flat.keys())
            pred_keys = set(pred_flat.keys())
            inter_keys = gt_keys & pred_keys
            exact_values = sum(
                1
                for key in inter_keys
                if values_equal(
                    gt_flat[key],
                    pred_flat[key],
                    abs_tol=args.float_abs_tol,
                    rel_tol=args.float_rel_tol,
                )
            )

            total_gt_param_keys += len(gt_keys)
            total_pred_param_keys += len(pred_keys)
            total_matched_param_keys += len(inter_keys)
            total_exact_param_values += exact_values
            total_matched_calls += 1

            sample_gt_param_keys += len(gt_keys)
            sample_pred_param_keys += len(pred_keys)
            sample_matched_param_keys += len(inter_keys)
            sample_exact_param_values += exact_values

            call_exact = len(gt_keys) == len(pred_keys) == len(inter_keys) == exact_values
            if call_exact:
                exact_param_call_count += 1
                sample_exact_param_calls += 1
            else:
                sample_exact = False

        if len(alignment) != len(gt_calls) or len(alignment) != len(pred_calls):
            sample_exact = False

        if sample_exact:
            full_exact_match_count += 1

        sample_tool_precision = safe_div(matched_tools, len(pred_calls))
        sample_tool_recall = safe_div(matched_tools, len(gt_calls))
        sample_tool_f1 = f1(sample_tool_precision, sample_tool_recall)

        sample_param_key_precision = safe_div(sample_matched_param_keys, sample_pred_param_keys)
        sample_param_key_recall = safe_div(sample_matched_param_keys, sample_gt_param_keys)
        sample_param_key_f1 = f1(sample_param_key_precision, sample_param_key_recall)
        sample_param_value_recall = safe_div(sample_exact_param_values, sample_gt_param_keys)
        sample_param_value_precision = safe_div(sample_exact_param_values, sample_pred_param_keys)
        sample_param_value_f1 = f1(sample_param_value_precision, sample_param_value_recall)

        sample_record = {
            "sampleIndex": local_index,
            "metadata": row["metadata"],
            "activeSequenceAlias": active_sequence_alias,
            "skippedLongInput": False,
            "skippedGenerationError": False,
            "inputTokenLen": input_len,
            "predTokenLen": pred_token_len,
            "maxNewTokens": args.max_new_tokens,
            "endedWithEos": ended_with_eos,
            "hitGenerationCap": hit_generation_cap,
            "parseSuccess": parse_error is None,
            "parseError": parse_error,
            "emptyPrediction": pred_token_len == 0,
            "toolNameExactSequence": pred_tools == gt_tools,
            "toolNamePrecision": sample_tool_precision,
            "toolNameRecall": sample_tool_recall,
            "toolNameF1": sample_tool_f1,
            "paramKeyPrecision": sample_param_key_precision,
            "paramKeyRecall": sample_param_key_recall,
            "paramKeyF1": sample_param_key_f1,
            "paramValuePrecision": sample_param_value_precision,
            "paramValueRecall": sample_param_value_recall,
            "paramValueF1": sample_param_value_f1,
            "matchedToolCount": matched_tools,
            "gtToolCount": len(gt_calls),
            "predToolCount": len(pred_calls),
            "gtParamLeafCount": sample_gt_param_keys,
            "predParamLeafCount": sample_pred_param_keys,
            "matchedParamLeafCount": sample_matched_param_keys,
            "exactValueMatchCount": sample_exact_param_values,
            "exactParamCallCount": sample_exact_param_calls,
            "matchedCallCount": len(alignment),
            "fullExactMatch": sample_exact,
            "effectAwareRaw": sample_effect_aware_raw,
            "predText": pred_text,
            "gtText": gt_text,
        }
        per_sample.append(sample_record)
        if jsonl_handle is not None:
            jsonl_handle.write(json.dumps(sample_record, ensure_ascii=False) + "\n")
            jsonl_handle.flush()
        if args.progress_every > 0 and total_samples % args.progress_every == 0:
            print(
                json.dumps(
                    {
                        "progress": total_samples,
                        "evaluated": evaluated_samples,
                        "parseSuccess": parse_success_count,
                        "lastSampleIndex": local_index,
                        "lastPredTokenLen": pred_token_len,
                        "lastHitGenerationCap": hit_generation_cap,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    tool_precision = safe_div(total_matched_tools, total_pred_tools)
    tool_recall = safe_div(total_matched_tools, total_gt_tools)
    tool_f1_score = f1(tool_precision, tool_recall)

    param_key_precision = safe_div(total_matched_param_keys, total_pred_param_keys)
    param_key_recall = safe_div(total_matched_param_keys, total_gt_param_keys)
    param_key_f1 = f1(param_key_precision, param_key_recall)

    param_value_precision = safe_div(total_exact_param_values, total_pred_param_keys)
    param_value_recall = safe_div(total_exact_param_values, total_gt_param_keys)
    param_value_f1 = f1(param_value_precision, param_value_recall)

    summary = {
        "jsonl": args.jsonl,
        "adapter": args.adapter,
        "shardIndex": args.shard_index,
        "numShards": args.num_shards,
        "sampleCount": total_samples,
        "evaluatedSampleCount": evaluated_samples,
        "skippedLongInputCount": skipped_long_input_count,
        "skippedGenerationErrorCount": skipped_generation_error_count,
        "skippedGtParseErrorCount": skipped_gt_parse_error_count,
        "parseSuccessCount": parse_success_count,
        "emptyPredictionCount": empty_pred_count,
        "fullExactMatchCount": full_exact_match_count,
        "toolExactSequenceCount": tool_exact_seq_count,
        "parseRate": safe_div(parse_success_count, evaluated_samples),
        "emptyPredictionRate": safe_div(empty_pred_count, evaluated_samples),
        "fullExactMatchRate": safe_div(full_exact_match_count, evaluated_samples),
        "toolName": {
            "exactSequenceRate": safe_div(tool_exact_seq_count, evaluated_samples),
            "precision": tool_precision,
            "recall": tool_recall,
            "f1": tool_f1_score,
            "matchedTools": total_matched_tools,
            "gtTools": total_gt_tools,
            "predTools": total_pred_tools,
        },
        "parameters": {
            "keyPrecision": param_key_precision,
            "keyRecall": param_key_recall,
            "keyF1": param_key_f1,
            "valuePrecision": param_value_precision,
            "valueRecall": param_value_recall,
            "valueF1": param_value_f1,
            "exactMatchedCallRate": safe_div(exact_param_call_count, total_matched_calls),
            "exactMatchedCallCount": exact_param_call_count,
            "matchedCallCount": total_matched_calls,
            "gtParamLeafCount": total_gt_param_keys,
            "predParamLeafCount": total_pred_param_keys,
            "matchedParamLeafCount": total_matched_param_keys,
            "exactValueMatchCount": total_exact_param_values,
        },
        "effectAwareRaw": effect_aware_raw,
        "effectAware": finalize_effect_aware(effect_aware_raw),
        "perSample": per_sample,
    }

    if args.output_json:
        output_path = Path(args.output_json).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if jsonl_handle is not None:
        jsonl_handle.close()

    print(json.dumps({k: v for k, v in summary.items() if k != "perSample"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

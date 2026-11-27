"""Translate v3 creative ToolCalls to the existing renderer's native clocks.

The model-facing calls remain saved separately.  The renderer still receives
the same v2 native representation it already understands.
"""
from __future__ import annotations

import copy
import math

from ffmpeg_online_rl_env import payload_seconds
from render_premiere_state_with_ffmpeg import clip_keyframe_time_offset
from v3_timebase_transform import STATIC_KINDS, map_curves


def normalize_text_interval_precision(calls, source_kind):
    """Align approved <=1 ms rounding differences on source-less text only."""
    result, changes = copy.deepcopy(calls), []
    if source_kind != 'text':
        return result, changes
    for i, call in enumerate(result):
        if call.get('tool') != 'insert_text_clip':
            continue
        a = call.get('args') or {}
        values = [a.get(k) for k in ('startTimeSeconds','endTimeSeconds','sourceInSeconds','sourceOutSeconds')]
        if any(not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) for v in values):
            continue
        start,end,source_in,source_out = values
        duration = end-start
        if (duration > 0 and source_in == 0 and source_out > 0 and 'durationSeconds' not in a
                and 0 < abs(source_out-duration) <= .001 + 1e-9):
            a['sourceOutSeconds'] = duration
            changes.append({'call_index':i,'before':source_out,'after':duration,
                            'reason':'source-less text interval rounding within 1 ms'})
    return result, changes


def native_inserts(calls: list[dict], source_kind: str) -> list[dict]:
    """Restore native source time and the renderer's graphic insert spelling."""
    result = copy.deepcopy(calls)
    for call in result:
        tool, args = call.get("tool"), call.get("args") or {}
        if tool == "insert_graphic_clip":
            raise ValueError("v3 forbids insert_graphic_clip")
        if tool == "insert_text_clip":
            start = float(args["startTimeSeconds"])
            end = float(args["endTimeSeconds"])
            source_in = float(args["sourceInSeconds"])
            source_out = float(args["sourceOutSeconds"])
            duration = end - start
            if (not math.isfinite(duration) or duration <= 0 or source_in != 0
                    or not math.isclose(source_out, duration, rel_tol=0.0, abs_tol=1e-4 + 1e-9)
                    or "durationSeconds" in args):
                raise ValueError("Invalid v3 insert_text_clip interval")
            call["tool"] = "insert_graphic_clip"
            args["sourceInSeconds"] = 3600.0
            args["sourceOutSeconds"] = 3600.0 + duration
            args["durationSeconds"] = duration
        elif tool == "create_clip_from_project_item" and source_kind in STATIC_KINDS:
            if "sourceInSeconds" in args:
                args["sourceInSeconds"] = round(3600 + float(args["sourceInSeconds"]), 4)
            if "sourceOutSeconds" in args:
                args["sourceOutSeconds"] = round(3600 + float(args["sourceOutSeconds"]), 4)
    return result


def normalize_generated_text_clock(calls):
    """Normalize equivalent source intervals on source-less text only.

    A generated text clip has no media to trim. Preserve its timeline, absolute
    keyframes and duration. Do not repair inconsistent spans or non-text calls.
    """
    result, changes = copy.deepcopy(calls), []
    for i, call in enumerate(result):
        if call.get('tool') != 'insert_text_clip':
            continue
        a = call['args']
        values = [a.get(k) for k in ('startTimeSeconds', 'endTimeSeconds', 'sourceInSeconds', 'sourceOutSeconds')]
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in values):
            continue
        start, end, source_in, source_out = values
        if (source_in > 0 and end > start and
                math.isclose(source_out-source_in, end-start, rel_tol=0, abs_tol=1e-4+1e-9)):
            before = {'sourceInSeconds': source_in, 'sourceOutSeconds': source_out}
            a.update(sourceInSeconds=0, sourceOutSeconds=round(end-start, 4))
            changes.append({'call_index': i, 'before': before,
                            'after': {k:a[k] for k in before}, 'reason': 'source-less text, equal source/timeline spans'})
    return result, changes


def native_keyframes(calls: list[dict], clips_by_alias: dict[str, dict],
                     fps: float) -> tuple[list[dict], list[dict]]:
    """Map sequence-absolute v3 curves back to each clip's native source clock."""
    result = copy.deepcopy(calls)
    inserted: dict[str, tuple[float, float, float]] = {}
    warnings = []
    for call in result:
        tool, args = call.get("tool"), call.get("args") or {}
        alias = args.get("clipAlias")
        if tool in {"create_clip_from_project_item", "insert_graphic_clip"}:
            if alias:
                start = float(args.get("startTimeSeconds", 0))
                source_in = float(args.get("sourceInSeconds", 0))
                end = (start + float(args["durationSeconds"]) if args.get("durationSeconds") is not None
                       else float(args.get("endTimeSeconds", start)))
                inserted[alias] = (start, end, source_in)
            continue
        if not alias:
            continue
        if alias in inserted:
            start, end, base = inserted[alias]
        elif alias in clips_by_alias:
            clip = clips_by_alias[alias]
            start = payload_seconds(clip.get("start"))
            end = payload_seconds(clip.get("end"))
            base = clip_keyframe_time_offset(clip) + start
        else:
            continue
        model_times = []

        def to_native(value: float) -> float:
            model_times.append(value)
            return base + value - start

        mapped, count = map_curves(args, to_native)
        if count:
            call["args"] = mapped
            tolerance = 1.0 / fps
            for value in model_times:
                if value < start - tolerance or value > end + tolerance:
                    warnings.append({"code": "keyframe_outside_clip", "clipAlias": alias,
                                     "timeSeconds": value, "clipStart": start, "clipEnd": end})
    return result, warnings

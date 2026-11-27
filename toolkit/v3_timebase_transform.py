#!/usr/bin/env python3
"""Convert model-visible Premiere clocks while retaining native project clocks.

This module has no dataset or service side effects.  The offline exporter and
online prompt builder must call the same functions.
"""
from __future__ import annotations

import copy
import math
from typing import Any

from render_premiere_state_with_ffmpeg import clip_keyframe_time_offset


STATIC_KINDS = {"image", "graphic", "text", "text_graphic", "color_matte", "adjustment_layer", "generated", "generated_item"}
TIMED_KINDS = {"video", "audio", "sequence_render", "sequence"}


class ConversionError(ValueError):
    pass


def source_base(value: float) -> float:
    """One-hour base in the *model-facing* source interval, if present."""
    return math.floor((value + 1.0) / 3600.0) * 3600.0 if value >= 3599.0 else 0.0


def curve_times(value: Any) -> list[float]:
    found: list[float] = []
    if isinstance(value, dict):
        if "timeSeconds" in value and "values" in value:
            found.extend(float(t) for t in value["timeSeconds"])
        for nested in value.values():
            if isinstance(nested, (dict, list)):
                found.extend(curve_times(nested))
    elif isinstance(value, list):
        for nested in value:
            found.extend(curve_times(nested))
    return found


def renderer_clock_base(source_in: float, start: float, times: list[float]) -> float:
    """Use the renderer's own baseline rule, including legacy 3600 curves."""
    clip = {
        "in_point": {"seconds": source_in},
        "start": {"seconds": start},
        "components": [{"properties": [{"keyframes": [{"time": {"seconds": t}} for t in times]}]}],
    }
    return clip_keyframe_time_offset(clip) + start


def map_curves(value: Any, fn) -> tuple[Any, int]:
    """Return a copy with only keyframe-column timeSeconds changed."""
    count = 0
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            if key == "timeSeconds" and "values" in value:
                result[key] = [round(fn(float(t)), 4) for t in child]
                count += len(child)
            else:
                result[key], nested_count = map_curves(child, fn)
                count += nested_count
        return result, count
    if isinstance(value, list):
        result = []
        for child in value:
            mapped, nested_count = map_curves(child, fn)
            result.append(mapped)
            count += nested_count
        return result, count
    return value, 0


def normalized_interval(args: dict, kind: str) -> tuple[dict, bool]:
    result = copy.deepcopy(args)
    if kind not in STATIC_KINDS:
        return result, False
    if "sourceInSeconds" not in result or "sourceOutSeconds" not in result:
        return result, False
    base = source_base(float(result["sourceInSeconds"]))
    if not base:
        return result, False
    result["sourceInSeconds"] = round(float(result["sourceInSeconds"]) - base, 4)
    result["sourceOutSeconds"] = round(float(result["sourceOutSeconds"]) - base, 4)
    return result, True


def convert_state(state: dict, item_kinds: dict[str, str]) -> tuple[dict, dict[str, int]]:
    """Convert before-step compact state; item_kinds keys are local ID tokens."""
    result = copy.deepcopy(state)
    counts = {"state_source_intervals": 0, "state_keyframe_times": 0}
    for sequence in result.get("project", {}).get("sequences", []):
        for tracks_key in ("video_tracks", "audio_tracks"):
            for track in sequence.get(tracks_key, []):
                for clip in track.get("clips", []):
                    item = clip.get("project_item") or {}
                    kind = "sequence" if item.get("is_sequence") else item_kinds.get(item.get("node_id"))
                    if kind is None:
                        # A graphic made by insert_graphic_clip may lack a source
                        # asset row; its graphic component is unambiguous.
                        if any("graphic" in str(c.get("component", "")).lower() for c in clip.get("components", [])):
                            kind = "graphic"
                        elif float(clip.get("sourceInSeconds", 0)) < 3599:
                            # The source classification cannot affect an
                            # already-zero-based interval. Clock conversion
                            # still uses the renderer's clip rule.
                            kind = "unclassified_zero_based"
                        else:
                            raise ConversionError(f"unknown state project item kind: {item.get('node_id')}")
                    if kind not in STATIC_KINDS | TIMED_KINDS | {"unclassified_zero_based"}:
                        raise ConversionError(f"unsupported state kind: {kind}")
                    start = float(clip.get("startTimeSeconds", 0))
                    raw_in = float(clip.get("sourceInSeconds", 0))
                    times = curve_times(clip.get("components", []))
                    base = renderer_clock_base(raw_in, start, times)
                    converted, n = map_curves(clip.get("components", []), lambda t: start + t - base)
                    clip["components"] = converted
                    counts["state_keyframe_times"] += n
                    if kind in STATIC_KINDS:
                        changed, did_change = normalized_interval(clip, kind)
                        if did_change:
                            clip["sourceInSeconds"] = changed["sourceInSeconds"]
                            clip["sourceOutSeconds"] = changed["sourceOutSeconds"]
                            counts["state_source_intervals"] += 1
    return result, counts


def convert_target(calls: list[dict], source_kind: str, state: dict) -> tuple[list[dict], dict[str, int]]:
    """Convert calls, resolving animation against the clip inserted this step.

    Explicit references to an existing clip use the pre-step state.  Implicit
    references without a preceding insert cannot be guessed and are reported.
    """
    has_insert = any(call["tool"] in {"create_clip_from_project_item", "insert_graphic_clip"} for call in calls)
    if has_insert and source_kind not in STATIC_KINDS | TIMED_KINDS:
        raise ConversionError(f"unsupported source kind: {source_kind}")
    result = copy.deepcopy(calls)
    counts = {"target_source_intervals": 0, "target_keyframe_times": 0, "text_insertions": 0}
    current = None
    blocks: list[tuple[dict, dict, list[dict]]] = []
    existing = {}
    for seq in state.get("project", {}).get("sequences", []):
        for tracks_key in ("video_tracks", "audio_tracks"):
            for track in seq.get(tracks_key, []):
                for clip in track.get("clips", []):
                    if clip.get("node_id"):
                        existing[f"clip:{clip['node_id']}"] = clip
    for call, original_call in zip(result, calls):
        tool, args = call["tool"], call["args"]
        if tool == "apply_set_matte_effect":
            # Some source projects contain an empty Set Matte component.  Its
            # optional usage/size properties cannot be null in the v3 schema;
            # omission lets the executor apply the same declared defaults.
            for key in ("useForMatte", "ifLayerSizesDiffer"):
                if args.get(key) is None:
                    args.pop(key, None)
        if tool in ("create_clip_from_project_item", "insert_graphic_clip"):
            if tool == "insert_graphic_clip":
                start = float(args["startTimeSeconds"])
                duration = float(args["durationSeconds"])
                if duration <= 0:
                    raise ConversionError("nonpositive graphic duration")
                args.pop("durationSeconds")
                args.pop("endTimeSeconds", None)
                args.update(endTimeSeconds=round(start + duration, 4), sourceInSeconds=0,
                            sourceOutSeconds=round(duration, 4))
                call["tool"] = "insert_text_clip"
                counts["text_insertions"] += 1
                kind = "graphic"
            else:
                kind = source_kind
                converted, changed = normalized_interval(args, kind)
                call["args"] = args = converted
                counts["target_source_intervals"] += int(changed)
            current = (call, kind)
            blocks.append((call, original_call, []))
            continue
        alias = args.get("clipAlias")
        if alias:
            clip = existing.get(alias)
            if clip is None:
                # An explicit reference to the just inserted clip is not in
                # state; the local-ID binding is not available here.
                raise ConversionError(f"unresolved explicit clip alias: {alias}")
            source_in = float(clip.get("sourceInSeconds", 0))
            start = float(clip.get("startTimeSeconds", 0))
            times = curve_times(args)
            baseline = renderer_clock_base(source_in, start, times + curve_times(clip.get("components", [])))
            call["args"], n = map_curves(args, lambda t: start + t - baseline)
            counts["target_keyframe_times"] += n
        elif current and blocks:
            blocks[-1][2].append(call)
        elif curve_times(args):
            raise ConversionError(f"animated call without owning clip: {tool}")
    for create, original, following in blocks:
        args = create["args"]
        start = float(args["startTimeSeconds"])
        # The renderer sees the original (possibly one-hour) interval, not the
        # normalized model interval.  Reconstruct it from the source row.
        raw_in = float(original["args"].get("originalSourceInSeconds", original["args"].get("sourceInSeconds", 0)))
        times = [t for c in following for t in curve_times(c["args"])]
        baseline = renderer_clock_base(raw_in, start, times)
        for call in following:
            call["args"], n = map_curves(call["args"], lambda t: start + t - baseline)
            counts["target_keyframe_times"] += n
        args.pop("originalSourceInSeconds", None)
        args.pop("originalSourceOutSeconds", None)
    return result, counts

#!/usr/bin/env python3
"""Model-facing Premiere refine tool contract.

The insertion protocol intentionally omits object identifiers.  After the
insertion has been executed, the next project-state observation exposes the
created clip's row-local ``node_id`` (for example ``<|L24|>``).  Refine calls
address that existing clip with ``clipId`` and never expose renderer-derived
``clipAlias``/``componentAlias`` values.

The renderer and older datasets still use the canonical ``apply_*`` names.
This module keeps the model-facing rename and the compatibility conversion in
one place so the two protocols do not drift.
"""

from __future__ import annotations

import copy
from typing import Any


LOCAL_ID_PREFIX = "<|L"


def clip_id_from_alias(value: Any) -> str | None:
    """Return the model-visible ID portion of a canonical clip alias."""

    if not isinstance(value, str) or not value:
        return None
    return value.split(":", 1)[1] if value.startswith("clip:") else value


def clip_alias_from_id(value: Any) -> str | None:
    """Return the canonical alias used by the state simulator."""

    if not isinstance(value, str) or not value:
        return None
    return value if value.startswith("clip:") else f"clip:{value}"


def canonical_tool_to_refine(tool: str) -> str | None:
    if tool == "ensure_clip_effect":
        return "set_clip_effect"
    if tool == "apply_track_matte_component":
        return "set_track_matte"
    if tool == "apply_set_matte_effect":
        return "set_matte_effect"
    if tool.startswith("apply_") and tool.endswith("_effect"):
        return "set_" + tool[len("apply_") :]
    if tool in {"set_clip_motion", "set_clip_opacity", "set_graphic_group_transform"}:
        return tool
    return None


def refine_tool_to_canonical(tool: str) -> str:
    if tool == "set_clip_effect":
        return "ensure_clip_effect"
    if tool == "set_track_matte":
        return "apply_track_matte_component"
    if tool == "set_matte_effect":
        return "apply_set_matte_effect"
    if tool.startswith("set_") and tool.endswith("_effect"):
        return "apply_" + tool[len("set_") :]
    return tool


def _keyframe_rows_to_columns(rows: list[dict[str, Any]]) -> dict[str, Any]:
    columns: dict[str, Any] = {
        "timeSeconds": [row.get("timeSeconds") for row in rows],
        "values": [copy.deepcopy(row.get("value")) for row in rows],
    }
    auxiliary = (
        "interpolation",
        "spatialInterpolation",
        "inVelocity",
        "outVelocity",
        "inInfluence",
        "outInfluence",
    )
    for name in auxiliary:
        values = [copy.deepcopy(row.get(name)) for row in rows]
        if not any(value is not None for value in values):
            continue
        first = values[0]
        columns[name] = first if all(value == first for value in values) else values
    return columns


def _keyframe_columns_to_rows(columns: dict[str, Any]) -> list[dict[str, Any]]:
    times = columns.get("timeSeconds")
    values = columns.get("values")
    # Opt-in repair (CREATIVE_LENIENT_KEYFRAMES=1, 2026-11-02): model outputs sometimes carry one extra
    # value or a per-dimension velocity vector. Truncate to the shared keyframe count (>= 2) and drop
    # mis-sized easing columns so the renderer uses its defaults, instead of failing the whole film.
    import os
    lenient = os.environ.get("CREATIVE_LENIENT_KEYFRAMES") == "1"
    if lenient and isinstance(times, list) and isinstance(values, list) and len(times) != len(values) \
            and min(len(times), len(values)) >= 2:
        count = min(len(times), len(values))
        times, values = times[:count], values[:count]
    if not isinstance(times, list) or not isinstance(values, list) or len(times) != len(values):
        raise ValueError("keyframe columns require equal-length timeSeconds and values arrays")
    auxiliary = (
        "interpolation",
        "spatialInterpolation",
        "inVelocity",
        "outVelocity",
        "inInfluence",
        "outInfluence",
    )
    rows: list[dict[str, Any]] = []
    for index, (time_seconds, value) in enumerate(zip(times, values)):
        row = {"timeSeconds": time_seconds, "value": copy.deepcopy(value)}
        for name in auxiliary:
            encoded = columns.get(name)
            if isinstance(encoded, list):
                if len(encoded) != len(times):
                    if not lenient:
                        raise ValueError(f"keyframe column {name} has the wrong length")
                    if name in ("interpolation", "spatialInterpolation") and encoded:
                        encoded = encoded[min(index, len(encoded) - 1)]
                    else:
                        continue
                else:
                    encoded = encoded[index]
            if encoded is not None:
                row[name] = copy.deepcopy(encoded)
        rows.append(row)
    return rows


def _is_keyframe_columns(value: Any) -> bool:
    return isinstance(value, dict) and isinstance(value.get("timeSeconds"), list) and isinstance(
        value.get("values"), list
    )


def _timeline_args(args: dict[str, Any], clip_id: str) -> dict[str, Any]:
    start = float(args.get("startTimeSeconds") or 0.0)
    source_in = float(args.get("sourceInSeconds") or 0.0)
    source_out_value = args.get("sourceOutSeconds")
    if source_out_value is None:
        source_out = source_in + float(args.get("durationSeconds") or 0.0)
    else:
        source_out = float(source_out_value)
    end_value = args.get("endTimeSeconds")
    if end_value is None:
        duration = args.get("durationSeconds")
        if duration is None:
            duration = max(0.0, source_out - source_in)
        end_value = start + float(duration)
    result: dict[str, Any] = {
        "clipId": clip_id,
        "trackIndex": int(args.get("trackIndex") or 0),
        "startTimeSeconds": start,
        "endTimeSeconds": float(end_value),
        "sourceInSeconds": source_in,
        "sourceOutSeconds": source_out,
    }
    return result


def canonical_call_to_refine(
    call: dict[str, Any],
    *,
    clip_id: str | None = None,
) -> dict[str, Any] | None:
    """Convert one canonical reconstruction call to the refine protocol.

    ``clip_id`` is useful when the insertion call uses implicit bindings and
    therefore does not contain its allocated ID.  Data generation should pass
    the ID read from the post-insertion project-state metadata.
    """

    tool = str(call.get("tool") or call.get("name") or "")
    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    resolved_clip_id = clip_id or clip_id_from_alias(args.get("clipAlias"))

    if tool in {"create_clip_from_project_item", "insert_graphic_clip"}:
        if not resolved_clip_id:
            raise ValueError("clip_id is required to refine an implicitly created clip")
        return {"tool": "set_clip_timeline", "args": _timeline_args(args, resolved_clip_id)}

    refine_tool = canonical_tool_to_refine(tool)
    if refine_tool is None:
        return None
    if not resolved_clip_id:
        raise ValueError(f"{tool} is missing a target clip ID")

    converted_args = {
        key: copy.deepcopy(value)
        for key, value in args.items()
        if key not in {"clipAlias", "componentAlias", "keyframesByProperty"}
    }
    converted_args["clipId"] = resolved_clip_id

    keyframes = args.get("keyframesByProperty")
    if isinstance(keyframes, dict):
        for property_name, rows in keyframes.items():
            if isinstance(rows, list):
                converted_args[property_name] = _keyframe_rows_to_columns(rows)

    if tool == "ensure_clip_effect":
        for property_name, value in list(converted_args.items()):
            if isinstance(value, dict) and isinstance(value.get("keyframes"), list):
                converted_args[property_name] = _keyframe_rows_to_columns(value["keyframes"])

    # Keep the target operand first for stable, readable training targets.
    ordered_args = {"clipId": converted_args.pop("clipId")}
    ordered_args.update(converted_args)
    return {"tool": refine_tool, "args": ordered_args}


def refine_call_to_canonical(call: dict[str, Any]) -> dict[str, Any]:
    """Adapt a model-facing refine call for the existing state executor."""

    tool = str(call.get("tool") or call.get("name") or "")
    args = copy.deepcopy(call.get("args") if isinstance(call.get("args"), dict) else {})
    clip_alias = clip_alias_from_id(args.pop("clipId", None) or args.get("clipAlias"))
    if clip_alias is not None:
        args["clipAlias"] = clip_alias

    if tool == "set_clip_timeline":
        return {"tool": tool, "args": args}

    canonical_tool = refine_tool_to_canonical(tool)
    inline_keyframes: dict[str, list[dict[str, Any]]] = {}
    structural = {"clipAlias", "matchName", "displayName", "variant", "mediaType"}
    for name, value in list(args.items()):
        if name in structural or not _is_keyframe_columns(value):
            continue
        rows = _keyframe_columns_to_rows(value)
        if canonical_tool == "ensure_clip_effect":
            args[name] = {"keyframes": rows}
        else:
            inline_keyframes[name] = rows
            args.pop(name)
    if inline_keyframes:
        args["keyframesByProperty"] = inline_keyframes
    return {"tool": canonical_tool, "args": args}

"""L1 view of a v3, time-converted project state for model prompts.

The input is already a compact prompt state.  Media kinds and intrinsic sizes
must come from project metadata; a file name is never used to infer either.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping


STATE_FORMAT = "l1-slim-20261026"
SOURCE_KINDS = {"image", "video", "audio", "text", "sequence", "color_matte", "adjustment", "other"}
KIND_ALIASES = {
    "graphic": "text", "text_graphic": "text", "sequence_render": "sequence",
    "adjustment_layer": "adjustment", "generated_item": "other", "generated": "other",
}
# Only defaults established by the executor/schema may be entered here.
EFFECT_PARAMETER_DEFAULTS: dict[str, dict[str, Any]] = {}
OPACITY_DEFAULTS = {"opacity": 100, "blendMode": "normal"}
MOTION_DEFAULTS = {"position": [0.5, 0.5], "anchorPoint": [0.5, 0.5], "rotation": 0}


def _has_keyframes(value: Any) -> bool:
    if isinstance(value, dict):
        if "keyframes" in value or "timeSeconds" in value:
            return True
        return any(_has_keyframes(child) for child in value.values())
    if isinstance(value, list):
        return any(_has_keyframes(child) for child in value)
    return False


def _is_default_opacity(properties: dict) -> bool:
    return (
        not _has_keyframes(properties)
        and all(key in OPACITY_DEFAULTS and value == OPACITY_DEFAULTS[key]
                for key, value in properties.items())
    )


def _is_identity_motion(properties: dict, source_size: tuple[float, float] | None,
                        canvas_size: tuple[float, float]) -> bool:
    if not source_size or not canvas_size[0] or not canvas_size[1] or _has_keyframes(properties):
        return False
    expected = [round(source_size[0] / canvas_size[0], 4),
                round(source_size[1] / canvas_size[1], 4)]
    if any(abs(float(a) - b) > 0.0001 for a, b in zip(properties.get("size", []), expected)):
        return False
    if len(properties.get("size", [])) != 2:
        return False
    return all(key in MOTION_DEFAULTS | {"size": expected}
               and (value == (MOTION_DEFAULTS | {"size": expected})[key])
               for key, value in properties.items())


def _source_kind(item: dict, item_kinds: Mapping[str, str], clip: dict) -> str:
    if item.get("is_sequence"):
        return "sequence"
    generated = item.get("generated_type")
    if generated:
        kind = KIND_ALIASES.get(str(generated).lower(), str(generated).lower())
        return kind if kind in SOURCE_KINDS else "other"
    raw = item_kinds.get(item.get("node_id"), "other")
    kind = KIND_ALIASES.get(str(raw).lower(), str(raw).lower())
    if kind == "other" and any(
        str(component.get("component", "")).lower() == "graphic_text_layer"
        for component in clip.get("components", [])
    ):
        return "text"
    return kind if kind in SOURCE_KINDS else "other"


def _slim_component(component: dict, source_size: tuple[float, float] | None,
                    canvas_size: tuple[float, float]) -> dict | None:
    result = copy.deepcopy(component)
    result.pop("disabled", None) if result.get("disabled") is False else None
    name = str(result.get("component", "")).lower()
    properties = result.get("properties")
    if not isinstance(properties, dict):
        return result
    if (name == "opacity" and _is_default_opacity(properties)
            and not result.get('subcomponents') and not result.get('internal_properties')):
        return None
    if name == "motion" and _is_identity_motion(properties, source_size, canvas_size):
        return None
    defaults = EFFECT_PARAMETER_DEFAULTS.get(name, {})
    for key, default in defaults.items():
        if properties.get(key) == default:
            properties.pop(key)
    return result


def slim_state_for_prompt_l1(
    state: dict,
    *,
    item_kinds: Mapping[str, str] | None = None,
    source_sizes: Mapping[str, tuple[float, float]] | None = None,
    sequence_duration_seconds: float | None = None,
) -> dict:
    """Return an L1 copy, retaining all local IDs and original track indices.

    ``item_kinds`` and ``source_sizes`` are keyed by the encoded project item
    node_id as it appears in this exact state.  Unknown kinds become ``other``;
    unknown intrinsic sizes prevent Motion omission.
    """
    result = copy.deepcopy(state)
    item_kinds = item_kinds or {}
    source_sizes = source_sizes or {}
    project = result["project"]
    project.pop("root_item", None)
    project.pop("name", None)
    active_seen = False
    for sequence in project.get("sequences", []):
        sequence["frame_size"] = {key: sequence["frame_size"][key]
                                  for key in ("width", "height")}
        sequence.get("project_item", {}).pop("name", None)
        if sequence_duration_seconds is not None and (
            "sequence:" + str(sequence.get("project_item", {}).get("node_id"))
        ) == project.get("active_sequence_alias"):
            sequence["sequence_duration_seconds"] = sequence_duration_seconds
            active_seen = True
        canvas = (float(sequence["frame_size"]["width"]),
                  float(sequence["frame_size"]["height"]))
        for track_key in ("video_tracks", "audio_tracks"):
            tracks = sequence.get(track_key, [])
            sequence["video_track_count" if track_key == "video_tracks" else "audio_track_count"] = len(tracks)
            retained = []
            for track in tracks:
                if not track.get("clips") and not track.get("transitions"):
                    continue
                trimmed = {"index": track["index"]}
                for field in ("clips", "transitions"):
                    if field in track:
                        trimmed[field] = track[field]
                for clip in trimmed.get("clips", []):
                    clip.pop("kind", None)
                    clip.pop("media_type", None)
                    if clip.get("disabled") is False:
                        clip.pop("disabled")
                    item = clip.get("project_item")
                    if not isinstance(item, dict):
                        item = {}
                        clip["project_item"] = item
                    if item.get("name") == clip.get("name"):
                        item.pop("name")
                    item["source_kind"] = _source_kind(item, item_kinds, clip)
                    item.pop("is_sequence", None)
                    item.pop("generated_type", None)
                    node_id = item.get("node_id")
                    components = clip.get("components")
                    if isinstance(components, list):
                        clip["components"] = [slim for component in components
                            if (slim := _slim_component(component, source_sizes.get(node_id), canvas)) is not None]
                retained.append(trimmed)
            sequence[track_key] = retained
    if sequence_duration_seconds is not None and not active_seen:
        raise ValueError("active sequence missing from project.sequences")
    return result

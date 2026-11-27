#!/usr/bin/env python3
"""Normalize model-facing Premiere effect enums and execution values."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable


MAPPING_PATH = Path(__file__).with_name("premiere_effect_value_mappings_v1.json")


@lru_cache(maxsize=1)
def load_effect_value_mappings() -> dict[str, Any]:
    payload = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
    effects = payload.get("effects")
    if not isinstance(effects, dict):
        raise ValueError(f"effect mapping file has no effects object: {MAPPING_PATH}")
    return payload


def effect_mapping(name: str) -> dict[str, Any]:
    effect = load_effect_value_mappings()["effects"].get(name)
    if not isinstance(effect, dict):
        raise KeyError(f"unknown effect mapping: {name}")
    return effect


def _semantic_value(value: Any, *, effect: str, reverse_key: str, modes_key: str = "modes") -> str:
    mapping = effect_mapping(effect)
    modes = mapping.get(modes_key)
    if isinstance(value, str) and isinstance(modes, dict) and value in modes:
        return value
    if isinstance(value, bool):
        raise ValueError(f"{effect} enum cannot be boolean: {value!r}")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    semantic = (mapping.get(reverse_key) or {}).get(str(value))
    if not isinstance(semantic, str):
        raise ValueError(f"unmapped {effect} execution value: {value!r}")
    return semantic


def _execution_value(value: Any, *, effect: str, forward_key: str) -> int:
    mapping = effect_mapping(effect)
    if isinstance(value, bool):
        raise ValueError(f"{effect} semantic value cannot be boolean: {value!r}")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    forward_mapping = mapping.get(forward_key) or {}
    if isinstance(value, int):
        # Older checkpoints emit Premiere's mapped enum directly. Accept only
        # known execution values so compact semantic outputs remain validated.
        if value in forward_mapping.values():
            return value
        raise ValueError(f"unmapped {effect} execution value: {value!r}")
    if not isinstance(value, str):
        raise ValueError(f"{effect} model value must be a semantic string: {value!r}")
    execution = forward_mapping.get(value)
    if not isinstance(execution, int):
        raise ValueError(f"unmapped {effect} semantic value: {value!r}")
    return execution


def blend_mode_to_semantic(value: Any) -> str:
    return _semantic_value(
        value,
        effect="opacity_blend_mode",
        reverse_key="controlValueToSemantic",
    )


def blend_mode_to_execution(value: Any) -> int:
    return _execution_value(
        value,
        effect="opacity_blend_mode",
        forward_key="semanticToControlValue",
    )


def transform_sampling_to_semantic(value: Any) -> str:
    return _semantic_value(
        value,
        effect="transform_sampling",
        reverse_key="valueToSemantic",
    )


def transform_sampling_to_execution(value: Any) -> int:
    return _execution_value(
        value,
        effect="transform_sampling",
        forward_key="semanticToValue",
    )


def track_matte_composite_to_semantic(value: Any) -> str:
    mapping = effect_mapping("track_matte_key")
    modes = ((mapping.get("properties") or {}).get("compositeUsing") or {}).get("modes")
    if isinstance(value, str) and isinstance(modes, dict) and value in modes:
        return value
    if isinstance(value, bool):
        raise ValueError(f"track_matte_key enum cannot be boolean: {value!r}")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    semantic = (mapping.get("compositeUsingValueToSemantic") or {}).get(str(value))
    if not isinstance(semantic, str):
        raise ValueError(f"unmapped track_matte_key composite value: {value!r}")
    return semantic


def track_matte_composite_to_execution(value: Any) -> int:
    return _execution_value(
        value,
        effect="track_matte_key",
        forward_key="semanticToCompositeUsingValue",
    )


def ramp_shape_to_semantic(value: Any) -> str:
    mapping = effect_mapping("legacy_gradient_ramp")
    modes = ((mapping.get("properties") or {}).get("rampShape") or {}).get("modes")
    if isinstance(value, str) and isinstance(modes, dict) and value in modes:
        return value
    if isinstance(value, bool):
        raise ValueError(f"legacy_gradient_ramp enum cannot be boolean: {value!r}")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    semantic = (mapping.get("rampShapeValueToSemantic") or {}).get(str(value))
    if not isinstance(semantic, str):
        raise ValueError(f"unmapped legacy_gradient_ramp shape value: {value!r}")
    return semantic


def ramp_shape_to_execution(value: Any) -> int:
    return _execution_value(
        value,
        effect="legacy_gradient_ramp",
        forward_key="semanticToRampShapeValue",
    )


def track_matte_reference_to_index(value: Any, video_tracks: list[dict[str, Any]] | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"track matte reference cannot be boolean: {value!r}")
    if isinstance(value, str):
        try:
            value = int(value)
        except ValueError as error:
            raise ValueError(f"track matte reference must be a track id: {value!r}") from error
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if value in (-1, 4_294_967_295):
        return None
    if not isinstance(value, int):
        raise ValueError(f"track matte reference must be an integer track id: {value!r}")
    for fallback_index, track in enumerate(video_tracks or []):
        if not isinstance(track, dict):
            continue
        if track.get("id") == value:
            index = track.get("index", fallback_index)
            if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
                return index
            raise ValueError(f"track id {value} has invalid zero-based index: {index!r}")
    # Some legacy reconstruction sidecars already store Premiere's displayed
    # one-based track number instead of the parsed project track ID. Only use
    # this compatibility path when no ID matches, so real IDs remain
    # authoritative when the two namespaces overlap.
    if 1 <= value <= len(video_tracks or []):
        return value - 1
    # A few source projects retain a matte selector after the referenced track
    # was deleted. The effect cannot resolve that selector in Premiere either,
    # so expose the mapping file's normalized "none" value instead of inventing
    # a valid track.
    return None


def track_matte_index_to_execution(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"matteVideoTrackIndex must be a non-negative integer or null: {value!r}")
    return value + 1


def map_keyframe_values(
    keyframes: list[dict[str, Any]] | None,
    mapper: Callable[[Any], Any],
) -> list[dict[str, Any]] | None:
    if not keyframes:
        return keyframes
    mapped: list[dict[str, Any]] = []
    for keyframe in keyframes:
        cloned = dict(keyframe)
        if "value" in cloned:
            cloned["value"] = mapper(cloned["value"])
        mapped.append(cloned)
    return mapped


def semantic_literals_for_tokenizer() -> list[str]:
    effects = load_effect_value_mappings()["effects"]
    values: set[str] = set()
    values.update((effects["opacity_blend_mode"].get("modes") or {}).keys())
    values.update((effects["transform_sampling"].get("modes") or {}).keys())
    values.update(
        (
            ((effects["track_matte_key"].get("properties") or {}).get("compositeUsing") or {}).get("modes")
            or {}
        ).keys()
    )
    values.update(
        (
            ((effects["legacy_gradient_ramp"].get("properties") or {}).get("rampShape") or {}).get("modes")
            or {}
        ).keys()
    )
    return sorted(values)

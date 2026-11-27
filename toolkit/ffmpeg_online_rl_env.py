#!/usr/bin/env python3
"""Online RL environment backed by the Premiere-state FFmpeg renderer.

The environment is intentionally independent from a particular trainer.  A
rollout worker supplies atomic Premiere tool calls and receives a rendered
video observation plus semantic/visual reward components.  Every transition is
written to disk so that GRPO/PPO training can consume a stable, auditable
trajectory rather than invoking FFmpeg inside the optimizer process.
"""

from __future__ import annotations

from keyframe_interpolation import interpolation_code

import argparse
import copy
import json
import math
import re
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

from atomic_tool_call_converter import PROMOTED_TYPED_EFFECTS, convert_tool_call_sequence_to_atomic_v1
from implicit_tool_call_bindings import complete_implicit_create_bindings
from premiere_refine_tool_contract import refine_call_to_canonical
import v2_geometry_execution as v2_geometry
from tool_reward.semantic_reward import (
    load_reward_config,
    normalize_tool_calls,
    score_tool_call_pair,
)
from render_premiere_state_with_ffmpeg import PremiereRenderer
from renderer_legacy_effects import EFFECTS as LEGACY_EFFECT_FIELDS

try:
    import numpy as np
except ImportError:  # pragma: no cover - the SSIM fallback remains usable.
    np = None


REWARD_VERSION = "ffmpeg-online-rl-v1"
TICKS_PER_SECOND = 254_016_000_000
TRAINING_MEDIA_PROFILE = "qwen-omni-training-v1"

# Training-export property order, not the model's JSON argument order. Some
# promoted effects (notably Lens Distortion) are absent from the legacy table.
TYPED_EFFECT_FIELDS = {
    spec["tool"]: tuple(name for name, _labels in spec["params"])
    for spec in PROMOTED_TYPED_EFFECTS.values()
}
TYPED_EFFECT_FIELDS.update({tool: fields for tool, (_match, fields) in LEGACY_EFFECT_FIELDS.items()})


EFFECT_SPECS: dict[str, tuple[str, str, tuple[tuple[str, str, Any], ...]]] = {
    "apply_linear_wipe_effect": (
        "AE.ADBE Linear Wipe", "Linear Wipe",
        (("transitionCompletion", "Transition Completion", 0),
         ("wipeAngle", "Wipe Angle", 0),
         ("feather", "Feather", 0)),
    ),
    "apply_track_matte_component": (
        "AE.ADBE Legacy Key Track Matte",
        "Track Matte Key",
        (
            ("matteVideoTrackIndex", "Matte", 0),
            ("compositeUsing", "Composite Using", "alpha"),
            ("reverse", "Reverse", False),
        ),
    ),
    "apply_tint_effect": (
        "AE.ADBE Tint",
        "Tint",
        (
            ("mapBlackTo", "Map Black To", "#000000"),
            ("mapWhiteTo", "Map White To", "#FFFFFF"),
            ("amountToTint", "Amount to Tint", 100),
        ),
    ),
    "apply_ramp_effect": (
        "AE.ADBE Ramp",
        "Gradient Ramp",
        (
            ("startPoint", "Start of Ramp", [0.5, 0.0]),
            ("startColor", "Start Color", "#000000"),
            ("endPoint", "End of Ramp", [0.5, 1.0]),
            ("endColor", "End Color", "#FFFFFF"),
            ("rampShape", "Ramp Shape", "linear"),
            ("rampScatter", "Ramp Scatter", 0),
            ("blendWithOriginal", "Blend With Original", 0),
        ),
    ),
    "apply_crop_effect": (
        "AE.ADBE AECrop",
        "Crop",
        (
            ("left", "Left", 0),
            ("top", "Top", 0),
            ("right", "Right", 0),
            ("bottom", "Bottom", 0),
            ("zoom", "Zoom", False),
            ("edgeFeather", "Edge Feather", 0),
        ),
    ),
    "apply_block_dissolve_effect": (
        "AE.ADBE Block Dissolve",
        "Block Dissolve",
        (
            ("transitionCompletion", "Transition Completion", 0),
            ("blockWidth", "Block Width", 10),
            ("blockHeight", "Block Height", 10),
            ("feather", "Feather", 0),
        ),
    ),
    "apply_drop_shadow_effect": (
        "AE.ADBE Drop Shadow",
        "Drop Shadow",
        (
            ("shadowColor", "Shadow Color", "#000000"),
            ("opacity", "Opacity", 50),
            ("direction", "Direction", 135),
            ("distance", "Distance", 5),
            ("softness", "Softness", 0),
            ("shadowOnly", "Shadow Only", False),
        ),
    ),
    "apply_set_matte_effect": (
        "AE.ADBE Set Matte2",
        "Set Matte",
        (
            ("matteReference", "Take Matte From Layer", 0),
            ("useForMatte", "Use For Matte", 0),
            ("ifLayerSizesDiffer", "If Layer Sizes Differ", False),
        ),
    ),
    "apply_transform_effect": (
        "AE.ADBE Geometry2",
        "Transform",
        (
            ("anchorPoint", "Anchor Point", [0.5, 0.5]),
            ("position", "Position", [0.5, 0.5]),
            ("scaleHeight", "Scale Height", 100),
            ("scaleWidth", "Scale Width", 100),
            ("skew", "Skew", 0),
            ("skewAxis", "Skew Axis", 0),
            ("rotation", "Rotation", 0),
            ("opacity", "Opacity", 100),
            ("shutterAngle", "Shutter Angle", 0),
            ("sampling", "Sampling", 0),
        ),
    ),
}


# Typed effect tools encode a real Premiere component even when the FFmpeg
# renderer does not implement that component's pixels.  State simulation and
# pixel rendering are separate capabilities: the simulator must retain the
# canonical component identity so terminal-state scoring can compare the
# model action with ground truth, while the renderer may warn and skip it.
TYPED_EFFECT_COMPONENT_IDENTITIES: dict[str, tuple[str, str]] = {
    "apply_basic_3d_effect": ("AE.ADBE Basic 3D", "Basic 3D"),
    "apply_bevel_alpha_effect": ("AE.ADBE Bevel Alpha", "Bevel Alpha"),
    "apply_brightness_contrast_effect": (
        "AE.ADBE Brightness & Contrast 2",
        "Brightness & Contrast",
    ),
    "apply_color_balance_effect": ("PR.ADBE Color Balance", "Color Balance"),
    "apply_color_replace_effect": ("PR.ADBE Color Replace", "Color Replace"),
    "apply_corner_pin_effect": ("AE.ADBE Corner Pin", "Corner Pin"),
    "apply_fast_blur_effect": ("AE.ADBE Fast Blur", "Fast Blur"),
    "apply_four_color_gradient_effect": (
        "AE.ADBE 4ColorGradient",
        "4-Color Gradient",
    ),
    "apply_gaussian_blur_effect": ("AE.ADBE Gaussian Blur 2", "Gaussian Blur"),
    "apply_hls_color_balance_effect": (
        "AE.ADBE Color Balance (HLS)",
        "Color Balance (HLS)",
    ),
    "apply_invert_effect": ("AE.ADBE Invert", "Invert"),
    "apply_lens_distortion_effect": (
        "PR.ADBE Lens Distortion",
        "Lens Distortion",
    ),
    "apply_linear_wipe_effect": ("AE.ADBE Linear Wipe", "Linear Wipe"),
    "apply_luma_curve_effect": ("AE.ADBE Luma Curve", "Luma Curve"),
    "apply_luma_key_effect": ("AE.ADBE Legacy Key Luma", "Luma Key"),
    "apply_lumetri_effect": ("AE.ADBE Lumetri", "Lumetri Color"),
    "apply_mirror_effect": ("AE.ADBE Mirror", "Mirror"),
    "apply_mosaic_effect": ("AE.ADBE Mosaic", "Mosaic"),
    "apply_motion_blur_effect": ("AE.ADBE Motion Blur", "Directional Blur"),
    "apply_noise_effect": ("AE.ADBE Noise", "Noise"),
    "apply_offset_effect": ("AE.ADBE Offset", "Offset"),
    "apply_posterize_effect": ("AE.ADBE Posterize", "Posterize"),
    "apply_posterize_time_effect": (
        "AE.ADBE Posterize Time",
        "Posterize Time",
    ),
    "apply_procamp_effect": ("AE.ADBE ProcAmp", "ProcAmp"),
    "apply_roughen_edges_effect": ("AE.ADBE Roughen Edges", "Roughen Edges"),
    "apply_turbulent_displace_effect": (
        "AE.ADBE Turbulent Displace",
        "Turbulent Displace",
    ),
    "apply_ultra_key_effect": ("AE.ADBE Ultra Key", "Ultra Key"),
    "apply_venetian_blinds_effect": (
        "AE.ADBE Venetian Blinds",
        "Venetian Blinds",
    ),
    "apply_wave_warp_effect": ("AE.ADBE Wave Warp", "Wave Warp"),
}


def seconds_payload(value: float) -> dict[str, Any]:
    value = float(value)
    return {
        "seconds": value,
        "ticks": str(int(round(value * TICKS_PER_SECOND))),
    }


def alias_node_id(alias: Any) -> str | None:
    if not isinstance(alias, str) or not alias:
        return None
    return alias.rsplit(":", 1)[-1]


def component_index_from_alias(alias: Any) -> int | None:
    if not isinstance(alias, str):
        return None
    match = re.match(r"^component:[^:]+:(-?\d+):", alias)
    return int(match.group(1)) if match else None


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def payload_seconds(value: Any, default: float = 0.0) -> float:
    if isinstance(value, dict):
        value = value.get("seconds", default)
    return safe_float(value, default)


def sequence_alias(sequence: dict[str, Any]) -> str:
    node_id = str((sequence.get("project_item") or {}).get("node_id") or "")
    return f"sequence:{node_id}" if node_id else f"sequence-name:{sequence.get('name') or ''}"


def empty_renderable_state(
    state: dict[str, Any],
    *,
    empty_sequences: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Retain project/media metadata while removing selected timelines.

    ``empty_sequences=None`` keeps the original whole-project reset behavior.
    Core-sequence rollout passes an exact alias and therefore preserves the GT
    content of nested/leaf sequences referenced by the target composition.
    """
    result = copy.deepcopy(state)
    selectors = {str(value) for value in empty_sequences or []}
    selector_nodes = {value.rsplit(":", 1)[-1] for value in selectors}
    for sequence in (result.get("project") or {}).get("sequences") or []:
        item = sequence.get("project_item") or {}
        values = {
            str(sequence.get("name") or ""),
            str(sequence.get("sequence_id") or ""),
            str(item.get("node_id") or ""),
            sequence_alias(sequence),
        }
        should_empty = empty_sequences is None or bool(values & (selectors | selector_nodes))
        if not should_empty:
            continue
        for track_key in ("video_tracks", "audio_tracks"):
            for track in sequence.get(track_key) or []:
                track["clips"] = []
                track.pop("transitions", None)
        sequence["markers"] = []
    return result


def keyframe_payload(frame: dict[str, Any]) -> dict[str, Any]:
    curve: dict[str, Any] = {}
    interpolation = frame.get("interpolation")
    if interpolation is not None:
        try:
            curve["interpolation"] = int(interpolation_code(interpolation))
        except (TypeError, ValueError):
            curve["interpolation"] = interpolation
    for source, target in (
        ("spatialInterpolation", "spatial_interpolation"),
        ("inVelocity", "in_velocity"),
        ("inInfluence", "in_influence"),
        ("outVelocity", "out_velocity"),
        ("outInfluence", "out_influence"),
    ):
        if frame.get(source) is not None:
            curve[target] = copy.deepcopy(frame[source])
    return {
        "time": seconds_payload(safe_float(frame.get("timeSeconds"))),
        "value": copy.deepcopy(frame.get("value")),
        **({"curve": curve} if curve else {}),
    }


def property_payload(
    index: int,
    display_name: str,
    value: Any,
    keyframes: Any = None,
) -> dict[str, Any]:
    result = {
        "index": index,
        "display_name": display_name,
        "value": copy.deepcopy(value),
    }
    if isinstance(keyframes, dict):
        times = keyframes.get("timeSeconds")
        values = keyframes.get("values")
        if isinstance(times, list) and isinstance(values, list) and len(times) == len(values):
            rows = [
                {"timeSeconds": times[index], "value": values[index]}
                for index in range(len(times))
            ]
            for key, encoded in keyframes.items():
                if key in {"timeSeconds", "values"}:
                    continue
                if isinstance(encoded, list):
                    if len(encoded) != len(rows):
                        continue
                    for index, value in enumerate(encoded):
                        rows[index][key] = copy.deepcopy(value)
                else:
                    for row in rows:
                        row[key] = copy.deepcopy(encoded)
            keyframes = rows
    if isinstance(keyframes, list) and keyframes:
        result["keyframes"] = [
            keyframe_payload(frame) for frame in keyframes if isinstance(frame, dict)
        ]
    return result


def component_by_match_name(clip: dict[str, Any], match_name: str) -> dict[str, Any] | None:
    return next(
        (item for item in clip.get("components") or [] if item.get("match_name") == match_name),
        None,
    )


def semantic_blend_mode(value: Any) -> Any:
    if value in (None, "normal", "Normal"):
        return 18
    return value


def semantic_track_matte_mode(value: Any) -> Any:
    if isinstance(value, str):
        return 1 if "luma" in value.lower() else 0
    return value


def semantic_ramp_shape(value: Any) -> Any:
    if isinstance(value, str):
        return 1 if value.lower() in {"radial", "radial_ramp"} else 0
    return value


def text_source_payload(document: dict[str, Any]) -> dict[str, Any]:
    def style_item(value: Any) -> dict[str, Any]:
        return {"value": copy.deepcopy(value)}

    raw_style = document.get("styleRuns")
    style: dict[str, Any] = copy.deepcopy(raw_style) if isinstance(raw_style, dict) else {}
    mapping = {
        "fontName": "font_name",
        "fontSize": "font_size",
        "fillColor": "fill_color",
        "strokeColor": "stroke_color",
        "strokeWidth": "stroke_width",
        "tracking": "tracking",
        "fauxBold": "faux_bold",
        "fauxItalic": "faux_italic",
    }
    for source, target in mapping.items():
        if document.get(source) is not None:
            style[target] = style_item(document[source])
    if "fill_visible" not in style:
        style["fill_visible"] = style_item(True)
    if "stroke_visible" not in style:
        width = safe_float(document.get("strokeWidth"), 0.0)
        style["stroke_visible"] = style_item(width > 0)
    return {
        "text": str(document.get("text") or ""),
        "alignment": document.get("alignment"),
        "leading": document.get("leading"),
        "text_mode": document.get("textMode"),
        "text_mode_source": document.get("textModeSource"),
        "style": style,
    }


def repair_legacy_atomic_calls(
    original_calls: list[dict[str, Any]],
    atomic_calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Recover legacy matte selectors that need sequence track metadata.

    The atomic converter normally resolves a Premiere track ID through a
    per-sequence track table.  A multi-sequence replay has no single table to
    pass to it, while legacy snapshots commonly store the displayed one-based
    track number.  Direct atomic model output already contains a zero-based
    index and is left untouched.
    """
    legacy_matte_by_clip: dict[str, int] = {}
    for call in original_calls:
        if str(call.get("tool") or call.get("name") or "") != "apply_clip_component_snapshot":
            continue
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        snapshot = args.get("componentSnapshot")
        if not isinstance(snapshot, dict) or snapshot.get("matchName") != "AE.ADBE Legacy Key Track Matte":
            continue
        clip_alias = args.get("clipAlias")
        props = snapshot.get("properties") or []
        value = props[0].get("value") if props and isinstance(props[0], dict) else None
        if isinstance(clip_alias, str) and isinstance(value, (int, float)) and not isinstance(value, bool):
            legacy_matte_by_clip[clip_alias] = max(0, int(value) - 1)
    repaired = copy.deepcopy(atomic_calls)
    for call in repaired:
        if call.get("tool") != "apply_track_matte_component":
            continue
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        if args.get("matteVideoTrackIndex") is None:
            clip_alias = args.get("clipAlias")
            if isinstance(clip_alias, str) and clip_alias in legacy_matte_by_clip:
                args["matteVideoTrackIndex"] = legacy_matte_by_clip[clip_alias]
    return repaired


class RenderablePremiereState:
    """Apply atomic tool calls to a renderer-compatible exported state."""

    def __init__(
        self,
        template_state: dict[str, Any],
        *,
        empty: bool = True,
        empty_sequences: Iterable[str] | None = None,
    ) -> None:
        self.template_state = copy.deepcopy(template_state)
        self.empty_sequences = tuple(empty_sequences) if empty_sequences is not None else None
        self.state = (
            empty_renderable_state(template_state, empty_sequences=self.empty_sequences)
            if empty
            else copy.deepcopy(template_state)
        )
        self.sequences_by_alias: dict[str, dict[str, Any]] = {}
        self.sequences_by_name: dict[str, dict[str, Any]] = {}
        self.project_items_by_alias: dict[str, dict[str, Any]] = {}
        self.clips_by_alias: dict[str, dict[str, Any]] = {}
        self.components_by_alias: dict[str, dict[str, Any]] = {}
        self.component_clip_alias: dict[str, str] = {}
        self.applied_counts: dict[str, int] = {}
        self.ignored_counts: dict[str, int] = {}
        self.ignored_reasons: list[dict[str, Any]] = []
        self.compatibility_events: list[dict[str, Any]] = []
        self._index_state()

    def _record(self, tool: str, applied: bool, reason: str | None = None) -> None:
        target = self.applied_counts if applied else self.ignored_counts
        target[tool] = target.get(tool, 0) + 1
        if not applied:
            self.ignored_reasons.append({"tool": tool, "reason": reason or "unsupported"})

    def _keyframes_by_property(
        self,
        tool: str,
        args: dict[str, Any],
    ) -> dict[str, Any] | None:
        value = args.get("keyframesByProperty")
        if value is None:
            return {}
        if not isinstance(value, dict):
            self._record(tool, False, "invalid_keyframes_by_property")
            return None
        return value

    def _index_state(self) -> None:
        project = self.state.get("project") or {}
        for sequence in project.get("sequences") or []:
            alias = sequence_alias(sequence)
            self.sequences_by_alias[alias] = sequence
            self.sequences_by_name[str(sequence.get("name") or "")] = sequence
            for track_key in ("video_tracks", "audio_tracks"):
                for track in sequence.get(track_key) or []:
                    for clip in track.get("clips") or []:
                        node_id = str(clip.get("node_id") or "")
                        if node_id:
                            self.clips_by_alias[f"clip:{node_id}"] = clip
                        self._remember_project_item(clip.get("project_item"))
        self._visit_project_item(project.get("root_item"))

    @staticmethod
    def _project_item_richness(item: dict[str, Any]) -> int:
        return (
            len(item)
            + 100 * bool(item.get("media_path"))
            + 100 * len(item.get("generated_components") or [])
            + 50 * bool(item.get("synthetic_spec"))
            + 20 * bool(item.get("generated_type"))
        )

    def _remember_project_item(self, item: Any) -> None:
        if not isinstance(item, dict):
            return
        node_id = str(item.get("node_id") or "")
        if not node_id:
            return
        aliases = (f"project-item:{node_id}", f"projectItem:{node_id}")
        existing = self.project_items_by_alias.get(aliases[0])
        if existing is not None and self._project_item_richness(existing) >= self._project_item_richness(item):
            return
        for alias in aliases:
            self.project_items_by_alias[alias] = item

    def _visit_project_item(self, item: Any) -> None:
        if not isinstance(item, dict):
            return
        self._remember_project_item(item)
        for child in item.get("children") or []:
            self._visit_project_item(child)

    def resolve_sequence(self, alias: Any, fallback_name: str | None = None) -> dict[str, Any] | None:
        if isinstance(alias, str):
            found = self.sequences_by_alias.get(alias)
            if found is not None:
                return found
            node_id = alias_node_id(alias)
            if node_id:
                found = self.sequences_by_alias.get(f"sequence:{node_id}")
                if found is not None:
                    return found
        if fallback_name:
            return self.sequences_by_name.get(fallback_name)
        return None

    @staticmethod
    def ensure_track(sequence: dict[str, Any], track_type: str, track_index: int) -> dict[str, Any]:
        key = "audio_tracks" if track_type == "audio" else "video_tracks"
        tracks = sequence.setdefault(key, [])
        while len(tracks) <= track_index:
            index = len(tracks)
            tracks.append(
                {
                    "index": index,
                    "id": index + 1,
                    "name": f"{'Audio' if key == 'audio_tracks' else 'Video'} {index + 1}",
                    "media_type": "Audio" if key == "audio_tracks" else "Video",
                    "clips": [],
                }
            )
        track = tracks[track_index]
        track.setdefault("clips", [])
        return track

    def _find_clip(self, args: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
        alias = args.get("clipAlias")
        if not isinstance(alias, str):
            component_alias = args.get("componentAlias")
            if isinstance(component_alias, str):
                alias = self.component_clip_alias.get(component_alias)
        return alias if isinstance(alias, str) else None, self.clips_by_alias.get(alias) if isinstance(alias, str) else None

    def _upsert_component(
        self,
        clip_alias: str,
        clip: dict[str, Any],
        component_alias: Any,
        match_name: str,
        display_name: str,
        properties: list[dict[str, Any]],
    ) -> dict[str, Any]:
        alias = str(component_alias or f"component:{clip_alias}:{match_name}")
        components = clip.setdefault("components", [])
        existing = self.components_by_alias.get(alias)
        if existing is None:
            existing = next(
                (item for item in components if item.get("match_name") == match_name),
                None,
            )
        payload = {
            "display_name": display_name,
            "match_name": match_name,
            "component_alias": alias,
            "properties": properties,
        }
        component_index = component_index_from_alias(alias)
        if component_index is not None:
            payload["index"] = component_index
        if existing is None:
            components.append(payload)
            existing = payload
        else:
            existing.update(payload)
        self.components_by_alias[alias] = existing
        self.component_clip_alias[alias] = clip_alias
        return existing

    def _create_clip(self, tool: str, args: dict[str, Any], default_sequence: str | None) -> bool:
        sequence = self.resolve_sequence(args.get("sequenceAlias") or default_sequence)
        if sequence is None:
            self._record(tool, False, "sequence_not_found")
            return False
        track_type = "audio" if str(args.get("trackType") or "video").lower() == "audio" else "video"
        if tool in {"insert_graphic_clip", "create_graphic_clip"}:
            track_type = "video"
        try:
            track_index = int(args.get("trackIndex") or 0)
        except (TypeError, ValueError):
            self._record(tool, False, "invalid_track_index")
            return False
        if track_index < 0:
            self._record(tool, False, "invalid_track_index")
            return False
        clip_alias = args.get("clipAlias")
        if not isinstance(clip_alias, str) or not clip_alias:
            self._record(tool, False, "missing_clip_alias")
            return False
        if clip_alias in self.clips_by_alias:
            self._record(tool, False, "duplicate_clip_alias")
            return False

        source_in = safe_float(args.get("sourceInSeconds"), 0.0)
        graphic_duration_from_end = (
            tool == "insert_graphic_clip"
            and args.get("durationSeconds") is None
            and args.get("endTimeSeconds") is not None
        )
        if args.get("durationSeconds") is not None:
            duration = max(0.0, safe_float(args.get("durationSeconds"), 0.0))
            source_out = source_in + duration
        elif graphic_duration_from_end:
            start = safe_float(args.get("startTimeSeconds"), 0.0)
            duration = max(0.0, safe_float(args.get("endTimeSeconds"), start) - start)
            source_out = source_in + duration
        else:
            source_out = safe_float(args.get("sourceOutSeconds"), source_in)
            duration = max(0.0, source_out - source_in)
        start = safe_float(args.get("startTimeSeconds"), 0.0)
        end = start + duration
        project_item = None
        if tool in {"create_clip_from_project_item", "insert_graphic_clip", "create_graphic_clip"}:
            alias = args.get("projectItemAlias") or args.get("sourceProjectItemAlias")
            if isinstance(alias, str):
                project_item = self.project_items_by_alias.get(alias)
                if project_item is None:
                    node_id = alias_node_id(alias)
                    project_item = self.project_items_by_alias.get(f"project-item:{node_id}")
            if project_item is None and tool == "create_clip_from_project_item":
                name = args.get("name")
                matches = [
                    item
                    for item in self.project_items_by_alias.values()
                    if isinstance(item, dict) and name and item.get("name") == name
                ]
                unique_matches = {str(item.get("node_id")): item for item in matches}
                if len(unique_matches) == 1:
                    project_item = next(iter(unique_matches.values()))
            if project_item is None and tool == "create_clip_from_project_item":
                self._record(tool, False, "project_item_not_found")
                return False
            if project_item is None:
                project_item = {
                    "name": args.get("name") or "Graphic",
                    "node_id": alias_node_id(alias) if isinstance(alias, str) else None,
                    "type": 1,
                    "media_path": "",
                    "is_sequence": False,
                    "is_offline": False,
                    "generated_type": "graphic_generated_item",
                    "generated_components": [],
                }

        clip = {
            "index": len(self.ensure_track(sequence, track_type, track_index)["clips"]),
            "kind": "clip",
            "name": args.get("name") or ((project_item or {}).get("name")) or "Graphic",
            "node_id": alias_node_id(clip_alias),
            "match_name": "",
            "media_type": "Audio" if track_type == "audio" else "Video",
            "type": 1,
            "disabled": bool(args.get("disabled", False)),
            "start": seconds_payload(start),
            "end": seconds_payload(end),
            "in_point": seconds_payload(source_in),
            "out_point": seconds_payload(source_out),
            "duration": seconds_payload(duration),
            "project_item": copy.deepcopy(project_item),
            "text_content": copy.deepcopy(args.get("textContent") or []),
            "components": [],
        }
        if track_type == "video":
            clip["frame_size"] = copy.deepcopy(sequence.get("frame_size") or {})
        track = self.ensure_track(sequence, track_type, track_index)
        track["clips"].append(clip)
        self.clips_by_alias[clip_alias] = clip
        if graphic_duration_from_end:
            self.compatibility_events.append({
                "code": "graphic_duration_from_end", "tool": tool,
                "clipAlias": clip_alias, "startTimeSeconds": start,
                "endTimeSeconds": end, "durationSeconds": duration,
            })
        self._record(tool, True)
        return True

    def _set_clip_timeline(self, tool: str, args: dict[str, Any]) -> bool:
        """Set track placement and source/timeline ranges for an existing clip."""

        clip_alias, clip = self._find_clip(args)
        if clip is None or clip_alias is None:
            self._record(tool, False, "clip_not_found")
            return False

        owner_sequence = None
        owner_track = None
        owner_track_key = None
        for sequence in (self.state.get("project") or {}).get("sequences") or []:
            for track_key in ("video_tracks", "audio_tracks"):
                for track in sequence.get(track_key) or []:
                    if any(item is clip for item in track.get("clips") or []):
                        owner_sequence = sequence
                        owner_track = track
                        owner_track_key = track_key
                        break
                if owner_track is not None:
                    break
            if owner_track is not None:
                break
        if owner_sequence is None or owner_track is None or owner_track_key is None:
            self._record(tool, False, "clip_track_not_found")
            return False

        start = safe_float(args.get("startTimeSeconds"), payload_seconds(clip.get("start")))
        end = safe_float(args.get("endTimeSeconds"), payload_seconds(clip.get("end"), start))
        source_in = safe_float(args.get("sourceInSeconds"), payload_seconds(clip.get("in_point")))
        source_out = safe_float(args.get("sourceOutSeconds"), payload_seconds(clip.get("out_point"), source_in))
        if end < start:
            self._record(tool, False, "timeline_end_before_start")
            return False
        if source_out < source_in:
            self._record(tool, False, "source_out_before_in")
            return False
        try:
            current_track_index = int(owner_track.get("index", 0))
            target_track_index = int(args.get("trackIndex", current_track_index))
        except (TypeError, ValueError):
            self._record(tool, False, "invalid_track_index")
            return False
        if target_track_index < 0:
            self._record(tool, False, "invalid_track_index")
            return False

        clip["start"] = seconds_payload(start)
        clip["end"] = seconds_payload(end)
        clip["in_point"] = seconds_payload(source_in)
        clip["out_point"] = seconds_payload(source_out)
        clip["duration"] = seconds_payload(end - start)

        if target_track_index != current_track_index:
            owner_track["clips"] = [item for item in owner_track.get("clips") or [] if item is not clip]
            target_type = "audio" if owner_track_key == "audio_tracks" else "video"
            target_track = self.ensure_track(owner_sequence, target_type, target_track_index)
            target_track.setdefault("clips", []).append(clip)
            for track in owner_sequence.get(owner_track_key) or []:
                for index, item in enumerate(track.get("clips") or []):
                    item["index"] = index

        self._record(tool, True)
        return True

    def _motion(self, tool: str, args: dict[str, Any]) -> bool:
        if v2_geometry.is_v2(args):
            return self._v2_geometry(tool, args)
        clip_alias, clip = self._find_clip(args)
        if clip is None or clip_alias is None:
            self._record(tool, False, "clip_not_found")
            return False
        values = (
            ("position", "Position", [0.5, 0.5]),
            ("scale", "Scale", 100),
            ("scaleWidth", "Scale Width", 100),
            ("uniformScale", "Uniform Scale", True),
            ("rotation", "Rotation", 0),
            ("anchorPoint", "Anchor Point", [0.5, 0.5]),
            ("antiFlicker", "Anti-flicker Filter", 0),
            ("cropLeft", "Crop Left", 0),
            ("cropTop", "Crop Top", 0),
            ("cropRight", "Crop Right", 0),
            ("cropBottom", "Crop Bottom", 0),
        )
        by_property = self._keyframes_by_property(tool, args)
        if by_property is None:
            return False
        props = [
            property_payload(index, display, args.get(name, default), by_property.get(name))
            for index, (name, display, default) in enumerate(values)
        ]
        self._upsert_component(
            clip_alias,
            clip,
            args.get("componentAlias"),
            "AE.ADBE Motion",
            "Motion",
            props,
        )
        self._record(tool, True)
        return True

    def _opacity(self, tool: str, args: dict[str, Any]) -> bool:
        clip_alias, clip = self._find_clip(args)
        if clip is None or clip_alias is None:
            self._record(tool, False, "clip_not_found")
            return False
        by_property = self._keyframes_by_property(tool, args)
        if by_property is None:
            return False
        props = [
            property_payload(0, "Opacity", args.get("opacity", 100), by_property.get("opacity")),
            property_payload(
                1,
                "Blend Mode",
                semantic_blend_mode(args.get("blendMode")),
                by_property.get("blendMode"),
            ),
            property_payload(2, "Blend Mode", 0),
        ]
        self._upsert_component(
            clip_alias,
            clip,
            args.get("componentAlias"),
            "AE.ADBE Opacity",
            "Opacity",
            props,
        )
        self._record(tool, True)
        return True

    def _graphic_group(self, tool: str, args: dict[str, Any]) -> bool:
        clip_alias, clip = self._find_clip(args)
        if clip is None or clip_alias is None:
            self._record(tool, False, "clip_not_found")
            return False
        values = (
            ("position", "Position", [0.5, 0.5]),
            ("scale", "Scale", 100),
            ("scaleWidth", "Scale Width", 100),
            ("uniformScale", "Uniform Scale", True),
            ("rotation", "Rotation", 0),
            ("anchorPoint", "Anchor Point", [0.5, 0.5]),
        )
        by_property = self._keyframes_by_property(tool, args)
        if by_property is None:
            return False
        props = [
            property_payload(
                index,
                display,
                args.get(name, default),
                by_property.get(name),
            )
            for index, (name, display, default) in enumerate(values)
        ]
        self._upsert_component(
            clip_alias,
            clip,
            args.get("componentAlias"),
            "AE.ADBE Graphic Group",
            "Vector Motion",
            props,
        )
        self._record(tool, True)
        return True

    def _graphic_text(self, tool: str, args: dict[str, Any]) -> bool:
        if v2_geometry.is_v2(args):
            return self._v2_geometry(tool, args)
        clip_alias, clip = self._find_clip(args)
        if clip is None or clip_alias is None:
            self._record(tool, False, "clip_not_found")
            return False
        document = args.get("textDocument")
        if not isinstance(document, dict):
            self._record(tool, False, "missing_text_document")
            return False
        by_property = self._keyframes_by_property(tool, args)
        if by_property is None:
            return False
        transform_values = (
            (2, "Position", "position", [0.5, 0.5]),
            (3, "Scale", "scale", 100),
            (4, "Horizontal Scale", "horizontalScale", 100),
            (5, "Uniform Scale", "uniformScale", True),
            (6, "Rotation", "rotation", 0),
            (7, "Opacity", "opacity", 100),
            (8, "Anchor Point", "anchorPoint", [0.0, 0.0]),
        )
        transform = {
            "index": 1,
            "display_name": "Transform",
            "kind": "group",
            "properties": [
                property_payload(
                    index,
                    display,
                    args.get(name, default),
                    by_property.get(name),
                )
                for index, display, name, default in transform_values
            ],
        }
        component_alias = args.get("componentAlias")
        alias = str(component_alias or f"component:{clip_alias}:text:{len(clip.get('components') or [])}")
        component = {
            "display_name": "Text",
            "match_name": "AE.ADBE Text",
            "component_alias": alias,
            "properties": [
                property_payload(0, "Source Text", text_source_payload(document)),
                transform,
            ],
        }
        clip.setdefault("components", []).append(component)
        self.components_by_alias[alias] = component
        self.component_clip_alias[alias] = clip_alias
        self._record(tool, True)
        return True

    @staticmethod
    def _size_props(size: Any, indexes: tuple[int, int]) -> list[dict[str, Any]]:
        width, height = v2_geometry.split_size(size)
        return [
            property_payload(
                index, name,
                axis["values"][0] if v2_geometry.is_columns(axis) else axis,
                axis if v2_geometry.is_columns(axis) else None,
            )
            for index, name, axis in zip(
                indexes, (v2_geometry.SIZE_WIDTH, v2_geometry.SIZE_HEIGHT), (width, height)
            )
        ]

    def _v2_geometry(self, tool: str, args: dict[str, Any]) -> bool:
        """Write v2 size/layouts geometry as the legacy components the renderer draws.

        Ordered layouts become Transform effects (inner stages) and Motion (the
        outer canvas stage). A flat Motion size keeps "Size" properties for the
        renderer, which alone knows the clip's 100% size. Text keeps its v2 box
        for the renderer's font measurement. Counts record the one model call.
        """
        clip_alias, clip = self._find_clip(args)
        if clip is None or clip_alias is None:
            self._record(tool, False, "clip_not_found")
            return False
        try:
            operations = v2_geometry.plan(tool, v2_geometry.compact_args(args))
            # Validate deferred flat/text sizes before changing any components.
            # plan() already validates transform sizes, but flat Motion size is
            # deliberately deferred until the renderer knows the source size.
            text_size_props = (
                self._size_props(operations["text"]["size"], v2_geometry.TEXT_SIZE_INDEXES)
                if operations["text"] is not None else []
            )
            motion_size_props = (
                self._size_props(operations["size"], v2_geometry.MOTION_SIZE_INDEXES)
                if operations["size"] is not None else []
            )
        except v2_geometry.V2GeometryError as error:
            self._record(tool, False, f"invalid_v2_geometry: {error}")
            return False
        saved = (dict(self.applied_counts), dict(self.ignored_counts), len(self.ignored_reasons))
        binding = {"clipAlias": clip_alias}

        def apply(sub_tool: str, sub_args: dict[str, Any], handler: Any) -> bool:
            call = refine_call_to_canonical({"tool": sub_tool, "args": {**binding, **sub_args}})
            return handler(sub_tool, call["args"])

        ok = True
        text = operations["text"]
        if text is not None:
            text_args = {k: text[k] for k in v2_geometry.TEXT_FIELDS if k in text}
            text_args["anchorPoint"] = text.get("anchorPoint", [0.5, 0.5])
            for key in ("textDocument", "componentAlias"):
                if key in args:
                    text_args[key] = args[key]
            before = len(clip.get("components") or [])
            ok = apply("add_graphic_text_layer", text_args, self._graphic_text)
            if ok:
                component = clip["components"][before]
                transform = component["properties"][1]
                transform["properties"] += text_size_props
                component["v2_geometry"] = {"anchorPoint": copy.deepcopy(text_args["anchorPoint"])}
        for index, transform_args in enumerate(operations["transforms"]):
            if not ok:
                break
            # Each stage is its own Transform component. The legacy writer upserts
            # by match name, so build it on a scratch clip and append it here.
            component_alias = f"component:{clip_alias}:v2-layout:{index}"
            scratch_alias = f"{clip_alias}#v2-layout:{index}"
            scratch: dict[str, Any] = {"components": []}
            self.clips_by_alias[scratch_alias] = scratch
            try:
                ok = apply("apply_transform_effect", {**transform_args, "clipAlias": scratch_alias,
                                                      "componentAlias": component_alias}, self._typed_effect)
            finally:
                del self.clips_by_alias[scratch_alias]
            if ok:
                clip.setdefault("components", []).extend(scratch["components"])
                self.component_clip_alias[component_alias] = clip_alias
        if ok and operations["motion"] is not None:
            motion_args = dict(operations["motion"])
            if "componentAlias" in args and text is None:
                motion_args["componentAlias"] = args["componentAlias"]
            ok = apply("set_clip_motion", motion_args, self._motion)
            if ok and operations["size"] is not None:
                motion = component_by_match_name(clip, "AE.ADBE Motion")
                motion["properties"] = [
                    prop for prop in motion["properties"]
                    if prop.get("index") not in v2_geometry.MOTION_SIZE_INDEXES
                ] + motion_size_props
        failure = self.ignored_reasons[saved[2]:] if not ok else []
        self.applied_counts, self.ignored_counts = saved[0], saved[1]
        del self.ignored_reasons[saved[2]:]
        if not ok:
            reason = failure[-1]["reason"] if failure else "v2_geometry_not_applied"
            self._record(tool, False, reason)
            return False
        notes = operations["unsupported"] + [
            f"legacy_scale_ignored:{key}" for key in operations["legacy_scale_ignored"]]
        if notes:
            clip.setdefault("v2_geometry_notes", []).extend(f"{tool}:{note}" for note in notes)
        self._record(tool, True)
        return True

    def _typed_effect(self, tool: str, args: dict[str, Any]) -> bool:
        clip_alias, clip = self._find_clip(args)
        if clip is None or clip_alias is None:
            self._record(tool, False, "clip_not_found")
            return False
        match_name, display_name, spec = EFFECT_SPECS[tool]
        by_property = self._keyframes_by_property(tool, args)
        if by_property is None:
            return False
        if tool == "apply_transform_effect":
            match_name = (
                "AE.ADBE Geometry"
                if str(args.get("variant") or "").lower() == "geometry"
                else "AE.ADBE Geometry2"
            )
            index_by_name = {
                "anchorPoint": 0,
                "position": 1,
                "scaleHeight": 3,
                "scaleWidth": 4,
                "skew": 5,
                "skewAxis": 6,
                "rotation": 7,
                "opacity": 8,
                "shutterAngle": 10,
                "sampling": 11,
            }
            props = []
            for name, label, default in spec:
                value = args.get(name, default)
                if name == "sampling" and isinstance(value, str):
                    value = 1 if value.lower() == "bicubic" else 0
                props.append(
                    property_payload(
                        index_by_name[name],
                        label,
                        value,
                        by_property.get(name),
                    )
                )
            self._upsert_component(
                clip_alias,
                clip,
                args.get("componentAlias"),
                match_name,
                display_name,
                props,
            )
            self._record(tool, True)
            return True
        if tool == "apply_set_matte_effect":
            props = [
                property_payload(0, "Take Matte From Layer", args.get("matteReference", 0), by_property.get("matteReference")),
                property_payload(1, "Use For Matte", args.get("useForMatte", 0), by_property.get("useForMatte")),
                property_payload(3, "If Layer Sizes Differ", args.get("ifLayerSizesDiffer", False), by_property.get("ifLayerSizesDiffer")),
            ]
            self._upsert_component(
                clip_alias,
                clip,
                args.get("componentAlias"),
                match_name,
                display_name,
                props,
            )
            self._record(tool, True)
            return True
        props: list[dict[str, Any]] = []
        for index, (name, label, default) in enumerate(spec):
            value = args.get(name, default)
            if tool == "apply_track_matte_component" and name == "matteVideoTrackIndex":
                prop = property_payload(index, label, int(safe_float(value, 0)), by_property.get(name))
                prop["value_semantics"] = "zero_based_track_index"
                props.append(prop)
                continue
            elif tool == "apply_track_matte_component" and name == "compositeUsing":
                value = semantic_track_matte_mode(value)
            elif tool == "apply_ramp_effect" and name == "rampShape":
                value = semantic_ramp_shape(value)
            props.append(property_payload(index, label, value, by_property.get(name)))
        self._upsert_component(
            clip_alias,
            clip,
            args.get("componentAlias"),
            match_name,
            display_name,
            props,
        )
        self._record(tool, True)
        return True

    def _ensure_effect(self, tool: str, args: dict[str, Any]) -> bool:
        clip_alias, clip = self._find_clip(args)
        if clip is None or clip_alias is None:
            self._record(tool, False, "clip_not_found")
            return False
        match_name = str(args.get("matchName") or args.get("displayName") or "Unknown")
        display_name = str(args.get("displayName") or match_name)
        structural = {"clipAlias", "componentAlias", "matchName", "displayName"}
        properties = []
        for index, (name, encoded) in enumerate(
            (item for item in args.items() if item[0] not in structural)
        ):
            if isinstance(encoded, dict) and "keyframes" in encoded:
                keyframes = encoded.get("keyframes")
                if isinstance(keyframes, dict):
                    times = keyframes.get("timeSeconds")
                    values = keyframes.get("values")
                    if isinstance(times, list) and isinstance(values, list) and len(times) == len(values):
                        keyframes = [
                            {"timeSeconds": time, "value": value}
                            for time, value in zip(times, values)
                        ]
                rows = [frame for frame in keyframes or [] if isinstance(frame, dict)]
                value = rows[-1].get("value") if rows else None
                properties.append(property_payload(index, name, value, rows))
            else:
                properties.append(property_payload(index, name, encoded))
        self._upsert_component(
            clip_alias,
            clip,
            args.get("componentAlias"),
            match_name,
            display_name,
            properties,
        )
        self._record(tool, True)
        return True

    def _effect_param(self, tool: str, args: dict[str, Any]) -> bool:
        component_alias = args.get("componentAlias")
        component = self.components_by_alias.get(component_alias) if isinstance(component_alias, str) else None
        if component is None:
            self._record(tool, False, "component_not_found")
            return False
        name = str(args.get("paramName") or args.get("propertyName") or "value")
        props = component.setdefault("properties", [])
        existing = next((item for item in props if item.get("display_name") == name), None)
        if existing is None:
            existing = property_payload(len(props), name, args.get("value"))
            props.append(existing)
        if tool.endswith("_keyframes"):
            keyframes = args.get("keyframes")
            existing["keyframes"] = [
                keyframe_payload(frame) for frame in keyframes or [] if isinstance(frame, dict)
            ]
        else:
            existing["value"] = copy.deepcopy(args.get("value"))
        self._record(tool, True)
        return True

    def _preserve_typed_or_unsupported_component(
        self, tool: str, args: dict[str, Any]
    ) -> bool:
        """Preserve typed effects canonically; keep only unknown tools opaque."""
        clip_alias, clip = self._find_clip(args)
        if clip is None or clip_alias is None:
            self._record(tool, False, "clip_not_found")
            return False
        identity = TYPED_EFFECT_COMPONENT_IDENTITIES.get(tool)
        match_name = str(
            args.get("matchName")
            or (identity[0] if identity is not None else f"ONLINE.UNSUPPORTED.{tool}")
        )
        display_name = str(
            args.get("displayName")
            or (identity[1] if identity is not None else tool)
        )
        keyframes_by_property = self._keyframes_by_property(tool, args)
        if keyframes_by_property is None:
            return False
        excluded = {
            "clipAlias",
            "componentAlias",
            "matchName",
            "displayName",
            "keyframesByProperty",
        }
        names = [name for name in args if name not in excluded]
        # Inline keyframes have already been removed from args by the refine
        # adapter. Restore those properties before assigning canonical indexes.
        names.extend(name for name in keyframes_by_property if name not in excluded and name not in names)
        fields = TYPED_EFFECT_FIELDS.get(tool, ()) if identity is not None else ()
        props = []
        next_unknown_index = len(fields)
        for name in names:
            frames = keyframes_by_property.get(name)
            value = args.get(name)
            if name not in args and isinstance(frames, list) and frames:
                value = frames[0].get("value")
            if name in fields:
                index = fields.index(name)
            else:
                index = next_unknown_index
                next_unknown_index += 1
            props.append(property_payload(index, name, value, frames))
        props.sort(key=lambda prop: prop["index"])
        self._upsert_component(
            clip_alias,
            clip,
            args.get("componentAlias"),
            match_name,
            display_name,
            props,
        )
        self._record(tool, True)
        return True

    def apply_call(self, call: dict[str, Any], *, default_sequence: str | None = None) -> bool:
        if (call.get("tool") or call.get("name")) == "apply_directional_blur_effect":
            # Compatibility for saved predictions using this non-canonical name.
            # Normalize before refine conversion so inline and explicit keyframes
            # receive exactly the same parameter-name mapping.
            call = copy.deepcopy(call)
            call["tool"] = "apply_motion_blur_effect"
            args = call.get("args") or {}
            for old, new in (("blurriness", "blurLength"), ("blurDirection", "direction")):
                if old in args:
                    args.setdefault(new, args.pop(old))
                frames = args.get("keyframesByProperty")
                if isinstance(frames, dict) and old in frames:
                    frames.setdefault(new, frames.pop(old))
            call["args"] = args
        call = refine_call_to_canonical(call)
        tool = str(call.get("tool") or call.get("name") or "")
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        if tool in {"create_clip_from_project_item", "insert_graphic_clip", "create_graphic_clip"}:
            return self._create_clip(tool, args, default_sequence)
        if tool == "set_clip_timeline":
            return self._set_clip_timeline(tool, args)
        if tool == "set_clip_motion":
            return self._motion(tool, args)
        if tool == "set_clip_opacity":
            return self._opacity(tool, args)
        if tool == "set_graphic_group_transform":
            return self._graphic_group(tool, args)
        if tool == "add_graphic_text_layer":
            return self._graphic_text(tool, args)
        if tool in EFFECT_SPECS:
            return self._typed_effect(tool, args)
        if tool == "ensure_clip_effect":
            return self._ensure_effect(tool, args)
        if tool in {"set_clip_effect_param", "set_clip_effect_param_keyframes"}:
            return self._effect_param(tool, args)
        if (tool.startswith("apply_") and tool.endswith("_effect")) or tool == "add_graphic_shape_layer":
            return self._preserve_typed_or_unsupported_component(tool, args)
        if tool == "set_clip_disabled":
            _alias, clip = self._find_clip(args)
            if clip is None:
                self._record(tool, False, "clip_not_found")
                return False
            clip["disabled"] = bool(args.get("disabled"))
            self._record(tool, True)
            return True
        self._record(tool, False, "unsupported_tool")
        return False

    def apply_calls(
        self,
        calls: Iterable[dict[str, Any]],
        *,
        default_sequence: str | None = None,
    ) -> tuple[int, int]:
        applied = 0
        ignored = 0
        for call in calls:
            if self.apply_call(call, default_sequence=default_sequence):
                applied += 1
            else:
                ignored += 1
        return applied, ignored


@dataclass(frozen=True)
class FFmpegOnlineRLConfig:
    state_json: Path
    sequence: str
    media_root: Path
    output_dir: Path
    width: int = 960
    height: int | None = None
    fps: float = 30.0
    preset: str = "veryfast"
    crf: int = 23
    semantic_weight: float = 0.35
    visual_weight: float = 0.60
    apply_weight: float = 0.05
    warning_penalty: float = 0.01
    max_warning_penalty: float = 0.10
    full_duration: bool = False
    skip_tint: bool = False
    dry_run: bool = False
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    training_profile: bool = False
    training_sampling_fps: float = 1.0
    training_min_frames: int = 4
    training_max_frames: int = 64
    training_min_pixels: int = 37_632
    training_max_pixels: int = 99_568
    training_total_pixels: int = 5_880_000
    preserve_non_target_sequences: bool = False
    prune_render_state: bool = False


def _sequence_from_state(state: dict[str, Any], name: str) -> dict[str, Any]:
    selector_node = name.rsplit(":", 1)[-1] if ":" in name else name
    for sequence in (state.get("project") or {}).get("sequences") or []:
        item = sequence.get("project_item") or {}
        values = {
            str(sequence.get("name") or ""),
            str(sequence.get("sequence_id") or ""),
            str(item.get("node_id") or ""),
            sequence_alias(sequence),
        }
        if name in values or selector_node in values:
            return sequence
    raise KeyError(f"Sequence {name!r} is absent from the renderable state")


def prune_state_to_sequence_dependencies(
    state: dict[str, Any],
    selector: str,
) -> dict[str, Any]:
    """Return a shallow state view containing only the target's sequence DAG."""
    project = state.get("project") or {}
    sequences = [item for item in project.get("sequences") or [] if isinstance(item, dict)]
    by_node = {
        str((sequence.get("project_item") or {}).get("node_id") or ""): sequence
        for sequence in sequences
        if (sequence.get("project_item") or {}).get("node_id")
    }
    by_name = {
        str(sequence.get("name") or ""): sequence
        for sequence in sequences
        if sequence.get("name")
    }
    target = _sequence_from_state(state, selector)
    kept_ids: set[int] = set()

    def visit(sequence: dict[str, Any]) -> None:
        identity = id(sequence)
        if identity in kept_ids:
            return
        kept_ids.add(identity)
        for track_key in ("video_tracks", "audio_tracks"):
            for track in sequence.get(track_key) or []:
                for clip in track.get("clips") or []:
                    item = clip.get("project_item") or {}
                    node_id = str(item.get("node_id") or "")
                    child_name = str(item.get("name") or clip.get("name") or "")
                    child = by_node.get(node_id) or by_name.get(child_name)
                    if child is not None:
                        visit(child)

    visit(target)
    result = dict(state)
    result_project = dict(project)
    result_project["sequences"] = [sequence for sequence in sequences if id(sequence) in kept_ids]
    result["project"] = result_project
    return result


def _sequence_duration(sequence: dict[str, Any], *, full: bool, fps: float) -> float:
    visual = max(
        (
            payload_seconds(clip.get("end"))
            for track in sequence.get("video_tracks") or []
            for clip in track.get("clips") or []
            if not clip.get("disabled")
        ),
        default=0.0,
    )
    audio = max(
        (
            payload_seconds(clip.get("end"))
            for track in sequence.get("audio_tracks") or []
            for clip in track.get("clips") or []
            if not clip.get("disabled")
        ),
        default=0.0,
    )
    duration = max(visual, audio) if full else visual
    return max(duration, 1.0 / max(fps, 1e-6))


def _fit_even_dimensions(
    source_width: int,
    source_height: int,
    pixel_cap: int,
    pixel_floor: int = 4,
) -> tuple[int, int]:
    source_width = max(1, int(source_width))
    source_height = max(1, int(source_height))
    pixel_cap = max(4, int(pixel_cap))
    pixel_floor = min(pixel_cap, max(4, int(pixel_floor)))
    divisor = math.gcd(source_width, source_height)
    ratio_width = source_width // divisor
    ratio_height = source_height // divisor
    # yuv420p requires even dimensions.  An integer multiple of these units
    # preserves the source aspect ratio exactly whenever the reduced ratio can
    # fit inside the pixel budget (for example 16:9 -> 32:18 units).
    even_multiplier = 2 if ratio_width % 2 or ratio_height % 2 else 1
    unit_width = ratio_width * even_multiplier
    unit_height = ratio_height * even_multiplier
    exact_multiple = int(math.floor(math.sqrt(pixel_cap / float(unit_width * unit_height))))
    if exact_multiple >= 1:
        exact_width = unit_width * exact_multiple
        exact_height = unit_height * exact_multiple
        if exact_width * exact_height >= pixel_floor:
            return exact_width, exact_height

    # A relatively-prime ratio can have an exact even multiple below the lower
    # budget bound while its next multiple exceeds the upper bound (for example
    # 710x960 -> 142x192 or 284x384).  Search the valid even lattice and choose
    # the closest aspect-ratio approximation instead of emitting an undersized
    # training video.
    source_ratio = source_width / source_height
    best: tuple[tuple[float, int], int, int] | None = None
    for width in range(2, pixel_cap // 2 + 1, 2):
        min_height = max(2, int(math.ceil(pixel_floor / width)))
        min_height += min_height % 2
        max_height = int(pixel_cap // width)
        max_height -= max_height % 2
        if min_height > max_height:
            continue
        ideal_height = width / source_ratio
        lower = max(min_height, int(math.floor(ideal_height / 2.0)) * 2)
        upper = min(max_height, int(math.ceil(ideal_height / 2.0)) * 2)
        for height in {min_height, max_height, lower, upper}:
            if height < min_height or height > max_height:
                continue
            pixels = width * height
            ratio_error = abs(math.log((width / height) / source_ratio))
            score = (ratio_error, pixel_cap - pixels)
            if best is None or score < best[0]:
                best = (score, width, height)
    if best is None:
        raise ValueError(
            f"no even dimensions fit pixel budget [{pixel_floor}, {pixel_cap}]"
        )
    return best[1], best[2]


def training_media_profile(
    state: dict[str, Any],
    sequence_name: str,
    config: FFmpegOnlineRLConfig,
) -> dict[str, Any]:
    """Resolve the exact proxy dimensions used for one online observation."""
    sequence = _sequence_from_state(state, sequence_name)
    frame_size = sequence.get("frame_size") or {}
    source_width = max(1, int(frame_size.get("width") or 1920))
    source_height = max(1, int(frame_size.get("height") or 1080))
    duration = _sequence_duration(
        sequence,
        full=config.full_duration,
        fps=config.training_sampling_fps,
    )
    # FFmpeg's CFR output contains the complete frame timestamps strictly
    # before the effective stream end.  Using round() here can over-report the
    # encoded frame count (for example 13.866 s at 1 fps is 13 frames), and can
    # also let a 3.5 s clip slip below the four-frame training minimum.  Floor
    # matches the observed encoder behavior; the render-rate adjustment below
    # then raises genuinely short clips to the minimum frame count.
    requested_frames = max(
        1,
        int(math.floor(duration * config.training_sampling_fps + 1e-9)),
    )
    sampled_frames = max(
        config.training_min_frames,
        min(config.training_max_frames, requested_frames),
    )
    total_budget_per_frame = config.training_total_pixels // sampled_frames
    pixel_cap = max(
        config.training_min_pixels,
        min(config.training_max_pixels, total_budget_per_frame),
    )
    width, height = _fit_even_dimensions(
        source_width,
        source_height,
        pixel_cap,
        config.training_min_pixels,
    )
    pixels = width * height
    if requested_frames < config.training_min_frames:
        render_fps = config.training_min_frames / duration
    elif requested_frames > config.training_max_frames:
        render_fps = config.training_max_frames / duration
    else:
        render_fps = config.training_sampling_fps
    return {
        "name": TRAINING_MEDIA_PROFILE,
        "samplingFPS": config.training_sampling_fps,
        "renderFPS": render_fps,
        "durationSeconds": duration,
        "requestedFramesAtSamplingFPS": requested_frames,
        "sampledFrames": sampled_frames,
        "minFrames": config.training_min_frames,
        "maxFrames": config.training_max_frames,
        "sourceDimensions": [source_width, source_height],
        "outputDimensions": [width, height],
        "aspectRatio": source_width / source_height,
        "perFramePixels": pixels,
        "minPixels": config.training_min_pixels,
        "maxPixels": config.training_max_pixels,
        "perFramePixelCapAfterTotalBudget": pixel_cap,
        "sampledTotalPixels": pixels * sampled_frames,
        "totalPixelBudget": config.training_total_pixels,
    }


def render_args(config: FFmpegOnlineRLConfig, state_json: Path, output_dir: Path, sequence: str) -> argparse.Namespace:
    return argparse.Namespace(
        state_json=state_json,
        sequence=sequence,
        output_dir=output_dir,
        media_root=config.media_root,
        width=config.width,
        height=config.height,
        fps=config.fps,
        max_duration=None,
        full_duration=config.full_duration,
        show_matte_sources=False,
        skip_tint=config.skip_tint,
        dry_run=config.dry_run,
        overwrite=True,
        ffmpeg=config.ffmpeg,
        ffprobe=config.ffprobe,
        preset=config.preset,
        crf=config.crf,
        audio_bitrate="128k",
        loglevel="error",
        nested_render_root=None,
        nested_prerender_black_alpha=False,
        prproj=None,
        prefer_decoded_internal_titles=True,
    )


def _decode_reward_frames(
    path: Path,
    *,
    ffmpeg: str,
    width: int,
    height: int,
    fps: float,
) -> tuple[Any | None, list[str], str | None]:
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-vf",
        f"scale={width}:{height}:flags=bilinear,fps={fps},format=rgb24",
        "-an",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.run(command, capture_output=True, check=False)
    if proc.returncode != 0:
        return None, command, proc.stderr.decode("utf-8", errors="replace")[-2000:]
    if np is None:
        return None, command, "numpy_unavailable"
    frame_bytes = width * height * 3
    frame_count = len(proc.stdout) // frame_bytes
    if frame_count < 1:
        return None, command, "no_decoded_frames"
    frames = np.frombuffer(proc.stdout[: frame_count * frame_bytes], dtype=np.uint8)
    return frames.reshape(frame_count, height, width, 3), command, None


def _probe_video_dimensions(path: Path, *, ffprobe: str) -> tuple[int, int]:
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {proc.stderr[-1000:]}")
    streams = json.loads(proc.stdout).get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream in {path}")
    return int(streams[0]["width"]), int(streams[0]["height"])


def _probe_video_frame_count(path: Path, *, ffprobe: str) -> int:
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe frame count failed for {path}: {proc.stderr[-1000:]}")
    streams = json.loads(proc.stdout).get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream in {path}")
    raw = streams[0].get("nb_read_frames") or streams[0].get("nb_frames")
    return int(raw)


def enforce_training_frame_count(
    path: Path,
    *,
    expected_frames: int,
    fps: float,
    ffmpeg: str,
    ffprobe: str,
    preset: str,
    crf: int,
) -> dict[str, Any]:
    """Guarantee the min/max-frame contract despite FFmpeg end-point rounding."""
    before = _probe_video_frame_count(path, ffprobe=ffprobe)
    if before == expected_frames:
        return {"applied": False, "framesBefore": before, "framesAfter": before}
    temporary = path.with_name(f"{path.stem}.training-frames.tmp{path.suffix}")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(path),
        "-vf",
        f"tpad=stop_mode=clone:stop_duration={max(1.0, 2.0 / max(fps, 1e-6)):.12g},fps={fps:.12g}",
        "-frames:v",
        str(expected_frames),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    proc = subprocess.run(command, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"training frame correction failed: {proc.stderr[-2000:]}")
    temporary.replace(path)
    after = _probe_video_frame_count(path, ffprobe=ffprobe)
    if after != expected_frames:
        raise RuntimeError(
            f"training frame correction produced {after} frames; expected {expected_frames}"
        )
    return {
        "applied": True,
        "framesBefore": before,
        "framesAfter": after,
        "command": command,
    }


def video_similarity(
    candidate: Path,
    reference: Path,
    *,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    width: int = 480,
    fps: float = 4.0,
) -> dict[str, Any]:
    """Return structure- and color-sensitive low-cost video similarity.

    Global SSIM alone can hide a wrong logo/text color when most pixels are an
    unchanged dark background.  The combined score therefore adds mean RGB
    agreement and the mean of the worst 10% per-pixel color errors.
    """
    try:
        candidate_dimensions = _probe_video_dimensions(candidate, ffprobe=ffprobe)
        reference_dimensions = _probe_video_dimensions(reference, ffprobe=ffprobe)
    except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as error:
        return {"score": 0.0, "error": f"dimension_probe_failed: {type(error).__name__}: {error}"}
    comparison_area = width * max(2, int(round(width * 9 / 16)))
    comparison_width, comparison_height = _fit_even_dimensions(
        reference_dimensions[0],
        reference_dimensions[1],
        comparison_area,
    )
    command = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-i",
        str(candidate),
        "-i",
        str(reference),
        "-filter_complex",
        (
            f"[0:v]scale={comparison_width}:{comparison_height}:flags=bilinear,"
            f"fps={fps},setpts=PTS-STARTPTS,format=yuv420p[c];"
            f"[1:v]scale={comparison_width}:{comparison_height}:flags=bilinear,"
            f"fps={fps},setpts=PTS-STARTPTS,format=yuv420p[r];"
            "[c][r]ssim=shortest=1"
        ),
        "-an",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(command, capture_output=True, text=True, check=False)
    match = re.findall(r"All:([-+0-9.eE]+)", proc.stderr)
    if proc.returncode != 0 or not match:
        return {
            "score": 0.0,
            "error": f"ffmpeg_ssim_failed_{proc.returncode}",
            "stderrTail": proc.stderr[-2000:],
            "command": command,
        }
    raw = safe_float(match[-1], 0.0)
    ssim_score = max(0.0, min(1.0, raw))
    candidate_frames, candidate_command, candidate_error = _decode_reward_frames(
        candidate,
        ffmpeg=ffmpeg,
        width=comparison_width,
        height=comparison_height,
        fps=fps,
    )
    reference_frames, reference_command, reference_error = _decode_reward_frames(
        reference,
        ffmpeg=ffmpeg,
        width=comparison_width,
        height=comparison_height,
        fps=fps,
    )
    color_metrics: dict[str, Any] = {}
    if candidate_frames is not None and reference_frames is not None:
        frame_count = min(len(candidate_frames), len(reference_frames))
        left = candidate_frames[:frame_count].astype(np.float32)
        right = reference_frames[:frame_count].astype(np.float32)
        absolute = np.abs(left - right)
        mean_error = float(absolute.mean() / 255.0)
        pixel_error = absolute.max(axis=3).reshape(-1)
        top_count = max(1, int(math.ceil(pixel_error.size * 0.10)))
        threshold_index = max(0, pixel_error.size - top_count)
        worst = np.partition(pixel_error, threshold_index)[threshold_index:]
        local_error = float(worst.mean() / 255.0)
        mean_color_score = max(0.0, min(1.0, 1.0 - mean_error))
        local_color_score = max(0.0, min(1.0, 1.0 - local_error))
        metric_weights = {"ssim": 0.45, "meanColor": 0.25, "localColor": 0.30}
        combined = (
            metric_weights["ssim"] * ssim_score
            + metric_weights["meanColor"] * mean_color_score
            + metric_weights["localColor"] * local_color_score
        )
        color_metrics = {
            "meanColorScore": mean_color_score,
            "localColorScore": local_color_score,
            "meanAbsoluteColorError": mean_error,
            "worst10PercentColorError": local_error,
            "comparedFrames": frame_count,
            "metricWeights": metric_weights,
        }
    else:
        combined = ssim_score
        color_metrics = {
            "colorMetricError": candidate_error or reference_error,
            "metricWeights": {"ssim": 1.0},
        }
    return {
        "score": max(0.0, min(1.0, combined)),
        "ssim": ssim_score,
        "rawSSIM": raw,
        **color_metrics,
        "candidateDimensions": list(candidate_dimensions),
        "referenceDimensions": list(reference_dimensions),
        "comparisonDimensions": [comparison_width, comparison_height],
        "aspectRatioMatch": math.isclose(
            candidate_dimensions[0] / candidate_dimensions[1],
            reference_dimensions[0] / reference_dimensions[1],
            rel_tol=1e-6,
            abs_tol=1e-6,
        ),
        "commands": {
            "ssim": command,
            "candidateFrames": candidate_command,
            "referenceFrames": reference_command,
        },
    }


def video_ssim(
    candidate: Path,
    reference: Path,
    *,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    width: int = 480,
    fps: float = 4.0,
) -> dict[str, Any]:
    """Backward-compatible name for the v1 combined visual similarity."""
    return video_similarity(
        candidate,
        reference,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        width=width,
        fps=fps,
    )


class FFmpegOnlineRLEnvironment:
    def __init__(
        self,
        config: FFmpegOnlineRLConfig,
        *,
        empty: bool = True,
        template_state: dict[str, Any] | None = None,
    ) -> None:
        self.config = config
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.template_state = (
            template_state
            if template_state is not None
            else json.loads(self.config.state_json.read_text(encoding="utf-8"))
        )
        self.empty = empty
        self.state = RenderablePremiereState(
            self.template_state,
            empty=empty,
            empty_sequences=(self.config.sequence,) if empty and self.config.preserve_non_target_sequences else None,
        )
        self.step_index = 0
        self.trajectory_path = self.config.output_dir / "trajectory.jsonl"
        # A newly constructed environment is a new episode.  Leaving an old
        # trajectory in place makes reruns look longer than the state that was
        # actually replayed, even though the in-memory state starts empty.
        if self.trajectory_path.exists():
            self.trajectory_path.unlink()
        self.reward_config = load_reward_config()
        self.last_observation: Path | None = None
        # Nested/leaf sequences are immutable during a core-sequence rollout.
        # Reuse their alpha intermediates across steps when render geometry,
        # FPS and requested nested duration match.  Without this cache every
        # new core action recursively re-renders the same leaf compositions.
        self._nested_render_cache: dict[tuple[int, int, str, str], Path] = {}

    def reset(self, *, empty: bool | None = None) -> dict[str, Any]:
        if empty is not None:
            self.empty = empty
        self.state = RenderablePremiereState(
            self.template_state,
            empty=self.empty,
            empty_sequences=(self.config.sequence,) if self.empty and self.config.preserve_non_target_sequences else None,
        )
        self.step_index = 0
        self.last_observation = None
        self._nested_render_cache = {}
        if self.trajectory_path.exists():
            self.trajectory_path.unlink()
        return {
            "rewardVersion": REWARD_VERSION,
            "state": copy.deepcopy(self.state.state),
            "observationVideo": None,
        }

    def _write_state(self, step_dir: Path, sequence: str) -> Path:
        path = step_dir / "state.json"
        materialized = (
            prune_state_to_sequence_dependencies(self.state.state, sequence)
            if self.config.prune_render_state
            else self.state.state
        )
        path.write_text(
            json.dumps(materialized, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    def _render(self, state_path: Path, step_dir: Path, sequence: str) -> tuple[Path, dict[str, Any]]:
        render_dir = step_dir / "render"
        effective_config = self.config
        media_profile = None
        if self.config.training_profile:
            media_profile = training_media_profile(self.state.state, sequence, self.config)
            width, height = media_profile["outputDimensions"]
            effective_config = replace(
                self.config,
                width=width,
                height=height,
                fps=media_profile["renderFPS"],
            )
        renderer = PremiereRenderer(render_args(effective_config, state_path, render_dir, sequence))
        cache_scope = (
            int(effective_config.width),
            int(effective_config.height or 0),
            f"{float(effective_config.fps):.9g}",
        )
        for (cached_width, cached_height, cached_fps, cache_key), cached_path in list(
            self._nested_render_cache.items()
        ):
            if (
                (cached_width, cached_height, cached_fps) == cache_scope
                and cached_path.is_file()
            ):
                renderer.rendered[cache_key] = cached_path
        output = renderer.run()
        for cache_key, cached_path in renderer.rendered.items():
            if ":nested:" in cache_key and cached_path.is_file():
                self._nested_render_cache[(*cache_scope, cache_key)] = cached_path
        manifest_path = render_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if media_profile is not None:
            if not self.config.dry_run:
                frame_correction = enforce_training_frame_count(
                    output,
                    expected_frames=int(media_profile["sampledFrames"]),
                    fps=float(media_profile["renderFPS"]),
                    ffmpeg=self.config.ffmpeg,
                    ffprobe=self.config.ffprobe,
                    preset=self.config.preset,
                    crf=self.config.crf,
                )
                media_profile["actualFrames"] = frame_correction["framesAfter"]
                media_profile["frameCountCorrection"] = frame_correction
            manifest["training_media_profile"] = media_profile
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        return output, manifest

    @staticmethod
    def _reward_total(components: dict[str, float], weights: dict[str, float]) -> float:
        active = [(weights[name], score) for name, score in components.items() if weights.get(name, 0) > 0]
        mass = sum(weight for weight, _score in active)
        if mass <= 0:
            return 0.0
        return sum(weight * score for weight, score in active) / mass

    def step(
        self,
        action: Any,
        *,
        gt_action: Any | None = None,
        reference_video: Path | None = None,
        sequence: str | None = None,
        default_sequence_alias: str | None = None,
        default_project_item_alias: str | None = None,
        compute_legacy_reward: bool = True,
        render_observation: bool = True,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        self.step_index += 1
        step_dir = self.config.output_dir / f"step_{self.step_index:04d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        calls, parse_error = normalize_tool_calls(action)
        original_calls = complete_implicit_create_bindings(
            calls or [],
            default_sequence_alias=default_sequence_alias,
            default_project_item_alias=default_project_item_alias,
            existing_clip_aliases=self.state.clips_by_alias,
            bind_insert_to_new_clip=True,
        )
        converted_calls = (
            convert_tool_call_sequence_to_atomic_v1(original_calls) if calls is not None else []
        )
        atomic_calls = repair_legacy_atomic_calls(original_calls, converted_calls)
        compatibility_start = len(self.state.compatibility_events)
        applied, ignored = self.state.apply_calls(
            atomic_calls,
            default_sequence=default_sequence_alias,
        )
        target_sequence = sequence or self.config.sequence
        state_path = self._write_state(step_dir, target_sequence)
        render_error: str | None = None
        manifest: dict[str, Any] = {"warnings": []}
        observation = None
        if render_observation:
            try:
                observation, manifest = self._render(state_path, step_dir, target_sequence)
                self.last_observation = observation
            except Exception as error:  # noqa: BLE001
                render_error = f"{type(error).__name__}: {error}"
        else:
            manifest["renderSkipped"] = True

        semantic_result = None
        semantic_score = None
        if gt_action is not None:
            semantic_result = score_tool_call_pair(gt_action, action, config=self.reward_config)
            semantic_score = float(semantic_result["reward"])
        visual_result = None
        visual_score = None
        if reference_video is not None and observation is not None and not self.config.dry_run:
            visual_result = video_ssim(
                observation,
                reference_video,
                ffmpeg=self.config.ffmpeg,
                ffprobe=self.config.ffprobe,
            )
            visual_score = float(visual_result["score"])
        apply_score = applied / max(1, applied + ignored)
        components: dict[str, float] = {"apply": apply_score}
        if semantic_score is not None:
            components["semantic"] = semantic_score
        if visual_score is not None:
            components["visual"] = visual_score
        weights = {
            "semantic": self.config.semantic_weight,
            "visual": self.config.visual_weight,
            "apply": self.config.apply_weight,
        }
        reward_before_penalty = self._reward_total(components, weights) if compute_legacy_reward else None
        warning_count = len(manifest.get("warnings") or [])
        warning_penalty = min(
            self.config.max_warning_penalty,
            self.config.warning_penalty * warning_count,
        )
        if not compute_legacy_reward:
            reward = None
        elif parse_error or render_error:
            reward = 0.0
        else:
            reward = max(0.0, min(1.0, float(reward_before_penalty) - warning_penalty))
        record = {
            "rewardVersion": REWARD_VERSION,
            "rewardMode": "legacy_step" if compute_legacy_reward else "disabled_terminal_state_only",
            "step": self.step_index,
            "sequence": target_sequence,
            "action": action,
            "atomicToolCalls": atomic_calls,
            "parseError": parse_error,
            "appliedCalls": applied,
            "ignoredCalls": ignored,
            "ignoredReasons": self.state.ignored_reasons[-ignored:] if ignored else [],
            "compatibilityEvents": copy.deepcopy(self.state.compatibility_events[compatibility_start:]),
            "stateJson": str(state_path),
            "observationVideo": str(observation) if observation is not None else None,
            "referenceVideo": str(reference_video) if reference_video is not None else None,
            "renderManifest": (
                str(step_dir / "render" / "manifest.json") if render_observation else None
            ),
            "renderObservation": render_observation,
            "renderError": render_error,
            "reward": reward,
            "rewardBeforePenalty": reward_before_penalty,
            "rewardComponents": components,
            "rewardWeights": weights,
            "warningCount": warning_count,
            "warningPenalty": warning_penalty,
            "trainingMediaProfile": manifest.get("training_media_profile"),
            "semantic": semantic_result,
            "visual": visual_result,
            "elapsedSeconds": round(time.perf_counter() - started, 3),
        }
        with self.trajectory_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        (step_dir / "transition.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return record


def load_action_groups(path: Path, *, per_step: bool) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("steps"), list):
        groups = [
            {
                "index": int(step.get("index") or index + 1),
                "sequenceName": step.get("sequenceName"),
                "sequenceAlias": step.get("sequenceAlias"),
                "calls": step.get("gtToolCalls") or [],
            }
            for index, step in enumerate(payload["steps"])
            if isinstance(step, dict) and step.get("gtToolCalls")
        ]
        if per_step:
            return groups
        return [
            {
                "index": 1,
                "sequenceName": None,
                "sequenceAlias": None,
                "calls": [call for group in groups for call in group["calls"]],
            }
        ]
    calls, error = normalize_tool_calls(payload)
    if calls is None:
        raise ValueError(f"Could not parse actions: {error}")
    return [{"index": 1, "sequenceName": None, "sequenceAlias": None, "calls": calls}]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay atomic tool calls in the FFmpeg online RL environment.")
    parser.add_argument("--state-json", type=Path, required=True)
    parser.add_argument("--actions-json", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-video", type=Path)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--preset", default="veryfast")
    parser.add_argument("--crf", type=int, default=23)
    parser.add_argument("--per-step", action="store_true")
    parser.add_argument("--initial-state", choices=("empty", "full"), default="empty")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-tint", action="store_true")
    parser.add_argument(
        "--preserve-non-target-sequences",
        action="store_true",
        help="Empty only --sequence and keep referenced nested/leaf sequences at their GT state.",
    )
    parser.add_argument(
        "--prune-render-state",
        action="store_true",
        help="Write only the target sequence and transitive nested-sequence dependencies.",
    )
    parser.add_argument(
        "--training-profile",
        action="store_true",
        help=(
            "Render directly with the frozen Qwen-Omni training media profile: "
            "1 fps, 4-64 sampled frames, 37,632-99,568 pixels per frame, and "
            "a 5,880,000 sampled-video pixel budget. --width/--height/--fps are ignored."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = FFmpegOnlineRLConfig(
        state_json=args.state_json.resolve(),
        sequence=args.sequence,
        media_root=args.media_root.resolve(),
        output_dir=args.output_dir.resolve(),
        width=args.width,
        height=args.height,
        fps=args.fps,
        preset=args.preset,
        crf=args.crf,
        dry_run=args.dry_run,
        skip_tint=args.skip_tint,
        training_profile=args.training_profile,
        preserve_non_target_sequences=args.preserve_non_target_sequences,
        prune_render_state=args.prune_render_state,
    )
    environment = FFmpegOnlineRLEnvironment(config, empty=args.initial_state == "empty")
    groups = load_action_groups(args.actions_json.resolve(), per_step=args.per_step)
    records = []
    for index, group in enumerate(groups):
        is_final = index == len(groups) - 1
        record = environment.step(
            {"toolCalls": group["calls"]},
            gt_action={"toolCalls": group["calls"]},
            reference_video=args.reference_video.resolve() if args.reference_video and is_final else None,
            sequence=args.sequence if not args.per_step else (group.get("sequenceName") or args.sequence),
            default_sequence_alias=group.get("sequenceAlias"),
        )
        records.append(record)
        print(
            json.dumps(
                {
                    "step": record["step"],
                    "sequence": record["sequence"],
                    "reward": record["reward"],
                    "observationVideo": record["observationVideo"],
                    "renderError": record["renderError"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    summary = {
        "rewardVersion": REWARD_VERSION,
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()},
        "steps": len(records),
        "final": records[-1] if records else None,
    }
    (config.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0 if records and not records[-1]["renderError"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

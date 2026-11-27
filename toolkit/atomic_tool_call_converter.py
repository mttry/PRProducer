#!/usr/bin/env python3
"""Convert legacy Premiere reconstruction tool calls into atomic component-level calls."""

from __future__ import annotations

import copy
import re
import sys
from pathlib import Path
from typing import Any

from keyframe_interpolation import interpolation_name, map_interpolation
from implicit_tool_call_bindings import omit_audio_only_video_args, omit_video_only_audio_args


REPO_ROOT = Path(__file__).resolve().parents[1]
PRPROJ_READER_DIR = REPO_ROOT / "data_pipeline" / "prproj_reader"
if str(PRPROJ_READER_DIR) not in sys.path:
    sys.path.insert(0, str(PRPROJ_READER_DIR))

from premiere_effect_value_normalization import (  # noqa: E402
    blend_mode_to_semantic,
    map_keyframe_values,
    ramp_shape_to_semantic,
    track_matte_composite_to_semantic,
    track_matte_reference_to_index,
    transform_sampling_to_semantic,
)
from adaptive_keyframe_reduction import reduce_dense_linear_keyframes


ATOMIC_TOOL_DEFINITIONS_PATH = (
    PRPROJ_READER_DIR / "uxp_atomic_component_tool_definitions_v1.json"
)


def single_keyframe_value(frames: Any) -> tuple[bool, Any]:
    if isinstance(frames, list) and len(frames) == 1:
        frame = frames[0]
        if isinstance(frame, dict) and "value" in frame and (
            "timeSeconds" in frame or "time" in frame
        ):
            return True, copy.deepcopy(frame["value"])
    if isinstance(frames, dict):
        times, values = frames.get("timeSeconds"), frames.get("values")
        if isinstance(times, list) and isinstance(values, list) and len(times) == len(values) == 1:
            return True, copy.deepcopy(values[0])
    return False, None


def simplify_single_keyframes(payload: Any) -> Any:
    """Replace one-keyframe animations with their value, not the static fallback."""
    if isinstance(payload, list):
        return [simplify_single_keyframes(item) for item in payload]
    if not isinstance(payload, dict):
        return copy.deepcopy(payload)
    single, value = single_keyframe_value(payload)
    if single:
        return value
    result = copy.deepcopy(payload)
    single, value = single_keyframe_value(result.get("keyframes"))
    if single:
        result.pop("keyframes")
        result["value"] = value
        if set(result) == {"value"}:
            return value
    by_property = result.get("keyframesByProperty")
    if isinstance(by_property, dict):
        for name, frames in list(by_property.items()):
            single, value = single_keyframe_value(frames)
            if single:
                result[name] = value
                del by_property[name]
        if not by_property:
            result.pop("keyframesByProperty")
    return {key: simplify_single_keyframes(value) for key, value in result.items()}


def get_tool_name(call: dict[str, Any]) -> str:
    return str(call.get("tool") or call.get("toolName") or call.get("name") or "")


def get_args(call: dict[str, Any]) -> dict[str, Any]:
    args = call.get("args")
    return args if isinstance(args, dict) else {}


def sanitize_alias_fragment(value: Any) -> str:
    text = str(value or "")
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("._-")
    return text or "unnamed"


def normalize_color(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        candidate = value.strip()
        if re.fullmatch(r"#[0-9A-Fa-f]{6}", candidate):
            return candidate.upper()
        if candidate.isdigit():
            try:
                parsed = int(candidate)
            except ValueError:
                return None
            return normalize_color(parsed)
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        if value > 0xFFFFFFFF:
            packed = value & 0xFFFFFFFFFFFFFFFF
            words = [(packed >> shift) & 0xFFFF for shift in (32, 16, 0)]
            # Premiere stores each 8-bit channel in the high byte of a 16-bit
            # word. Values commonly pass through a JavaScript Number first, so
            # the low byte can be rounded and may borrow from the high byte.
            channels = [max(0, min(255, int(round(word / 256.0)))) for word in words]
            return "#" + "".join(f"{channel:02X}" for channel in channels)
        return f"#{value & 0xFFFFFF:06X}"
    if isinstance(value, float):
        return normalize_color(int(round(value)))
    if isinstance(value, dict):
        red = value.get("red")
        green = value.get("green")
        blue = value.get("blue")
        if all(isinstance(channel, (int, float)) for channel in (red, green, blue)):
            return f"#{int(round(red)) & 0xFF:02X}{int(round(green)) & 0xFF:02X}{int(round(blue)) & 0xFF:02X}"
        return None
    if isinstance(value, list) and len(value) >= 3 and all(isinstance(channel, (int, float)) for channel in value[:3]):
        return f"#{int(round(value[0])) & 0xFF:02X}{int(round(value[1])) & 0xFF:02X}{int(round(value[2])) & 0xFF:02X}"
    return None


def normalize_point(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) < 2:
        return None
    if not all(isinstance(item, (int, float)) for item in value[:2]):
        return None
    return [float(value[0]), float(value[1])]


def normalize_keyframes(keyframes: Any) -> list[dict[str, Any]] | None:
    if not isinstance(keyframes, list) or not keyframes:
        return None
    normalized: list[dict[str, Any]] = []
    for frame in keyframes:
        if not isinstance(frame, dict) or frame.get("timeSeconds") is None:
            continue
        entry: dict[str, Any] = {
            "timeSeconds": float(frame["timeSeconds"]),
            "value": copy.deepcopy(frame.get("value")),
        }
        curve = frame.get("curve")
        if isinstance(curve, dict):
            interpolation = curve.get("interpolation")
            if interpolation is not None:
                entry["interpolation"] = interpolation_name(str(interpolation))
            spatial = curve.get("spatial_interpolation")
            if spatial is not None:
                entry["spatialInterpolation"] = str(spatial)
            for src_key, dst_key in (
                ("in_velocity", "inVelocity"),
                ("in_influence", "inInfluence"),
                ("out_velocity", "outVelocity"),
                ("out_influence", "outInfluence"),
            ):
                if curve.get(src_key) is not None:
                    entry[dst_key] = copy.deepcopy(curve.get(src_key))
        if frame.get("bakedCurve") is not None:
            entry["bakedCurve"] = bool(frame.get("bakedCurve"))
        normalized.append(entry)
    return normalized or None


def iter_property_snapshots(component_snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []

    def visit(properties: list[dict[str, Any]] | None, prefix: str | None = None) -> None:
        for prop in properties or []:
            if not isinstance(prop, dict):
                continue
            display_name = prop.get("displayName")
            current_name = str(display_name or f"index:{prop.get('index', 'unknown')}")
            qualified_name = f"{prefix}/{current_name}" if prefix else current_name

            nested_properties = prop.get("properties")
            if isinstance(nested_properties, list) and nested_properties:
                visit(nested_properties, qualified_name)

            cloned = copy.deepcopy(prop)
            cloned["_qualifiedDisplayName"] = qualified_name
            flattened.append(cloned)

    visit(component_snapshot.get("properties"))
    visit(component_snapshot.get("internalProperties"))
    return flattened


def build_display_name_counter(properties: list[dict[str, Any]]) -> dict[str, int]:
    counter: dict[str, int] = {}
    for prop in properties:
        name = str(prop.get("displayName") or prop.get("_qualifiedDisplayName") or f"index:{prop.get('index', 'unknown')}")
        counter[name] = counter.get(name, 0) + 1
    return counter


def property_label(prop: dict[str, Any], duplicates: dict[str, int]) -> str:
    display_name = str(prop.get("displayName") or prop.get("_qualifiedDisplayName") or f"index:{prop.get('index', 'unknown')}")
    if duplicates.get(display_name, 0) > 1 and prop.get("index") is not None:
        return f"{display_name}[{prop['index']}]"
    return display_name


def property_matches(prop: dict[str, Any], *names: str) -> bool:
    display_name = str(prop.get("displayName") or "")
    qualified_name = str(prop.get("_qualifiedDisplayName") or "")
    for name in names:
        if not name:
            continue
        if display_name == name or qualified_name.endswith(name):
            return True
    return False


def first_property(component_snapshot: dict[str, Any], *names: str) -> dict[str, Any] | None:
    for prop in iter_property_snapshots(component_snapshot):
        if property_matches(prop, *names):
            return prop
    return None


def property_value(component_snapshot: dict[str, Any], *names: str) -> Any:
    prop = first_property(component_snapshot, *names)
    if prop is None:
        return None
    if prop.get("text") is not None and prop.get("value") is None:
        return prop.get("text")
    return prop.get("value")


def property_keyframes(component_snapshot: dict[str, Any], *names: str) -> list[dict[str, Any]] | None:
    prop = first_property(component_snapshot, *names)
    if prop is None:
        return None
    return normalize_keyframes(prop.get("keyframes"))


def maybe_assign(args: dict[str, Any], key: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, dict) and not value:
        return
    if isinstance(value, list) and not value:
        return
    args[key] = value


def maybe_assign_keyframes(
    args: dict[str, Any],
    logical_name: str,
    keyframes: list[dict[str, Any]] | None,
) -> None:
    if not keyframes:
        return
    keyframes_by_property = args.setdefault("keyframesByProperty", {})
    keyframes_by_property[logical_name] = keyframes


def build_component_alias(clip_alias: str | None, component_snapshot: dict[str, Any]) -> str:
    clip_fragment = sanitize_alias_fragment(clip_alias)
    name_fragment = sanitize_alias_fragment(
        component_snapshot.get("matchName")
        or component_snapshot.get("displayName")
        or component_snapshot.get("index")
        or component_snapshot.get("componentIndex")
    )
    index_fragment = component_snapshot.get("index")
    if index_fragment is None:
        index_fragment = component_snapshot.get("componentIndex")
    if index_fragment is None:
        index_fragment = "x"
    return f"component:{clip_fragment}:{index_fragment}:{name_fragment}"


def make_call(original_call: dict[str, Any], tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    converted: dict[str, Any] = {
        "tool": tool_name,
        "args": args,
    }
    if original_call.get("step") is not None:
        converted["step"] = original_call.get("step")
    return converted


def extract_generic_param_value(prop: dict[str, Any]) -> Any:
    if prop.get("value") is not None:
        return copy.deepcopy(prop.get("value"))
    if prop.get("text") is not None:
        return prop.get("text")
    if prop.get("properties"):
        return copy.deepcopy(prop.get("properties"))
    if prop.get("subcomponents"):
        return copy.deepcopy(prop.get("subcomponents"))
    return None


def build_generic_fallback_calls(
    original_call: dict[str, Any],
    clip_alias: str | None,
    component_snapshot: dict[str, Any],
) -> list[dict[str, Any]]:
    if not clip_alias:
        return [copy.deepcopy(original_call)]

    component_alias = build_component_alias(clip_alias, component_snapshot)
    effect_args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
        "matchName": component_snapshot.get("matchName"),
        "displayName": component_snapshot.get("displayName"),
    }
    flat_props = iter_property_snapshots(component_snapshot)
    duplicates = build_display_name_counter(flat_props)
    for prop in flat_props:
        param_name = property_label(prop, duplicates)
        keyframes = normalize_keyframes(prop.get("keyframes"))
        change_to_color_param = (
            component_snapshot.get("matchName") == "AE.ADBE Change To Color"
            and param_name in {"From", "To"}
        )
        if keyframes:
            if change_to_color_param:
                keyframes = map_keyframe_values(keyframes, normalize_color)
            effect_args[param_name] = {"keyframes": keyframes}
            continue
        value = extract_generic_param_value(prop)
        if value is not None:
            effect_args[param_name] = normalize_color(value) if change_to_color_param else value
    return [make_call(original_call, "ensure_clip_effect", effect_args)]


PROMOTED_TYPED_EFFECTS: dict[str, dict[str, Any]] = {
    "AE.ADBE Turbulent Displace": {
        "tool": "apply_turbulent_displace_effect",
        "displayName": "Turbulent Displace",
        "params": (
            ("displacement", ("置换", "Displacement")),
            ("amount", ("数量", "Amount")),
            ("size", ("大小", "Size")),
            ("offsetTurbulence", ("偏移（湍流）", "Offset (Turbulence)")),
            ("complexity", ("复杂度", "Complexity")),
            ("evolution", ("演化", "Evolution")),
            ("cycleRevolutions", ("循环（旋转次数）", "Cycle Evolution", "Cycle (Revolutions)")),
            ("randomSeed", ("随机植入", "Random Seed")),
            ("pinning", ("固定", "Pinning")),
            ("antialiasingQuality", ("消除锯齿最佳品质", "Antialiasing Quality")),
        ),
    },
    "PR.ADBE Lens Distortion": {
        "tool": "apply_lens_distortion_effect",
        "displayName": "Lens Distortion",
        "params": (
            ("curvature", ("曲率", "Curvature")),
            ("verticalDecentering", ("垂直偏移", "Vertical Decentering", "Vertical Offset")),
            ("horizontalDecentering", ("水平偏移", "Horizontal Decentering", "Horizontal Offset")),
            ("verticalPrismFx", ("垂直棱镜效果", "Vertical Prism FX")),
            ("horizontalPrismFx", ("水平棱镜效果", "Horizontal Prism FX")),
            ("fillColor", ("填充颜色", "Fill Color")),
        ),
    },
    "AE.ADBE Mosaic": {
        "tool": "apply_mosaic_effect",
        "displayName": "Mosaic",
        "params": (
            ("horizontalBlocks", ("水平块", "Horizontal Blocks")),
            ("verticalBlocks", ("垂直块", "Vertical Blocks")),
        ),
    },
    "AE.ADBE Motion Blur": {
        "tool": "apply_motion_blur_effect",
        "displayName": "Directional Blur",
        "params": (
            ("direction", ("方向", "Direction")),
            ("blurLength", ("模糊长度", "Blur Length")),
        ),
    },
    "AE.ADBE Block Dissolve": {
        "tool": "apply_block_dissolve_effect",
        "displayName": "Block Dissolve",
        "params": (
            ("transitionCompletion", ("过渡完成", "Transition Completion")),
            ("blockWidth", ("块宽度", "Block Width")),
            ("blockHeight", ("块高度", "Block Height")),
            ("feather", ("羽化", "Feather")),
        ),
    },
    "PR.ADBE Color Replace": {
        "tool": "apply_color_replace_effect",
        "displayName": "Color Replace",
        "params": (
            ("similarity", ("相似性", "Similarity")),
            ("targetColor", ("目标颜色", "Target Color")),
            ("replaceColor", ("替换颜色", "Replace Color")),
        ),
    },
    "AE.ADBE Lumetri": {
        "tool": "apply_lumetri_effect",
        "displayName": "Lumetri Color",
        "params": (
            ("temperature", ("色温[14]", "色温[101]", "Temperature")),
            ("tint", ("色彩[15]", "色彩[102]", "Tint")),
            ("exposure", ("曝光", "Exposure")),
            ("contrast", ("对比度[20]", "对比度[103]", "Contrast")),
            ("highlights", ("高光", "Highlights")),
            ("shadows", ("阴影", "Shadows")),
            ("whites", ("白色", "Whites")),
            ("blacks", ("黑色", "Blacks")),
            ("saturation", ("饱和度[16]", "饱和度[43]", "饱和度[105]", "Saturation")),
            ("vibrance", ("自然饱和度", "Vibrance")),
            ("sharpen", ("锐化[41]", "锐化[104]", "Sharpen")),
            ("fadedFilm", ("淡化胶片", "Faded Film")),
            ("colorSpace", ("色彩空间", "Color Space")),
            ("hdrWhites", ("HDR 白色[8]", "HDR 白色[78]", "HDR Whites")),
            ("hdrHighlights", ("HDR 高光", "HDR Highlights")),
            ("hdrRange", ("HDR 范围", "HDR Range")),
            ("noiseReduction", ("降噪", "Noise Reduction")),
            ("blur", ("模糊", "Blur")),
            ("amount", ("数量", "Amount")),
            ("midpoint", ("中点", "Midpoint")),
            ("roundness", ("圆度", "Roundness")),
            ("feather", ("羽化", "Feather")),
        ),
    },
    "AE.ADBE Roughen Edges": {
        "tool": "apply_roughen_edges_effect",
        "displayName": "Roughen Edges",
        "params": (
            ("edgeType", ("边缘类型", "Edge Type")),
            ("border", ("边框", "Border")),
            ("edgeSharpness", ("边缘锐度", "Edge Sharpness")),
            ("fractalInfluence", ("不规则影响", "Fractal Influence")),
            ("scale", ("比例", "Scale")),
            ("stretchWidthOrHeight", ("伸缩宽度或高度", "Stretch Width or Height")),
            ("offsetTurbulence", ("偏移（湍流）", "Offset (Turbulence)")),
            ("complexity", ("复杂度", "Complexity")),
            ("evolution", ("演化", "Evolution")),
            ("cycleRevolutions", ("循环（旋转次数）", "Cycle Evolution", "Cycle (Revolutions)")),
            ("randomSeed", ("随机植入", "Random Seed")),
            ("edgeColor", ("边缘颜色", "Edge Color")),
        ),
    },
    "AE.ADBE Luma Curve": {
        "tool": "apply_luma_curve_effect",
        "displayName": "Luma Curve",
        "params": (
            ("output", ("Output",)),
            ("layout", ("Layout",)),
            ("splitViewPercent", ("Split View Percent",)),
            ("point1XLumaCurve", ("Point 1 X Luma Curve",)),
            ("point1YLumaCurve", ("Point 1 Y Luma Curve",)),
            ("point2XLumaCurve", ("Point 2 X Luma Curve",)),
            ("point2YLumaCurve", ("Point 2 Y Luma Curve",)),
            ("point3XLumaCurve", ("Point 3 X Luma Curve",)),
            ("point3YLumaCurve", ("Point 3 Y Luma Curve",)),
            ("point4XLumaCurve", ("Point 4 X Luma Curve",)),
            ("point4YLumaCurve", ("Point 4 Y Luma Curve",)),
            ("point5XLumaCurve", ("Point 5 X Luma Curve",)),
            ("point5YLumaCurve", ("Point 5 Y Luma Curve",)),
            ("point6XLumaCurve", ("Point 6 X Luma Curve",)),
            ("point6YLumaCurve", ("Point 6 Y Luma Curve",)),
            ("point7XLumaCurve", ("Point 7 X Luma Curve",)),
            ("point7YLumaCurve", ("Point 7 Y Luma Curve",)),
            ("point8XLumaCurve", ("Point 8 X Luma Curve",)),
            ("point8YLumaCurve", ("Point 8 Y Luma Curve",)),
            ("point9XLumaCurve", ("Point 9 X Luma Curve",)),
            ("point9YLumaCurve", ("Point 9 Y Luma Curve",)),
            ("point10XLumaCurve23", ("Point 10 X Luma Curve[23]",)),
            ("point10YLumaCurve24", ("Point 10 Y Luma Curve[24]",)),
            ("point10XLumaCurve25", ("Point 10 X Luma Curve[25]",)),
            ("point10YLumaCurve26", ("Point 10 Y Luma Curve[26]",)),
            ("point10XLumaCurve27", ("Point 10 X Luma Curve[27]",)),
            ("point10YLumaCurve28", ("Point 10 Y Luma Curve[28]",)),
            ("point10XLumaCurve29", ("Point 10 X Luma Curve[29]",)),
            ("point10YLumaCurve30", ("Point 10 Y Luma Curve[30]",)),
            ("point10XLumaCurve31", ("Point 10 X Luma Curve[31]",)),
            ("point10YLumaCurve32", ("Point 10 Y Luma Curve[32]",)),
            ("point10XLumaCurve33", ("Point 10 X Luma Curve[33]",)),
            ("point10YLumaCurve34", ("Point 10 Y Luma Curve[34]",)),
            ("point10XLumaCurve35", ("Point 10 X Luma Curve[35]",)),
            ("point10YLumaCurve36", ("Point 10 Y Luma Curve[36]",)),
            ("startThreshold46", ("Start Threshold[46]",)),
            ("startSoftness47", ("Start Softness[47]",)),
            ("endThreshold48", ("End Threshold[48]",)),
            ("endSoftness49", ("End Softness[49]",)),
            ("startThreshold54", ("Start Threshold[54]",)),
            ("startSoftness55", ("Start Softness[55]",)),
            ("endThreshold56", ("End Threshold[56]",)),
            ("endSoftness57", ("End Softness[57]",)),
            ("startThreshold62", ("Start Threshold[62]",)),
            ("startSoftness63", ("Start Softness[63]",)),
            ("endThreshold64", ("End Threshold[64]",)),
            ("endSoftness65", ("End Softness[65]",)),
            ("soften", ("Soften",)),
            ("edgeThinning", ("Edge Thinning",)),
            ("invert", ("Invert",)),
        ),
    },
    "AE.ADBE Noise": {
        "tool": "apply_noise_effect",
        "displayName": "Noise",
        "params": (
            ("noiseAmount", ("杂色数量", "Amount of Noise")),
            ("noiseType", ("杂色类型", "Noise Type")),
            ("clipping", ("剪切", "Clip Result Values", "Clipping")),
        ),
    },
    "AE.ADBE Venetian Blinds": {
        "tool": "apply_venetian_blinds_effect",
        "displayName": "Venetian Blinds",
        "params": (
            ("transitionCompletion", ("Transition Completion", "过渡完成")),
            ("direction", ("Direction", "方向")),
            ("width", ("Width", "宽度")),
            ("feather", ("Feather", "羽化")),
        ),
    },
    "AE.ADBE Posterize Time": {
        "tool": "apply_posterize_time_effect",
        "displayName": "Posterize Time",
        "params": (
            ("frameRate", ("帧速率", "Frame Rate")),
        ),
    },
    "AE.ADBE Legacy Key Luma": {
        "tool": "apply_luma_key_effect",
        "displayName": "Luma Key",
        "params": (
            ("threshold", ("阈值", "Threshold")),
            ("cutoff", ("屏蔽度", "Cutoff")),
        ),
    },
    "AE.ADBE Bevel Alpha": {
        "tool": "apply_bevel_alpha_effect",
        "displayName": "Bevel Alpha",
        "params": (
            ("edgeThickness", ("Edge Thickness",)),
            ("lightAngle", ("Light Angle",)),
            ("lightIntensity", ("Light Intensity",)),
            ("lightColor", ("Light Color",)),
        ),
    },
    "AE.ADBE 4ColorGradient": {
        "tool": "apply_four_color_gradient_effect",
        "displayName": "4-Color Gradient",
        "params": (
            ("point1", ("点 1", "Point 1")),
            ("color1", ("颜色 1", "Color 1")),
            ("point2", ("点 2", "Point 2")),
            ("color2", ("颜色 2", "Color 2")),
            ("point3", ("点 3", "Point 3")),
            ("color3", ("颜色 3", "Color 3")),
            ("point4", ("点 4", "Point 4")),
            ("color4", ("颜色 4", "Color 4")),
            ("blend", ("混合", "Blend")),
            ("dither", ("抖动", "Dither")),
            ("opacity", ("不透明度", "Opacity")),
            ("blendMode", ("混合模式", "Blending Mode", "Blend Mode")),
        ),
    },
}


def build_promoted_typed_effect_args(
    clip_alias: str,
    component_alias: str,
    component_snapshot: dict[str, Any],
    params: tuple[tuple[str, tuple[str, ...]], ...],
) -> dict[str, Any]:
    args: dict[str, Any] = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    for logical_name, aliases in params:
        value = property_value(component_snapshot, *aliases)
        if value is not None:
            args[logical_name] = value
        maybe_assign_keyframes(args, logical_name, property_keyframes(component_snapshot, *aliases))
    return args


def build_motion_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args: dict[str, Any] = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    maybe_assign(args, "position", normalize_point(property_value(snapshot, "位置", "Position")))
    maybe_assign(args, "scale", property_value(snapshot, "缩放", "Scale"))
    maybe_assign(args, "scaleWidth", property_value(snapshot, "缩放宽度", "Scale Width"))
    maybe_assign(args, "uniformScale", property_value(snapshot, "等比缩放", "Uniform Scale"))
    maybe_assign(args, "rotation", property_value(snapshot, "旋转", "Rotation"))
    maybe_assign(args, "anchorPoint", normalize_point(property_value(snapshot, "锚点", "Anchor Point")))
    maybe_assign(args, "antiFlicker", property_value(snapshot, "防闪烁滤镜", "Anti-flicker Filter"))
    if args.get("antiFlicker") == 0:
        args.pop("antiFlicker")
    maybe_assign(args, "cropLeft", property_value(snapshot, "裁剪左侧", "Crop Left"))
    maybe_assign(args, "cropTop", property_value(snapshot, "裁剪顶部", "Crop Top"))
    maybe_assign(args, "cropRight", property_value(snapshot, "裁剪右侧", "Crop Right"))
    maybe_assign(args, "cropBottom", property_value(snapshot, "裁剪底部", "Crop Bottom"))

    maybe_assign_keyframes(args, "position", property_keyframes(snapshot, "位置", "Position"))
    maybe_assign_keyframes(args, "scale", property_keyframes(snapshot, "缩放", "Scale"))
    maybe_assign_keyframes(args, "scaleWidth", property_keyframes(snapshot, "缩放宽度", "Scale Width"))
    maybe_assign_keyframes(args, "uniformScale", property_keyframes(snapshot, "等比缩放", "Uniform Scale"))
    maybe_assign_keyframes(args, "rotation", property_keyframes(snapshot, "旋转", "Rotation"))
    maybe_assign_keyframes(args, "anchorPoint", property_keyframes(snapshot, "锚点", "Anchor Point"))
    return args


def build_opacity_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args: dict[str, Any] = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    maybe_assign(args, "opacity", property_value(snapshot, "不透明度", "Opacity"))
    blend_mode = property_value(snapshot, "混合模式", "Blend Mode")
    if blend_mode is not None:
        args["blendMode"] = blend_mode_to_semantic(blend_mode)
    maybe_assign_keyframes(args, "opacity", property_keyframes(snapshot, "不透明度", "Opacity"))
    maybe_assign_keyframes(
        args,
        "blendMode",
        map_keyframe_values(
            property_keyframes(snapshot, "混合模式", "Blend Mode"),
            blend_mode_to_semantic,
        ),
    )
    return args


def default_motion_args(clip_alias: str) -> dict[str, Any]:
    return {
        "clipAlias": clip_alias,
        "componentAlias": f"component:{sanitize_alias_fragment(clip_alias)}:1:AE.ADBE_Motion",
        "position": [0.5, 0.5],
        "scale": 100,
        "scaleWidth": 100,
        "uniformScale": True,
        "rotation": 0,
        "anchorPoint": [0.5, 0.5],
        "cropLeft": 0,
        "cropTop": 0,
        "cropRight": 0,
        "cropBottom": 0,
    }


def default_opacity_args(clip_alias: str) -> dict[str, Any]:
    return {
        "clipAlias": clip_alias,
        "componentAlias": f"component:{sanitize_alias_fragment(clip_alias)}:0:AE.ADBE_Opacity",
        "opacity": 100,
        "blendMode": "normal",
    }


def build_track_matte_args(
    clip_alias: str,
    component_alias: str,
    snapshot: dict[str, Any],
    *,
    video_tracks: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    legacy_matte_reference = property_value(snapshot, "遮罩:", "遮罩", "Matte:", "Matte")
    matte_reference = None
    clip_node_id = str(clip_alias).split(":", 1)[-1]
    for track in video_tracks or []:
        if not isinstance(track, dict):
            continue
        for clip in track.get("clips") or []:
            if not isinstance(clip, dict) or str(clip.get("node_id")) != clip_node_id:
                continue
            for source_component in clip.get("components") or []:
                if not isinstance(source_component, dict):
                    continue
                if source_component.get("match_name") != "AE.ADBE Legacy Key Track Matte":
                    continue
                for prop in source_component.get("properties") or []:
                    if isinstance(prop, dict) and prop.get("index") == 0:
                        matte_reference = prop.get("value")
                        break
                break
            break
        if matte_reference is not None:
            break

    if matte_reference is not None:
        matte_track_index = track_matte_reference_to_index(matte_reference, video_tracks)
    else:
        # Legacy component snapshots come from Premiere's selector UI and use
        # the displayed one-based track number.  Prefer that interpretation;
        # retain the ID path only for older snapshots whose value lies outside
        # the displayed-track range.
        try:
            legacy_number = int(legacy_matte_reference)
        except (TypeError, ValueError):
            legacy_number = None
        if legacy_number is not None and 1 <= legacy_number <= len(video_tracks or []):
            matte_track_index = legacy_number - 1
        else:
            matte_track_index = track_matte_reference_to_index(
                legacy_matte_reference, video_tracks
            )
    composite_using = property_value(
        snapshot,
        "合成方式:",
        "合成方式",
        "Composite Using:",
        "Composite Using",
    )
    return {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
        "matteVideoTrackIndex": matte_track_index,
        "compositeUsing": track_matte_composite_to_semantic(composite_using),
        "reverse": property_value(snapshot, "反向", "Reverse"),
    }


def build_tint_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    maybe_assign(args, "mapBlackTo", normalize_color(property_value(snapshot, "将黑色映射到", "Map Black To")))
    maybe_assign(args, "mapWhiteTo", normalize_color(property_value(snapshot, "将白色映射到", "Map White To")))
    maybe_assign(args, "amountToTint", property_value(snapshot, "着色量", "Amount to Tint"))
    maybe_assign_keyframes(args, "amountToTint", property_keyframes(snapshot, "着色量", "Amount to Tint"))
    return args


def build_transform_args(
    clip_alias: str,
    component_alias: str,
    snapshot: dict[str, Any],
    *,
    variant: str,
) -> dict[str, Any]:
    args: dict[str, Any] = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
        "variant": variant,
    }
    maybe_assign(args, "position", normalize_point(property_value(snapshot, "位置", "Position")))
    maybe_assign(args, "scaleWidth", property_value(snapshot, "缩放宽度", "Scale Width"))
    maybe_assign(args, "scaleHeight", property_value(snapshot, "缩放高度", "Scale Height"))
    maybe_assign(args, "rotation", property_value(snapshot, "旋转", "Rotation"))
    maybe_assign(args, "opacity", property_value(snapshot, "不透明度", "Opacity"))
    maybe_assign(args, "anchorPoint", normalize_point(property_value(snapshot, "锚点", "Anchor Point")))
    maybe_assign(args, "skew", property_value(snapshot, "倾斜", "Skew"))
    maybe_assign(args, "skewAxis", property_value(snapshot, "倾斜轴", "Skew Axis"))
    maybe_assign(args, "shutterAngle", property_value(snapshot, "快门角度", "Shutter Angle"))
    sampling = property_value(snapshot, "采样", "Sampling")
    if sampling is not None:
        args["sampling"] = transform_sampling_to_semantic(sampling)

    for logical_name, aliases in (
        ("position", ("位置", "Position")),
        ("scaleWidth", ("缩放宽度", "Scale Width")),
        ("scaleHeight", ("缩放高度", "Scale Height")),
        ("rotation", ("旋转", "Rotation")),
        ("opacity", ("不透明度", "Opacity")),
        ("anchorPoint", ("锚点", "Anchor Point")),
        ("skew", ("倾斜", "Skew")),
        ("skewAxis", ("倾斜轴", "Skew Axis")),
    ):
        maybe_assign_keyframes(args, logical_name, property_keyframes(snapshot, *aliases))
    return args


def build_mirror_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    maybe_assign(args, "reflectionCenter", normalize_point(property_value(snapshot, "反射中心", "Reflection Center")))
    maybe_assign(args, "reflectionAngle", property_value(snapshot, "反射角度", "Reflection Angle"))
    maybe_assign_keyframes(args, "reflectionCenter", property_keyframes(snapshot, "反射中心", "Reflection Center"))
    maybe_assign_keyframes(args, "reflectionAngle", property_keyframes(snapshot, "反射角度", "Reflection Angle"))
    return args


def build_crop_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    for logical_name, aliases in (
        ("left", ("左侧", "Left")),
        ("top", ("顶部", "Top")),
        ("right", ("右侧", "Right")),
        ("bottom", ("底部", "Bottom")),
        ("edgeFeather", ("羽化边缘", "Edge Feather")),
    ):
        maybe_assign(args, logical_name, property_value(snapshot, *aliases))
        maybe_assign_keyframes(args, logical_name, property_keyframes(snapshot, *aliases))
    return args


def build_drop_shadow_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    maybe_assign(args, "shadowColor", normalize_color(property_value(snapshot, "阴影颜色", "Shadow Color")))
    maybe_assign(args, "opacity", property_value(snapshot, "不透明度", "Opacity"))
    maybe_assign(args, "direction", property_value(snapshot, "方向", "Direction"))
    maybe_assign(args, "distance", property_value(snapshot, "距离", "Distance"))
    maybe_assign(args, "softness", property_value(snapshot, "柔和度", "Softness"))
    maybe_assign(args, "shadowOnly", property_value(snapshot, "仅阴影", "Shadow Only"))
    for logical_name, aliases in (
        ("opacity", ("不透明度", "Opacity")),
        ("distance", ("距离", "Distance")),
        ("softness", ("柔和度", "Softness")),
    ):
        maybe_assign_keyframes(args, logical_name, property_keyframes(snapshot, *aliases))
    return args


def build_set_matte_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
        "matteReference": copy.deepcopy(property_value(snapshot, "Take Matte From Layer")),
        "useForMatte": copy.deepcopy(property_value(snapshot, "Use For Matte")),
        "ifLayerSizesDiffer": property_value(snapshot, "If Layer Sizes Differ"),
    }


def build_ramp_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    maybe_assign(args, "startPoint", normalize_point(property_value(snapshot, "渐变起点", "Start of Ramp")))
    maybe_assign(args, "endPoint", normalize_point(property_value(snapshot, "渐变终点", "End of Ramp")))
    maybe_assign(args, "startColor", normalize_color(property_value(snapshot, "起始颜色", "Start Color")))
    maybe_assign(args, "endColor", normalize_color(property_value(snapshot, "结束颜色", "End Color")))
    ramp_shape = property_value(snapshot, "渐变形状", "Ramp Shape")
    if ramp_shape is not None:
        args["rampShape"] = ramp_shape_to_semantic(ramp_shape)
    maybe_assign(args, "rampScatter", property_value(snapshot, "渐变扩散", "Ramp Scatter"))
    maybe_assign(args, "blendWithOriginal", property_value(snapshot, "与原始图像混合", "Blend With Original"))
    for logical_name, aliases in (
        ("startPoint", ("渐变起点", "Start of Ramp")),
        ("endPoint", ("渐变终点", "End of Ramp")),
        ("blendWithOriginal", ("与原始图像混合", "Blend With Original")),
    ):
        maybe_assign_keyframes(args, logical_name, property_keyframes(snapshot, *aliases))
    return args


def build_fast_blur_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    maybe_assign(args, "blurriness", property_value(snapshot, "模糊度", "Blurriness"))
    maybe_assign(args, "blurDimensions", property_value(snapshot, "模糊维度", "Blur Dimensions"))
    maybe_assign_keyframes(args, "blurriness", property_keyframes(snapshot, "模糊度", "Blurriness"))
    maybe_assign_keyframes(args, "blurDimensions", property_keyframes(snapshot, "模糊维度", "Blur Dimensions"))
    return args


def build_offset_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    maybe_assign(args, "shiftCenterTo", normalize_point(property_value(snapshot, "将中心移位至", "Shift Center To")))
    maybe_assign(args, "blendWithOriginal", property_value(snapshot, "与原始图像混合", "Blend With Original"))
    maybe_assign_keyframes(args, "shiftCenterTo", property_keyframes(snapshot, "将中心移位至", "Shift Center To"))
    return args


def build_gaussian_blur_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    maybe_assign(args, "blurriness", property_value(snapshot, "模糊度", "Blurriness"))
    maybe_assign(args, "blurDimensions", property_value(snapshot, "模糊尺寸", "Blur Dimensions"))
    maybe_assign_keyframes(args, "blurriness", property_keyframes(snapshot, "模糊度", "Blurriness"))
    return args


def build_corner_pin_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    for logical_name, aliases in (
        ("upperLeft", ("左上", "Upper Left")),
        ("upperRight", ("右上", "Upper Right")),
        ("lowerLeft", ("左下", "Lower Left")),
        ("lowerRight", ("右下", "Lower Right")),
    ):
        maybe_assign(args, logical_name, normalize_point(property_value(snapshot, *aliases)))
        maybe_assign_keyframes(args, logical_name, property_keyframes(snapshot, *aliases))
    return args


def build_wave_warp_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    for logical_name, aliases in (
        ("waveType", ("波形类型", "Wave Type")),
        ("waveHeight", ("波形高度", "Wave Height")),
        ("waveWidth", ("波形宽度", "Wave Width")),
        ("direction", ("方向", "Direction")),
        ("waveSpeed", ("波形速度", "Wave Speed")),
        ("pinning", ("固定", "Pinning")),
        ("phase", ("相位", "Phase")),
        ("antiAlias", ("消除锯齿（最佳品质）", "Antialiasing")),
    ):
        maybe_assign(args, logical_name, property_value(snapshot, *aliases))
        maybe_assign_keyframes(args, logical_name, property_keyframes(snapshot, *aliases))
    return args


def build_basic_3d_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    maybe_assign(args, "swivel", property_value(snapshot, "旋转", "Swivel"))
    maybe_assign(args, "tilt", property_value(snapshot, "倾斜", "Tilt"))
    maybe_assign(args, "distanceToImage", property_value(snapshot, "与图像的距离", "Distance To Image"))
    maybe_assign(args, "specularHighlight", property_value(snapshot, "镜面高光", "Specular Highlight"))
    maybe_assign(args, "preview", property_value(snapshot, "预览", "Preview"))
    for logical_name, aliases in (
        ("swivel", ("旋转", "Swivel")),
        ("tilt", ("倾斜", "Tilt")),
        ("distanceToImage", ("与图像的距离", "Distance To Image")),
    ):
        maybe_assign_keyframes(args, logical_name, property_keyframes(snapshot, *aliases))
    return args


def build_linear_wipe_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    maybe_assign(args, "transitionCompletion", property_value(snapshot, "过渡完成", "Transition Completion"))
    maybe_assign(args, "wipeAngle", property_value(snapshot, "擦除角度", "Wipe Angle"))
    maybe_assign(args, "feather", property_value(snapshot, "羽化", "Feather"))
    maybe_assign_keyframes(args, "transitionCompletion", property_keyframes(snapshot, "过渡完成", "Transition Completion"))
    maybe_assign_keyframes(args, "wipeAngle", property_keyframes(snapshot, "擦除角度", "Wipe Angle"))
    return args


def build_color_balance_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    for logical_name in ("red", "green", "blue"):
        maybe_assign(args, logical_name, property_value(snapshot, logical_name.capitalize(), logical_name.capitalize()))
        maybe_assign_keyframes(args, logical_name, property_keyframes(snapshot, logical_name.capitalize(), logical_name.capitalize()))
    return args


def build_brightness_contrast_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    maybe_assign(args, "brightness", property_value(snapshot, "亮度", "Brightness"))
    maybe_assign(args, "contrast", property_value(snapshot, "对比度", "Contrast"))
    maybe_assign_keyframes(args, "brightness", property_keyframes(snapshot, "亮度", "Brightness"))
    maybe_assign_keyframes(args, "contrast", property_keyframes(snapshot, "对比度", "Contrast"))
    return args


def build_hls_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    for logical_name, aliases in (
        ("hue", ("Hue",)),
        ("lightness", ("Lightness",)),
        ("saturation", ("Saturation",)),
    ):
        maybe_assign(args, logical_name, property_value(snapshot, *aliases))
        maybe_assign_keyframes(args, logical_name, property_keyframes(snapshot, *aliases))
    return args


def build_procamp_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    for logical_name, aliases in (
        ("brightness", ("亮度", "Brightness")),
        ("contrast", ("对比度", "Contrast")),
        ("hue", ("色相", "Hue")),
        ("saturation", ("饱和度", "Saturation")),
        ("splitPercent", ("拆分百分比", "Split Percent")),
    ):
        maybe_assign(args, logical_name, property_value(snapshot, *aliases))
        maybe_assign_keyframes(args, logical_name, property_keyframes(snapshot, *aliases))
    return args


def build_ultra_key_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    maybe_assign(args, "keyColor", normalize_color(property_value(snapshot, "主要颜色", "Key Color")))
    for logical_name, aliases in (
        ("transparency", ("透明度", "Transparency")),
        ("highlight", ("高光", "Highlight")),
        ("shadow", ("阴影", "Shadow")),
        ("tolerance", ("容差", "Tolerance")),
        ("pedestal", ("基值", "Pedestal")),
        ("choke", ("抑制", "Choke")),
        ("soften", ("柔化", "Soften")),
        ("contrast", ("对比度", "Contrast")),
        ("midpoint", ("中间点", "Midpoint")),
        ("keySaturation", ("饱和度", "Saturation")),
        ("spill", ("溢出", "Spill")),
        ("desaturate", ("降低饱和度", "Desaturate")),
        ("luma", ("亮度", "Luma")),
        ("keyHue", ("色相", "Hue")),
        ("output", ("输出", "Output")),
        ("setting", ("设置", "Setting")),
    ):
        maybe_assign(args, logical_name, property_value(snapshot, *aliases))
    return args


def build_invert_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    maybe_assign(args, "channel", property_value(snapshot, "声道", "Channel"))
    maybe_assign(args, "blendWithOriginal", property_value(snapshot, "与原始图像混合", "Blend With Original"))
    maybe_assign_keyframes(args, "blendWithOriginal", property_keyframes(snapshot, "与原始图像混合", "Blend With Original"))
    return args


def build_text_document_from_text_layer(text_layer: dict[str, Any]) -> dict[str, Any]:
    source_text = text_layer.get("sourceText") or {}
    style = source_text.get("style") or {}

    def style_value(style_payload: Any) -> Any:
        if not isinstance(style_payload, dict):
            return None
        if style_payload.get("value") is not None:
            return style_payload.get("value")
        runs = style_payload.get("runs") or []
        if isinstance(runs, list) and runs:
            first = runs[0]
            if isinstance(first, dict) and first.get("value") is not None:
                return first.get("value")
        return None

    text_document: dict[str, Any] = {
        "text": text_layer.get("text") or source_text.get("text") or "",
    }

    maybe_assign(text_document, "fontName", style_value(style.get("font_name")))
    maybe_assign(text_document, "fontSize", style_value(style.get("font_size")))
    maybe_assign(text_document, "fillColor", normalize_color(style_value(style.get("fill_color")) or text_layer.get("fill_color")))
    maybe_assign(text_document, "strokeColor", normalize_color(style_value(style.get("stroke_color"))))
    maybe_assign(text_document, "strokeWidth", style_value(style.get("stroke_width")))
    maybe_assign(text_document, "tracking", text_layer.get("tracking") or style_value(style.get("tracking")))
    maybe_assign(text_document, "leading", text_layer.get("leading") or source_text.get("leading"))
    maybe_assign(text_document, "alignment", text_layer.get("alignment") or text_layer.get("alignment_label"))
    maybe_assign(text_document, "fauxBold", text_layer.get("faux_bold") if text_layer.get("faux_bold") is not None else style_value(style.get("faux_bold")))
    maybe_assign(text_document, "fauxItalic", text_layer.get("faux_italic") if text_layer.get("faux_italic") is not None else style_value(style.get("faux_italic")))
    maybe_assign(text_document, "capsOption", text_layer.get("caps_option") if text_layer.get("caps_option") is not None else style_value(style.get("caps_option")))
    maybe_assign(text_document, "textMode", text_layer.get("textMode") or source_text.get("text_mode") or source_text.get("textMode"))
    maybe_assign(text_document, "bounds", copy.deepcopy(text_layer.get("bounds") or source_text.get("bounds")))
    maybe_assign(text_document, "textModeSource", text_layer.get("textModeSource") or source_text.get("text_mode_source") or source_text.get("textModeSource"))
    maybe_assign(text_document, "textModeExecution", text_layer.get("textModeExecution") or source_text.get("text_mode_execution") or source_text.get("textModeExecution"))
    maybe_assign(text_document, "textModeConfidence", text_layer.get("textModeConfidence") or source_text.get("text_mode_confidence") or source_text.get("textModeConfidence"))
    if style:
        text_document["styleRuns"] = copy.deepcopy(style)
    if source_text:
        text_document["rawSourceText"] = copy.deepcopy(source_text)
    return text_document


def build_mask_sides_from_component_snapshot(component_snapshot: dict[str, Any] | None) -> dict[str, bool] | None:
    if not isinstance(component_snapshot, dict):
        return None
    mask_sides = {
        "top": property_value(component_snapshot, "顶部", "Top"),
        "bottom": property_value(component_snapshot, "底部", "Bottom"),
        "left": property_value(component_snapshot, "左侧", "Left"),
        "right": property_value(component_snapshot, "右侧", "Right"),
    }
    if any(value is not None for value in mask_sides.values()):
        return {key: bool(value) for key, value in mask_sides.items() if value is not None}
    return None


def build_shape_spec_from_shape_layer(shape_layer: dict[str, Any]) -> dict[str, Any]:
    shape_spec: dict[str, Any] = {}
    for src_key, dst_key in (
        ("path", "path"),
        ("appearance", "appearance"),
        ("position", "position"),
        ("scale", "scale"),
        ("horizontalScale", "horizontalScale"),
        ("rotation", "rotation"),
        ("opacity", "opacity"),
        ("anchorPoint", "anchorPoint"),
    ):
        maybe_assign(shape_spec, dst_key, copy.deepcopy(shape_layer.get(src_key)))
    return shape_spec


def build_graphic_group_args(clip_alias: str, component_alias: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    args: dict[str, Any] = {
        "clipAlias": clip_alias,
        "componentAlias": component_alias,
    }
    maybe_assign(args, "position", normalize_point(property_value(snapshot, "位置", "Position")))
    maybe_assign(args, "scale", property_value(snapshot, "缩放", "Scale"))
    maybe_assign(args, "scaleWidth", property_value(snapshot, "缩放宽度", "Scale Width"))
    maybe_assign(args, "uniformScale", property_value(snapshot, "等比缩放", "Uniform Scale"))
    maybe_assign(args, "rotation", property_value(snapshot, "旋转", "Rotation"))
    maybe_assign(args, "anchorPoint", normalize_point(property_value(snapshot, "锚点", "Anchor Point")))
    for name, aliases in (
        ("position", ("位置", "Position")),
        ("scale", ("缩放", "Scale")),
        ("scaleWidth", ("缩放宽度", "Scale Width")),
        ("uniformScale", ("等比缩放", "Uniform Scale")),
        ("rotation", ("旋转", "Rotation")),
        ("anchorPoint", ("锚点", "Anchor Point")),
    ):
        maybe_assign_keyframes(args, name, property_keyframes(snapshot, *aliases))
    return args


def convert_create_graphic_clip(call: dict[str, Any]) -> list[dict[str, Any]]:
    args = get_args(call)
    graphic_spec = args.get("graphicSpec") or {}
    if not isinstance(graphic_spec, dict):
        return [copy.deepcopy(call)]

    insert_args = {
        "clipAlias": args.get("clipAlias"),
        "sequenceAlias": args.get("sequenceAlias"),
        "trackIndex": args.get("trackIndex"),
        "startTimeSeconds": args.get("startTimeSeconds"),
        "durationSeconds": args.get("durationSeconds"),
        "name": args.get("name"),
        "disabled": args.get("disabled"),
    }
    maybe_assign(insert_args, "sourceProjectItemAlias", args.get("sourceProjectItemAlias"))
    # Reverse playback is a clip-level flag like `disabled`; without forwarding it
    # here the graphic branch would silently drop it (create_clip_from_project_item
    # keeps it automatically because unmatched tools are passed through verbatim).
    maybe_assign(
        insert_args,
        "playBackwards",
        args.get("playBackwards", args.get("play_backwards")),
    )
    if isinstance(args.get("sourceMaterial"), dict):
        insert_args["sourceMaterial"] = copy.deepcopy(args.get("sourceMaterial"))

    converted: list[dict[str, Any]] = [
        make_call(
            call,
            "insert_graphic_clip",
            insert_args,
        )
    ]

    vector_motion = graphic_spec.get("vectorMotion")
    if isinstance(vector_motion, dict):
        component_alias = build_component_alias(args.get("clipAlias"), vector_motion)
        converted.append(
            make_call(
                call,
                "set_graphic_group_transform",
                build_graphic_group_args(str(args.get("clipAlias") or ""), component_alias, vector_motion),
            )
        )

    for text_layer in graphic_spec.get("textLayers") or []:
        if not isinstance(text_layer, dict):
            continue
        component_snapshot = text_layer.get("componentSnapshot") if isinstance(text_layer.get("componentSnapshot"), dict) else {}
        text_args = {
            "clipAlias": args.get("clipAlias"),
            "componentAlias": build_component_alias(args.get("clipAlias"), text_layer),
            "textDocument": build_text_document_from_text_layer(text_layer),
        }
        maybe_assign(text_args, "position", normalize_point(text_layer.get("position")))
        maybe_assign(text_args, "scale", text_layer.get("scale"))
        maybe_assign(text_args, "horizontalScale", text_layer.get("horizontalScale"))
        maybe_assign(text_args, "uniformScale", text_layer.get("uniformScale"))
        maybe_assign(text_args, "rotation", text_layer.get("rotation"))
        maybe_assign(text_args, "opacity", text_layer.get("opacity"))
        maybe_assign(text_args, "anchorPoint", normalize_point(text_layer.get("anchorPoint")))
        maybe_assign(text_args, "parentWidth", property_value(component_snapshot, "父级宽度", "Parent Width"))
        maybe_assign(text_args, "parentHeight", property_value(component_snapshot, "父级高度", "Parent Height"))
        maybe_assign(text_args, "parentRotation", property_value(component_snapshot, "父级旋转", "Parent Rotation"))
        maybe_assign(text_args, "maskSides", build_mask_sides_from_component_snapshot(component_snapshot))
        converted.append(
            make_call(
                call,
                "add_graphic_text_layer",
                text_args,
            )
        )

    for shape_layer in graphic_spec.get("shapeLayers") or []:
        if not isinstance(shape_layer, dict):
            continue
        converted.append(
            make_call(
                call,
                "add_graphic_shape_layer",
                {
                    "clipAlias": args.get("clipAlias"),
                    "componentAlias": build_component_alias(args.get("clipAlias"), shape_layer),
                    "shapeSpec": build_shape_spec_from_shape_layer(shape_layer),
                },
            )
        )
    return converted


def convert_apply_clip_component_snapshot(
    call: dict[str, Any],
    *,
    video_tracks: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    args = get_args(call)
    clip_alias = args.get("clipAlias")
    component_snapshot = args.get("componentSnapshot")
    if not clip_alias or not isinstance(component_snapshot, dict):
        return [copy.deepcopy(call)]

    component_alias = build_component_alias(clip_alias, component_snapshot)
    match_name = str(component_snapshot.get("matchName") or "")
    tool_name: str | None = None
    typed_args: dict[str, Any] | None = None

    if match_name == "AE.ADBE Motion":
        tool_name, typed_args = "set_clip_motion", build_motion_args(clip_alias, component_alias, component_snapshot)
    elif match_name == "AE.ADBE Opacity":
        tool_name, typed_args = "set_clip_opacity", build_opacity_args(clip_alias, component_alias, component_snapshot)
    elif match_name == "AE.ADBE Legacy Key Track Matte":
        tool_name, typed_args = "apply_track_matte_component", build_track_matte_args(
            clip_alias,
            component_alias,
            component_snapshot,
            video_tracks=video_tracks,
        )
    elif match_name == "AE.ADBE Tint":
        tool_name, typed_args = "apply_tint_effect", build_tint_args(clip_alias, component_alias, component_snapshot)
    elif match_name == "AE.ADBE Geometry":
        tool_name, typed_args = "apply_transform_effect", build_transform_args(
            clip_alias, component_alias, component_snapshot, variant="geometry"
        )
    elif match_name == "AE.ADBE Geometry2":
        tool_name, typed_args = "apply_transform_effect", build_transform_args(
            clip_alias, component_alias, component_snapshot, variant="geometry2"
        )
    elif match_name == "AE.ADBE Mirror":
        tool_name, typed_args = "apply_mirror_effect", build_mirror_args(clip_alias, component_alias, component_snapshot)
    elif match_name == "AE.ADBE AECrop":
        tool_name, typed_args = "apply_crop_effect", build_crop_args(clip_alias, component_alias, component_snapshot)
    elif match_name == "AE.ADBE Drop Shadow":
        tool_name, typed_args = "apply_drop_shadow_effect", build_drop_shadow_args(
            clip_alias, component_alias, component_snapshot
        )
    elif match_name == "AE.ADBE Set Matte2":
        tool_name, typed_args = "apply_set_matte_effect", build_set_matte_args(
            clip_alias, component_alias, component_snapshot
        )
    elif match_name == "AE.ADBE Ramp":
        tool_name, typed_args = "apply_ramp_effect", build_ramp_args(clip_alias, component_alias, component_snapshot)
    elif match_name == "AE.ADBE Fast Blur":
        tool_name, typed_args = "apply_fast_blur_effect", build_fast_blur_args(
            clip_alias, component_alias, component_snapshot
        )
    elif match_name == "AE.ADBE Offset":
        tool_name, typed_args = "apply_offset_effect", build_offset_args(clip_alias, component_alias, component_snapshot)
    elif match_name == "AE.ADBE Gaussian Blur 2":
        tool_name, typed_args = "apply_gaussian_blur_effect", build_gaussian_blur_args(
            clip_alias, component_alias, component_snapshot
        )
    elif match_name == "AE.ADBE Corner Pin":
        tool_name, typed_args = "apply_corner_pin_effect", build_corner_pin_args(
            clip_alias, component_alias, component_snapshot
        )
    elif match_name == "AE.ADBE Wave Warp":
        tool_name, typed_args = "apply_wave_warp_effect", build_wave_warp_args(
            clip_alias, component_alias, component_snapshot
        )
    elif match_name == "AE.ADBE Basic 3D":
        tool_name, typed_args = "apply_basic_3d_effect", build_basic_3d_args(
            clip_alias, component_alias, component_snapshot
        )
    elif match_name == "AE.ADBE Linear Wipe":
        tool_name, typed_args = "apply_linear_wipe_effect", build_linear_wipe_args(
            clip_alias, component_alias, component_snapshot
        )
    elif match_name == "PR.ADBE Color Balance":
        tool_name, typed_args = "apply_color_balance_effect", build_color_balance_args(
            clip_alias, component_alias, component_snapshot
        )
    elif match_name == "AE.ADBE Brightness & Contrast 2":
        tool_name, typed_args = "apply_brightness_contrast_effect", build_brightness_contrast_args(
            clip_alias, component_alias, component_snapshot
        )
    elif match_name == "AE.ADBE Color Balance (HLS)":
        tool_name, typed_args = "apply_hls_color_balance_effect", build_hls_args(
            clip_alias, component_alias, component_snapshot
        )
    elif match_name == "AE.ADBE ProcAmp":
        tool_name, typed_args = "apply_procamp_effect", build_procamp_args(
            clip_alias, component_alias, component_snapshot
        )
    elif match_name == "AE.ADBE Ultra Key":
        tool_name, typed_args = "apply_ultra_key_effect", build_ultra_key_args(
            clip_alias, component_alias, component_snapshot
        )
    elif match_name == "AE.ADBE Invert":
        tool_name, typed_args = "apply_invert_effect", build_invert_args(clip_alias, component_alias, component_snapshot)
    elif match_name in PROMOTED_TYPED_EFFECTS:
        spec = PROMOTED_TYPED_EFFECTS[match_name]
        tool_name, typed_args = spec["tool"], build_promoted_typed_effect_args(
            clip_alias, component_alias, component_snapshot, spec["params"]
        )

    if tool_name and typed_args:
        meaningful_keys = [key for key in typed_args.keys() if key not in {"clipAlias", "componentAlias", "variant"}]
        if meaningful_keys:
            return [make_call(call, tool_name, typed_args)]

    return build_generic_fallback_calls(call, clip_alias, component_snapshot)


def convert_create_transition_from_snapshot(call: dict[str, Any]) -> list[dict[str, Any]]:
    args = get_args(call)
    snapshot = args.get("snapshot") or {}
    if not isinstance(snapshot, dict):
        return [copy.deepcopy(call)]
    is_audio = str(args.get("trackType") or snapshot.get("mediaType") or "").lower() == "audio"
    add_tool = "add_audio_transition" if is_audio else "add_video_transition"
    converted: list[dict[str, Any]] = [
        make_call(
            call,
            add_tool,
            {
                "transitionAlias": args.get("transitionAlias"),
                "sequenceAlias": args.get("sequenceAlias"),
                "trackIndex": args.get("trackIndex"),
                "nearTimeSeconds": args.get("nearTimeSeconds"),
                "matchName": snapshot.get("matchName"),
                "name": snapshot.get("name"),
                "durationSeconds": snapshot.get("durationSeconds"),
            },
        )
    ]
    if snapshot.get("durationSeconds") is not None:
        converted.append(
            make_call(
                call,
                "set_transition_duration",
                {
                    "transitionAlias": args.get("transitionAlias"),
                    "durationSeconds": snapshot.get("durationSeconds"),
                },
            )
        )
    return converted


def convert_tool_call_to_atomic_v1(
    call: dict[str, Any],
    *,
    video_tracks: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    call = map_interpolation(
        simplify_single_keyframes(reduce_dense_linear_keyframes(call)), names=True
    )
    tool_name = get_tool_name(call)
    if tool_name == "create_clip_from_project_item":
        converted = copy.deepcopy(call)
        args = get_args(converted)
        end_time = args.get("endTimeSeconds")
        if end_time is None:
            start = float(args.get("startTimeSeconds") or 0.0)
            if args.get("durationSeconds") is not None:
                duration = float(args["durationSeconds"])
            else:
                source_in = float(args.get("sourceInSeconds") or 0.0)
                source_out = float(args.get("sourceOutSeconds") or source_in)
                duration = max(0.0, source_out - source_in)
            end_time = start + duration
        ordered_args: dict[str, Any] = {}
        for key, value in args.items():
            if key == "endTimeSeconds":
                continue
            ordered_args[key] = value
            if key == "startTimeSeconds":
                ordered_args["endTimeSeconds"] = end_time
        if "endTimeSeconds" not in ordered_args:
            ordered_args["endTimeSeconds"] = end_time
        if ordered_args.get("disabled") is False:
            ordered_args.pop("disabled")
        ordered_args.pop("sourceType", None)
        track_type = str(ordered_args.get("trackType") or "").lower()
        if track_type == "video":
            ordered_args.pop("videoTrackIndex", None)
            if ordered_args.get("suppressLinkedAudio") is True and ordered_args.get("audioTrackIndex") == -1:
                ordered_args.pop("audioTrackIndex")
        elif track_type == "audio":
            ordered_args.pop("audioTrackIndex", None)
        omit_audio_only_video_args(ordered_args)
        omit_video_only_audio_args(ordered_args)
        converted["args"] = ordered_args
        return [converted]
    if tool_name == "set_clip_motion":
        converted = copy.deepcopy(call)
        args = get_args(converted)
        if args.get("antiFlicker") == 0:
            args.pop("antiFlicker")
        return [converted]
    if tool_name == "apply_clip_component_snapshot":
        return convert_apply_clip_component_snapshot(call, video_tracks=video_tracks)
    if tool_name == "create_graphic_clip":
        return convert_create_graphic_clip(call)
    if tool_name == "create_transition_from_snapshot":
        return convert_create_transition_from_snapshot(call)
    return [copy.deepcopy(call)]


def convert_tool_call_sequence_to_atomic_v1(
    tool_calls: list[dict[str, Any]] | None,
    *,
    video_tracks: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for call in tool_calls or []:
        if not isinstance(call, dict):
            continue
        converted.extend(convert_tool_call_to_atomic_v1(call, video_tracks=video_tracks))
    return ensure_visual_clip_base_properties(converted)


def is_visual_clip_create_call(call: dict[str, Any]) -> bool:
    tool_name = get_tool_name(call)
    args = get_args(call)
    if tool_name == "create_clip_from_project_item":
        return str(args.get("trackType") or "").lower() == "video"
    return tool_name == "insert_graphic_clip"


def ensure_visual_clip_base_properties(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    existing_motion_by_clip_alias: dict[str, dict[str, Any]] = {}
    existing_opacity_by_clip_alias: dict[str, dict[str, Any]] = {}
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        args = get_args(call)
        clip_alias = args.get("clipAlias")
        if not isinstance(clip_alias, str) or not clip_alias:
            continue
        tool_name = get_tool_name(call)
        if tool_name == "set_clip_motion":
            existing_motion_by_clip_alias.setdefault(clip_alias, call)
        elif tool_name == "set_clip_opacity":
            existing_opacity_by_clip_alias.setdefault(clip_alias, call)

    completed: list[dict[str, Any]] = []
    moved_call_ids: set[int] = set()
    for call in tool_calls:
        if id(call) in moved_call_ids:
            continue
        completed.append(call)
        if not isinstance(call, dict) or not is_visual_clip_create_call(call):
            continue
        clip_alias = get_args(call).get("clipAlias")
        if not isinstance(clip_alias, str) or not clip_alias:
            continue
        motion_call = existing_motion_by_clip_alias.get(clip_alias)
        if motion_call is not None:
            completed.append(motion_call)
            moved_call_ids.add(id(motion_call))
        else:
            completed.append(make_call(call, "set_clip_motion", default_motion_args(clip_alias)))
        opacity_call = existing_opacity_by_clip_alias.get(clip_alias)
        if opacity_call is not None:
            completed.append(opacity_call)
            moved_call_ids.add(id(opacity_call))
        else:
            completed.append(make_call(call, "set_clip_opacity", default_opacity_args(clip_alias)))
    return completed

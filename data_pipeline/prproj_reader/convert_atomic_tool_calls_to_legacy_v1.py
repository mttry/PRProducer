#!/usr/bin/env python3
"""Convert atomic Premiere tool calls back into executable legacy tool calls.

This bridges the training/inference-time atomic schema back to the legacy
`tool_calls.json` schema consumed by `tool_calls_to_uxp_plugin.py`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable

from premiere_effect_value_normalization import (
    blend_mode_to_execution,
    ramp_shape_to_execution,
    track_matte_composite_to_execution,
    track_matte_index_to_execution,
    transform_sampling_to_execution,
)


SCRIPT_DIR = Path(__file__).resolve().parent
LEGACY_TOOL_DEFINITIONS_PATH = SCRIPT_DIR / "uxp_reconstruction_tool_definitions.json"
ATOMIC_TOOL_DEFINITIONS_PATH = SCRIPT_DIR / "uxp_atomic_component_tool_definitions_v1.json"


COMPONENT_SPECS: dict[str, dict[str, Any]] = {
    "set_clip_motion": {
        "displayName": "Motion",
        "matchName": "AE.ADBE Motion",
        "props": {
            "position": "Position",
            "scale": "Scale",
            "scaleWidth": "Scale Width",
            "uniformScale": "Uniform Scale",
            "rotation": "Rotation",
            "anchorPoint": "Anchor Point",
            "antiFlicker": "Anti-flicker Filter",
            "cropLeft": "Crop Left",
            "cropTop": "Crop Top",
            "cropRight": "Crop Right",
            "cropBottom": "Crop Bottom",
        },
    },
    "set_clip_opacity": {
        "displayName": "Opacity",
        "matchName": "AE.ADBE Opacity",
        "props": {
            "opacity": "Opacity",
            "blendMode": "Blend Mode",
        },
    },
    "apply_track_matte_component": {
        "displayName": "Track Matte",
        "matchName": "AE.ADBE Legacy Key Track Matte",
        "props": {
            "matteVideoTrackIndex": "Track Matte Layer",
            "compositeUsing": "Composite Using",
            "reverse": "Reverse",
        },
    },
    "apply_tint_effect": {
        "displayName": "Tint",
        "matchName": "AE.ADBE Tint",
        "props": {
            "mapBlackTo": "Map Black To",
            "mapWhiteTo": "Map White To",
            "amountToTint": "Amount to Tint",
        },
    },
    "apply_transform_effect": {
        "displayName": "Transform",
        "matchName": "AE.ADBE Geometry",
        "variantMatchNames": {
            "geometry": "AE.ADBE Geometry",
            "geometry2": "AE.ADBE Geometry2",
        },
        "props": {
            "position": "Position",
            "scaleWidth": "Scale Width",
            "scaleHeight": "Scale Height",
            "rotation": "Rotation",
            "opacity": "Opacity",
            "anchorPoint": "Anchor Point",
            "skew": "Skew",
            "skewAxis": "Skew Axis",
            "shutterAngle": "Shutter Angle",
            "sampling": "Sampling",
        },
    },
    "apply_mirror_effect": {
        "displayName": "Mirror",
        "matchName": "AE.ADBE Mirror",
        "props": {
            "reflectionCenter": "Reflection Center",
            "reflectionAngle": "Reflection Angle",
        },
    },
    "apply_crop_effect": {
        "displayName": "Crop",
        "matchName": "AE.ADBE AECrop",
        "props": {
            "left": "Left",
            "top": "Top",
            "right": "Right",
            "bottom": "Bottom",
            "edgeFeather": "Edge Feather",
        },
    },
    "apply_drop_shadow_effect": {
        "displayName": "Drop Shadow",
        "matchName": "AE.ADBE Drop Shadow",
        "props": {
            "shadowColor": "Shadow Color",
            "opacity": "Opacity",
            "direction": "Direction",
            "distance": "Distance",
            "softness": "Softness",
            "shadowOnly": "Shadow Only",
        },
    },
    "apply_set_matte_effect": {
        "displayName": "Set Matte",
        "matchName": "AE.ADBE Set Matte2",
        "props": {
            "matteReference": "Take Matte From Layer",
            "useForMatte": "Use For Matte",
            "ifLayerSizesDiffer": "If Layer Sizes Differ",
        },
    },
    "apply_ramp_effect": {
        "displayName": "Ramp",
        "matchName": "AE.ADBE Ramp",
        "props": {
            "startPoint": "Start of Ramp",
            "startColor": "Start Color",
            "endPoint": "End of Ramp",
            "endColor": "End Color",
            "rampShape": "Ramp Shape",
            "rampScatter": "Ramp Scatter",
            "blendWithOriginal": "Blend With Original",
        },
        "propertyIndexes": {
            "startPoint": 0,
            "startColor": 1,
            "endPoint": 2,
            "endColor": 3,
            "rampShape": 4,
            "rampScatter": 5,
            "blendWithOriginal": 6,
        },
        "enumValues": {
            "rampShape": {
                "linear_ramp": 0,
                "radial_ramp": 1,
            },
        },
    },
    "apply_fast_blur_effect": {
        "displayName": "Fast Blur",
        "matchName": "AE.ADBE Fast Blur",
        "props": {
            "blurriness": "Blurriness",
            "blurDimensions": "Blur Dimensions",
        },
    },
    "apply_offset_effect": {
        "displayName": "Offset",
        "matchName": "AE.ADBE Offset",
        "props": {
            "shiftCenterTo": "Shift Center To",
            "blendWithOriginal": "Blend With Original",
        },
    },
    "apply_gaussian_blur_effect": {
        "displayName": "Gaussian Blur",
        "matchName": "AE.ADBE Gaussian Blur 2",
        "props": {
            "blurriness": "Blurriness",
            "blurDimensions": "Blur Dimensions",
        },
    },
    "apply_corner_pin_effect": {
        "displayName": "Corner Pin",
        "matchName": "AE.ADBE Corner Pin",
        "props": {
            "upperLeft": "Upper Left",
            "upperRight": "Upper Right",
            "lowerLeft": "Lower Left",
            "lowerRight": "Lower Right",
        },
    },
    "apply_wave_warp_effect": {
        "displayName": "Wave Warp",
        "matchName": "AE.ADBE Wave Warp",
        "props": {
            "waveType": "Wave Type",
            "waveHeight": "Wave Height",
            "waveWidth": "Wave Width",
            "direction": "Direction",
            "waveSpeed": "Wave Speed",
            "pinning": "Pinning",
            "phase": "Phase",
            "antiAlias": "Antialiasing",
        },
    },
    "apply_basic_3d_effect": {
        "displayName": "Basic 3D",
        "matchName": "AE.ADBE Basic 3D",
        "props": {
            "swivel": "Swivel",
            "tilt": "Tilt",
            "distanceToImage": "Distance To Image",
            "specularHighlight": "Specular Highlight",
            "preview": "Preview",
        },
    },
    "apply_linear_wipe_effect": {
        "displayName": "Linear Wipe",
        "matchName": "AE.ADBE Linear Wipe",
        "props": {
            "transitionCompletion": "Transition Completion",
            "wipeAngle": "Wipe Angle",
            "feather": "Feather",
        },
    },
    "apply_block_dissolve_effect": {
        "displayName": "Block Dissolve",
        "matchName": "AE.ADBE Block Dissolve",
        "props": {
            "transitionCompletion": "Transition Completion",
            "blockWidth": "Block Width",
            "blockHeight": "Block Height",
            "feather": "Feather",
        },
        "propertyIndexes": {
            "transitionCompletion": 0,
            "blockWidth": 1,
            "blockHeight": 2,
            "feather": 3,
        },
    },
    "apply_color_balance_effect": {
        "displayName": "Color Balance",
        "matchName": "PR.ADBE Color Balance",
        "props": {
            "red": "Red",
            "green": "Green",
            "blue": "Blue",
        },
    },
    "apply_brightness_contrast_effect": {
        "displayName": "Brightness & Contrast",
        "matchName": "AE.ADBE Brightness & Contrast 2",
        "props": {
            "brightness": "Brightness",
            "contrast": "Contrast",
        },
    },
    "apply_hls_color_balance_effect": {
        "displayName": "Color Balance (HLS)",
        "matchName": "AE.ADBE Color Balance (HLS)",
        "props": {
            "hue": "Hue",
            "lightness": "Lightness",
            "saturation": "Saturation",
        },
    },
    "apply_procamp_effect": {
        "displayName": "ProcAmp",
        "matchName": "AE.ADBE ProcAmp",
        "props": {
            "brightness": "Brightness",
            "contrast": "Contrast",
            "hue": "Hue",
            "saturation": "Saturation",
            "splitPercent": "Split Percent",
        },
    },
    "apply_ultra_key_effect": {
        "displayName": "Ultra Key",
        "matchName": "AE.ADBE Ultra Key",
        "props": {
            "keyColor": "Key Color",
            "transparency": "Transparency",
            "highlight": "Highlight",
            "shadow": "Shadow",
            "tolerance": "Tolerance",
            "pedestal": "Pedestal",
            "choke": "Choke",
            "soften": "Soften",
            "contrast": "Contrast",
            "midpoint": "Mid Point",
            "keySaturation": "Saturation",
            "spill": "Spill",
            "desaturate": "Desaturate",
            "luma": "Luma",
            "keyHue": "Hue",
            "output": "Output",
            "setting": "Setting",
        },
    },
    "apply_invert_effect": {
        "displayName": "Invert",
        "matchName": "AE.ADBE Invert",
        "props": {
            "channel": "Channel",
            "blendWithOriginal": "Blend With Original",
        },
    },
    "apply_turbulent_displace_effect": {"displayName": "Turbulent Displace",
                                         "matchName": "AE.ADBE Turbulent Displace",
                                         "props": {"displacement": "置换",
                                                   "amount": "数量",
                                                   "size": "大小",
                                                   "offsetTurbulence": "偏移（湍流）",
                                                   "complexity": "复杂度",
                                                   "evolution": "演化",
                                                   "cycleRevolutions": "循环（旋转次数）",
                                                   "randomSeed": "随机植入",
                                                   "pinning": "固定",
                                                   "antialiasingQuality": "消除锯齿最佳品质"}},
     "apply_lens_distortion_effect": {"displayName": "Lens Distortion",
                                      "matchName": "PR.ADBE Lens Distortion",
                                      "props": {"curvature": "曲率",
                                                "verticalDecentering": "垂直偏移",
                                                "horizontalDecentering": "水平偏移",
                                                "verticalPrismFx": "垂直棱镜效果",
                                                "horizontalPrismFx": "水平棱镜效果",
                                                "fillColor": "填充颜色"}},
     "apply_mosaic_effect": {"displayName": "Mosaic",
                             "matchName": "AE.ADBE Mosaic",
                             "props": {"horizontalBlocks": "水平块", "verticalBlocks": "垂直块"}},
     "apply_motion_blur_effect": {"displayName": "Directional Blur",
                                  "matchName": "AE.ADBE Motion Blur",
                                  "props": {"direction": "方向", "blurLength": "模糊长度"}},
     "apply_block_dissolve_effect": {"displayName": "Block Dissolve",
                                     "matchName": "AE.ADBE Block Dissolve",
                                     "props": {"transitionCompletion": "过渡完成",
                                               "blockWidth": "块宽度",
                                               "blockHeight": "块高度",
                                               "feather": "羽化"}},
     "apply_color_replace_effect": {"displayName": "Color Replace",
                                    "matchName": "PR.ADBE Color Replace",
                                    "props": {"similarity": "相似性", "targetColor": "目标颜色", "replaceColor": "替换颜色"}},
     "apply_lumetri_effect": {"displayName": "Lumetri Color",
                              "matchName": "AE.ADBE Lumetri",
                              "props": {"temperature": "色温[14]",
                                        "tint": "色彩[15]",
                                        "exposure": "曝光",
                                        "contrast": "对比度[20]",
                                        "highlights": "高光",
                                        "shadows": "阴影",
                                        "whites": "白色",
                                        "blacks": "黑色",
                                        "saturation": "饱和度[16]",
                                        "vibrance": "自然饱和度",
                                        "sharpen": "锐化[41]",
                                        "fadedFilm": "淡化胶片",
                                        "colorSpace": "色彩空间",
                                        "hdrWhites": "HDR 白色[8]",
                                        "hdrHighlights": "HDR 高光",
                                        "hdrRange": "HDR 范围",
                                        "noiseReduction": "降噪",
                                        "blur": "模糊",
                                        "amount": "数量",
                                        "midpoint": "中点",
                                        "roundness": "圆度",
                                        "feather": "羽化"}},
     "apply_roughen_edges_effect": {"displayName": "Roughen Edges",
                                    "matchName": "AE.ADBE Roughen Edges",
                                    "props": {"edgeType": "边缘类型",
                                              "border": "边框",
                                              "edgeSharpness": "边缘锐度",
                                              "fractalInfluence": "不规则影响",
                                              "scale": "比例",
                                              "stretchWidthOrHeight": "伸缩宽度或高度",
                                              "offsetTurbulence": "偏移（湍流）",
                                              "complexity": "复杂度",
                                              "evolution": "演化",
                                              "cycleRevolutions": "循环（旋转次数）",
                                              "randomSeed": "随机植入",
                                              "edgeColor": "边缘颜色"}},
     "apply_luma_curve_effect": {"displayName": "Luma Curve",
                                 "matchName": "AE.ADBE Luma Curve",
                                 "props": {"output": "Output",
                                           "layout": "Layout",
                                           "splitViewPercent": "Split View Percent",
                                           "point1XLumaCurve": "Point 1 X Luma Curve",
                                           "point1YLumaCurve": "Point 1 Y Luma Curve",
                                           "point2XLumaCurve": "Point 2 X Luma Curve",
                                           "point2YLumaCurve": "Point 2 Y Luma Curve",
                                           "point3XLumaCurve": "Point 3 X Luma Curve",
                                           "point3YLumaCurve": "Point 3 Y Luma Curve",
                                           "point4XLumaCurve": "Point 4 X Luma Curve",
                                           "point4YLumaCurve": "Point 4 Y Luma Curve",
                                           "point5XLumaCurve": "Point 5 X Luma Curve",
                                           "point5YLumaCurve": "Point 5 Y Luma Curve",
                                           "point6XLumaCurve": "Point 6 X Luma Curve",
                                           "point6YLumaCurve": "Point 6 Y Luma Curve",
                                           "point7XLumaCurve": "Point 7 X Luma Curve",
                                           "point7YLumaCurve": "Point 7 Y Luma Curve",
                                           "point8XLumaCurve": "Point 8 X Luma Curve",
                                           "point8YLumaCurve": "Point 8 Y Luma Curve",
                                           "point9XLumaCurve": "Point 9 X Luma Curve",
                                           "point9YLumaCurve": "Point 9 Y Luma Curve",
                                           "point10XLumaCurve23": "Point 10 X Luma Curve[23]",
                                           "point10YLumaCurve24": "Point 10 Y Luma Curve[24]",
                                           "point10XLumaCurve25": "Point 10 X Luma Curve[25]",
                                           "point10YLumaCurve26": "Point 10 Y Luma Curve[26]",
                                           "point10XLumaCurve27": "Point 10 X Luma Curve[27]",
                                           "point10YLumaCurve28": "Point 10 Y Luma Curve[28]",
                                           "point10XLumaCurve29": "Point 10 X Luma Curve[29]",
                                           "point10YLumaCurve30": "Point 10 Y Luma Curve[30]",
                                           "point10XLumaCurve31": "Point 10 X Luma Curve[31]",
                                           "point10YLumaCurve32": "Point 10 Y Luma Curve[32]",
                                           "point10XLumaCurve33": "Point 10 X Luma Curve[33]",
                                           "point10YLumaCurve34": "Point 10 Y Luma Curve[34]",
                                           "point10XLumaCurve35": "Point 10 X Luma Curve[35]",
                                           "point10YLumaCurve36": "Point 10 Y Luma Curve[36]",
                                           "startThreshold46": "Start Threshold[46]",
                                           "startSoftness47": "Start Softness[47]",
                                           "endThreshold48": "End Threshold[48]",
                                           "endSoftness49": "End Softness[49]",
                                           "startThreshold54": "Start Threshold[54]",
                                           "startSoftness55": "Start Softness[55]",
                                           "endThreshold56": "End Threshold[56]",
                                           "endSoftness57": "End Softness[57]",
                                           "startThreshold62": "Start Threshold[62]",
                                           "startSoftness63": "Start Softness[63]",
                                           "endThreshold64": "End Threshold[64]",
                                           "endSoftness65": "End Softness[65]",
                                           "soften": "Soften",
                                           "edgeThinning": "Edge Thinning",
                                           "invert": "Invert"}},
     "apply_noise_effect": {"displayName": "Noise",
                            "matchName": "AE.ADBE Noise",
                            "props": {"noiseAmount": "杂色数量", "noiseType": "杂色类型", "clipping": "剪切"}},
     "apply_venetian_blinds_effect": {"displayName": "Venetian Blinds",
                                      "matchName": "AE.ADBE Venetian Blinds",
                                      "props": {"transitionCompletion": "Transition Completion",
                                                "direction": "Direction",
                                                "width": "Width",
                                                "feather": "Feather"}},
     "apply_posterize_time_effect": {"displayName": "Posterize Time",
                                     "matchName": "AE.ADBE Posterize Time",
                                     "props": {"frameRate": "帧速率"}},
     "apply_luma_key_effect": {"displayName": "Luma Key",
                               "matchName": "AE.ADBE Legacy Key Luma",
                               "props": {"threshold": "阈值", "cutoff": "屏蔽度"}},
     "apply_bevel_alpha_effect": {"displayName": "Bevel Alpha",
                                  "matchName": "AE.ADBE Bevel Alpha",
                                  "props": {"edgeThickness": "Edge Thickness",
                                            "lightAngle": "Light Angle",
                                            "lightIntensity": "Light Intensity",
                                            "lightColor": "Light Color"}},
     "apply_four_color_gradient_effect": {"displayName": "4-Color Gradient",
                                          "matchName": "AE.ADBE 4ColorGradient",
                                          "props": {"point1": "点 1",
                                                    "color1": "颜色 1",
                                                    "point2": "点 2",
                                                    "color2": "颜色 2",
                                                    "point3": "点 3",
                                                    "color3": "颜色 3",
                                                    "point4": "点 4",
                                                    "color4": "颜色 4",
                                                    "blend": "混合",
                                                    "dither": "抖动",
                                                    "opacity": "不透明度",
                                                    "blendMode": "混合模式"}}
}


MODEL_VALUE_TO_EXECUTION: dict[tuple[str, str], Callable[[Any], Any]] = {
    ("set_clip_opacity", "blendMode"): blend_mode_to_execution,
    ("apply_transform_effect", "sampling"): transform_sampling_to_execution,
    ("apply_track_matte_component", "matteVideoTrackIndex"): track_matte_index_to_execution,
    ("apply_track_matte_component", "compositeUsing"): track_matte_composite_to_execution,
    ("apply_ramp_effect", "rampShape"): ramp_shape_to_execution,
}

ATOMIC_COMPONENT_TO_MATCH_NAME = {
    "set_graphic_group_transform": "AE.ADBE Graphic Group",
    "add_graphic_text_layer": "AE.ADBE Text",
    "add_graphic_shape_layer": "AE.ADBE Shape",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert atomic agent tool-calls back into executable legacy "
            "tool_calls.json format for UXP/Premiere execution."
        )
    )
    parser.add_argument("input", help="Input JSON file containing toolCalls.")
    parser.add_argument(
        "-o",
        "--output",
        help="Output path. Defaults to <input>.legacy_v1.tool_calls.json",
    )
    parser.add_argument(
        "--graphic-artifact-root",
        help=(
            "Directory used to synthesize aeProjectPath/mogrtPath when reversing "
            "insert_graphic_clip. Defaults to <output-dir>/.generated_graphics."
        ),
    )
    return parser.parse_args()


def deep_copy_json(value: Any) -> Any:
    return copy.deepcopy(value)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def compact_dict(value: dict[str, Any]) -> dict[str, Any]:
    return {key: item for key, item in value.items() if item is not None and item != [] and item != {}}


def get_tool_name(call: dict[str, Any]) -> str:
    return str(call.get("tool") or call.get("name") or call.get("toolName") or "").strip()


def get_args(call: dict[str, Any]) -> dict[str, Any]:
    args = call.get("args")
    if isinstance(args, dict):
        return args
    arguments = call.get("arguments")
    return arguments if isinstance(arguments, dict) else {}


def with_legacy_suffix(path: Path) -> Path:
    stem = path.name
    if stem.endswith(".json"):
        stem = stem[:-5]
    return path.with_name(f"{stem}.legacy_v1.tool_calls.json")


def count_tools(tool_calls: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for call in tool_calls:
        tool_name = get_tool_name(call)
        if not tool_name:
            continue
        counts[tool_name] = counts.get(tool_name, 0) + 1
    return dict(sorted(counts.items()))


def parse_component_alias_index(component_alias: Any) -> int | None:
    text = str(component_alias or "")
    match = re.match(r"^component:[^:]+:(\d+):", text)
    if not match:
        return None
    return int(match.group(1))


def convert_atomic_keyframes_to_legacy(
    keyframes: Any,
    *,
    value_mapper: Callable[[Any], Any] | None = None,
) -> list[dict[str, Any]] | None:
    if not isinstance(keyframes, list) or not keyframes:
        return None
    converted: list[dict[str, Any]] = []
    for keyframe in keyframes:
        if not isinstance(keyframe, dict) or keyframe.get("timeSeconds") is None:
            continue
        entry: dict[str, Any] = {
            "timeSeconds": deep_copy_json(keyframe.get("timeSeconds")),
            "value": deep_copy_json(
                value_mapper(keyframe.get("value"))
                if value_mapper is not None and "value" in keyframe
                else keyframe.get("value")
            ),
        }
        curve: dict[str, Any] = {}
        if keyframe.get("interpolation") is not None:
            curve["interpolation"] = {"linear": "0", "hold": "4", "bezier": "5"}.get(
                str(keyframe["interpolation"]), deep_copy_json(keyframe["interpolation"])
            )
        if keyframe.get("spatialInterpolation") is not None:
            curve["spatial_interpolation"] = deep_copy_json(keyframe.get("spatialInterpolation"))
        for src_key, dst_key in (
            ("inVelocity", "in_velocity"),
            ("inInfluence", "in_influence"),
            ("outVelocity", "out_velocity"),
            ("outInfluence", "out_influence"),
        ):
            if keyframe.get(src_key) is not None:
                curve[dst_key] = deep_copy_json(keyframe.get(src_key))
        if curve:
            entry["curve"] = curve
        if keyframe.get("bakedCurve") is not None:
            entry["bakedCurve"] = bool(keyframe.get("bakedCurve"))
        converted.append(entry)
    return converted or None


def build_property_snapshot(
    display_name: str | None,
    *,
    value: Any = None,
    keyframes: list[dict[str, Any]] | None = None,
    index: int | None = None,
    source_display_name: str | None = None,
) -> dict[str, Any]:
    prop: dict[str, Any] = {}
    if display_name:
        prop["displayName"] = display_name
    if source_display_name:
        prop["sourceDisplayName"] = source_display_name
    if index is not None:
        prop["index"] = index
    if value is not None:
        prop["value"] = deep_copy_json(value)
    if keyframes:
        prop["keyframes"] = deep_copy_json(keyframes)
        if value is None and keyframes[-1].get("value") is not None:
            prop["value"] = deep_copy_json(keyframes[-1]["value"])
    return prop


def build_component_snapshot_from_typed_atomic(call: dict[str, Any]) -> dict[str, Any] | None:
    tool_name = get_tool_name(call)
    spec = COMPONENT_SPECS.get(tool_name)
    if spec is None:
        return None
    args = get_args(call)
    match_name = spec.get("matchName")
    variant_match_names = spec.get("variantMatchNames") or {}
    variant = args.get("variant")
    if variant in variant_match_names:
        match_name = variant_match_names[variant]
    properties: list[dict[str, Any]] = []
    keyframes_by_property = args.get("keyframesByProperty") if isinstance(args.get("keyframesByProperty"), dict) else {}
    property_indexes = spec.get("propertyIndexes") or {}
    enum_values = spec.get("enumValues") or {}
    property_index = 1
    if spec.get("genericParams"):
        params = args.get("params") if isinstance(args.get("params"), dict) else {}
        prop_names = list(params)
        for key in keyframes_by_property:
            if key not in params:
                prop_names.append(key)
        for param_name in prop_names:
            value = params.get(param_name)
            keyframes = convert_atomic_keyframes_to_legacy(keyframes_by_property.get(param_name))
            if value is None and not keyframes:
                continue
            properties.append(
                build_property_snapshot(
                    str(param_name),
                    value=value,
                    keyframes=keyframes,
                    index=property_index,
                )
            )
            property_index += 1
    for logical_name, display_name in (spec.get("props") or {}).items():
        value = args.get(logical_name)
        value_mapper = MODEL_VALUE_TO_EXECUTION.get((tool_name, logical_name))
        logical_enum_values = enum_values.get(logical_name) or {}
        if value_mapper is None and logical_enum_values:
            value_mapper = lambda item, values=logical_enum_values: (
                values.get(item, item) if isinstance(item, str) else item
            )
        if value is not None and value_mapper is not None:
            value = value_mapper(value)
        keyframes = convert_atomic_keyframes_to_legacy(
            keyframes_by_property.get(logical_name),
            value_mapper=value_mapper,
        )
        if value is None and not keyframes:
            continue
        explicit_index = property_indexes.get(logical_name)
        properties.append(
            build_property_snapshot(
                None if explicit_index is not None else display_name,
                value=value,
                keyframes=keyframes,
                index=explicit_index if explicit_index is not None else property_index,
                source_display_name=display_name if explicit_index is not None else None,
            )
        )
        property_index += 1
    return {
        "displayName": spec.get("displayName"),
        "matchName": match_name,
        "index": parse_component_alias_index(args.get("componentAlias")),
        "properties": properties,
    }


def build_apply_clip_component_snapshot(call: dict[str, Any], component_snapshot: dict[str, Any]) -> dict[str, Any]:
    args = get_args(call)
    out: dict[str, Any] = {
        "tool": "apply_clip_component_snapshot",
        "args": {
            "clipAlias": args.get("clipAlias"),
            "componentSnapshot": compact_dict(component_snapshot),
        },
    }
    if call.get("step") is not None:
        out["step"] = call.get("step")
    return out


def consume_generic_fallback_group(tool_calls: list[dict[str, Any]], start_index: int) -> tuple[dict[str, Any], int]:
    ensure_call = tool_calls[start_index]
    ensure_args = get_args(ensure_call)
    component_alias = str(ensure_args.get("componentAlias") or "")
    clip_alias = ensure_args.get("clipAlias")
    component_snapshot: dict[str, Any] = {
        "displayName": ensure_args.get("displayName"),
        "matchName": ensure_args.get("matchName"),
        "index": parse_component_alias_index(component_alias),
        "properties": [],
    }
    properties_by_name: dict[str, dict[str, Any]] = {}
    index = start_index + 1
    while index < len(tool_calls):
        call = tool_calls[index]
        tool_name = get_tool_name(call)
        args = get_args(call)
        if str(args.get("componentAlias") or "") != component_alias:
            break
        if tool_name not in {"set_clip_effect_param", "set_clip_effect_param_keyframes"}:
            break
        param_name = str(args.get("paramName") or "").strip()
        if not param_name:
            index += 1
            continue
        prop = properties_by_name.get(param_name)
        if prop is None:
            prop = build_property_snapshot(param_name, index=len(properties_by_name) + 1)
            properties_by_name[param_name] = prop
            component_snapshot["properties"].append(prop)
        if tool_name == "set_clip_effect_param":
            if "value" in args:
                prop["value"] = deep_copy_json(args.get("value"))
        else:
            keyframes = convert_atomic_keyframes_to_legacy(args.get("keyframes"))
            if keyframes:
                prop["keyframes"] = keyframes
                if prop.get("value") is None and keyframes[-1].get("value") is not None:
                    prop["value"] = deep_copy_json(keyframes[-1]["value"])
        index += 1
    out_call = {
        "tool": "apply_clip_component_snapshot",
        "args": {
            "clipAlias": clip_alias,
            "componentSnapshot": compact_dict(component_snapshot),
        },
    }
    if ensure_call.get("step") is not None:
        out_call["step"] = ensure_call.get("step")
    return out_call, index


def build_graphic_text_layer_snapshot(call: dict[str, Any]) -> dict[str, Any]:
    args = get_args(call)
    return compact_dict(
        {
            "componentIndex": parse_component_alias_index(args.get("componentAlias")),
            "matchName": "AE.ADBE Text",
            "displayName": "Text",
            "textDocument": deep_copy_json(args.get("textDocument")),
            "position": deep_copy_json(args.get("position")),
            "scale": deep_copy_json(args.get("scale")),
            "horizontalScale": deep_copy_json(args.get("horizontalScale")),
            "uniformScale": deep_copy_json(args.get("uniformScale")),
            "rotation": deep_copy_json(args.get("rotation")),
            "opacity": deep_copy_json(args.get("opacity")),
            "anchorPoint": deep_copy_json(args.get("anchorPoint")),
            "parentWidth": deep_copy_json(args.get("parentWidth")),
            "parentHeight": deep_copy_json(args.get("parentHeight")),
            "parentRotation": deep_copy_json(args.get("parentRotation")),
            "maskSides": deep_copy_json(args.get("maskSides")),
        }
    )


def build_graphic_shape_layer_snapshot(call: dict[str, Any]) -> dict[str, Any]:
    args = get_args(call)
    shape_spec = args.get("shapeSpec") if isinstance(args.get("shapeSpec"), dict) else {}
    return compact_dict(
        {
            "componentIndex": parse_component_alias_index(args.get("componentAlias")),
            "matchName": "AE.ADBE Shape",
            "displayName": "Shape",
            "path": deep_copy_json(shape_spec.get("path")),
            "appearance": deep_copy_json(shape_spec.get("appearance")),
            "position": deep_copy_json(shape_spec.get("position")),
            "scale": deep_copy_json(shape_spec.get("scale")),
            "horizontalScale": deep_copy_json(shape_spec.get("horizontalScale")),
            "rotation": deep_copy_json(shape_spec.get("rotation")),
            "opacity": deep_copy_json(shape_spec.get("opacity")),
            "anchorPoint": deep_copy_json(shape_spec.get("anchorPoint")),
        }
    )


def build_graphic_group_snapshot(call: dict[str, Any]) -> dict[str, Any]:
    args = get_args(call)
    component_snapshot = build_component_snapshot_from_typed_atomic(
        {
            "tool": "set_clip_motion",
            "args": {
                "clipAlias": args.get("clipAlias"),
                "componentAlias": args.get("componentAlias"),
                "position": args.get("position"),
                "scale": args.get("scale"),
                "scaleWidth": args.get("scaleWidth"),
                "uniformScale": args.get("uniformScale"),
                "rotation": args.get("rotation"),
                "anchorPoint": args.get("anchorPoint"),
            },
        }
    ) or {"properties": []}
    component_snapshot["displayName"] = "Graphic Group"
    component_snapshot["matchName"] = "AE.ADBE Graphic Group"
    return component_snapshot


def synthesize_graphic_artifact_paths(graphic_artifact_root: Path, clip_alias: Any, name: Any) -> tuple[str, str, str]:
    key_seed = json.dumps({"clipAlias": clip_alias, "name": name}, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha1(key_seed.encode("utf-8")).hexdigest()[:16]
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or clip_alias or "graphic")).strip("._") or "graphic"
    base = f"{safe_name}_{digest}"
    ae_project_path = (graphic_artifact_root / f"{base}.aep").resolve()
    mogrt_path = (graphic_artifact_root / f"{base}.mogrt").resolve()
    return digest, str(ae_project_path), str(mogrt_path)


def consume_graphic_group(
    tool_calls: list[dict[str, Any]],
    start_index: int,
    graphic_artifact_root: Path,
) -> tuple[dict[str, Any], int]:
    insert_call = tool_calls[start_index]
    insert_args = get_args(insert_call)
    clip_alias = insert_args.get("clipAlias")
    text_layers: list[dict[str, Any]] = []
    shape_layers: list[dict[str, Any]] = []
    vector_motion: dict[str, Any] | None = None
    index = start_index + 1
    while index < len(tool_calls):
        call = tool_calls[index]
        args = get_args(call)
        if args.get("clipAlias") != clip_alias:
            break
        tool_name = get_tool_name(call)
        if tool_name == "set_graphic_group_transform":
            vector_motion = build_graphic_group_snapshot(call)
            index += 1
            continue
        if tool_name == "add_graphic_text_layer":
            text_layers.append(build_graphic_text_layer_snapshot(call))
            index += 1
            continue
        if tool_name == "add_graphic_shape_layer":
            shape_layers.append(build_graphic_shape_layer_snapshot(call))
            index += 1
            continue
        break

    text_content: list[str] = []
    for layer in text_layers:
        text_document = layer.get("textDocument")
        if isinstance(text_document, dict) and text_document.get("text") is not None:
            text_content.append(str(text_document.get("text")))
    graphic_cache_key, ae_project_path, mogrt_path = synthesize_graphic_artifact_paths(
        graphic_artifact_root,
        clip_alias,
        insert_args.get("name"),
    )
    create_args = compact_dict(
        {
            "clipAlias": clip_alias,
            "sequenceAlias": insert_args.get("sequenceAlias"),
            "trackIndex": insert_args.get("trackIndex"),
            "startTimeSeconds": insert_args.get("startTimeSeconds"),
            "durationSeconds": insert_args.get("durationSeconds"),
            "name": insert_args.get("name"),
            "disabled": insert_args.get("disabled"),
            "graphicCacheKey": graphic_cache_key,
            "textContent": text_content or None,
            "aeProjectPath": ae_project_path,
            "mogrtPath": mogrt_path,
            "graphicSpec": compact_dict(
                {
                    "vectorMotion": vector_motion,
                    "textLayers": text_layers or None,
                    "shapeLayers": shape_layers or None,
                    "textContent": text_content or None,
                    "sourceClipName": insert_args.get("name"),
                }
            ),
        }
    )
    out_call: dict[str, Any] = {"tool": "create_graphic_clip", "args": create_args}
    if insert_call.get("step") is not None:
        out_call["step"] = insert_call.get("step")
    return out_call, index


def consume_transition_group(tool_calls: list[dict[str, Any]], start_index: int) -> tuple[dict[str, Any], int]:
    add_call = tool_calls[start_index]
    add_tool_name = get_tool_name(add_call)
    add_args = get_args(add_call)
    transition_alias = add_args.get("transitionAlias")
    track_type = "video" if add_tool_name == "add_video_transition" else "audio"
    snapshot: dict[str, Any] = {
        "matchName": add_args.get("matchName"),
        "name": add_args.get("name"),
        "components": [
            {
                "displayName": "Transition",
                "matchName": add_args.get("matchName"),
                "properties": [],
            }
        ],
    }
    prop_index = 1
    index = start_index + 1
    while index < len(tool_calls):
        call = tool_calls[index]
        args = get_args(call)
        if args.get("transitionAlias") != transition_alias:
            break
        tool_name = get_tool_name(call)
        if tool_name == "set_transition_duration":
            snapshot["durationSeconds"] = deep_copy_json(args.get("durationSeconds"))
            index += 1
            continue
        if tool_name == "set_transition_alignment":
            snapshot["components"][0]["properties"].append(
                build_property_snapshot(
                    "Alignment",
                    value=deep_copy_json(args.get("alignment")),
                    index=prop_index,
                )
            )
            prop_index += 1
            index += 1
            continue
        if tool_name == "set_transition_param":
            snapshot["components"][0]["properties"].append(
                build_property_snapshot(
                    str(args.get("paramName") or f"param_{prop_index}"),
                    value=deep_copy_json(args.get("value")),
                    keyframes=convert_atomic_keyframes_to_legacy(args.get("keyframes")),
                    index=prop_index,
                )
            )
            prop_index += 1
            index += 1
            continue
        break
    out_call: dict[str, Any] = {
        "tool": "create_transition_from_snapshot",
        "args": compact_dict(
            {
                "transitionAlias": transition_alias,
                "sequenceAlias": add_args.get("sequenceAlias"),
                "trackType": track_type,
                "trackIndex": add_args.get("trackIndex"),
                "nearTimeSeconds": add_args.get("nearTimeSeconds"),
                "snapshot": snapshot,
            }
        ),
    }
    if add_call.get("step") is not None:
        out_call["step"] = add_call.get("step")
    return out_call, index


def convert_atomic_tool_calls_to_legacy(
    tool_calls: list[dict[str, Any]],
    *,
    graphic_artifact_root: Path,
) -> list[dict[str, Any]]:
    legacy_calls: list[dict[str, Any]] = []
    index = 0
    while index < len(tool_calls):
        call = tool_calls[index]
        tool_name = get_tool_name(call)
        if tool_name in COMPONENT_SPECS:
            component_snapshot = build_component_snapshot_from_typed_atomic(call)
            if component_snapshot is None:
                legacy_calls.append(deep_copy_json(call))
            else:
                legacy_calls.append(build_apply_clip_component_snapshot(call, component_snapshot))
            index += 1
            continue
        if tool_name == "ensure_clip_effect":
            converted, next_index = consume_generic_fallback_group(tool_calls, index)
            legacy_calls.append(converted)
            index = next_index
            continue
        if tool_name == "insert_graphic_clip":
            converted, next_index = consume_graphic_group(tool_calls, index, graphic_artifact_root)
            legacy_calls.append(converted)
            index = next_index
            continue
        if tool_name in {"add_video_transition", "add_audio_transition"}:
            converted, next_index = consume_transition_group(tool_calls, index)
            legacy_calls.append(converted)
            index = next_index
            continue
        legacy_calls.append(deep_copy_json(call))
        index += 1
    for step_index, call in enumerate(legacy_calls, start=1):
        call["step"] = step_index
    return legacy_calls


def transform_document(document: dict[str, Any], *, graphic_artifact_root: Path) -> dict[str, Any]:
    transformed = deep_copy_json(document)
    original_calls = [call for call in document.get("toolCalls") or [] if isinstance(call, dict)]
    transformed_calls = convert_atomic_tool_calls_to_legacy(
        original_calls,
        graphic_artifact_root=graphic_artifact_root,
    )
    transformed["toolCalls"] = transformed_calls
    transformed["toolCounts"] = count_tools(transformed_calls)
    transformed["sourceToolDefinitionPath"] = document.get("toolDefinitionPath")
    transformed["toolDefinitionPath"] = str(LEGACY_TOOL_DEFINITIONS_PATH.resolve())
    transformed["transformation"] = compact_dict(
        {
            "kind": "atomic_v1_to_legacy_v1",
            "sourceToolDefinitionPath": str(ATOMIC_TOOL_DEFINITIONS_PATH.resolve()),
            "graphicArtifactRoot": str(graphic_artifact_root.resolve()),
            "inputToolCallCount": len(original_calls),
            "outputToolCallCount": len(transformed_calls),
        }
    )
    return transformed


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    document = load_json(input_path)
    if not isinstance(document, dict) or not isinstance(document.get("toolCalls"), list):
        raise ValueError("Input file must be a tool_calls.json object containing toolCalls.")
    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else with_legacy_suffix(input_path)
    )
    graphic_artifact_root = (
        Path(args.graphic_artifact_root).expanduser().resolve()
        if args.graphic_artifact_root
        else (output_path.parent / ".generated_graphics").resolve()
    )
    transformed = transform_document(document, graphic_artifact_root=graphic_artifact_root)
    write_json(output_path, transformed)
    print(
        json.dumps(
            {
                "ok": True,
                "input": str(input_path),
                "output": str(output_path),
                "inputToolCalls": len(document.get("toolCalls") or []),
                "outputToolCalls": len(transformed.get("toolCalls") or []),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

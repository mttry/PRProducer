"""Execute v2 geometry tool-call arguments with the legacy state renderer.

geometric_tool_call_converter_v2 replaced Motion/text scale parameters with
``size`` ([width, height] normalized to the sequence canvas, scale folded in)
and replaced separate Transform/group tools with ordered ``layouts`` stages.
This module maps those arguments back onto the legacy Premiere components the
renderer already draws. Legacy arguments never pass through it.

Where a stage states its ``referenceSize`` the inverse is exact:
``scale = size / referenceSize * 100``. A flat Motion ``size`` has no reference;
its 100% size is resolved by the renderer (``motion_scale_factors``). Curve
metadata is kept unchanged, as the converter kept it when folding scale into
size, so only keyframe values are rescaled.
"""
from __future__ import annotations

import copy
from typing import Any

V2_KEYS = ("size", "layouts")
SIZE_WIDTH, SIZE_HEIGHT = "Size Width", "Size Height"
# Motion keeps Premiere indexes 0-10; text Transform keeps 2-8.
MOTION_SIZE_INDEXES = (11, 12)
TEXT_SIZE_INDEXES = (9, 10)
MOTION_FIELDS = ("position", "anchorPoint", "rotation", "antiFlicker",
                 "cropLeft", "cropTop", "cropRight", "cropBottom")
TRANSFORM_FIELDS = ("anchorPoint", "position", "skew", "skewAxis", "rotation",
                    "opacity", "shutterAngle", "sampling")
# The renderer only draws Text position/scale/opacity/anchor; rotation is kept
# in the component (as legacy text did) and reported when nonzero.
TEXT_FIELDS = ("position", "rotation", "opacity")
STAGE_KEYS = {"position", "anchorPoint", "size", "referenceSize", "positionSpace",
              "rotation", "skew", "skewAxis", "shutterAngle", "antiFlicker", "opacity",
              "sampling", "cropLeft", "cropTop", "cropRight", "cropBottom"}
LEGACY_SCALE_KEYS = ("scale", "scaleWidth", "uniformScale", "horizontalScale", "scaleHeight")
# Sizes are exported with four decimals; a scale this close to 100% is identity.
SIZE_PRECISION = 5e-5


class V2GeometryError(ValueError):
    pass


def is_columns(value: Any) -> bool:
    return isinstance(value, dict) and isinstance(value.get("timeSeconds"), list) \
        and isinstance(value.get("values"), list)


def is_v2(args: dict[str, Any]) -> bool:
    by_property = args.get("keyframesByProperty")
    return any(key in args for key in V2_KEYS) or (
        isinstance(by_property, dict) and "size" in by_property)


def compact_args(args: dict[str, Any]) -> dict[str, Any]:
    """Undo the executor's column-to-row move so v2 values keep their shape."""
    from premiere_refine_tool_contract import _keyframe_rows_to_columns

    result = {k: copy.deepcopy(v) for k, v in args.items() if k != "keyframesByProperty"}
    for name, rows in (args.get("keyframesByProperty") or {}).items():
        if isinstance(rows, list) and rows:
            result[name] = _keyframe_rows_to_columns(rows)
    return result


def split_size(size: Any) -> tuple[Any, Any]:
    """Return independent width/height values, each a number or curve columns."""
    if is_columns(size):
        values = size["values"]
        if not all(isinstance(v, list) and len(v) == 2 for v in values):
            raise V2GeometryError("size curve values must be [width, height] pairs")
        width, height = copy.deepcopy(size), copy.deepcopy(size)
        width["values"] = [v[0] for v in values]
        height["values"] = [v[1] for v in values]
        return width, height
    if isinstance(size, list) and len(size) == 2:
        for axis in size:
            if not (is_columns(axis) or _number(axis)):
                raise V2GeometryError("size axes must be numbers or curve columns")
        return copy.deepcopy(size[0]), copy.deepcopy(size[1])
    raise V2GeometryError("size must be [width, height] or a vector curve")


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def tolerance(factor: float) -> float:
    """Scale uncertainty caused by the four-decimal size export."""
    return SIZE_PRECISION * abs(factor) + 1e-9


def snap(value: Any, factor: float) -> float:
    """Scale for a size value; whole percentages within export precision are restored."""
    if not _number(value):
        raise V2GeometryError("size values must be numeric")
    scaled = float(value) * factor
    whole = round(scaled)
    return float(whole) if abs(scaled - whole) <= tolerance(factor) else scaled


def _still(curve: dict[str, Any]) -> bool:
    return all(not _nonzero(curve.get(key)) for key in ("inVelocity", "outVelocity"))


def scale_axis(axis: Any, factor: float) -> Any:
    """Multiply an axis (number or curve values) by factor.

    A curve whose values stay equal with zero tangents is the converter's pairing
    of an animated axis with a static one; it is returned as that static value.
    """
    if is_columns(axis):
        values = [snap(v, factor) for v in axis["values"]]
        if values and all(v == values[0] for v in values) and _still(axis):
            return values[0]
        result = copy.deepcopy(axis)
        result["values"] = values
        return result
    return snap(axis, factor)


def same_axis(first: Any, second: Any, limit: float) -> bool:
    if _number(first) and _number(second):
        return abs(first - second) <= limit
    if is_columns(first) and is_columns(second):
        meta = lambda axis: {k: v for k, v in axis.items() if k != "values"}  # noqa: E731
        return meta(first) == meta(second) and len(first["values"]) == len(second["values"]) and all(
            abs(a - b) <= limit for a, b in zip(first["values"], second["values"]))
    return False


def scale_args(size: Any, factors: tuple[float, float], height_key: str = "scale",
               width_key: str = "scaleWidth") -> dict[str, Any]:
    """Legacy scale arguments for a v2 size; factors are (x, y) percent per unit."""
    width, height = split_size(size)
    scaled_width, scaled_height = scale_axis(width, factors[0]), scale_axis(height, factors[1])
    limit = tolerance(factors[0]) + tolerance(factors[1])
    if height_key == "scale" and same_axis(scaled_width, scaled_height, limit):
        return {height_key: scaled_height, "uniformScale": True}
    return {height_key: scaled_height, width_key: scaled_width, "uniformScale": False}


def reference_factors(stage: dict[str, Any]) -> tuple[float, float]:
    reference = stage.get("referenceSize", [1.0, 1.0])
    if not (isinstance(reference, list) and len(reference) == 2 and all(_number(v) and v > 0 for v in reference)):
        raise V2GeometryError("referenceSize must be two positive numbers")
    return 100.0 / reference[0], 100.0 / reference[1]


def _nonzero(value: Any) -> bool:
    if is_columns(value):
        return any(_number(v) and abs(v) > 1e-9 for v in value["values"])
    return _number(value) and abs(value) > 1e-9


def text_notes(stage: dict[str, Any]) -> list[str]:
    """Text geometry the drawtext path cannot draw, as legacy text could not either."""
    return [f"add_graphic_text_layer.{k}_not_drawn" for k in ("rotation", "skew")
            if _nonzero(stage.get(k))]


def motion_from_stage(stage: dict[str, Any], *, flat: bool) -> tuple[dict[str, Any], list[str]]:
    """Legacy set_clip_motion args and the stage fields Motion cannot express."""
    args = {k: copy.deepcopy(stage[k]) for k in MOTION_FIELDS if k in stage}
    unsupported = [k for k in ("skew", "shutterAngle") if _nonzero(stage.get(k))]
    if "size" in stage and (not flat or "referenceSize" in stage):
        args.update(scale_args(stage["size"], reference_factors(stage)))
    return args, unsupported


def transform_from_stage(stage: dict[str, Any]) -> dict[str, Any]:
    """Legacy apply_transform_effect args for one source-space stage."""
    args = {k: copy.deepcopy(stage[k]) for k in TRANSFORM_FIELDS if k in stage}
    if "size" in stage:
        args.update(scale_args(stage["size"], reference_factors(stage), "scaleHeight", "scaleWidth"))
        args.pop("uniformScale", None)
    return args


def opacity_transform(opacity: Any) -> dict[str, Any]:
    """Identity Transform carrying the opacity folded into a flat Motion."""
    return {"anchorPoint": [0.5, 0.5], "position": [0.5, 0.5], "opacity": copy.deepcopy(opacity)}


def plan(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """Split v2 geometry into legacy component operations.

    Returns {"text": stage|None, "transforms": [args], "motion": args|None,
    "size": size|None, "unsupported": [notes], "legacy_scale_ignored": [keys]}.
    ``size`` is a flat Motion size whose 100% reference only the renderer knows.
    """
    result: dict[str, Any] = {"text": None, "transforms": [], "motion": None, "size": None,
                              "unsupported": [], "legacy_scale_ignored":
                              [k for k in LEGACY_SCALE_KEYS if k in args]}
    if "layouts" not in args:
        stage = {k: v for k, v in args.items() if k in STAGE_KEYS}
        if tool == "add_graphic_text_layer":
            result["text"] = stage
            result["unsupported"] += text_notes(stage)
            return result
        motion, unsupported = motion_from_stage(stage, flat=True)
        result["motion"] = motion
        if "size" in stage and "referenceSize" not in stage:
            result["size"] = copy.deepcopy(stage["size"])
        if is_columns(stage.get("opacity")) or (_number(stage.get("opacity")) and stage["opacity"] != 100):
            result["transforms"].append(opacity_transform(stage["opacity"]))
        result["unsupported"] += [f"set_clip_motion.{k}" for k in unsupported]
        return result
    layouts = args["layouts"]
    if not isinstance(layouts, list) or not layouts or not all(isinstance(s, dict) for s in layouts):
        raise V2GeometryError("layouts must be a nonempty list of stages")
    stages = list(layouts)
    if tool == "add_graphic_text_layer":
        result["text"] = stages.pop(0)
        result["unsupported"] += text_notes(result["text"])
    # Stages run inner to outer; Motion is the outermost, canvas-space stage.
    if stages and stages[-1].get("positionSpace", "canvas") == "canvas":
        motion, unsupported = motion_from_stage(stages.pop(), flat=False)
        result["motion"] = motion
        result["unsupported"] += [f"layouts.motion.{k}" for k in unsupported]
    for index, stage in enumerate(stages):
        if stage.get("positionSpace", "canvas") != "source" and tool != "add_graphic_text_layer":
            # Only graphic clips have source == canvas, where both spaces agree.
            result["unsupported"].append(f"layouts[{index}].canvas-space-inner-stage-on-media")
        result["transforms"].append(transform_from_stage(stage))
    if result["text"] is not None and (result["transforms"] or result["motion"] is not None):
        recenter_text(result)
    return result


def recenter_text(result: dict[str, Any]) -> None:
    """Draw a staged text box inside the graphic canvas without changing the composition.

    A text's first stage can sit in its own local frame (around the canvas origin)
    and is drawn before the outer stages run on the rasterized graphic. Moving the
    box center to the canvas center by d and adding d to the next stage's anchor
    keeps P + S*R*(q - A) unchanged, because q and A shift together.
    """
    text = result["text"]
    width, height = split_size(text["size"])
    anchor = text.get("anchorPoint", [0.5, 0.5])
    position = text.get("position", [0.5, 0.5])
    start = position["values"][0] if is_columns(position) else position
    if is_columns(position) or is_columns(anchor):
        result["unsupported"].append("layouts.text.animated_local_position_recentered_at_first_keyframe")
        anchor = anchor["values"][0] if is_columns(anchor) else anchor
    center = [start[0] + (0.5 - anchor[0]) * _first(width), start[1] + (0.5 - anchor[1]) * _first(height)]
    shift = (0.5 - center[0], 0.5 - center[1])
    text["position"] = _offset_value(position, shift)
    inner = result["transforms"][0] if result["transforms"] else result["motion"]
    inner["anchorPoint"] = _offset_value(inner.get("anchorPoint", [0.5, 0.5]), shift)


# ---------------------------------------------------------------- text --


def text_document(source: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the measurable textDocument from the renderer's Source Text payload."""
    style = source.get("style") or {}

    def style_value(name: str, default: Any = None) -> Any:
        item = style.get(name)
        return item.get("value", default) if isinstance(item, dict) else default

    document = {"text": str(source.get("text") or ""),
                "fontName": style_value("font_name"),
                "fontSize": style_value("font_size", 50),
                "tracking": style_value("tracking", 0) or 0,
                "alignment": source.get("alignment") or "left",
                "textMode": source.get("text_mode") or "point_text"}
    if source.get("leading") is not None:
        document["leading"] = source["leading"]
    return document


def _offset_value(value: Any, offset: tuple[float, float]) -> Any:
    if is_columns(value):
        result = copy.deepcopy(value)
        result["values"] = [[v[0] + offset[0], v[1] + offset[1]] for v in value["values"]]
        return result
    return [value[0] + offset[0], value[1] + offset[1]]


def _first(axis: Any) -> float:
    return float(axis["values"][0] if is_columns(axis) else axis)


def legacy_text_transform(document: dict[str, Any], *, position: Any, anchor: Any, size: Any,
                          canvas: tuple[float, float], measurer: Any,
                          baseline_origin: bool,
                          fit_to_box: bool = False) -> tuple[dict[str, Any], list[str]]:
    """Legacy Text position/scale/anchor drawing the v2 ink box at its position.

    v2 places the anchor (in units of the measured box) at ``position`` and the
    box spans ``size`` of the canvas. The legacy renderer draws from the text
    origin: alignment-relative x, and the top of the ink (or the baseline when
    the clip has a vector Graphic Group).

    Rendering can opt into uniform contain-fit. Keep the default unchanged for
    training/export and geometry-scoring callers that invert Premiere geometry.
    """
    notes: list[str] = []
    cw, ch = canvas
    width, height = split_size(size)
    if is_columns(width) or is_columns(height):
        notes.append("animated_text_size_uses_first_keyframe")
    size_w, size_h = _first(width), _first(height)
    anchor = anchor if isinstance(anchor, list) and len(anchor) == 2 else [0.5, 0.5]
    # Box center relative to position, before rotation (which drawtext ignores).
    center = ((0.5 - anchor[0]) * size_w, (0.5 - anchor[1]) * size_h)
    if document.get("textMode") == "box_text":
        # v2 keeps the paragraph frame only as size; assume unscaled text (96%
        # of exported box text) so the frame is the box itself.
        notes.append("box_text_scale_assumed_100")
        shift = {"center": 0.0, "right": 0.5}.get(document.get("alignment"), -0.5)
        offset = (center[0] + shift * size_w, center[1] - 0.5 * size_h)
        return {"position": _offset_value(position, offset), "scale": 100.0,
                "horizontalScale": 100.0, "uniformScale": True,
                "anchorPoint": [0.0, 0.0]}, notes
    document = dict(document)
    multiline = len([line for line in document["text"].replace("\r", "\n").split("\n") if line]) > 1
    if multiline and not document.get("leading"):
        # Only the union's horizontal extent and first-line top are used below,
        # and neither depends on leading.
        document["leading"] = 1.2 * float(document.get("fontSize") or 50)
    measured = measurer.measure(document)
    ink_w, ink_h = measured["widthPixels"], measured["heightPixels"]
    if ink_w <= 0 or ink_h <= 0:
        raise V2GeometryError("text has no measurable ink")
    scale_x, scale_y = size_w * cw / ink_w * 100.0, size_h * ch / ink_h * 100.0
    # Width is independent of the (unexported) leading, so it fixes the font
    # size of multi-line text; single lines keep their glyph height.
    scale = min(scale_x, scale_y) if fit_to_box else (scale_x if multiline else scale_y)
    if not fit_to_box and not multiline and abs(scale_x - scale_y) > 0.01 * scale_y:
        notes.append("nonuniform_text_scale_drawn_with_height_scale")
    left, top, right, _bottom = measured["inkBoundsFromBaseline"]
    k = scale / 100.0
    # Origin x so the ink center lands on the box center; y at the box top
    # (drawtext's top-of-ink) or at the first baseline below it.
    offset_x = center[0] - (left + right) / 2.0 * k / cw
    offset_y = center[1] - 0.5 * (ink_h * k / ch if fit_to_box else size_h)
    if baseline_origin:
        offset_y -= top * k / ch
    return {"position": _offset_value(position, (offset_x, offset_y)), "scale": scale,
            "horizontalScale": scale, "uniformScale": True,
            "anchorPoint": [0.0, 0.0]}, notes

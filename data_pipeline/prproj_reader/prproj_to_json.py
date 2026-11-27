#!/usr/bin/env python3
"""Parse Premiere Pro .prproj files into an official-like JSON structure."""

from __future__ import annotations

import argparse
import base64
import copy
import gzip
import json
import math
import re
import struct
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterable
import xml.etree.ElementTree as ET


TICKS_PER_SECOND = Decimal("254016000000")
PARAM_VALUE_QUANT = Decimal("0.00000000000001")
INVALID_TICKS = -101_606_400_000_000_000
VIDEO_LABEL = "\u89c6\u9891"
AUDIO_LABEL = "\u97f3\u9891"
ROOT_ITEM_TYPE = 3
BIN_ITEM_TYPE = 2
CLIP_ITEM_TYPE = 1
TRANSITION_ITEM_TYPE = 2
BUILD_VERSION_RE = re.compile(r"(?P<version>\d+\.\d+\.\d+)x(?P<build>\d+)")
FONT_METADATA_RE = re.compile(
    r"(microsoft|yahei|songti|heiti|kaiti|regular|light|bold|italic|zihun)",
    re.IGNORECASE,
)
VERSION_METADATA_RE = re.compile(r"^\d+(?:\.\d+)*-?$")
ASCII_SLUG_RE = re.compile(r"^[A-Za-z0-9]+(?:-[A-Za-z0-9]+){2,}$")
DISPLAY_NAME_OVERRIDES: dict[tuple[str, int], str] = {
    ("AE.ADBE Motion", 4): "\u7b49\u6bd4\u7f29\u653e",
    ("AE.ADBE Text", 6): "\u7b49\u6bd4\u7f29\u653e",
    ("AE.ADBE Text", 15): "\u5de6\u4fa7",
    ("AE.ADBE Text", 16): "\u9876\u90e8",
    ("AE.ADBE Text", 17): "\u53f3\u4fa7",
    ("AE.ADBE Text", 18): "\u5e95\u90e8",
    ("AE.ADBE Shape", 7): "\u7b49\u6bd4\u7f29\u653e",
    ("AE.ADBE Shape", 12): "\u5de6\u4fa7",
    ("AE.ADBE Shape", 13): "\u9876\u90e8",
    ("AE.ADBE Shape", 14): "\u53f3\u4fa7",
    ("AE.ADBE Shape", 15): "\u5e95\u90e8",
    ("AE.ADBE AEMask", 6): "\u8ddf\u8e2a\u5668",
    ("AE.ADBE AEMask", 7): "\u8def\u5f84",
    ("AE.ADBE AEMask", 8): "\u53d8\u6362",
    ("AE.ADBE AEMask", 9): "\u4f4d\u7f6e",
    ("AE.ADBE AEMask", 10): "\u951a\u70b9",
    ("AE.ADBE AEMask", 11): "\u7f29\u653e",
    ("AE.ADBE AEMask", 12): "\u65cb\u8f6c",
    ("AE.ADBE AEMask", 24): "\u8ddf\u8e2a\u5668 ID",
    ("AE.ADBE AEMask", 26): "\u7f29\u653e\u9ad8\u5ea6",
    ("AE.ADBE AEMask", 27): "\u7f29\u653e\u5bbd\u5ea6",
    ("AE.ADBE AEMask", 28): "\u7b49\u6bd4\u7f29\u653e",
}

DEFAULT_OPACITY_PROPERTIES = [
    ("\u4e0d\u900f\u660e\u5ea6", 100),
    ("\u6df7\u5408\u6a21\u5f0f", 18),
    ("\u6df7\u5408\u6a21\u5f0f", 0),
]

DEFAULT_MOTION_PROPERTIES = [
    ("\u4f4d\u7f6e", [0.5, 0.5]),
    ("\u7f29\u653e", 100),
    ("\u7f29\u653e\u5bbd\u5ea6", 100),
    ("\u7b49\u6bd4\u7f29\u653e", True),
    ("\u65cb\u8f6c", 0),
    ("\u951a\u70b9", [0.5, 0.5]),
    ("\u9632\u95ea\u70c1\u6ee4\u955c", 0),
    ("\u88c1\u526a\u5de6\u4fa7", 0),
    ("\u88c1\u526a\u9876\u90e8", 0),
    ("\u88c1\u526a\u53f3\u4fa7", 0),
    ("\u88c1\u526a\u5e95\u90e8", 0),
]

DEFAULT_VECTOR_MOTION_PROPERTIES = DEFAULT_MOTION_PROPERTIES[:6]
SOURCE_TEXT_NAMES = {"\u6e90\u6587\u672c", "Source Text"}
GRAPHIC_COMPONENT_MATCH_NAMES = {"AE.ADBE Graphic Group", "AE.ADBE Text", "AE.ADBE Shape"}
TEXT_ALIGNMENT_FIELD_INDEX = 4
TEXT_ALIGNMENT_BY_INDEX: dict[int, tuple[str, str]] = {
    1: ("right", "\u53f3\u5bf9\u9f50"),
    2: ("center", "\u5c45\u4e2d\u5bf9\u9f50"),
    3: ("justify_last_left", "\u6700\u540e\u4e00\u884c\u5de6\u5bf9\u9f50"),
    4: ("justify_last_right", "\u6700\u540e\u4e00\u884c\u53f3\u5bf9\u9f50"),
    5: ("justify_last_center", "\u6700\u540e\u4e00\u884c\u5c45\u4e2d\u5bf9\u9f50"),
    6: ("justify", "\u5bf9\u9f50"),
}
DEFAULT_TEXT_ALIGNMENT = ("left", "\u5de6\u5bf9\u9f50")
FLATBUFFER_FILL_STYLE_FIELD21_COLOR_HINTS: dict[int, str] = {
    # Empirically observed in 2026-05-12 music logo text payloads and the
    # teacher name subtitle samples: field_21=8 carries white text styling.
    8: "#FFFFFF",
}


def is_native_adjustment_layer(clip_elem: ET.Element | None) -> bool:
    """Read Premiere's clip-level AdjustmentLayer flag without name inference."""
    if clip_elem is None or clip_elem.tag != "VideoClip":
        return False
    return bool(parse_bool_text(get_text(clip_elem, "./AdjustmentLayer")))


def _to_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and float(value).is_integer():
        return int(value)
    return None


def _hex_gray(level: int) -> str:
    clamped = max(0, min(255, int(level)))
    return f"#{clamped:02X}{clamped:02X}{clamped:02X}"


def infer_fill_color_from_style_payload(fill_payload: Any) -> str | None:
    if not isinstance(fill_payload, dict):
        return None
    entries = fill_payload.get("field_1")
    if not isinstance(entries, list):
        return None
    raw_codes: list[int] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        code = _to_int(entry.get("field_0"))
        if code is None:
            continue
        raw_codes.append(code)
    if not raw_codes:
        return None
    # Empirical mapping from observed PR text payloads:
    # code=12 -> #F0F0F0, higher codes saturate near white.
    mapped_levels = [max(0, min(255, code * 20)) for code in raw_codes]
    # Empirically, the highest stop carries the intended visible swatch value.
    gray = max(mapped_levels)
    return _hex_gray(gray)


def _format_hex_rgb(r: int, g: int, b: int) -> str:
    return "#{:02X}{:02X}{:02X}".format(r, g, b)


def infer_colors_from_payload_tail(
    payload: bytes,
    text_value: str | None,
    *,
    stroke_enabled: bool = False,
) -> dict[str, str]:
    if len(payload) < 12:
        return {}

    if not (isinstance(text_value, str) and text_value):
        return {}

    text_bytes = text_value.encode("utf-8", errors="ignore")
    if not text_bytes:
        return {}

    text_len = len(text_bytes)
    search_from = len(payload)
    while True:
        pos = payload.rfind(text_bytes, 0, search_from)
        if pos < 0:
            break
        if pos < 8:
            search_from = pos
            continue
        declared_len = struct.unpack_from("<I", payload, pos - 4)[0]
        if declared_len != text_len:
            search_from = pos
            continue

        result: dict[str, str] = {}
        if payload[pos - 8] == 0:
            fill_hex = _format_hex_rgb(payload[pos - 7], payload[pos - 6], payload[pos - 5])
            result["fill_color"] = fill_hex

            scan_start = max(0, pos - 96)
            for i in range(pos - 9, scan_start - 1, -1):
                if not stroke_enabled:
                    break
                if payload[i] != 0 or i + 3 >= len(payload):
                    continue
                r = payload[i + 1]
                g = payload[i + 2]
                b = payload[i + 3]
                if r == 0 and g == 0 and b == 0:
                    continue
                # Explicit text color swatches in these PR flatbuffers appear as
                # 00 R G B followed by the nested style table marker.
                if payload[i + 4 : i + 12] != b"\x0A\x00\x08\x00\x05\x00\x06\x00":
                    continue
                stroke_hex = _format_hex_rgb(r, g, b)
                if stroke_hex != fill_hex:
                    result["stroke_color"] = stroke_hex
                    break
        if result:
            if stroke_enabled and "stroke_color" not in result:
                result["stroke_color"] = "#FFFFFF"
                result["stroke_color_source"] = "flatbuffer text style default stroke color"
            return result
        search_from = pos

    # Avoid scanning arbitrary tail bytes for 00 R G B patterns.
    # On some Premiere text payloads those bytes are FlatBuffer structure data,
    # which can be misread as near-black fills like #300000 or #040000.
    return {}


def infer_background_color_from_payload(payload: bytes) -> str | None:
    marker = b"\x32\xFF\xFF\xFF\x00"
    pos = payload.find(marker)
    while pos >= 0:
        color_start = pos + len(marker)
        color_end = color_start + 3
        if color_end + 4 <= len(payload) and payload[color_end : color_end + 4] == b"\x3A\xFF\xFF\xFF":
            return _format_hex_rgb(payload[color_start], payload[color_start + 1], payload[color_start + 2])
        pos = payload.find(marker, pos + 1)
    return None


def infer_shadow_color_from_payload(payload: bytes) -> str | None:
    marker = b"\x3A\xFF\xFF\xFF\x00"
    pos = payload.find(marker)
    while pos >= 0:
        color_start = pos + len(marker)
        color_end = color_start + 3
        if color_end + 1 <= len(payload) and payload[color_end] == 0x01:
            return _format_hex_rgb(payload[color_start], payload[color_start + 1], payload[color_start + 2])
        pos = payload.find(marker, pos + 1)
    return None
TEXT_COMPONENT_TRANSFORM_PROPERTY_NAMES = {
    "\u4f4d\u7f6e",
    "Position",
    "\u7f29\u653e",
    "Scale",
    "\u6c34\u5e73\u7f29\u653e",
    "Horizontal Scale",
    "\u7b49\u6bd4\u7f29\u653e",
    "Uniform Scale",
    "\u65cb\u8f6c",
    "Rotation",
    "\u4e0d\u900f\u660e\u5ea6",
    "Opacity",
    "\u951a\u70b9",
    "Anchor Point",
}
MASK_COMPONENT_TRANSFORM_PROPERTY_NAMES = {
    "\u4f4d\u7f6e",
    "Position",
    "\u7f29\u653e",
    "Scale",
    "\u7f29\u653e\u5bbd\u5ea6",
    "Scale Width",
    "\u7f29\u653e\u9ad8\u5ea6",
    "Scale Height",
    "\u7b49\u6bd4\u7f29\u653e",
    "Uniform Scale",
    "\u65cb\u8f6c",
    "Rotation",
    "\u951a\u70b9",
    "Anchor Point",
}
TRANSITION_INTERNAL_PROPERTY_NAMES = {
    "Error occurred",
    "Transition Timing",
    "Controls",
    "Visual Curve Editor",
    "Animation Controls",
    "FI Motion Blur Engine",
    "Curve Graph",
    "Applied Version",
    "Old Applied Version",
    "Source B Layer",
    "Overlays Enabled",
    "Sequence Width",
    "Sequence Height",
    "Sequence Pixel Ratio",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse a Premiere .prproj and save an official-like JSON export.",
    )
    parser.add_argument("input", help="Path to the .prproj file.")
    parser.add_argument(
        "-o",
        "--output",
        help="Output JSON path. Defaults to <input>.json",
    )
    parser.add_argument(
        "--exported-at",
        help="Override the exported_at field. Defaults to the current UTC time.",
    )
    return parser.parse_args()


def read_project_xml(path: Path) -> bytes:
    try:
        with gzip.open(path, "rb") as handle:
            return handle.read()
    except OSError:
        return path.read_bytes()


def format_exported_at(dt: datetime) -> str:
    weekdays = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    months = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]
    return (
        f"{weekdays[dt.weekday()]}, {dt.day:02d} {months[dt.month - 1]} "
        f"{dt.year:04d} {dt.hour:02d}:{dt.minute:02d}:{dt.second:02d} GMT"
    )


def get_text(elem: ET.Element | None, path: str | None = None, *, strip: bool = True) -> str | None:
    target = elem.find(path) if elem is not None and path else elem
    if target is None or target.text is None:
        return None
    return target.text.strip() if strip else target.text


def parse_int(value: str | None, default: int = 0) -> int:
    if value is None:
        return default
    text = value.strip()
    if not text:
        return default
    try:
        return int(text)
    except ValueError:
        try:
            return int(float(text))
        except ValueError:
            return default


def parse_float_or_none(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_bool_text(value: str | None) -> bool | None:
    if value is None:
        return None
    text = value.strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def parse_frame_rect(value: str | None) -> tuple[int, int] | None:
    if value is None:
        return None
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 4:
        return None
    try:
        left, top, right, bottom = (int(float(part)) for part in parts)
    except ValueError:
        return None
    width = max(0, right - left)
    height = max(0, bottom - top)
    if width <= 0 or height <= 0:
        return None
    return width, height


def decode_color_from_importer_prefs(value: str | None) -> list[int] | None:
    if value is None:
        return None
    token = value.strip()
    if not token:
        return None
    try:
        raw = base64.b64decode(token)
    except (ValueError, TypeError):
        return None
    if len(raw) < 3:
        return None
    return [raw[0], raw[1], raw[2], 255]


def decode_importer_prefs_title_xml(value: str | None) -> str | None:
    if value is None:
        return None
    token = value.strip()
    if not token:
        return None
    try:
        raw = base64.b64decode(token)
    except (ValueError, TypeError):
        return None
    zlib_offset = raw.find(b"\x78\x9c")
    if zlib_offset < 0:
        return None
    try:
        decompressed = zlib.decompress(raw[zlib_offset:])
    except zlib.error:
        return None
    if decompressed.startswith(b"\xff\xfe"):
        try:
            return decompressed[2:].decode("utf-16le", errors="ignore")
        except UnicodeDecodeError:
            return None
    try:
        return decompressed.decode("utf-16le", errors="ignore")
    except UnicodeDecodeError:
        return None


def extract_text_content_from_importer_prefs(value: str | None) -> list[str]:
    title_xml = decode_importer_prefs_title_xml(value)
    if not title_xml:
        return []
    try:
        root = ET.fromstring(title_xml)
    except ET.ParseError:
        return []
    values: list[str] = []
    for elem in root.iter():
        if elem.tag != "TRString":
            continue
        text = (elem.text or "").strip()
        if text:
            values.append(text)
    return values


def _xml_child_text(elem: ET.Element | None, path: str) -> str | None:
    return get_text(elem, path, strip=True) if elem is not None else None


def _xml_color_spec_to_dict(elem: ET.Element | None) -> dict[str, Any] | None:
    if elem is None:
        return None
    red = parse_int(_xml_child_text(elem, "./red"), -1)
    green = parse_int(_xml_child_text(elem, "./green"), -1)
    blue = parse_int(_xml_child_text(elem, "./blue"), -1)
    if min(red, green, blue) < 0:
        return None
    result: dict[str, Any] = {
        "index": elem.get("index"),
        "red": max(0, min(255, red)),
        "green": max(0, min(255, green)),
        "blue": max(0, min(255, blue)),
        "hex": _format_hex_rgb(red, green, blue),
    }
    xpar = parse_int(_xml_child_text(elem, "./xpar"), -1)
    if xpar >= 0:
        result["xpar"] = xpar
    return result


def _parse_importer_prefs_text_description(elem: ET.Element) -> dict[str, Any]:
    type_spec = elem.find("./TypeSpec")
    result: dict[str, Any] = {
        "reference": elem.get("Reference"),
    }
    int_fields = [
        ("font_size", "./txHeight"),
        ("font_width", "./txWidth"),
        ("kerning", "./txKern"),
        ("baseline_shift", "./baselineShift"),
        ("leading", "./leading"),
        ("small_caps_percent", "./txSCaps"),
    ]
    for output_key, path in int_fields:
        raw_value = _xml_child_text(type_spec, path)
        if raw_value is not None:
            result[output_key] = parse_int(raw_value, 0)

    text_fields = {
        "font_full_name": "./fifullName",
        "font_family": "./fifontFamilyName",
        "font_style": "./fifontStyle",
    }
    for output_key, path in text_fields.items():
        raw_value = _xml_child_text(type_spec, path)
        if raw_value:
            result[output_key] = raw_value

    bool_fields = {
        "bold": "./fiBold",
        "italic": "./fiItalic",
        "small_caps": "./txSCapsOn",
        "underline": "./txUnderline",
    }
    for output_key, path in bool_fields.items():
        raw_value = _xml_child_text(type_spec, path)
        if raw_value is None:
            continue
        if raw_value in {"0", "1"}:
            result[output_key] = raw_value == "1"
        else:
            parsed = parse_bool_text(raw_value)
            if parsed is not None:
                result[output_key] = parsed
    return result


def _parse_importer_prefs_shader(elem: ET.Element) -> dict[str, Any] | None:
    reference = _xml_child_text(elem, "./cReference")
    if not reference:
        return None
    colors = []
    for color_elem in elem.findall(".//ColorSpec"):
        color_spec = _xml_color_spec_to_dict(color_elem)
        if color_spec:
            colors.append(color_spec)
    result: dict[str, Any] = {
        "reference": reference,
        "classic_style": _xml_child_text(elem, "./classicStyle"),
        "colors": colors,
    }
    if colors:
        result["primary_color"] = colors[0]["hex"]
        if "xpar" in colors[0]:
            result["primary_color_xpar"] = colors[0]["xpar"]
    return result


def _parse_importer_prefs_style(elem: ET.Element, shaders: dict[str, dict[str, Any]]) -> dict[str, Any]:
    style_id = elem.get("ID")
    shader_refs: dict[str, str] = {}
    for shader_ref_elem in elem.findall("./ShaderList/ShaderRef"):
        painter_number = shader_ref_elem.get("PainterNumber")
        shader_ref = _xml_child_text(shader_ref_elem, "./shaderRef")
        if painter_number and shader_ref and shader_ref != "0":
            shader_refs[painter_number] = shader_ref

    result: dict[str, Any] = {
        "id": style_id,
        "shader_refs": shader_refs,
    }
    fill_shader_ref = shader_refs.get("15")
    if fill_shader_ref:
        result["fill_shader_ref"] = fill_shader_ref
        fill_shader = shaders.get(fill_shader_ref) or {}
        if fill_shader.get("primary_color"):
            result["fill_color"] = fill_shader["primary_color"]
            if fill_shader.get("primary_color_xpar") is not None:
                result["fill_color_xpar"] = fill_shader["primary_color_xpar"]
    shadow_shader_ref = shader_refs.get("-1")
    if shadow_shader_ref:
        result["shadow_shader_ref"] = shadow_shader_ref
        shadow_shader = shaders.get(shadow_shader_ref) or {}
        if shadow_shader.get("primary_color"):
            result["shadow_color"] = shadow_shader["primary_color"]
            if shadow_shader.get("primary_color_xpar") is not None:
                result["shadow_color_xpar"] = shadow_shader["primary_color_xpar"]
    return result


def _resolve_legacy_title_run(
    character_attr: ET.Element,
    *,
    text_descriptions: dict[str, dict[str, Any]],
    styles: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    text_ref = character_attr.get("TextRef")
    style_ref = character_attr.get("StyleRef")
    text_description = text_descriptions.get(text_ref or "") or {}
    style = styles.get(style_ref or "") or {}
    result: dict[str, Any] = {
        "run_count": parse_int(character_attr.get("RunCount"), 0),
        "style_ref": style_ref,
        "text_ref": text_ref,
    }
    for key in [
        "font_family",
        "font_style",
        "font_full_name",
        "font_size",
        "font_width",
        "bold",
        "italic",
        "underline",
        "leading",
        "baseline_shift",
    ]:
        if key in text_description:
            result[key] = text_description[key]
    for key in ["fill_color", "fill_color_xpar", "shadow_color", "shadow_color_xpar"]:
        if key in style:
            result[key] = style[key]
    for attr_name, output_key in [
        ("TXKerning", "kerning"),
        ("TXPostKerning", "post_kerning"),
        ("BaselineShifting", "baseline_shifting"),
    ]:
        raw_value = character_attr.get(attr_name)
        if raw_value is not None:
            result[output_key] = parse_float_or_none(raw_value)
    return result


def parse_importer_prefs_title(value: str | None) -> dict[str, Any] | None:
    title_xml = decode_importer_prefs_title_xml(value)
    if not title_xml:
        return None
    try:
        root = ET.fromstring(title_xml)
    except ET.ParseError:
        return None

    text_descriptions: dict[str, dict[str, Any]] = {}
    for elem in root.iter("TextDescription"):
        parsed = _parse_importer_prefs_text_description(elem)
        reference = parsed.get("reference")
        if isinstance(reference, str) and reference:
            text_descriptions[reference] = parsed

    shaders: dict[str, dict[str, Any]] = {}
    for elem in root.iter("Shader"):
        parsed_shader = _parse_importer_prefs_shader(elem)
        if parsed_shader is None:
            continue
        reference = parsed_shader["reference"]
        shaders[reference] = parsed_shader

    styles: dict[str, dict[str, Any]] = {}
    for elem in root.iter("Style"):
        parsed_style = _parse_importer_prefs_style(elem, shaders)
        style_id = parsed_style.get("id")
        if isinstance(style_id, str) and style_id:
            styles[style_id] = parsed_style

    lines: list[dict[str, Any]] = []
    for elem in root.iter("TextLine"):
        raw_text = get_text(elem.find("./TRString"), strip=False)
        text = raw_text.strip() if isinstance(raw_text, str) else ""
        if not text:
            continue
        line: dict[str, Any] = {
            "object_id": elem.get("objectID"),
            "persistent_id": elem.get("persistentID"),
            "text": text,
            "alignment": _xml_child_text(elem, "./Alignment"),
            "rtl": parse_bool_text(_xml_child_text(elem, "./RTL")),
            "enclosing_object_type": _xml_child_text(elem, "./EnclosingObjectType"),
        }
        position: dict[str, Any] = {}
        for output_key, path in [
            ("x", "./BaseProperties/XPos"),
            ("baseline", "./BaseProperties/txBase"),
            ("angle", "./BaseProperties/angle"),
            ("object_leading", "./BaseProperties/objectLeading"),
        ]:
            parsed_float = parse_float_or_none(_xml_child_text(elem, path))
            if parsed_float is not None:
                position[output_key] = parsed_float
        vertical_text = parse_bool_text(_xml_child_text(elem, "./BaseProperties/verticalText"))
        if vertical_text is not None:
            position["vertical_text"] = vertical_text
        if position:
            line["position"] = position

        runs = [
            _resolve_legacy_title_run(
                character_attr,
                text_descriptions=text_descriptions,
                styles=styles,
            )
            for character_attr in elem.findall("./RunLengthEncodedCharacterAttributes/CharacterAttributes")
        ]
        if runs:
            line["runs"] = runs
            first_run = runs[0]
            for key in [
                "font_family",
                "font_style",
                "font_full_name",
                "font_size",
                "fill_color",
                "shadow_color",
            ]:
                if key in first_run:
                    line[key] = first_run[key]
        lines.append(line)

    if not lines:
        return None

    layout_dimension: dict[str, Any] = {}
    for output_key, path in [
        ("width", ".//LayoutDimension/pXPIXELS"),
        ("height", ".//LayoutDimension/pYLINES"),
        ("screen_aspect_ratio", ".//LayoutDimension/pSCREENAR"),
    ]:
        raw_value = _xml_child_text(root, path)
        if raw_value is not None:
            layout_dimension[output_key] = parse_float_or_none(raw_value)

    result: dict[str, Any] = {
        "source": "importer_prefs_title_xml",
        "text": [line["text"] for line in lines],
        "lines": lines,
        "text_descriptions": text_descriptions,
        "styles": styles,
        "shaders": shaders,
    }
    if layout_dimension:
        result["layout_dimension"] = layout_dimension
    return result


def format_node_id(value: int) -> str:
    return f"{value:08x}"


def seconds_from_ticks(ticks: int) -> int | float:
    text = format(Decimal(ticks) / TICKS_PER_SECOND, ".15g")
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    return float(text)


def time_dict(ticks: int) -> dict[str, Any]:
    return {
        "seconds": seconds_from_ticks(ticks),
        "ticks": str(ticks),
    }


def normalize_number_text(text: str) -> str:
    try:
        number = Decimal(text)
    except InvalidOperation:
        return text

    if number == number.to_integral_value():
        return str(int(number))

    number = snap_binary_fraction(number)
    magnitude = abs(number)
    if magnitude >= 1:
        normalized = format(number, ".15g")
    elif magnitude >= Decimal("0.1"):
        normalized = format(number, ".14g")
    else:
        quantized = number.quantize(PARAM_VALUE_QUANT, rounding=ROUND_HALF_UP)
        normalized = format(quantized, "f")

    normalized = normalized.rstrip("0").rstrip(".")
    if normalized in {"", "-0"}:
        return "0"
    return normalized


def snap_binary_fraction(number: Decimal) -> Decimal:
    best = number
    best_diff = None

    for power in range(4, 21):
        denominator = 1 << power
        numerator = int((number * denominator).to_integral_value(rounding=ROUND_HALF_UP))
        candidate = Decimal(numerator) / Decimal(denominator)
        diff = abs(candidate - number)
        if best_diff is None or diff < best_diff:
            best = candidate
            best_diff = diff

    if best_diff is not None and best_diff <= Decimal("0.000000000001"):
        return best
    return number


def parse_scalar_value(text: str) -> Any:
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False

    normalized = normalize_number_text(text)
    if normalized != text or re.fullmatch(r"-?\d+(?:\.\d+)?", normalized):
        if re.fullmatch(r"-?\d+", normalized):
            return int(normalized)
        if re.fullmatch(r"-?\d+\.\d+", normalized):
            return float(normalized)
    return text


def decode_arb_value(value: str | None, *, xml_elem: ET.Element | None = None) -> Any:
    if not value:
        return ""
    try:
        raw = base64.b64decode(value)
    except Exception:
        return ""
    if not raw:
        return ""

    structured = decode_structured_arb_payload(raw)
    if structured is not None:
        return attach_arb_source_token(attach_raw_arb_payload(structured, raw), value, xml_elem)

    candidates = extract_arb_utf8_strings(raw)
    filtered = [
        candidate
        for candidate in candidates
        if len(candidate.strip()) >= 2 and not is_arb_metadata_text(candidate)
    ]
    if filtered:
        return filtered[-1]
    nontrivial_candidates = [candidate for candidate in candidates if len(candidate.strip()) >= 2]
    if nontrivial_candidates:
        return nontrivial_candidates[-1]

    try:
        utf8_text = raw.decode("utf-8").rstrip("\x00")
    except UnicodeDecodeError:
        utf8_text = ""
    if utf8_text and is_printable_text(utf8_text):
        return utf8_text

    return attach_arb_source_token({
        "format": "binary_arb",
        "byte_length": len(raw),
        "hex_preview": raw[:64].hex(),
        "raw_base64": base64.b64encode(raw).decode("ascii"),
    }, value, xml_elem)


def decode_structured_arb_payload(raw: bytes) -> dict[str, Any] | None:
    decoded_json = try_decode_text_param_json(raw)
    if decoded_json is not None:
        return decoded_json

    decoded_flatbuffer = try_decode_text_param_flatbuffer(raw)
    if decoded_flatbuffer is not None:
        return decoded_flatbuffer

    decoded_generic_flatbuffer = try_decode_generic_flatbuffer(raw)
    if decoded_generic_flatbuffer is not None:
        return decoded_generic_flatbuffer

    return None


def attach_raw_arb_payload(payload: dict[str, Any], raw: bytes) -> dict[str, Any]:
    result = dict(payload)
    result["byte_length"] = len(raw)
    result["raw_base64"] = base64.b64encode(raw).decode("ascii")
    result["hex_preview"] = raw[:64].hex()
    return result


def attach_arb_source_token(
    payload: dict[str, Any],
    value: str | None,
    xml_elem: ET.Element | None = None,
) -> dict[str, Any]:
    result = dict(payload)
    stripped_value = value.strip() if value else ""
    if stripped_value:
        result["source_base64_token"] = stripped_value

    if xml_elem is None:
        return result

    attrs = dict(xml_elem.attrib)
    xml_token: dict[str, Any] = {
        "tag": xml_elem.tag,
        "attributes": attrs,
    }
    if stripped_value:
        xml_token["text_base64"] = stripped_value

    serialized = ET.tostring(xml_elem, encoding="unicode")
    if serialized:
        xml_token["serialized"] = serialized

    result["source_xml_token"] = xml_token
    encoding = attrs.get("Encoding")
    binary_hash = attrs.get("BinaryHash")
    if encoding:
        result["source_encoding"] = encoding
    if binary_hash:
        result["source_binary_hash"] = binary_hash
    return result


def try_decode_text_param_json(raw: bytes) -> dict[str, Any] | None:
    for start in (8, 12, 0):
        decoded = try_decode_json_text(raw, start)
        if decoded is not None:
            return decoded
    return None


def try_decode_json_text(raw: bytes, start: int) -> dict[str, Any] | None:
    if start >= len(raw):
        return None

    text = raw[start:].decode("utf-16le", errors="ignore").rstrip("\x00").strip()
    if not text:
        return None

    if text.startswith('"mTextParam"'):
        text = "{" + text
    elif text.startswith('mTextParam"'):
        text = '{"' + text

    if not text.startswith("{"):
        return None

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None

    if not isinstance(payload, dict):
        return None
    if "mTextParam" not in payload and "mStyleSheet" not in payload and "mText" not in payload:
        return None

    return normalize_text_param_json_payload(payload)


def normalize_text_param_json_payload(payload: dict[str, Any]) -> dict[str, Any]:
    raw_text_param = payload.get("mTextParam") if isinstance(payload.get("mTextParam"), dict) else payload
    style_sheet = raw_text_param.get("mStyleSheet") if isinstance(raw_text_param.get("mStyleSheet"), dict) else {}
    normalized_style = normalize_text_style_sheet(style_sheet)

    result: dict[str, Any] = {
        "format": "text_param_json_utf16",
        "text": style_sheet.get("mText", ""),
        "alignment_index": raw_text_param.get("mAlignment"),
        "leading": raw_text_param.get("mLeading"),
        "ligatures": raw_text_param.get("mLigatures"),
        "rtl": raw_text_param.get("mRTL"),
        "indic": raw_text_param.get("mIndic"),
        "hindi_digits": raw_text_param.get("mHindiDigits"),
        "is_vertical_text": raw_text_param.get("mIsVerticalText"),
        "is_mask": raw_text_param.get("mIsMask"),
        "is_mask_inverted": raw_text_param.get("mIsMaskInverted"),
        "bounds": {
            "width": raw_text_param.get("mWidth"),
            "height": raw_text_param.get("mHeight"),
            "tab_width": raw_text_param.get("mTabWidth"),
        },
        "background": {
            "visible": raw_text_param.get("mBackFillVisible"),
            "color": raw_text_param.get("mBackFillColor"),
            "opacity": raw_text_param.get("mBackFillOpacity"),
            "size": raw_text_param.get("mBackFillSize"),
        },
        "shadow": {
            "visible": raw_text_param.get("mShadowVisible"),
            "color": raw_text_param.get("mShadowColor"),
            "opacity": raw_text_param.get("mShadowOpacity"),
            "blur": raw_text_param.get("mShadowBlur"),
            "size": raw_text_param.get("mShadowSize"),
            "angle": raw_text_param.get("mShadowAngle"),
            "offset": raw_text_param.get("mShadowOffset"),
        },
        "stroke_style": {
            "num_strokes": raw_text_param.get("mNumStrokes"),
            "line_cap_type": raw_text_param.get("mLineCapType"),
            "line_join_type": raw_text_param.get("mLineJoinType"),
            "miter_limit": raw_text_param.get("mMiterLimit"),
        },
        "default_run": raw_text_param.get("mDefaultRun"),
        "style": normalized_style,
        "raw_text_param": raw_text_param,
    }
    result["text_mode"] = infer_text_mode_from_bounds(result.get("bounds"))
    result["text_mode_source"] = "mTextParam.mWidth/mHeight"
    alignment_index = result.get("alignment_index")
    result.update(
        normalize_text_alignment(alignment_index if isinstance(alignment_index, int) else None)
    )

    for key in (
        "font_name",
        "font_size",
        "tracking",
        "kerning",
        "baseline_shift",
        "baseline_option",
        "caps_option",
        "faux_bold",
        "faux_italic",
        "fill_color",
        "fill_visible",
        "fill_over_stroke",
        "stroke_color",
        "stroke_visible",
        "stroke_width",
        "additional_stroke_color",
        "additional_stroke_visible",
        "additional_stroke_width",
        "tsumi",
    ):
        style_value = normalized_style.get(key)
        if isinstance(style_value, dict) and "value" in style_value:
            result[key] = style_value.get("value")

    return apply_inferred_font_flags(result)


def normalize_text_style_sheet(style_sheet: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}

    for key, value in style_sheet.items():
        if key == "mText":
            normalized["text"] = value
            continue

        normalized_key = m_key_to_snake(key)
        if isinstance(value, dict) and isinstance(value.get("mParamValues"), list):
            normalized[normalized_key] = normalize_text_param_values(value["mParamValues"])
        else:
            normalized[normalized_key] = value

    return normalized


def normalize_text_param_values(param_values: list[Any]) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []

    for item in param_values:
        if not isinstance(item, list | tuple) or len(item) != 2:
            continue
        runs.append(
            {
                "start": item[0],
                "value": item[1],
            }
        )

    result: dict[str, Any] = {"runs": runs}
    if len(runs) == 1 and runs[0].get("start") == 0:
        result["value"] = runs[0].get("value")
    return result


def m_key_to_snake(key: str) -> str:
    if key.startswith("m") and len(key) > 1 and key[1].isupper():
        key = key[1:]
    key = re.sub(r"(?<!^)(?=[A-Z])", "_", key).lower()
    return key


def try_decode_text_param_flatbuffer(raw: bytes) -> dict[str, Any] | None:
    if len(raw) < 20:
        return None
    if struct.unpack_from("<I", raw, 8)[0] != 0x11223344:
        return None

    payload = raw[12:]
    if len(payload) < 8:
        return None

    root_pos = struct.unpack_from("<I", payload, 0)[0]
    root_table = flatbuffer_get_table(payload, root_pos)
    if root_table is None:
        return None

    main_pos = flatbuffer_follow_uoffset(payload, root_table, 0)
    if main_pos is None:
        return None
    main_table = flatbuffer_get_table(payload, main_pos)
    if main_table is None:
        return None

    field_entries = flatbuffer_prefix_field_entries(
        flatbuffer_describe_table_fields(payload, root_table, depth=1),
        "root",
    )
    field_entries.extend(
        flatbuffer_prefix_field_entries(
            flatbuffer_describe_table_fields(payload, main_table, depth=1),
            "main",
        )
    )
    string_pool = flatbuffer_read_string_vector(payload, main_table, 1)
    run_table_positions = flatbuffer_read_table_vector(payload, main_table, 0)
    if not string_pool and not run_table_positions:
        return None

    raw_fields = flatbuffer_decode_table_fields(payload, main_table, skip_indexes={0, 1}, depth=1)
    probable_fonts = [text for text in string_pool if is_probable_font_resource(text)]
    runs: list[dict[str, Any]] = []

    for run_index, run_pos in enumerate(run_table_positions):
        run_table = flatbuffer_get_table(payload, run_pos)
        if run_table is None:
            continue

        field_entries.extend(
            flatbuffer_prefix_field_entries(
                flatbuffer_describe_table_fields(payload, run_table, depth=1),
                f"runs[{run_index}]",
            )
        )
        text_pos = flatbuffer_follow_uoffset(payload, run_table, 0)
        style_pos = flatbuffer_follow_uoffset(payload, run_table, 1)
        text_value = flatbuffer_read_string(payload, text_pos) if text_pos is not None else ""
        style_table = flatbuffer_get_table(payload, style_pos) if style_pos is not None else None
        if style_table is not None:
            field_entries.extend(
                flatbuffer_prefix_field_entries(
                    flatbuffer_describe_table_fields(payload, style_table, depth=1),
                    f"runs[{run_index}].style",
                )
            )
        style_fields = (
            flatbuffer_decode_table_fields(payload, style_table, depth=1)
            if style_table is not None
            else {}
        )
        inferred_style = infer_flatbuffer_style(style_fields, string_pool, probable_fonts, raw_fields)

        run_data = {
            "text": text_value,
            "style": style_fields,
        }
        if inferred_style:
            run_data["inferred_style"] = apply_inferred_font_flags(inferred_style)
        runs.append(run_data)

    alignment_index = flatbuffer_field_entry_int32(field_entries, "main.field_4")
    if alignment_index is not None:
        raw_fields[f"field_{TEXT_ALIGNMENT_FIELD_INDEX}"] = alignment_index
    result: dict[str, Any] = {
        "format": "text_param_flatbuffer",
        "text": "".join(run.get("text", "") for run in runs),
        "field_entries": field_entries,
        "string_pool": string_pool,
        "runs": runs,
        "raw_fields": raw_fields,
    }

    result.update(normalize_text_alignment(alignment_index))

    inferred_layout = infer_flatbuffer_text_layout(raw_fields)
    if inferred_layout:
        result["inferred_layout"] = inferred_layout

    if len(probable_fonts) == 1:
        result["font_name"] = probable_fonts[0]
    elif probable_fonts:
        result["font_names"] = probable_fonts

    if len(runs) == 1 and isinstance(runs[0].get("inferred_style"), dict):
        inferred_style = runs[0]["inferred_style"]
        if "font_name" in inferred_style:
            result["font_name"] = inferred_style["font_name"]
        if "font_size" in inferred_style:
            result["font_size"] = inferred_style["font_size"]
        if "stroke_width" in inferred_style:
            result["stroke_width"] = inferred_style["stroke_width"]
        if "stroke_visible" in inferred_style:
            result["stroke_visible"] = inferred_style["stroke_visible"]
        if "fill_style_index" in inferred_style:
            result["fill_style_index"] = inferred_style["fill_style_index"]
        if "fill_style_payload" in inferred_style:
            result["fill_style_payload"] = inferred_style["fill_style_payload"]
        if "fill_visible" in inferred_style:
            result["fill_visible"] = inferred_style["fill_visible"]
        if "fill_color" in inferred_style:
            result["fill_color"] = inferred_style["fill_color"]
        if "fill_color_source" in inferred_style:
            result["fill_color_source"] = inferred_style["fill_color_source"]
        if "fill_color_confidence" in inferred_style:
            result["fill_color_confidence"] = inferred_style["fill_color_confidence"]
        if "tracking" in inferred_style:
            result["tracking"] = inferred_style["tracking"]
        if "baseline_shift" in inferred_style:
            result["baseline_shift"] = inferred_style["baseline_shift"]
        if "tsume" in inferred_style:
            result["tsume"] = inferred_style["tsume"]

    if "leading" in inferred_layout:
        result["leading"] = inferred_layout["leading"]
    if "bounds" in inferred_layout:
        result["bounds"] = inferred_layout["bounds"]
    if "text_mode" in inferred_layout:
        result["text_mode"] = inferred_layout["text_mode"]
        result["text_mode_source"] = "flatbuffer main.field_2/field_3"
    if "background" in inferred_layout:
        result["background"] = inferred_layout["background"]
        if result["background"].get("enabled") is True:
            background_color = infer_background_color_from_payload(payload)
            if background_color:
                result["background"]["color"] = background_color
                result["background"]["color_source"] = "flatbuffer main background color bytes"
                result["background"]["color_confidence"] = "high"
    if "shadow" in inferred_layout:
        result["shadow"] = inferred_layout["shadow"]
        if result["shadow"].get("enabled") is True:
            shadow_color = infer_shadow_color_from_payload(payload)
            if shadow_color:
                result["shadow"]["color"] = shadow_color
                result["shadow"]["color_source"] = "flatbuffer main shadow color bytes"
                result["shadow"]["color_confidence"] = "high"

    stroke_enabled = False
    for run in runs:
        inferred_style = run.get("inferred_style")
        if isinstance(inferred_style, dict) and inferred_style.get("stroke_visible") is True:
            stroke_enabled = True
            break
    tail_colors = infer_colors_from_payload_tail(
        payload,
        result.get("text"),
        stroke_enabled=stroke_enabled,
    )
    if tail_colors.get("fill_color"):
        result["fill_color"] = tail_colors["fill_color"]
        result["fill_color_source"] = "flatbuffer payload tail color bytes"
        result["fill_color_confidence"] = "high"
    if tail_colors.get("stroke_color"):
        result["stroke_color"] = tail_colors["stroke_color"]
        result["stroke_color_source"] = tail_colors.get(
            "stroke_color_source",
            "flatbuffer payload tail color bytes",
        )
        result["stroke_color_confidence"] = "high"

    return apply_inferred_font_flags(result)


def try_decode_generic_flatbuffer(raw: bytes) -> dict[str, Any] | None:
    if len(raw) < 8:
        return None

    root_pos = struct.unpack_from("<I", raw, 0)[0]
    root_table = flatbuffer_get_table(raw, root_pos)
    if root_table is None:
        return None

    root_fields = flatbuffer_decode_table_fields(raw, root_table, depth=1)
    if not root_fields or not has_meaningful_flatbuffer_content(root_fields):
        return None

    return {
        "format": "flatbuffer_generic",
        "root_fields": root_fields,
    }


def has_meaningful_flatbuffer_content(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, dict):
        return any(has_meaningful_flatbuffer_content(item) for item in value.values())
    if isinstance(value, list):
        return any(has_meaningful_flatbuffer_content(item) for item in value)
    return False


def flatbuffer_get_table(payload: bytes, pos: int | None) -> dict[str, Any] | None:
    if pos is None or pos < 4 or pos + 4 > len(payload):
        return None

    back = struct.unpack_from("<i", payload, pos)[0]
    if back <= 0 or back > pos:
        return None

    vtable_pos = pos - back
    if vtable_pos < 0 or vtable_pos + 4 > len(payload):
        return None

    vtable_length, object_length = struct.unpack_from("<HH", payload, vtable_pos)
    if (
        vtable_length < 4
        or vtable_length > 256
        or object_length < 4
        or pos + object_length > len(payload)
        or vtable_pos + vtable_length > len(payload)
    ):
        return None

    field_offsets: dict[int, int] = {}
    for field_index in range((vtable_length - 4) // 2):
        field_offset = struct.unpack_from("<H", payload, vtable_pos + 4 + field_index * 2)[0]
        if field_offset:
            if field_offset < 4 or field_offset >= object_length:
                return None
            field_offsets[field_index] = field_offset

    return {
        "pos": pos,
        "object_length": object_length,
        "field_offsets": field_offsets,
    }


def flatbuffer_follow_uoffset(payload: bytes, table: dict[str, Any], field_index: int) -> int | None:
    field_offset = table["field_offsets"].get(field_index)
    if field_offset is None:
        return None

    field_pos = table["pos"] + field_offset
    if field_pos + 4 > len(payload):
        return None

    rel = struct.unpack_from("<I", payload, field_pos)[0]
    if rel <= 0:
        return None

    target = field_pos + rel
    if target >= len(payload):
        return None
    return target


def flatbuffer_read_string(payload: bytes, pos: int | None) -> str | None:
    if pos is None or pos + 4 > len(payload):
        return None

    length = struct.unpack_from("<I", payload, pos)[0]
    if length < 0 or pos + 4 + length > len(payload):
        return None

    data = payload[pos + 4 : pos + 4 + length]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None

    if not is_printable_text(text):
        return None
    return text


def flatbuffer_read_string_vector(payload: bytes, table: dict[str, Any], field_index: int) -> list[str]:
    vector_pos = flatbuffer_follow_uoffset(payload, table, field_index)
    if vector_pos is None or vector_pos + 4 > len(payload):
        return []

    count = struct.unpack_from("<I", payload, vector_pos)[0]
    if count < 0 or count > 128 or vector_pos + 4 + count * 4 > len(payload):
        return []

    values: list[str] = []
    for item_index in range(count):
        element_pos = vector_pos + 4 + item_index * 4
        rel = struct.unpack_from("<I", payload, element_pos)[0]
        string_pos = element_pos + rel
        text = flatbuffer_read_string(payload, string_pos)
        if text is not None:
            values.append(text)
    return values


def flatbuffer_read_table_vector(payload: bytes, table: dict[str, Any], field_index: int) -> list[int]:
    vector_pos = flatbuffer_follow_uoffset(payload, table, field_index)
    if vector_pos is None or vector_pos + 4 > len(payload):
        return []

    count = struct.unpack_from("<I", payload, vector_pos)[0]
    if count < 0 or count > 128 or vector_pos + 4 + count * 4 > len(payload):
        return []

    positions: list[int] = []
    for item_index in range(count):
        element_pos = vector_pos + 4 + item_index * 4
        rel = struct.unpack_from("<I", payload, element_pos)[0]
        target = element_pos + rel
        if flatbuffer_get_table(payload, target) is not None:
            positions.append(target)
    return positions


def flatbuffer_prefix_field_entries(entries: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    prefixed: list[dict[str, Any]] = []
    for entry in entries:
        item = dict(entry)
        item["path"] = f"{prefix}.{entry['name']}"
        prefixed.append(item)
    return prefixed


def flatbuffer_field_entry_int32(
    entries: list[dict[str, Any]],
    path: str,
) -> int | None:
    for entry in entries:
        if entry.get("path") != path:
            continue
        raw_hex = entry.get("raw_hex")
        if not isinstance(raw_hex, str):
            return None
        try:
            raw = bytes.fromhex(raw_hex)
        except ValueError:
            return None
        if len(raw) < 4:
            return None
        return struct.unpack_from("<i", raw, 0)[0]
    return None


def normalize_text_alignment(index: int | None) -> dict[str, Any]:
    if index is None:
        name, label = DEFAULT_TEXT_ALIGNMENT
        return {
            "alignment": name,
            "alignment_label": label,
            "alignment_source": "default_missing_field_4",
        }

    name, label = TEXT_ALIGNMENT_BY_INDEX.get(
        index,
        (f"unknown_{index}", f"\u672a\u77e5\u5bf9\u9f50 {index}"),
    )
    return {
        "alignment_index": index,
        "alignment": name,
        "alignment_label": label,
        "alignment_source": "main.field_4",
    }


def flatbuffer_describe_table_fields(
    payload: bytes,
    table: dict[str, Any] | None,
    *,
    skip_indexes: set[int] | None = None,
    depth: int = 0,
) -> list[dict[str, Any]]:
    if table is None or depth > 8:
        return []

    skip_indexes = skip_indexes or set()
    result: list[dict[str, Any]] = []
    offsets_by_field = table["field_offsets"]
    sorted_offsets = sorted(offsets_by_field.items(), key=lambda item: item[1])

    for index, field_offset in sorted_offsets:
        if index in skip_indexes:
            continue

        next_offset = table["object_length"]
        for _, candidate_offset in sorted_offsets:
            if candidate_offset > field_offset:
                next_offset = candidate_offset
                break

        field_pos = table["pos"] + field_offset
        storage_size = max(1, next_offset - field_offset)
        raw_end = min(len(payload), field_pos + storage_size)
        entry = {
            "field": index,
            "name": f"field_{index}",
            "field_offset": field_offset,
            "storage_size": storage_size,
            "raw_hex": payload[field_pos:raw_end].hex(),
        }
        entry.update(flatbuffer_describe_field_value(payload, field_pos, storage_size, depth=depth))
        result.append(entry)

    return result


def flatbuffer_describe_field_value(
    payload: bytes,
    field_pos: int,
    storage_size: int,
    *,
    depth: int,
) -> dict[str, Any]:
    if field_pos >= len(payload):
        return {
            "value_type": "invalid",
            "value": None,
        }

    if storage_size == 1:
        raw_value = payload[field_pos]
        return {
            "value_type": "bool",
            "uint8": raw_value,
            "value": bool(raw_value),
        }

    if storage_size == 2 and field_pos + 2 <= len(payload):
        int16_value = struct.unpack_from("<h", payload, field_pos)[0]
        return {
            "value_type": "int16",
            "int16": int16_value,
            "uint16": struct.unpack_from("<H", payload, field_pos)[0],
            "value": int16_value,
        }

    if field_pos + 4 > len(payload):
        return {
            "value_type": "invalid",
            "value": None,
        }

    reference_value = flatbuffer_describe_reference(payload, field_pos, depth=depth + 1)
    if reference_value is not None:
        return reference_value

    int32_value = struct.unpack_from("<i", payload, field_pos)[0]
    float32_value = struct.unpack_from("<f", payload, field_pos)[0]
    result = {
        "value_type": "scalar32",
        "int32": int32_value,
        "uint32": struct.unpack_from("<I", payload, field_pos)[0],
        "value": flatbuffer_decode_scalar(payload[field_pos : field_pos + 4]),
    }
    result["float32"] = round(float32_value, 6) if math.isfinite(float32_value) else repr(float32_value)
    return result


def flatbuffer_describe_reference(payload: bytes, field_pos: int, *, depth: int) -> dict[str, Any] | None:
    if depth > 2:
        return None

    rel = struct.unpack_from("<I", payload, field_pos)[0]
    if rel <= 0:
        return None

    target = field_pos + rel
    if target >= len(payload):
        return None

    string_value = flatbuffer_read_string(payload, target)
    if string_value is not None:
        return {
            "value_type": "string",
            "target": target,
            "value": string_value,
        }

    nested_table = flatbuffer_get_table(payload, target)
    if nested_table is not None:
        return {
            "value_type": "table",
            "target": target,
            "field_indexes": sorted(nested_table["field_offsets"].keys()),
        }

    if target + 4 > len(payload):
        return None

    count = struct.unpack_from("<I", payload, target)[0]
    if count < 0 or count > 64 or target + 4 + count * 4 > len(payload):
        return None

    items: list[Any] = []
    item_types: set[str] = set()
    table_field_indexes: list[list[int]] = []
    for item_index in range(count):
        element_pos = target + 4 + item_index * 4
        element_rel = struct.unpack_from("<I", payload, element_pos)[0]
        element_target = element_pos + element_rel
        if element_target >= len(payload):
            return None

        element_string = flatbuffer_read_string(payload, element_target)
        if element_string is not None:
            items.append(element_string)
            item_types.add("string")
            continue

        element_table = flatbuffer_get_table(payload, element_target)
        if element_table is not None:
            item_types.add("table")
            table_field_indexes.append(sorted(element_table["field_offsets"].keys()))
            continue

        return None

    if item_types == {"string"}:
        value_type = "string_vector"
    elif item_types == {"table"}:
        value_type = "table_vector"
    else:
        value_type = "vector"

    result = {
        "value_type": value_type,
        "target": target,
        "length": count,
    }
    if value_type == "string_vector":
        result["value"] = items
    if value_type == "table_vector":
        result["item_field_indexes"] = table_field_indexes
    return result


def flatbuffer_decode_table_fields(
    payload: bytes,
    table: dict[str, Any],
    *,
    skip_indexes: set[int] | None = None,
    depth: int = 0,
) -> dict[str, Any]:
    if depth > 4:
        return {}

    skip_indexes = skip_indexes or set()
    result: dict[str, Any] = {}
    offsets_by_field = table["field_offsets"]
    sorted_offsets = sorted(offsets_by_field.items(), key=lambda item: item[1])

    for index, field_offset in sorted_offsets:
        if index in skip_indexes:
            continue

        next_offset = table["object_length"]
        for next_index, candidate_offset in sorted_offsets:
            if candidate_offset > field_offset:
                next_offset = candidate_offset
                break

        field_pos = table["pos"] + field_offset
        storage_size = max(1, next_offset - field_offset)
        value = flatbuffer_decode_field_value(payload, field_pos, storage_size, depth=depth)
        if value is not None:
            result[f"field_{index}"] = value

    return result


def flatbuffer_decode_field_value(payload: bytes, field_pos: int, storage_size: int, *, depth: int) -> Any:
    if field_pos >= len(payload):
        return None

    if storage_size == 1:
        return bool(payload[field_pos])

    if storage_size == 2 and field_pos + 2 <= len(payload):
        return struct.unpack_from("<h", payload, field_pos)[0]

    if field_pos + 4 > len(payload):
        return None

    ref_value = flatbuffer_try_decode_reference(payload, field_pos, depth=depth + 1)
    if ref_value is not None:
        return ref_value

    return flatbuffer_decode_scalar(payload[field_pos : field_pos + 4])


def flatbuffer_try_decode_reference(payload: bytes, field_pos: int, *, depth: int) -> Any:
    if depth > 4:
        return None

    rel = struct.unpack_from("<I", payload, field_pos)[0]
    if rel <= 0:
        return None

    target = field_pos + rel
    if target >= len(payload):
        return None

    string_value = flatbuffer_read_string(payload, target)
    if string_value is not None:
        return string_value

    nested_table = flatbuffer_get_table(payload, target)
    if nested_table is not None:
        return flatbuffer_decode_table_fields(payload, nested_table, depth=depth)

    if target + 4 > len(payload):
        return None

    count = struct.unpack_from("<I", payload, target)[0]
    if count < 0 or count > 64 or target + 4 + count * 4 > len(payload):
        return None

    items: list[Any] = []
    for item_index in range(count):
        element_pos = target + 4 + item_index * 4
        element_rel = struct.unpack_from("<I", payload, element_pos)[0]
        element_target = element_pos + element_rel
        if element_target >= len(payload):
            return None

        element_string = flatbuffer_read_string(payload, element_target)
        if element_string is not None:
            items.append(element_string)
            continue

        element_table = flatbuffer_get_table(payload, element_target)
        if element_table is not None:
            items.append(flatbuffer_decode_table_fields(payload, element_table, depth=depth + 1))
            continue

        return None

    return items


def flatbuffer_decode_scalar(raw: bytes) -> Any:
    int_value = struct.unpack_from("<i", raw, 0)[0]
    float_value = struct.unpack_from("<f", raw, 0)[0]

    if abs(float_value) >= 0.0001 and abs(float_value) < 1_000_000 and abs(int_value) > 1_000_000:
        return round(float_value, 6)
    if abs(int_value) <= 1_000_000:
        return int_value
    if abs(float_value) >= 0.0001 and abs(float_value) < 1_000_000:
        return round(float_value, 6)
    return int_value


def infer_flatbuffer_style(
    style_fields: dict[str, Any],
    string_pool: list[str],
    probable_fonts: list[str],
    raw_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    inferred: dict[str, Any] = {}

    # In the observed Premiere text payloads, an omitted font index selects
    # the first string-pool font.  FlatBuffers may omit default-zero scalars.
    font_index = style_fields.get("field_0", 0)
    if isinstance(font_index, int) and 0 <= font_index < len(string_pool):
        candidate = string_pool[font_index]
        if is_probable_font_resource(candidate):
            inferred["font_name"] = candidate

    if "font_name" not in inferred and len(probable_fonts) == 1:
        inferred["font_name"] = probable_fonts[0]

    font_size = style_fields.get("field_1")
    if isinstance(font_size, int | float) and font_size > 0:
        inferred["font_size"] = font_size

    tracking = style_fields.get("field_8")
    if isinstance(tracking, int | float):
        inferred["tracking"] = tracking

    baseline_shift = style_fields.get("field_10")
    if isinstance(baseline_shift, int | float):
        inferred["baseline_shift"] = baseline_shift

    tsume = style_fields.get("field_9")
    if isinstance(tsume, int | float):
        inferred["tsume"] = round(tsume * 100, 6) if 0 <= tsume <= 1.5 else tsume

    stroke_enabled_marker = style_fields.get("field_5") is True
    if stroke_enabled_marker:
        inferred["stroke_visible"] = True

    stroke_width = style_fields.get("field_6")
    if stroke_enabled_marker and isinstance(stroke_width, int | float) and 0 < stroke_width <= 20:
        inferred["stroke_width"] = stroke_width

    fill_style_index_raw = style_fields.get("field_23")
    if isinstance(fill_style_index_raw, int | float):
        fill_style_index = int(fill_style_index_raw)
        inferred["fill_style_index"] = fill_style_index
        inferred["fill_visible"] = True
        # This is a style identifier, not an RGB value.  Mapping its number
        # directly to a color produced false black text in case 83770.

    fill_payload = style_fields.get("field_21")
    if isinstance(fill_payload, int | float):
        fill_style_code = int(fill_payload)
        color_hint = FLATBUFFER_FILL_STYLE_FIELD21_COLOR_HINTS.get(fill_style_code)
        if color_hint:
            inferred["fill_color"] = color_hint
            inferred["fill_color_source"] = "flatbuffer runs[0].style.field_21(enum_hint)"
            inferred["fill_color_confidence"] = "medium"
    if isinstance(fill_payload, dict | list) and fill_payload:
        inferred["fill_style_payload"] = fill_payload
        payload_fill_color = infer_fill_color_from_style_payload(fill_payload)
        if payload_fill_color:
            inferred["fill_color"] = payload_fill_color
            inferred["fill_color_source"] = "flatbuffer runs[0].style.field_21(payload_hint)"
            inferred["fill_color_confidence"] = "medium"

    return inferred


def infer_flatbuffer_text_layout(raw_fields: dict[str, Any]) -> dict[str, Any]:
    inferred: dict[str, Any] = {}

    bounds: dict[str, Any] = {}
    width = raw_fields.get("field_2")
    if isinstance(width, int | float) and width > 0:
        bounds["width"] = width
    height = raw_fields.get("field_3")
    if isinstance(height, int | float) and height > 0:
        bounds["height"] = height
    if bounds:
        bounds["source"] = "flatbuffer main.field_2/field_3"
        inferred["bounds"] = bounds
        inferred["text_mode"] = "box_text"
    else:
        inferred["text_mode"] = "point_text"

    leading = raw_fields.get("field_6")
    if isinstance(leading, int | float):
        inferred["leading"] = leading

    background: dict[str, Any] = {}
    if isinstance(raw_fields.get("field_18"), bool):
        background["enabled"] = raw_fields["field_18"]
    expansion = raw_fields.get("field_20")
    if isinstance(expansion, int | float):
        background["expansion"] = expansion
    elif background.get("enabled") is True:
        background["expansion"] = 0
        background["expansion_source"] = "default_missing_flatbuffer main.field_20"
    background_opacity = raw_fields.get("field_19")
    if isinstance(background_opacity, int | float):
        background["opacity"] = background_opacity
    elif background.get("enabled") is True:
        background["opacity"] = 100
        background["opacity_source"] = "default_missing_flatbuffer main.field_19"
    corner_radius = raw_fields.get("field_34")
    if isinstance(corner_radius, int | float):
        background["corner_radius"] = corner_radius
    elif background.get("enabled") is True:
        background["corner_radius"] = 0
        background["corner_radius_source"] = "default_missing_flatbuffer main.field_34"
    if background:
        inferred["background"] = background

    shadow: dict[str, Any] = {}
    if isinstance(raw_fields.get("field_11"), bool):
        shadow["enabled"] = raw_fields["field_11"]
    opacity = raw_fields.get("field_12")
    if isinstance(opacity, int | float):
        shadow["opacity"] = opacity
    angle = raw_fields.get("field_13")
    if isinstance(angle, int | float):
        shadow["angle"] = angle
    elif shadow.get("enabled") is True:
        shadow["angle"] = 135
        shadow["angle_source"] = "default_missing_flatbuffer main.field_13"
    distance = raw_fields.get("field_14")
    if isinstance(distance, int | float):
        shadow["distance"] = distance
    blur = raw_fields.get("field_15")
    if isinstance(blur, int | float):
        shadow["blur"] = blur
        shadow["size"] = blur
    elif shadow.get("enabled") is True:
        shadow["blur"] = 0
        shadow["size"] = 0
        shadow["size_source"] = "default_missing_flatbuffer main.field_15"
    spread = raw_fields.get("field_16")
    if isinstance(spread, int | float):
        shadow["spread"] = spread
    if shadow:
        inferred["shadow"] = shadow

    return inferred


def infer_text_mode_from_bounds(bounds: Any) -> str:
    if not isinstance(bounds, dict):
        return "point_text"
    width = bounds.get("width")
    height = bounds.get("height")
    try:
        width_value = float(width)
        height_value = float(height)
    except (TypeError, ValueError):
        return "point_text"
    return "box_text" if width_value > 0 and height_value > 0 else "point_text"


def is_probable_font_resource(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 3:
        return False
    if not re.search(r"[A-Za-z]", stripped):
        return False
    if VERSION_METADATA_RE.fullmatch(stripped):
        return False
    if stripped in {",", ".", "-", "_"}:
        return False
    return True


def extract_arb_utf8_strings(raw: bytes) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()

    for offset in range(0, max(len(raw) - 4, 0)):
        length = struct.unpack_from("<I", raw, offset)[0]
        if length <= 0 or length > 4096:
            continue
        end = offset + 4 + length
        if end > len(raw):
            continue

        chunk = raw[offset + 4:end]
        try:
            text = chunk.decode("utf-8")
        except UnicodeDecodeError:
            continue

        text = text.rstrip("\x00")
        if not text or not is_printable_text(text):
            continue
        if text in seen:
            continue

        seen.add(text)
        candidates.append(text)

    return candidates


def is_printable_text(text: str) -> bool:
    return all(ch in "\r\n\t" or ord(ch) >= 32 for ch in text)


def is_arb_metadata_text(text: str) -> bool:
    stripped = text.strip("\x00").strip()
    if not stripped:
        return True
    if stripped in {"\r", "\n", "\t"}:
        return True
    if VERSION_METADATA_RE.fullmatch(stripped):
        return True
    if FONT_METADATA_RE.search(stripped):
        return True
    if ASCII_SLUG_RE.fullmatch(stripped):
        return True
    return False


def parse_param_value_token(param_tag: str, token: str) -> Any:
    if param_tag == "PointComponentParam":
        return [parse_scalar_value(part) for part in token.split(":")]
    return parse_scalar_value(token)


def parse_keyframe_curve_token(token: str | None) -> float | int | None:
    if token is None or token == "":
        return None
    value = parse_scalar_value(token)
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    return None


def is_color_property_name(name: str) -> bool:
    stripped = name.strip()
    if not stripped:
        return False
    if "\u989c\u8272" in stripped:
        return True
    lowered = stripped.lower()
    return lowered == "color" or lowered.endswith(" color")


def normalize_color_channel_16_to_8(value: int) -> int:
    if value <= 0:
        return 0
    if value >= 0xFFFF:
        return 255
    if value & 0x00FF == 0:
        return value >> 8
    return int(round(value * 255 / 65535))


def encode_color_value_as_hex(value: Any) -> str | None:
    if not isinstance(value, int) or value < 0:
        return None

    if value <= 0xFFFFFFFF:
        raw = value.to_bytes(4, "big")
        a, r, g, b = raw
    elif value <= 0xFFFFFFFFFFFFFFFF:
        raw = value.to_bytes(8, "big")
        a = normalize_color_channel_16_to_8(int.from_bytes(raw[0:2], "big"))
        r = normalize_color_channel_16_to_8(int.from_bytes(raw[2:4], "big"))
        g = normalize_color_channel_16_to_8(int.from_bytes(raw[4:6], "big"))
        b = normalize_color_channel_16_to_8(int.from_bytes(raw[6:8], "big"))
    else:
        return None

    if a >= 255:
        return f"#{r:02X}{g:02X}{b:02X}"
    return f"#{a:02X}{r:02X}{g:02X}{b:02X}"


def clone_value(value: Any) -> Any:
    return copy.deepcopy(value)


def is_blank_display_name(value: Any) -> bool:
    return not isinstance(value, str) or not value.strip()


def extract_text_value(value: Any) -> Any:
    if isinstance(value, dict):
        if value.get("text") is not None:
            return value.get("text")
        if value.get("textEditValue") is not None:
            return value.get("textEditValue")
    if isinstance(value, str):
        return value
    return None


def iter_component_properties(properties: list[dict[str, Any]] | None) -> Any:
    for prop in properties or []:
        yield prop
        nested = prop.get("properties")
        if isinstance(nested, list):
            for child in iter_component_properties(nested):
                yield child


def apply_inferred_font_flags(payload: dict[str, Any]) -> dict[str, Any]:
    faux_italic = payload.get("faux_italic")
    faux_bold = payload.get("faux_bold")
    if isinstance(faux_italic, bool) and faux_italic:
        payload["is_italic"] = True
    if isinstance(faux_bold, bool) and faux_bold:
        payload["is_bold"] = True

    font_name = payload.get("font_name")
    if not isinstance(font_name, str):
        return payload

    lowered = font_name.lower()
    if "italic" in lowered or "oblique" in lowered:
        payload.setdefault("is_italic", True)
    if any(token in lowered for token in ("bold", "black", "heavy", "semibold", "demibold")):
        payload.setdefault("is_bold", True)
    return payload


class PrprojParser:
    def __init__(self, input_path: Path, xml_bytes: bytes):
        self.input_path = input_path
        self.xml_root = ET.fromstring(xml_bytes)
        self.objects_by_id: dict[str, list[ET.Element]] = defaultdict(list)
        self.objects_by_uid: dict[str, ET.Element] = {}
        self.sequence_uid_order: list[str] = []
        self.sequence_uid_seen: set[str] = set()
        self.project_item_uid_by_masterclip_uid: dict[str, str] = {}
        self.project_item_summary_by_uid: dict[str, dict[str, Any]] = {}
        self.sequence_project_item_uid_by_sequence_uid: dict[str, str] = {}
        self.sequence_end_ticks_cache: dict[str, int] = {}
        self.synthetic_color_by_importer_hash: dict[str, list[int]] = {}
        self.binary_payloads_by_hash: dict[str, set[str]] = defaultdict(set)
        self.next_node_id = 1_000_000

        for elem in self.xml_root.iter():
            binary_hash = elem.get("BinaryHash")
            if binary_hash and elem.get("Encoding") == "base64" and (elem.text or "").strip():
                self.binary_payloads_by_hash[binary_hash].add("".join(elem.text.split()))
            object_id = elem.get("ObjectID")
            if object_id:
                self.objects_by_id[object_id].append(elem)
            object_uid = elem.get("ObjectUID")
            if object_uid:
                self.objects_by_uid[object_uid] = elem

        for item in self.xml_root.iter("ClipProjectItem"):
            object_uid = item.get("ObjectUID")
            master_clip_ref = item.find("./MasterClip")
            if object_uid and master_clip_ref is not None:
                master_uid = master_clip_ref.get("ObjectURef")
                if master_uid:
                    self.project_item_uid_by_masterclip_uid[master_uid] = object_uid

        for media_elem in self.xml_root.iter("Media"):
            importer_prefs_elem = media_elem.find("./ImporterPrefs")
            if importer_prefs_elem is None:
                continue
            importer_hash = importer_prefs_elem.get("BinaryHash")
            color = decode_color_from_importer_prefs(get_text(importer_prefs_elem, strip=False))
            if importer_hash and color is not None:
                self.synthetic_color_by_importer_hash[importer_hash] = color

    def resolve_id(self, object_id: str | None, expected_tags: Iterable[str] | None = None) -> ET.Element | None:
        if not object_id:
            return None
        candidates = self.objects_by_id.get(object_id, [])
        if not candidates:
            return None
        if expected_tags is not None:
            expected = set(expected_tags)
            for candidate in candidates:
                if candidate.tag in expected:
                    return candidate
        return candidates[-1]

    def resolve_uid(self, object_uid: str | None, expected_tags: Iterable[str] | None = None) -> ET.Element | None:
        if not object_uid:
            return None
        candidate = self.objects_by_uid.get(object_uid)
        if candidate is None:
            return None
        if expected_tags is None or candidate.tag in set(expected_tags):
            return candidate
        return None

    def resolve_ref(
        self,
        owner: ET.Element | None,
        path: str,
        expected_tags: Iterable[str] | None = None,
    ) -> ET.Element | None:
        if owner is None:
            return None
        ref_elem = owner.find(path)
        if ref_elem is None:
            return None
        if "ObjectRef" in ref_elem.attrib:
            return self.resolve_id(ref_elem.get("ObjectRef"), expected_tags)
        if "ObjectURef" in ref_elem.attrib:
            return self.resolve_uid(ref_elem.get("ObjectURef"), expected_tags)
        return None

    def alloc_node_id(self) -> str:
        node_id = format_node_id(self.next_node_id)
        self.next_node_id += 1
        return node_id

    def build_payload(self, exported_at: str) -> dict[str, Any]:
        project_root = self.build_root_item()
        sequences = self.build_sequences()
        self.promote_native_adjustment_layer_project_items(project_root, sequences)
        exporter = self.build_exporter_metadata()

        return {
            "exported_at": exported_at,
            "exporter": exporter,
            "project": {
                "name": self.input_path.name,
                "path": str(self.input_path),
                "root_item": project_root,
                "sequences": sequences,
            },
        }

    @staticmethod
    def promote_native_adjustment_layer_project_items(
        project_root: dict[str, Any],
        sequences: list[dict[str, Any]],
    ) -> None:
        """Propagate native clip flags to their shared project-item summaries."""
        adjustment_node_ids: set[str] = set()
        for sequence in sequences:
            for track in sequence.get("video_tracks") or []:
                for clip in track.get("clips") or []:
                    if not clip.get("is_adjustment_layer"):
                        continue
                    project_item = clip.get("project_item") or {}
                    node_id = project_item.get("node_id")
                    if node_id:
                        adjustment_node_ids.add(str(node_id))

        def promote(item: dict[str, Any]) -> None:
            if str(item.get("node_id") or "") in adjustment_node_ids:
                item["generated_type"] = "adjustment_layer"
            for child in item.get("children") or []:
                promote(child)

        promote(project_root)
        for sequence in sequences:
            for track_key in ("video_tracks", "audio_tracks"):
                for track in sequence.get(track_key) or []:
                    for clip in track.get("clips") or []:
                        project_item = clip.get("project_item") or {}
                        if str(project_item.get("node_id") or "") in adjustment_node_ids:
                            project_item["generated_type"] = "adjustment_layer"

    def build_exporter_metadata(self) -> dict[str, str]:
        modified = None
        for elem in self.xml_root.iter("MZ.BuildVersion.Modified"):
            modified = get_text(elem)
            if modified:
                break

        app_version = ""
        app_build = ""
        if modified:
            match = BUILD_VERSION_RE.search(modified)
            if match:
                app_version = match.group("version")
                app_build = match.group("build")

        return {
            "type": "Premiere Pro ExtendScript",
            "app_name": "Adobe Premiere Pro",
            "app_version": app_version,
            "app_build": app_build,
        }

    def get_project_object(self) -> ET.Element:
        project_ref = self.xml_root.find("Project")
        if project_ref is not None and project_ref.get("ObjectRef"):
            project = self.resolve_id(project_ref.get("ObjectRef"), {"Project"})
            if project is not None:
                return project

        for elem in self.xml_root.iter("Project"):
            if elem.get("ObjectID"):
                return elem
        raise RuntimeError("Could not locate Project object in PRPROJ XML.")

    def get_root_project_item(self) -> ET.Element:
        project = self.get_project_object()
        root_ref = project.find("./RootProjectItem")
        if root_ref is None:
            raise RuntimeError("Project object does not reference a RootProjectItem.")
        root_item = self.resolve_uid(root_ref.get("ObjectURef"), {"RootProjectItem"})
        if root_item is None:
            raise RuntimeError("Could not resolve RootProjectItem.")
        return root_item

    def build_root_item(self) -> dict[str, Any]:
        synthetic_root = {
            "name": self.input_path.name,
            "node_id": self.alloc_node_id(),
            "type": ROOT_ITEM_TYPE,
            "tree_path": f"\\{self.input_path.name}",
            "media_path": "",
            "is_sequence": False,
            "is_offline": False,
            "in_point": time_dict(INVALID_TICKS),
            "out_point": time_dict(INVALID_TICKS),
            "children": [],
        }

        root_item = self.get_root_project_item()
        for child_ref in sorted(
            root_item.findall("./ProjectItemContainer/Items/Item"),
            key=lambda elem: parse_int(elem.get("Index"), 0),
        ):
            child_uid = child_ref.get("ObjectURef")
            child_elem = self.resolve_uid(child_uid)
            if child_elem is None:
                continue
            synthetic_root["children"].append(
                self.build_project_tree_item(child_elem, synthetic_root["tree_path"])
            )

        return synthetic_root

    def build_project_tree_item(self, item_elem: ET.Element, parent_tree_path: str) -> dict[str, Any]:
        item_uid = item_elem.get("ObjectUID")
        metadata = self.get_project_item_metadata(item_elem)
        name = metadata["display_name"]
        tree_path = f"{parent_tree_path}\\{name}"
        full_item = {
            "name": name,
            "node_id": self.alloc_node_id(),
            "type": metadata["type"],
            "tree_path": tree_path,
            "media_path": metadata["media_path"],
            "is_sequence": metadata["is_sequence"],
            "is_offline": metadata["is_offline"],
            "in_point": time_dict(metadata["in_ticks"]),
            "out_point": time_dict(metadata["out_ticks"]),
            "children": [],
        }
        if metadata["generated_type"] is not None:
            full_item["generated_type"] = metadata["generated_type"]
        if metadata["generated_components"] is not None:
            full_item["generated_components"] = copy.deepcopy(metadata["generated_components"])
            full_item["text_content"] = clone_value(metadata["text_content"])
        elif metadata["text_content"]:
            full_item["text_content"] = clone_value(metadata["text_content"])
        if metadata["legacy_title_text"] is not None:
            full_item["legacy_title_text"] = copy.deepcopy(metadata["legacy_title_text"])
        if metadata["synthetic_spec"] is not None:
            full_item["synthetic_spec"] = copy.deepcopy(metadata["synthetic_spec"])

        if item_uid:
            self.project_item_summary_by_uid[item_uid] = copy.deepcopy(
                {key: value for key, value in full_item.items() if key != "children"}
            )
            if metadata["is_sequence"] and metadata["sequence_uid"]:
                sequence_uid = metadata["sequence_uid"]
                self.sequence_project_item_uid_by_sequence_uid[sequence_uid] = item_uid
                if sequence_uid not in self.sequence_uid_seen:
                    self.sequence_uid_seen.add(sequence_uid)
                    self.sequence_uid_order.append(sequence_uid)

        for child_ref in sorted(
            item_elem.findall("./ProjectItemContainer/Items/Item"),
            key=lambda elem: parse_int(elem.get("Index"), 0),
        ):
            child_uid = child_ref.get("ObjectURef")
            child_elem = self.resolve_uid(child_uid)
            if child_elem is None:
                continue
            full_item["children"].append(self.build_project_tree_item(child_elem, tree_path))

        return full_item

    def get_project_item_metadata(self, item_elem: ET.Element) -> dict[str, Any]:
        raw_name = get_text(item_elem, "./ProjectItem/Name", strip=False) or ""
        master_clip = self.resolve_ref(item_elem, "./MasterClip")
        sequence_uid = None
        media_path = ""
        in_ticks = INVALID_TICKS
        out_ticks = INVALID_TICKS
        item_type = BIN_ITEM_TYPE if item_elem.find("./ProjectItemContainer") is not None else CLIP_ITEM_TYPE
        is_sequence = False
        display_name = raw_name
        generated_type: str | None = None
        generated_components: list[dict[str, Any]] | None = None
        text_content: list[Any] = []
        legacy_title_text: dict[str, Any] | None = None
        synthetic_spec: dict[str, Any] | None = None

        if master_clip is not None:
            primary_clip = self.resolve_primary_clip(master_clip)
            native_adjustment_layer = is_native_adjustment_layer(primary_clip)
            sequence_uid = self.resolve_sequence_uid_from_master_clip(master_clip)
            is_sequence = sequence_uid is not None
            if is_sequence:
                in_ticks = 0
                out_ticks = self.sequence_end_ticks(sequence_uid)
                media_path = ""
                # Some templates store duplicate ClipProjectItem names for nested sequences.
                # Premiere's official API resolves the visible name from the backing master clip.
                display_name = get_text(master_clip, "./Name", strip=False) or raw_name
            else:
                media_path = self.resolve_media_path_from_master_clip(master_clip)
                in_ticks, out_ticks = self.resolve_master_clip_bounds(master_clip)
                item_type = CLIP_ITEM_TYPE
                generated_components = self.build_master_clip_graphic_components(master_clip)
                if generated_components:
                    generated_type = "graphic_generated_item"
                    text_content = self.collect_text_content_from_components(generated_components)
                elif not media_path:
                    media_elem = self.resolve_media_from_master_clip(master_clip)
                    importer_prefs_elem = media_elem.find("./ImporterPrefs") if media_elem is not None else None
                    importer_prefs_base64 = (
                        get_text(importer_prefs_elem, strip=False) if importer_prefs_elem is not None else None
                    )
                    legacy_title_text = parse_importer_prefs_title(importer_prefs_base64)
                    if legacy_title_text:
                        text_content = clone_value(legacy_title_text.get("text") or [])
                    synthetic_spec = self.build_synthetic_media_spec_from_master_clip(
                        master_clip,
                        display_name=display_name or raw_name,
                        is_adjustment_layer=native_adjustment_layer,
                    )
                    if synthetic_spec is not None:
                        if native_adjustment_layer:
                            generated_type = "adjustment_layer"
                        else:
                            generated_type = str(synthetic_spec.get("kind") or "synthetic_generated_item")

        return {
            "display_name": display_name,
            "type": item_type,
            "media_path": media_path,
            "is_sequence": is_sequence,
            "is_offline": self.is_media_path_offline(media_path) if not is_sequence else False,
            "in_ticks": in_ticks,
            "out_ticks": out_ticks,
            "sequence_uid": sequence_uid,
            "generated_type": generated_type,
            "generated_components": generated_components,
            "text_content": text_content,
            "legacy_title_text": legacy_title_text,
            "synthetic_spec": synthetic_spec,
        }

    def is_media_path_offline(self, media_path: str) -> bool:
        if not media_path:
            return False
        try:
            return not Path(media_path).exists()
        except (OSError, ValueError):
            return False

    def resolve_sequence_uid_from_master_clip(self, master_clip: ET.Element) -> str | None:
        clip_elem = self.resolve_primary_clip(master_clip)
        source_elem = self.resolve_clip_source(clip_elem)
        if source_elem is None or not source_elem.tag.endswith("SequenceSource"):
            return None
        sequence_ref = source_elem.find("./SequenceSource/Sequence")
        if sequence_ref is None:
            return None
        return sequence_ref.get("ObjectURef")

    def resolve_primary_clip(self, master_clip: ET.Element | None) -> ET.Element | None:
        if master_clip is None:
            return None

        clip_refs = sorted(
            master_clip.findall("./Clips/Clip"),
            key=lambda elem: parse_int(elem.get("Index"), 0),
        )
        preferred: ET.Element | None = None
        fallback: ET.Element | None = None

        for clip_ref in clip_refs:
            clip_elem = self.resolve_id(
                clip_ref.get("ObjectRef"),
                {
                    "VideoClip",
                    "AudioClip",
                },
            )
            if clip_elem is None:
                continue
            if fallback is None:
                fallback = clip_elem
            if clip_elem.tag == "VideoClip":
                preferred = clip_elem
                break

        return preferred if preferred is not None else fallback

    def resolve_clip_source(self, clip_elem: ET.Element | None) -> ET.Element | None:
        return self.resolve_ref(
            clip_elem,
            "./Clip/Source",
            {
                "VideoSequenceSource",
                "AudioSequenceSource",
                "VideoMediaSource",
                "AudioMediaSource",
                "MediaSource",
            },
        )

    def resolve_master_clip_bounds(self, master_clip: ET.Element) -> tuple[int, int]:
        clip_elem = self.resolve_primary_clip(master_clip)
        if clip_elem is None:
            return 0, 0

        in_ticks = parse_int(get_text(clip_elem, "./Clip/InPoint"), 0)
        out_ticks = parse_int(get_text(clip_elem, "./Clip/OutPoint"), 0)
        if out_ticks:
            return in_ticks, out_ticks

        source_elem = self.resolve_clip_source(clip_elem)
        if source_elem is None:
            return in_ticks, out_ticks
        original_duration = parse_int(get_text(source_elem, "./OriginalDuration"), 0)
        return in_ticks, original_duration

    def resolve_media_path_from_master_clip(self, master_clip: ET.Element) -> str:
        media_elem = self.resolve_media_from_master_clip(master_clip)
        if media_elem is None:
            return ""

        for tag_name in ("ActualMediaFilePath", "MediaFilePath", "FilePath"):
            candidate = get_text(media_elem, f"./{tag_name}")
            if candidate and not candidate.isdigit():
                return candidate
        return ""

    def resolve_media_from_master_clip(self, master_clip: ET.Element) -> ET.Element | None:
        clip_elem = self.resolve_primary_clip(master_clip)
        source_elem = self.resolve_clip_source(clip_elem)
        if source_elem is None:
            return None

        media_ref = source_elem.find("./MediaSource/Media")
        if media_ref is None:
            return None
        return self.resolve_uid(media_ref.get("ObjectURef"), {"Media"})

    def build_synthetic_media_spec_from_master_clip(
        self,
        master_clip: ET.Element,
        *,
        display_name: str = "",
        is_adjustment_layer: bool = False,
    ) -> dict[str, Any] | None:
        clip_elem = self.resolve_primary_clip(master_clip)
        source_elem = self.resolve_clip_source(clip_elem)
        if source_elem is None or source_elem.tag != "VideoMediaSource":
            return None

        media_elem = self.resolve_media_from_master_clip(master_clip)
        if media_elem is None:
            return None

        video_stream_elem = self.resolve_ref(media_elem, "./VideoStream", {"VideoStream"})
        if video_stream_elem is None:
            return None

        is_still = (get_text(video_stream_elem, "./IsStill") or "").lower() == "true"
        if not is_still:
            return None

        frame_rect_value = (
            get_text(video_stream_elem, "./OverriddenFrameRect")
            or get_text(video_stream_elem, "./FrameRect")
        )
        frame_size = parse_frame_rect(frame_rect_value)
        if frame_size is None:
            return None
        width, height = frame_size

        importer_prefs_elem = media_elem.find("./ImporterPrefs")
        importer_prefs_base64 = get_text(importer_prefs_elem, strip=False) if importer_prefs_elem is not None else None
        importer_hash = importer_prefs_elem.get("BinaryHash") if importer_prefs_elem is not None else None
        rgba = decode_color_from_importer_prefs(importer_prefs_base64)
        if rgba is None and importer_hash:
            rgba = self.synthetic_color_by_importer_hash.get(importer_hash)
        if rgba is None:
            return None
        if is_adjustment_layer:
            rgba = [int(rgba[0]), int(rgba[1]), int(rgba[2]), 0]

        modification_state_elem = media_elem.find("./ModificationState")
        file_path_token = (
            get_text(media_elem, "./ActualMediaFilePath")
            or get_text(media_elem, "./MediaFilePath")
            or get_text(media_elem, "./FilePath")
            or ""
        )
        if not file_path_token.isdigit():
            return None

        return {
            "kind": "color_matte",
            "width": width,
            "height": height,
            "rgba": rgba,
            "rgb_hex": "#{:02x}{:02x}{:02x}".format(rgba[0], rgba[1], rgba[2]),
            "frame_rect": frame_rect_value,
            "file_path_token": file_path_token,
            "media_uid": media_elem.get("ObjectUID"),
            "media_title": get_text(media_elem, "./Title", strip=False) or get_text(master_clip, "./Name", strip=False),
            "video_stream_object_id": video_stream_elem.get("ObjectID"),
            "importer_prefs_base64": importer_prefs_base64.strip() if importer_prefs_base64 else None,
            "importer_prefs_binary_hash": importer_hash,
            "modification_state_binary_hash": (
                modification_state_elem.get("BinaryHash") if modification_state_elem is not None else None
            ),
        }

    def build_master_clip_graphic_components(self, master_clip: ET.Element) -> list[dict[str, Any]]:
        chain_elem = self.resolve_ref(master_clip, "./VideoComponentChain", {"VideoComponentChain"})
        if chain_elem is None:
            return []

        components = self.build_components_from_chain(chain_elem, "Video")
        return [
            component
            for component in components
            if component.get("match_name") in GRAPHIC_COMPONENT_MATCH_NAMES
        ]

    def sequence_end_ticks(self, sequence_uid: str) -> int:
        if sequence_uid in self.sequence_end_ticks_cache:
            return self.sequence_end_ticks_cache[sequence_uid]

        sequence_elem = self.resolve_uid(sequence_uid, {"Sequence"})
        if sequence_elem is None:
            self.sequence_end_ticks_cache[sequence_uid] = 0
            return 0

        max_end = 0
        for group_ref in sequence_elem.findall("./TrackGroups/TrackGroup/Second"):
            group_elem = self.resolve_id(
                group_ref.get("ObjectRef"),
                {"VideoTrackGroup", "AudioTrackGroup", "DataTrackGroup"},
            )
            if group_elem is None or group_elem.tag == "DataTrackGroup":
                continue
            for track_ref in group_elem.findall("./TrackGroup/Tracks/Track"):
                track_elem = self.resolve_uid(
                    track_ref.get("ObjectURef"),
                    {"VideoClipTrack", "AudioClipTrack"},
                )
                if track_elem is None:
                    continue
                for item_ref in track_elem.findall("./ClipTrack/ClipItems/TrackItems/TrackItem"):
                    item_elem = self.resolve_id(
                        item_ref.get("ObjectRef"),
                        {"VideoClipTrackItem", "AudioClipTrackItem"},
                    )
                    end_ticks = parse_int(get_text(item_elem, "./ClipTrackItem/TrackItem/End"), 0)
                    max_end = max(max_end, end_ticks)

        self.sequence_end_ticks_cache[sequence_uid] = max_end
        return max_end

    def build_sequences(self) -> list[dict[str, Any]]:
        sequences: list[dict[str, Any]] = []
        for index, sequence_uid in enumerate(sorted(self.sequence_uid_order)):
            sequence_elem = self.resolve_uid(sequence_uid, {"Sequence"})
            if sequence_elem is None:
                continue
            project_item_uid = self.sequence_project_item_uid_by_sequence_uid.get(sequence_uid)
            project_item = self.project_item_summary_by_uid.get(project_item_uid) if project_item_uid else None

            video_tracks, audio_tracks = self.build_sequence_tracks(sequence_elem)
            sequences.append(
                {
                    "index": index,
                    "name": get_text(sequence_elem, "./Name", strip=False) or "",
                    "sequence_id": sequence_uid,
                    "frame_size": self.sequence_frame_size(sequence_elem, video_tracks),
                    "project_item": copy.deepcopy(project_item) if project_item is not None else None,
                    "markers": self.build_markers(sequence_elem),
                    "video_tracks": video_tracks,
                    "audio_tracks": audio_tracks,
                }
            )
        return sequences

    def sequence_frame_size(
        self,
        sequence_elem: ET.Element,
        video_tracks: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        width = parse_int(
            get_text(sequence_elem, "./Node/Properties/MZ.Sequence.PreviewFrameSizeWidth"),
            0,
        )
        height = parse_int(
            get_text(sequence_elem, "./Node/Properties/MZ.Sequence.PreviewFrameSizeHeight"),
            0,
        )
        content_frame_size = self.sequence_content_frame_size(video_tracks)
        if content_frame_size is not None and (
            width <= 0
            or height <= 0
            or content_frame_size["width"] > width
            or content_frame_size["height"] > height
        ):
            if width > 0 and height > 0:
                content_frame_size["preview_frame_size"] = {
                    "width": width,
                    "height": height,
                    "source": "MZ.Sequence.PreviewFrameSizeWidth/Height",
                }
            return content_frame_size
        if width <= 0 or height <= 0:
            return None
        return {
            "width": width,
            "height": height,
            "source": "MZ.Sequence.PreviewFrameSizeWidth/Height",
        }

    def sequence_content_frame_size(
        self,
        video_tracks: list[dict[str, Any]] | None,
    ) -> dict[str, Any] | None:
        width = 0
        height = 0
        for track in video_tracks or []:
            for clip in track.get("clips") or []:
                frame_size = clip.get("frame_size") or {}
                clip_width = frame_size.get("width")
                clip_height = frame_size.get("height")
                if not isinstance(clip_width, int | float) or not isinstance(clip_height, int | float):
                    continue
                width = max(width, int(clip_width))
                height = max(height, int(clip_height))
        if width <= 0 or height <= 0:
            return None
        return {
            "width": width,
            "height": height,
            "source": "VideoClipTrackItem.FrameRect",
        }

    def build_markers(self, sequence_elem: ET.Element) -> list[dict[str, Any]]:
        markers_ref = sequence_elem.find("./MarkerOwner/Markers")
        if markers_ref is None:
            return []

        markers_elem = self.resolve_id(markers_ref.get("ObjectRef"), {"Markers"})
        if markers_elem is None:
            return []

        markers: list[dict[str, Any]] = []
        marker_refs = sorted(
            markers_elem.findall("./Markers/Marker"),
            key=lambda elem: parse_int(elem.get("Index"), 0),
        )
        for marker_ref in marker_refs:
            marker_elem = self.resolve_id(marker_ref.find("./Second").get("ObjectRef"), {"Marker"})
            if marker_elem is None:
                continue
            marker_data = self.parse_dva_marker(marker_elem)
            if marker_data is None:
                continue
            markers.append(marker_data)

        return markers

    def parse_dva_marker(self, marker_elem: ET.Element) -> dict[str, Any] | None:
        dva_marker_text = get_text(marker_elem, "./DVAMarker", strip=False)
        if not dva_marker_text:
            return None

        try:
            marker_payload = json.loads(dva_marker_text).get("DVAMarker", {})
        except json.JSONDecodeError:
            return None

        start_ticks = parse_int(
            str((marker_payload.get("mStartTime") or {}).get("ticks")),
            0,
        )
        end_ticks = parse_int(
            str((marker_payload.get("mEndTime") or {}).get("ticks")),
            start_ticks,
        )
        end_time = time_dict(end_ticks)

        return {
            "name": marker_payload.get("mName", "") or "",
            "comments": marker_payload.get("mComment", "") or "",
            "type": marker_payload.get("mType", "") or "",
            "start": time_dict(start_ticks),
            "end": end_time,
            # Match current official exporter behavior exactly, including its duration=end quirk.
            "duration": end_time,
        }

    def build_sequence_tracks(self, sequence_elem: ET.Element) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        video_tracks: list[dict[str, Any]] = []
        audio_tracks: list[dict[str, Any]] = []

        for group_ref in sorted(
            sequence_elem.findall("./TrackGroups/TrackGroup"),
            key=lambda elem: parse_int(elem.get("Index"), 0),
        ):
            group_elem = self.resolve_id(
                get_text(group_ref, "./Second/@ObjectRef") if False else group_ref.find("./Second").get("ObjectRef"),
                {"VideoTrackGroup", "AudioTrackGroup", "DataTrackGroup"},
            )
            if group_elem is None or group_elem.tag == "DataTrackGroup":
                continue

            track_refs = sorted(
                group_elem.findall("./TrackGroup/Tracks/Track"),
                key=lambda elem: parse_int(elem.get("Index"), 0),
            )
            if group_elem.tag == "VideoTrackGroup":
                for track_ref in track_refs:
                    track_elem = self.resolve_uid(track_ref.get("ObjectURef"), {"VideoClipTrack"})
                    if track_elem is not None:
                        video_tracks.append(self.build_track(track_elem, "Video"))
            elif group_elem.tag == "AudioTrackGroup":
                for track_ref in track_refs:
                    track_elem = self.resolve_uid(track_ref.get("ObjectURef"), {"AudioClipTrack"})
                    if track_elem is not None:
                        audio_tracks.append(self.build_track(track_elem, "Audio"))

        return video_tracks, audio_tracks

    def build_track(self, track_elem: ET.Element, media_type: str) -> dict[str, Any]:
        index = parse_int(get_text(track_elem, "./ClipTrack/Track/Index"), 0)
        track_id = parse_int(get_text(track_elem, "./ClipTrack/Track/ID"), 0)
        label = VIDEO_LABEL if media_type == "Video" else AUDIO_LABEL

        clips = []
        transitions = []
        for item_ref in sorted(
            track_elem.findall("./ClipTrack/ClipItems/TrackItems/TrackItem"),
            key=lambda elem: parse_int(elem.get("Index"), 0),
        ):
            item_elem = self.resolve_id(
                item_ref.get("ObjectRef"),
                {"VideoClipTrackItem", "AudioClipTrackItem"},
            )
            if item_elem is None:
                continue
            clips.append(
                self.build_clip(
                    item_elem,
                    index=parse_int(item_ref.get("Index"), 0),
                    media_type=media_type,
                )
            )

        for item_ref in sorted(
            track_elem.findall("./ClipTrack/TransitionItems/TrackItems/TrackItem"),
            key=lambda elem: parse_int(elem.get("Index"), 0),
        ):
            item_elem = self.resolve_id(
                item_ref.get("ObjectRef"),
                {"VideoTransitionTrackItem", "AudioTransitionTrackItem"},
            )
            if item_elem is None:
                continue
            transitions.append(
                self.build_transition(
                    item_elem,
                    index=parse_int(item_ref.get("Index"), 0),
                    media_type=media_type,
                )
            )

        return {
            "index": index,
            "id": track_id,
            "name": f"{label} {index + 1}",
            "media_type": media_type,
            "clips": clips,
            "transitions": transitions,
        }

    def build_clip(self, item_elem: ET.Element, *, index: int, media_type: str) -> dict[str, Any]:
        subclip = self.resolve_ref(item_elem, "./ClipTrackItem/SubClip", {"SubClip"})
        clip_elem = self.resolve_ref(subclip, "./Clip", {"VideoClip", "AudioClip"})
        master_clip = self.resolve_ref(subclip, "./MasterClip", {"MasterClip"})
        source_elem = self.resolve_clip_source(clip_elem)

        start_ticks = parse_int(get_text(item_elem, "./ClipTrackItem/TrackItem/Start"), 0)
        end_ticks = parse_int(get_text(item_elem, "./ClipTrackItem/TrackItem/End"), 0)
        in_ticks = parse_int(get_text(clip_elem, "./Clip/InPoint"), 0)
        out_ticks = parse_int(get_text(clip_elem, "./Clip/OutPoint"), 0)
        # Reverse playback sits on the same Clip element as InPoint/OutPoint and is
        # expressed only by this flag: a reversed clip keeps its in/out in forward
        # order, so reversal cannot be inferred from them.
        play_backwards = bool(parse_bool_text(get_text(clip_elem, "./Clip/PlayBackwards")))

        project_item = None
        sequence_uid = None
        if source_elem is not None and source_elem.tag.endswith("SequenceSource"):
            sequence_ref = source_elem.find("./SequenceSource/Sequence")
            if sequence_ref is not None:
                sequence_uid = sequence_ref.get("ObjectURef")

        if sequence_uid:
            project_item_uid = self.sequence_project_item_uid_by_sequence_uid.get(sequence_uid)
            if project_item_uid:
                summary = self.project_item_summary_by_uid.get(project_item_uid)
                if summary is not None:
                    project_item = copy.deepcopy(summary)
        elif master_clip is not None:
            project_item_uid = self.project_item_uid_by_masterclip_uid.get(master_clip.get("ObjectUID", ""))
            if project_item_uid:
                summary = self.project_item_summary_by_uid.get(project_item_uid)
                if summary is not None:
                    project_item = copy.deepcopy(summary)

        components = self.build_clip_components(item_elem, media_type)
        text_content = self.collect_text_content_from_components(components)
        clip_frame_size = parse_frame_rect(get_text(item_elem, "./FrameRect"))

        clip: dict[str, Any] = {
            "index": index,
            "kind": "clip",
            "name": get_text(subclip, "./Name", strip=False) or "",
            "node_id": self.alloc_node_id(),
            "match_name": "",
            "media_type": media_type,
            "type": CLIP_ITEM_TYPE,
            "disabled": False,
            "play_backwards": play_backwards,
            "start": time_dict(start_ticks),
            "end": time_dict(end_ticks),
            "in_point": time_dict(in_ticks),
            "out_point": time_dict(out_ticks),
            "duration": time_dict(end_ticks - start_ticks),
            "project_item": project_item,
            "text_content": text_content,
            "components": components,
        }
        if media_type == "Video":
            clip["is_adjustment_layer"] = is_native_adjustment_layer(clip_elem)
        if clip_frame_size is not None:
            clip["frame_size"] = {
                "width": clip_frame_size[0],
                "height": clip_frame_size[1],
                "source": "VideoClipTrackItem.FrameRect",
            }
        return clip

    def build_clip_components(self, item_elem: ET.Element, media_type: str) -> list[dict[str, Any]]:
        chain_elem = None
        for candidate in item_elem.findall(".//Components"):
            if "ObjectRef" not in candidate.attrib:
                continue
            resolved = self.resolve_id(
                candidate.get("ObjectRef"),
                {"VideoComponentChain", "AudioComponentChain"},
            )
            if resolved is not None:
                chain_elem = resolved
                break

        if chain_elem is None:
            return []

        return self.build_components_from_chain(chain_elem, media_type)

    def build_components_from_chain(self, chain_elem: ET.Element, media_type: str) -> list[dict[str, Any]]:
        if chain_elem is None:
            return []

        explicit_components: list[dict[str, Any]] = []
        for component_ref in sorted(
            chain_elem.findall("./ComponentChain/Components/Component"),
            key=lambda elem: parse_int(elem.get("Index"), 0),
        ):
            component_elem = self.resolve_id(component_ref.get("ObjectRef"))
            if component_elem is None:
                continue
            explicit_components.append(self.build_explicit_component(component_elem))

        if media_type != "Video":
            for index, component in enumerate(explicit_components):
                component["index"] = index
            return [
                self.normalize_component_for_output(component, is_transition=False)
                for component in explicit_components
            ]

        default_motion = get_text(chain_elem, "./DefaultMotion") == "true"
        default_opacity = get_text(chain_elem, "./DefaultOpacity") == "true"
        is_graphic = any(
            component["match_name"] in {"AE.ADBE Text", "AE.ADBE Shape"}
            for component in explicit_components
        )

        explicit_opacity = None
        explicit_motion = None
        explicit_graphic_group = None
        remaining_components: list[dict[str, Any]] = []
        for component in explicit_components:
            match_name = component["match_name"]
            if match_name == "AE.ADBE Opacity" and explicit_opacity is None:
                explicit_opacity = component
            elif match_name == "AE.ADBE Motion" and explicit_motion is None:
                explicit_motion = component
            elif match_name == "AE.ADBE Graphic Group" and explicit_graphic_group is None:
                explicit_graphic_group = component
            else:
                remaining_components.append(component)

        ordered_components: list[dict[str, Any]] = []
        if explicit_opacity is not None:
            ordered_components.append(explicit_opacity)
        elif default_opacity:
            ordered_components.append(
                self.build_synthetic_component(
                    "\u4e0d\u900f\u660e\u5ea6",
                    "AE.ADBE Opacity",
                    DEFAULT_OPACITY_PROPERTIES,
                )
            )

        if explicit_motion is not None:
            ordered_components.append(explicit_motion)
        elif default_motion:
            ordered_components.append(
                self.build_synthetic_component(
                    "\u8fd0\u52a8",
                    "AE.ADBE Motion",
                    DEFAULT_MOTION_PROPERTIES,
                )
            )

        if explicit_graphic_group is not None:
            ordered_components.append(explicit_graphic_group)
        elif is_graphic and default_motion:
            ordered_components.append(
                self.build_synthetic_component(
                    "\u77e2\u91cf\u8fd0\u52a8",
                    "AE.ADBE Graphic Group",
                    DEFAULT_VECTOR_MOTION_PROPERTIES,
                )
            )

        ordered_components.extend(remaining_components)

        for index, component in enumerate(ordered_components):
            component["index"] = index
        return [
            self.normalize_component_for_output(component, is_transition=False)
            for component in ordered_components
        ]

    def build_transition(self, item_elem: ET.Element, *, index: int, media_type: str) -> dict[str, Any]:
        start_ticks = parse_int(get_text(item_elem, "./TransitionTrackItem/TrackItem/Start"), 0)
        end_ticks = parse_int(get_text(item_elem, "./TransitionTrackItem/TrackItem/End"), 0)
        alignment_text = get_text(item_elem, "./TransitionTrackItem/Alignment", strip=False)
        has_incoming_text = get_text(item_elem, "./TransitionTrackItem/HasIncomingClip", strip=False)
        has_outgoing_text = get_text(item_elem, "./TransitionTrackItem/HasOutgoingClip", strip=False)
        components = self.build_transition_components(item_elem)

        transition_info = {
            "alignment": parse_scalar_value(alignment_text) if alignment_text else None,
            "has_incoming_clip": parse_scalar_value(has_incoming_text) if has_incoming_text else None,
            "has_outgoing_clip": parse_scalar_value(has_outgoing_text) if has_outgoing_text else None,
            "reported_component_count": len(components),
        }
        if not components:
            transition_info["component_access"] = "no_filter_component_in_prproj"

        return {
            "index": index,
            "kind": "transition",
            "name": get_text(item_elem, "./TransitionTrackItem/DisplayName", strip=False) or "",
            "node_id": self.alloc_node_id(),
            "match_name": get_text(item_elem, "./TransitionTrackItem/MatchName", strip=False) or "",
            "media_type": media_type,
            "type": TRANSITION_ITEM_TYPE,
            "disabled": False,
            "is_selected": False,
            "speed": 0,
            "start": time_dict(start_ticks),
            "end": time_dict(end_ticks),
            "in_point": None,
            "out_point": None,
            "duration": time_dict(end_ticks - start_ticks),
            "source_type": "media",
            "project_item": None,
            "text_content": [],
            "components": components,
            "transition_info": transition_info,
        }

    def build_transition_components(self, item_elem: ET.Element) -> list[dict[str, Any]]:
        components: list[dict[str, Any]] = []
        for path, expected_tags in (
            ("./VideoFilterComponent", {"VideoFilterComponent"}),
            ("./AudioFilterComponent", {"AudioFilterComponent"}),
        ):
            for component_ref in item_elem.findall(path):
                component_elem = self.resolve_id(component_ref.get("ObjectRef"), expected_tags)
                if component_elem is None:
                    continue
                component = self.normalize_component_for_output(
                    self.build_explicit_component(component_elem),
                    is_transition=True,
                )
                component["index"] = len(components)
                components.append(component)

        return components

    def build_synthetic_component(
        self,
        display_name: str,
        match_name: str,
        properties: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        return {
            "index": 0,
            "display_name": display_name,
            "match_name": match_name,
            "properties": [
                {
                    "index": index,
                    "display_name": prop_name,
                    "value": clone_value(value),
                }
                for index, (prop_name, value) in enumerate(properties)
            ],
        }

    def build_explicit_component(self, component_elem: ET.Element, *, depth: int = 0) -> dict[str, Any]:
        display_name = get_text(component_elem, "./Component/DisplayName", strip=False) or ""
        match_name = get_text(component_elem, "./MatchName", strip=False) or ""
        properties = []

        for param_ref in sorted(
            component_elem.findall("./Component/Params/Param"),
            key=lambda elem: parse_int(elem.get("Index"), 0),
        ):
            param_elem = self.resolve_id(
                param_ref.get("ObjectRef"),
                {
                    "VideoComponentParam",
                    "PointComponentParam",
                    "ArbVideoComponentParam",
                    "AudioComponentParam",
                },
            )
            if param_elem is None:
                continue
            properties.append(
                self.build_property(
                    param_elem,
                    index=parse_int(param_ref.get("Index"), 0),
                    component_match_name=match_name,
                )
            )

        component = {
            "index": 0,
            "display_name": display_name,
            "match_name": match_name,
            "properties": properties,
        }

        if depth < 2:
            subcomponents: list[dict[str, Any]] = []
            for subcomponent_ref in sorted(
                component_elem.findall("./SubComponents/SubComponent"),
                key=lambda elem: parse_int(elem.get("Index"), 0),
            ):
                component_ref = subcomponent_ref.get("ObjectRef")
                if not component_ref:
                    continue
                subcomponent_elem = self.resolve_id(component_ref, {"VideoFilterComponent", "AudioFilterComponent"})
                if subcomponent_elem is None:
                    continue
                subcomponents.append(self.build_explicit_component(subcomponent_elem, depth=depth + 1))
            if subcomponents:
                component["subcomponents"] = subcomponents

        return component

    def normalize_component_for_output(
        self,
        component: dict[str, Any],
        *,
        is_transition: bool,
    ) -> dict[str, Any]:
        if isinstance(component.get("subcomponents"), list):
            component["subcomponents"] = [
                self.normalize_component_for_output(subcomponent, is_transition=is_transition)
                for subcomponent in component["subcomponents"]
            ]
        if component.get("match_name") == "AE.ADBE Text":
            return self.normalize_text_component(component)
        if component.get("match_name") in {"AE.ADBE AEMask", "AE.ADBE AEMask2"}:
            return self.normalize_mask_component(component)
        if is_transition:
            return self.normalize_transition_component(component)
        return self.normalize_generic_component(component)

    def normalize_generic_component(self, component: dict[str, Any]) -> dict[str, Any]:
        visible_properties: list[dict[str, Any]] = []
        internal_properties = [
            prop
            for prop in (component.get("internal_properties") or [])
            if not is_blank_display_name(prop.get("display_name"))
        ]

        for prop in component.get("properties") or []:
            if is_blank_display_name(prop.get("display_name")):
                continue
            visible_properties.append(prop)

        component["properties"] = visible_properties
        if internal_properties:
            component["internal_properties"] = internal_properties
        elif "internal_properties" in component:
            component.pop("internal_properties", None)
        return component

    def normalize_text_component(self, component: dict[str, Any]) -> dict[str, Any]:
        raw_properties = component.get("properties") or []
        visible_properties: list[dict[str, Any]] = []
        transform_properties: list[dict[str, Any]] = []
        internal_properties: list[dict[str, Any]] = []

        for prop in raw_properties:
            name = prop.get("display_name") or ""
            stripped = name.strip()

            if name in SOURCE_TEXT_NAMES:
                text = extract_text_value(prop.get("value"))
                if text is not None:
                    prop["text"] = text
                visible_properties.append(prop)
                continue

            if name in TEXT_COMPONENT_TRANSFORM_PROPERTY_NAMES:
                transform_properties.append(prop)
                continue

            if not stripped:
                continue

            internal_properties.append(prop)

        if transform_properties:
            visible_properties.append(
                {
                    "index": 1,
                    "display_name": "\u53d8\u6362",
                    "kind": "group",
                    "properties": transform_properties,
                }
            )

        component["properties"] = visible_properties
        if internal_properties:
            component["internal_properties"] = internal_properties
        return component

    def normalize_transition_component(self, component: dict[str, Any]) -> dict[str, Any]:
        component["properties"] = [
            prop
            for prop in (component.get("properties") or [])
            if (prop.get("display_name") or "").strip()
        ]
        if "internal_properties" in component:
            component.pop("internal_properties", None)
        return component

    def normalize_mask_component(self, component: dict[str, Any]) -> dict[str, Any]:
        visible_properties: list[dict[str, Any]] = []
        transform_properties: list[dict[str, Any]] = []
        internal_properties: list[dict[str, Any]] = []

        for prop in component.get("properties") or []:
            name = prop.get("display_name") or ""
            stripped = name.strip()

            if name in {"\u8def\u5f84", "\u8ddf\u8e2a\u5668", "\u8ddf\u8e2a\u5668 ID"}:
                visible_properties.append(prop)
                continue

            if name in MASK_COMPONENT_TRANSFORM_PROPERTY_NAMES:
                transform_properties.append(prop)
                continue

            if not stripped:
                continue

            if name == "\u53d8\u6362":
                internal_properties.append(prop)
                continue

            internal_properties.append(prop)

        if transform_properties:
            visible_properties.append(
                {
                    "index": len(visible_properties),
                    "display_name": "\u53d8\u6362",
                    "kind": "group",
                    "properties": transform_properties,
                }
            )

        component["properties"] = visible_properties
        if internal_properties:
            component["internal_properties"] = internal_properties
        return component

    def collect_text_content_from_components(self, components: list[dict[str, Any]]) -> list[Any]:
        values: list[Any] = []
        for component in components:
            if component.get("match_name") != "AE.ADBE Text":
                continue
            for prop in iter_component_properties(component.get("properties")):
                if prop.get("display_name") not in SOURCE_TEXT_NAMES:
                    continue
                text = extract_text_value(prop.get("value"))
                if text is not None:
                    values.append(text)
        return values

    def build_property(self, param_elem: ET.Element, *, index: int, component_match_name: str) -> dict[str, Any]:
        raw_name_elem = param_elem.find("./Name")
        raw_name = raw_name_elem.text if raw_name_elem is not None else None
        parameter_id = parse_int(get_text(param_elem, "./ParameterID"), index + 1)
        parameter_control_type = parse_int(get_text(param_elem, "./ParameterControlType"), 0)
        display_name = DISPLAY_NAME_OVERRIDES.get((component_match_name, parameter_id))
        if display_name is None and component_match_name == "AE.ADBE AEMask2":
            display_name = DISPLAY_NAME_OVERRIDES.get(("AE.ADBE AEMask", parameter_id))
        if display_name is None:
            display_name = "" if raw_name is None else raw_name

        value = self.get_property_value(param_elem, component_match_name=component_match_name)
        keyframes = self.get_property_keyframes(param_elem)
        unavailable_reason = self.get_property_unavailable_reason(param_elem)
        if is_color_property_name(display_name):
            value = encode_color_value_as_hex(value) or value
            for keyframe in keyframes:
                keyframe["value"] = encode_color_value_as_hex(keyframe.get("value")) or keyframe.get("value")

        prop = {
            "index": index,
            "display_name": display_name,
            "value": value,
        }
        if keyframes:
            prop["keyframes"] = keyframes
        if parameter_control_type:
            prop["parameter_control_type"] = parameter_control_type
        if unavailable_reason:
            prop["value_status"] = unavailable_reason
        return prop

    def get_property_value(self, param_elem: ET.Element, *, component_match_name: str | None = None) -> Any:
        if param_elem.tag == "ArbVideoComponentParam":
            if param_elem.find("./StartKeyframeValue") is None and param_elem.find("./Keyframes") is None:
                return None
            start_keyframe_value_elem = param_elem.find("./StartKeyframeValue")
            start_keyframe_value = (
                get_text(start_keyframe_value_elem, strip=False)
                if start_keyframe_value_elem is not None
                else None
            )
            # Premiere deduplicates text and mask paths: a reference-only node
            # is not empty content. Keep unrelated ARB properties and inline
            # values unchanged; never choose between conflicting payloads.
            shared_text = (component_match_name == "AE.ADBE Text"
                           and get_text(param_elem, "./Name") in SOURCE_TEXT_NAMES)
            shared_mask = (component_match_name in {"AE.ADBE AEMask", "AE.ADBE AEMask2"}
                           and get_text(param_elem, "./Name") in {"Mask Path", "Path", "路径", "蒙版路径"})
            if ((shared_text or shared_mask)
                    and start_keyframe_value_elem is not None
                    and not (start_keyframe_value or "").strip()
                    and start_keyframe_value_elem.get("Encoding") == "base64"):
                binary_hash = start_keyframe_value_elem.get("BinaryHash")
                candidates = self.binary_payloads_by_hash.get(binary_hash or "", set())
                if len(candidates) > 1:
                    kind = "text" if shared_text else "mask"
                    raise ValueError(f"Conflicting shared {kind} payloads for BinaryHash {binary_hash}")
                if candidates:
                    start_keyframe_value = next(iter(candidates))
            return decode_arb_value(start_keyframe_value, xml_elem=start_keyframe_value_elem)

        start_keyframe = get_text(param_elem, "./StartKeyframe", strip=False)
        if not start_keyframe or "," not in start_keyframe:
            return ""
        _, remainder = start_keyframe.split(",", 1)
        value_token = remainder.split(",", 1)[0]
        return parse_param_value_token(param_elem.tag, value_token)

    def get_property_unavailable_reason(self, param_elem: ET.Element) -> str | None:
        if param_elem.tag != "ArbVideoComponentParam":
            return None
        if param_elem.find("./StartKeyframeValue") is None and param_elem.find("./Keyframes") is None:
            return "not_serialized_in_prproj"
        return None

    def get_property_keyframes(self, param_elem: ET.Element) -> list[dict[str, Any]]:
        keyframes_text = get_text(param_elem, "./Keyframes", strip=False)
        if not keyframes_text:
            return []

        keyframes: list[dict[str, Any]] = []
        for chunk in keyframes_text.split(";"):
            if not chunk or "," not in chunk:
                continue
            tokens = chunk.split(",")
            if len(tokens) < 2:
                continue
            tick_text = tokens[0]
            value_token = tokens[1]
            ticks = parse_int(tick_text, 0)
            if param_elem.tag == "ArbVideoComponentParam":
                value = decode_arb_value(value_token)
            else:
                value = parse_param_value_token(param_elem.tag, value_token)
            keyframe = {
                "time": time_dict(ticks),
                "value": value,
            }
            if len(tokens) >= 8:
                curve = {
                    "interpolation": parse_keyframe_curve_token(tokens[2]),
                    "spatial_interpolation": parse_keyframe_curve_token(tokens[3]),
                    "in_velocity": parse_keyframe_curve_token(tokens[4]),
                    "in_influence": parse_keyframe_curve_token(tokens[5]),
                    "out_velocity": parse_keyframe_curve_token(tokens[6]),
                    "out_influence": parse_keyframe_curve_token(tokens[7]),
                }
                keyframe["curve"] = {
                    key: value
                    for key, value in curve.items()
                    if value is not None
                }
            keyframes.append(keyframe)
        return keyframes


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise SystemExit(f"Input file does not exist: {input_path}")

    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else input_path.with_suffix(".json")
    )

    xml_bytes = read_project_xml(input_path)
    exported_at = args.exported_at or format_exported_at(datetime.now(timezone.utc))
    payload = PrprojParser(input_path, xml_bytes).build_payload(exported_at)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Wrote JSON to {output_path}")
    print(
        "Summary:"
        f" sequences={len(payload['project']['sequences'])},"
        f" root_children={len(payload['project']['root_item']['children'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

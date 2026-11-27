#!/usr/bin/env python3
"""Render an exported Premiere Pro state JSON with FFmpeg.

The implementation intentionally targets a deterministic, inspectable subset:

* video, still-image, generated-text, and nested-sequence clips
* Motion position/scale/scale-width/rotation/anchor/crop
* opacity, common blend modes, and keyframes
* Tint black/white color remapping and amount keyframes
* Gradient Ramp linear/radial color mapping and blend keyframes
* Block Dissolve using a deterministic block-alpha matte
* sequence-context Adjustment Layers over the already-composited lower tracks
* Transform/Geometry, Crop, blur, Offset, Linear Wipe, color correction,
  Drop Shadow, Set Matte, and legacy Track Matte Key
* multi-track audio mixing

Every approximation or unsupported enabled component is emitted to manifest.json.
The generated filter graphs are also retained beside the manifest for debugging.
"""

from __future__ import annotations

from keyframe_interpolation import interpolation_code
from renderer_font_resolver import FontResolver
from renderer_legacy_effects import normalize_legacy_effects
from renderer_generated_alpha import recover_generated_alpha
from renderer_source_assets import restore_missing_source_sequences
import v2_geometry_execution as v2_geometry

import argparse
import base64
import copy
import binascii
import gzip
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import zlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


def track_is_muted(track: dict[str, Any]) -> bool:
    value = track.get("is_muted", track.get("IsMuted", False))
    return value is True or str(value).lower() in {"true", "1"}


def source_sequence(sequence: dict[str, Any], uids: dict[str, Any]):
    """Use an authoritative ID, or a unique name only if export omitted the ID.

    Flattened evaluation states omit sequence_id. An explicitly supplied source
    project can still supply immutable export metadata when its name is unique.
    Never replace a retained-but-unresolved ID or guess between duplicate names.
    """
    identity = sequence.get("sequence_id")
    if identity:
        return uids.get(str(identity))
    matches = [item for item in uids.values()
               if item.tag == "Sequence" and item.findtext("Name") == sequence.get("name")]
    return matches[0] if len(matches) == 1 else None


def restore_track_mutes(sequences: list[dict[str, Any]], path: Path) -> int:
    raw = path.read_bytes()
    root = ET.fromstring(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    ids = {e.get("ObjectID"): e for e in root if e.get("ObjectID")}
    uids = {e.get("ObjectUID"): e for e in root if e.get("ObjectUID")}
    count = 0
    for sequence in sequences:
        source = source_sequence(sequence, uids)
        if source is None or source.tag != "Sequence":
            continue
        for ref in source.findall("./TrackGroups/TrackGroup/Second"):
            group = ids.get(ref.get("ObjectRef"))
            if group is None or group.tag not in {"VideoTrackGroup", "AudioTrackGroup"}:
                continue
            key = "video_tracks" if group.tag == "VideoTrackGroup" else "audio_tracks"
            tracks = {int(t.get("index", i)): t for i, t in enumerate(sequence.get(key) or [])}
            for tr in group.findall("./TrackGroup/Tracks/Track"):
                track = tracks.get(int(tr.get("Index", "-1")))
                original = uids.get(tr.get("ObjectURef"))
                if track is None or original is None or "is_muted" in track or "IsMuted" in track:
                    continue
                value = original.findtext("./ClipTrack/Track/IsMuted")
                if value is not None:
                    track["is_muted"] = value.strip().lower() == "true"
                    count += 1
    return count


def restore_sequence_pixel_aspects(
    sequences: list[dict[str, Any]], path: Path
) -> int:
    raw = path.read_bytes()
    root = ET.fromstring(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    ids = {e.get("ObjectID"): e for e in root if e.get("ObjectID")}
    uids = {e.get("ObjectUID"): e for e in root if e.get("ObjectUID")}
    count = 0
    for sequence in sequences:
        if sequence.get("pixel_aspect_ratio") is not None:
            continue
        source = source_sequence(sequence, uids)
        if source is None or source.tag != "Sequence":
            continue
        for ref in source.findall("./TrackGroups/TrackGroup/Second"):
            group = ids.get(ref.get("ObjectRef"))
            if group is None or group.tag != "VideoTrackGroup":
                continue
            raw_ratio = group.findtext("PixelAspectRatio")
            ratio = ffprobe_ratio(str(raw_ratio or "").replace(",", ":"), 0.0)
            if ratio > 0:
                sequence["pixel_aspect_ratio"] = ratio
                count += 1
                break
    return count


def restore_adjustment_layer_flags(sequences: list[dict[str, Any]], path: Path) -> int:
    """Restore clip-local PR flags in memory; never infer from a color/effect pair.

    Match source sequence, track, name and timeline bounds, plus media UID when
    the exporter retained one.  Do not use just the shared media UID: the same
    matte can have different clip flags.  Older preflight exports may retain a
    media path but omit ``synthetic_spec.media_uid``; an otherwise unique
    sequence/track/name/bounds match is still clip-local and safe to restore.
    """
    raw = path.read_bytes()
    root = ET.fromstring(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    ids = {e.get("ObjectID"): e for e in root if e.get("ObjectID")}
    uids = {e.get("ObjectUID"): e for e in root if e.get("ObjectUID")}
    count = 0
    for sequence in sequences:
        source = source_sequence(sequence, uids)
        if source is None or source.tag != "Sequence":
            continue
        for group_ref in source.findall("./TrackGroups/TrackGroup/Second"):
            group = ids.get(group_ref.get("ObjectRef"))
            if group is None or group.tag != "VideoTrackGroup":
                continue
            tracks = {int(t.get("index", i)): t for i, t in enumerate(sequence.get("video_tracks") or [])}
            for track_ref in group.findall("./TrackGroup/Tracks/Track"):
                track = tracks.get(int(track_ref.get("Index", "-1")))
                original = uids.get(track_ref.get("ObjectURef"))
                if track is None or original is None:
                    continue
                records = []
                for ref in original.findall("./ClipTrack/ClipItems/TrackItems/TrackItem"):
                    item = ids.get(ref.get("ObjectRef"))
                    if item is None or item.tag != "VideoClipTrackItem":
                        continue
                    subref = item.find("./ClipTrackItem/SubClip")
                    sub = ids.get(subref.get("ObjectRef")) if subref is not None else None
                    clipref = sub.find("Clip") if sub is not None else None
                    native = ids.get(clipref.get("ObjectRef")) if clipref is not None else None
                    if native is None or native.tag != "VideoClip":
                        continue
                    sourceref = native.find("./Clip/Source")
                    media_source = ids.get(sourceref.get("ObjectRef")) if sourceref is not None else None
                    mediaref = media_source.find("./MediaSource/Media") if media_source is not None else None
                    uid = mediaref.get("ObjectURef") if mediaref is not None else None
                    if not uid:
                        continue
                    start = item.findtext("./ClipTrackItem/TrackItem/Start")
                    end = item.findtext("./ClipTrackItem/TrackItem/End")
                    if start is None or end is None:
                        continue
                    records.append((uid, sub.findtext("Name"), int(start) / 254016000000,
                                    int(end) / 254016000000,
                                    native.findtext("AdjustmentLayer", "false").strip().lower() == "true"))
                for clip in track.get("clips") or []:
                    pi = clip.get("project_item") or {}
                    uid = (pi.get("synthetic_spec") or {}).get("media_uid")
                    matches = [
                        record
                        for record in records
                        if (not uid or record[0] == uid)
                        and record[1] == clip.get("name")
                        and math.isclose(
                            record[2], seconds(clip.get("start")), abs_tol=1e-6
                        )
                        and math.isclose(
                            record[3], seconds(clip.get("end")), abs_tol=1e-6
                        )
                    ]
                    if len(matches) == 1:
                        clip["_renderer_pr_adjustment_layer"] = matches[0][4]
                        count += 1
    return count


def restore_adjustment_flags_on_reassigned_tracks(sequences, path):
    """Reconstructed tracks may differ; retain clip-local identity constraints.

    Probe original track positions using private copies. If identity is absent
    or possible matching originals disagree about the flag, do not restore it.
    Parent placement and effects never come from the source project.
    """
    raw = path.read_bytes()
    root = ET.fromstring(gzip.decompress(raw) if raw[:2] == b'\x1f\x8b' else raw)
    ids = {e.get('ObjectID'):e for e in root if e.get('ObjectID')}
    uids = {e.get('ObjectUID'):e for e in root if e.get('ObjectUID')}
    count = 0
    for sequence in sequences:
        original = source_sequence(sequence,uids)
        if original is None: continue
        indexes = set()
        for ref in original.findall('./TrackGroups/TrackGroup/Second'):
            group = ids.get(ref.get('ObjectRef'))
            if group is not None and group.tag == 'VideoTrackGroup':
                indexes.update(int(t.get('Index')) for t in group.findall('./TrackGroup/Tracks/Track'))
        for track in sequence.get('video_tracks') or []:
            for clip in track.get('clips') or []:
                if isinstance(clip.get('is_adjustment_layer'),bool) or isinstance(clip.get('_renderer_pr_adjustment_layer'),bool):
                    continue
                flags=set()
                for index in indexes:
                    probe_clip=copy.deepcopy(clip)
                    probe=dict(sequence,video_tracks=[{'index':index,'clips':[probe_clip]}])
                    restore_adjustment_layer_flags([probe],path)
                    flag=probe_clip.get('_renderer_pr_adjustment_layer')
                    if isinstance(flag,bool): flags.add(flag)
                if len(flags)==1:
                    clip['_renderer_pr_adjustment_layer']=flags.pop()
                    count+=1
    return count


SUPPORTED_COMPONENTS = {
    "AE.ADBE Posterize Time",
    "AE.ADBE Motion",
    "AE.ADBE Opacity",
    "AE.ADBE Legacy Key Track Matte",
    "AE.ADBE Graphic Group",
    "AE.ADBE Text",
    "AE.ADBE Tint",
    "AE.ADBE Ramp",
    "AE.ADBE AECrop",
    "AE.ADBE Block Dissolve",
    "AE.ADBE Geometry2",
    "AE.ADBE Geometry",
    "AE.ADBE Drop Shadow",
    "AE.ADBE Set Matte2",
    "AE.ADBE Fast Blur",
    "AE.ADBE Gaussian Blur 2",
    "AE.ADBE Motion Blur",
    "AE.ADBE Offset",
    "AE.ADBE Linear Wipe",
    "AE.ADBE Venetian Blinds",
    "AE.ADBE Invert",
    "AE.ADBE Noise",
    "AE.ADBE Noise2",
    "AE.ADBE Basic 3D",
    "AE.ADBE Bevel Alpha",
    "AE.ADBE Ultra Key",
    "AE.ADBE Turbulent Displace",
    "PR.ADBE Color Balance",
    "PR.ADBE Color Replace",
    "PR.ADBE Levels",
    "AE.ADBE Brightness & Contrast 2",
    "AE.ADBE Horizontal Flip",
    "AE.ADBE Vertical Flip",
    "AE.ADBE Alpha Adjust",
    "AE.ADBE Mirror",
    "AE.ADBE Replicate",
    "PR.ADBE Replicate",
    "AE.ADBE Wave Warp",
    "AE.ADBE Corner Pin",
    "PR.ADBE Lens Distortion",
    "AE.ADBE ProcAmp",
    "AE.ADBE RGB Curves",
    "AE.ADBE Lumetri",
    "AE.ADBE Roughen Edges",
    "AE.ADBE Echo",
}

# Premiere Opacity blend-mode control values (property index 1) mapped to
# FFmpeg's blend names, plus the nonseparable hue_rgb adapter. Other modes
# without an adapter fall back to normal compositing with a warning.
PREMIERE_BLEND_MODES = {
    16: ('luminosity','luminosity_rgb','calibrated'),
    10: ("hue", "hue_rgb", "calibrated"),
    18: ("normal", None, "exact"),
    3: ("darken", "darken", "calibrated"),
    17: ("multiply", "multiply", "calibrated"),
    1: ("color_burn", "burn", "calibrated"),
    13: ("linear_burn", "subtract", "approximate"),
    4: ("darker_color", "darken", "approximate"),
    11: ("lighten", "lighten", "calibrated"),
    22: ("screen", "screen", "calibrated"),
    2: ("color_dodge", "dodge", "calibrated"),
    14: ("linear_dodge_add", "addition", "calibrated"),
    12: ("lighter_color", "lighten", "approximate"),
    19: ("overlay", "overlay", "calibrated"),
    23: ("soft_light", "softlight", "calibrated"),
    8: ("hard_light", "hardlight", "calibrated"),
    24: ("vivid_light", "vividlight", "calibrated"),
    15: ("linear_light", "linearlight", "calibrated"),
    20: ("pin_light", "pinlight", "calibrated"),
    9: ("hard_mix", "hardmix", "calibrated"),
    5: ("difference", "difference", "calibrated"),
    7: ("exclusion", "exclusion", "calibrated"),
    25: ("subtract", "subtract", "calibrated"),
    26: ("divide", "divide", "calibrated"),
}
PREMIERE_BLEND_MODES_BY_NAME = {
    semantic: value for value in PREMIERE_BLEND_MODES.values()
    for semantic in (value[0],)
}


def hue_geq_filter(back: str, source: str, output: str, mode='hue') -> list[str]:
    # W3C/PDF nonseparable Hue: SetLum(SetSat(Cs, Sat(Cb)), Lum(Cb)).
    # Stack inputs to let geq sample both RGB tuples without a YUV conversion.
    prefix = output + '_' + mode
    init = (
        "st(0,min(r(X+W/2,Y),min(g(X+W/2,Y),b(X+W/2,Y))));"
        "st(1,max(r(X+W/2,Y),max(g(X+W/2,Y),b(X+W/2,Y)))-ld(0));"
        "st(2,max(r(X,Y),max(g(X,Y),b(X,Y)))-min(r(X,Y),min(g(X,Y),b(X,Y))));"
        "st(3,if(gt(ld(1),0),(r(X+W/2,Y)-ld(0))*ld(2)/max(ld(1),0.000001),0));"
        "st(4,if(gt(ld(1),0),(g(X+W/2,Y)-ld(0))*ld(2)/max(ld(1),0.000001),0));"
        "st(5,if(gt(ld(1),0),(b(X+W/2,Y)-ld(0))*ld(2)/max(ld(1),0.000001),0));"
        "st(6,0.3*r(X,Y)+0.59*g(X,Y)+0.11*b(X,Y));"
        "st(7,ld(6)-0.3*ld(3)-0.59*ld(4)-0.11*ld(5));"
        "st(3,ld(3)+ld(7));st(4,ld(4)+ld(7));st(5,ld(5)+ld(7));"
        "st(0,min(ld(3),min(ld(4),ld(5))));st(1,max(ld(3),max(ld(4),ld(5))));"
    )
    if mode=='luminosity':
        # W3C/PDF Luminosity: SetLum(Cb, Lum(Cs)); retain destination hue/saturation.
        init=(
            'st(6,0.3*r(X+W/2,Y)+0.59*g(X+W/2,Y)+0.11*b(X+W/2,Y));'
            'st(7,ld(6)-0.3*r(X,Y)-0.59*g(X,Y)-0.11*b(X,Y));'
            'st(3,r(X,Y)+ld(7));st(4,g(X,Y)+ld(7));st(5,b(X,Y)+ld(7));'
            'st(0,min(ld(3),min(ld(4),ld(5))));st(1,max(ld(3),max(ld(4),ld(5))));')
    alpha_b = "(alpha(X,Y)/255)"
    alpha_s = "(alpha(X+W/2,Y)/255)"
    alpha_out = f"({alpha_s}+{alpha_b}*(1-{alpha_s}))"
    options = []
    for channel, register in zip(('r','g','b'), (3,4,5)):
        expr = init + f"st(2,ld({register}));"
        expr += "st(2,if(lt(ld(0),0),ld(6)+(ld(2)-ld(6))*ld(6)/max(ld(6)-ld(0),0.000001),ld(2)));"
        expr += "st(2,if(gt(ld(1),255),ld(6)+(ld(2)-ld(6))*(255-ld(6))/max(ld(1)-ld(6),0.000001),ld(2)));"
        expr += f"({alpha_s}*{alpha_b}*ld(2)+{alpha_s}*(1-{alpha_b})*{channel}(X+W/2,Y)+{alpha_b}*(1-{alpha_s})*{channel}(X,Y))/max({alpha_out},0.000001)"
        options.append(f"{channel}='{expr}'")
    options.append(f"a='255*{alpha_out}'")
    return [
        f"[{back}]format=gbrap[{prefix}_back]",
        f"[{source}]format=gbrap[{prefix}_source]",
        f"[{prefix}_back][{prefix}_source]hstack=inputs=2:shortest=1[{prefix}_stack]",
        f"[{prefix}_stack]geq=" + ':'.join(options) + f",crop=iw/2:ih:0:0,format=rgba[{output}]",
    ]

CUSTOM_PIXEL_EFFECTS = {
    "AE.ADBE Posterize Time",
    "PR.ADBE Color Replace",
    "PR.ADBE Levels",
    "AE.ADBE Tint",
    "AE.ADBE Ramp",
    "AE.ADBE AECrop",
    "AE.ADBE Block Dissolve",
    "AE.ADBE Geometry2",
    "AE.ADBE Geometry",
    "AE.ADBE Drop Shadow",
    "AE.ADBE Fast Blur",
    "AE.ADBE Gaussian Blur 2",
    "AE.ADBE Motion Blur",
    "AE.ADBE Offset",
    "AE.ADBE Linear Wipe",
    "AE.ADBE Venetian Blinds",
    "AE.ADBE Invert",
    "AE.ADBE Noise",
    "AE.ADBE Noise2",
    "AE.ADBE Basic 3D",
    "AE.ADBE Bevel Alpha",
    "AE.ADBE Ultra Key",
    "AE.ADBE Turbulent Displace",
    "PR.ADBE Color Balance",
    "AE.ADBE Brightness & Contrast 2",
    "AE.ADBE Horizontal Flip",
    "AE.ADBE Vertical Flip",
    "AE.ADBE Alpha Adjust",
    "AE.ADBE Mirror",
    "AE.ADBE Replicate",
    "PR.ADBE Replicate",
    "AE.ADBE Wave Warp",
    "AE.ADBE Corner Pin",
    "PR.ADBE Lens Distortion",
    "AE.ADBE ProcAmp",
    "AE.ADBE RGB Curves",
    "AE.ADBE Lumetri",
    "AE.ADBE Roughen Edges",
    "AE.ADBE Echo",
}
STILL_EXTENSIONS = {
    ".bmp",
    ".dpx",
    ".exr",
    ".gif",
    ".jpeg",
    ".jpg",
    ".png",
    ".psd",
    ".tif",
    ".tiff",
    ".webp",
}
def clip_keyframe_time_offset(clip: dict[str, Any]) -> float:
    """Offset source-time clip keyframes into the clip-local filter clock."""

    source_baseline = seconds(clip.get("in_point"))
    keyframe_times = [
        seconds(keyframe.get("time"))
        for component_item in clip.get("components") or []
        for prop in component_item.get("properties") or []
        for keyframe in prop.get("keyframes") or []
    ]
    # Legacy Premiere clips can retain the conventional one-hour source
    # clock even when their exported in-point was normalized to zero.
    if source_baseline < 60.0 and keyframe_times:
        earliest = min(keyframe_times)
        if earliest >= 3599.0:
            source_baseline = math.floor((earliest + 1.0) / 3600.0) * 3600.0
    return source_baseline - seconds(clip.get("start"))


def ffmpeg_command_prefix(
    ffmpeg: str, loglevel: str, *, overwrite: bool
) -> list[str]:
    """Return a non-interactive FFmpeg prefix that fails on decode errors.

    ``-xerror`` is particularly important for looped still inputs: if a corrupt
    image never yields its first frame, an output-duration limit cannot stop
    the command because the output clock never advances.
    """
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        loglevel,
        "-xerror",
        "-nostdin",
        "-y" if overwrite else "-n",
    ]


def seconds(value: Any, default: float = 0.0) -> float:
    if isinstance(value, dict):
        value = value.get("seconds", default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def even_ceil(value: float) -> int:
    result = max(2, int(math.ceil(value)))
    return result if result % 2 == 0 else result + 1


def ffprobe_ratio(value: Any, default: float = 1.0) -> float:
    raw = str(value or "").strip()
    if raw.casefold() in {"", "n/a", "0:1", "0/1"}:
        return default
    separator = ":" if ":" in raw else "/" if "/" in raw else "," if "," in raw else None
    try:
        if separator is None:
            ratio = float(raw)
        else:
            numerator, denominator = raw.split(separator, 1)
            ratio = float(numerator) / float(denominator)
    except (TypeError, ValueError, ZeroDivisionError):
        return default
    return ratio if math.isfinite(ratio) and ratio > 0 else default


def text_box_anchor_x(box_x: float, box_width: float, alignment: str) -> float:
    normalized = str(alignment or "left").strip().casefold()
    if normalized == "center":
        return box_x + box_width / 2.0
    if normalized == "right":
        return box_x + box_width
    return box_x


def generated_text_style_value(
    source: dict[str, Any], name: str, fallback: Any
) -> Any:
    """Read decoded Premiere text fields and online-simulator style fields."""
    value = source.get(name)
    if value is not None:
        return value
    style = source.get("style") or {}
    parameter = style.get(name) or {}
    if not isinstance(parameter, dict):
        return parameter
    value = parameter.get("value")
    if value is not None:
        return value
    runs = parameter.get("runs") or []
    if runs and runs[0].get("value") is not None:
        return runs[0]["value"]
    return fallback


def fontconfig_pattern(requested: str) -> str:
    family = requested or "sans-serif"
    if re.search(r"(?:^|[-_ ])bold(?:mt)?(?:$|[-_ ])", family, flags=re.IGNORECASE):
        return f"{family}:style=Bold"
    return family


def slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned or "sequence"


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def png_first_iend_end(data: bytes) -> int:
    """Offset just past the first ``IEND`` chunk, or -1 when not a clean PNG.

    A well-formed single-image PNG has this land exactly on ``len(data)``.
    Anything else means trailing bytes that FFmpeg's ``-loop 1`` still decoder
    would try to read as a second image.
    """
    if not data.startswith(PNG_SIGNATURE):
        return -1
    offset = len(PNG_SIGNATURE)
    while offset + 8 <= len(data):
        (length,) = struct.unpack(">I", data[offset : offset + 4])
        chunk_type = data[offset + 4 : offset + 8]
        offset += 12 + length
        if chunk_type == b"IEND":
            return offset
        if offset > len(data):
            break
    return -1


def ff_number(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite numeric value: {value!r}")
    text = f"{value:.12f}".rstrip("0").rstrip(".")
    return text or "0"


def prop_value(prop: dict[str, Any] | None, default: Any) -> Any:
    if not prop:
        return default
    keyframes = prop.get("keyframes") or []
    if keyframes:
        return keyframes[0].get("value", prop.get("value", default))
    return prop.get("value", default)


def component(clip: dict[str, Any], match_name: str) -> dict[str, Any] | None:
    for item in clip.get("components") or []:
        if item.get("match_name") == match_name:
            return item
    return None


def wrap_box_text(text, font_file, font_size, width):
    """Freeze native text-box wrapping before FFmpeg drawtext."""
    from PIL import ImageFont
    font=ImageFont.truetype(str(font_file),max(1,int(round(font_size))))
    lines=[]
    for paragraph in text.split('\n'):
        line=''
        for word in paragraph.split():
            if line and font.getlength(line+' '+word)>width:
                lines.append(line);line=''
            if font.getlength(word)>width:
                for char in word:
                    if line and font.getlength(line+char)>width:
                        lines.append(line);line=''
                    line+=char
            else:
                line=(line+' '+word).strip()
        lines.append(line)
    return '\n'.join(lines)


def properties(comp: dict[str, Any] | None) -> list[dict[str, Any]]:
    return list((comp or {}).get("properties") or [])


def indexed_prop(comp: dict[str, Any] | None, index: int) -> dict[str, Any] | None:
    props = properties(comp)
    # Several exported effects omit unused property indexes.  Looking up by
    # list position silently shifts every following parameter, so prefer the
    # explicit Premiere index and retain positional lookup only for old states.
    has_explicit_indexes = False
    for prop in props:
        if prop.get("index") is not None:
            has_explicit_indexes = True
        try:
            if int(prop.get("index")) == index:
                return prop
        except (TypeError, ValueError):
            continue
    if has_explicit_indexes:
        return None
    if 0 <= index < len(props):
        return props[index]
    return None


def decode_aemask_path(value: Any) -> list[dict[str, tuple[float, float]]] | None:
    """Decode legacy ``2cin`` and closed Mask2 opacity-mask path payloads.

    Each vertex stores its anchor and two Bezier handles as normalized frame
    coordinates.  The surrounding mask parameters remain regular component
    properties in the exported state.
    """

    if not isinstance(value, dict):
        return None
    encoded = value.get("raw_base64") or value.get("rawBase64")
    if not isinstance(encoded, str) or not encoded:
        return None
    try:
        payload = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        return None
    if len(payload) < 16:
        return None
    # Mask2 uses a different binary record from legacy AEMask's `2cin`.
    # Header: version/layout, exporter token, one byte, shape descriptor and
    # vertex count; then <flags, anchor.xy, in.xy, out.xy> and closed byte.
    if payload[:8] == struct.pack("<II", 2, 1):
        if len(payload) < 22:
            return None
        descriptor, count = struct.unpack_from("<II", payload, 13)
        if (descriptor != 2 or not 0 < count <= 4096
                or len(payload) != 22 + count * 28 or payload[-1] != 1):
            return None
        vertices = []
        for i in range(count):
            _, x, y, ix, iy, ox, oy = struct.unpack_from("<I6f", payload, 21 + i * 28)
            if not all(math.isfinite(v) for v in (x, y, ix, iy, ox, oy)):
                return None
            vertices.append({"anchor": (x, y), "in": (ix, iy), "out": (ox, oy)})
        return vertices
    if payload[:4] != b"2cin":
        return None
    try:
        _version, _closed, count = struct.unpack_from("<III", payload, 4)
    except struct.error:
        return None
    if count <= 0 or count > 4096 or len(payload) < 16 + count * 32:
        return None
    vertices: list[dict[str, tuple[float, float]]] = []
    offset = 16
    for _ in range(count):
        try:
            _flags, x, y, in_x, in_y, out_x, out_y, _tail_flags = struct.unpack_from(
                "<I6fI", payload, offset
            )
        except struct.error:
            return None
        values = (x, y, in_x, in_y, out_x, out_y)
        if not all(math.isfinite(item) for item in values):
            return None
        vertices.append(
            {
                "anchor": (x, y),
                "in": (in_x, in_y),
                "out": (out_x, out_y),
            }
        )
        offset += 32
    return vertices


def exact_named_prop(
    comp: dict[str, Any] | None, names: Sequence[str]
) -> dict[str, Any] | None:
    wanted = {str(name).strip().casefold() for name in names}
    for prop in properties(comp):
        if str(prop.get("display_name") or "").strip().casefold() in wanted:
            return prop
    return None


def lumetri_prop(
    comp: dict[str, Any] | None,
    compact_index: int,
    premiere_index: int,
    names: Sequence[str],
) -> dict[str, Any] | None:
    # Online apply_lumetri_effect states use a compact 0..15 schema. Premiere
    # exports the full Lumetri component, where Basic Correction starts at 19.
    compact = exact_named_prop(comp, ("exposure",)) is not None
    selected = indexed_prop(comp, compact_index if compact else premiere_index)
    return selected or exact_named_prop(comp, names)


def keyframe_values(prop: dict[str, Any] | None, fallback: float) -> list[float]:
    values: list[float] = []
    for keyframe in (prop or {}).get("keyframes") or []:
        value = keyframe.get("value", fallback)
        if isinstance(value, (int, float)):
            values.append(float(value))
    if not values:
        value = (prop or {}).get("value", fallback)
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values or [float(fallback)]


def vector_component(value: Any, index: int, fallback: float) -> float:
    if isinstance(value, (list, tuple)) and len(value) > index:
        try:
            return float(value[index])
        except (TypeError, ValueError):
            pass
    return fallback


def scalar_component(value: Any, fallback: float) -> float:
    """Read Premiere scalar controls without mistaking vectors for scalars.

    Some exporters wrap a scalar in a one-element list.  Multi-element lists
    are vector controls and must not be silently interpreted as opacity/scale.
    """
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            return fallback
        value = value[0]
    try:
        result = float(value)
    except (TypeError, ValueError):
        return fallback
    return result if math.isfinite(result) else fallback


def text_transform_values(
    transform_group: dict[str, Any],
) -> tuple[Any, float, float]:
    """Return Text Position, Scale and Opacity using Premiere property ids.

    Exported Text/Transform groups may omit optional controls or localize their
    display names, so their list offsets are not a stable schema.  Explicit
    Premiere indexes are stable: Position=2, Horizontal Scale=4, Opacity=7.
    Legacy snapshots without indexes retain their historical list fallback.
    """
    text_position_prop, text_scale_prop, text_opacity_prop, _anchor_prop = (
        text_transform_properties(transform_group)
    )
    return (
        prop_value(text_position_prop, [0.5, 0.5]),
        scalar_component(prop_value(text_scale_prop, 100.0), 100.0),
        scalar_component(prop_value(text_opacity_prop, 100.0), 100.0),
    )


def text_transform_properties(
    transform_group: dict[str, Any],
) -> tuple[
    dict[str, Any] | None,
    dict[str, Any] | None,
    dict[str, Any] | None,
    dict[str, Any] | None,
]:
    """Return animatable Text Transform properties without collapsing keyframes."""
    transform_props = transform_group.get("properties") or []
    has_transform_indexes = any(
        item.get("index") is not None for item in transform_props
    )
    if has_transform_indexes:
        return (
            indexed_prop(transform_group, 2),
            indexed_prop(transform_group, 4),
            indexed_prop(transform_group, 7),
            indexed_prop(transform_group, 8),
        )
    return (
        transform_props[0] if transform_props else None,
        transform_props[1] if len(transform_props) > 1 else None,
        transform_props[4] if len(transform_props) > 4 else None,
        transform_props[5] if len(transform_props) > 5 else None,
    )


def generated_text_y_expression(
    source: dict[str, Any], transform_group: dict[str, Any],
    position_y: float, text_scale: float, *, baseline_origin: bool = False,
) -> str:
    """Place typed Essential Graphics text from its origin, not block center.

    Point/box text exports carry a Text Transform origin and normalized
    anchor. Subtracting half the rendered multi-line height shifts the first
    line above that origin. Font metrics remain drawtext approximations.
    Vector-group point text uses a baseline origin (drawtext needs ascent
    subtracted); retain the existing origin for other export paths.
    Keep the historical fallback for snapshots without a decoded text mode.
    """
    mode = source.get("text_mode") or (source.get("inferred_layout") or {}).get("text_mode")
    if mode not in {"point_text", "box_text"}:
        return f"{ff_number(position_y)}*h-text_h/2"
    anchor = prop_value(indexed_prop(transform_group, 8), [0.0, 0.0])
    anchor_y = vector_component(anchor, 1, 0.0)
    origin_y = position_y - anchor_y * text_scale / 100.0
    return f"{ff_number(origin_y)}*h" + ("-ascent" if mode == "point_text" and baseline_origin else "")


@dataclass
class CommandRecord:
    sequence: str
    kind: str
    output: str
    filter_script: str
    argv: list[str]
    status: str = "planned"
    returncode: int | None = None

    def as_json(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "kind": self.kind,
            "output": self.output,
            "filter_script": self.filter_script,
            "argv": self.argv,
            "shell_command": shlex.join(self.argv),
            "status": self.status,
            "returncode": self.returncode,
        }


class PremiereRenderer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.state_path = args.state_json.resolve()
        self.media_root = args.media_root.resolve()
        nested_render_root = getattr(args, "nested_render_root", None)
        self.nested_render_root = (
            nested_render_root.resolve() if nested_render_root is not None else None
        )
        persistent_nested_cache_dir = getattr(
            args, "persistent_nested_cache_dir", None
        )
        self.persistent_nested_cache_dir = (
            Path(persistent_nested_cache_dir).resolve()
            if persistent_nested_cache_dir is not None
            else None
        )
        if self.persistent_nested_cache_dir is not None:
            self.persistent_nested_cache_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = args.output_dir.resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.source_asset_recovery = None
        source_assets_path = getattr(args, 'source_assets_json', None)
        if source_assets_path:
            raw_assets = source_assets_path.read_bytes()
            recovered = restore_missing_source_sequences(self.state, json.loads(raw_assets),
                rebuild_opaque=getattr(args,'rebuild_opaque_source_sequences',False))
            self.source_asset_recovery = {'path': str(source_assets_path),
                'sha256': hashlib.sha256(raw_assets).hexdigest(), 'recoveries': recovered,
                'scope': 'Missing source asset sequences only; parent state and retained source sequences are not replaced'}
        self.legacy_effects_restored = normalize_legacy_effects(self.state)
        self.sequences = list(self.state.get("project", {}).get("sequences") or [])
        self.by_name = {str(item.get("name")): item for item in self.sequences}
        self.by_id = {str(item.get("sequence_id")): item for item in self.sequences}
        self.by_node = {
            str((item.get("project_item") or {}).get("node_id")): item
            for item in self.sequences
            if (item.get("project_item") or {}).get("node_id")
        }
        root_sequence = (
            self.by_node.get(args.sequence)
            or self.by_id.get(args.sequence)
            or self.by_name.get(args.sequence)
        )
        if root_sequence is None:
            available = ", ".join(sorted(self.by_name))
            raise KeyError(
                f"Sequence {args.sequence!r} not found. Available: {available}"
            )
        self.root_sequence = root_sequence
        self.root_sequence_id = str(
            root_sequence.get("sequence_id") or root_sequence.get("name")
        )
        self.warnings: list[dict[str, Any]] = []
        self._warning_keys: set[tuple[str, str, str, str]] = set()
        self.track_mute_source = None
        project_path = getattr(args, "source_metadata_prproj", None) or getattr(args, "prproj", None)
        if project_path is None and not getattr(args, "strict_state_json", False):
            candidates = list(self.media_root.rglob("*.prproj"))
            if len(candidates) == 1:
                project_path = candidates[0]
            elif len(candidates) > 1:
                self.warn("ambiguous_track_mute_project", "Multiple PR projects found; supply --prproj to restore missing track output flags.", "project")
        if project_path is not None:
            restored = restore_track_mutes(self.sequences, project_path)
            restored_pixel_aspects = restore_sequence_pixel_aspects(
                self.sequences, project_path
            )
            restored_adjustments = restore_adjustment_layer_flags(self.sequences, project_path)
            restored_reassigned = restore_adjustment_flags_on_reassigned_tracks(self.sequences, project_path)
            self.track_mute_source = {
                "path": str(project_path),
                "sequence_matching": "sequence_id; unique name only when sequence_id is absent",
                "restored_tracks": restored,
                "restored_adjustment_clip_flags": restored_adjustments,
                "restored_adjustment_flags_reassigned_tracks": restored_reassigned,
                "restored_sequence_pixel_aspects": restored_pixel_aspects,
            }
        root_frame = root_sequence.get("frame_size") or {}
        root_source_width = max(1, int(root_frame.get("width") or 1920))
        self.root_source_width = root_source_width
        self.root_source_height = max(1, int(root_frame.get("height") or 1080))
        root_pixel_aspect = ffprobe_ratio(root_sequence.get("pixel_aspect_ratio"), 1.0)
        self.proxy_scale = args.width / (root_source_width * root_pixel_aspect)
        self.effect_usage: list[dict[str, Any]] = []
        self._effect_usage_keys: set[tuple[str, str, int]] = set()
        self.adjustment_layers: list[dict[str, Any]] = []
        self.commands: list[CommandRecord] = []
        self.rendered: dict[str, Path] = {}
        self.nested_prerenders: dict[str, str] = {}
        self._decoded_internal_titles: dict[str, list[dict[str, Any]]] = {}
        self.resolved_media: dict[str, str] = {}
        self.media_probe: dict[str, dict[str, Any]] = {}
        self.audio_stream_probe: dict[str, bool] = {}
        self.detected_image_sequences: dict[str, dict[str, Any]] = {}
        self._normalized_still_inputs: dict[str, Path] = {}
        # A directory can contain assets such as Replace_me_01.png through
        # Replace_me_06.png that Premiere imported as six independent stills.
        # Remember the project-item basenames so numbered design assets are not
        # accidentally decoded as one FFmpeg image sequence.
        self._project_media_basenames = self._collect_project_media_basenames(
            self.state.get("project", {}).get("root_item")
        )
        self._media_name_index: dict[str, list[Path]] | None = None
        self._render_stack: list[str] = []
        self.ffmpeg_version = self._tool_version(args.ffmpeg)
        self.ffprobe_version = self._tool_version(args.ffprobe)
        self.v2_geometry_normalized = self.normalize_v2_geometry()

    def normalize_v2_geometry(self) -> int:
        """Resolve v2 "Size" geometry into the legacy Motion/Text values drawn below.

        Online states written from v2 tool calls keep a flat Motion size (relative
        to the sequence canvas) and the v2 text box; only the renderer knows each
        clip's 100% size and the drawn font. Legacy states have no Size property
        and are untouched.
        """
        count = 0
        for seq in self.sequences:
            for track in seq.get("video_tracks") or []:
                for clip in track.get("clips") or []:
                    location = f"{seq.get('name')}/V{int(track.get('index') or 0) + 1}/{clip.get('name')}"
                    for note in clip.get("v2_geometry_notes") or []:
                        self.warn("v2_geometry_not_rendered", "A v2 geometry field has no legacy renderer equivalent.", location, field=note)
                    motion = component(clip, "AE.ADBE Motion")
                    if motion is not None and self.v2_size_props(motion, v2_geometry.MOTION_SIZE_INDEXES):
                        self.normalize_v2_motion(clip, seq, motion, location)
                        count += 1
                    for item in clip.get("components") or []:
                        if item.get("match_name") != "AE.ADBE Text":
                            continue
                        props = properties(item)
                        transform = props[1] if len(props) > 1 and isinstance(props[1], dict) else None
                        if transform is not None and self.v2_size_props(transform, v2_geometry.TEXT_SIZE_INDEXES):
                            self.normalize_v2_text(clip, seq, item, transform, location)
                            count += 1
        return count

    @staticmethod
    def v2_size_props(group: dict[str, Any], indexes: tuple[int, int]) -> tuple[dict[str, Any], dict[str, Any]] | None:
        found = {prop.get("index"): prop for prop in group.get("properties") or [] if isinstance(prop, dict)}
        if all(index in found for index in indexes):
            return found[indexes[0]], found[indexes[1]]
        return None

    @staticmethod
    def v2_scaled_prop(prop: dict[str, Any], index: int, display_name: str, factor: float) -> dict[str, Any]:
        """Scaled copy of a state Size property; still constant curves become static."""
        result = copy.deepcopy(prop)
        result["index"], result["display_name"] = index, display_name
        result["value"] = v2_geometry.snap(prop.get("value"), factor)
        frames = result.get("keyframes") or []
        for frame in frames:
            frame["value"] = v2_geometry.snap(frame.get("value"), factor)
        still = all(
            not v2_geometry._nonzero((frame.get("curve") or {}).get(key))
            for frame in frames for key in ("in_velocity", "out_velocity")
        )
        if frames and still and all(frame["value"] == frames[0]["value"] for frame in frames):
            result["value"] = frames[0]["value"]
            result.pop("keyframes")
        return result

    @staticmethod
    def v2_same_scale(first: dict[str, Any], second: dict[str, Any], limit: float) -> bool:
        def frames(prop: dict[str, Any]) -> list[dict[str, Any]]:
            return prop.get("keyframes") or []

        if len(frames(first)) != len(frames(second)):
            return False
        if any(a.get("time") != b.get("time") or a.get("curve") != b.get("curve")
               or abs(a["value"] - b["value"]) > limit for a, b in zip(frames(first), frames(second))):
            return False
        return abs(first["value"] - second["value"]) <= limit

    def v2_motion_scale_factors(self, clip: dict[str, Any], seq: dict[str, Any], location: str) -> tuple[float, float]:
        """Percent Motion scale per unit of canvas-relative size, from this clip's 100% size.

        Mirrors the source branches of the clip renderer: nested sequences use
        their rendered dimensions, generated/adjustment/placeholder layers the
        sequence canvas, and media its logical FrameRect or decoded size.
        """
        item = clip.get("project_item") or {}
        frame = seq.get("frame_size") or {}
        canvas_width = max(1, int(frame.get("width") or 1920))
        canvas_height = max(1, int(frame.get("height") or 1080))
        if item.get("is_sequence"):
            parent_width, parent_height, _ = self.dimensions(seq)
            nested_width, nested_height, _ = self.dimensions(self.sequence_for_project_item(item))
            return 100.0 * parent_width / nested_width, 100.0 * parent_height / nested_height
        media_path = str(item.get("media_path") or "")
        synthetic = (item.get("synthetic_spec") or {}).get("kind") == "color_matte"
        black = str(item.get("name") or clip.get("name") or "").strip().lower() == "black video"
        if not media_path or media_path.lower().endswith(".ai") or synthetic or black or self.is_adjustment_layer_clip(clip):
            return 100.0, 100.0
        try:
            probe = self.probe(self.resolve_media(media_path))
        except Exception as error:  # noqa: BLE001
            self.warn("v2_motion_reference_unresolved", "Media size is unknown; v2 size was treated as canvas-relative.", location, error=str(error))
            return 100.0, 100.0
        physical_width = int(probe.get("width") or canvas_width)
        physical_height = int(probe.get("height") or canvas_height)
        clip_frame = clip.get("frame_size") or {}
        logical_width = int(clip_frame.get("width") or physical_width)
        logical_height = int(clip_frame.get("height") or physical_height)
        same_aspect = math.isclose(physical_width / max(1, physical_height), logical_width / max(1, logical_height), rel_tol=0.01, abs_tol=0.01)
        ordinary_still_frame_rect = (Path(media_path).suffix.lower() in STILL_EXTENSIONS
                                    and clip_frame.get('source') == 'VideoClipTrackItem.FrameRect')
        use_logical = component(clip, "AE.ADBE Geometry") is None and same_aspect and not ordinary_still_frame_rect
        source_width = logical_width if use_logical else physical_width
        source_height = logical_height if use_logical else physical_height
        return 100.0 * canvas_width / max(1, source_width), 100.0 * canvas_height / max(1, source_height)

    def normalize_v2_motion(self, clip: dict[str, Any], seq: dict[str, Any], motion: dict[str, Any], location: str) -> None:
        size_width, size_height = self.v2_size_props(motion, v2_geometry.MOTION_SIZE_INDEXES)
        factor_x, factor_y = self.v2_motion_scale_factors(clip, seq, location)
        scale = self.v2_scaled_prop(size_height, 1, "Scale", factor_y)
        scale_width = self.v2_scaled_prop(size_width, 2, "Scale Width", factor_x)
        uniform = self.v2_same_scale(
            scale, scale_width, v2_geometry.tolerance(factor_x) + v2_geometry.tolerance(factor_y))
        kept = [prop for prop in motion.get("properties") or [] if prop.get("index") not in {1, 2, 3, *v2_geometry.MOTION_SIZE_INDEXES}]
        motion["properties"] = sorted(kept + [scale, scale_width, {"index": 3, "display_name": "Uniform Scale", "value": bool(uniform)}], key=lambda prop: prop.get("index", 0))
        motion["v2_geometry"] = {"size": [copy.deepcopy(size_width), copy.deepcopy(size_height)], "scale_per_unit": [factor_x, factor_y]}

    def normalize_v2_text(self, clip: dict[str, Any], seq: dict[str, Any], item: dict[str, Any], transform: dict[str, Any], location: str) -> None:
        size_width, size_height = self.v2_size_props(transform, v2_geometry.TEXT_SIZE_INDEXES)
        props = properties(item)
        source = props[0].get("value") if props and isinstance(props[0].get("value"), dict) else {}
        frame = clip.get("frame_size") or seq.get("frame_size") or {}
        canvas = (max(1, int(frame.get("width") or 1920)), max(1, int(frame.get("height") or 1080)))
        anchor = (item.get("v2_geometry") or {}).get("anchorPoint", prop_value(indexed_prop(transform, 8), [0.5, 0.5]))
        size = [prop_value(size_width, 0.0), prop_value(size_height, 0.0)]
        if (size_width.get("keyframes") or size_height.get("keyframes")):
            size = [size_width["keyframes"][0]["value"] if size_width.get("keyframes") else size[0],
                    size_height["keyframes"][0]["value"] if size_height.get("keyframes") else size[1]]
            self.warn("v2_geometry_approximation", "Animated v2 text size is drawn at its first keyframe.", location)
        # drawtext draws point text from the top of its ink unless a vector Graphic
        # Group gives it a baseline origin; Premiere's own origin is the baseline,
        # which state scoring (v2_geometry_scoring) requests explicitly.
        baseline = source.get("text_mode") == "point_text" and (
            getattr(self, "v2_premiere_text_origin", False)
            or component(clip, "AE.ADBE Graphic Group") is not None)
        if getattr(self, "_v2_text_measurer", None) is None:
            from geometric_tool_call_converter_v2 import TextMeasurer
            self._v2_text_measurer = TextMeasurer(str(self.media_root))
        try:
            legacy, notes = v2_geometry.legacy_text_transform(
                v2_geometry.text_document(source), position=[0.0, 0.0], anchor=anchor, size=size,
                canvas=canvas, measurer=self._v2_text_measurer, baseline_origin=baseline,
                fit_to_box=not getattr(self, "v2_premiere_text_origin", False))
        except Exception as error:  # noqa: BLE001
            self.warn("v2_text_measurement_failed", "v2 text box could not be measured; drawn from its box center at 100%.", location, error=str(error))
            legacy, notes = {"position": [0.0, 0.0], "scale": 100.0, "horizontalScale": 100.0, "uniformScale": True, "anchorPoint": [0.0, 0.0]}, []
        for note in notes:
            self.warn("v2_geometry_approximation", "v2 text geometry was drawn approximately.", location, note=note)
        offset = legacy["position"]
        values = {3: ("Scale", legacy["scale"]), 4: ("Horizontal Scale", legacy["horizontalScale"]),
                  5: ("Uniform Scale", True), 8: ("Anchor Point", legacy["anchorPoint"])}
        kept = []
        for prop in transform.get("properties") or []:
            index = prop.get("index")
            if index in v2_geometry.TEXT_SIZE_INDEXES or index in values:
                continue
            if index == 2:
                prop = copy.deepcopy(prop)
                prop["value"] = [vector_component(prop.get("value"), axis, 0.5) + offset[axis] for axis in (0, 1)]
                for keyframe in prop.get("keyframes") or []:
                    keyframe["value"] = [vector_component(keyframe.get("value"), axis, 0.5) + offset[axis] for axis in (0, 1)]
            kept.append(prop)
        kept += [{"index": index, "display_name": name, "value": value} for index, (name, value) in values.items()]
        transform["properties"] = sorted(kept, key=lambda prop: prop.get("index", 0))
        item["v2_geometry"] = {**(item.get("v2_geometry") or {}), "size": size, "legacy": legacy}

    def nested_dependency_cache_path(
        self,
        seq: dict[str, Any],
        *,
        width: int,
        height: int,
        duration: float,
    ) -> Path | None:
        """Content-address an unchanged nested-sequence dependency closure."""

        if self.persistent_nested_cache_dir is None:
            return None
        pending = [seq]
        closure: list[dict[str, Any]] = []
        seen: set[str] = set()
        while pending:
            current = pending.pop()
            node_id = str(
                (current.get("project_item") or {}).get("node_id")
                or current.get("sequence_id")
                or current.get("name")
            )
            if node_id in seen:
                continue
            seen.add(node_id)
            closure.append(current)
            for track in current.get("video_tracks") or []:
                for clip in track.get("clips") or []:
                    item = clip.get("project_item") or {}
                    if item.get("is_sequence"):
                        child = self.by_node.get(str(item.get("node_id") or ""))
                        if child is not None:
                            pending.append(child)
        renderer_source_sha256 = getattr(self, "_renderer_source_sha256", None)
        if renderer_source_sha256 is None:
            renderer_source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            self._renderer_source_sha256 = renderer_source_sha256
        payload = {
            "cacheContract": "premiere-nested-render-v1",
            "rendererSourceSha256": renderer_source_sha256,
            "width": width,
            "height": height,
            "fps": float(self.args.fps),
            "duration": float(duration),
            "sequences": sorted(
                closure,
                key=lambda item: str(
                    (item.get("project_item") or {}).get("node_id")
                    or item.get("sequence_id")
                    or item.get("name")
                ),
            ),
        }
        digest = hashlib.sha256(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return self.persistent_nested_cache_dir / f"{digest}.mov"

    @staticmethod
    def publish_nested_cache(source: Path, cache_path: Path) -> None:
        temporary = cache_path.with_name(
            f".{cache_path.name}.{os.getpid()}.tmp.mov"
        )
        shutil.copy2(source, temporary)
        os.replace(temporary, cache_path)
        marker = cache_path.with_suffix(cache_path.suffix + ".complete.json")
        marker_tmp = marker.with_suffix(marker.suffix + f".{os.getpid()}.tmp")
        marker_tmp.write_text(
            json.dumps({"path": str(cache_path), "bytes": cache_path.stat().st_size})
            + "\n",
            encoding="utf-8",
        )
        os.replace(marker_tmp, marker)

    @staticmethod
    def restore_nested_cache(cache_path: Path, output: Path) -> bool:
        marker = cache_path.with_suffix(cache_path.suffix + ".complete.json")
        if not cache_path.is_file() or not marker.is_file() or cache_path.stat().st_size <= 0:
            return False
        output.unlink(missing_ok=True)
        try:
            os.link(cache_path, output)
        except OSError:
            shutil.copy2(cache_path, output)
        return True

    @staticmethod
    def _tool_version(tool: str) -> str:
        try:
            proc = subprocess.run(
                [tool, "-version"],
                check=True,
                capture_output=True,
                text=True,
            )
            return proc.stdout.splitlines()[0]
        except (OSError, subprocess.CalledProcessError, IndexError) as exc:
            raise RuntimeError(f"Unable to run {tool!r}: {exc}") from exc

    def add_thread_limits(self, argv: list[str]) -> None:
        """Bound one FFmpeg graph so case-level parallelism owns the CPU budget."""

        for option, attribute in (
            ("-threads", "ffmpeg_threads"),
            ("-filter_threads", "ffmpeg_filter_threads"),
            ("-filter_complex_threads", "ffmpeg_filter_complex_threads"),
        ):
            value = int(getattr(self.args, attribute, 0) or 0)
            if value > 0:
                argv.extend([option, str(value)])

    @staticmethod
    def _collect_project_media_basenames(root_item: Any) -> set[str]:
        """Collect media names explicitly imported as separate project items."""
        result: set[str] = set()
        stack = [root_item]
        while stack:
            item = stack.pop()
            if not isinstance(item, dict):
                continue
            media_path = item.get("media_path")
            if media_path:
                # Exported project paths keep their source-platform separator.
                # ``Path.name`` on Linux does not split a Windows backslash,
                # which can make separately imported numbered stills look like
                # one FFmpeg image sequence.
                normalized_path = str(media_path).replace("\\", "/")
                result.add(normalized_path.rsplit("/", 1)[-1].casefold())
            children = item.get("children")
            if isinstance(children, list):
                stack.extend(children)
        return result

    def warn(
        self,
        code: str,
        message: str,
        location: str = "",
        **details: Any,
    ) -> None:
        details_key = json.dumps(details, ensure_ascii=False, sort_keys=True, default=str)
        key = (code, message, location, details_key)
        if key in self._warning_keys:
            return
        self._warning_keys.add(key)
        entry: dict[str, Any] = {
            "code": code,
            "message": message,
            "location": location,
        }
        if details:
            entry["details"] = details
        self.warnings.append(entry)

    def record_effect(
        self,
        comp: dict[str, Any],
        location: str,
        fidelity: str,
        **details: Any,
    ) -> None:
        """Record the adapter and fidelity used for an enabled component."""
        match_name = str(comp.get("match_name") or "")
        try:
            component_index = int(comp.get("index", -1))
        except (TypeError, ValueError):
            component_index = -1
        key = (location, match_name, component_index)
        if key in self._effect_usage_keys:
            return
        self._effect_usage_keys.add(key)
        entry: dict[str, Any] = {
            "location": location,
            "component_index": component_index,
            "match_name": match_name,
            "display_name": comp.get("display_name"),
            "fidelity": fidelity,
        }
        if details:
            entry["details"] = details
        self.effect_usage.append(entry)

    def sequence_for_project_item(self, item: dict[str, Any]) -> dict[str, Any]:
        node_id = str(item.get("node_id") or "")
        name = str(item.get("name") or "")
        sequence = self.by_node.get(node_id) or self.by_name.get(name)
        if sequence is None:
            raise KeyError(
                f"Nested sequence {name!r} (node_id={node_id!r}) is not in state JSON"
            )
        return sequence

    def sequence_has_opacity_mask(
        self, seq: dict[str, Any], seen: set[str] | None = None
    ) -> bool:
        """Return whether a sequence or any nested child depends on AEMask.

        A cached parent render is unsafe when one of its descendants carries
        an animated opacity mask: the parent may already contain an opaque
        rasterized canvas even if the current renderer knows how to apply the
        mask. Such caches must be explicitly alpha-verified.
        """
        seen = set() if seen is None else seen
        sequence_id = str(seq.get("sequence_id") or seq.get("name") or "")
        if sequence_id in seen:
            return False
        seen.add(sequence_id)
        for track in seq.get("video_tracks") or []:
            for clip in track.get("clips") or []:
                for comp in clip.get("components") or []:
                    if str(comp.get("match_name") or "") != "AE.ADBE Opacity":
                        continue
                    if any(
                        str(child.get("match_name") or "") in {"AE.ADBE AEMask", "AE.ADBE AEMask2"}
                        for child in comp.get("subcomponents") or []
                    ):
                        return True
                item = clip.get("project_item") or {}
                if item.get("is_sequence"):
                    child = self.sequence_for_project_item(item)
                    if self.sequence_has_opacity_mask(child, seen):
                        return True
        return False

    def nested_prerender(self, seq: dict[str, Any]) -> Path | None:
        """Return an authoritative render for a nested sequence when supplied.

        Validation and online rollout inputs often already provide completed
        nested sequences as rendered source assets.  Reusing those assets keeps
        Premiere-only effects inside the source while the active sequence still
        follows the predicted JSON.  The root/active sequence never calls this
        helper and therefore cannot be replaced by a reference render.
        """

        if self.nested_render_root is None:
            return None
        node_id = str((seq.get("project_item") or {}).get("node_id") or "").strip()
        if node_id:
            preview = self.nested_render_root / f"sequence-{node_id}.base.raw.mp4"
            marker = preview.with_name(preview.name + ".transparency.json")
            if marker.is_file():
                metadata = json.loads(marker.read_text())
                if metadata.get("preview_only_background") is True:
                    alpha = preview.with_suffix(".alpha.mov")
                    if not alpha.is_file() or alpha.stat().st_size == 0:
                        raise FileNotFoundError(f"Transparent companion missing for preview {preview}")
                    self.nested_prerenders[node_id] = str(alpha)
                    return alpha
        if getattr(getattr(self, "args", None), "prefer_decoded_internal_titles", False):
            for track in seq.get("video_tracks") or []:
                for clip in track.get("clips") or []:
                    project_item = clip.get("project_item") or {}
                    if self.decode_internal_title(project_item):
                        self.warn(
                            "nested_prerender_bypassed_for_internal_title",
                            "Nested prerender was bypassed so its Internal Title can retain transparency.",
                            str(seq.get("name") or ""),
                        )
                        return None
        project_item = seq.get("project_item") or {}
        node_id = str(project_item.get("node_id") or "").strip()
        if not node_id:
            self.warn(
                "nested_prerender_missing_node_id",
                "Nested sequence has no project-item node id; recursively rendering JSON.",
                str(seq.get("name") or ""),
            )
            return None
        candidate = self.nested_render_root / f"sequence-{node_id}.base.raw.mp4"
        if not candidate.is_file() or candidate.stat().st_size == 0:
            self.warn(
                "nested_prerender_missing",
                "Completed nested render was not found; recursively rendering JSON.",
                str(seq.get("name") or node_id),
                expected_path=str(candidate),
            )
            return None
        if self.sequence_has_opacity_mask(seq):
            alpha_marker = candidate.with_name(
                candidate.name + ".alpha-verified.json"
            )
            if not alpha_marker.is_file():
                self.warn(
                    "nested_prerender_bypassed_for_unverified_alpha",
                    "Nested cache depends on an opacity mask but has no alpha verification marker; recursively rendering it.",
                    str(seq.get("name") or node_id),
                    expected_marker=str(alpha_marker),
                )
                return None
        self.nested_prerenders[node_id] = str(candidate)
        return candidate

    def sequence_duration(self, seq: dict[str, Any], full: bool) -> float:
        visual = max(
            (
                seconds(clip.get("end"))
                for track in seq.get("video_tracks") or []
                for clip in track.get("clips") or []
                if not clip.get("disabled")
            ),
            default=0.0,
        )
        audio = max(
            (
                seconds(clip.get("end"))
                for track in seq.get("audio_tracks") or []
                for clip in track.get("clips") or []
                if not clip.get("disabled")
            ),
            default=0.0,
        )
        duration = max(visual, audio) if full else visual
        if duration <= 0:
            duration = max(
                seconds((seq.get("project_item") or {}).get("out_point")),
                1.0 / self.args.fps,
            )
        return duration

    def dimensions(self, seq: dict[str, Any]) -> tuple[int, int, float]:
        frame = seq.get("frame_size") or {}
        source_width = max(1, int(frame.get("width") or 1920))
        source_height = max(1, int(frame.get("height") or 1080))
        pixel_aspect = ffprobe_ratio(
            seq.get("pixel_aspect_ratio", frame.get("pixel_aspect_ratio")), 1.0
        )
        display_source_width = source_width * pixel_aspect
        sequence_id = str(seq.get("sequence_id") or seq.get("name"))
        if sequence_id == self.root_sequence_id:
            width = int(self.args.width)
        else:
            width = even_ceil(display_source_width * self.proxy_scale)
        if sequence_id == self.root_sequence_id and self.args.height:
            height = int(self.args.height)
        else:
            height = even_ceil(source_height * self.proxy_scale)
        return width, height, width / display_source_width

    def _build_media_index(self) -> None:
        index: dict[str, list[Path]] = {}
        for root, dirs, files in os.walk(self.media_root):
            dirs[:] = [item for item in dirs if not item.startswith(".")]
            for filename in files:
                index.setdefault(filename.lower(), []).append(Path(root) / filename)
        self._media_name_index = index

    def resolve_media(self, original: str) -> Path:
        if original in self.resolved_media:
            return Path(self.resolved_media[original])
        candidate = Path(original)
        if candidate.is_file():
            resolved = candidate.resolve()
            self.resolved_media[original] = str(resolved)
            return resolved

        normalized = original.replace("\\", "/")
        normalized_candidate = Path(normalized)
        assets_marker = "data/assets/"
        assets_pos = normalized.lower().find(assets_marker)
        if assets_pos >= 0:
            # Online training rows may point at the shared, preprocessed asset
            # pool using the path of the machine that built the dataset.  The
            # case media root is <data>/motion_array_download/<case>, so recover
            # the worker-local <data>/assets suffix without scanning all assets.
            data_root = self.media_root.parent.parent
            asset_suffix = normalized[assets_pos + len("data/") :]
            shared_asset = data_root / asset_suffix
            if shared_asset.is_file():
                resolved = shared_asset.resolve()
                self.resolved_media[original] = str(resolved)
                return resolved
        generic_assets_marker = "/assets/"
        generic_assets_pos = normalized.lower().rfind(generic_assets_marker)
        if generic_assets_pos >= 0:
            data_root = self.media_root.parent.parent
            asset_suffix = normalized[generic_assets_pos + 1 :]
            shared_asset = data_root / asset_suffix
            if shared_asset.is_file():
                resolved = shared_asset.resolve()
                self.resolved_media[original] = str(resolved)
                return resolved
        suffix_starts = ("extracted/", "package/")
        for marker in suffix_starts:
            pos = normalized.lower().find(marker)
            if pos >= 0:
                direct = self.media_root / normalized[pos:]
                if direct.is_file():
                    resolved = direct.resolve()
                    self.resolved_media[original] = str(resolved)
                    return resolved

        if self._media_name_index is None:
            self._build_media_index()
        assert self._media_name_index is not None
        matches = self._media_name_index.get(normalized_candidate.name.lower(), [])
        if not matches:
            raise FileNotFoundError(
                f"Could not resolve media {original!r} beneath {self.media_root}"
            )
        if len(matches) > 1:
            original_parts = [part.lower() for part in normalized_candidate.parts]

            def suffix_score(path: Path) -> int:
                actual = [part.lower() for part in path.parts]
                score = 0
                for left, right in zip(reversed(original_parts), reversed(actual)):
                    if left != right:
                        break
                    score += 1
                return score

            matches.sort(key=lambda item: (suffix_score(item), str(item)), reverse=True)
            if suffix_score(matches[0]) == suffix_score(matches[1]):
                self.warn(
                    "ambiguous_media",
                    "Multiple media files matched by basename; selected one deterministically.",
                    original,
                    selected=str(matches[0]),
                    candidates=[str(item) for item in matches],
                )
        resolved = matches[0].resolve()
        self.resolved_media[original] = str(resolved)
        return resolved

    def probe(self, path: Path) -> dict[str, Any]:
        key = str(path)
        if key in self.media_probe:
            return self.media_probe[key]
        proc = subprocess.run(
            [
                self.args.ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,pix_fmt,duration,sample_aspect_ratio,display_aspect_ratio",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        streams = json.loads(proc.stdout).get("streams") or []
        if not streams:
            result = {"width": 0, "height": 0, "pix_fmt": None}
        else:
            result = streams[0]
        self.media_probe[key] = result
        return result

    def video_is_uniformly_black(self, path: Path, duration: float) -> bool:
        """True when every sampled frame of a video is fully black.

        An alpha-less nested prerender of an *empty* sequence decodes as opaque
        black, which would hide the tracks below it.  Premiere composites such a
        sequence as transparent, so the uniform-black test identifies the case
        that must not occlude lower tracks.  Content that is black only part of
        the time is left untouched.
        """
        cache = getattr(self, "_uniform_black_cache", None)
        if cache is None:
            cache = self._uniform_black_cache = {}
        key = str(path)
        if key in cache:
            return cache[key]
        span = max(0.0, duration)
        times = [span * fraction for fraction in (0.0, 0.25, 0.5, 0.75, 0.9)]
        result = None
        for moment in times:
            proc = subprocess.run(
                [
                    self.args.ffmpeg, "-hide_banner", "-v", "error", "-nostdin",
                    "-ss", ff_number(moment), "-i", str(path), "-frames:v", "1",
                    "-vf", "scale=32:18,format=gray", "-f", "rawvideo", "-",
                ],
                capture_output=True,
            )
            if proc.returncode != 0 or not proc.stdout:
                # Seeking past the final frame returns nothing, which says
                # nothing about brightness, so such samples are skipped.
                continue
            if max(proc.stdout) > 2:
                result = False
                break
            result = True
        cache[key] = bool(result)
        return cache[key]

    def matte_referenced_tracks(self, seq: dict[str, Any]) -> set[int]:
        """Video track indexes used as a Track Matte or Set Matte source."""
        cache = getattr(self, "_matte_reference_cache", None)
        if cache is None:
            cache = self._matte_reference_cache = {}
        key = id(seq)
        if key in cache:
            return cache[key]
        referenced: set[int] = set()
        for track in seq.get("video_tracks") or []:
            if not isinstance(track, dict):
                continue
            for clip in track.get("clips") or []:
                if not isinstance(clip, dict):
                    continue
                resolved = self.track_matte(seq, clip, "matte_reference_scan")
                if resolved:
                    referenced.add(int(resolved[0]))
                set_matte = component(clip, "AE.ADBE Set Matte2")
                if set_matte:
                    source = self.resolve_video_track_reference(
                        seq, prop_value(indexed_prop(set_matte, 0), None),
                        "matte_reference_scan",
                    )
                    if source is not None:
                        referenced.add(int(source))
        cache[key] = referenced
        return referenced

    def pixel_matte_source_tracks(self, seq: dict[str, Any]) -> set[int]:
        """Matte sources read through their pixels rather than their alpha.

        A luma (or lightness/colour-channel) matte derives its mask from how
        bright the source is, so black pixels are meaningful data there and must
        be left alone.  An *alpha* matte reads only the alpha channel, so a
        flattened prerender that lost its alpha supplies an all-opaque mask and
        reveals its consumer everywhere until the alpha is reconstructed.
        """
        cache = getattr(self, "_pixel_matte_cache", None)
        if cache is None:
            cache = self._pixel_matte_cache = {}
        key = id(seq)
        if key in cache:
            return cache[key]
        referenced: set[int] = set()
        for track in seq.get("video_tracks") or []:
            if not isinstance(track, dict):
                continue
            for clip in track.get("clips") or []:
                if not isinstance(clip, dict):
                    continue
                resolved = self.track_matte(seq, clip, "matte_reference_scan")
                if resolved and int(resolved[1]) != 0:
                    referenced.add(int(resolved[0]))
                resolved_set = self.set_matte(seq, clip, "matte_reference_scan")
                if resolved_set and int(resolved_set[1]) != 0:
                    referenced.add(int(resolved_set[0]))
        cache[key] = referenced
        return referenced

    def nested_prerender_needs_alpha(
        self, seq: dict[str, Any], track_index: int, clip: dict[str, Any],
        media_path: Path, is_still: bool, location: str, intentional_black: bool,
    ) -> bool:
        """Should a flattened nested-sequence prerender get its alpha restored?

        A Premiere sequence composites over transparency, but the frozen
        pipeline renders each nested sequence to ``sequence-<node>.base.raw.mp4``
        in H.264, which has no alpha channel.  The flattened evaluation states
        then present that file as an ordinary video source, so its transparent
        background decodes as opaque black and hides every lower track; a text
        sequence turns the whole frame black instead of overlaying its letters.

        Only files produced by that nested-sequence prerender step are rewritten.
        Luma-style matte sources are excluded because their black pixels are the
        mask itself, and a deliberate black/colour matte is left alone.  An alpha
        matte source is *not* excluded: having lost its alpha it would otherwise
        supply an all-opaque mask and reveal its consumer over the whole frame.
        Nested content whose own background is genuinely opaque black is the
        known cost of this reconstruction and is reported as a warning, not
        silently assumed.
        """
        if not getattr(self.args, "empty_nested_prerender_transparent", True):
            return False
        if is_still or intentional_black or self.is_adjustment_layer_clip(clip):
            return False
        name = media_path.name
        if not (name.startswith("sequence-") and name.endswith(".base.raw.mp4")):
            return False
        if track_index in self.pixel_matte_source_tracks(seq):
            return False
        if str(self.probe(media_path).get("pix_fmt") or "").startswith(
            ("argb", "rgba", "abgr", "bgra", "yuva", "gbrap")
        ):
            return False
        self.warn(
            "flattened_nested_prerender_alpha_restored",
            "A nested-sequence prerender without an alpha channel was composited "
            "with its near-black background restored to transparency, because a "
            "Premiere sequence composites over transparency rather than black.",
            location,
            source=str(media_path),
        )
        return True

    def decode_internal_title(self, project_item: dict[str, Any]) -> list[dict[str, Any]]:
        spec = project_item.get("synthetic_spec") or {}
        # Renamed legacy titles (for example "12. Line") retain a
        # CompressedTitle payload even when media_title is no longer the
        # literal "Internal Title". Detect the payload, not its UI name.
        if str(spec.get("media_title") or "").casefold() != "internal title":
            try:
                header = base64.b64decode(spec.get("importer_prefs_base64") or "", validate=True)
            except (ValueError, binascii.Error):
                return []
            if b"CompressedTitle" not in header[:256]:
                return []
        cache_key = str(project_item.get("node_id") or id(project_item))
        if cache_key in self._decoded_internal_titles:
            return self._decoded_internal_titles[cache_key]
        result: list[dict[str, Any]] = []
        try:
            packed = base64.b64decode(spec.get("importer_prefs_base64") or "", validate=True)
            xml_root = None
            for offset in range(max(0, len(packed) - 1)):
                if packed[offset] != 0x78:
                    continue
                try:
                    payload = zlib.decompress(packed[offset:])
                    xml_root = ET.fromstring(payload.decode("utf-16"))
                    break
                except (UnicodeError, ValueError, zlib.error, ET.ParseError):
                    continue
            if xml_root is None:
                raise ValueError("CompressedTitle XML was not found")
            layout = xml_root.find(".//LayoutDimension")
            canvas_width = float(layout.findtext("pXPIXELS", "1")) if layout is not None else 1.0
            canvas_height = float(layout.findtext("pYLINES", "1")) if layout is not None else 1.0
            descriptions = {
                node.get("Reference"): node
                for node in xml_root.findall(".//TextDescriptions/TextDescription")
            }
            styles = {node.get("ID"): node for node in xml_root.findall(".//Styles/Style")}
            shaders = {node.findtext("cReference"): node for node in xml_root.findall(".//Shaders/Shader")}
            for obj in xml_root.findall(".//DrawPage/DrawObject"):
                geometry = obj.find("GraphicGeometry")
                if geometry is None or obj.findtext("GraphicSpec/gPrimitive") != "1":
                    self.warn("internal_title_shape_unsupported", "Internal Title shape is not a rectangle.", str(project_item.get("name")))
                    continue
                style = styles.get(obj.findtext("BaseID/styleRef"))
                ref = style.find(".//ShaderRef[@PainterNumber='15']/shaderRef") if style is not None else None
                shader = shaders.get(ref.text if ref is not None else None)
                color = shader.find("ColorSpec[@index='0']") if shader is not None else None
                rgba = [int(float(color.findtext(k, "255"))) if color is not None else 255 for k in ("red", "green", "blue")]
                rgba.append(255-int(float(color.findtext("xpar", "0"))) if color is not None else 255)
                result.append({"kind": "rectangle", "text": "", "frame_size": [int(canvas_width), int(canvas_height)],
                               "rect": [float(geometry.findtext(k,"0")) for k in ("gCrsrX","gCrsrY","gSizeX","gSizeY")],
                               "rotation": float(geometry.findtext("gRotate","0")), "rgba": rgba})
            for chain in xml_root.findall(".//TextChain"):
                chain_property = chain.find("ChainProperty")
                position = chain_property.find("Position") if chain_property is not None else None
                size = chain_property.find("Size") if chain_property is not None else None
                box_x = float(position.findtext("x", "0")) if position is not None else 0.0
                box_y = float(position.findtext("y", "0")) if position is not None else 0.0
                box_width = float(size.findtext("x", str(canvas_width))) if size is not None else canvas_width
                box_height = float(size.findtext("y", str(canvas_height))) if size is not None else canvas_height
                visible_lines = [
                    line
                    for line in chain.findall("TextLine")
                    if line.findtext("TRString", "")
                ]
                for line in visible_lines:
                    text = line.findtext("TRString", "")
                    if not text:
                        continue
                    alignment = str(line.findtext("Alignment", "left")).casefold()
                    attributes = line.find(".//CharacterAttributes")
                    description = descriptions.get(attributes.get("TextRef") if attributes is not None else None)
                    style = styles.get(attributes.get("StyleRef") if attributes is not None else None)
                    font_name = description.findtext(".//fifullName", "sans-serif") if description is not None else "sans-serif"
                    if description is not None:
                        tx_height = description.findtext(".//txHeight")
                        raw_font_size = (
                            float(tx_height)
                            if tx_height is not None
                            else float(description.findtext(".//size", "500")) / 10.0
                        )
                    else:
                        raw_font_size = 50.0
                    fill = "ffffff"
                    if style is not None:
                        shader_ref = style.find(".//ShaderRef[@PainterNumber='15']/shaderRef")
                        shader = shaders.get(shader_ref.text if shader_ref is not None else None)
                        color = shader.find(".//ColorSpec[@index='0']") if shader is not None else None
                        if color is not None:
                            fill = "{:02x}{:02x}{:02x}".format(
                                int(float(color.findtext("red", "255"))),
                                int(float(color.findtext("green", "255"))),
                                int(float(color.findtext("blue", "255"))),
                            )
                    position_y = (box_y + box_height / 2.0) / max(1.0, canvas_height)
                    if len(visible_lines) > 1:
                        base = line.find("BaseProperties")
                        if base is not None and base.findtext("txBase") is not None:
                            # A multi-line legacy block stores a distinct
                            # baseline per TextLine; ChainProperty only bounds
                            # the whole block and would stack every line at its
                            # vertical centre.
                            position_y = (
                                float(base.findtext("txBase", "0"))
                                - raw_font_size * 0.45
                            ) / max(1.0, canvas_height)
                    result.append(
                        {
                            "text": text,
                            "font_name": font_name,
                            "font_size": raw_font_size,
                            "fill": fill,
                            "alignment": alignment,
                            "position": [
                                text_box_anchor_x(box_x, box_width, alignment)
                                / max(1.0, canvas_width),
                                position_y,
                            ],
                            "frame_size": [int(canvas_width), int(canvas_height)],
                        }
                    )
        except (TypeError, ValueError, binascii.Error) as exc:
            self.warn(
                "internal_title_decode_failed",
                "Premiere Internal Title could not be decoded.",
                str(project_item.get("name") or "Internal Title"),
                error=str(exc),
            )
        self._decoded_internal_titles[cache_key] = result
        return result

    def has_audio_stream(self, path: Path) -> bool:
        key = str(path)
        if key in self.audio_stream_probe:
            return self.audio_stream_probe[key]
        if self.args.dry_run and not path.exists():
            # Nested intermediates are only planned during a dry run, so there
            # is no file for ffprobe yet.  Treat their audio as unavailable in
            # the planned graph instead of aborting the entire dry run.
            self.audio_stream_probe[key] = False
            return False
        proc = subprocess.run(
            [
                self.args.ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=index",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        present = bool(json.loads(proc.stdout).get("streams") or [])
        self.audio_stream_probe[key] = present
        return present

    def detect_image_sequence(
        self, path: Path
    ) -> tuple[str, int, int] | None:
        """Return an FFmpeg pattern, first frame, and count for numbered stills."""
        if path.suffix.lower() not in STILL_EXTENSIONS or path.suffix.lower() == ".psd":
            return None
        match = re.fullmatch(r"(.*?)(\d+)", path.stem)
        if not match:
            return None
        prefix, digits = match.groups()
        width = len(digits)
        frame_pattern = re.compile(
            rf"^{re.escape(prefix)}(\d{{{width}}}){re.escape(path.suffix)}$",
            re.IGNORECASE,
        )
        frames: list[int] = []
        try:
            children = path.parent.iterdir()
            for child in children:
                child_match = frame_pattern.fullmatch(child.name)
                if child_match and child.is_file():
                    frames.append(int(child_match.group(1)))
        except OSError:
            return None
        # Two numbered design assets (for example Replace_me_01/02.png) are
        # overwhelmingly more common than a two-frame image sequence.  Require
        # at least three consecutive files before switching input semantics.
        if len(frames) < 3:
            return None
        frames.sort()
        first = int(digits)
        if first not in frames:
            return None
        if first != frames[0]:
            # Premiere names an image-sequence project item after the first file
            # of the run, so a reference to a later file (Shot_11.png beside
            # Shot_01..Shot_12.png) is one still out of a numbered design set,
            # not a sequence import.  The per-item check below cannot catch this
            # because a flattened single-sequence state only lists the stills
            # that sequence actually uses.
            return None
        if any(right != left + 1 for left, right in zip(frames, frames[1:])):
            return None
        candidate_names = {
            f"{prefix}{frame:0{width}d}{path.suffix}".casefold()
            for frame in frames
        }
        separately_imported = candidate_names & self._project_media_basenames
        if len(separately_imported) >= 3:
            # True Premiere image-sequence imports normally expose one project
            # item (the first frame), while numbered placeholders are exposed
            # as one project item per still.  Preserve the latter semantics.
            return None
        pattern = str(path.parent / f"{prefix}%0{width}d{path.suffix}")
        self.detected_image_sequences[str(path)] = {
            "pattern": pattern,
            "first_frame": first,
            "last_frame": frames[-1],
            "frame_count": len(frames),
        }
        return pattern, first, len(frames)

    @staticmethod
    def temporal_bezier_easing_expr(
        u: str,
        value0: float,
        value1: float,
        duration: float,
        curve0: dict[str, Any],
        curve1: dict[str, Any],
        samples: int = 16,
    ) -> str:
        """Approximate Adobe temporal Bezier timing from speed/influence handles.

        Adobe stores temporal handles as endpoint speed plus influence.  The
        influence controls the Bezier time coordinate, so using smoothstep (or
        using normalized time directly as the Bezier parameter) gives visibly
        wrong acceleration for high-influence handles.  Build a small lookup
        table by inverting the cubic time coordinate with bisection, then emit
        a piecewise-linear FFmpeg expression.  Sixteen intervals keep the
        expression usable inside per-pixel filters while matching the exported
        curve far more closely than smoothstep.
        """

        def number(source: dict[str, Any], key: str, default: float) -> float:
            try:
                result = float(source.get(key, default))
            except (TypeError, ValueError):
                return default
            return result if math.isfinite(result) else default

        def influence(source: dict[str, Any], key: str) -> float:
            result = number(source, key, 1.0 / 3.0)
            if result > 1.0:
                result /= 100.0
            return max(0.0, min(1.0, result))

        delta = value1 - value0
        if abs(delta) <= 1e-12 or duration <= 1e-12:
            return u
        out_influence = influence(curve0, "out_influence")
        in_influence = influence(curve1, "in_influence")
        x1 = out_influence
        x2 = 1.0 - in_influence
        out_speed = number(curve0, "out_velocity", 0.0)
        in_speed = number(curve1, "in_velocity", 0.0)
        y1 = out_speed * duration * out_influence / delta
        y2 = 1.0 - in_speed * duration * in_influence / delta

        def cubic(control1: float, control2: float, parameter: float) -> float:
            inverse = 1.0 - parameter
            return (
                3.0 * inverse * inverse * parameter * control1
                + 3.0 * inverse * parameter * parameter * control2
                + parameter * parameter * parameter
            )

        values: list[float] = []
        for sample_index in range(samples + 1):
            target_x = sample_index / samples
            low = 0.0
            high = 1.0
            for _iteration in range(28):
                parameter = (low + high) / 2.0
                if cubic(x1, x2, parameter) < target_x:
                    low = parameter
                else:
                    high = parameter
            parameter = (low + high) / 2.0
            values.append(cubic(y1, y2, parameter))

        expression = ff_number(values[-1])
        for sample_index in range(samples - 1, -1, -1):
            x0 = sample_index / samples
            x_end = (sample_index + 1) / samples
            y0 = values[sample_index]
            y_end = values[sample_index + 1]
            local = (
                f"max(0,min(1,(({u})-{ff_number(x0)})/"
                f"{ff_number(x_end - x0)}))"
            )
            segment = f"{ff_number(y0)}+({ff_number(y_end-y0)})*({local})"
            expression = f"if(lt(({u}),{ff_number(x_end)}),{segment},{expression})"
        return expression

    def interpolation_expr(
        self,
        prop: dict[str, Any] | None,
        default: float,
        location: str,
        vector_index: int | None = None,
        time_variable: str = "t",
        time_offset: float = 0.0,
    ) -> str:
        if not prop:
            return ff_number(default)
        raw_keyframes = prop.get("keyframes") or []
        points: list[tuple[float, float, dict[str, Any]]] = []
        for keyframe in raw_keyframes:
            raw_value = keyframe.get("value", default)
            if vector_index is not None:
                value = vector_component(raw_value, vector_index, default)
            else:
                try:
                    value = float(raw_value)
                except (TypeError, ValueError):
                    value = default
            curve = dict(keyframe.get("curve") or {})
            if vector_index is not None and isinstance(raw_value, (list, tuple)):
                curve["_vector_value"] = list(raw_value)
            points.append(
                (
                    seconds(keyframe.get("time")) - time_offset,
                    value,
                    curve,
                )
            )
        if not points:
            raw_value = prop.get("value", default)
            if vector_index is not None:
                return ff_number(vector_component(raw_value, vector_index, default))
            try:
                return ff_number(float(raw_value))
            except (TypeError, ValueError):
                return ff_number(default)
        points.sort(key=lambda item: item[0])
        if len(points) > 64:
            original_count = len(points)

            def simplify(
                source: list[tuple[float, float, dict[str, Any]]],
                tolerance: float,
            ) -> list[tuple[float, float, dict[str, Any]]]:
                keep = {0, len(source) - 1}
                stack = [(0, len(source) - 1)]
                while stack:
                    left, right = stack.pop()
                    t0, v0, _ = source[left]
                    t1, v1, _ = source[right]
                    if right <= left + 1 or t1 <= t0:
                        continue
                    maximum_error = -1.0
                    maximum_index = -1
                    for point_index in range(left + 1, right):
                        time, value, _curve = source[point_index]
                        ratio = (time - t0) / (t1 - t0)
                        predicted = v0 + (v1 - v0) * ratio
                        error = abs(value - predicted)
                        if error > maximum_error:
                            maximum_error = error
                            maximum_index = point_index
                    if maximum_error > tolerance and maximum_index >= 0:
                        keep.add(maximum_index)
                        stack.append((left, maximum_index))
                        stack.append((maximum_index, right))
                return [source[index] for index in sorted(keep)]

            value_range = max(value for _time, value, _curve in points) - min(
                value for _time, value, _curve in points
            )
            tolerance = max(1e-7, value_range * 1e-4)
            simplified = simplify(points, tolerance)
            while len(simplified) > 64:
                tolerance *= 2.0
                simplified = simplify(points, tolerance)
            points = simplified
            self.warn(
                "dense_keyframes_simplified",
                "Dense sampled keyframes were simplified to stay within FFmpeg expression limits.",
                location,
                original_points=original_count,
                simplified_points=len(points),
                maximum_value_error=tolerance,
            )
        if len(points) == 1:
            return ff_number(points[0][1])

        segment_expressions: list[str] = []
        for index in range(len(points) - 1):
            t0, v0, curve = points[index]
            t1, v1, next_curve = points[index + 1]
            if t1 <= t0:
                segment = ff_number(v1)
            else:
                interpolation = curve.get("interpolation")
                next_interpolation = next_curve.get("interpolation")
                # Premiere may store an ease only on the incoming side of the
                # destination keyframe.  In that form the source endpoint is
                # exported as linear (0) while the destination is temporal
                # Bezier (5); the segment is still Bezier and must use both
                # endpoint velocity/influence handles.
                if interpolation_code(interpolation) != 4 and (
                    interpolation_code(interpolation) == 5
                    or interpolation_code(next_interpolation) == 5
                ):
                    interpolation = 5
                elif interpolation is None:
                    interpolation = next_interpolation
                u = (
                    f"max(0,min(1,({time_variable}-{ff_number(t0)})/"
                    f"{ff_number(t1 - t0)}))"
                )
                interpolation = interpolation_code(interpolation)
                if isinstance(interpolation, str) and interpolation.isdigit():
                    interpolation = int(interpolation)
                # Exporter code 4 is treated as Hold and code 5 as temporal Bezier.
                if interpolation == 4:
                    segment = ff_number(v0)
                elif interpolation == 5:
                    eased = self.temporal_bezier_easing_expr(
                        u,
                        v0,
                        v1,
                        t1 - t0,
                        curve,
                        next_curve,
                    )
                    self.warn(
                        "bezier_velocity_influence_table",
                        "Bezier keyframe timing uses exported endpoint velocity/influence with a 16-interval lookup.",
                        location,
                    )
                    segment = (
                        f"{ff_number(v0)}+({ff_number(v1 - v0)})*({eased})"
                    )
                else:
                    if interpolation not in (None, 0, 1):
                        self.warn(
                            "unknown_interpolation",
                            "Unknown keyframe interpolation code is treated as linear.",
                            location,
                            interpolation=interpolation,
                        )
                    segment = f"{ff_number(v0)}+({ff_number(v1 - v0)})*({u})"
            segment_expressions.append(segment)

        # A linear chain of nested if() calls exceeds libavfilter's parser
        # depth for dense sampled animation.  Dispatch intervals with a
        # balanced tree: the emitted expression has the same values and
        # O(log N) nesting instead of O(N).
        leaves = segment_expressions + [ff_number(points[-1][1])]

        def dispatch(left: int, right: int) -> str:
            if right - left == 1:
                return leaves[left]
            middle = (left + right) // 2
            threshold = points[middle][0]
            return (
                f"if(lt({time_variable},{ff_number(threshold)}),"
                f"{dispatch(left, middle)},{dispatch(middle, right)})"
            )

        expression = dispatch(0, len(leaves))
        first_time, first_value, _first_curve = points[0]
        return (
            f"if(lt({time_variable},{ff_number(first_time)}),"
            f"{ff_number(first_value)},{expression})"
        )

    @staticmethod
    def quote_expr(expression: str) -> str:
        return "'" + expression.replace("\\", "\\\\").replace("'", "\\'") + "'"

    def scan_components(self, seq: dict[str, Any]) -> None:
        sequence_name = str(seq.get("name") or "")
        for track_kind in ("video_tracks", "audio_tracks"):
            for track in seq.get(track_kind) or []:
                for clip in track.get("clips") or []:
                    location = (
                        f"{sequence_name}/{track_kind}[{track.get('index')}]"
                        f"/{clip.get('name')}"
                    )
                    for comp in clip.get("components") or []:
                        match_name = str(comp.get("match_name") or "")
                        if match_name and match_name not in SUPPORTED_COMPONENTS:
                            self.warn(
                                "unsupported_component",
                                "Enabled component is not implemented and was ignored.",
                                location,
                                component=comp.get("display_name"),
                                match_name=match_name,
                            )
                    opacity = component(clip, "AE.ADBE Opacity")
                    blend_prop = indexed_prop(opacity, 1)
                    blend_value = prop_value(blend_prop, 18)
                    try:
                        blend_control = int(blend_value)
                    except (TypeError, ValueError):
                        blend_control = 18
                    if blend_control not in PREMIERE_BLEND_MODES and blend_control != 18:
                        self.warn(
                            "unsupported_blend_mode",
                            "Blend mode has no channel-wise FFmpeg equivalent and falls back to normal.",
                            location,
                            value=blend_value,
                        )

    def blend_mode_for_clip(
        self, clip: dict[str, Any], location: str
    ) -> tuple[str, str | None, str]:
        opacity = component(clip, "AE.ADBE Opacity")
        blend_prop = indexed_prop(opacity, 1)
        blend_value = prop_value(blend_prop, 18)
        if isinstance(blend_value, str):
            semantic_name = re.sub(r"[^a-z0-9]+", "_", blend_value.lower()).strip("_")
            named_mode = PREMIERE_BLEND_MODES_BY_NAME.get(semantic_name)
            if named_mode is not None:
                semantic, ffmpeg_mode, fidelity = named_mode
                if fidelity == "approximate":
                    self.warn(
                        "blend_mode_approximation",
                        "Premiere blend mode is mapped to the closest channel-wise FFmpeg mode.",
                        location,
                        value=blend_value,
                        semantic=semantic,
                        ffmpeg_mode=ffmpeg_mode,
                    )
                return named_mode
        try:
            control = int(blend_value)
        except (TypeError, ValueError):
            self.warn(
                "blend_mode_normal_fallback",
                "Unknown named blend mode is rendered with normal alpha compositing.",
                location,
                value=blend_value,
            )
            return "normal", None, "unsupported"
        mode = PREMIERE_BLEND_MODES.get(control)
        if mode is None:
            # Hue/Saturation/Color/Luminosity and Dissolve require separate
            # color-space/random-dither adapters.  Preserve the visible layer
            # with normal alpha compositing instead of silently dropping it.
            semantic = {
                6: "dissolve",
                10: "hue",
                21: "saturation",
                0: "color",
                16: "luminosity",
            }.get(control, f"unknown_{control}")
            self.warn(
                "blend_mode_normal_fallback",
                "Blend mode is rendered with normal alpha compositing.",
                location,
                control_value=control,
                semantic=semantic,
            )
            return semantic, None, "unsupported"
        semantic, ffmpeg_mode, fidelity = mode
        if fidelity == "approximate":
            self.warn(
                "blend_mode_approximation",
                "Premiere blend mode is mapped to the closest channel-wise FFmpeg mode.",
                location,
                control_value=control,
                semantic=semantic,
                ffmpeg_mode=ffmpeg_mode,
            )
        return semantic, ffmpeg_mode, fidelity

    @staticmethod
    def is_adjustment_layer_clip(clip: dict[str, Any]) -> bool:
        """Return whether a clip is Premiere's source-less Adjustment Layer.

        Motion Array exports expose the native generator as a video project
        item with no media path.  Its project-item name is stable even when
        the timeline clip itself is renamed to values such as ``FHD``.
        Nested sequences that merely happen to share the name are left alone.
        """

        project_item = clip.get("project_item") or {}
        explicit_flag = clip.get("is_adjustment_layer")
        if isinstance(explicit_flag, bool):
            return explicit_flag
        native_flag = clip.get("_renderer_pr_adjustment_layer")
        if isinstance(native_flag, bool):
            return native_flag
        if project_item.get("is_sequence") or project_item.get("media_path"):
            return False
        generated_type = str(project_item.get("generated_type") or "").strip().casefold()
        name = str(project_item.get("name") or clip.get("name") or "").strip().casefold()
        named_adjustment = generated_type == "adjustment_layer" or name in {
            "adjustment layer",
            "adjustment_layer",
            "调整图层",
        }
        if named_adjustment:
            return True
        return False

    def adjustment_motion_is_default(self, clip: dict[str, Any]) -> bool:
        motion = component(clip, "AE.ADBE Motion")
        if not motion:
            return True
        defaults: dict[int, Any] = {
            0: [0.5, 0.5],
            1: 100.0,
            2: 100.0,
            3: True,
            4: 0.0,
            5: [0.5, 0.5],
            6: 0.0,
            7: 0.0,
            8: 0.0,
            9: 0.0,
            10: 0.0,
        }
        for prop in motion.get("properties") or []:
            if prop.get("keyframes"):
                return False
            try:
                index = int(prop.get("index"))
            except (TypeError, ValueError):
                continue
            if index not in defaults:
                continue
            value = prop_value(prop, defaults[index])
            expected = defaults[index]
            if isinstance(expected, list):
                if any(
                    abs(vector_component(value, component_index, expected[component_index]) - expected[component_index])
                    > 1e-6
                    for component_index in range(len(expected))
                ):
                    return False
            elif isinstance(expected, bool):
                if bool(value) != expected:
                    return False
            else:
                try:
                    if abs(float(value) - float(expected)) > 1e-6:
                        return False
                except (TypeError, ValueError):
                    return False
        return True

    def apply_adjustment_layer(
        self,
        current: str,
        seq: dict[str, Any],
        track_index: int,
        clip_index: int,
        clip: dict[str, Any],
        width: int,
        height: int,
        render_duration: float,
        filters: list[str],
    ) -> str:
        """Apply one Adjustment Layer to the composite of every lower track."""

        sequence_name = str(seq.get("name") or "")
        location = f"{sequence_name}/V{track_index + 1}/{clip.get('name')}"
        clip_start = max(0.0, seconds(clip.get("start")))
        clip_end = min(render_duration, seconds(clip.get("end")))
        if clip_end <= clip_start:
            return current
        prefix = f"s{seq.get('index', 0)}t{track_index}a{clip_index}"
        base = f"{prefix}_base"
        effect_input = f"{prefix}_effect_input"
        filters.append(f"[{current}]split=2[{base}][{effect_input}]")

        time_offset = self.adjustment_keyframe_time_offset(clip, clip_start)
        effected, effected_width, effected_height, _base_scale = self.apply_effect_stack(
            effect_input,
            clip,
            filters,
            prefix,
            location,
            time_offset,
            width,
            height,
            width,
            height,
            render_duration,
            1.0,
        )
        if (effected_width, effected_height) != (width, height):
            normalized = f"{prefix}_normalized"
            filters.append(
                f"[{effected}]scale={width}:{height}:flags=lanczos,format=rgba[{normalized}]"
            )
            effected = normalized
            self.warn(
                "adjustment_layer_canvas_normalized",
                "An Adjustment Layer effect changed the canvas size; its result was normalized to the sequence frame.",
                location,
                effect_width=effected_width,
                effect_height=effected_height,
                sequence_width=width,
                sequence_height=height,
            )

        motion_mask: str | None = None
        if not self.adjustment_motion_is_default(clip):
            motion = component(clip, "AE.ADBE Motion")
            position_prop = indexed_prop(motion, 0)
            position_x = self.interpolation_expr(
                position_prop,
                0.5,
                f"{location}/position",
                vector_index=0,
                time_variable="t",
                time_offset=time_offset,
            )
            position_y = self.interpolation_expr(
                position_prop,
                0.5,
                f"{location}/position",
                vector_index=1,
                time_variable="t",
                time_offset=time_offset,
            )
            region_width = width
            region_height = height
            media_path = str((clip.get("project_item") or {}).get("media_path") or "")
            if media_path:
                try:
                    probe = self.probe(self.resolve_media(media_path))
                    sequence_frame = seq.get("frame_size") or {}
                    sequence_width = max(1, int(sequence_frame.get("width") or width))
                    sequence_height = max(1, int(sequence_frame.get("height") or height))
                    region_width = max(
                        1, int(round(float(probe.get("width") or sequence_width) * width / sequence_width))
                    )
                    region_height = max(
                        1, int(round(float(probe.get("height") or sequence_height) * height / sequence_height))
                    )
                except (FileNotFoundError, subprocess.SubprocessError, ValueError):
                    pass
            anchor_prop = indexed_prop(motion, 5)
            anchor_x = vector_component(prop_value(anchor_prop, [0.5, 0.5]), 0, 0.5)
            anchor_y = vector_component(prop_value(anchor_prop, [0.5, 0.5]), 1, 0.5)
            motion_source = f"{prefix}_motion_source"
            motion_canvas = f"{prefix}_motion_canvas"
            motion_layer = f"{prefix}_motion_layer"
            motion_mask = f"{prefix}_motion_mask"
            filters.append(
                f"color=c=white:s={region_width}x{region_height}:r={ff_number(self.args.fps)}:"
                f"d={ff_number(self.padded_filter_duration(render_duration))},"
                f"format=rgba[{motion_source}]"
            )
            filters.append(
                f"color=c=black@0:s={width}x{height}:r={ff_number(self.args.fps)}:"
                f"d={ff_number(self.padded_filter_duration(render_duration))},"
                f"format=rgba[{motion_canvas}]"
            )
            filters.append(
                f"[{motion_canvas}][{motion_source}]overlay="
                f"x={self.quote_expr(f'({position_x})*{width}-{ff_number(anchor_x * region_width)}')}:"
                f"y={self.quote_expr(f'({position_y})*{height}-{ff_number(anchor_y * region_height)}')}:"
                f"eof_action=pass:repeatlast=0:format=auto[{motion_layer}]"
            )
            filters.append(f"[{motion_layer}]alphaextract[{motion_mask}]")

            non_position_motion = any(
                indexed_prop(motion, index) is not None
                and (
                    (indexed_prop(motion, index) or {}).get("keyframes")
                    or prop_value(indexed_prop(motion, index), default) != default
                )
                for index, default in (
                    (1, 100.0),
                    (2, 100.0),
                    (3, True),
                    (4, 0.0),
                    (5, [0.5, 0.5]),
                    (6, 0.0),
                    (7, 0.0),
                    (8, 0.0),
                    (9, 0.0),
                    (10, 0.0),
                )
            )
            if non_position_motion:
                self.warn(
                    "adjustment_layer_non_position_motion_unsupported",
                    "Adjustment Layer position is applied, but its non-default scale/rotation/crop controls are not yet applied.",
                    location,
                )

        opacity_prop = indexed_prop(component(clip, "AE.ADBE Opacity"), 0)
        opacity_expr = self.interpolation_expr(
            opacity_prop,
            100.0,
            f"{location}/opacity",
            time_variable="T",
            time_offset=time_offset,
        )
        active = (
            f"gte(T,{ff_number(clip_start)})*lt(T,{ff_number(clip_end)})"
        )
        strength = f"({active})*max(0,min(1,({opacity_expr})/100))"
        semantic, ffmpeg_mode, fidelity = self.blend_mode_for_clip(
            clip, f"{location}/adjustment_blend"
        )
        output = f"{prefix}_output"
        if ffmpeg_mode is None and motion_mask is None:
            # An adjustment transforms the lower composite, including alpha.
            # Source-over would expose the original pixels removed by Crop.
            filters.append(
                f"[{base}][{effected}]blend=all_expr="
                f"{self.quote_expr(f'A*(1-({strength}))+B*({strength})')}[{output}]"
            )
        elif ffmpeg_mode is None:
            effected_rgb_source = f"{prefix}_effected_rgb_source"
            effected_alpha_source = f"{prefix}_effected_alpha_source"
            effected_alpha = f"{prefix}_effected_alpha"
            content_mask = f"{prefix}_content_mask"
            gated_rgb = f"{prefix}_gated_rgb"
            gated_mask = f"{prefix}_gated_mask"
            gated = f"{prefix}_gated"
            filters.append(
                f"[{effected}]format=rgba,split=2[{effected_rgb_source}]"
                f"[{effected_alpha_source}]"
            )
            filters.append(
                f"[{effected_rgb_source}]format=rgb24[{gated_rgb}]"
            )
            filters.append(
                f"[{effected_alpha_source}]alphaextract[{effected_alpha}]"
            )
            filters.append(
                f"[{motion_mask}][{effected_alpha}]blend=all_mode=multiply"
                f"[{content_mask}]"
            )
            filters.append(
                f"[{content_mask}]geq=lum={self.quote_expr(f'lum(X,Y)*({strength})')}"
                f"[{gated_mask}]"
            )
            filters.append(
                f"[{gated_rgb}][{gated_mask}]alphamerge[{gated}]"
            )
            filters.append(
                f"[{base}][{gated}]overlay=eof_action=pass:repeatlast=0:"
                f"format=auto[{output}]"
            )
        else:
            gated = f"{prefix}_gated"
            filters.append(
                f"[{effected}]format=rgba,geq="
                f"r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
                f"a={self.quote_expr(f'alpha(X,Y)*({strength})')}[{gated}]"
            )
            base_blend = f"{prefix}_blend_base"
            base_merge = f"{prefix}_merge_base"
            top_blend = f"{prefix}_blend_top"
            top_alpha_source = f"{prefix}_alpha_source"
            blended = f"{prefix}_rgb_full"
            blended_rgb = f"{prefix}_rgb"
            top_alpha = f"{prefix}_alpha"
            blended_rgba = f"{prefix}_rgba"
            filters.append(
                f"[{base}]format=rgba,split=2[{base_blend}][{base_merge}]"
            )
            filters.append(
                f"[{gated}]format=rgba,split=2[{top_blend}][{top_alpha_source}]"
            )
            filters.append(
                f"[{base_blend}][{top_blend}]blend=all_mode={ffmpeg_mode}[{blended}]"
            )
            filters.append(f"[{blended}]format=rgb24[{blended_rgb}]")
            filters.append(
                f"[{top_alpha_source}]format=rgba,alphaextract[{top_alpha}]"
            )
            filters.append(f"[{blended_rgb}][{top_alpha}]alphamerge[{blended_rgba}]")
            filters.append(
                f"[{base_merge}][{blended_rgba}]overlay=eof_action=pass:"
                f"repeatlast=0:format=auto[{output}]"
            )

        supported = [
            str(item.get("match_name") or "")
            for item in self._ordered_components(clip)
            if str(item.get("match_name") or "") in CUSTOM_PIXEL_EFFECTS
        ]
        unsupported = [
            str(item.get("match_name") or "")
            for item in self._ordered_components(clip)
            if str(item.get("match_name") or "")
            not in {"AE.ADBE Motion", "AE.ADBE Opacity", *CUSTOM_PIXEL_EFFECTS}
        ]
        self.adjustment_layers.append(
            {
                "sequence": sequence_name,
                "track_index": track_index,
                "clip_index": clip_index,
                "clip_name": clip.get("name"),
                "start_seconds": clip_start,
                "end_seconds": clip_end,
                "opacity_expression": opacity_expr,
                "blend_mode": semantic,
                "blend_fidelity": fidelity,
                "supported_effects": supported,
                "unsupported_effects": unsupported,
                "output_label": output,
            }
        )
        return output

    @staticmethod
    def adjustment_keyframe_time_offset(clip: dict[str, Any], clip_start: float) -> float:
        """Map Adjustment Layer source-clock keyframes onto sequence time."""

        source_baseline = seconds(clip.get("in_point"))
        keyframe_times = [
            seconds(keyframe.get("time"))
            for component_item in clip.get("components") or []
            for prop in component_item.get("properties") or []
            for keyframe in prop.get("keyframes") or []
        ]
        # Online tool calls retain Premiere's conventional 3600-second
        # keyframe clock even when a legacy simulated state normalized the
        # clip in-point to zero. Recover that baseline from the keyframes.
        if source_baseline < 60.0 and keyframe_times:
            earliest = min(keyframe_times)
            # Premiere's NTSC export/model rounding can put the first key at
            # 3599.9964 or 3599.96. Flooring that to hour zero freezes the
            # entire adjustment animation thousands of seconds in the future.
            if earliest >= 3599.0:
                source_baseline = math.floor((earliest + 1.0) / 3600.0) * 3600.0
        return source_baseline - clip_start

    def resolve_font(
        self, requested: str, location: str
    ) -> tuple[str | None, str]:
        family = requested or "sans-serif"
        pattern = fontconfig_pattern(family)
        if not hasattr(self, "font_resolutions"):
            self.font_resolutions = {}
        try:
            if not hasattr(self, "_font_resolver"):
                self._font_resolver = FontResolver(getattr(self, "media_root", None))
            face = self._font_resolver.resolve(family)
            if face is not None:
                self.font_resolutions[family] = {
                    "font_file": face["path"], "family": face["families"][0],
                    "style": face["styles"][0], "exact_face": True,
                }
                for key in ("version", "source_file", "source_sha256"):
                    if key in face:
                        self.font_resolutions[family][key] = face[key]
                if "compatibility_alias" in face:
                    self.font_resolutions[family]["compatibility_alias"] = face[
                        "compatibility_alias"
                    ]
                return face["path"], face["families"][0]
            proc = subprocess.run(
                [
                    "fc-match",
                    "-f",
                    "%{family}\\n%{file}\\n",
                    pattern,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            lines = proc.stdout.splitlines()
            resolved_family = lines[0].split(",")[0].strip() if lines else family
            font_file = lines[1].strip() if len(lines) > 1 else ""
            self.font_resolutions[family] = {
                "font_file": font_file, "family": resolved_family,
                "exact_face": False,
            }
            if family.lower() not in {"sans-serif", "serif", "monospace"}:
                self.warn(
                    "font_substitution",
                    "Exact Premiere font face is unavailable; fontconfig substituted it (family or style may differ).",
                    location,
                    requested=family,
                    resolved=resolved_family,
                    font_file=font_file,
                )
            return (font_file or None), resolved_family
        except (OSError, subprocess.CalledProcessError):
            self.warn(
                "font_resolution_failed",
                "Could not resolve the requested font; FFmpeg default font is used.",
                location,
                requested=family,
            )
            return None, family

    @staticmethod
    def premiere_color(value: Any, default: str = "ffffff") -> str:
        if isinstance(value, str):
            return value.lstrip("#")[:6] or default
        try:
            return f"{int(value) & 0xFFFFFF:06x}"
        except (TypeError, ValueError):
            return default

    @staticmethod
    def premiere_effect_color(
        value: Any, default: tuple[int, int, int]
    ) -> tuple[int, int, int]:
        """Decode Premiere's packed 16-bit-per-channel ARGB effect color."""
        if isinstance(value, str):
            text = value.strip().lstrip("#")
            if len(text) >= 6:
                try:
                    return tuple(int(text[index : index + 2], 16) for index in (0, 2, 4))
                except ValueError:
                    return default
        try:
            packed = int(value) & 0xFFFFFFFFFFFFFFFF
        except (TypeError, ValueError):
            return default
        if packed <= 0xFFFFFF:
            return ((packed >> 16) & 0xFF, (packed >> 8) & 0xFF, packed & 0xFF)
        words = [(packed >> shift) & 0xFFFF for shift in (48, 32, 16, 0)]
        return tuple(max(0, min(255, int(round(word / 257.0)))) for word in words[1:])

    @staticmethod
    def escape_drawtext(value: str) -> str:
        return (
            value.replace("\\", "\\\\")
            .replace(":", "\\:")
            # A backslash-escaped ASCII apostrophe can still terminate the
            # drawtext option inside a filter-complex script (for example
            # DON'T), corrupting the following scale filter.  The typographic
            # apostrophe is visually equivalent and parser-safe.
            .replace("'", "’")
            .replace("%", "\\%")
            .replace("[", "\\[")
            .replace("]", "\\]")
            .replace(",", "\\,")
            .replace("\n", "\\n")
        )

    def padded_filter_duration(self, duration: float) -> float:
        """Keep at least one source frame alive at exact frame boundaries."""
        return float(duration) + 1.0 / max(float(self.args.fps), 1e-6)

    def generated_graphic(
        self,
        clip: dict[str, Any],
        width: int,
        height: int,
        duration: float,
        label_prefix: str,
        filters: list[str],
        location: str,
        time_offset: float = 0.0,
    ) -> tuple[str, int, int]:
        current = f"{label_prefix}_graphic0"
        filters.append(
            f"color=c=black@0.0:s={width}x{height}:r={ff_number(self.args.fps)}:"
            f"d={ff_number(self.padded_filter_duration(duration))},format=rgba[{current}]"
        )
        text_index = 0
        for comp_item in clip.get("components") or []:
            if comp_item.get("match_name") != "AE.ADBE Text":
                continue
            props = properties(comp_item)
            source = props[0].get("value") if props else None
            if not isinstance(source, dict):
                continue
            text = str(source.get("text") or "")
            if not text:
                continue
            font_name = str(generated_text_style_value(source, "font_name", "sans-serif"))
            font_size = float(generated_text_style_value(source, "font_size", 50))
            fill = self.premiere_color(
                generated_text_style_value(source, "fill_color", 0xFFFFFF), "ffffff"
            )
            stroke_visible = bool(
                generated_text_style_value(source, "stroke_visible", False)
            )
            stroke_color = self.premiere_color(
                generated_text_style_value(source, "stroke_color", 0xFFFFFF), "ffffff"
            )
            stroke_width = float(
                generated_text_style_value(source, "stroke_width", 0)
            )
            transform_group = props[1] if len(props) > 1 else {}
            position_prop, scale_prop, opacity_prop, anchor_prop = (
                text_transform_properties(transform_group)
            )
            px = self.interpolation_expr(
                position_prop, 0.5, f"{location}/text[{text_index}]/position",
                vector_index=0, time_variable="t", time_offset=time_offset,
            )
            py = self.interpolation_expr(
                position_prop, 0.5, f"{location}/text[{text_index}]/position",
                vector_index=1, time_variable="t", time_offset=time_offset,
            )
            text_scale = self.interpolation_expr(
                scale_prop, 100.0, f"{location}/text[{text_index}]/scale",
                time_variable="t", time_offset=time_offset,
            )
            text_opacity = self.interpolation_expr(
                opacity_prop, 100.0, f"{location}/text[{text_index}]/opacity",
                time_variable="t", time_offset=time_offset,
            )
            alignment = str(source.get("alignment") or "")
            mode = source.get("text_mode") or (source.get("inferred_layout") or {}).get("text_mode")
            if mode in {'point_text','box_text'}:
                text_anchor_x = self.interpolation_expr(
                    anchor_prop,0.0,f'{location}/text[{text_index}]/anchor',
                    vector_index=0,time_variable='t',time_offset=time_offset)
                px = f'(({px})-({text_anchor_x})*({text_scale})/100)'
            bounds = source.get("bounds") or {}
            clip_frame = clip.get("frame_size") or {}
            clip_frame_width = max(1, int(clip_frame.get("width") or width))
            try:
                box_width = float(bounds.get("width") or 0) / clip_frame_width
            except (TypeError, ValueError):
                box_width = 0.0
            if alignment == "center":
                anchor_x = f"({px})+{ff_number(box_width / 2.0)}"
            elif alignment in {"right", "right_align"}:
                anchor_x = f"({px})+{ff_number(box_width)}"
            else:
                anchor_x = px
            if alignment == "center":
                x_expr = f"({anchor_x})*w-text_w/2"
            elif alignment in {"right", "right_align"}:
                x_expr = f"({anchor_x})*w-text_w"
            else:
                x_expr = f"({anchor_x})*w"
            if mode in {"point_text", "box_text"}:
                anchor_y = self.interpolation_expr(
                    anchor_prop, 0.0, f"{location}/text[{text_index}]/anchor",
                    vector_index=1, time_variable="t", time_offset=time_offset,
                )
                y_expr = f"(({py})-({anchor_y})*({text_scale})/100)*h"
                if mode == "point_text" and component(clip, "AE.ADBE Graphic Group") is not None:
                    y_expr += "-ascent"
            else:
                y_expr = f"({py})*h-text_h/2"
            font_file, _ = self.resolve_font(font_name, f"{location}/text[{text_index}]")
            clip_frame_height = max(1, int(clip_frame.get("height") or height))
            # Text point size follows the sequence's vertical scale.  Using
            # raster width here over-scales titles in anamorphic sequences
            # such as 1440x1080 with 4:3 pixels.
            font_proxy = height / clip_frame_height
            scaled_font_size = max(1.0, font_size * font_proxy)
            font_size_expr = f"max(1,{ff_number(scaled_font_size)}*({text_scale})/100)"
            alpha_expr = f"max(0,min(1,({text_opacity})/100))"
            text_option=f"text='{self.escape_drawtext(text)}'"
            if mode=='box_text' and font_file and box_width>0:
                initial_scale=float(prop_value(scale_prop,100.0))/100
                wrapped=wrap_box_text(text,font_file,scaled_font_size*initial_scale,
                                      box_width*width*initial_scale)
                text_file=self.output_dir/f'{label_prefix}_text{text_index}.txt'
                text_file.write_text(wrapped,encoding='utf-8')
                text_option=f"textfile='{self.escape_drawtext(str(text_file))}'"
                if (scale_prop or {}).get('keyframes'):
                    self.warn('animated_text_box_wrap_static',
                        'Animated text-box wrapping uses its initial scale.',location)
            options = [
                text_option,
                "expansion=none",
                f"fontsize={self.quote_expr(font_size_expr)}",
                f"fontcolor=0x{fill}",
                f"alpha={self.quote_expr(alpha_expr)}",
                f"x={self.quote_expr(x_expr)}",
                f"y={self.quote_expr(y_expr)}",
            ]
            if font_file:
                options.append(f"fontfile='{self.escape_drawtext(font_file)}'")
            if stroke_visible and stroke_width > 0:
                options.extend(
                    [
                        f"bordercolor=0x{stroke_color}",
                        f"borderw={max(1, int(round(stroke_width * width / 3840)))}",
                    ]
                )
            next_label = f"{label_prefix}_graphic{text_index + 1}"
            filters.append(f"[{current}]drawtext=" + ":".join(options) + f"[{next_label}]")
            current = next_label
            text_index += 1
            self.warn(
                "essential_graphics_text_approximation",
                "Essential Graphics text metrics/layout are approximated with drawtext.",
                f"{location}/text[{text_index - 1}]",
            )
        return current, width, height

    def normalize_malformed_png_still(self, path: Path) -> Path:
        """Re-encode malformed standalone PNGs without touching source media.

        Some MotionArray PNGs can be decoded once by tolerant readers but carry
        extra bytes after the first ``IEND``. FFmpeg's image2 ``-loop 1`` then
        treats those bytes as a second image and fails with ``Invalid PNG
        signature``. Image sequences do not use this path; only standalone
        stills are normalized into the render output directory.

        The check walks chunks from the signature and requires the first
        ``IEND`` to land exactly on EOF. Inspecting only the file tail is not
        enough: a still whose junk tail is itself the end of an older, larger
        PNG ends with a well-formed ``IEND`` and would be mistaken for healthy.
        """
        key = str(path)
        cache = getattr(self, "_normalized_still_inputs", None)
        if cache is None:
            cache = {}
            self._normalized_still_inputs = cache
        cached = cache.get(key)
        if cached is not None:
            return cached
        cache[key] = path
        if path.suffix.lower() != ".png":
            return path
        try:
            data = path.read_bytes()
        except OSError:
            return path
        if png_first_iend_end(data) == len(data):
            return path

        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
        normalized = self.output_dir / (
            f"normalized_still_{slug(path.stem)}_{digest}.png"
        )
        try:
            from PIL import Image

            with Image.open(path) as image:
                image.load()
                save_kwargs: dict[str, Any] = {}
                icc_profile = image.info.get("icc_profile")
                if icc_profile:
                    save_kwargs["icc_profile"] = icc_profile
                image.save(normalized, format="PNG", **save_kwargs)
        except Exception as error:  # noqa: BLE001
            self.warn(
                "malformed_png_still_normalization_failed",
                "A malformed standalone PNG could not be normalized before "
                "FFmpeg looped decoding.",
                str(path),
                error=f"{type(error).__name__}: {error}",
            )
            return path
        cache[key] = normalized
        self.warn(
            "malformed_png_still_reencoded",
            "A malformed standalone PNG was losslessly re-encoded into the "
            "render output directory for reliable looped decoding.",
            str(path),
            normalized_path=str(normalized),
        )
        return normalized

    def add_input(
        self,
        argv: list[str],
        path: Path,
        duration: float,
        in_point: float,
        is_still: bool,
        image_sequence: tuple[str, int, int] | None = None,
        image_sequence_fps: float | None = None,
    ) -> int:
        index = sum(1 for item in argv if item == "-i")
        # -threads is a per-input/per-output codec option, NOT a global cap.
        # Repeat it for each decoder; the prefix only limits the first input.
        codec_threads = int(getattr(self.args, 'ffmpeg_threads', 0) or 0)
        if codec_threads > 0:
            argv.extend(['-threads', str(codec_threads)])
        if image_sequence:
            pattern, first_frame, frame_count = image_sequence
            source_fps = image_sequence_fps or self.args.fps
            frame_offset = max(0, int(round(in_point * source_fps)))
            if frame_offset >= frame_count:
                self.warn(
                    "image_sequence_inpoint_reset",
                    "Image-sequence in-point was outside the available frames; "
                    "playback was reset to the first frame.",
                    str(path),
                    requested_frame_offset=frame_offset,
                    available_frame_count=frame_count,
                )
                frame_offset = 0
            start_number = first_frame + frame_offset
            argv.extend(
                [
                    "-framerate",
                    ff_number(source_fps),
                    "-start_number",
                    str(start_number),
                    "-t",
                    ff_number(duration),
                    "-i",
                    pattern,
                ]
            )
        elif is_still:
            path = self.normalize_malformed_png_still(path)
            if path.suffix.lower() == ".gif":
                # ``-loop`` is an image2 demuxer option and FFmpeg rejects it
                # for GIF inputs with "Option loop not found".  GIF is a
                # timed/possibly animated stream, so repeat the whole stream
                # to cover Premiere clip durations longer than one GIF cycle.
                argv.extend(
                    [
                        "-stream_loop",
                        "-1",
                        "-t",
                        ff_number(duration),
                        "-i",
                        str(path),
                    ]
                )
            else:
                argv.extend(
                    [
                        "-loop",
                        "1",
                        "-framerate",
                        ff_number(self.args.fps),
                        "-t",
                        ff_number(duration),
                        "-i",
                        str(path),
                    ]
                )
        else:
            if in_point > 0:
                argv.extend(["-ss", ff_number(in_point)])
            argv.extend(["-t", ff_number(duration), "-i", str(path)])
        return index

    @staticmethod
    def _ordered_components(clip: dict[str, Any]) -> list[dict[str, Any]]:
        components = [
            item for item in clip.get("components") or [] if isinstance(item, dict)
        ]

        def sort_key(entry: tuple[int, dict[str, Any]]) -> tuple[int, str]:
            ordinal, item = entry
            try:
                index = int(item.get("index", -1))
            except (TypeError, ValueError):
                index = -1
            if index < 0:
                alias = str(item.get("component_alias") or "")
                alias_match = re.match(r"^component:[^:]+:(-?\d+):", alias)
                if alias_match:
                    index = int(alias_match.group(1))
            if index < 0:
                # Tool-call reconstructed states do not always carry the
                # exported component index. Their component array retains the
                # original Premiere order, so its ordinal is the faithful
                # fallback. Sorting by match name would incorrectly put Crop
                # before a later Transform and move the reveal window.
                index = ordinal
            # Premiere's exported component array is opposite to the pixel
            # evaluation order for custom effects.  A higher component index
            # feeds the next lower one (for example Ramp index 3 must run
            # before Drop Shadow index 2).
            return -index, str(item.get("match_name") or "")

        return [item for _, item in sorted(enumerate(components), key=sort_key)]

    def apply_ae_crop(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
    ) -> str:
        props = properties(comp)
        if not all(indexed_prop(comp, index) for index in range(4)):
            self.warn("invalid_crop_schema", "Crop properties are incomplete.", location)
            self.record_effect(comp, location, "unsupported")
            return current
        values = [
            self.interpolation_expr(
                indexed_prop(comp, index),
                0.0,
                f"{location}/edge[{index}]",
                time_variable="T",
                time_offset=time_offset,
            )
            for index in range(4)
        ]
        left, top, right, bottom = [f"max(0,min(99,({value})))" for value in values]
        feather_prop = indexed_prop(comp, 5)
        feather = self.interpolation_expr(
            feather_prop,
            0.0,
            f"{location}/feather",
            time_variable="T",
            time_offset=time_offset,
        )
        left_px = f"W*({left})/100"
        top_px = f"H*({top})/100"
        right_px = f"W*(1-({right})/100)"
        bottom_px = f"H*(1-({bottom})/100)"
        inside = (
            f"gte(X,{left_px})*lt(X,{right_px})*"
            f"gte(Y,{top_px})*lt(Y,{bottom_px})"
        )
        edge_distance = (
            f"min(min(X-({left_px}),({right_px})-X),"
            f"min(Y-({top_px}),({bottom_px})-Y))"
        )
        feather_px = f"max(0,({feather})*{ff_number(self.proxy_scale)})"
        soft_mask = (
            f"max(0,min(1,({edge_distance})/max(0.000001,{feather_px})+0.5))"
        )
        alpha = (
            f"alpha(X,Y)*if(lte({feather_px},0.000001),({inside}),({soft_mask}))"
        )
        output = f"{prefix}_crop"
        filters.append(
            f"[{current}]geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
            f"a={self.quote_expr(alpha)}[{output}]"
        )
        fidelity = "calibrated" if any(abs(v) > 1e-9 for v in keyframe_values(feather_prop, 0.0)) else "exact"
        self.record_effect(comp, location, fidelity, adapter="alpha_crop")
        return output

    def apply_block_dissolve(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
    ) -> str:
        completion = self.interpolation_expr(
            indexed_prop(comp, 0), 0.0, f"{location}/completion",
            time_variable="T", time_offset=time_offset,
        )
        width = self.interpolation_expr(
            indexed_prop(comp, 1), 10.0, f"{location}/width",
            time_variable="T", time_offset=time_offset,
        )
        height = self.interpolation_expr(
            indexed_prop(comp, 2), 10.0, f"{location}/height",
            time_variable="T", time_offset=time_offset,
        )
        block_width = f"max(1,({width})*{ff_number(self.proxy_scale)})"
        block_height = f"max(1,({height})*{ff_number(self.proxy_scale)})"
        block_x = f"floor(X/({block_width}))"
        block_y = f"floor(Y/({block_height}))"
        random_value = (
            "mod(abs(sin("
            f"(({block_x})+0.5)*12.9898+(({block_y})+0.5)*78.233"
            ")*43758.5453),1)"
        )
        amount = f"max(0,min(1,({completion})/100))"
        visible = f"gte(({random_value}),({amount}))"
        output = f"{prefix}_block"
        filters.append(
            f"[{current}]geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
            f"a={self.quote_expr(f'alpha(X,Y)*({visible})')}[{output}]"
        )
        self.warn(
            "block_dissolve_pattern_approximation",
            "Premiere's random block order is approximated with a deterministic hash.",
            location,
        )
        if any(abs(v) > 1e-9 for v in keyframe_values(indexed_prop(comp, 3), 0.0)):
            self.warn(
                "block_dissolve_feather_unsupported",
                "Block Dissolve feather is not reproduced.",
                f"{location}/feather",
            )
        self.record_effect(comp, location, "approximate", adapter="block_alpha_hash")
        return output

    def apply_tint(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
    ) -> str:
        if self.args.skip_tint:
            self.warn(
                "tint_skipped_by_cli",
                "Tint was explicitly skipped by CLI.",
                location,
            )
            self.record_effect(comp, location, "unsupported", skipped=True)
            return current
        black_prop = indexed_prop(comp, 0)
        white_prop = indexed_prop(comp, 1)
        for index, prop in enumerate((black_prop, white_prop)):
            if (prop or {}).get("keyframes"):
                self.warn(
                    "dynamic_tint_color_first_value",
                    "Keyframed Tint colors use their first value.",
                    f"{location}/color[{index}]",
                )
        black = self.premiere_effect_color(
            prop_value(black_prop, 0xFF00000000000000), (0, 0, 0)
        )
        white = self.premiere_effect_color(
            prop_value(white_prop, 0xFF00FF00FF00FF00), (255, 255, 255)
        )
        amount = self.interpolation_expr(
            indexed_prop(comp, 2), 100.0, f"{location}/amount",
            time_variable="T", time_offset=time_offset,
        )
        mix = f"max(0,min(1,({amount})/100))"
        # Premiere's legacy Tint operates on gamma-encoded Rec.601 luma.
        luma = "(0.299*r(X,Y)+0.587*g(X,Y)+0.114*b(X,Y))/255"
        channels: list[str] = []
        for accessor, low, high in zip(("r", "g", "b"), black, white):
            mapped = f"{low}+({high - low})*({luma})"
            channels.append(f"{accessor}(X,Y)*(1-({mix}))+({mapped})*({mix})")
        output = f"{prefix}_tint"
        filters.append(
            f"[{current}]geq=r={self.quote_expr(channels[0])}:"
            f"g={self.quote_expr(channels[1])}:b={self.quote_expr(channels[2])}:"
            f"a='alpha(X,Y)'[{output}]"
        )
        fidelity = "approximate" if any((p or {}).get("keyframes") for p in (black_prop, white_prop)) else "calibrated"
        self.record_effect(comp, location, fidelity, adapter="rec601_luma_map")
        return output

    def apply_ramp(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
    ) -> str:
        for index in (1, 3):
            if (indexed_prop(comp, index) or {}).get("keyframes"):
                self.warn(
                    "dynamic_ramp_color_first_value",
                    "Keyframed Gradient Ramp colors use their first value.",
                    f"{location}/color[{index}]",
                )
        start_color = self.premiere_effect_color(
            prop_value(indexed_prop(comp, 1), "#000000"), (0, 0, 0)
        )
        end_color = self.premiere_effect_color(
            prop_value(indexed_prop(comp, 3), "#FFFFFF"), (255, 255, 255)
        )
        start_x = self.interpolation_expr(
            indexed_prop(comp, 0), 0.5, f"{location}/start", vector_index=0,
            time_variable="T", time_offset=time_offset,
        )
        start_y = self.interpolation_expr(
            indexed_prop(comp, 0), 0.0, f"{location}/start", vector_index=1,
            time_variable="T", time_offset=time_offset,
        )
        end_x = self.interpolation_expr(
            indexed_prop(comp, 2), 0.5, f"{location}/end", vector_index=0,
            time_variable="T", time_offset=time_offset,
        )
        end_y = self.interpolation_expr(
            indexed_prop(comp, 2), 1.0, f"{location}/end", vector_index=1,
            time_variable="T", time_offset=time_offset,
        )
        try:
            shape = int(prop_value(indexed_prop(comp, 4), 0))
        except (TypeError, ValueError):
            shape = 0
        scatter = self.interpolation_expr(
            indexed_prop(comp, 5), 0.0, f"{location}/scatter",
            time_variable="T", time_offset=time_offset,
        )
        scatter_values = keyframe_values(indexed_prop(comp, 5), 0.0)
        blend_prop = indexed_prop(comp, 6)
        blend_values = keyframe_values(blend_prop, 0.0)
        if blend_values and all(abs(value - 100.0) <= 1e-9 for value in blend_values):
            self.record_effect(
                comp, location, "exact", adapter="gradient_geq", no_op=True
            )
            return current
        blend = self.interpolation_expr(
            blend_prop, 0.0, f"{location}/blend",
            time_variable="T", time_offset=time_offset,
        )
        dx = f"(({end_x})-({start_x}))*W"
        dy = f"(({end_y})-({start_y}))*H"
        px = f"X-({start_x})*W"
        py = f"Y-({start_y})*H"
        denominator = f"max(0.000001,({dx})*({dx})+({dy})*({dy}))"
        if shape == 1:
            position = (
                f"max(0,min(1,sqrt(({px})*({px})+({py})*({py}))/"
                f"sqrt({denominator})))"
            )
        else:
            if shape != 0:
                self.warn("unknown_ramp_shape", "Ramp shape is treated as linear.", location, value=shape)
            position = f"max(0,min(1,(({px})*({dx})+({py})*({dy}))/({denominator})))"
        has_scatter = any(abs(value) > 1e-9 for value in scatter_values)
        if has_scatter:
            random_value = "mod(abs(sin((X+0.5)*12.9898+(Y+0.5)*78.233)*43758.5453),1)-0.5"
            scattered_position = (
                f"max(0,min(1,({position})+({random_value})*max(0,({scatter}))/255))"
            )
        else:
            # Avoid evaluating the deterministic sin/hash once per channel and
            # pixel when Scatter is statically zero.
            scattered_position = position
        blend_is_zero = bool(blend_values) and all(
            abs(value) <= 1e-9 for value in blend_values
        )
        ramp_mix = "1" if blend_is_zero else f"1-max(0,min(1,({blend})/100))"
        channels: list[str] = []
        for accessor, low, high in zip(("r", "g", "b"), start_color, end_color):
            mapped = f"{low}+({high - low})*({scattered_position})"
            channels.append(
                mapped
                if blend_is_zero
                else f"{accessor}(X,Y)*(1-({ramp_mix}))+({mapped})*({ramp_mix})"
            )
        output = f"{prefix}_ramp"
        filters.append(
            f"[{current}]geq=r={self.quote_expr(channels[0])}:"
            f"g={self.quote_expr(channels[1])}:b={self.quote_expr(channels[2])}:"
            f"a='alpha(X,Y)'[{output}]"
        )
        if has_scatter:
            self.warn(
                "ramp_scatter_approximation",
                "Ramp scatter uses a deterministic FFmpeg hash instead of Premiere's noise pattern.",
                f"{location}/scatter",
            )
        self.record_effect(comp, location, "approximate" if has_scatter else "calibrated", adapter="gradient_geq")
        return output

    def apply_blur(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
        base_scale: float,
    ) -> str:
        amount_prop = indexed_prop(comp, 0)
        dimension_prop = indexed_prop(comp, 1)
        try:
            dimensions = int(prop_value(dimension_prop, 0))
        except (TypeError, ValueError):
            dimensions = 0
        if (dimension_prop or {}).get("keyframes"):
            self.warn(
                "dynamic_blur_dimensions_first_value",
                "Keyframed blur dimensions use their first value.",
                f"{location}/dimensions",
            )
        raw_values = [max(0.0, value) for value in keyframe_values(amount_prop, 0.0)]
        max_amount = max(raw_values, default=0.0)
        pixel_ratio = self.proxy_scale / max(1e-9, base_scale)

        def blur_filter(label_in: str, label_out: str, amount: float) -> None:
            # Premiere's legacy blur amount is closer to a radius than a
            # Gaussian sigma.  The 0.30 factor is calibrated on exported probes.
            sigma = max(0.01, amount * pixel_ratio * 0.30)
            if dimensions == 1:
                option = f"sigma={ff_number(sigma)}:sigmaV=0.01"
            elif dimensions == 2:
                option = f"sigma=0.01:sigmaV={ff_number(sigma)}"
            else:
                option = f"sigma={ff_number(sigma)}:sigmaV={ff_number(sigma)}"
            filters.append(f"[{label_in}]gblur={option}:steps=2:planes=15[{label_out}]")

        keyframes = (amount_prop or {}).get("keyframes") or []
        if not keyframes:
            amount = max(0.0, float(prop_value(amount_prop, 0.0) or 0.0))
            if amount <= 1e-9:
                self.record_effect(comp, location, "exact", adapter="gblur", no_op=True)
                return current
            output = f"{prefix}_blur"
            blur_filter(current, output, amount)
            self.record_effect(
                comp, location, "calibrated", adapter="gblur",
                amount_to_sigma=0.30, dimensions=dimensions,
            )
            return output

        if max_amount <= 1e-9:
            self.record_effect(comp, location, "exact", adapter="gblur", no_op=True)
            return current

        # gblur accepts runtime commands but not a per-frame expression in
        # FFmpeg 4.4.  Interpolate between four pre-blurred levels so animation
        # remains continuous and deterministic without an external command pipe.
        levels = [0.0, max_amount / 3.0, max_amount * 2.0 / 3.0, max_amount]
        branches = [f"{prefix}_blur_src{index}" for index in range(len(levels))]
        filters.append(
            f"[{current}]split={len(branches)}" + "".join(f"[{item}]" for item in branches)
        )
        level_labels = [branches[0]]
        for index, amount in enumerate(levels[1:], start=1):
            output = f"{prefix}_blur_level{index}"
            blur_filter(branches[index], output, amount)
            level_labels.append(output)
        amount_expr = self.interpolation_expr(
            amount_prop, 0.0, f"{location}/amount",
            time_variable="T", time_offset=time_offset,
        )
        result = level_labels[0]
        for index in range(1, len(levels)):
            low = levels[index - 1]
            high = levels[index]
            weight = f"max(0,min(1,(({amount_expr})-{ff_number(low)})/{ff_number(high-low)}))"
            output = f"{prefix}_blur_mix{index}"
            filters.append(
                f"[{result}][{level_labels[index]}]blend="
                f"all_expr={self.quote_expr(f'A*(1-({weight}))+B*({weight})')}[{output}]"
            )
            result = output
        self.warn(
            "dynamic_blur_level_interpolation",
            "Animated blur is interpolated between four calibrated Gaussian levels.",
            location,
            maximum_amount=max_amount,
        )
        self.record_effect(
            comp, location, "approximate", adapter="four_level_gblur",
            amount_to_sigma=0.30, dimensions=dimensions,
        )
        return result

    def apply_offset(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
    ) -> str:
        center_prop = indexed_prop(comp, 0)
        center_x = self.interpolation_expr(
            center_prop, 0.5, f"{location}/center", vector_index=0,
            time_variable="T", time_offset=time_offset,
        )
        center_y = self.interpolation_expr(
            center_prop, 0.5, f"{location}/center", vector_index=1,
            time_variable="T", time_offset=time_offset,
        )
        blend = self.interpolation_expr(
            indexed_prop(comp, 1), 0.0, f"{location}/blend",
            time_variable="T", time_offset=time_offset,
        )
        source_x = f"mod(mod(X-(({center_x})-0.5)*W,W)+W,W)"
        source_y = f"mod(mod(Y-(({center_y})-0.5)*H,H)+H,H)"
        mix = f"1-max(0,min(1,({blend})/100))"
        channels = [
            f"{channel}(X,Y)*(1-({mix}))+{channel}({source_x},{source_y})*({mix})"
            for channel in ("r", "g", "b")
        ]
        alpha = f"alpha(X,Y)*(1-({mix}))+alpha({source_x},{source_y})*({mix})"
        output = f"{prefix}_offset"
        filters.append(
            f"[{current}]geq=r={self.quote_expr(channels[0])}:"
            f"g={self.quote_expr(channels[1])}:b={self.quote_expr(channels[2])}:"
            f"a={self.quote_expr(alpha)}[{output}]"
        )
        self.record_effect(comp, location, "calibrated", adapter="wrapped_geq")
        return output

    def apply_invert(
        self, current: str, comp: dict[str, Any], filters: list[str],
        prefix: str, location: str, time_offset: float,
    ) -> str:
        blend = self.interpolation_expr(
            indexed_prop(comp, 1), 0.0, f"{location}/blend",
            time_variable="T", time_offset=time_offset,
        )
        output = f"{prefix}_invert"
        filters.append(
            f"[{current}]format=rgba,geq="
            f"r={self.quote_expr(f'r(X,Y)*({blend})/100+(255-r(X,Y))*(1-({blend})/100)')}:"
            f"g={self.quote_expr(f'g(X,Y)*({blend})/100+(255-g(X,Y))*(1-({blend})/100)')}:"
            f"b={self.quote_expr(f'b(X,Y)*({blend})/100+(255-b(X,Y))*(1-({blend})/100)')}:"
            "a='alpha(X,Y)'"
            f"[{output}]"
        )
        self.record_effect(comp, location, "calibrated", adapter="rgb_invert")
        return output

    def apply_noise(
        self, current: str, comp: dict[str, Any], filters: list[str],
        prefix: str, location: str, time_offset: float,
    ) -> str:
        amount = max(0.0, float(prop_value(indexed_prop(comp, 0), 0.0) or 0.0))
        output = f"{prefix}_noise"
        if amount <= 0:
            self.record_effect(comp, location, "exact", adapter="noise", no_op=True)
            return current
        filters.append(
            f"[{current}]noise=alls={ff_number(amount)}:allf=t+u,"
            f"format=rgba[{output}]"
        )
        self.record_effect(comp, location, "approximate", adapter="ffmpeg_noise")
        return output

    def apply_motion_blur(
        self, current: str, comp: dict[str, Any], filters: list[str],
        prefix: str, location: str, time_offset: float,
    ) -> str:
        amount = indexed_prop(comp, 1)
        direction_prop = indexed_prop(comp, 0)
        direction = float(prop_value(direction_prop, 0.0) or 0.0) % 180.0
        dimensions = 0
        if not (direction_prop or {}).get("keyframes"):
            if math.isclose(direction, 0.0, abs_tol=1e-6):
                dimensions = 2  # Premiere 0 degrees is vertical.
            elif math.isclose(direction, 90.0, abs_tol=1e-6):
                dimensions = 1
        blur_component = dict(comp)
        blur_component["properties"] = [
            dict(amount or {"value": 0.0}, index=0),
            {"index": 1, "value": dimensions},
        ]
        if dimensions == 0:
            # A directional kernel, not isotropic blur. Keep the calibrated
            # axis-aligned path below unchanged. Work in premultiplied RGBA so
            # hidden RGB in transparent pixels cannot bleed into the trail.
            length = self.interpolation_expr(amount, 0, f"{location}/length",
                time_variable="T", time_offset=time_offset)
            angle = self.interpolation_expr(direction_prop, 0, f"{location}/direction",
                time_variable="T", time_offset=time_offset)
            maximum = max(keyframe_values(amount, 0)) * self.proxy_scale
            if maximum <= 0:
                self.record_effect(comp, location, "exact", adapter="directional_taps", no_op=True)
                return current
            taps = min(65, max(3, int(math.ceil(maximum)) | 1))
            # geq expressions have per-plane, per-slice registers. Evaluate
            # animated length/angle once per scanline, not once per tap/pixel.
            extent = f"max(0,({length}))*{ff_number(self.proxy_scale)}"
            init = (f"if(eq(X,0),st(0,({extent})*sin(({angle})*PI/180));"
                    f"st(1,({extent})*cos(({angle})*PI/180)),0);")
            channels = []
            for channel in ("r", "g", "b", "alpha"):
                samples = []
                for i in range(taps):
                    distance = ff_number(i / (taps - 1) - .5)
                    x = f"clip(X+({distance})*ld(0),0,W-1)"
                    y = f"clip(Y+({distance})*ld(1),0,H-1)"
                    samples.append(f"{channel}({x},{y})")
                channels.append(self.quote_expr(init +
                    f"if(lte(abs(ld(0))+abs(ld(1)),.000001),{channel}(X,Y),({' + '.join(samples)})/{taps})"))
            output = f"{prefix}_directional"
            filters.append(f"[{current}]format=gbrap,premultiply=inplace=1,"
                f"geq=r={channels[0]}:g={channels[1]}:b={channels[2]}:a={channels[3]}:"
                f"interpolation=bilinear,unpremultiply=inplace=1,format=rgba[{output}]")
            self.warn(
                "motion_blur_tap_approximation",
                "Directional blur uses a bounded, uniformly sampled line kernel, not Premiere's kernel.",
                location, taps=taps,
            )
            self.record_effect(comp, location, "approximate", adapter="directional_taps", taps=taps)
            return output
        return self.apply_blur(
            current, blur_component, filters, prefix, location, time_offset, 1.0
        )

    def apply_roughen_edges(self, current, comp, filters, prefix, location, time_offset):
        """Blurred-alpha depth + evolving noise; see FILMCRAFT_EFFECT_REFERENCE.md.

        This is an explicit approximation, not a Premiere noise implementation.
        A packed RGB/depth image keeps the original straight RGB and alpha apart
        from the depth estimate, including for partially transparent sources.
        """
        def expr(index, default, vector_index=None):
            return self.interpolation_expr(indexed_prop(comp, index), default,
                f"{location}/{index}", vector_index=vector_index,
                time_variable="T", time_offset=time_offset)

        border_prop = indexed_prop(comp, 1)
        maximum = max(keyframe_values(border_prop, 0))
        if maximum <= 0:
            self.record_effect(comp, location, "exact", adapter="roughen_alpha", no_op=True)
            return current
        kind_prop = indexed_prop(comp, 0)
        kind = int(prop_value(kind_prop, 0))
        if kind not in range(8) or (kind_prop or {}).get("keyframes"):
            raise ValueError("Roughen Edges requires a static edgeType in 0..7")
        border, sharp, influence = expr(1, 0), expr(2, 1), expr(3, 1)
        scale, stretch = expr(4, 100), expr(5, 0)
        ox, oy = expr(6, 0, 0), expr(6, 0, 1)
        complexity, evolution, seed = expr(7, 2), expr(8, 0), expr(10, 0)
        # Alpha depth: four fixed Gaussian levels, mixed by the animated Border.
        filters.append(f"[{current}]format=rgba,split=2[{prefix}_original][{prefix}_depth_in]")
        filters.append(f"[{prefix}_depth_in]geq=r='alpha(X,Y)':g='alpha(X,Y)':"
            f"b='alpha(X,Y)':a=255[{prefix}_depth0]")
        branches = [f"{prefix}_d{i}" for i in range(4)]
        filters.append(f"[{prefix}_depth0]split=4" + ''.join(f"[{x}]" for x in branches))
        depth = branches[0]
        for i in range(1, 4):
            sigma = max(.01, maximum * i / 3 * self.proxy_scale * .5)
            blurred, mixed = f"{prefix}_blur{i}", f"{prefix}_mix{i}"
            filters.append(f"[{branches[i]}]gblur=sigma={ff_number(sigma)}:steps=2[{blurred}]")
            weight = f"clip((({border})-{ff_number(maximum*(i-1)/3)})/{ff_number(maximum/3)},0,1)"
            filters.append(f"[{depth}][{blurred}]blend=all_expr="
                f"{self.quote_expr(f'A*(1-({weight}))+B*({weight})')}[{mixed}]")
            depth = mixed
        filters.append(f"[{prefix}_original][{depth}]hstack=inputs=2[{prefix}_packed]")
        unit = f"max(.5,({scale})*.3*{ff_number(self.proxy_scale)})"
        u = f"(X+({ox})*{ff_number(self.proxy_scale)})/({unit})/pow(2,clip(({stretch}),-10,10))"
        v = f"(Y+({oy})*{ff_number(self.proxy_scale)})/({unit})*pow(2,clip(({stretch}),-10,10))"
        # Smooth deterministic octave noise. Deliberately not advertised as
        # FilmCraft's fBm or Adobe's proprietary fractal pattern.
        terms, weights = [], []
        for i in range(4):
            w = f"clip(({complexity})-{i},0,1)*{ff_number(.5**i)}"
            phase = f"({evolution})*PI/180+({seed})*1.618+{i}"
            terms.append(f"({w})*sin(({u})*{2**i}+({phase}))*cos(({v})*{2**i}-({phase})*.7)")
            weights.append(w)
        noise = f"({' + '.join(terms)})/max(.000001,({' + '.join(weights)}))"
        if kind == 3:
            noise = f"1-2*abs({noise})"
        depth_expr = "r(X+W/2,Y)/255"
        gain = f"clip((({depth_expr})-.5+({noise})*clip(({influence}),0,1)*.5)*(1+max(0,({sharp}))*4)+.5,0,1)"
        if kind == 2:
            gain = f"gt(({gain}),.5)"
        if kind >= 4:
            hole = f"clip((sin(({u})*2.3+11)*cos(({v})*2.3+({evolution})*PI/180)-.25)/.15,0,1)"
            gain = f"({gain})*(1-({hole})*(1-({depth_expr}))*lt(({depth_expr}),.97))"
        gain = f"if(lte(({border}),0),1,({gain}))"
        color_prop = indexed_prop(comp, 11)
        color = self.premiere_effect_color(prop_value(color_prop, "#993300"), (153, 51, 0)) if kind in (1, 5, 7) else (0, 0, 0)
        if kind in (1, 5, 7) and (color_prop or {}).get("keyframes"):
            raise ValueError("Animated Roughen Edges edgeColor is not supported")
        channels = []
        for channel, value in zip(("r", "g", "b"), color[:3]):
            rgb = f"{channel}(X,Y)"
            if kind in (1, 5, 7):
                mix = f"if(lte(({border}),0),0,clip((1-({depth_expr}))*1.5,0,1))"
                rgb = f"({rgb})*(1-({mix}))+{value}*({mix})"
            elif kind == 6:
                rgb = f"if(lte(({border}),0),({rgb}),255*gt(.299*r(X,Y)+.587*g(X,Y)+.114*b(X,Y),127.5))"
            channels.append(self.quote_expr(rgb))
        output = f"{prefix}_roughen"
        filters.append(f"[{prefix}_packed]geq=r={channels[0]}:g={channels[1]}:b={channels[2]}:"
            f"a={self.quote_expr(f'alpha(X,Y)*({gain})')},crop=iw/2:ih:0:0,format=rgba[{output}]")
        self.warn("roughen_edges_approximation",
            "Roughen Edges uses four-level alpha blur and at most four analytic noise octaves; "
            "noise, cycleRevolutions and edge styles are not Premiere-identical.", location)
        self.record_effect(comp, location, "approximate", adapter="blurred_alpha_octave_roughen", edge_type=kind)
        return output

    def apply_echo(self, current, comp, filters, prefix, location, time_offset, duration):
        """Shift upstream frames, then combine in premultiplied RGBA.

        Time is quantized to output frames. No recursive application of Echo;
        the split is at this exact point in the existing ordered effect stack.
        """
        def expr(index, default):
            return self.interpolation_expr(indexed_prop(comp, index), default,
                f"{location}/{index}", time_variable="T", time_offset=time_offset)
        times = keyframe_values(indexed_prop(comp, 0), -1 / self.args.fps)
        if max(times) - min(times) > 1e-9:
            raise ValueError("Animated Echo Time is not supported by the FFmpeg adapter")
        count_values = keyframe_values(indexed_prop(comp, 1), 1)
        maximum = max(0, int(max(count_values)))
        if maximum > 30:
            raise ValueError("Echo count above 30 is not supported by the FFmpeg adapter")
        op_prop = indexed_prop(comp, 4)
        op = int(prop_value(op_prop, 0))
        if op not in range(7) or (op_prop or {}).get("keyframes"):
            raise ValueError("Echo requires a static operator in 0..6")
        count, initial, decay = expr(1, 1), expr(2, 1), expr(3, 1)
        delta_frames = round(times[0] * self.args.fps)
        weights = []
        for k in range(maximum + 1):
            shift = delta_frames * k / self.args.fps
            valid = f"gte(T,{ff_number(-shift)})" if shift < 0 else f"lt(T,{ff_number(duration-shift)})"
            weights.append(f"clip(({initial}),0,1)*pow(max(0,({decay})),{k})*gte(({count}),{k})*({valid})")
        denominator = f"max(.000001,({' + '.join(weights)}))"
        labels = [f"{prefix}_src{k}" for k in range(maximum + 1)]
        filters.append(f"[{current}]format=gbrap,premultiply=inplace=1,split={len(labels)}" +
            ''.join(f"[{label}]" for label in labels))
        result = None
        for k, label in enumerate(labels):
            frames = delta_frames * k
            shift = abs(frames) / self.args.fps
            chain = []
            if shift >= duration and k:
                chain.append("geq=r=0:g=0:b=0:a=0")
            elif frames < 0:
                chain.append(f"tpad=start={-frames}:start_mode=add:color=black@0")
            elif frames > 0:
                chain.extend([f"tpad=stop={frames}:stop_mode=add:color=black@0",
                              f"trim=start={ff_number(shift)}", "setpts=PTS-STARTPTS"])
            chain.append(f"trim=duration={ff_number(duration)}")
            w = f"({weights[k]})/({denominator})" if op == 6 else weights[k]
            channels = [self.quote_expr(f"{c}(X,Y)*({w})") for c in ("r", "g", "b", "alpha")]
            weighted = f"{prefix}_weighted{k}"
            chain.append(f"geq=r={channels[0]}:g={channels[1]}:b={channels[2]}:a={channels[3]}")
            filters.append(f"[{label}]" + ','.join(chain) + f"[{weighted}]")
            if result is None:
                result = weighted
                continue
            merged = f"{prefix}_merged{k}"
            if op in (4, 5):
                back, front = (weighted, result) if op == 4 else (result, weighted)
                filters.append(f"[{back}][{front}]overlay=alpha=premultiplied:format=auto:"
                    f"shortest=1,format=gbrap[{merged}]")
            else:
                formula = {0: "A+B", 1: "max(A,B)", 2: "min(A,B)",
                           3: "255-(255-A)*(255-B)/255", 6: "A+B"}[op]
                # Inactive/missing echoes are not black samples for Minimum.
                if op == 2:
                    formula = f"if(gt(({weights[k]}),0),min(A,B),A)"
                filters.append(f"[{result}][{weighted}]blend=shortest=1:"
                    f"all_expr={self.quote_expr(formula)}[{merged}]")
            result = merged
        output = f"{prefix}_echo"
        filters.append(f"[{result}]unpremultiply=inplace=1,format=rgba[{output}]")
        self.warn("echo_frame_sampling_approximation",
            "Echo samples upstream frames at output-frame precision within this clip; "
            "out-of-clip frames are omitted. RGBA accumulation is 8-bit, not linear-light float.",
            location, requested_seconds=times[0], sampled_frames=delta_frames)
        self.record_effect(comp, location, "approximate", adapter="temporal_echo", operator=op, max_echoes=maximum)
        return output

    def apply_turbulent_displace(
        self, current: str, comp: dict[str, Any], filters: list[str],
        prefix: str, location: str, time_offset: float,
    ) -> str:
        amount = self.interpolation_expr(
            indexed_prop(comp, 1), 0.0, f"{location}/amount",
            time_variable="T", time_offset=time_offset,
        )
        size = max(1.0, float(prop_value(indexed_prop(comp, 2), 100.0) or 100.0))
        evolution = self.interpolation_expr(
            indexed_prop(comp, 5), 0.0, f"{location}/evolution",
            time_variable="T", time_offset=time_offset,
        )
        # Deterministic two-axis displacement approximates the legacy effect
        # while retaining the source alpha channel.
        dx = f"({amount})*sin(2*PI*(Y/{ff_number(size)}+({evolution})/360))"
        dy = f"({amount})*cos(2*PI*(X/{ff_number(size)}+({evolution})/360))"
        sx = f"max(0,min(W-1,X-({dx})))"
        sy = f"max(0,min(H-1,Y-({dy})))"
        output = f"{prefix}_turbulent"
        filters.append(
            f"[{current}]format=rgba,geq="
            f"r={self.quote_expr(f'r(({sx}),({sy}))')}:"
            f"g={self.quote_expr(f'g(({sx}),({sy}))')}:"
            f"b={self.quote_expr(f'b(({sx}),({sy}))')}:"
            f"a={self.quote_expr(f'alpha(({sx}),({sy}))')}:"
            f"interpolation=bilinear[{output}]"
        )
        self.record_effect(comp, location, "approximate", adapter="deterministic_turbulent_displacement")
        return output

    def apply_basic_3d(
        self, current: str, comp: dict[str, Any], filters: list[str],
        prefix: str, location: str, time_offset: float,
        source_width: int, source_height: int, width: int, height: int,
        render_duration: float, base_scale: float,
    ) -> tuple[str, int, int, float]:
        """Approximate Basic 3D distance with a perspective-like scale.

        Swivel/tilt are intentionally recorded as approximations; the common
        training cases use Distance to Image for the push-in/out motion.
        """
        distance = indexed_prop(comp, 2)
        distance_frames = (distance or {}).get("keyframes") or []
        if all(abs(value) <= 1e-9 for value in keyframe_values(distance, 0.0)):
            # The distance-only approximation is identity at zero distance.
            # Materializing a canvas-sized Geometry here crops a tall source
            # before its outer Motion, changing the intended composition.
            self.warn(
                "basic_3d_perspective_approximation",
                "Basic 3D is approximated with distance-driven 2D scale; swivel/tilt/specular are not fully modeled.",
                location,
            )
            return current, source_width, source_height, base_scale
        synthetic = {
            "match_name": "AE.ADBE Geometry",
            "properties": [
                {"index": 0, "value": [0.5, 0.5]},
                {"index": 1, "value": [0.5, 0.5]},
                {"index": 2, "value": True},
                {
                    "index": 3,
                    "value": 100,
                    "keyframes": [
                        dict(frame, value=100.0 / max(0.05, 1.0 + float(frame.get("value") or 0.0)))
                        for frame in distance_frames
                    ],
                },
                {"index": 4, "value": 100},
                {"index": 5, "value": 0},
                {"index": 6, "value": 0},
                {"index": 7, "value": 0},
                {"index": 8, "value": 100},
                {"index": 10, "value": 0},
                {"index": 11, "value": 0},
            ],
        }
        if not distance_frames:
            indexed_prop(synthetic, 3)["value"] = 100.0 / max(
                0.05, 1.0 + float(prop_value(distance, 0.0) or 0.0)
            )
        result = self.apply_geometry_effect(
            current, synthetic, filters, prefix, location, time_offset,
            source_width, source_height, width, height, render_duration, base_scale,
            position_space="canvas",
        )
        self.warn(
            "basic_3d_perspective_approximation",
            "Basic 3D is approximated with distance-driven 2D scale; swivel/tilt/specular are not fully modeled.",
            location,
        )
        return result

    def apply_bevel_alpha(
        self, current: str, comp: dict[str, Any], filters: list[str],
        prefix: str, location: str, time_offset: float,
    ) -> str:
        # Preserve the source alpha and mark the effect explicitly. A full
        # bevel-light model would require a distance transform unavailable in
        # the supported FFmpeg build.
        self.record_effect(comp, location, "approximate", adapter="alpha_preserving_noop")
        self.warn(
            "bevel_alpha_approximation",
            "Bevel Alpha preserves source alpha but does not synthesize the full bevel highlight.",
            location,
        )
        return current

    def apply_ultra_key(
        self, current: str, comp: dict[str, Any], filters: list[str],
        prefix: str, location: str, time_offset: float,
    ) -> str:
        key = str(prop_value(indexed_prop(comp, 0), "#000000") or "#000000").lstrip("#")
        if len(key) != 6:
            key = "000000"
        tolerance = max(0.0, min(1.0, float(prop_value(indexed_prop(comp, 4), 50) or 50) / 100.0))
        similarity = max(0.01, min(1.0, 0.05 + tolerance * 0.45))
        blend = max(0.0, min(1.0, float(prop_value(indexed_prop(comp, 1), 0) or 0) / 100.0))
        output = f"{prefix}_ultra_key"
        filters.append(
            f"[{current}]chromakey=0x{key}:similarity={ff_number(similarity)}:"
            f"blend={ff_number(blend)},format=rgba[{output}]"
        )
        self.record_effect(comp, location, "approximate", adapter="chromakey")
        return output

    def apply_linear_wipe(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
    ) -> str:
        aliases = (
            {"transitioncompletion", "completion", "过渡完成", "转换完成"},
            {"wipeangle", "angle", "擦除角度"},
            {"feather", "羽化"},
        )
        def parameter(index: int) -> dict[str, Any] | None:
            def name(prop: dict[str, Any]) -> str:
                return re.sub(r"[\s_-]+", "", str(prop.get("display_name") or "")).lower()
            for prop in properties(comp):
                if name(prop) in aliases[index]:
                    return prop
            fallback = indexed_prop(comp, index)
            # Old generic components assigned indexes by argument order.
            # Never mistake a recognized different parameter for this one.
            if fallback and any(name(fallback) in group for i, group in enumerate(aliases) if i != index):
                return None
            return fallback
        completion = self.interpolation_expr(
            parameter(0), 0.0, f"{location}/completion",
            time_variable="T", time_offset=time_offset,
        )
        angle = self.interpolation_expr(
            parameter(1), 0.0, f"{location}/angle",
            time_variable="T", time_offset=time_offset,
        )
        feather = self.interpolation_expr(
            parameter(2), 0.0, f"{location}/feather",
            time_variable="T", time_offset=time_offset,
        )
        # Adobe defines 90 degrees as a horizontal wipe travelling left to
        # right.  Convert that screen-space convention to the mathematical
        # angle used by the projection below, where zero points along +X.
        radians = f"(90-({angle}))*PI/180"
        projection = f"(X-W/2)*cos({radians})+(Y-H/2)*sin({radians})"
        span = f"max(0.000001,abs(cos({radians}))*W+abs(sin({radians}))*H)"
        normalized = f"({projection})/({span})+0.5"
        threshold = f"max(0,min(1,({completion})/100))"
        feather_px = f"max(0,({feather})*{ff_number(self.proxy_scale)})"
        signed_distance = f"(({normalized})-({threshold}))*({span})"
        mask = (
            f"if(lte({feather_px},0.000001),gte({normalized},{threshold}),"
            f"max(0,min(1,({signed_distance})/max(0.000001,{feather_px})+0.5)))"
        )
        output = f"{prefix}_linear_wipe"
        filters.append(
            f"[{current}]geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
            f"a={self.quote_expr(f'alpha(X,Y)*({mask})')}[{output}]"
        )
        self.record_effect(comp, location, "calibrated", adapter="projection_alpha_matte")
        return output

    @staticmethod
    def _flatten_mask_properties(items: Any) -> list[dict[str, Any]]:
        flattened: list[dict[str, Any]] = []
        for item in items or []:
            if not isinstance(item, dict):
                continue
            flattened.append(item)
            flattened.extend(
                PremiereRenderer._flatten_mask_properties(item.get("properties"))
            )
        return flattened

    def apply_opacity_masks(
        self,
        current: str,
        clip: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        source_width: int,
        source_height: int,
        *,
        argv: list[str] | None = None,
        render_duration: float | None = None,
    ) -> str:
        """Apply supported legacy masks or closed static Mask2 Bezier paths.

        Premiere serializes opacity masks as subcomponents rather than normal
        effects.  Motion Array's localized exporter currently mislabels several
        of their properties, so the explicit property indexes are retained as
        fallbacks after the semantic names.
        """

        opacity = component(clip, "AE.ADBE Opacity")
        mask2 = [item for item in (opacity or {}).get("subcomponents") or []
                 if item.get("match_name") == "AE.ADBE AEMask2"]
        if mask2:
            from renderer_opacity_mask2 import apply_static_mask2
            return apply_static_mask2(self, current, clip, mask2, filters, prefix,
                                      location, source_width, source_height,
                                      argv, render_duration, decode_aemask_path)
        masks = [
            item
            for item in (opacity or {}).get("subcomponents") or []
            if str(item.get("match_name") or "") == "AE.ADBE AEMask"
        ]
        if not masks:
            return current
        if len(masks) > 1:
            self.warn(
                "multiple_opacity_masks_unsupported",
                "Only the first intrinsic Opacity mask is rendered.",
                location,
                count=len(masks),
            )
        mask_component = masks[0]
        flattened = self._flatten_mask_properties(mask_component.get("properties"))

        def named(*names: str) -> dict[str, Any] | None:
            lowered = {name.lower() for name in names}
            for item in flattened:
                display = str(item.get("display_name") or item.get("displayName") or "")
                if display.lower() in lowered:
                    return item
            return None

        def at_index(index: int, value_type: type | tuple[type, ...] | None = None) -> dict[str, Any] | None:
            for item in flattened:
                try:
                    matches = int(item.get("index")) == index
                except (TypeError, ValueError):
                    matches = False
                value = item.get("value")
                if matches and (value_type is None or isinstance(value, value_type)):
                    return item
            return None

        path_prop = named("Mask Path", "蒙版路径")
        if path_prop is None:
            path_prop = next(
                (
                    item
                    for item in flattened
                    if decode_aemask_path(item.get("value")) is not None
                    or any(
                        decode_aemask_path(frame.get("value")) is not None
                        for frame in item.get("keyframes") or []
                    )
                ),
                None,
            )
        path_frames = (path_prop or {}).get("keyframes") or []
        vertices = decode_aemask_path((path_prop or {}).get("value"))
        if vertices is None:
            vertices = next(
                (
                    decoded
                    for frame in path_frames
                    if (decoded := decode_aemask_path(frame.get("value"))) is not None
                ),
                None,
            )
        if not vertices:
            self.warn(
                "opacity_mask_path_unsupported",
                "Opacity mask path is not a supported static path.",
                location,
            )
            return current

        anchors = [item["anchor"] for item in vertices]
        left = min(point[0] for point in anchors)
        right = max(point[0] for point in anchors)
        top = min(point[1] for point in anchors)
        bottom = max(point[1] for point in anchors)
        center_x = (left + right) / 2.0
        center_y = (top + bottom) / 2.0

        # Two Premiere exporter layouts occur in the corpus.  The newer one
        # stores Path/Feather/Expansion/Inverted/Mode at 7/8/10/11/12; older
        # localized projects shift those controls down by two slots and keep
        # Mask Opacity in internal property 7.  Select the layout from the
        # decoded path property's index instead of treating Mode as Expansion.
        try:
            path_index = int((path_prop or {}).get("index"))
        except (TypeError, ValueError):
            path_index = 7
        schema_offset = 2 if path_index == 5 else 0
        feather_prop = named("Mask Feather", "蒙版羽化") or at_index(
            8 - schema_offset, (int, float)
        )
        expansion_prop = named("Mask Expansion", "蒙版扩展") or at_index(
            10 - schema_offset, (int, float)
        )
        opacity_prop = named("Mask Opacity", "蒙版不透明度")
        if opacity_prop is None:
            opacity_prop = next(
                (
                    item
                    for item in mask_component.get("internal_properties") or []
                    if int(item.get("index", -1)) == 7
                    and isinstance(item.get("value"), (int, float))
                ),
                None,
            )
        inverted_prop = named("Inverted", "反向", "反转") or at_index(
            11 - schema_offset, bool
        )
        feather = float((feather_prop or {}).get("value") or 0.0)
        expansion = float((expansion_prop or {}).get("value") or 0.0)
        mask_opacity = float((opacity_prop or {}).get("value") or 100.0)
        inverted = bool((inverted_prop or {}).get("value", False))

        frame_size = clip.get("frame_size") or {}
        frame_width = max(1.0, float(frame_size.get("width") or source_width))
        frame_height = max(1.0, float(frame_size.get("height") or source_height))
        scale_x = source_width / frame_width
        scale_y = source_height / frame_height
        feather_pixels = max(0.0, feather * math.sqrt(scale_x * scale_y))
        straight_path = all(
            math.isclose(point["anchor"][axis], point[handle][axis], abs_tol=1e-5)
            for point in vertices
            for handle in ("in", "out")
            for axis in (0, 1)
        )
        adapter = "static_rectangular_opacity_mask"
        if straight_path and feather_pixels <= 1e-6:
            left_px = left * source_width - expansion * scale_x
            right_px = right * source_width + expansion * scale_x
            top_px = top * source_height - expansion * scale_y
            bottom_px = bottom * source_height + expansion * scale_y
            inside = (
                f"between(X,{ff_number(left_px)},{ff_number(right_px)})*"
                f"between(Y,{ff_number(top_px)},{ff_number(bottom_px)})"
            )
        elif len(vertices) == 4:
            adapter = "static_elliptical_opacity_mask"
            # Premiere's displayed Expansion value grows both sides of the
            # mask diameter; convert it to the per-radius distance used here.
            radius_x = max(
                0.000001,
                (right - left) * source_width / 2.0 + 2.0 * expansion * scale_x,
            )
            radius_y = max(
                0.000001,
                (bottom - top) * source_height / 2.0 + 2.0 * expansion * scale_y,
            )
            dx = f"(X-{ff_number(center_x * source_width)})/{ff_number(radius_x)}"
            dy = f"(Y-{ff_number(center_y * source_height)})/{ff_number(radius_y)}"
            signed_distance = (
                f"(sqrt(({dx})^2+({dy})^2)-1)*{ff_number(min(radius_x, radius_y))}"
            )
            if feather_pixels <= 1e-6:
                inside = f"lte(({signed_distance}),0)"
            else:
                linear_inside = (
                    f"max(0,min(1,0.5-({signed_distance})/"
                    f"{ff_number(2.0 * feather_pixels)}))"
                )
                inside = f"({linear_inside})^2*(3-2*({linear_inside}))"
        else:
            self.warn(
                "opacity_mask_path_unsupported",
                "Curved opacity masks require four Bezier vertices.",
                location,
                vertex_count=len(vertices),
            )
            return current
        decoded_frames = [(frame, decode_aemask_path(frame.get("value"))) for frame in path_frames]
        if len(decoded_frames) > 1 and all(v and len(v) == 4 for _, v in decoded_frames) and not straight_path:
            # Animate the exported ellipse, rather than freezing its first
            # path. Source frames here have local PTS before clip placement.
            bounds = []
            for frame, points in decoded_frames:
                xs = [p["anchor"][0] for p in points]; ys = [p["anchor"][1] for p in points]
                bounds.append({"time": frame["time"], "value": [min(xs), max(xs), min(ys), max(ys)], "curve": frame.get("curve", {})})
            expr = [self.interpolation_expr({"keyframes": bounds}, 0, f"{location}/mask_bound_{i}", vector_index=i,
                    time_variable="T", time_offset=seconds(clip.get("in_point"))) for i in range(4)]
            # Evaluate each keyframe expression once per pixel, rather than
            # embedding the same Bezier lookup repeatedly in center/radius.
            setup = ';'.join(f'st({i},{value})' for i, value in enumerate(expr))
            setup += (f';st(4,(ld(0)+ld(1))*{source_width}/2)'
                      f';st(5,(ld(2)+ld(3))*{source_height}/2)'
                      f';st(6,max(0.000001,(ld(1)-ld(0))*{source_width}/2+{ff_number(2*expansion*scale_x)}))'
                      f';st(7,max(0.000001,(ld(3)-ld(2))*{source_height}/2+{ff_number(2*expansion*scale_y)}))')
            dist = '(sqrt(((X-ld(4))/ld(6))^2+((Y-ld(5))/ld(7))^2)-1)*min(ld(6),ld(7))'
            inside = f"lte({dist},0)" if feather_pixels <= 1e-6 else f"clip(0.5-({dist})/{ff_number(2*feather_pixels)},0,1)"
            # geq evaluates each slice row from X=0. Bounds depend only on
            # frame time, so retain them in that expression's registers per row.
            inside = f'(if(eq(X,0),({setup}),0);{inside})'
            adapter = "animated_elliptical_opacity_mask"
        mask = f"1-({inside})" if inverted else inside
        mask = f"({mask})*{ff_number(max(0.0, min(100.0, mask_opacity)) / 100.0)}"
        output = f"{prefix}_opacity_mask"
        filters.append(
            f"[{current}]format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
            f"a={self.quote_expr(f'alpha(X,Y)*({mask})')}[{output}]"
        )
        self.record_effect(
            mask_component,
            f"{location}/AE.ADBE Opacity/AE.ADBE AEMask",
            "approximate",
            adapter=adapter,
            inverted=inverted,
            feather=feather,
            expansion=expansion,
        )
        return output

    def apply_posterize_time(self, current, comp, filters, prefix, location, time_offset):
        prop = indexed_prop(comp, 0)
        if (prop or {}).get('keyframes'):
            self.warn('posterize_time_animated_rate_unsupported',
                      'Animated Posterize Time frame rates are not implemented.', location)
            self.record_effect(comp, location, 'unsupported', adapter='posterize_time')
            return current
        rate = max(0.001, float(prop_value(prop, self.args.fps)))
        if rate >= self.args.fps:
            self.record_effect(comp, location, 'approximate', adapter='posterize_time',
                               no_op=True, requested_fps=rate, input_fps=self.args.fps)
            return current
        output = f'{prefix}_posterize_time'
        filters.append(f'[{current}]fps={ff_number(rate)}:round=up,'
                       f'fps={ff_number(self.args.fps)}:round=up[{output}]')
        if abs(time_offset * rate - round(time_offset * rate)) > 1e-6:
            self.warn('posterize_time_clip_phase_approximation',
                      'Posterize Time samples the decoded clip-local clock; a fractional source in-point phase is approximate.', location)
        self.record_effect(comp, location, 'approximate', adapter='posterize_time_frame_hold', frame_rate=rate)
        return output

    def apply_color_replace(
        self, current: str, comp: dict[str, Any], filters: list[str],
        prefix: str, location: str, time_offset: float,
    ) -> str:
        # Native indexes: similarity=0, solid colors=1, target=2, replacement=3.
        # Typed rollouts are normalized by their semantic names before dispatch.
        target_prop = indexed_prop(comp, 2)
        replacement_prop = indexed_prop(comp, 3)
        def color_expressions(prop, default, label):
            channels = []
            for index in range(3):
                scalar = copy.deepcopy(prop or {})
                scalar['value'] = self.premiere_effect_color(prop_value(prop, None), default)[index]
                for key in scalar.get('keyframes') or []:
                    key['value'] = self.premiere_effect_color(key.get('value'), default)[index]
                channels.append(self.interpolation_expr(
                    scalar, default[index], f'{location}/{label}_{index}',
                    time_variable='T', time_offset=time_offset))
            return channels
        target = color_expressions(target_prop, (0, 0, 0), 'target')
        replacement = color_expressions(replacement_prop, (255, 255, 255), 'replacement')
        if target == replacement:
            self.record_effect(comp, location, 'exact', adapter='rgb_color_replace', no_op=True)
            return current
        similarity = self.interpolation_expr(indexed_prop(comp, 0), 10.0,
            f'{location}/similarity', time_variable='T', time_offset=time_offset)
        # A cube-distance tolerance keeps exact/near-exact RGB colors selected.
        # The matching falloff is not yet a calibrated reproduction of Premiere.
        distance = '+'.join(f'pow({channel}(X,Y)-({value}),2)'
                            for channel, value in zip(('r','g','b'), target))
        selected = f'lte(({distance}),3*pow(255*max(0,({similarity}))/100,2))'
        solid = bool(prop_value(indexed_prop(comp, 1), False))
        animated = any(prop.get('keyframes') for prop in properties(comp))
        if not animated:
            # A small frozen 3D LUT avoids repeating cross-channel RGB-distance
            # arithmetic for billions of 4K pixels. Keep alpha untouched.
            source_color = self.premiere_effect_color(prop_value(target_prop, None), (0, 0, 0))
            dest_color = self.premiere_effect_color(prop_value(replacement_prop, None), (255, 255, 255))
            tolerance = max(0, float(prop_value(indexed_prop(comp, 0), 10)))
            config = [source_color, dest_color, tolerance, solid, 33]
            digest = hashlib.sha256(json.dumps(config).encode()).hexdigest()
            cache = Path(os.environ.get('RENDERER_PIXEL_CACHE_DIR') or
                         os.environ.get('TMPDIR') or str(self.output_dir / 'pixel-cache'))
            cache.mkdir(parents=True, exist_ok=True)
            lut = cache / f'color-replace-{digest}.cube'
            if not lut.is_file():
                lines = ['LUT_3D_SIZE 33', 'DOMAIN_MIN 0 0 0', 'DOMAIN_MAX 1 1 1']
                limit = 3*(255*tolerance/100)**2
                for blue in range(33):
                    for green in range(33):
                        for red in range(33):
                            pixel = [red*255/32, green*255/32, blue*255/32]
                            if sum((a-b)**2 for a, b in zip(pixel, source_color)) <= limit:
                                value = list(dest_color) if solid else [
                                    max(0, min(255, a+b-c)) for a, b, c in zip(pixel, dest_color, source_color)]
                            else:
                                value = pixel
                            lines.append(' '.join(f'{v/255:.9f}' for v in value))
                temporary = lut.with_suffix(f'.{os.getpid()}.tmp')
                temporary.write_text('\n'.join(lines)+'\n')
                temporary.replace(lut)
            output = f'{prefix}_color_replace'
            filters.append(f'[{current}]format=rgba,lut3d=file={self.quote_expr(str(lut))}:interp=tetrahedral[{output}]')
            self.record_effect(comp, location, 'approximate', adapter='rgb_color_replace_lut33', solid_colors=solid)
            self.warn('color_replace_similarity_approximation',
                'Color Replace uses a frozen 33-point RGB LUT; similarity selection and boundary interpolation are approximate.', location)
            return output
        expressions = []
        for channel, source, dest in zip(('r','g','b'), target, replacement):
            corrected = dest if solid else f'max(0,min(255,{channel}(X,Y)+({dest})-({source})))'
            expressions.append(f'if({selected},({corrected}),{channel}(X,Y))')
        output = f'{prefix}_color_replace'
        filters.append(f'[{current}]format=rgba,geq='
            f'r={self.quote_expr(expressions[0])}:g={self.quote_expr(expressions[1])}:'
            f'b={self.quote_expr(expressions[2])}:a=\'alpha(X,Y)\'[{output}]')
        self.record_effect(comp, location, 'approximate', adapter='rgb_color_replace', solid_colors=solid)
        self.warn('color_replace_similarity_approximation',
            'Color Replace exact colors and RGB offsets are supported; similarity selection uses an RGB-distance approximation.', location)
        return output

    def apply_levels(
        self, current: str, comp: dict[str, Any], filters: list[str],
        prefix: str, location: str, time_offset: float,
    ) -> str:
        defaults = (0.0, 255.0, 0.0, 255.0, 100.0)
        def curve(value, start):
            props = [self.interpolation_expr(indexed_prop(comp, start+i), default,
                f'{location}/level_{start+i}', time_variable='T', time_offset=time_offset)
                for i, default in enumerate(defaults)]
            black, white, out_black, out_white, gamma = props
            normalized = f'max(0,min(1,(({value})-({black}))/max(0.000001,({white})-({black}))))'
            return f'({out_black})+(({out_white})-({out_black}))*pow(({normalized}),100/max(0.000001,({gamma})))'
        animated = any(prop.get('keyframes') for prop in properties(comp))
        expressions = [curve(curve(f'{channel}(X,Y)' if animated else 'val', 5+5*i), 0)
                       for i, channel in enumerate(('r','g','b'))]
        output = f'{prefix}_levels'
        pixel_filter = 'geq' if animated else 'lutrgb'
        filters.append(f'[{current}]format=rgba,{pixel_filter}='
            f'r={self.quote_expr(expressions[0])}:g={self.quote_expr(expressions[1])}:'
            f'b={self.quote_expr(expressions[2])}' +
            (':a=\'alpha(X,Y)\'' if animated else '') + f'[{output}]')
        self.record_effect(comp, location, 'approximate', adapter='individual_channels_then_rgb_levels',
                           gamma_unit=100, endpoint_unit=255)
        return output

    def apply_color_balance_rgb(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
    ) -> str:
        expressions = []
        for index, channel in enumerate(("r", "g", "b")):
            # Premiere's Color Balance (RGB) sliders run 0..255, where 255 is the
            # unity gain for that channel; a project that splits one layer into
            # three tinted copies summing to 255 per channel must reconstruct the
            # original image exactly.  Treating the sliders as percentages blows
            # the result out and was measured at SSIM 0.98 against Premiere only
            # with the 255 scale (case 108089 "RGB Glitch").
            value = self.interpolation_expr(
                indexed_prop(comp, index), 255.0, f"{location}/{channel}",
                time_variable="T", time_offset=time_offset,
            )
            expressions.append(f"{channel}(X,Y)*max(0,({value}))/255")
        output = f"{prefix}_color_balance"
        filters.append(
            f"[{current}]geq=r={self.quote_expr(expressions[0])}:"
            f"g={self.quote_expr(expressions[1])}:b={self.quote_expr(expressions[2])}:"
            f"a='alpha(X,Y)'[{output}]"
        )
        self.record_effect(comp, location, "calibrated", adapter="rgb_gain")
        return output

    def apply_brightness_contrast(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
    ) -> str:
        brightness = self.interpolation_expr(
            indexed_prop(comp, 0), 0.0, f"{location}/brightness",
            time_variable="t", time_offset=time_offset,
        )
        contrast = self.interpolation_expr(
            indexed_prop(comp, 1), 0.0, f"{location}/contrast",
            time_variable="t", time_offset=time_offset,
        )
        output = f"{prefix}_brightness_contrast"
        rgb_source = f"{prefix}_brightness_rgb_source"
        alpha_source = f"{prefix}_brightness_alpha_source"
        alpha = f"{prefix}_brightness_alpha"
        adjusted = f"{prefix}_brightness_adjusted"
        filters.append(
            f"[{current}]format=rgba,split=2[{rgb_source}][{alpha_source}]"
        )
        filters.append(f"[{alpha_source}]alphaextract[{alpha}]")
        filters.append(
            # FFmpeg eq brightness is normalized and operates through its YUV
            # conversion path.  A calibrated divisor of 295 maps Premiere's
            # legacy -87 probe to the same decoded gray without clipping.
            f"[{rgb_source}]eq=brightness={self.quote_expr(f'max(-1,min(1,({brightness})/295))')}:"
            f"contrast={self.quote_expr(f'max(0,min(3,1+({contrast})/100))')}:"
            f"eval=frame,format=rgba[{adjusted}]"
        )
        filters.append(f"[{adjusted}][{alpha}]alphamerge,format=rgba[{output}]")
        self.record_effect(
            comp,
            location,
            "calibrated",
            adapter="eq_preserve_alpha",
        )
        return output

    def apply_lumetri_basic(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
    ) -> str:
        def control(
            compact_index: int,
            premiere_index: int,
            names: Sequence[str],
            default: float,
        ) -> str:
            return self.interpolation_expr(
                lumetri_prop(comp, compact_index, premiere_index, names),
                default,
                f"{location}/{names[0]}",
                time_variable="T",
                time_offset=time_offset,
            )

        exposure = control(0, 19, ("exposure", "曝光"), 0.0)
        contrast = control(-1, 20, ("contrast", "对比度"), 0.0)
        highlights = control(1, 21, ("highlights", "高光"), 0.0)
        shadows = control(2, 22, ("shadows", "阴影"), 0.0)
        whites = control(3, 23, ("whites", "白色"), 0.0)
        blacks = control(4, 24, ("blacks", "黑色"), 0.0)
        vibrance = control(5, 42, ("vibrance", "自然饱和度"), 0.0)
        saturation = control(-1, 16, ("saturation", "饱和度"), 100.0)

        def channel_expression(channel: str) -> str:
            statements = [
                f"st(0,{channel}(X,Y)/255)",
                f"st(1,max(-1,min(1,({contrast})/100)))",
                "st(0,max(0,min(1,(ld(0)-0.5)*if(gte(ld(1),0),"
                "1/max(0.01,1-0.99*ld(1)),1+ld(1))+0.5)))",
            ]
            tone_controls = (
                (highlights, "ld(0)*ld(0)"),
                (shadows, "(1-ld(0))*(1-ld(0))"),
                (whites, "max(0,2*ld(0)-1)*max(0,2*ld(0)-1)"),
                (blacks, "max(0,1-2*ld(0))*max(0,1-2*ld(0))"),
            )
            for amount, weight in tone_controls:
                statements.extend(
                    [
                        f"st(2,max(-1,min(1,({amount})/100)))",
                        f"st(3,{weight})",
                        "st(0,max(0,min(1,ld(0)+ld(2)*"
                        "if(gte(ld(2),0),1-ld(0),ld(0))*ld(3))))",
                    ]
                )
            statements.extend(
                [
                    f"st(0,max(0,min(1,ld(0)*pow(2,max(-10,min(10,{exposure}))))))",
                    "255*ld(0)",
                ]
            )
            return ";".join(statements)

        tone = f"{prefix}_lumetri_tone"
        rgb_source = f"{prefix}_lumetri_rgb"
        alpha_source = f"{prefix}_lumetri_alpha_source"
        alpha = f"{prefix}_lumetri_alpha"
        saturated = f"{prefix}_lumetri_saturated"
        output = f"{prefix}_lumetri"
        filters.append(
            f"[{current}]geq=r={self.quote_expr(channel_expression('r'))}:"
            f"g={self.quote_expr(channel_expression('g'))}:"
            f"b={self.quote_expr(channel_expression('b'))}:a='alpha(X,Y)'[{tone}]"
        )
        filters.append(f"[{tone}]format=rgba,split=2[{rgb_source}][{alpha_source}]")
        filters.append(f"[{alpha_source}]alphaextract[{alpha}]")
        saturation_factor = (
            f"max(0,min(3,({saturation})/100*(1+({vibrance})/200)))"
        )
        filters.append(
            f"[{rgb_source}]eq=saturation={self.quote_expr(saturation_factor)}:"
            f"eval=frame,format=rgba[{saturated}]"
        )
        filters.append(f"[{saturated}][{alpha}]alphamerge,format=rgba[{output}]")
        self.record_effect(
            comp,
            location,
            "approximate",
            adapter="lumetri_basic_tone_geq",
            controls=[
                "exposure",
                "contrast",
                "highlights",
                "shadows",
                "whites",
                "blacks",
                "saturation",
                "vibrance",
            ],
        )
        return output

    def apply_procamp(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
    ) -> str:
        defaults = (0.0,100.0,0.0,100.0)
        if all(not (indexed_prop(comp,i) or {}).get('keyframes')
               and float(prop_value(indexed_prop(comp,i),default))==default
               for i,default in enumerate(defaults)):
            self.record_effect(comp,location,'exact',adapter='eq+hue',no_op=True)
            return current
        brightness = self.interpolation_expr(indexed_prop(comp, 0), 0.0, f"{location}/brightness", time_variable="t", time_offset=time_offset)
        contrast = self.interpolation_expr(indexed_prop(comp, 1), 100.0, f"{location}/contrast", time_variable="t", time_offset=time_offset)
        hue = self.interpolation_expr(indexed_prop(comp, 2), 0.0, f"{location}/hue", time_variable="t", time_offset=time_offset)
        saturation = self.interpolation_expr(indexed_prop(comp, 3), 100.0, f"{location}/saturation", time_variable="t", time_offset=time_offset)
        output = f"{prefix}_procamp"
        filters.append(
            f"[{current}]eq=brightness={self.quote_expr(f'max(-1,min(1,({brightness})/100))')}:"
            f"contrast={self.quote_expr(f'max(0,min(3,({contrast})/100))')}:eval=frame,"
            f"hue=h={self.quote_expr(hue)}:s={self.quote_expr(f'max(0,min(3,({saturation})/100))')},"
            f"format=rgba[{output}]"
        )
        self.record_effect(comp, location, "calibrated", adapter="eq+hue")
        return output

    def apply_rgb_curves(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
    ) -> str:
        def curve_points(start_index: int) -> str:
            points: list[tuple[float, float]] = []
            for point_index in range(16):
                x_prop = indexed_prop(comp, start_index + point_index * 2)
                y_prop = indexed_prop(comp, start_index + point_index * 2 + 1)
                if (x_prop or {}).get("keyframes") or (y_prop or {}).get("keyframes"):
                    self.warn(
                        "dynamic_rgb_curves_first_value",
                        "Keyframed RGB curve points use their first value.",
                        location,
                    )
                try:
                    x = float(prop_value(x_prop, 0.0))
                    y = float(prop_value(y_prop, 0.0))
                except (TypeError, ValueError):
                    continue
                if point_index > 0 and abs(x) < 1e-9 and abs(y) < 1e-9:
                    continue
                points.append((max(0.0, min(255.0, x)), max(0.0, min(255.0, y))))
            if not points:
                points = [(0.0, 0.0), (255.0, 255.0)]
            by_x: dict[float, float] = {}
            for x, y in points:
                by_x[x] = y
            if 0.0 not in by_x:
                by_x[0.0] = 0.0
            if 255.0 not in by_x:
                by_x[255.0] = 255.0
            return " ".join(
                f"{ff_number(x/255.0)}/{ff_number(y/255.0)}"
                for x, y in sorted(by_x.items())
            )

        master = curve_points(5)
        red = curve_points(37)
        green = curve_points(69)
        blue = curve_points(101)
        output = f"{prefix}_rgb_curves"
        filters.append(
            f"[{current}]curves=master='{master}':red='{red}':green='{green}':blue='{blue}',"
            f"format=rgba[{output}]"
        )
        self.record_effect(comp, location, "calibrated", adapter="curves")
        return output

    def apply_geometry_effect(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
        source_width: int,
        source_height: int,
        width: int,
        height: int,
        render_duration: float,
        base_scale: float,
        *,
        position_space: str = "source",
    ) -> tuple[str, int, int, float]:
        anchor_prop = indexed_prop(comp, 0)
        position_prop = indexed_prop(comp, 1)
        uniform_prop = indexed_prop(comp, 2)
        scale_height_prop = indexed_prop(comp, 3)
        scale_width_prop = indexed_prop(comp, 4)
        skew_prop = indexed_prop(comp, 5)
        skew_axis_prop = indexed_prop(comp, 6)
        rotation_prop = indexed_prop(comp, 7)
        opacity_prop = indexed_prop(comp, 8)
        shutter_prop = indexed_prop(comp, 10)
        sampling_prop = indexed_prop(comp, 11)
        if position_space not in ("source", "canvas"):
            raise ValueError(f"Unknown Geometry position space: {position_space}")
        def canvas_position(expression, axis):
            if position_space == "canvas":
                return expression
            ratio = (source_width if axis == 0 else source_height) * base_scale / (width if axis == 0 else height)
            return f"(0.5+(({expression})-0.5)*{ff_number(ratio)})"
        # Both Premiere Transform variants default to uniform scaling.  The
        # exporter commonly omits the checkbox while retaining only an
        # animated Scale Height property.  A present false value is the
        # authoritative non-uniform case.
        uniform = bool(prop_value(uniform_prop, True))
        shutter_values = keyframe_values(shutter_prop, 0.0)
        shutter = max(shutter_values, default=0.0)

        dynamic_affine = any(
            (prop or {}).get("keyframes")
            for prop in (
                anchor_prop,
                position_prop,
                scale_height_prop,
                scale_width_prop,
                rotation_prop,
                skew_prop,
                skew_axis_prop,
            )
        )
        skew_values = keyframe_values(skew_prop, 0.0)
        axis_values = keyframe_values(skew_axis_prop, 0.0)
        has_skew = any(abs(value) > 1e-9 for value in skew_values + axis_values)

        # A scale filter may emit frames whose dimensions change over time,
        # but overlay/framesync commonly negotiates against the first frame.
        # FFmpeg 4.x can additionally corrupt its heap when a packed-alpha
        # input changes dimensions before overlay.  Keep every dynamic affine
        # transform on a fixed output canvas and evaluate the inverse mapping
        # per pixel.  This works for both canvas-sized media and small nested
        # text/graphic sources; base_scale maps source pixels into canvas
        # pixels before the Premiere Transform scale is applied.
        if dynamic_affine or has_skew:
            # geq does not resize its output. Evaluate on a canvas large enough
            # to address both the source pixels and destination pixels, then
            # crop the result to the sequence canvas without shifting origin.
            work_width, work_height = max(source_width, width), max(source_height, height)
            padded = f"{prefix}_geometry_work_canvas"
            filters.append(
                f"[{current}]pad=w={work_width}:h={work_height}:x=0:y=0:"
                f"color=black@0,format=rgba[{padded}]"
            )
            current = padded
            motion_blur_factor = 4 if shutter > 1e-9 else 1
            motion_blur_frames = max(
                2,
                min(
                    motion_blur_factor * 2 + 1,
                    int(round(shutter / 360.0 * motion_blur_factor)) + 1,
                ),
            )
            if motion_blur_factor > 1:
                supersampled = f"{prefix}_geometry_supersampled_source"
                filters.append(
                    f"[{current}]fps={ff_number(self.args.fps * motion_blur_factor)},"
                    f"format=rgba[{supersampled}]"
                )
                current = supersampled
            scale_y = self.interpolation_expr(
                scale_height_prop,
                100.0,
                f"{location}/scale_height",
                time_variable="T",
                time_offset=time_offset,
            )
            scale_x = (
                scale_y
                if uniform
                else self.interpolation_expr(
                    scale_width_prop,
                    100.0,
                    f"{location}/scale_width",
                    time_variable="T",
                    time_offset=time_offset,
                )
            )
            effective_scale_x = f"{ff_number(base_scale)}*({scale_x})/100"
            effective_scale_y = f"{ff_number(base_scale)}*({scale_y})/100"
            safe_scale_x = (
                f"if(gte(({effective_scale_x}),0),"
                f"max(0.000001,({effective_scale_x})),"
                f"min(-0.000001,({effective_scale_x})))"
            )
            safe_scale_y = (
                f"if(gte(({effective_scale_y}),0),"
                f"max(0.000001,({effective_scale_y})),"
                f"min(-0.000001,({effective_scale_y})))"
            )
            position_x = self.interpolation_expr(
                position_prop,
                0.5,
                f"{location}/position",
                vector_index=0,
                time_variable="T",
                time_offset=time_offset,
            )
            position_y = self.interpolation_expr(
                position_prop,
                0.5,
                f"{location}/position",
                vector_index=1,
                time_variable="T",
                time_offset=time_offset,
            )
            position_x = canvas_position(position_x, 0)
            position_y = canvas_position(position_y, 1)
            anchor_x = self.interpolation_expr(
                anchor_prop,
                0.5,
                f"{location}/anchor",
                vector_index=0,
                time_variable="T",
                time_offset=time_offset,
            )
            anchor_y = self.interpolation_expr(
                anchor_prop,
                0.5,
                f"{location}/anchor",
                vector_index=1,
                time_variable="T",
                time_offset=time_offset,
            )
            rotation = self.interpolation_expr(
                rotation_prop,
                0.0,
                f"{location}/rotation",
                time_variable="T",
                time_offset=time_offset,
            )
            # Temporal values are constant along a row. Each geq channel/slice
            # owns its expression registers; initialize at X=0 on every row.
            skew = self.interpolation_expr(
                skew_prop, 0.0, f"{location}/skew", time_variable="T", time_offset=time_offset,
            )
            skew_axis = self.interpolation_expr(
                skew_axis_prop, 0.0, f"{location}/skew_axis", time_variable="T", time_offset=time_offset,
            )
            setup_values = [safe_scale_x, safe_scale_y,
                            f"({position_x})*{ff_number(width)}",
                            f"({position_y})*{ff_number(height)}",
                            f"({anchor_x})*{ff_number(source_width)}",
                            f"({anchor_y})*{ff_number(source_height)}",
                            f"cos(({rotation})*PI/180)", f"sin(({rotation})*PI/180)",
                            f"tan(({skew})*PI/180)", f"({skew_axis})*PI/180"]
            setup = ";".join(f"st({i},{value})" for i, value in enumerate(setup_values))
            # Forward order: scale -> directional shear -> rotation.
            # Premiere H(axis)=R(axis)*[[1,0],[tan(skew),1]]*R(-axis).
            # det(H)=1, including diagonal axes; invert H before undoing scale.
            rx = "((X-ld(2))*ld(6)+(Y-ld(3))*ld(7))"
            ry = "((0-(X-ld(2)))*ld(7)+(Y-ld(3))*ld(6))"
            cs = "(cos(ld(9))*sin(ld(9)))"
            source_x = f"ld(4)+((1+ld(8)*{cs})*{rx}+ld(8)*sin(ld(9))^2*{ry})/ld(0)"
            source_y = f"ld(5)+(-ld(8)*cos(ld(9))^2*{rx}+(1-ld(8)*{cs})*{ry})/ld(1)"
            inside = (
                f"gte(({source_x}),0)*lt(({source_x}),{ff_number(source_width)})*"
                f"gte(({source_y}),0)*lt(({source_y}),{ff_number(source_height)})"
            )
            opacity = self.interpolation_expr(
                opacity_prop,
                100.0,
                f"{location}/opacity",
                time_variable="T",
                time_offset=time_offset,
            )
            alpha = (
                f"if(({inside}),alpha(({source_x}),({source_y}))*"
                f"max(0,min(1,({opacity})/100)),0)"
            )
            transformed = f"{prefix}_geometry_affine"
            def row_cached(expression):
                return self.quote_expr(f"if(eq(X,0),({setup}),0);{expression}")
            filters.append(
                f"[{current}]geq="
                f"r={row_cached(f'if(({inside}),r(({source_x}),({source_y})),0)')}:"
                f"g={row_cached(f'if(({inside}),g(({source_x}),({source_y})),0)')}:"
                f"b={row_cached(f'if(({inside}),b(({source_x}),({source_y})),0)')}:"
                f"a={row_cached(alpha)}:interpolation=bilinear[{transformed}]"
            )
            current = transformed
            if work_width != width or work_height != height:
                cropped = f"{prefix}_geometry_destination_canvas"
                filters.append(f"[{current}]crop={width}:{height}:0:0[{cropped}]")
                current = cropped
            fidelity = "calibrated"
            if motion_blur_factor > 1:
                weights = " ".join("1" for _ in range(motion_blur_frames))
                blurred = f"{prefix}_geometry_motion_blur"
                downsampled = f"{prefix}_geometry_motion_blur_fps"
                filters.append(
                    f"[{current}]tmix=frames={motion_blur_frames}:weights='{weights}':"
                    f"scale={ff_number(1.0/motion_blur_frames)}[{blurred}]"
                )
                filters.append(
                    f"[{blurred}]fps={ff_number(self.args.fps)},format=rgba[{downsampled}]"
                )
                current = downsampled
                fidelity = "approximate"
                self.warn(
                    "geometry_shutter_motion_blur_approximation",
                    "Transform shutter angle is approximated by mixing supersampled subframes.",
                    location,
                    shutter_angle=shutter,
                    supersample_factor=motion_blur_factor,
                    mixed_subframes=motion_blur_frames,
                    output_fps=self.args.fps,
                )
            self.record_effect(
                comp,
                location,
                fidelity,
                adapter="fixed_canvas_inverse_affine",
                sampling="bilinear",
            )
            return current, width, height, 1.0
        if dynamic_affine:
            self.warn(
                "geometry_dynamic_dimensions_framesync_approximation",
                "Dynamic Transform uses variable-size scale because the source does not match the sequence canvas.",
                location,
                source_size=[source_width, source_height],
                canvas_size=[width, height],
            )

        motion_blur_factor = 4 if shutter > 1e-9 and dynamic_affine else 1
        motion_blur_frames = max(
            2,
            min(
                motion_blur_factor * 2 + 1,
                int(round(shutter / 360.0 * motion_blur_factor)) + 1,
            ),
        )
        if motion_blur_factor > 1:
            supersampled = f"{prefix}_geometry_supersampled_source"
            filters.append(
                f"[{current}]fps={ff_number(self.args.fps * motion_blur_factor)},"
                f"format=rgba[{supersampled}]"
            )
            current = supersampled

        scale_y = self.interpolation_expr(
            scale_height_prop, 100.0, f"{location}/scale_height",
            time_offset=time_offset,
        )
        scale_x = (
            scale_y
            if uniform
            else self.interpolation_expr(
                scale_width_prop, 100.0, f"{location}/scale_width",
                time_offset=time_offset,
            )
        )
        scaled_width = (
            f"{ff_number(source_width * base_scale / 100.0)}*({scale_x})"
        )
        scaled_height = (
            f"{ff_number(source_height * base_scale / 100.0)}*({scale_y})"
        )
        try:
            sampling = int(prop_value(sampling_prop, 0))
        except (TypeError, ValueError):
            sampling = 0
        flags = "bicubic" if sampling == 1 else "bilinear"
        scaled = f"{prefix}_geometry_scale"
        filters.append(
            f"[{current}]scale=w={self.quote_expr(f'max(1,round({scaled_width}))')}:"
            f"h={self.quote_expr(f'max(1,round({scaled_height}))')}:"
            f"eval=frame:flags={flags}[{scaled}]"
        )
        current = scaled

        skew = float(skew_values[0]) if skew_values else 0.0
        skew_axis = float(axis_values[0]) if axis_values else 0.0
        has_skew = abs(skew) > 1e-9
        if has_skew:
            radians = math.radians(skew)
            axis_radians = math.radians(skew_axis)
            factor = max(-2.0, min(2.0, math.tan(radians)))
            shx = factor * math.cos(axis_radians)
            shy = factor * math.sin(axis_radians)
            sheared = f"{prefix}_geometry_shear"
            filters.append(
                f"[{current}]shear=shx={ff_number(shx)}:shy={ff_number(shy)}:"
                f"fillcolor=black@0:interp={1 if sampling == 1 else 0}[{sheared}]"
            )
            current = sheared
            self.warn(
                "geometry_skew_approximation",
                "Transform skew/skew-axis are mapped to FFmpeg x/y shear.",
                location,
            )
            if (skew_prop or {}).get("keyframes") or (skew_axis_prop or {}).get("keyframes"):
                self.warn(
                    "dynamic_geometry_skew_first_value",
                    "Animated Transform skew uses its first value.",
                    location,
                )

        rotation = self.interpolation_expr(
            rotation_prop, 0.0, f"{location}/rotation", time_offset=time_offset,
        )
        rotation_values = keyframe_values(rotation_prop, 0.0)
        has_rotation = any(abs(value) > 1e-9 for value in rotation_values)
        rotation_radians = f"({rotation})*PI/180"
        max_scale_x = max(
            keyframe_values(scale_height_prop if uniform else scale_width_prop, 100.0)
        )
        max_scale_y = max(keyframe_values(scale_height_prop, 100.0))
        max_width = max(2.0, source_width * base_scale * max_scale_x / 100.0)
        max_height = max(2.0, source_height * base_scale * max_scale_y / 100.0)
        if has_rotation or has_skew:
            pad_width = even_ceil(max_width + abs(max_height * math.tan(math.radians(skew))) + 8)
            pad_height = even_ceil(max_height + abs(max_width * math.tan(math.radians(skew))) + 8)
            padded = f"{prefix}_geometry_pad"
            filters.append(
                f"[{current}]pad=w={pad_width}:h={pad_height}:x=(ow-iw)/2:y=(oh-ih)/2:"
                f"color=black@0[{padded}]"
            )
            current = padded
        if has_rotation:
            diagonal = even_ceil(math.hypot(max_width, max_height) + 16)
            rotated = f"{prefix}_geometry_rotate"
            filters.append(
                f"[{current}]rotate=a={self.quote_expr(rotation_radians)}:"
                f"ow={diagonal}:oh={diagonal}:c=black@0[{rotated}]"
            )
            current = rotated

        opacity_values = keyframe_values(opacity_prop, 100.0)
        if any(abs(value - 100.0) > 1e-9 for value in opacity_values):
            opacity = self.interpolation_expr(
                opacity_prop, 100.0, f"{location}/opacity",
                time_variable="T", time_offset=time_offset,
            )
            opacity_multiplier = f"max(0,min(1,({opacity})/100))"
            opaque = f"{prefix}_geometry_opacity"
            filters.append(
                f"[{current}]geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
                f"a={self.quote_expr(f'alpha(X,Y)*({opacity_multiplier})')}[{opaque}]"
            )
            current = opaque

        position_x = self.interpolation_expr(
            position_prop, 0.5, f"{location}/position", vector_index=0,
            time_offset=time_offset,
        )
        position_y = self.interpolation_expr(
            position_prop, 0.5, f"{location}/position", vector_index=1,
            time_offset=time_offset,
        )
        position_x = canvas_position(position_x, 0)
        position_y = canvas_position(position_y, 1)
        anchor_x = self.interpolation_expr(
            anchor_prop, 0.5, f"{location}/anchor", vector_index=0,
            time_offset=time_offset,
        )
        anchor_y = self.interpolation_expr(
            anchor_prop, 0.5, f"{location}/anchor", vector_index=1,
            time_offset=time_offset,
        )
        if has_rotation:
            dx = f"(({anchor_x})-0.5)*({scaled_width})"
            dy = f"(({anchor_y})-0.5)*({scaled_height})"
            rotated_dx = f"({dx})*cos({rotation_radians})-({dy})*sin({rotation_radians})"
            rotated_dy = f"({dx})*sin({rotation_radians})+({dy})*cos({rotation_radians})"
            overlay_x = f"({position_x})*W-w/2-({rotated_dx})"
            overlay_y = f"({position_y})*H-h/2-({rotated_dy})"
        else:
            overlay_x = f"({position_x})*W-({anchor_x})*w"
            overlay_y = f"({position_y})*H-({anchor_y})*h"
        canvas = f"{prefix}_geometry_canvas"
        transformed = f"{prefix}_geometry"
        filters.append(
            f"color=c=black@0:s={width}x{height}:r={ff_number(self.args.fps)}:"
            f"d={ff_number(self.padded_filter_duration(render_duration))},format=rgba[{canvas}]"
        )
        filters.append(
            f"[{canvas}][{current}]overlay=x={self.quote_expr(overlay_x)}:"
            f"y={self.quote_expr(overlay_y)}:eof_action=pass:repeatlast=0:format=auto"
            f"[{transformed}]"
        )
        current = transformed

        fidelity = "calibrated"
        if motion_blur_factor > 1:
            weights = " ".join("1" for _ in range(motion_blur_frames))
            blurred = f"{prefix}_geometry_motion_blur"
            downsampled = f"{prefix}_geometry_motion_blur_fps"
            filters.append(
                f"[{current}]tmix=frames={motion_blur_frames}:weights='{weights}':"
                f"scale={ff_number(1.0/motion_blur_frames)}"
                f"[{blurred}]"
            )
            filters.append(
                f"[{blurred}]fps={ff_number(self.args.fps)},format=rgba[{downsampled}]"
            )
            current = downsampled
            fidelity = "approximate"
            self.warn(
                "geometry_shutter_motion_blur_approximation",
                "Transform shutter angle is approximated by mixing supersampled subframes.",
                location,
                shutter_angle=shutter,
                supersample_factor=motion_blur_factor,
                mixed_subframes=motion_blur_frames,
                output_fps=self.args.fps,
            )
        if has_skew:
            fidelity = "approximate"
        self.record_effect(
            comp, location, fidelity, adapter="transform_canvas",
            sampling="bicubic" if sampling == 1 else "bilinear",
        )
        return current, width, height, 1.0

    def apply_drop_shadow(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
        source_width: int,
        source_height: int,
        base_scale: float,
    ) -> str:
        color_prop = indexed_prop(comp, 0)
        if (color_prop or {}).get("keyframes"):
            self.warn(
                "dynamic_drop_shadow_color_first_value",
                "Keyframed Drop Shadow color uses its first value.",
                f"{location}/color",
            )
        color = self.premiere_effect_color(prop_value(color_prop, "#000000"), (0, 0, 0))
        opacity = self.interpolation_expr(
            indexed_prop(comp, 1), 255.0, f"{location}/opacity",
            time_variable="T", time_offset=time_offset,
        )
        direction = self.interpolation_expr(
            indexed_prop(comp, 2), 135.0, f"{location}/direction",
            time_variable="T", time_offset=time_offset,
        )
        distance = self.interpolation_expr(
            indexed_prop(comp, 3), 5.0, f"{location}/distance",
            time_variable="T", time_offset=time_offset,
        )
        softness_prop = indexed_prop(comp, 4)
        softness_values = keyframe_values(softness_prop, 0.0)
        softness = max(0.0, softness_values[0] if softness_values else 0.0)
        if (softness_prop or {}).get("keyframes"):
            self.warn(
                "dynamic_drop_shadow_softness_first_value",
                "Animated Drop Shadow softness uses its first value.",
                f"{location}/softness",
            )
        shadow_only = bool(prop_value(indexed_prop(comp, 5), False))
        pixel_ratio = self.proxy_scale / max(1e-9, base_scale)
        radians = f"({direction})*PI/180"
        dx = f"({distance})*{ff_number(pixel_ratio)}*sin({radians})"
        dy = f"-({distance})*{ff_number(pixel_ratio)}*cos({radians})"
        source_x = f"X-({dx})"
        source_y = f"Y-({dy})"
        inside = f"between({source_x},0,W-1)*between({source_y},0,H-1)"
        alpha = (
            f"if({inside},alpha({source_x},{source_y})*"
            f"max(0,min(1,({opacity})/255)),0)"
        )
        shadow_source = f"{prefix}_shadow_source"
        original = f"{prefix}_shadow_original"
        if shadow_only:
            shadow_source = current
        else:
            filters.append(f"[{current}]split=2[{original}][{shadow_source}]")
        shifted = f"{prefix}_shadow_shifted"
        filters.append(
            f"[{shadow_source}]geq=r='{color[0]}':g='{color[1]}':b='{color[2]}':"
            f"a={self.quote_expr(alpha)}[{shifted}]"
        )
        shadow = shifted
        if softness > 1e-9:
            sigma = max(0.01, softness * pixel_ratio * 0.30)
            shadow = f"{prefix}_shadow_blur"
            filters.append(
                f"[{shifted}]gblur=sigma={ff_number(sigma)}:sigmaV={ff_number(sigma)}:"
                f"steps=2:planes=8[{shadow}]"
            )
        if shadow_only:
            output = shadow
        else:
            output = f"{prefix}_drop_shadow"
            filters.append(
                f"[{shadow}][{original}]overlay=eof_action=pass:repeatlast=0:"
                f"format=rgb:alpha=straight,format=rgba[{output}]"
            )
        fidelity = "approximate" if (softness_prop or {}).get("keyframes") else "calibrated"
        self.record_effect(comp, location, fidelity, adapter="alpha_shadow")
        return output

    def apply_mirror(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
    ) -> str:
        """Reflect the positive side of Premiere's directed mirror axis."""

        center_prop = indexed_prop(comp, 0)
        center_x = self.interpolation_expr(
            center_prop,
            0.5,
            f"{location}/center_x",
            vector_index=0,
            time_variable="T",
            time_offset=time_offset,
        )
        center_y = self.interpolation_expr(
            center_prop,
            0.5,
            f"{location}/center_y",
            vector_index=1,
            time_variable="T",
            time_offset=time_offset,
        )
        angle = self.interpolation_expr(
            indexed_prop(comp, 1),
            0.0,
            f"{location}/angle",
            time_variable="T",
            time_offset=time_offset,
        )
        radians = f"({angle})*PI/180"
        normal_x = f"cos({radians})"
        normal_y = f"sin({radians})"
        center_px = f"({center_x})*W"
        center_py = f"({center_y})*H"
        distance = (
            f"(X-({center_px}))*({normal_x})+"
            f"(Y-({center_py}))*({normal_y})"
        )
        source_x = f"if(gt(({distance}),0),X-2*({distance})*({normal_x}),X)"
        source_y = f"if(gt(({distance}),0),Y-2*({distance})*({normal_y}),Y)"
        output = f"{prefix}_mirror"
        filters.append(
            f"[{current}]format=rgba,geq="
            f"r={self.quote_expr(f'r(({source_x}),({source_y}))')}:"
            f"g={self.quote_expr(f'g(({source_x}),({source_y}))')}:"
            f"b={self.quote_expr(f'b(({source_x}),({source_y}))')}:"
            f"a={self.quote_expr(f'alpha(({source_x}),({source_y}))')}:"
            f"interpolation=bilinear[{output}]"
        )
        self.record_effect(comp, location, "calibrated", adapter="directed_axis_reflection")
        return output

    def apply_venetian_blinds(
        self, current, comp, filters, prefix, location, time_offset, pixel_scale,
    ):
        values = [self.interpolation_expr(indexed_prop(comp, i), default,
                    f"{location}/{name}", time_variable="T", time_offset=time_offset)
                  for i, default, name in [(0, 0, "completion"), (1, 0, "direction"),
                                          (2, 20, "width"), (3, 0, "feather")]]
        completion, direction, width, feather = values
        period = f"max(0.000001,({width})*{ff_number(pixel_scale)})"
        axis = f"X*sin(({direction})*PI/180)+Y*cos(({direction})*PI/180)"
        phase = f"mod(mod(({axis}),({period}))+({period}),({period}))"
        distance = f"abs(({phase})-({period})/2)"
        half_open = f"({period})*(1-clip(({completion})/100,0,1))/2"
        feather_px = f"max(0,({feather})*{ff_number(pixel_scale)})"
        gate = (f"if(lte(({completion}),0),1,if(gte(({completion}),100),0,"
                f"if(lte(({feather_px}),0.000001),lt(({distance}),({half_open})),"
                f"clip(0.5+(({half_open})-({distance}))/max(0.000001,({feather_px})),0,1))))")
        output = f"{prefix}_venetian_blinds"
        filters.append(f"[{current}]format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
                       f"a={self.quote_expr(f'alpha(X,Y)*({gate})')}[{output}]")
        self.record_effect(comp, location, "approximate", adapter="periodic_alpha_bands")
        return output

    def apply_replicate(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
    ) -> str:
        count = self.interpolation_expr(
            indexed_prop(comp, 0),
            2.0,
            f"{location}/count",
            time_variable="T",
            time_offset=time_offset,
        )
        safe_count = f"max(1,min(32,round({count})))"
        source_x = f"min(W-1,mod(X*({safe_count}),W))"
        source_y = f"min(H-1,mod(Y*({safe_count}),H))"
        output = f"{prefix}_replicate"
        filters.append(
            f"[{current}]format=rgba,geq="
            f"r={self.quote_expr(f'r(({source_x}),({source_y}))')}:"
            f"g={self.quote_expr(f'g(({source_x}),({source_y}))')}:"
            f"b={self.quote_expr(f'b(({source_x}),({source_y}))')}:"
            f"a={self.quote_expr(f'alpha(({source_x}),({source_y}))')}:"
            f"interpolation=bilinear[{output}]"
        )
        self.record_effect(comp, location, "calibrated", adapter="uniform_xy_tiling")
        return output

    def apply_wave_warp(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
    ) -> str:
        wave_type_prop = indexed_prop(comp, 0)
        if (wave_type_prop or {}).get("keyframes"):
            self.warn(
                "dynamic_wave_type_first_value",
                "Animated Wave Warp type uses its first value.",
                f"{location}/wave_type",
            )
        try:
            wave_type = int(prop_value(wave_type_prop, 0))
        except (TypeError, ValueError):
            wave_type = 0
        height = self.interpolation_expr(
            indexed_prop(comp, 1), 0.0, f"{location}/height",
            time_variable="T", time_offset=time_offset,
        )
        wavelength = self.interpolation_expr(
            indexed_prop(comp, 2), 100.0, f"{location}/width",
            time_variable="T", time_offset=time_offset,
        )
        direction = self.interpolation_expr(
            indexed_prop(comp, 3), 90.0, f"{location}/direction",
            time_variable="T", time_offset=time_offset,
        )
        speed = self.interpolation_expr(
            indexed_prop(comp, 4), 1.0, f"{location}/speed",
            time_variable="T", time_offset=time_offset,
        )
        phase = self.interpolation_expr(
            indexed_prop(comp, 6), 0.0, f"{location}/phase",
            time_variable="T", time_offset=time_offset,
        )
        radians = f"({direction})*PI/180"
        along_x = f"cos({radians})"
        along_y = f"sin({radians})"
        safe_width = f"max(0.001,abs(({wavelength})*{ff_number(self.proxy_scale)}))"
        source_time = f"T+({ff_number(time_offset)})"
        cycle = (
            f"2*PI*((X*({along_x})+Y*({along_y}))/({safe_width})-"
            f"({speed})*({source_time})+({phase})/360)"
        )
        if wave_type == 1:
            wave = f"if(gte(sin({cycle}),0),1,-1)"
            fidelity = "approximate"
            adapter = "square_wave_inverse_displacement"
        elif wave_type == 2:
            wave = f"2/PI*asin(sin({cycle}))"
            fidelity = "approximate"
            adapter = "triangle_wave_inverse_displacement"
        else:
            wave = f"sin({cycle})"
            fidelity = "calibrated" if wave_type == 0 else "approximate"
            adapter = "sine_wave_inverse_displacement"
            if wave_type not in (0, 1, 2):
                self.warn(
                    "wave_type_sine_approximation",
                    "This Wave Warp shape is approximated with a sine wave.",
                    f"{location}/wave_type",
                    wave_type=wave_type,
                )
        # Adobe defines Wave Height as peak-to-peak distance, so inverse-map
        # amplitude is half of the scaled parameter value.
        amplitude = f"({height})*{ff_number(self.proxy_scale)}/2"
        # The wave travels along the direction vector and displaces samples
        # perpendicular to it.  Clamp at the frame edge to approximate AE's
        # pinning modes without introducing transparent seams.
        source_x = f"max(0,min(W-1,X-(-({along_y}))*({amplitude})*({wave})))"
        source_y = f"max(0,min(H-1,Y-({along_x})*({amplitude})*({wave})))"
        output = f"{prefix}_wave_warp"
        filters.append(
            f"[{current}]format=rgba,geq="
            f"r={self.quote_expr(f'r(({source_x}),({source_y}))')}:"
            f"g={self.quote_expr(f'g(({source_x}),({source_y}))')}:"
            f"b={self.quote_expr(f'b(({source_x}),({source_y}))')}:"
            f"a={self.quote_expr(f'alpha(({source_x}),({source_y}))')}:"
            f"interpolation=bilinear[{output}]"
        )
        self.warn(
            "wave_warp_pinning_approximation",
            "Wave Warp pinning is approximated by clamping displaced samples at frame edges.",
            location,
            pinning=prop_value(indexed_prop(comp, 5), 0),
        )
        self.record_effect(comp, location, fidelity, adapter=adapter, wave_type=wave_type)
        return output

    def apply_corner_pin(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
    ) -> str:
        defaults = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
        coordinates: list[tuple[str, str]] = []
        for index, (default_x, default_y) in enumerate(defaults):
            prop = indexed_prop(comp, index)
            x_expr = self.interpolation_expr(
                prop, default_x, f"{location}/corner_{index}_x", vector_index=0,
                time_variable="T", time_offset=time_offset,
            )
            y_expr = self.interpolation_expr(
                prop, default_y, f"{location}/corner_{index}_y", vector_index=1,
                time_variable="T", time_offset=time_offset,
            )
            coordinates.append((f"({x_expr})*W", f"({y_expr})*H"))
        # FFmpeg 4.4 perspective DOES support per-frame expressions via `in`.
        # Convert the clip-local T clock to the input frame counter. The previous
        # adapter ignored every X coordinate and used a bilinear vertical warp.
        frame_clock = f"(in/{ff_number(self.args.fps)})"
        options = []
        for index, (x, y) in enumerate(coordinates):
            frame_x = re.sub(r'\bT\b', frame_clock, x)
            frame_y = re.sub(r'\bT\b', frame_clock, y)
            options.extend([
                f"x{index}={self.quote_expr(frame_x)}",
                f"y{index}={self.quote_expr(frame_y)}",
            ])
        warped = f"{prefix}_corner_pin_warp"
        filters.append(
            f"[{current}]format=yuva444p,perspective="
            + ":".join(options)
            + f":sense=destination:eval=frame:interpolation=linear,format=rgba[{warped}]"
        )
        # perspective clamps samples at image edges, including alpha. Mask the
        # destination quad explicitly so those clamped pixels cannot fill the
        # entire canvas outside an inset/sheared quadrilateral.
        init = ";".join(f"st({2*i+j},{expr})"
                        for i, point in enumerate(coordinates) for j, expr in enumerate(point))
        crosses = []
        for a, b in ((0, 1), (1, 3), (3, 2), (2, 0)):
            crosses.append(f"((ld({2*b})-ld({2*a}))*(Y-ld({2*a+1}))-"
                           f"(ld({2*b+1})-ld({2*a+1}))*(X-ld({2*a})))")
        positive = "*".join(f"gte({value},0)" for value in crosses)
        negative = "*".join(f"lte({value},0)" for value in crosses)
        area = "((ld(2)-ld(0))*(ld(5)-ld(1))-(ld(3)-ld(1))*(ld(4)-ld(0)))"
        alpha = (f"if(eq(X,0),({init}),0);alpha(X,Y)*"
                 f"min(1,({positive})+({negative}))*gt(abs({area}),0.000001)")
        output = f"{prefix}_corner_pin"
        filters.append(
            f"[{warped}]geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
            f"a={self.quote_expr(alpha)}[{output}]"
        )
        self.record_effect(
            comp,
            location,
            "approximate",
            adapter="projective_corner_pin_with_destination_alpha",
        )
        return output

    def apply_lens_distortion(
        self,
        current: str,
        comp: dict[str, Any],
        filters: list[str],
        prefix: str,
        location: str,
        time_offset: float,
    ) -> str:
        curvature = self.interpolation_expr(
            indexed_prop(comp, 0), 0.0, f"{location}/curvature",
            time_variable="T", time_offset=time_offset,
        )
        vertical = self.interpolation_expr(
            indexed_prop(comp, 1), 0.0, f"{location}/vertical_offset",
            time_variable="T", time_offset=time_offset,
        )
        horizontal = self.interpolation_expr(
            indexed_prop(comp, 2), 0.0, f"{location}/horizontal_offset",
            time_variable="T", time_offset=time_offset,
        )
        prism_v = keyframe_values(indexed_prop(comp, 3), 0.0)
        prism_h = keyframe_values(indexed_prop(comp, 4), 0.0)
        if any(abs(value) > 1e-9 for value in prism_v + prism_h):
            self.warn(
                "lens_distortion_prism_unsupported",
                "Lens Distortion prism/chromatic separation is not yet applied.",
                location,
            )
        center_x = f"W*(0.5+({horizontal})/200)"
        center_y = f"H*(0.5+({vertical})/200)"
        normalized_x = f"(X-({center_x}))/(W/2)"
        normalized_y = f"(Y-({center_y}))/(H/2)"
        radius2 = f"({normalized_x})^2+({normalized_y})^2"
        coefficient = f"max(-0.95,min(0.95,({curvature})/100))"
        radial_scale = f"1+({coefficient})*({radius2})"
        source_x = f"({center_x})+({normalized_x})*({radial_scale})*(W/2)"
        source_y = f"({center_y})+({normalized_y})*({radial_scale})*(H/2)"
        inside = (
            f"gte(({source_x}),0)*lt(({source_x}),W)*"
            f"gte(({source_y}),0)*lt(({source_y}),H)"
        )
        output = f"{prefix}_lens_distortion"
        filters.append(
            f"[{current}]format=rgba,geq="
            f"r={self.quote_expr(f'if(({inside}),r(({source_x}),({source_y})),255)')}:"
            f"g={self.quote_expr(f'if(({inside}),g(({source_x}),({source_y})),255)')}:"
            f"b={self.quote_expr(f'if(({inside}),b(({source_x}),({source_y})),255)')}:"
            f"a={self.quote_expr(f'if(({inside}),alpha(({source_x}),({source_y})),255)')}:"
            f"interpolation=bilinear[{output}]"
        )
        self.record_effect(comp, location, "approximate", adapter="radial_inverse_distortion")
        return output

    def apply_effect_stack(
        self,
        current: str,
        clip: dict[str, Any],
        filters: list[str],
        label_prefix: str,
        location: str,
        time_offset: float,
        source_width: int,
        source_height: int,
        width: int,
        height: int,
        render_duration: float,
        base_scale: float,
    ) -> tuple[str, int, int, float]:
        effect_number = 0
        geometry_source_size = (source_width * base_scale, source_height * base_scale)
        geometry_canvas_ready = False
        for comp in self._ordered_components(clip):
            match_name = str(comp.get("match_name") or "")
            if match_name not in CUSTOM_PIXEL_EFFECTS:
                continue
            prefix = f"{label_prefix}_fx{effect_number}"
            effect_location = f"{location}/{match_name}"
            effect_number += 1
            if match_name == "AE.ADBE AECrop":
                current = self.apply_ae_crop(current, comp, filters, prefix, effect_location, time_offset)
            elif match_name == "AE.ADBE Block Dissolve":
                current = self.apply_block_dissolve(current, comp, filters, prefix, effect_location, time_offset)
            elif match_name == "AE.ADBE Roughen Edges":
                current = self.apply_roughen_edges(current, comp, filters, prefix, effect_location, time_offset)
            elif match_name == "AE.ADBE Echo":
                current = self.apply_echo(current, comp, filters, prefix, effect_location, time_offset, render_duration)
            elif match_name == "AE.ADBE Tint":
                current = self.apply_tint(current, comp, filters, prefix, effect_location, time_offset)
            elif match_name == "AE.ADBE Ramp":
                current = self.apply_ramp(current, comp, filters, prefix, effect_location, time_offset)
            elif match_name in {"AE.ADBE Fast Blur", "AE.ADBE Gaussian Blur 2"}:
                current = self.apply_blur(current, comp, filters, prefix, effect_location, time_offset, base_scale)
            elif match_name == "AE.ADBE Motion Blur":
                current = self.apply_motion_blur(
                    current, comp, filters, prefix, effect_location, time_offset
                )
            elif match_name == "AE.ADBE Offset":
                current = self.apply_offset(current, comp, filters, prefix, effect_location, time_offset)
            elif match_name == "AE.ADBE Linear Wipe":
                current = self.apply_linear_wipe(current, comp, filters, prefix, effect_location, time_offset)
            elif match_name == "AE.ADBE Venetian Blinds":
                current = self.apply_venetian_blinds(
                    current, comp, filters, prefix, effect_location, time_offset,
                    source_width / max(1.0, self.root_source_width),
                )
            elif match_name == "AE.ADBE Invert":
                current = self.apply_invert(
                    current, comp, filters, prefix, effect_location, time_offset
                )
            elif match_name in {"AE.ADBE Noise", "AE.ADBE Noise2"}:
                current = self.apply_noise(
                    current, comp, filters, prefix, effect_location, time_offset
                )
            elif match_name == "AE.ADBE Turbulent Displace":
                current = self.apply_turbulent_displace(
                    current, comp, filters, prefix, effect_location, time_offset
                )
            elif match_name == "AE.ADBE Basic 3D":
                current, source_width, source_height, base_scale = self.apply_basic_3d(
                    current, comp, filters, prefix, effect_location, time_offset,
                    source_width, source_height, width, height, render_duration, base_scale,
                )
            elif match_name == "AE.ADBE Bevel Alpha":
                current = self.apply_bevel_alpha(
                    current, comp, filters, prefix, effect_location, time_offset
                )
            elif match_name == "AE.ADBE Ultra Key":
                current = self.apply_ultra_key(
                    current, comp, filters, prefix, effect_location, time_offset
                )
            elif match_name == "PR.ADBE Color Balance":
                current = self.apply_color_balance_rgb(current, comp, filters, prefix, effect_location, time_offset)
            elif match_name == "PR.ADBE Color Replace":
                current = self.apply_color_replace(current, comp, filters, prefix, effect_location, time_offset)
            elif match_name == "PR.ADBE Levels":
                current = self.apply_levels(current, comp, filters, prefix, effect_location, time_offset)
            elif match_name == "AE.ADBE Posterize Time":
                current = self.apply_posterize_time(current, comp, filters, prefix, effect_location, time_offset)
            elif match_name == "AE.ADBE Brightness & Contrast 2":
                current = self.apply_brightness_contrast(current, comp, filters, prefix, effect_location, time_offset)
            elif match_name == "AE.ADBE Lumetri":
                current = self.apply_lumetri_basic(
                    current, comp, filters, prefix, effect_location, time_offset
                )
            elif match_name == "AE.ADBE ProcAmp":
                current = self.apply_procamp(current, comp, filters, prefix, effect_location, time_offset)
            elif match_name == "AE.ADBE RGB Curves":
                current = self.apply_rgb_curves(current, comp, filters, prefix, effect_location)
            elif match_name == "AE.ADBE Horizontal Flip":
                output = f"{prefix}_hflip"
                filters.append(f"[{current}]hflip[{output}]")
                current = output
                self.record_effect(comp, effect_location, "exact", adapter="hflip")
            elif match_name == "AE.ADBE Vertical Flip":
                output = f"{prefix}_vflip"
                filters.append(f"[{current}]vflip[{output}]")
                current = output
                self.record_effect(comp, effect_location, "exact", adapter="vflip")
            elif match_name == "AE.ADBE Alpha Adjust":
                opacity = self.interpolation_expr(
                    indexed_prop(comp, 0),
                    100.0,
                    f"{effect_location}/opacity",
                    time_variable="T",
                    time_offset=time_offset,
                )
                output = f"{prefix}_alpha_adjust"
                filters.append(
                    f"[{current}]format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
                    f"a={self.quote_expr(f'alpha(X,Y)*max(0,min(1,({opacity})/100))')}"
                    f"[{output}]"
                )
                current = output
                self.record_effect(
                    comp,
                    effect_location,
                    "exact",
                    adapter="alpha_multiplier",
                )
            elif match_name == "AE.ADBE Mirror":
                mw, mh = source_width * base_scale, source_height * base_scale
                if mw < width or mh < height:
                    # Mirror may extend a nested source into its enclosing
                    # sequence (panoramic transitions use the reflected border).
                    cw, ch = max(width, even_ceil(mw)), max(height, even_ceil(mh))
                    expanded = f"{prefix}_mirror_canvas"
                    filters.append(f"[{current}]scale={max(1,round(mw))}:{max(1,round(mh))},"
                                   f"format=rgba,pad={cw}:{ch}:(ow-iw)/2:(oh-ih)/2:color=black@0[{expanded}]")
                    current, source_width, source_height, base_scale = expanded, cw, ch, 1.0
                    comp = copy.deepcopy(comp)
                    center = indexed_prop(comp, 0)
                    if center is not None:
                        def map_center(value):
                            return [.5+(vector_component(value,0,.5)-.5)*mw/cw,
                                    .5+(vector_component(value,1,.5)-.5)*mh/ch]
                        if 'value' in center: center['value'] = map_center(center['value'])
                        for frame in center.get('keyframes') or []:
                            frame['value'] = map_center(frame.get('value'))
                current = self.apply_mirror(
                    current, comp, filters, prefix, effect_location, time_offset
                )
            elif match_name in {"AE.ADBE Replicate", "PR.ADBE Replicate"}:
                current = self.apply_replicate(
                    current, comp, filters, prefix, effect_location, time_offset
                )
            elif match_name == "AE.ADBE Wave Warp":
                current = self.apply_wave_warp(
                    current, comp, filters, prefix, effect_location, time_offset
                )
            elif match_name == "AE.ADBE Corner Pin":
                current = self.apply_corner_pin(
                    current, comp, filters, prefix, effect_location, time_offset
                )
            elif match_name == "PR.ADBE Lens Distortion":
                current = self.apply_lens_distortion(
                    current, comp, filters, prefix, effect_location, time_offset
                )
            elif match_name in {"AE.ADBE Geometry2", "AE.ADBE Geometry"}:
                # Transform positions/anchors are normalized to the source,
                # not to the parent sequence. Keep that reference across all
                # Transform components, even after one expands the canvas.
                gw, gh = geometry_source_size
                # Preserve oversized nested pixels until after Transform;
                # cropping to the parent first destroys the overscan used by
                # panoramic slide/zoom transitions.
                geometry_width = max(width, even_ceil(gw))
                geometry_height = max(height, even_ceil(gh))
                if not (math.isclose(gw, width) and math.isclose(gh, height)):
                    if not geometry_canvas_ready:
                        scaled = f"{prefix}_source_scale"
                        canvas = f"{prefix}_source_canvas"
                        centered = f"{prefix}_source_centered"
                        filters.append(f"[{current}]scale={max(1, round(gw))}:{max(1, round(gh))},format=rgba[{scaled}]")
                        filters.append(f"color=c=black@0:s={geometry_width}x{geometry_height}:r={ff_number(self.args.fps)}:d={ff_number(self.padded_filter_duration(render_duration))},format=rgba[{canvas}]")
                        filters.append(f"[{canvas}][{scaled}]overlay=x=(W-w)/2:y=(H-h)/2:format=auto:eof_action=pass:repeatlast=0[{centered}]")
                        current, source_width, source_height, base_scale = centered, geometry_width, geometry_height, 1.0
                        geometry_canvas_ready = True
                    comp = copy.deepcopy(comp)
                    for index in (0, 1):
                        prop = indexed_prop(comp, index)
                        if prop is None:
                            continue
                        def map_point(value):
                            return [0.5 + (vector_component(value, axis, 0.5) - 0.5) * size / extent
                                    for axis, size, extent in ((0, gw, geometry_width), (1, gh, geometry_height))]
                        if 'value' in prop:
                            prop['value'] = map_point(prop['value'])
                        for keyframe in prop.get('keyframes') or []:
                            keyframe['value'] = map_point(keyframe.get('value'))
                current, source_width, source_height, base_scale = self.apply_geometry_effect(
                    current, comp, filters, prefix, effect_location, time_offset,
                    source_width, source_height, geometry_width, geometry_height, render_duration, base_scale,
                )
            elif match_name == "AE.ADBE Drop Shadow":
                current = self.apply_drop_shadow(
                    current, comp, filters, prefix, effect_location, time_offset,
                    source_width, source_height, base_scale,
                )
        return current, source_width, source_height, base_scale

    def clip_layer(
        self,
        seq: dict[str, Any],
        track: dict[str, Any],
        clip: dict[str, Any],
        width: int,
        height: int,
        render_duration: float,
        argv: list[str],
        filters: list[str],
        label_prefix: str,
    ) -> str:
        sequence_name = str(seq.get("name") or "")
        track_index = int(track.get("index") or 0)
        location = f"{sequence_name}/V{track_index + 1}/{clip.get('name')}"
        clip_start = seconds(clip.get("start"))
        clip_end = min(seconds(clip.get("end")), render_duration)
        keyframe_time_offset = clip_keyframe_time_offset(clip)
        # Filters before the timeline setpts use a zero-based clip clock;
        # overlay expressions after setpts use the sequence clock.
        local_keyframe_time_offset = keyframe_time_offset + clip_start
        clip_duration = max(1.0 / self.args.fps, clip_end - clip_start)
        project_item = clip.get("project_item") or {}
        nested = bool(project_item.get("is_sequence"))
        graphic_components = list(clip.get("components") or [])
        if not any(item.get("match_name") == "AE.ADBE Text" for item in graphic_components):
            graphic_components.extend(project_item.get("generated_components") or [])
        generated = (
            project_item.get("generated_type") == "graphic_generated_item"
            or any(
            item.get("match_name") == "AE.ADBE Text"
            for item in graphic_components
            )
            or (
                not project_item
                and str(clip.get("name") or "").strip().lower()
                in {"graphic", "图形"}
            )
        ) and not nested and not project_item.get("media_path")
        synthetic_spec = project_item.get("synthetic_spec") or {}
        internal_titles = (
            self.decode_internal_title(project_item)
            if getattr(self.args, "prefer_decoded_internal_titles", False)
            else []
        )
        generated_color = synthetic_spec.get("kind") == "color_matte"
        generated_black = str(project_item.get("name") or clip.get("name") or "").strip().lower() == "black video"
        is_adjustment = self.is_adjustment_layer_clip(clip)
        is_unsupported_vector_art = str(project_item.get("media_path") or "").lower().endswith(
            ".ai"
        )
        source_width = width
        source_height = height
        base_scale = 1.0

        if nested:
            nested_seq = self.sequence_for_project_item(project_item)
            nested_in_point = seconds(clip.get("in_point"))
            nested_path = self.nested_prerender(nested_seq)
            using_nested_prerender = nested_path is not None
            if nested_path is None:
                nested_path = self.render_sequence(
                    nested_seq,
                    final=False,
                    max_duration=nested_in_point + clip_duration,
                )
            source_width, source_height, _ = self.dimensions(nested_seq)
            if using_nested_prerender:
                nested_probe = self.probe(nested_path)
                sample_aspect_ratio = ffprobe_ratio(
                    nested_probe.get("sample_aspect_ratio")
                )
                if not math.isclose(sample_aspect_ratio, 1.0, rel_tol=1e-6):
                    source_width = even_ceil(source_width * sample_aspect_ratio)
                    self.warn(
                        "nested_prerender_sample_aspect_ratio",
                        "Nested prerender width was normalized for non-square pixels.",
                        location,
                        source=str(nested_path),
                        sample_aspect_ratio=nested_probe.get("sample_aspect_ratio"),
                    )
            input_index = self.add_input(
                argv,
                nested_path,
                clip_duration,
                nested_in_point,
                False,
            )
            current = f"{label_prefix}_src"
            source_chain = (
                f"[{input_index}:v]trim=duration={ff_number(clip_duration)},"
                "setpts=PTS-STARTPTS,format=rgba"
            )
            if (
                using_nested_prerender
                and self.args.nested_prerender_black_alpha
                and not str(nested_probe.get("pix_fmt") or "").startswith(
                    ("argb", "rgba", "abgr", "bgra", "yuva", "gbrap")
                )
            ):
                source_chain += ",colorkey=black:0.02:0.06"
                self.warn(
                    "nested_prerender_black_alpha",
                    "Near-black pixels in an opaque nested prerender were restored to alpha.",
                    location,
                    source=str(nested_path),
                )
            elif (
                using_nested_prerender
                and getattr(self.args, "empty_nested_prerender_transparent", True)
                and not str(nested_probe.get("pix_fmt") or "").startswith(
                    ("argb", "rgba", "abgr", "bgra", "yuva", "gbrap")
                )
                and int(track.get("index", track_index)) not in self.matte_referenced_tracks(seq)
                and self.video_is_uniformly_black(
                    nested_path, float(nested_probe.get("duration") or clip_duration)
                )
            ):
                # An empty nested sequence prerendered without alpha decodes as
                # opaque black and would hide every lower track.  Premiere
                # composites it as transparent.  Matte providers are excluded so
                # a deliberately black matte source keeps its luma.
                source_chain += ",colorchannelmixer=aa=0"
                self.warn(
                    "empty_nested_prerender_transparent",
                    "An alpha-less nested prerender that is black in every sampled "
                    "frame was composited as transparent instead of occluding lower tracks.",
                    location,
                    source=str(nested_path),
                )
            filters.append(f"{source_chain}[{current}]")
        elif internal_titles:
            internal_components = []
            for index, title in enumerate(internal_titles):
                if title.get("kind") == "rectangle":
                    continue
                internal_components.append(
                    {
                        "index": index,
                        "match_name": "AE.ADBE Text",
                        "properties": [
                            {
                                "index": 0,
                                "value": {
                                    "text": title["text"],
                                    "alignment": title["alignment"],
                                    "style": {
                                        "font_name": {"value": title["font_name"]},
                                        "font_size": {"value": title["font_size"]},
                                        "fill_color": {"value": title["fill"]},
                                    },
                                },
                            },
                            {
                                "index": 1,
                                "properties": [
                                    {"index": 2, "value": title["position"]},
                                    {"index": 4, "value": 100},
                                    {"index": 7, "value": 100},
                                ],
                            },
                        ],
                    }
                )
            title_frame = internal_titles[0]["frame_size"]
            graphic_clip = dict(clip)
            graphic_clip["components"] = internal_components
            graphic_clip["frame_size"] = {
                "width": title_frame[0],
                "height": title_frame[1],
            }
            native_title_width = max(1, int(title_frame[0]))
            native_title_height = max(1, int(title_frame[1]))
            current, source_width, source_height = self.generated_graphic(
                graphic_clip,
                native_title_width,
                native_title_height,
                clip_duration,
                label_prefix,
                filters,
                location,
                local_keyframe_time_offset,
            )
            if (source_width, source_height) != (width, height):
                # Premiere rasterizes legacy titles in their sequence canvas
                # before the proxy/final resize. Drawing directly at proxy
                # size thickens narrow glyphs and makes them leak through
                # animated track-matte edges during entrances and exits.
                proxy_title = f"{label_prefix}_title_proxy"
                filters.append(
                    f"[{current}]scale={width}:{height}:flags=lanczos,"
                    f"format=rgba[{proxy_title}]"
                )
                current = proxy_title
                source_width = width
                source_height = height
            for shape_index, title in enumerate(internal_titles):
                if title.get("kind") != "rectangle":
                    continue
                if title["rotation"] != 0:
                    self.warn("internal_title_shape_rotation_unsupported", "Rectangle rotation is not yet rendered.", location)
                x, y, sw, sh = title["rect"]
                fw, fh = title["frame_size"]
                red, green, blue, alpha = title["rgba"]
                output = f"{label_prefix}_title_shape{shape_index}"
                filters.append(f"[{current}]drawbox=x={ff_number(x*width/fw)}:y={ff_number(y*height/fh)}:"
                               f"w={ff_number(sw*width/fw)}:h={ff_number(sh*height/fh)}:"
                               f"color=0x{red:02x}{green:02x}{blue:02x}@{ff_number(alpha/255)}:t=fill:replace=1[{output}]")
                current = output
            self.warn(
                "internal_title_decoded",
                "Premiere Internal Title was decoded from CompressedTitle XML.",
                location,
                text=[title["text"] for title in internal_titles],
            )
        elif generated:
            graphic_clip = clip
            if graphic_components != list(clip.get("components") or []):
                graphic_clip = dict(clip)
                graphic_clip["components"] = graphic_components
            # A flattened graphic retains its authoring raster canvas. Drawing
            # it at the destination sequence size would stretch its text before
            # the composed clip Motion is applied (e.g. 398x40 -> 1920x1080).
            graphic_frame = graphic_clip.get("frame_size") or seq.get("frame_size") or {}
            raster_scale = width / max(1, int((seq.get("frame_size") or {}).get("width") or width))
            raster_width = even_ceil(int(graphic_frame.get("width") or width) * raster_scale)
            raster_height = even_ceil(int(graphic_frame.get("height") or height) * raster_scale)
            current, source_width, source_height = self.generated_graphic(
                graphic_clip,
                raster_width,
                raster_height,
                clip_duration,
                label_prefix,
                filters,
                location,
                local_keyframe_time_offset,
            )
            if not any(item.get("match_name") == "AE.ADBE Text" for item in graphic_components):
                self.warn(
                    "generated_non_text_graphic_transparent",
                    "Generated shape/graphic has no decodable text component; using a transparent approximation.",
                    location,
                )
        elif generated_color or generated_black:
            rgba = synthetic_spec.get("rgba") or [0, 0, 0, 255]
            try:
                red, green, blue, alpha = [int(value) for value in rgba[:4]]
            except (TypeError, ValueError):
                red, green, blue, alpha = 0, 0, 0, 255
            color = f"0x{red:02x}{green:02x}{blue:02x}@{ff_number(max(0,min(255,alpha))/255.0)}"
            color_frame = clip.get("frame_size") or seq.get("frame_size") or {}
            raster_scale = width / max(1, int((seq.get("frame_size") or {}).get("width") or width))
            color_width = even_ceil(int(color_frame.get("width") or width) * raster_scale)
            color_height = even_ceil(int(color_frame.get("height") or height) * raster_scale)
            current = f"{label_prefix}_synthetic_color"
            filters.append(
                f"color=c={color}:s={color_width}x{color_height}:r={ff_number(self.args.fps)}:"
                f"d={ff_number(self.padded_filter_duration(clip_duration))},format=rgba[{current}]"
            )
            source_width, source_height, base_scale = color_width, color_height, 1.0
        elif is_adjustment:
            current = f"{label_prefix}_adjustment_placeholder"
            filters.append(
                f"color=c=black@0:s={width}x{height}:r={ff_number(self.args.fps)}:"
                f"d={ff_number(self.padded_filter_duration(clip_duration))},format=rgba[{current}]"
            )
            source_width, source_height, base_scale = width, height, 1.0
            self.warn(
                "adjustment_layer_requires_sequence_context",
                "Adjustment Layer is kept transparent; its effects require sequence-level application.",
                location,
            )
        elif is_unsupported_vector_art:
            current = f"{label_prefix}_vector_art_placeholder"
            filters.append(
                f"color=c=black@0:s={width}x{height}:r={ff_number(self.args.fps)}:"
                f"d={ff_number(self.padded_filter_duration(clip_duration))},format=rgba[{current}]"
            )
            source_width, source_height, base_scale = width, height, 1.0
            self.warn(
                "unsupported_vector_art_transparent",
                "Adobe Illustrator media is not decoded by FFmpeg; using a transparent approximation.",
                location,
                media_path=project_item.get("media_path"),
            )
        elif not project_item.get("media_path"):
            current = f"{label_prefix}_missing_source_placeholder"
            filters.append(
                f"color=c=black@0:s={width}x{height}:r={ff_number(self.args.fps)}:"
                f"d={ff_number(self.padded_filter_duration(clip_duration))},format=rgba[{current}]"
            )
            source_width, source_height, base_scale = width, height, 1.0
            self.warn(
                "missing_internal_source_transparent",
                "Premiere internal media has no decodable path; using a transparent approximation.",
                location,
                project_item=project_item.get("name"),
            )
        else:
            original_path = str(project_item.get("media_path") or "")
            media_path = self.resolve_media(original_path)
            probe = self.probe(media_path)
            physical_source_width = int(probe.get("width") or width)
            physical_source_height = int(probe.get("height") or height)
            clip_frame_size = clip.get("frame_size") or {}
            has_geometry_transform = component(clip, "AE.ADBE Geometry") is not None
            # VideoClipTrackItem.FrameRect is Premiere's logical pixel canvas
            # for the clip.  It can differ from the decoded file dimensions
            # (for example a 1920x1080 placeholder exposed as 960x540).  Every
            # downstream 100% scale and effect coordinate is relative to this
            # logical canvas, not to the physical decoder frame.
            logical_width = int(clip_frame_size.get("width") or physical_source_width)
            logical_height = int(clip_frame_size.get("height") or physical_source_height)
            physical_aspect = physical_source_width / max(1, physical_source_height)
            logical_aspect = logical_width / max(1, logical_height)
            frame_rect_is_resolution_proxy = math.isclose(
                physical_aspect,
                logical_aspect,
                rel_tol=0.01,
                abs_tol=0.01,
            )
            # A same-aspect FrameRect is a logical resolution proxy.  A
            # different-aspect FrameRect is the clip/sequence canvas around
            # the media (for example a square logo on a 16:9 timeline) and
            # must not be used to stretch the decoded pixels.
            use_logical_frame = (
                not has_geometry_transform and frame_rect_is_resolution_proxy
                and not (media_path.suffix.lower() in STILL_EXTENSIONS
                         and clip_frame_size.get('source') == 'VideoClipTrackItem.FrameRect')
            )
            source_width = logical_width if use_logical_frame else physical_source_width
            source_height = logical_height if use_logical_frame else physical_source_height
            base_scale = width / max(
                1, int((seq.get("frame_size") or {}).get("width") or width)
            )
            is_still = media_path.suffix.lower() in STILL_EXTENSIONS
            if (not is_still
                and getattr(self.args, 'empty_nested_prerender_transparent', True)
                and track_index not in self.pixel_matte_source_tracks(seq)):
                cache_root = os.environ.get('TMPDIR') or str(self.output_dir / 'pixel-cache')
                recovered = recover_generated_alpha(media_path, str(project_item.get('node_id') or ''),
                    self.args.ffmpeg, int(getattr(self.args, 'ffmpeg_threads', 2) or 2), cache_root)
                if recovered:
                    alpha_path, command, info = recovered
                    self.warn('generated_nested_alpha_recovered',
                        'Generated sequence alpha was recovered from its archived input and filter recipe; original opaque black content is preserved.',
                        location, **info)
                    if command:
                        self.commands.append(CommandRecord(sequence=str(project_item.get('name')),
                            kind='generated-nested-alpha', output=str(alpha_path), filter_script=None,
                            argv=command, status='completed', returncode=0))
                    media_path = alpha_path
            image_sequence = self.detect_image_sequence(media_path) if is_still else None
            image_sequence_fps = None
            if image_sequence:
                frame_count = image_sequence[2]
                project_in = seconds(project_item.get("in_point"))
                project_out = seconds(project_item.get("out_point"))
                project_duration = project_out - project_in
                if project_duration > 1e-6:
                    image_sequence_fps = frame_count / project_duration
                    self.detected_image_sequences[str(media_path)]["source_fps"] = image_sequence_fps
                    self.detected_image_sequences[str(media_path)]["fps_source"] = (
                        "project_item_duration"
                    )
                else:
                    self.warn(
                        "image_sequence_fps_fallback",
                        "Image-sequence source duration is unavailable; output FPS is used as input FPS.",
                        location,
                        output_fps=self.args.fps,
                    )
            input_index = self.add_input(
                argv,
                media_path,
                clip_duration,
                seconds(clip.get("in_point")) if (not is_still or image_sequence) else 0.0,
                is_still,
                image_sequence,
                image_sequence_fps,
            )
            current = f"{label_prefix}_src"
            source_rate=1.0
            full_timeline_span=seconds(clip.get('end'))-seconds(clip.get('start'))
            declared_source_span=seconds(clip.get('out_point'))-seconds(clip.get('in_point'))
            if (not is_still or image_sequence) and full_timeline_span>0 and declared_source_span>0:
                rate=declared_source_span/full_timeline_span
                if not math.isclose(rate,1.0,rel_tol=.001,abs_tol=.001):
                    source_rate=rate
                    self.warn('constant_source_rate_recovered',
                        'Playback uses the declared source interval over the original clip timeline interval, not 1x followed by a frozen end frame.',
                        location,source_rate=rate,source_span=declared_source_span,
                        original_timeline_span=full_timeline_span)
            retime=(f'setpts=(PTS-STARTPTS)/{ff_number(source_rate)},' if source_rate!=1 else 'setpts=PTS-STARTPTS,')
            padding=(f'tpad=stop_mode=clone:stop_duration={ff_number(clip_duration)},trim=duration={ff_number(clip_duration)},'
                     if source_rate!=1 else '')
            filters.append(
                f"[{input_index}:v]trim=duration={ff_number(clip_duration*source_rate)},"
                f"{retime}fps={ff_number(self.args.fps)},{padding}"
                f"format=rgba[{current}]"
            )
            if self.nested_prerender_needs_alpha(
                seq, track_index, clip, media_path, is_still, location,
                generated_color or generated_black,
            ):
                keyed = f"{label_prefix}_prerender_alpha"
                filters.append(f"[{current}]colorkey=black:0.02:0.06[{keyed}]")
                current = keyed
            if (
                source_width != physical_source_width
                or source_height != physical_source_height
            ):
                logical = f"{label_prefix}_logical_frame"
                filters.append(
                    f"[{current}]scale={source_width}:{source_height}:"
                    f"flags=lanczos,format=rgba[{logical}]"
                )
                current = logical

        # Vector Motion acts on the generated graphic before clip Motion.
        group = component(clip, "AE.ADBE Graphic Group")
        if generated and group is not None:
            group_geometry = {
                "match_name": "AE.ADBE Geometry2",
                "properties": [
                    {**(indexed_prop(group, 5) or {}), "index": 0},
                    {**(indexed_prop(group, 0) or {}), "index": 1},
                    {**(indexed_prop(group, 3) or {"value": True}), "index": 2},
                    {**(indexed_prop(group, 1) or {"value": 100}), "index": 3},
                    {**(indexed_prop(group, 2) or {"value": 100}), "index": 4},
                    {"index": 5, "value": 0},
                    {"index": 6, "value": 0},
                    {**(indexed_prop(group, 4) or {"value": 0}), "index": 7},
                    {"index": 8, "value": 100},
                    {"index": 10, "value": 0},
                    {"index": 11, "value": 1},
                ],
            }
            current, source_width, source_height, base_scale = self.apply_geometry_effect(
                current,
                group_geometry,
                filters,
                f"{label_prefix}_vector",
                f"{location}/vector_motion",
                local_keyframe_time_offset,
                source_width,
                source_height,
                source_width,
                source_height,
                render_duration,
                1.0,
                position_space="canvas",
            )

        has_ae_crop = component(clip, "AE.ADBE AECrop") is not None
        if is_adjustment:
            for comp_item in self._ordered_components(clip):
                if str(comp_item.get("match_name") or "") in CUSTOM_PIXEL_EFFECTS:
                    self.record_effect(
                        comp_item,
                        f"{location}/{comp_item.get('match_name')}",
                        "unsupported",
                        adapter="adjustment_layer_pending",
                    )
        else:
            current, source_width, source_height, base_scale = self.apply_effect_stack(
                current,
                clip,
                filters,
                label_prefix,
                location,
                local_keyframe_time_offset,
                source_width,
                source_height,
                width,
                height,
                render_duration,
                base_scale,
            )

        current = self.apply_opacity_masks(
            current,
            clip,
            filters,
            label_prefix,
            location,
            source_width,
            source_height,
            argv=argv,
            render_duration=render_duration,
        )

        motion = component(clip, "AE.ADBE Motion")
        position_prop = indexed_prop(motion, 0)
        scale_prop = indexed_prop(motion, 1)
        scale_width_prop = indexed_prop(motion, 2)
        uniform_prop = indexed_prop(motion, 3)
        rotation_prop = indexed_prop(motion, 4)
        anchor_prop = indexed_prop(motion, 5)
        crop_props = [indexed_prop(motion, index) for index in range(7, 11)]

        dynamic_crop = any((prop or {}).get("keyframes") for prop in crop_props)
        crop_values: list[float] = []
        for crop_index, crop_prop in enumerate(crop_props):
            raw_value = prop_value(crop_prop, 0.0)
            try:
                crop_value = max(0.0, min(99.0, float(raw_value)))
            except (TypeError, ValueError):
                crop_value = 0.0
            crop_values.append(crop_value)
        left, top, right, bottom = crop_values
        if left + right >= 100 or top + bottom >= 100:
            self.warn(
                "invalid_crop",
                "Crop percentages remove the whole frame; crop was disabled.",
                location,
                values=crop_values,
            )
            left = top = right = bottom = 0.0
        cropped_width = max(1.0, source_width * (1.0 - (left + right) / 100.0))
        cropped_height = max(1.0, source_height * (1.0 - (top + bottom) / 100.0))
        if dynamic_crop:
            crop_exprs = [
                self.interpolation_expr(
                    prop, 0.0, f"{location}/crop[{index}]",
                    time_variable="T", time_offset=local_keyframe_time_offset,
                )
                for index, prop in enumerate(crop_props)
            ]
            crop_left, crop_top, crop_right, crop_bottom = crop_exprs
            visible = (
                f"gte(X,W*max(0,min(99,({crop_left})))/100)*"
                f"lt(X,W*(1-max(0,min(99,({crop_right})))/100))*"
                f"gte(Y,H*max(0,min(99,({crop_top})))/100)*"
                f"lt(Y,H*(1-max(0,min(99,({crop_bottom})))/100))"
            )
            next_label = f"{label_prefix}_dynamic_crop"
            filters.append(
                f"[{current}]geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
                f"a={self.quote_expr(f'alpha(X,Y)*({visible})')}[{next_label}]"
            )
            current = next_label
        elif any(value != 0.0 for value in (left, top, right, bottom)):
            next_label = f"{label_prefix}_crop"
            filters.append(
                f"[{current}]crop=w={max(1, int(round(cropped_width)))}:"
                f"h={max(1, int(round(cropped_height)))}:"
                f"x={max(0, int(round(source_width * left / 100.0)))}:"
                f"y={max(0, int(round(source_height * top / 100.0)))}"
                f"[{next_label}]"
            )
            current = next_label

        # Apply opacity before frame-evaluated scaling.  FFmpeg 4.x can abort
        # inside libavfilter when a dynamic scale is followed by geq's packed
        # RGBA -> planar GBRAP conversion and the frame dimensions change.
        # Opacity is pixel-local, so moving it before Motion Scale is visually
        # equivalent and lets us normalize the scale input to packed RGBA.
        opacity_prop = indexed_prop(component(clip, "AE.ADBE Opacity"), 0)
        opacity_expr = self.interpolation_expr(
            opacity_prop, 100.0, f"{location}/opacity", time_variable="T",
            time_offset=local_keyframe_time_offset,
        )
        opacity_keyframes = (opacity_prop or {}).get("keyframes") or []
        static_opacity = not opacity_keyframes
        try:
            opacity_value = float(prop_value(opacity_prop, 100.0))
        except (TypeError, ValueError):
            opacity_value = 100.0
        # Predicted online states are untrusted.  Premiere's opacity domain is
        # [0, 100], while colorchannelmixer only accepts alpha multipliers in
        # [-2, 2].  Clamp here so a malformed prediction cannot abort a nested
        # render and silently turn the whole nested sequence transparent.
        opacity_value = max(0.0, min(100.0, opacity_value))
        if static_opacity and abs(opacity_value - 100.0) > 1e-9:
            opaque = f"{label_prefix}_opacity"
            filters.append(
                f"[{current}]colorchannelmixer=aa={ff_number(opacity_value / 100.0)}"
                f"[{opaque}]"
            )
            current = opaque
        elif not static_opacity:
            opaque = f"{label_prefix}_opacity"
            alpha_multiplier = f"max(0,min(1,({opacity_expr})/100))"
            filters.append(
                f"[{current}]geq="
                f"r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
                f"a={self.quote_expr(f'alpha(X,Y)*({alpha_multiplier})')}"
                f"[{opaque}]"
            )
            current = opaque

        # overlay rounds its x/y placement to whole pixels.  For animated
        # Motion that changes the apparent center of a flattened child clip,
        # that rounding can move the result by more than one output pixel.
        # Sample the source onto a fixed destination canvas instead.  Keep the
        # existing path for static Motion and cropped clips; their raster and
        # crop behavior is independent of this subpixel correction.
        animated_motion = any(
            (prop or {}).get("keyframes")
            for prop in (position_prop, scale_prop, scale_width_prop,
                         rotation_prop, anchor_prop)
        )
        if animated_motion and not dynamic_crop and not any(
            abs(value) > 1e-9 for value in (left, top, right, bottom)
        ):
            packed = f"{label_prefix}_motion_subpixel_source"
            filters.append(f"[{current}]format=rgba[{packed}]")
            work_width = max(width, source_width)
            work_height = max(height, source_height)
            padded = f"{label_prefix}_motion_subpixel_padded"
            filters.append(
                f"[{packed}]pad=w={work_width}:h={work_height}:x=0:y=0:"
                f"color=black@0[{padded}]"
            )
            uniform = bool(prop_value(uniform_prop, True))
            motion_time = local_keyframe_time_offset
            sx_percent = self.interpolation_expr(
                scale_prop if uniform else scale_width_prop, 100.0,
                f"{location}/scale_x", time_variable="T", time_offset=motion_time,
            )
            sy_percent = self.interpolation_expr(
                scale_prop, 100.0, f"{location}/scale_y",
                time_variable="T", time_offset=motion_time,
            )
            pos_x = self.interpolation_expr(
                position_prop, 0.5, f"{location}/position", vector_index=0,
                time_variable="T", time_offset=motion_time,
            )
            pos_y = self.interpolation_expr(
                position_prop, 0.5, f"{location}/position", vector_index=1,
                time_variable="T", time_offset=motion_time,
            )
            anchor_x = self.interpolation_expr(
                anchor_prop, 0.5, f"{location}/anchor", vector_index=0,
                time_variable="T", time_offset=motion_time,
            )
            anchor_y = self.interpolation_expr(
                anchor_prop, 0.5, f"{location}/anchor", vector_index=1,
                time_variable="T", time_offset=motion_time,
            )
            rotation = self.interpolation_expr(
                rotation_prop, 0.0, f"{location}/rotation",
                time_variable="T", time_offset=motion_time,
            )
            sx = f"max(0.0001,{ff_number(base_scale)}*max(0.01,min(2000,({sx_percent})))/100)"
            sy = f"max(0.0001,{ff_number(base_scale)}*max(0.01,min(2000,({sy_percent})))/100)"
            setup = ";".join(
                f"st({index},{value})" for index, value in enumerate((
                    sx, sy, f"({pos_x})*{width}", f"({pos_y})*{height}",
                    f"({anchor_x})*{source_width}",
                    f"({anchor_y})*{source_height}",
                    f"cos(({rotation})*PI/180)",
                    f"sin(({rotation})*PI/180)",
                ))
            )
            dx = "(X-ld(2))"
            dy = "(Y-ld(3))"
            sample_x = f"ld(4)+({dx}*ld(6)+{dy}*ld(7))/ld(0)"
            sample_y = f"ld(5)+(-{dx}*ld(7)+{dy}*ld(6))/ld(1)"
            read_x = f"max(0,min({source_width - 1},({sample_x})))"
            read_y = f"max(0,min({source_height - 1},({sample_y})))"
            inside = (
                f"gte(({sample_x}),-1)*lt(({sample_x}),{source_width})*"
                f"gte(({sample_y}),-1)*lt(({sample_y}),{source_height})"
            )
            edge_coverage = (
                f"max(0,min(1,({sample_x})+1))*"
                f"max(0,min(1,{source_width}-({sample_x})))*"
                f"max(0,min(1,({sample_y})+1))*"
                f"max(0,min(1,{source_height}-({sample_y})))"
            )
            def row_cached(expression):
                return self.quote_expr(f"if(eq(X,0),({setup}),0);{expression}")
            transformed = f"{label_prefix}_motion_subpixel"
            filters.append(
                f"[{padded}]geq="
                f"r={row_cached(f'if(({inside}),r(({read_x}),({read_y})),0)')}:"
                f"g={row_cached(f'if(({inside}),g(({read_x}),({read_y})),0)')}:"
                f"b={row_cached(f'if(({inside}),b(({read_x}),({read_y})),0)')}:"
                f"a={row_cached(f'if(({inside}),alpha(({read_x}),({read_y}))*({edge_coverage}),0)')}:"
                f"interpolation=bilinear[{transformed}]"
            )
            current = transformed
            if work_width != width or work_height != height:
                cropped = f"{label_prefix}_motion_subpixel_canvas"
                filters.append(f"[{current}]crop={width}:{height}:0:0[{cropped}]")
                current = cropped
            timed = f"{label_prefix}_timed"
            filters.append(
                f"[{current}]setpts=PTS-STARTPTS+{ff_number(clip_start)}/TB[{timed}]"
            )
            canvas = f"{label_prefix}_canvas"
            layer = f"{label_prefix}_layer"
            filters.append(
                f"color=c=black@0.0:s={width}x{height}:r={ff_number(self.args.fps)}:"
                f"d={ff_number(self.padded_filter_duration(render_duration))},format=rgba[{canvas}]"
            )
            filters.append(
                f"[{canvas}][{timed}]overlay=x=0:y=0:"
                f"eof_action=pass:repeatlast=0:format=auto:"
                f"enable='between(t,{ff_number(clip_start)},{ff_number(clip_end)})'"
                f"[{layer}]"
            )
            return layer

        packed = f"{label_prefix}_packed"
        filters.append(f"[{current}]format=rgba[{packed}]")
        current = packed

        uniform = bool(prop_value(uniform_prop, True))
        scale_y_expr = self.interpolation_expr(
            scale_prop, 100.0, f"{location}/scale",
            time_offset=local_keyframe_time_offset,
        )
        scale_x_expr = (
            scale_y_expr
            if uniform
            else self.interpolation_expr(
                scale_width_prop, 100.0, f"{location}/scale_width",
                time_offset=local_keyframe_time_offset,
            )
        )
        # Keep malformed model predictions within a useful, bounded Premiere
        # scale domain.  This also prevents an accidental enormous allocation
        # in libswscale.
        safe_scale_x_expr = f"max(0.01,min(2000,({scale_x_expr})))"
        safe_scale_y_expr = f"max(0.01,min(2000,({scale_y_expr})))"
        scaled_width_expr = (
            f"{ff_number(cropped_width * base_scale / 100.0)}*({safe_scale_x_expr})"
        )
        scaled_height_expr = (
            f"{ff_number(cropped_height * base_scale / 100.0)}*({safe_scale_y_expr})"
        )
        scale_flags = "bicubic" if has_ae_crop else "lanczos"
        scale_x_values = keyframe_values(
            scale_prop if uniform else scale_width_prop, 100.0
        )
        scale_y_values = keyframe_values(scale_prop, 100.0)
        max_scale_x = max(
            0.01,
            min(2000.0, max(scale_x_values, default=100.0)),
        )
        max_scale_y = max(
            0.01,
            min(2000.0, max(scale_y_values, default=100.0)),
        )
        dynamic_scale = bool(
            (scale_prop or {}).get("keyframes")
            or (
                not uniform
                and (scale_width_prop or {}).get("keyframes")
            )
        )
        dynamic_canvas_width: int | None = None
        dynamic_canvas_height: int | None = None
        if dynamic_scale:
            # FFmpeg 4.x can corrupt memory when the scale filter changes the
            # dimensions of packed RGBA frames over time, especially before a
            # qtrle nested output.  Render the animation inside one fixed-size
            # transparent canvas instead.  The inverse sampling keeps the
            # visible scale curve while every frame retains identical strides.
            max_content_width = max(
                2, even_ceil(cropped_width * base_scale * max_scale_x / 100.0)
            )
            max_content_height = max(
                2, even_ceil(cropped_height * base_scale * max_scale_y / 100.0)
            )
            dynamic_canvas_width = even_ceil(max_content_width * 1.25 + 4)
            dynamic_canvas_height = even_ceil(max_content_height * 1.25 + 4)
            maximum = f"{label_prefix}_scale_maximum"
            fixed = f"{label_prefix}_scale_fixed_canvas"
            filters.append(
                f"[{current}]scale={max_content_width}:{max_content_height}:"
                f"flags={scale_flags},format=rgba[{maximum}]"
            )
            filters.append(
                f"[{maximum}]pad=w={dynamic_canvas_width}:h={dynamic_canvas_height}:"
                f"x=(ow-iw)/2:y=(oh-ih)/2:color=black@0[{fixed}]"
            )
            # geq exposes frame time as T (uppercase), unlike scale/overlay's
            # lowercase t expression variable.
            scale_y_geq_expr = self.interpolation_expr(
                scale_prop,
                100.0,
                f"{location}/scale",
                time_variable="T",
                time_offset=local_keyframe_time_offset,
            )
            scale_x_geq_expr = (
                scale_y_geq_expr
                if uniform
                else self.interpolation_expr(
                    scale_width_prop,
                    100.0,
                    f"{location}/scale_width",
                    time_variable="T",
                    time_offset=local_keyframe_time_offset,
                )
            )
            safe_scale_x_geq = f"max(0.01,min(2000,({scale_x_geq_expr})))"
            safe_scale_y_geq = f"max(0.01,min(2000,({scale_y_geq_expr})))"
            ratio_x = f"({safe_scale_x_geq})/{ff_number(max_scale_x)}"
            ratio_y = f"({safe_scale_y_geq})/{ff_number(max_scale_y)}"
            center_x = ff_number(dynamic_canvas_width / 2.0)
            center_y = ff_number(dynamic_canvas_height / 2.0)
            row_setup = f"if(eq(X,0),(st(0,{ratio_x});st(1,{ratio_y})),0)"
            sample_x = f"{center_x}+(X-{center_x})/ld(0)"
            sample_y = f"{center_y}+(Y-{center_y})/ld(1)"
            inside = (
                f"gte(({sample_x}),0)*lt(({sample_x}),{dynamic_canvas_width})*"
                f"gte(({sample_y}),0)*lt(({sample_y}),{dynamic_canvas_height})"
            )
            next_label = f"{label_prefix}_scale"
            filters.append(
                f"[{fixed}]geq="
                f"r={self.quote_expr(f'{row_setup};if(({inside}),r(({sample_x}),({sample_y})),0)')}:"
                f"g={self.quote_expr(f'{row_setup};if(({inside}),g(({sample_x}),({sample_y})),0)')}:"
                f"b={self.quote_expr(f'{row_setup};if(({inside}),b(({sample_x}),({sample_y})),0)')}:"
                f"a={self.quote_expr(f'{row_setup};if(({inside}),alpha(({sample_x}),({sample_y})),0)')}:"
                f"interpolation=bilinear[{next_label}]"
            )
            current = next_label
        else:
            next_label = f"{label_prefix}_scale"
            filters.append(
                f"[{current}]scale="
                f"w={self.quote_expr(f'max(1,round({scaled_width_expr}))')}:"
                f"h={self.quote_expr(f'max(1,round({scaled_height_expr}))')}:"
                f"eval=frame:flags={scale_flags}[{next_label}]"
            )
            current = next_label

        rotation_expr_degrees = self.interpolation_expr(
            rotation_prop, 0.0, f"{location}/rotation",
            time_offset=local_keyframe_time_offset,
        )
        rotation_values = keyframe_values(rotation_prop, 0.0)
        has_rotation = any(abs(item) > 1e-9 for item in rotation_values)
        rotation_radians_expr = f"({rotation_expr_degrees})*PI/180"
        max_scaled_width = max(2.0, cropped_width * base_scale * max_scale_x / 100.0)
        max_scaled_height = max(2.0, cropped_height * base_scale * max_scale_y / 100.0)
        if has_rotation:
            pad_width = even_ceil((dynamic_canvas_width or max_scaled_width) + 4)
            pad_height = even_ceil((dynamic_canvas_height or max_scaled_height) + 4)
            padded = f"{label_prefix}_pad"
            filters.append(
                f"[{current}]pad=w={pad_width}:h={pad_height}:"
                f"x=(ow-iw)/2:y=(oh-ih)/2:color=black@0[{padded}]"
            )
            diagonal = even_ceil(math.hypot(pad_width, pad_height) + 4)
            rotated = f"{label_prefix}_rotate"
            filters.append(
                f"[{padded}]rotate=a={self.quote_expr(rotation_radians_expr)}:"
                f"ow={diagonal}:oh={diagonal}:c=black@0[{rotated}]"
            )
            current = rotated

        timed = f"{label_prefix}_timed"
        filters.append(
            f"[{current}]setpts=PTS-STARTPTS+{ff_number(clip_start)}/TB[{timed}]"
        )
        current = timed

        position_x = self.interpolation_expr(
            position_prop, 0.5, f"{location}/position", vector_index=0,
            time_offset=keyframe_time_offset,
        )
        position_y = self.interpolation_expr(
            position_prop, 0.5, f"{location}/position", vector_index=1,
            time_offset=keyframe_time_offset,
        )
        anchor_x = self.interpolation_expr(
            anchor_prop, 0.5, f"{location}/anchor", vector_index=0,
            time_offset=keyframe_time_offset,
        )
        anchor_y = self.interpolation_expr(
            anchor_prop, 0.5, f"{location}/anchor", vector_index=1,
            time_offset=keyframe_time_offset,
        )
        overlay_scale_y_expr = self.interpolation_expr(
            scale_prop, 100.0, f"{location}/scale",
            time_offset=keyframe_time_offset,
        )
        overlay_scale_x_expr = (
            overlay_scale_y_expr
            if uniform
            else self.interpolation_expr(
                scale_width_prop, 100.0, f"{location}/scale_width",
                time_offset=keyframe_time_offset,
            )
        )
        overlay_scaled_width_expr = (
            f"{ff_number(cropped_width * base_scale / 100.0)}*"
            f"(max(0.01,min(2000,({overlay_scale_x_expr}))))"
        )
        overlay_scaled_height_expr = (
            f"{ff_number(cropped_height * base_scale / 100.0)}*"
            f"(max(0.01,min(2000,({overlay_scale_y_expr}))))"
        )
        overlay_rotation_expr = self.interpolation_expr(
            rotation_prop, 0.0, f"{location}/rotation",
            time_offset=keyframe_time_offset,
        )
        overlay_rotation_radians = f"({overlay_rotation_expr})*PI/180"
        if has_rotation:
            dx = f"(({anchor_x})-0.5)*({overlay_scaled_width_expr})"
            dy = f"(({anchor_y})-0.5)*({overlay_scaled_height_expr})"
            rotated_dx = (
                f"({dx})*cos({overlay_rotation_radians})-"
                f"({dy})*sin({overlay_rotation_radians})"
            )
            rotated_dy = (
                f"({dx})*sin({overlay_rotation_radians})+"
                f"({dy})*cos({overlay_rotation_radians})"
            )
            overlay_x = f"({position_x})*W-w/2-({rotated_dx})"
            overlay_y = f"({position_y})*H-h/2-({rotated_dy})"
        else:
            if dynamic_scale:
                anchor_dx = f"(({anchor_x})-0.5)*({overlay_scaled_width_expr})"
                anchor_dy = f"(({anchor_y})-0.5)*({overlay_scaled_height_expr})"
                overlay_x = f"({position_x})*W-w/2-({anchor_dx})"
                overlay_y = f"({position_y})*H-h/2-({anchor_dy})"
            else:
                overlay_x = f"({position_x})*W-({anchor_x})*w"
                overlay_y = f"({position_y})*H-({anchor_y})*h"

        canvas = f"{label_prefix}_canvas"
        layer = f"{label_prefix}_layer"
        filters.append(
            f"color=c=black@0.0:s={width}x{height}:r={ff_number(self.args.fps)}:"
            f"d={ff_number(self.padded_filter_duration(render_duration))},format=rgba[{canvas}]"
        )
        filters.append(
            f"[{canvas}][{current}]overlay="
            f"x={self.quote_expr(overlay_x)}:y={self.quote_expr(overlay_y)}:"
            f"eof_action=pass:repeatlast=0:format=auto:"
            f"enable='between(t,{ff_number(clip_start)},{ff_number(clip_end)})'"
            f"[{layer}]"
        )
        return layer

    def resolve_video_track_reference(
        self,
        seq: dict[str, Any],
        raw_value: Any,
        location: str,
    ) -> int | None:
        try:
            raw = int(raw_value)
        except (TypeError, ValueError):
            return None
        if raw in (-1, 4294967295):
            return None
        tracks = list(seq.get("video_tracks") or [])
        by_id: dict[int, int] = {}
        indexes: set[int] = set()
        for track in tracks:
            try:
                track_index = int(track.get("index") or 0)
                track_id = int(track.get("id"))
            except (TypeError, ValueError):
                continue
            by_id[track_id] = track_index
            indexes.add(track_index)
        if raw in by_id:
            return by_id[raw]
        # Older states occasionally omit track IDs and expose the displayed
        # one-based track number.  Keep a warned compatibility path.
        fallback = raw - 1
        if fallback in indexes:
            self.warn(
                "matte_track_display_index_fallback",
                "Matte reference did not match a track ID; used one-based display index.",
                location,
                raw_value=raw,
                resolved_index=fallback,
            )
            return fallback
        self.warn(
            "unresolved_matte_track_reference",
            "Matte track/layer reference could not be resolved.",
            location,
            raw_value=raw,
            track_ids=sorted(by_id),
        )
        return None

    def track_matte(
        self, seq: dict[str, Any], clip: dict[str, Any], location: str
    ) -> tuple[int, int, bool, dict[str, Any]] | None:
        matte = component(clip, "AE.ADBE Legacy Key Track Matte")
        if not matte:
            return None
        props = properties(matte)
        matte_reference = indexed_prop(matte, 0)
        if (
            isinstance(matte_reference, dict)
            and matte_reference.get("value_semantics") == "zero_based_track_index"
        ):
            try:
                source_track = int(prop_value(matte_reference, None))
            except (TypeError, ValueError):
                source_track = None
            valid_indexes = {
                int(track.get("index", fallback_index))
                for fallback_index, track in enumerate(seq.get("video_tracks") or [])
                if isinstance(track, dict)
            }
            if source_track not in valid_indexes:
                self.warn(
                    "unresolved_matte_track_index",
                    "Canonical zero-based matte track index could not be resolved.",
                    location,
                    raw_value=source_track,
                    track_indexes=sorted(valid_indexes),
                )
                source_track = None
        else:
            source_track = self.resolve_video_track_reference(
                seq, prop_value(matte_reference, None), location
            )
        if source_track is None:
            return None
        try:
            mode = int(prop_value(indexed_prop(matte, 1), 0))
        except (TypeError, ValueError):
            mode = 0
        inverted = bool(prop_value(indexed_prop(matte, 2), False))
        return source_track, mode, inverted, matte

    def set_matte(
        self, seq: dict[str, Any], clip: dict[str, Any], location: str
    ) -> tuple[int, int, bool, dict[str, Any]] | None:
        matte = component(clip, "AE.ADBE Set Matte2")
        if not matte:
            return None
        source_track = self.resolve_video_track_reference(
            seq, prop_value(indexed_prop(matte, 0), None), location
        )
        if source_track is None:
            return None
        try:
            mode = int(prop_value(indexed_prop(matte, 1), 0))
        except (TypeError, ValueError):
            mode = 0
        stretch = bool(prop_value(indexed_prop(matte, 3), False))
        return source_track, mode, stretch, matte

    def append_matte_mask(
        self,
        source: str,
        mode: int,
        kind: str,
        filters: list[str],
        prefix: str,
        location: str,
    ) -> str:
        if kind == "track":
            semantic = "alpha" if mode == 0 else "luma"
        else:
            semantic = {
                0: "alpha",
                1: "luma",
                2: "hue",
                3: "lightness",
                4: "saturation",
                5: "red",
                6: "green",
                7: "blue",
            }.get(mode, "alpha")
        if semantic == "alpha":
            output = f"{prefix}_alpha"
            filters.append(f"[{source}]alphaextract[{output}]")
            return output
        if semantic in {"red", "green", "blue"}:
            output = f"{prefix}_{semantic}"
            filters.append(f"[{source}]extractplanes={semantic[0]}[{output}]")
            return output

        rgb_source = f"{prefix}_rgb_source"
        alpha_source = f"{prefix}_alpha_source"
        filters.append(f"[{source}]split=2[{rgb_source}][{alpha_source}]")
        channel = f"{prefix}_{semantic}_rgb"
        if semantic == "lightness":
            value = "(max(r(X,Y),max(g(X,Y),b(X,Y)))+min(r(X,Y),min(g(X,Y),b(X,Y))))/2"
            filters.append(
                f"[{rgb_source}]geq=r={self.quote_expr(value)}:g={self.quote_expr(value)}:"
                f"b={self.quote_expr(value)}:a='255'[{channel}]"
            )
        elif semantic in {"hue", "saturation"}:
            # Hue/Saturation channel extraction is uncommon in this corpus and
            # has no direct gray-plane filter in FFmpeg 4.4.  Luma is a stable
            # fallback and is explicitly marked approximate.
            filters.append(f"[{rgb_source}]format=gray[{channel}]")
            self.warn(
                "set_matte_channel_approximation",
                "Set Matte Hue/Saturation channel is approximated with luma.",
                location,
                mode=mode,
                semantic=semantic,
            )
        else:
            filters.append(f"[{rgb_source}]format=gray[{channel}]")
        mask = f"{prefix}_{semantic}"
        alpha = f"{prefix}_source_alpha"
        filters.append(f"[{alpha_source}]alphaextract[{alpha}]")
        filters.append(f"[{channel}][{alpha}]blend=all_mode=multiply[{mask}]")
        return mask

    def transform_track_matte_with_consumer_motion(
        self,
        mask: str,
        clip: dict[str, Any],
        width: int,
        height: int,
        filters: list[str],
        prefix: str,
        location: str,
    ) -> str:
        """Move the matted silhouette with the consumer's fixed Motion effect.

        Premiere evaluates Track Matte Key before the consumer's fixed Motion.
        The matte track has already been rendered (including its own Motion),
        so apply the consumer's affine transform to the sampled mask as well.
        """
        motion = component(clip, "AE.ADBE Motion")
        if not motion:
            return mask
        position = indexed_prop(motion, 0)
        scale = indexed_prop(motion, 1)
        scale_width = indexed_prop(motion, 2)
        uniform = bool(prop_value(indexed_prop(motion, 3), True))
        rotation = indexed_prop(motion, 4)
        anchor = indexed_prop(motion, 5)
        animated = any(
            (item or {}).get("keyframes")
            for item in (position, scale, scale_width, rotation, anchor)
        )
        if not animated:
            center = prop_value(position, [0.5, 0.5])
            pivot = prop_value(anchor, [0.5, 0.5])
            try:
                unchanged = (
                    vector_component(center, 0, 0.5) == 0.5
                    and vector_component(center, 1, 0.5) == 0.5
                    and vector_component(pivot, 0, 0.5) == 0.5
                    and vector_component(pivot, 1, 0.5) == 0.5
                    and float(prop_value(scale, 100.0)) == 100.0
                    and (uniform or float(prop_value(scale_width, 100.0)) == 100.0)
                    and float(prop_value(rotation, 0.0)) == 0.0
                )
            except (TypeError, ValueError):
                unchanged = False
            if unchanged:
                return mask

        offset = clip_keyframe_time_offset(clip)
        def value(prop: dict[str, Any] | None, default: float, axis: int | None = None) -> str:
            return self.interpolation_expr(
                prop, default, location, vector_index=axis,
                time_variable="T", time_offset=offset,
            )

        px = value(position, 0.5, 0)
        py = value(position, 0.5, 1)
        ax = value(anchor, 0.5, 0)
        ay = value(anchor, 0.5, 1)
        sy = f"max(0.0001,min(20,({value(scale, 100.0)})/100))"
        sx = sy if uniform else f"max(0.0001,min(20,({value(scale_width, 100.0)})/100))"
        angle = f"({value(rotation, 0.0)})*PI/180"
        dx = f"(X-({px})*{width})"
        dy = f"(Y-({py})*{height})"
        sample_x = f"({ax})*{width}+(({dx})*cos({angle})+({dy})*sin({angle}))/({sx})"
        sample_y = f"({ay})*{height}+(-({dx})*sin({angle})+({dy})*cos({angle}))/({sy})"
        inside = (
            f"gte(({sample_x}),0)*lt(({sample_x}),{width})*"
            f"gte(({sample_y}),0)*lt(({sample_y}),{height})"
        )
        transformed = f"{prefix}_consumer_motion"
        filters.append(
            f"[{mask}]geq=lum={self.quote_expr(f'if(({inside}),lum(({sample_x}),({sample_y})),0)')}:"
            f"interpolation=bilinear[{transformed}]"
        )
        return transformed

    def build_video_graph(
        self,
        seq: dict[str, Any],
        width: int,
        height: int,
        render_duration: float,
        final: bool,
        argv: list[str],
        filters: list[str],
    ) -> str:
        sequence_name = str(seq.get("name") or "")
        tracks: dict[int, str] = {}
        adjustment_clips: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        # target track -> [((kind, source track, channel/mode, flag), component, clips, whole track)]
        matte_targets: dict[int, list[tuple[tuple[str, int, int, bool], dict[str, Any], list[dict[str, Any]], bool]]] = {}
        track_blends: dict[int, tuple[str, str | None, str]] = {}
        for track in seq.get("video_tracks") or []:
            track_index = int(track.get("index") or 0)
            clips = [
                item
                for item in track.get("clips") or []
                if (
                    not item.get("disabled")
                    and seconds(item.get("start")) < render_duration
                    and seconds(item.get("end")) > 0
                )
            ]
            if not clips:
                continue
            clip_labels: list[str] = []
            matte_requests: list[tuple[str, int, int, bool, dict[str, Any]]] = []
            matte_clips: list[tuple[tuple[str, int, int, bool], dict[str, Any], dict[str, Any]]] = []
            blend_modes: list[tuple[str, str | None, str]] = []
            for clip_index, clip in enumerate(clips):
                prefix = f"s{seq.get('index', 0)}t{track_index}c{clip_index}"
                clip_location = f"{sequence_name}/V{track_index + 1}/{clip.get('name')}"
                if self.is_adjustment_layer_clip(clip):
                    adjustment_clips.setdefault(track_index, []).append(
                        (clip_index, clip)
                    )
                    if component(clip, "AE.ADBE Legacy Key Track Matte") or component(
                        clip, "AE.ADBE Set Matte2"
                    ):
                        self.warn(
                            "adjustment_layer_matte_unsupported",
                            "Track/Set Matte on an Adjustment Layer is not yet applied.",
                            clip_location,
                        )
                    continue
                clip_labels.append(
                    self.clip_layer(
                        seq,
                        track,
                        clip,
                        width,
                        height,
                        render_duration,
                        argv,
                        filters,
                        prefix,
                    )
                )
                track_matte = self.track_matte(seq, clip, f"{clip_location}/track_matte")
                if track_matte:
                    source, mode, inverted, comp_item = track_matte
                    matte_requests.append(("track", source, mode, inverted, comp_item))
                    matte_clips.append((("track", source, mode, inverted), comp_item, clip))
                set_matte = self.set_matte(seq, clip, f"{clip_location}/set_matte")
                if set_matte:
                    source, mode, stretch, comp_item = set_matte
                    matte_requests.append(("set", source, mode, stretch, comp_item))
                    matte_clips.append((("set", source, mode, stretch), comp_item, clip))
                blend = self.blend_mode_for_clip(clip, f"{clip_location}/blend")
                blend_modes.append(blend)
                opacity_comp = component(clip, "AE.ADBE Opacity")
                if opacity_comp and blend[0] != "normal":
                    self.record_effect(
                        opacity_comp,
                        f"{clip_location}/blend",
                        blend[2],
                        adapter=blend[1] or "normal_fallback",
                        semantic=blend[0],
                    )
            if matte_clips:
                # One entry per distinct matte request on this track, with the clips that carry it.
                groups: dict[tuple[str, int, int, bool], tuple[dict[str, Any], list[dict[str, Any]]]] = {}
                for key, comp_item, clip in matte_clips:
                    groups.setdefault(key, (comp_item, []))[1].append(clip)
                matte_targets[track_index] = [
                    (key, comp_item, group_clips, len(group_clips) == len(clips))
                    for key, (comp_item, group_clips) in groups.items()
                ]
            unique_blends = list(dict.fromkeys(blend_modes))
            if clip_labels:
                track_blends[track_index] = (
                    unique_blends[0]
                    if unique_blends
                    else ("normal", None, "exact")
                )
            if len(unique_blends) > 1:
                self.warn(
                    "multiple_blend_modes_on_track",
                    "Clips on one track use different blend modes; the first mode is applied to the track composite.",
                    f"{sequence_name}/V{track_index + 1}",
                    modes=[mode[0] for mode in unique_blends],
                )
            if not clip_labels:
                continue
            base = f"track{track_index}_base"
            filters.append(
                f"color=c=black@0.0:s={width}x{height}:r={ff_number(self.args.fps)}:"
                f"d={ff_number(self.padded_filter_duration(render_duration))},format=rgba[{base}]"
            )
            current = base
            for clip_index, clip_label in enumerate(clip_labels):
                output = f"track{track_index}_clips{clip_index}"
                filters.append(
                    f"[{current}][{clip_label}]overlay=eof_action=pass:"
                    f"repeatlast=0:format=auto[{output}]"
                )
                current = output
            tracks[track_index] = current

        if not tracks and not adjustment_clips:
            empty = "video_empty"
            color = "black" if final else "black@0.0"
            filters.append(
                f"color=c={color}:s={width}x{height}:r={ff_number(self.args.fps)}:"
                f"d={ff_number(self.padded_filter_duration(render_duration))},format=rgba[{empty}]"
            )
            return empty

        # Premiere semantics (Track Matte Key / Set Matte are per-clip effects):
        # - a request mattes only the clips that carry it, during their own time; other clips on the
        #   same track are untouched;
        # - a Track Matte source track is hidden only while a consumer clip that references it is on
        #   screen; outside those times it composites normally;
        # - the matte is the source track as rendered, including that track's own mattes.
        def interval_expr(intervals: list[tuple[float, float]], var: str = "t") -> str:
            # `t` in timeline `enable=` expressions; blend expressions name time `T`.
            return "+".join(
                f"between({var},{ff_number(a)},{ff_number(b)})" for a, b in intervals
            )

        def clip_intervals(group_clips: list[dict[str, Any]]) -> list[tuple[float, float]]:
            return [
                (max(0.0, seconds(c.get("start"))), min(render_duration, seconds(c.get("end"))))
                for c in group_clips
            ]

        consumed: dict[int, list[tuple[float, float]]] = {}
        for requests in matte_targets.values():
            for (kind, source_track, _mode, _flag), _comp, group_clips, _all in requests:
                if kind == "track":
                    consumed.setdefault(source_track, []).extend(clip_intervals(group_clips))
        hidden_matte_sources: set[int] = set(consumed)
        finished: set[int] = set()
        in_progress: set[int] = set()
        split_counter: dict[int, int] = {}

        def take_matte_branch(source_track: int, requester: int) -> str | None:
            if source_track not in tracks:
                self.warn(
                    "missing_matte_track",
                    "Track Matte source track is absent or empty; matte was not applied.",
                    f"{sequence_name}/V{source_track + 1}",
                )
                return None
            if source_track in in_progress:
                self.warn(
                    "cyclic_track_matte",
                    "Track Mattes reference each other; the source is used before its own matte.",
                    f"{sequence_name}/V{requester + 1}",
                    source_track=source_track,
                )
            else:
                finish_track(source_track)
            n = split_counter.get(source_track, 0)
            split_counter[source_track] = n + 1
            main, branch = f"track{source_track}_main{n}", f"track{source_track}_matte{n}"
            filters.append(f"[{tracks[source_track]}]split=2[{main}][{branch}]")
            tracks[source_track] = main
            return branch

        def finish_track(target_track: int) -> None:
            if target_track in finished or target_track not in matte_targets:
                finished.add(target_track)
                return
            in_progress.add(target_track)
            for request_index, ((kind, source_track, mode, flag), comp_item, group_clips, whole_track) in enumerate(
                matte_targets[target_track]
            ):
                if target_track not in tracks:
                    break
                matte_label = take_matte_branch(source_track, target_track)
                if not matte_label:
                    continue
                matte_prefix = f"track{target_track}_{kind}_matte{request_index}"
                mask = self.append_matte_mask(
                    matte_label,
                    mode,
                    kind,
                    filters,
                    matte_prefix,
                    f"{sequence_name}/V{target_track + 1}/{kind}_matte",
                )
                if kind == "track" and len(group_clips) == 1:
                    mask = self.transform_track_matte_with_consumer_motion(
                        mask, group_clips[0], width, height, filters,
                        matte_prefix, f"{sequence_name}/V{target_track + 1}/track_matte",
                    )
                if kind == "track" and flag:
                    inverted = f"{mask}_inverted"
                    filters.append(f"[{mask}]negate[{inverted}]")
                    mask = inverted
                if not whole_track:
                    # Other clips on this track are not matted: open the mask outside this request's clips.
                    gated = f"{matte_prefix}_gated"
                    filters.append(
                        f"[{mask}]format=gray,lut=c0=255:enable='not({interval_expr(clip_intervals(group_clips))})'[{gated}]"
                    )
                    mask = gated
                target_label = tracks[target_track]
                matted = f"track{target_track}_{kind}_matted{request_index}"
                if kind == "track":
                    target_rgb = f"track{target_track}_{kind}{request_index}_rgb"
                    target_alpha_src = f"track{target_track}_{kind}{request_index}_alpha_src"
                    target_alpha = f"track{target_track}_{kind}{request_index}_alpha"
                    combined_alpha = f"track{target_track}_{kind}{request_index}_combined_alpha"
                    filters.append(f"[{target_label}]split=2[{target_rgb}][{target_alpha_src}]")
                    filters.append(f"[{target_alpha_src}]alphaextract[{target_alpha}]")
                    filters.append(
                        f"[{target_alpha}][{mask}]blend=all_mode=multiply[{combined_alpha}]"
                    )
                    filters.append(f"[{target_rgb}][{combined_alpha}]alphamerge[{matted}]")
                    fidelity = "exact" if mode == 0 else "calibrated"
                    self.record_effect(
                        comp_item,
                        f"{sequence_name}/V{target_track + 1}/track_matte",
                        fidelity,
                        adapter="alpha_matte" if mode == 0 else "luma_matte",
                        source_track=source_track,
                        inverted=flag,
                    )
                else:
                    target_rgb = f"track{target_track}_{kind}{request_index}_rgb"
                    composite_original = bool(prop_value(indexed_prop(comp_item, 4), True))
                    if bool(prop_value(indexed_prop(comp_item, 2), False)):
                        inverted = f'{mask}_set_inverted'
                        filters.append(f'[{mask}]negate[{inverted}]')
                        mask = inverted
                    if composite_original:
                        original_alpha_source = f'{matte_prefix}_original_alpha_source'
                        original_alpha = f'{matte_prefix}_original_alpha'
                        combined_alpha = f'{matte_prefix}_composited_alpha'
                        filters.append(f'[{target_label}]split=2[{target_rgb}][{original_alpha_source}]')
                        filters.append(f'[{original_alpha_source}]alphaextract[{original_alpha}]')
                        if whole_track:
                            filters.append(f'[{original_alpha}][{mask}]blend=all_mode=multiply[{combined_alpha}]')
                        else:
                            active = interval_expr(clip_intervals(group_clips), 'T')
                            filters.append(f'[{original_alpha}][{mask}]blend=all_expr=\'if({active},A*B/255,A)\'[{combined_alpha}]')
                        filters.append(f'[{target_rgb}][{combined_alpha}]alphamerge[{matted}]')
                    elif whole_track:
                        filters.append(f"[{target_label}]format=rgb24[{target_rgb}]")
                        filters.append(f"[{target_rgb}][{mask}]alphamerge[{matted}]")
                    else:
                        # Set Matte replaces alpha only on its own clips; keep the others' alpha.
                        target_alpha_src = f"track{target_track}_{kind}{request_index}_alpha_src"
                        target_alpha = f"track{target_track}_{kind}{request_index}_alpha"
                        set_alpha = f"track{target_track}_{kind}{request_index}_set_alpha"
                        filters.append(f"[{target_label}]split=2[{target_rgb}][{target_alpha_src}]")
                        filters.append(f"[{target_alpha_src}]alphaextract[{target_alpha}]")
                        filters.append(
                            f"[{target_alpha}][{mask}]blend=all_expr="
                            f"'if({interval_expr(clip_intervals(group_clips), 'T')},B,A)'[{set_alpha}]"
                        )
                        filters.append(f"[{target_rgb}][{set_alpha}]alphamerge[{matted}]")
                    fidelity = "approximate" if mode in (2, 4) else "calibrated"
                    self.record_effect(
                        comp_item,
                        f"{sequence_name}/V{target_track + 1}/set_matte",
                        fidelity,
                        adapter="set_matte_channel",
                        source_track=source_track,
                        channel_mode=mode,
                        stretch_to_fit=flag,
                        composite_with_original=composite_original,
                    )
                tracks[target_track] = matted
            in_progress.discard(target_track)
            finished.add(target_track)

        for target_track in sorted(matte_targets):
            finish_track(target_track)

        # Hide each Track Matte source only while a consumer that references it is on screen.
        if not self.args.show_matte_sources:
            for source_track, intervals in consumed.items():
                if source_track not in tracks:
                    continue
                source_clips = [
                    clip for track in seq.get("video_tracks") or []
                    if int(track.get("index") or 0) == source_track
                    for clip in track.get("clips") or []
                    if not clip.get("disabled")
                    and seconds(clip.get("start")) < render_duration
                    and seconds(clip.get("end")) > 0
                ]
                covered = all(
                    any(a <= max(0.0, seconds(c.get("start"))) + 1e-6
                        and min(render_duration, seconds(c.get("end"))) <= b + 1e-6
                        for a, b in intervals)
                    for c in source_clips
                )
                if covered:
                    # Consumed for its whole visible life: drop it from the composite.
                    filters.append(f"[{tracks.pop(source_track)}]nullsink")
                    continue
                hidden = f"track{source_track}_consumed_hidden"
                filters.append(
                    f"[{tracks[source_track]}]format=rgba,colorchannelmixer=aa=0:"
                    f"enable='{interval_expr(intervals)}'[{hidden}]"
                )
                tracks[source_track] = hidden

        base = "sequence_base"
        color = "black" if final else "black@0.0"
        filters.append(
            f"color=c={color}:s={width}x{height}:r={ff_number(self.args.fps)}:"
            f"d={ff_number(self.padded_filter_duration(render_duration))},format=rgba[{base}]"
        )
        current = base
        composite_order = 0
        muted_tracks = {int(t.get("index") or 0) for t in seq.get("video_tracks") or [] if track_is_muted(t)}
        for track_index in sorted(set(tracks) | set(adjustment_clips)):
            # Effect inputs remain available above; only suppress visible output.
            if track_index in muted_tracks:
                if track_index in tracks:
                    filters.append(f"[{tracks[track_index]}]nullsink")
                continue
            if track_index in tracks:
                output = f"sequence_composite_{composite_order}"
                semantic, ffmpeg_mode, _fidelity = track_blends.get(
                    track_index, ("normal", None, "exact")
                )
                if ffmpeg_mode in {'hue_rgb','luminosity_rgb'}:
                    filters.extend(hue_geq_filter(current, tracks[track_index], output,
                        mode='luminosity' if ffmpeg_mode=='luminosity_rgb' else 'hue'))
                elif ffmpeg_mode is None:
                    filters.append(
                        f"[{current}][{tracks[track_index]}]overlay=eof_action=pass:"
                        f"repeatlast=0:format=auto[{output}]"
                    )
                else:
                    base_blend = f"sequence_blend_{composite_order}_base"
                    base_merge = f"sequence_blend_{composite_order}_merge"
                    top_blend = f"sequence_blend_{composite_order}_top"
                    top_alpha_source = f"sequence_blend_{composite_order}_alpha_source"
                    blended = f"sequence_blend_{composite_order}_rgb_full"
                    blended_rgb = f"sequence_blend_{composite_order}_rgb"
                    top_alpha = f"sequence_blend_{composite_order}_alpha"
                    blended_rgba = f"sequence_blend_{composite_order}_rgba"
                    filters.append(f"[{current}]split=2[{base_blend}][{base_merge}]")
                    filters.append(
                        f"[{tracks[track_index]}]split=2[{top_blend}][{top_alpha_source}]"
                    )
                    filters.append(
                        f"[{base_blend}][{top_blend}]blend=all_mode={ffmpeg_mode}[{blended}]"
                    )
                    filters.append(f"[{blended}]format=rgb24[{blended_rgb}]")
                    filters.append(f"[{top_alpha_source}]alphaextract[{top_alpha}]")
                    filters.append(f"[{blended_rgb}][{top_alpha}]alphamerge[{blended_rgba}]")
                    filters.append(
                        f"[{base_merge}][{blended_rgba}]overlay=eof_action=pass:"
                        f"repeatlast=0:format=auto[{output}]"
                    )
                current = output
                composite_order += 1
            for adjustment_index, adjustment_clip in adjustment_clips.get(
                track_index, []
            ):
                current = self.apply_adjustment_layer(
                    current,
                    seq,
                    track_index,
                    adjustment_index,
                    adjustment_clip,
                    width,
                    height,
                    render_duration,
                    filters,
                )
        output = "video_out_rgba"
        filters.append(
            f"[{current}]fps={ff_number(self.args.fps)},"
            f"trim=duration={ff_number(render_duration)},setpts=PTS-STARTPTS"
            f"[{output}]"
        )
        return output

    def build_audio_graph(
        self,
        seq: dict[str, Any],
        render_duration: float,
        argv: list[str],
        filters: list[str],
    ) -> str | None:
        labels: list[str] = []
        sequence_name = str(seq.get("name") or "")
        for track in seq.get("audio_tracks") or []:
            if track_is_muted(track):
                continue
            track_index = int(track.get("index") or 0)
            for clip_index, clip in enumerate(track.get("clips") or []):
                if clip.get("disabled"):
                    continue
                project_item = clip.get("project_item") or {}
                clip_start = seconds(clip.get("start"))
                if clip_start >= render_duration or seconds(clip.get("end")) <= 0:
                    continue
                clip_end = min(seconds(clip.get("end")), render_duration)
                clip_duration = max(1.0 / self.args.fps, clip_end - clip_start)
                if project_item.get("is_sequence"):
                    nested_seq = self.sequence_for_project_item(project_item)
                    nested_in_point = seconds(clip.get("in_point"))
                    media_path = self.nested_prerender(nested_seq)
                    if media_path is None:
                        media_path = self.render_sequence(
                            nested_seq,
                            final=False,
                            max_duration=nested_in_point + clip_duration,
                        )
                else:
                    original_path = str(project_item.get("media_path") or "")
                    if not original_path:
                        self.warn(
                            "missing_audio_media",
                            "Audio clip has no media path and was ignored.",
                            f"{sequence_name}/A{track_index + 1}/{clip.get('name')}",
                        )
                        continue
                    media_path = self.resolve_media(original_path)
                if not self.has_audio_stream(media_path):
                    self.warn(
                        "missing_audio_stream",
                        "Audio clip source has no audio stream and was ignored.",
                        f"{sequence_name}/A{track_index + 1}/{clip.get('name')}",
                        source=str(media_path),
                    )
                    continue
                input_index = self.add_input(
                    argv,
                    media_path,
                    clip_duration,
                    seconds(clip.get("in_point")),
                    False,
                )
                output = f"audio_t{track_index}_c{clip_index}"
                chain = (
                    f"[{input_index}:a]atrim=duration={ff_number(clip_duration)},"
                    "asetpts=PTS-STARTPTS"
                )
                if clip_start > 0:
                    delay = max(0, int(round(clip_start * 1000)))
                    chain += f",adelay={delay}|{delay}"
                chain += (
                    f",apad,atrim=duration={ff_number(render_duration)}[{output}]"
                )
                filters.append(chain)
                labels.append(output)
                for comp_item in clip.get("components") or []:
                    match_name = str(comp_item.get("match_name") or "")
                    if match_name:
                        self.warn(
                            "unsupported_audio_component",
                            "Audio effect/component was not applied.",
                            f"{sequence_name}/A{track_index + 1}/{clip.get('name')}",
                            component=comp_item.get("display_name"),
                            match_name=match_name,
                        )
        if not labels:
            return None
        output = "audio_out"
        if len(labels) == 1:
            filters.append(
                f"[{labels[0]}]atrim=duration={ff_number(render_duration)},"
                f"asetpts=PTS-STARTPTS[{output}]"
            )
        else:
            filters.append(
                "".join(f"[{item}]" for item in labels)
                + f"amix=inputs={len(labels)}:duration=longest:"
                f"dropout_transition=0,atrim=duration={ff_number(render_duration)},"
                f"asetpts=PTS-STARTPTS[{output}]"
            )
        return output

    def render_sequence(
        self,
        seq: dict[str, Any],
        final: bool,
        max_duration: float | None = None,
    ) -> Path:
        sequence_id = str(seq.get("sequence_id") or seq.get("name"))
        requested_limit = self.args.max_duration if final else max_duration
        duration_limit = (
            None
            if requested_limit is None
            else max(1.0 / self.args.fps, float(requested_limit))
        )
        limit_key = "full" if duration_limit is None else ff_number(duration_limit)
        cache_key = (
            f"{sequence_id}:{'final' if final else 'nested'}:{limit_key}"
        )
        if cache_key in self.rendered:
            return self.rendered[cache_key]
        if sequence_id in self._render_stack:
            cycle = " -> ".join(self._render_stack + [sequence_id])
            raise RuntimeError(f"Nested sequence cycle detected: {cycle}")
        self._render_stack.append(sequence_id)
        try:
            self.scan_components(seq)
            name = str(seq.get("name") or sequence_id)
            width, height, _ratio = self.dimensions(seq)
            duration = self.sequence_duration(
                seq, full=bool(final and self.args.full_duration)
            )
            if duration_limit is not None:
                duration = min(duration, duration_limit)
            duration_suffix = ""
            if final:
                output = self.output_dir / f"{slug(name)}.mp4"
                kind = "final"
            else:
                node_id = str((seq.get("project_item") or {}).get("node_id") or "")
                duration_suffix = (
                    ""
                    if duration_limit is None
                    else f"_d{int(round(duration * 1000)):09d}"
                )
                output = self.output_dir / (
                    f"nested_{slug(name)}_{slug(node_id or sequence_id)}"
                    f"{duration_suffix}.mov"
                )
                kind = "nested"
            persistent_cache_path = (
                None
                if final
                else self.nested_dependency_cache_path(
                    seq,
                    width=width,
                    height=height,
                    duration=duration,
                )
            )
            if (
                persistent_cache_path is not None
                and not self.args.dry_run
                and self.restore_nested_cache(persistent_cache_path, output)
            ):
                record = CommandRecord(
                    sequence=name,
                    kind="nested_cache_hit",
                    output=str(output),
                    filter_script="",
                    argv=[],
                    status="completed",
                    returncode=0,
                )
                self.commands.append(record)
                self.nested_prerenders[f"persistent:{sequence_id}"] = str(
                    persistent_cache_path
                )
                self.rendered[cache_key] = output
                self.write_manifest("running")
                return output
            if output.exists() and not self.args.overwrite and not self.args.dry_run:
                raise FileExistsError(
                    f"Output exists: {output}. Pass --overwrite to replace it."
                )

            # A corrupt still combined with ``-loop 1`` may never produce its
            # first frame.  Fail fast so the online environment's bounded
            # render-failure/GT-fallback path can take over.
            argv = ffmpeg_command_prefix(
                self.args.ffmpeg,
                self.args.loglevel,
                overwrite=self.args.overwrite,
            )
            self.add_thread_limits(argv)
            filters: list[str] = []
            video_label = self.build_video_graph(
                seq,
                width,
                height,
                duration,
                final,
                argv,
                filters,
            )
            audio_label = self.build_audio_graph(seq, duration, argv, filters)
            final_video_label = "video_out"
            if final:
                filters.append(f"[{video_label}]format=yuv420p[{final_video_label}]")
            else:
                filters.append(f"[{video_label}]format=argb[{final_video_label}]")
            script_path = self.output_dir / (
                f"filter_{kind}_{slug(name)}_{slug(sequence_id)}"
                f"{duration_suffix}.txt"
            )
            script_path.write_text(";\n".join(filters) + "\n", encoding="utf-8")
            argv.extend(["-filter_complex_script", str(script_path)])
            argv.extend(["-map", f"[{final_video_label}]"])
            if audio_label:
                argv.extend(["-map", f"[{audio_label}]"])
            if final:
                argv.extend(
                    [
                        "-c:v",
                        "libx264",
                        "-preset",
                        self.args.preset,
                        "-crf",
                        str(self.args.crf),
                        "-pix_fmt",
                        "yuv420p",
                    ]
                )
                if audio_label:
                    argv.extend(["-c:a", "aac", "-b:a", self.args.audio_bitrate])
                argv.extend(["-movflags", "+faststart"])
            else:
                argv.extend(["-c:v", "qtrle", "-pix_fmt", "argb"])
                if audio_label:
                    argv.extend(["-c:a", "pcm_s16le"])
            codec_threads = int(getattr(self.args, 'ffmpeg_threads', 0) or 0)
            if codec_threads > 0:
                argv.extend(['-threads', str(codec_threads)])
            argv.extend(["-t", ff_number(duration), str(output)])
            record = CommandRecord(
                sequence=name,
                kind=kind,
                output=str(output),
                filter_script=str(script_path),
                argv=argv,
            )
            self.commands.append(record)
            self.rendered[cache_key] = output
            if not self.args.dry_run:
                self.write_manifest("running")
                try:
                    proc = subprocess.run(argv, check=False)
                except OSError:
                    record.status = "failed"
                    self.write_manifest("failed")
                    raise
                record.returncode = proc.returncode
                record.status = "completed" if proc.returncode == 0 else "failed"
                self.write_manifest(
                    "running" if proc.returncode == 0 and not final else record.status
                )
                if proc.returncode != 0:
                    if not final and not getattr(self.args, "strict_state_json", False) and self.render_transparent_nested_fallback(
                        sequence_name=name,
                        output=output,
                        width=width,
                        height=height,
                        duration=duration,
                    ):
                        self.write_manifest("running")
                        return output
                    raise subprocess.CalledProcessError(proc.returncode, argv)
                if persistent_cache_path is not None:
                    self.publish_nested_cache(output, persistent_cache_path)
            return output
        finally:
            self._render_stack.pop()

    def render_transparent_nested_fallback(
        self,
        sequence_name: str,
        output: Path,
        width: int,
        height: int,
        duration: float,
    ) -> bool:
        """Keep the parent render alive when an isolated nested render crashes.

        Some valid Premiere graphs trigger native FFmpeg filter/codec aborts.  A
        transparent placeholder preserves the rest of the predicted state video
        and is preferable to replacing the entire observation with GT.  The
        approximation remains explicit in the manifest.
        """
        padded_duration = self.padded_filter_duration(duration)
        argv = ffmpeg_command_prefix(
            self.args.ffmpeg,
            self.args.loglevel,
            overwrite=True,
        )
        self.add_thread_limits(argv)
        argv.extend([
            "-f",
            "lavfi",
            "-i",
            (
                f"color=c=black@0.0:s={width}x{height}:"
                f"r={ff_number(self.args.fps)}:d={ff_number(padded_duration)}"
            ),
            "-vf",
            "format=argb",
            "-an",
            "-c:v",
            "qtrle",
            "-pix_fmt",
            "argb",
            "-t",
            ff_number(duration),
            str(output),
        ])
        record = CommandRecord(
            sequence=sequence_name,
            kind="nested_transparent_fallback",
            output=str(output),
            filter_script="",
            argv=argv,
        )
        self.commands.append(record)
        self.warn(
            "nested_render_failed_transparent_fallback",
            "A failed nested-sequence render was replaced by a transparent "
            "placeholder so the surrounding predicted state could still render.",
            sequence_name,
        )
        try:
            proc = subprocess.run(argv, check=False)
        except OSError:
            record.status = "failed"
            return False
        record.returncode = proc.returncode
        record.status = "completed" if proc.returncode == 0 else "failed"
        return proc.returncode == 0

    def manifest_data(self, status: str) -> dict[str, Any]:
        target = self.root_sequence
        target_duration = (
            self.sequence_duration(target, self.args.full_duration) if target else None
        )
        if target_duration is not None and self.args.max_duration is not None:
            target_duration = min(target_duration, self.args.max_duration)
        target_dimensions = self.dimensions(target)[:2] if target else None
        return {
            "status": status,
            "dry_run": bool(self.args.dry_run),
            "state_json": str(self.state_path),
            "strict_state_json": bool(getattr(self.args, "strict_state_json", False)),
            "track_mute_source": self.track_mute_source,
            "source_asset_recovery": getattr(self, 'source_asset_recovery', None),
            "media_root": str(self.media_root),
            "nested_render_root": (
                str(self.nested_render_root) if self.nested_render_root else None
            ),
            "persistent_nested_cache_dir": (
                str(self.persistent_nested_cache_dir)
                if self.persistent_nested_cache_dir
                else None
            ),
            "nested_prerenders": self.nested_prerenders,
            "nested_prerender_black_alpha": bool(
                self.args.nested_prerender_black_alpha
            ),
            "empty_nested_prerender_transparent": bool(
                getattr(self.args, "empty_nested_prerender_transparent", True)
            ),
            "prefer_decoded_internal_titles": bool(
                self.args.prefer_decoded_internal_titles
            ),
            "sequence": self.args.sequence,
            "resolved_sequence_name": target.get("name") if target else None,
            "resolved_sequence_id": target.get("sequence_id") if target else None,
            "resolved_sequence_node_id": (
                (target.get("project_item") or {}).get("node_id") if target else None
            ),
            "dimensions": target_dimensions,
            "fps": self.args.fps,
            "ffmpeg_threads": int(getattr(self.args, "ffmpeg_threads", 0) or 0),
            "ffmpeg_filter_threads": int(
                getattr(self.args, "ffmpeg_filter_threads", 0) or 0
            ),
            "ffmpeg_filter_complex_threads": int(
                getattr(self.args, "ffmpeg_filter_complex_threads", 0) or 0
            ),
            "duration_seconds": target_duration,
            "full_duration": bool(self.args.full_duration),
            "max_duration": self.args.max_duration,
            "show_matte_sources": bool(self.args.show_matte_sources),
            "skip_tint": bool(self.args.skip_tint),
            "ffmpeg_version": self.ffmpeg_version,
            "ffprobe_version": self.ffprobe_version,
            "output_dir": str(self.output_dir),
            "resolved_media": self.resolved_media,
            "font_resolutions": getattr(self, "font_resolutions", {}),
            "media_probe": self.media_probe,
            "detected_image_sequences": self.detected_image_sequences,
            "warnings": self.warnings,
            "effect_usage": self.effect_usage,
            "adjustment_layers": self.adjustment_layers,
            "commands": [item.as_json() for item in self.commands],
        }

    def write_manifest(self, status: str) -> None:
        path = self.output_dir / "manifest.json"
        path.write_text(
            json.dumps(
                self.manifest_data(status),
                ensure_ascii=False,
                indent=2,
                sort_keys=False,
            )
            + "\n",
            encoding="utf-8",
        )

    def run(self) -> Path:
        output = self.render_sequence(self.root_sequence, final=True)
        status = "planned" if self.args.dry_run else "completed"
        self.write_manifest(status)
        return output


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render Premiere state JSON using an inspectable FFmpeg graph."
    )
    parser.add_argument("--state-json", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--prproj", type=Path, help="Source project for missing track is_muted flags; otherwise use the unique PR project under media-root.")
    parser.add_argument("--source-metadata-prproj", type=Path,
                        help="Explicit source project for missing immutable track, pixel-aspect and clip adjustment-layer flags only; permitted with strict state rendering, without importing effects or fallback video.")
    parser.add_argument('--source-assets-json', type=Path,
                        help='Explicit asset project export for missing immutable source sequences; preserve the current parent and any source sequences already present in state.')
    parser.add_argument('--rebuild-opaque-source-sequences',action='store_true',
                        help='With explicit source-assets-json, rebuild known pipeline sequence-<node>.base.raw.mp4 sources as alpha-preserving nested media; never replace arbitrary user media.')
    parser.add_argument(
        "--strict-state-json",
        action="store_true",
        help="Use only the exported state JSON and its media assets; do not restore metadata from a PR project or use external nested renders. Nested videos generated from this state during the same run may be reused.",
    )
    parser.add_argument(
        "--nested-render-root",
        type=Path,
        default=None,
        help=(
            "Optional directory containing authoritative "
            "sequence-<node_id>.base.raw.mp4 files for nested source sequences."
        ),
    )
    parser.add_argument(
        "--persistent-nested-cache-dir",
        type=Path,
        default=None,
        help="Optional content-addressed cache for recursively rendered nested sequences.",
    )
    parser.add_argument(
        "--nested-prerender-black-alpha",
        action="store_true",
        help=(
            "Restore near-black pixels in opaque nested prerender MP4s to alpha. "
            "Use only for source sequences known to have transparent black backgrounds."
        ),
    )
    parser.add_argument(
        "--keep-nested-prerender-black",
        dest="empty_nested_prerender_transparent",
        action="store_false",
        help=(
            "Composite a flattened nested-sequence prerender as fully opaque, so "
            "its baked-in black background hides lower tracks. By default the "
            "near-black background is restored to transparency, matching how "
            "Premiere composites a nested sequence."
        ),
    )
    parser.add_argument(
        "--prefer-decoded-internal-titles",
        action="store_true",
        help=(
            "Decode Premiere CompressedTitle XML and recursively render nested "
            "sequences that contain Internal Title media."
        ),
    )
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Output height; default preserves the sequence aspect ratio.",
    )
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--max-duration",
        type=float,
        default=None,
        help="Limit the final sequence duration; useful for rollout and effect probes.",
    )
    parser.add_argument(
        "--full-duration",
        action="store_true",
        help="Render through the longest audio/video clip instead of visual duration.",
    )
    parser.add_argument(
        "--show-matte-sources",
        action="store_true",
        help=(
            "Composite Track Matte source tracks normally as well as using their "
            "alpha. By default they are consumed and hidden, matching Premiere."
        ),
    )
    parser.add_argument(
        "--skip-tint",
        action="store_true",
        help=(
            "Explicitly bypass Tint snapshots when the exported state lacks an "
            "effect-enabled flag and disagrees with the Premiere reference. "
            "The bypass is recorded as a manifest warning."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write filter scripts and manifest without invoking FFmpeg.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow FFmpeg to replace existing render outputs.",
    )
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--audio-bitrate", default="192k")
    parser.add_argument("--ffmpeg-threads", type=int, default=int(os.environ.get('BMK_FFMPEG_THREADS', '0')))
    parser.add_argument("--ffmpeg-filter-threads", type=int, default=int(os.environ.get('BMK_FFMPEG_THREADS', '0')))
    parser.add_argument("--ffmpeg-filter-complex-threads", type=int, default=int(os.environ.get('BMK_FFMPEG_THREADS', '0')))
    parser.add_argument(
        "--loglevel",
        default="warning",
        choices=("quiet", "panic", "fatal", "error", "warning", "info", "verbose"),
    )
    args = parser.parse_args(argv)
    if args.width <= 0 or (args.height is not None and args.height <= 0):
        parser.error("--width/--height must be positive")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    if min(
        args.ffmpeg_threads,
        args.ffmpeg_filter_threads,
        args.ffmpeg_filter_complex_threads,
    ) < 0:
        parser.error("FFmpeg thread limits cannot be negative")
    if args.max_duration is not None and args.max_duration <= 0:
        parser.error("--max-duration must be positive")
    if not args.state_json.is_file():
        parser.error(f"--state-json does not exist: {args.state_json}")
    if args.source_assets_json is not None and not args.source_assets_json.is_file():
        parser.error(f'--source-assets-json does not exist: {args.source_assets_json}')
    if args.rebuild_opaque_source_sequences and args.source_assets_json is None:
        parser.error('--rebuild-opaque-source-sequences requires explicit --source-assets-json')
    if not args.media_root.is_dir():
        parser.error(f"--media-root is not a directory: {args.media_root}")
    if args.nested_render_root is not None and not args.nested_render_root.is_dir():
        parser.error(
            f"--nested-render-root is not a directory: {args.nested_render_root}"
        )
    if args.strict_state_json and (args.prproj is not None or args.nested_render_root is not None):
        parser.error("--strict-state-json cannot be combined with --prproj or --nested-render-root")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        renderer = PremiereRenderer(args)
        output = renderer.run()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.dry_run:
        print(f"Dry run planned successfully. Manifest: {args.output_dir / 'manifest.json'}")
    else:
        print(f"Rendered: {output}")
        print(f"Manifest: {args.output_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

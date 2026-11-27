#!/usr/bin/env python3
"""Insert stock visual assets into empty final-subtree Motion Array sequences."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from render_video import load_plugin_panel_label, latest_uxp_automation_status, parse_status_file, status_payload_timestamp


LEGACY_ASSET_BANK_ROOT = Path(os.environ.get("PRPRODUCER_ASSET_BANK_ROOT", "data/assets"))
LOCAL_ASSET_BANK_ROOT = Path.home() / "Desktop" / "filmediting" / "data" / "assets"
DEFAULT_ASSET_BANK_ROOT = Path(
    os.environ.get(
        "MOTIONARRAY_MANUAL_ASSET_BANK_ROOT",
        str(LEGACY_ASSET_BANK_ROOT if LEGACY_ASSET_BANK_ROOT.exists() else LOCAL_ASSET_BANK_ROOT),
    )
)
DEFAULT_PREMIERE_APP_NAME = "Adobe Premiere Pro 2026"
DEFAULT_UDT_APP_NAME = "Adobe UXP Developer Tools"
DEFAULT_TIMEOUT_SECONDS = 180
DEFAULT_UDT_TIMEOUT_SECONDS = 10
DEFAULT_UDT_CONNECT_ATTEMPTS = 3
DEFAULT_UDT_CONNECT_RETRY_DELAY_SECONDS = 1.0
DEFAULT_PANEL_TIMEOUT_SECONDS = 10
DEFAULT_MIN_VISUAL_SLOT_WIDTH = 320
DEFAULT_MIN_VISUAL_SLOT_HEIGHT = 180
FINAL_BIN_RE = re.compile(
    r"\b(finals?|renders?|export(?:s| edits?| edit)?|outputs?|main comp|master comp|render sequence)\b"
)
ASSET_BIN_RE = re.compile(r"\b(assets?|others?|resources?|footage|source files?)\b")
VISUAL_SLOT_RE = re.compile(
    r"\b(photo|photos|image|images|picture|pictures|video|videos|media|footage|shot|shots|scene|scenes|"
    r"placeholder|place holder|replace|background|bg|bkg|picture here|your media)\b",
    re.I,
)
VIDEO_SLOT_RE = re.compile(r"\b(video|videos|footage|shot|shots|clip|clips|movie|scene|scenes)\b", re.I)
SLIDE_SLOT_RE = re.compile(r"\b(slide|slides|slideshow|slideshows|slider|sliders)\b", re.I)
TITLE_BACKGROUND_SLOT_RE = re.compile(r"\b(title|titles|typography|text|headline|background|bg|bkg)\b", re.I)
LOGO_SLOT_RE = re.compile(r"\b(your logo|logo|logos)\b", re.I)
SPECIAL_SLOT_RE = re.compile(
    r"\b(screen|screens|mockup|mockups|device|devices|avatar|avatars|portrait|"
    r"icon|icons|music|audio|sound|sfx|song|track)\b",
    re.I,
)

PACK_KEYWORDS: dict[str, tuple[str, ...]] = {
    "music_party_nightlife": (
        "music video",
        "music event",
        "music artist",
        "music promo",
        "music visualizer",
        "audio visualizer",
        "dj",
        "hip hop",
        "hip-hop",
        "club",
        "nightclub",
        "rave",
        "disco",
        "dance",
        "party",
        "concert",
        "festival",
        "nightlife",
        "podcast",
    ),
    "social_media_creator": (
        "instagram",
        "youtube",
        "tiktok",
        "tik tok",
        "facebook",
        "twitter",
        "linkedin",
        "social media",
        "stories",
        "reels",
        "shorts",
        "subscribe",
        "subscriber",
        "channel",
        "vlog",
        "podcast",
        "stream",
        "streaming",
    ),
    "news_broadcast": (
        "news",
        "broadcast",
        "breaking news",
        "tv show",
        "television",
        "journalist",
        "anchor",
        "press conference",
        "ticker",
    ),
    "cinematic_film_trailer": (
        "cinematic",
        "film",
        "movie",
        "trailer",
        "teaser",
        "credits",
        "opening titles",
        "tv series",
        "documentary",
    ),
    "urban_grunge_glitch": (
        "urban",
        "street",
        "grunge",
        "glitch",
        "graffiti",
        "punk",
        "distortion",
        "stomp",
        "brush",
        "ink",
    ),
    "christmas_winter_holiday": (
        "christmas",
        "new year",
        "winter",
        "snow",
        "holiday greeting",
        "merry christmas",
        "xmas",
    ),
    "halloween_dark_horror": (
        "halloween",
        "horror",
        "scary",
        "spooky",
        "dark",
        "ghost",
        "zombie",
        "haunted",
    ),
    "family_memory_gallery": (
        "photo gallery",
        "gallery",
        "memories",
        "memory",
        "family",
        "birthday",
        "anniversary",
        "children",
        "kids",
        "baby",
        "album",
        "best moments",
    ),
    "retail_product_sale": (
        "sale",
        "discount",
        "shop",
        "store",
        "retail",
        "product promo",
        "product display",
        "commercial",
        "advertisement",
        "advertising",
        "black friday",
    ),
    "event_conference_stage": (
        "event promo",
        "conference",
        "seminar",
        "webinar",
        "invitation",
        "awards",
        "ceremony",
        "stage",
    ),
    "screen_device_mockup": (
        "mockup",
        "screen",
        "device",
        "iphone",
        "phone",
        "tablet",
        "ipad",
        "app promo",
        "website promo",
        "browser",
        "website",
    ),
    "neon_retro_synth": (
        "neon",
        "retro",
        "synthwave",
        "vaporwave",
        "cyberpunk",
        "arcade",
    ),
    "infographic_data_clean": (
        "infographic",
        "infographics",
        "chart",
        "statistics",
        "data visualization",
        "analytics",
        "dashboard",
    ),
    "wedding_warm": ("wedding", "bride", "groom", "romantic", "romance", "love", "couple", "valentine"),
    "travel_lifestyle": (
        "travel",
        "traveler",
        "tour",
        "tourism",
        "vacation",
        "holiday",
        "journey",
        "adventure",
        "landscape",
        "beach",
        "city",
        "lifestyle",
        "vlog",
    ),
    "business_clean": (
        "company staff",
        "business",
        "corporate",
        "company",
        "staff",
        "agency",
        "marketing",
        "office",
        "startup",
        "sales",
        "presentation",
        "team",
        "finance",
    ),
    "technology_digital": (
        "technology",
        "digital",
        "tech",
        "software",
        "app",
        "data",
        "server",
        "code",
        "computer",
        "internet",
        "ai",
    ),
    "fashion_luxury": ("fashion", "beauty", "luxury", "style", "cosmetic", "makeup", "model", "jewelry"),
    "sports_action": ("sport", "sports", "fitness", "gym", "training", "football", "basketball", "running", "workout"),
    "food_restaurant": ("food", "restaurant", "cafe", "coffee", "cooking", "kitchen", "meal", "drink", "bar"),
    "real_estate_clean": (
        "real estate",
        "property",
        "architecture",
        "architect",
        "interior",
        "house",
        "home",
        "apartment",
        "building",
    ),
    "education_clean": ("education", "school", "student", "classroom", "course", "learning", "teacher", "university"),
    "medical_clean": ("medical", "health", "doctor", "clinic", "hospital", "medicine", "care", "wellness"),
}
DEFAULT_PACK_BY_CATEGORY = (
    ("mockups", "screen_device_mockup"),
    ("mockup", "screen_device_mockup"),
    ("infographics", "infographic_data_clean"),
    ("infographic", "infographic_data_clean"),
    ("overlays & icons", "neon_retro_synth"),
    ("free", "abstract_clean_background"),
    ("typography", "abstract_clean_background"),
    ("titles", "abstract_clean_background"),
    ("title", "abstract_clean_background"),
    ("slideshow", "travel_lifestyle"),
    ("slideshows", "travel_lifestyle"),
    ("intro", "business_clean"),
    ("intros", "business_clean"),
    ("lower third", "business_clean"),
    ("lower thirds", "business_clean"),
)
FALLBACK_PACKS = (
    "abstract_clean_background",
    "business_clean",
    "social_media_creator",
    "cinematic_film_trailer",
    "music_party_nightlife",
    "travel_lifestyle",
    "technology_digital",
    "wedding_warm",
)
PREMIERE_SUPPORTED_IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
PREMIERE_SUPPORTED_VIDEO_SUFFIXES = {".avi", ".m4v", ".mov", ".mp4", ".mpeg", ".mpg"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Given an exported PRPROJ JSON and an already-opened/converted Premiere project, "
            "fill ordinary visual empty sequences reachable from final/render bins with stock assets."
        )
    )
    parser.add_argument("project_json", help="Path to the first prproj_to_json output.")
    parser.add_argument("--project-path", required=True, help="Path of the opened/converted .prproj.")
    parser.add_argument("--asset-bank-root", type=Path, default=DEFAULT_ASSET_BANK_ROOT)
    parser.add_argument(
        "--asset-manifest",
        type=Path,
        help="Path to asset_bank_manifest.jsonl. Defaults to <asset-bank-root>/asset_bank_manifest.jsonl.",
    )
    parser.add_argument("--output-dir", required=True, help="Working directory for the generated UXP plugin.")
    parser.add_argument("--case-log-dir", help="Optional external per-case log directory for UXP status/step/report files.")
    parser.add_argument("--case-id", default="")
    parser.add_argument("--item-tags", default="")
    parser.add_argument("--item-details", default="")
    parser.add_argument("--item-url", default="")
    parser.add_argument("--max-slots", type=int, default=64)
    parser.add_argument("--video-track-index", type=int, default=0)
    parser.add_argument("--start-time-seconds", type=float, default=0.0)
    parser.add_argument("--min-visual-slot-width", type=int, default=DEFAULT_MIN_VISUAL_SLOT_WIDTH)
    parser.add_argument("--min-visual-slot-height", type=int, default=DEFAULT_MIN_VISUAL_SLOT_HEIGHT)
    parser.add_argument("--premiere-app-name", default=DEFAULT_PREMIERE_APP_NAME)
    parser.add_argument("--udt-app-name", default=DEFAULT_UDT_APP_NAME)
    parser.add_argument("--udt-service-port", type=int)
    parser.add_argument("--host-version-prefix")
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--udt-timeout-seconds", type=int, default=DEFAULT_UDT_TIMEOUT_SECONDS)
    parser.add_argument("--udt-connect-attempts", type=int, default=DEFAULT_UDT_CONNECT_ATTEMPTS)
    parser.add_argument("--udt-connect-retry-delay-seconds", type=float, default=DEFAULT_UDT_CONNECT_RETRY_DELAY_SECONDS)
    parser.add_argument("--panel-timeout-seconds", type=int, default=DEFAULT_PANEL_TIMEOUT_SECONDS)
    parser.add_argument("--indent", type=int, default=2)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="Insert even if a selected empty-slot sequence has clips.")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")


def run_step(label: str, command: list[str], cwd: Path) -> None:
    print(f"[{label}] {' '.join(str(part) for part in command)}")
    subprocess.run(command, cwd=str(cwd), check=True)


def run_step_with_retry(
    label: str,
    command: list[str],
    cwd: Path,
    *,
    attempts: int = 2,
    retry_wait_seconds: float = 1.0,
) -> None:
    last_error: subprocess.CalledProcessError | None = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            run_step(label if attempt == 1 else f"{label} retry {attempt}", command, cwd)
            return
        except subprocess.CalledProcessError as error:
            last_error = error
            if attempt >= attempts:
                break
            print(f"[warn] {label} failed with exit code {error.returncode}; retrying in {retry_wait_seconds}s.")
            time.sleep(retry_wait_seconds)
    if last_error:
        raise last_error


def run_step_allow_failure(label: str, command: list[str], cwd: Path) -> bool:
    print(f"[{label}] {' '.join(str(part) for part in command)}")
    try:
        subprocess.run(command, cwd=str(cwd), check=True)
        return True
    except subprocess.CalledProcessError as error:
        print(f"[warn] {label} failed with exit code {error.returncode}; checking automation status.")
        return False


def resolve_manifest_asset_path(row: dict[str, Any], *, manifest_path: Path, asset_bank_root: Path) -> Path | None:
    candidates: list[Path] = []
    raw_local_path = str(row.get("local_path") or "").strip()
    if raw_local_path:
        candidates.append(Path(raw_local_path).expanduser())
    raw_relative_path = str(row.get("relative_path") or "").strip()
    if raw_relative_path:
        relative_path = Path(raw_relative_path)
        if relative_path.is_absolute():
            candidates.append(relative_path.expanduser())
        else:
            candidates.append(asset_bank_root / relative_path)
            candidates.append(manifest_path.parent / relative_path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def load_asset_manifest(path: Path, *, asset_bank_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            text = raw_line.strip()
            if not text:
                continue
            row = json.loads(text)
            local_path = resolve_manifest_asset_path(row, manifest_path=path, asset_bank_root=asset_bank_root)
            media_type = row.get("media_type")
            suffix = local_path.suffix.lower() if local_path else ""
            if media_type == "image" and suffix not in PREMIERE_SUPPORTED_IMAGE_SUFFIXES:
                continue
            if media_type == "video" and suffix not in PREMIERE_SUPPORTED_VIDEO_SUFFIXES:
                continue
            if local_path and media_type in {"image", "video"}:
                row["local_path"] = str(local_path)
                rows.append(row)
    return rows


def normalize_bin_name(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", value.lower())).strip()


def is_final_bin_name(value: str) -> bool:
    return FINAL_BIN_RE.search(normalize_bin_name(value)) is not None


def is_asset_bin_name(value: str) -> bool:
    return ASSET_BIN_RE.search(normalize_bin_name(value)) is not None


def tree_path_segments(tree_path: str) -> list[str]:
    return [segment.strip() for segment in str(tree_path or "").split("\\") if segment.strip()]


def bin_path_segments_from_tree_path(tree_path: str) -> tuple[str, ...]:
    segments = tree_path_segments(tree_path)
    if len(segments) <= 2:
        return ()
    return tuple(segments[1:-1])


def bin_path_has_final(bin_path: tuple[str, ...]) -> bool:
    return any(is_final_bin_name(part) for part in bin_path)


def bin_path_has_asset(bin_path: tuple[str, ...]) -> bool:
    return any(is_asset_bin_name(part) for part in bin_path)


def sequence_alias_from_node_id(node_id: str | None) -> str | None:
    return f"sequence:{node_id}" if node_id else None


def project_item_alias_from_node_id(node_id: str | None) -> str | None:
    return f"project-item:{node_id}" if node_id else None


def sequence_clip_count(sequence: dict[str, Any]) -> int:
    total = 0
    for track_name in ("video_tracks", "audio_tracks"):
        for track in sequence.get(track_name) or []:
            total += len(track.get("clips") or [])
    return total


def sequence_video_clip_count(sequence: dict[str, Any]) -> int:
    return sum(len(track.get("clips") or []) for track in sequence.get("video_tracks") or [])


def sequence_duration_seconds(sequence: dict[str, Any], default: float = 5.0) -> float:
    duration = 0.0
    project_item = sequence.get("project_item") or {}
    out_seconds = ((project_item.get("out_point") or {}).get("seconds"))
    if isinstance(out_seconds, (int, float)):
        duration = max(duration, float(out_seconds))
    for track_name in ("video_tracks", "audio_tracks"):
        for track in sequence.get(track_name) or []:
            for clip in track.get("clips") or []:
                end_seconds = (((clip.get("end") or {}).get("seconds")))
                if isinstance(end_seconds, (int, float)):
                    duration = max(duration, float(end_seconds))
    return duration if duration > 0 else default


def clip_reference_duration_seconds(clip: dict[str, Any]) -> float | None:
    in_seconds = ((clip.get("in_point") or {}).get("seconds"))
    out_seconds = ((clip.get("out_point") or {}).get("seconds"))
    if isinstance(in_seconds, (int, float)) and isinstance(out_seconds, (int, float)):
        return max(0.0, float(out_seconds) - float(in_seconds))
    start_seconds = ((clip.get("start") or {}).get("seconds"))
    end_seconds = ((clip.get("end") or {}).get("seconds"))
    if isinstance(start_seconds, (int, float)) and isinstance(end_seconds, (int, float)):
        return max(0.0, float(end_seconds) - float(start_seconds))
    return None


def frame_size(sequence: dict[str, Any]) -> tuple[int, int]:
    raw = sequence.get("frame_size") or {}
    width = raw.get("width") if isinstance(raw, dict) else None
    height = raw.get("height") if isinstance(raw, dict) else None
    try:
        width_int = int(width)
        height_int = int(height)
    except (TypeError, ValueError):
        return 1920, 1080
    if width_int <= 0 or height_int <= 0:
        return 1920, 1080
    return width_int, height_int


def annotate_sequence(sequence: dict[str, Any]) -> dict[str, Any]:
    project_item = sequence.get("project_item") or {}
    node_id = str(project_item.get("node_id") or "").strip()
    tree_path = str(project_item.get("tree_path") or "")
    bin_path = bin_path_segments_from_tree_path(tree_path)
    width, height = frame_size(sequence)
    return {
        "sequence": sequence,
        "alias": sequence_alias_from_node_id(node_id),
        "projectItemAlias": project_item_alias_from_node_id(node_id),
        "nodeId": node_id,
        "name": str(sequence.get("name") or project_item.get("name") or "").strip(),
        "treePath": tree_path,
        "binPath": bin_path,
        "clipCount": sequence_clip_count(sequence),
        "videoClipCount": sequence_video_clip_count(sequence),
        "ownDurationSeconds": sequence_duration_seconds(sequence),
        "maxReferenceDurationSeconds": 0.0,
        "durationSeconds": sequence_duration_seconds(sequence),
        "frameWidth": width,
        "frameHeight": height,
    }


def add_sequence_ordinals_by_name(items: list[dict[str, Any]]) -> None:
    occurrence_by_name: dict[str, int] = {}
    for item in items:
        name = str(item.get("name") or "").strip()
        ordinal = occurrence_by_name.get(name, 0)
        occurrence_by_name[name] = ordinal + 1
        item["sequenceOrdinalByName"] = ordinal


def nested_sequence_edges(item: dict[str, Any]) -> set[str]:
    edges: set[str] = set()
    sequence = item.get("sequence") or {}
    for track_name in ("video_tracks", "audio_tracks"):
        for track in sequence.get(track_name) or []:
            for clip in track.get("clips") or []:
                project_item = clip.get("project_item") or {}
                if not project_item.get("is_sequence"):
                    continue
                node_id = str(project_item.get("node_id") or "").strip()
                if node_id:
                    edges.add(node_id)
    return edges


def nested_sequence_references(item: dict[str, Any]) -> list[tuple[str, float]]:
    references: list[tuple[str, float]] = []
    sequence = item.get("sequence") or {}
    for track_name in ("video_tracks", "audio_tracks"):
        for track in sequence.get(track_name) or []:
            for clip in track.get("clips") or []:
                project_item = clip.get("project_item") or {}
                if not project_item.get("is_sequence"):
                    continue
                node_id = str(project_item.get("node_id") or "").strip()
                duration = clip_reference_duration_seconds(clip)
                if node_id and duration is not None:
                    references.append((node_id, duration))
    return references


def final_subtree_empty_sequences(exported_json: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sequences = (exported_json.get("project") or {}).get("sequences") or []
    annotated = [annotate_sequence(sequence) for sequence in sequences]
    add_sequence_ordinals_by_name(annotated)
    by_node_id = {str(item["nodeId"]): item for item in annotated if item.get("nodeId")}
    roots = [
        item
        for item in annotated
        if item.get("nodeId")
        and bin_path_has_final(item["binPath"])
        and not bin_path_has_asset(item["binPath"])
    ]
    reachable_ids: set[str] = set()
    reference_durations: dict[str, float] = {}
    stack = [str(item["nodeId"]) for item in roots]
    while stack:
        node_id = stack.pop()
        if node_id in reachable_ids:
            continue
        reachable_ids.add(node_id)
        item = by_node_id.get(node_id)
        if not item:
            continue
        for child_node_id, reference_duration in nested_sequence_references(item):
            reference_durations[child_node_id] = max(
                reference_durations.get(child_node_id, 0.0),
                reference_duration,
            )
            if child_node_id not in reachable_ids:
                stack.append(child_node_id)
    empty = []
    for node_id in sorted(reachable_ids):
        item = by_node_id.get(node_id)
        if not item:
            continue
        max_reference_duration = reference_durations.get(node_id, 0.0)
        item["maxReferenceDurationSeconds"] = max_reference_duration
        item["durationSeconds"] = max(float(item.get("ownDurationSeconds") or 0.0), max_reference_duration)
        if item["clipCount"] > 0:
            continue
        if bin_path_has_asset(item["binPath"]):
            continue
        empty.append(item)
    return roots, empty


def classify_slot(item: dict[str, Any], *, min_width: int, min_height: int) -> dict[str, Any]:
    name = str(item.get("name") or "")
    tree_path = str(item.get("treePath") or "")
    path_parts = [part for part in re.split(r"[\\/]+", tree_path) if part]
    local_path_text = " ".join(path_parts[-3:])
    slot_text = f"{local_path_text} {name}"
    width = int(item.get("frameWidth") or 0)
    height = int(item.get("frameHeight") or 0)
    if LOGO_SLOT_RE.search(slot_text):
        return {"supported": True, "reason": "visual_logo_image_slot", "preferredMediaType": "image"}
    if SPECIAL_SLOT_RE.search(slot_text):
        return {"supported": False, "reason": "special_slot_deferred", "preferredMediaType": None}
    if SLIDE_SLOT_RE.search(slot_text) and not VIDEO_SLOT_RE.search(slot_text):
        return {"supported": True, "reason": "visual_slide_image_slot", "preferredMediaType": "image"}
    if VIDEO_SLOT_RE.search(slot_text):
        return {"supported": True, "reason": "visual_video_slot_name", "preferredMediaType": "video"}
    if VISUAL_SLOT_RE.search(slot_text):
        return {"supported": True, "reason": "visual_image_slot_name", "preferredMediaType": "image"}
    if width < min_width or height < min_height:
        return {"supported": False, "reason": "too_small_for_stock_visual", "preferredMediaType": None}
    if TITLE_BACKGROUND_SLOT_RE.search(slot_text) and width >= 640 and height >= 360:
        return {"supported": True, "reason": "large_title_background_slot", "preferredMediaType": "image"}
    if width >= 640 and height >= 360:
        return {"supported": True, "reason": "large_ambiguous_final_empty_sequence", "preferredMediaType": "image"}
    return {"supported": False, "reason": "ambiguous_non_visual_slot", "preferredMediaType": None}


def score_pack(text: str, keywords: tuple[str, ...]) -> int:
    normalized = text.lower()
    score = 0
    for keyword in keywords:
        if " " in keyword:
            if keyword in normalized:
                score += 3
            continue
        score += len(re.findall(rf"\b{re.escape(keyword)}\b", normalized))
    return score


def infer_primary_pack(*, item_tags: str, item_details: str, item_url: str) -> dict[str, Any]:
    signal_text = " ".join(part for part in (item_tags, item_details, item_url) if part).lower()
    scores = {pack: score_pack(signal_text, keywords) for pack, keywords in PACK_KEYWORDS.items()}
    best_pack, best_score = max(scores.items(), key=lambda item: item[1])
    if SLIDE_SLOT_RE.search(signal_text):
        if best_score > 0:
            return {"pack": best_pack, "reason": "metadata_slide_keyword", "scores": scores}
        return {"pack": "travel_lifestyle", "reason": "metadata_slide_default", "scores": scores}
    if best_score > 0:
        return {"pack": best_pack, "reason": "metadata_keyword", "scores": scores}
    for keyword, pack in DEFAULT_PACK_BY_CATEGORY:
        if keyword in signal_text:
            return {"pack": pack, "reason": f"category_default:{keyword}", "scores": scores}
    return {"pack": "abstract_clean_background", "reason": "global_default", "scores": scores}


def slot_pack(primary_pack: str, slot: dict[str, Any], *, item_tags: str, item_details: str) -> str:
    text = f"{item_tags} {item_details} {slot.get('treePath')} {slot.get('name')}".lower()
    if SLIDE_SLOT_RE.search(text) and primary_pack == "abstract_clean_background":
        return "travel_lifestyle"
    if "typography" in text or "titles" in text or TITLE_BACKGROUND_SLOT_RE.search(text):
        if primary_pack == "abstract_clean_background":
            return "abstract_clean_background"
    return primary_pack


def stable_index(seed: str, count: int) -> int:
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % max(1, count)


def assets_for(
    assets: list[dict[str, Any]],
    *,
    pack: str,
    media_type: str,
    duration_seconds: float,
) -> list[dict[str, Any]]:
    candidates = [
        asset
        for asset in assets
        if asset.get("pack") == pack and asset.get("media_type") == media_type
    ]
    if media_type == "video":
        required_duration = max(0.1, float(duration_seconds))
        long_enough = [
            asset
            for asset in candidates
            if isinstance(asset.get("duration_seconds"), (int, float))
            and float(asset["duration_seconds"]) + (1.0 / 30.0) >= required_duration
        ]
        candidates = long_enough
    return sorted(candidates, key=lambda asset: str(asset.get("asset_id") or asset.get("local_path") or ""))


def choose_asset(
    assets: list[dict[str, Any]],
    *,
    pack: str,
    preferred_media_type: str,
    duration_seconds: float,
    seed: str,
    used_asset_ids: set[str],
) -> tuple[dict[str, Any] | None, str, str]:
    alternate_media_type = "image" if preferred_media_type == "video" else "video"

    candidate_orders: list[tuple[str, str]] = [
        (preferred_media_type, pack),
        (alternate_media_type, pack),
    ]
    for fallback_pack in FALLBACK_PACKS:
        if fallback_pack == pack:
            continue
        candidate_orders.append((preferred_media_type, fallback_pack))
        candidate_orders.append((alternate_media_type, fallback_pack))

    reuse_fallback: tuple[dict[str, Any], str, str] | None = None
    for media_type, candidate_pack in candidate_orders:
        candidates = assets_for(
            assets,
            pack=candidate_pack,
            media_type=media_type,
            duration_seconds=duration_seconds,
        )
        if not candidates:
            continue
        start = stable_index(f"{seed}:{candidate_pack}:{media_type}", len(candidates))
        for offset in range(len(candidates)):
            asset = candidates[(start + offset) % len(candidates)]
            asset_id = str(asset.get("asset_id") or asset.get("local_path") or "")
            if asset_id not in used_asset_ids:
                used_asset_ids.add(asset_id)
                return asset, candidate_pack, media_type
        if reuse_fallback is None:
            reuse_fallback = (candidates[start], candidate_pack, media_type)
    if reuse_fallback is not None:
        asset, candidate_pack, media_type = reuse_fallback
        return asset, candidate_pack, media_type
    return None, pack, preferred_media_type


def compute_fill_scale_percent(
    *,
    target_width: int,
    target_height: int,
    source_width: Any,
    source_height: Any,
) -> float:
    try:
        src_w = float(source_width)
        src_h = float(source_height)
    except (TypeError, ValueError):
        return 100.0
    if target_width <= 0 or target_height <= 0 or src_w <= 0 or src_h <= 0:
        return 100.0
    return round(max(target_width / src_w, target_height / src_h) * 100.0, 4)


def compute_still_fill_scale_percent(
    *,
    target_width: int,
    target_height: int,
    source_width: Any,
    source_height: Any,
) -> float:
    raw_fill_scale = compute_fill_scale_percent(
        target_width=target_width,
        target_height=target_height,
        source_width=source_width,
        source_height=source_height,
    )
    try:
        src_w = float(source_width)
        src_h = float(source_height)
    except (TypeError, ValueError):
        return max(100.0, raw_fill_scale)
    if target_width <= 0 or target_height <= 0 or src_w <= 0 or src_h <= 0:
        return max(100.0, raw_fill_scale)
    width_scale = target_width / src_w
    height_scale = target_height / src_h
    contain_scale = min(width_scale, height_scale)
    fill_scale = max(width_scale, height_scale)
    if contain_scale <= 0:
        return max(100.0, raw_fill_scale)
    normalized_fill_scale = round((fill_scale / contain_scale) * 100.0, 4)
    return round(max(100.0, raw_fill_scale, normalized_fill_scale), 4)


def motion_component_snapshot(scale_percent: float) -> dict[str, Any]:
    return {
        "displayName": "Motion",
        "matchName": "AE.ADBE Motion",
        "index": 0,
        "properties": [
            {"index": 0, "value": [0.5, 0.5]},
            {"index": 1, "value": scale_percent},
            {"index": 2, "value": scale_percent},
            {"index": 3, "value": True},
            {"index": 4, "value": 0},
            {"index": 5, "value": [0.5, 0.5]},
        ],
    }


def summarize_slot(item: dict[str, Any], classification: dict[str, Any]) -> dict[str, Any]:
    return {
        "sequenceAlias": item.get("alias"),
        "projectItemAlias": item.get("projectItemAlias"),
        "sequenceOrdinalByName": item.get("sequenceOrdinalByName"),
        "nodeId": item.get("nodeId"),
        "name": item.get("name"),
        "treePath": item.get("treePath"),
        "durationSeconds": item.get("durationSeconds"),
        "ownDurationSeconds": item.get("ownDurationSeconds"),
        "maxReferenceDurationSeconds": item.get("maxReferenceDurationSeconds"),
        "frameWidth": item.get("frameWidth"),
        "frameHeight": item.get("frameHeight"),
        "clipCount": item.get("clipCount"),
        "classification": classification,
    }


def build_slot_mappings(
    *,
    empty_slots: list[dict[str, Any]],
    assets: list[dict[str, Any]],
    case_id: str,
    item_tags: str,
    item_details: str,
    item_url: str,
    max_slots: int,
    min_width: int,
    min_height: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    theme = infer_primary_pack(item_tags=item_tags, item_details=item_details, item_url=item_url)
    primary_pack = str(theme["pack"])
    used_asset_ids: set[str] = set()
    mappings: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []

    for item in sorted(empty_slots, key=lambda slot: (str(slot.get("treePath") or ""), str(slot.get("name") or ""))):
        classification = classify_slot(item, min_width=min_width, min_height=min_height)
        if not classification["supported"]:
            unsupported.append(summarize_slot(item, classification))
            continue
        if len(mappings) >= max_slots:
            unsupported.append(
                summarize_slot(
                    item,
                    {
                        "supported": False,
                        "reason": "max_slots_reached",
                        "preferredMediaType": classification.get("preferredMediaType"),
                    },
                )
            )
            continue
        duration = float(item.get("durationSeconds") or 5.0)
        pack = slot_pack(primary_pack, item, item_tags=item_tags, item_details=item_details)
        preferred_media_type = str(classification.get("preferredMediaType") or "image")
        asset, selected_pack, selected_media_type = choose_asset(
            assets,
            pack=pack,
            preferred_media_type=preferred_media_type,
            duration_seconds=duration,
            seed=f"{case_id}:{item.get('alias')}:{item.get('treePath')}:{len(mappings)}",
            used_asset_ids=used_asset_ids,
        )
        if not asset:
            unsupported.append(
                summarize_slot(
                    item,
                    {
                        "supported": False,
                        "reason": "no_matching_stock_asset",
                        "preferredMediaType": preferred_media_type,
                    },
                )
            )
            continue
        target_width = int(item.get("frameWidth") or 1920)
        target_height = int(item.get("frameHeight") or 1080)
        scale_percent = compute_fill_scale_percent(
            target_width=target_width,
            target_height=target_height,
            source_width=asset.get("width"),
            source_height=asset.get("height"),
        )
        fit_mode = "center_crop_fill"
        if selected_media_type == "image":
            scale_percent = compute_still_fill_scale_percent(
                target_width=target_width,
                target_height=target_height,
                source_width=asset.get("width"),
                source_height=asset.get("height"),
            )
            fit_mode = "center_crop_fill_still_normalized"
        mappings.append(
            {
                "slot": summarize_slot(item, classification),
                "asset": {
                    "assetId": asset.get("asset_id"),
                    "mediaType": selected_media_type,
                    "pack": selected_pack,
                    "localPath": asset.get("local_path"),
                    "relativePath": asset.get("relative_path"),
                    "source": asset.get("source"),
                    "sourceId": asset.get("source_id"),
                    "landingUrl": asset.get("landing_url"),
                    "license": asset.get("license"),
                    "licenseVersion": asset.get("license_version"),
                    "width": asset.get("width"),
                    "height": asset.get("height"),
                    "durationSeconds": asset.get("duration_seconds"),
                },
                "fit": {
                    "mode": fit_mode,
                    "targetWidth": target_width,
                    "targetHeight": target_height,
                    "sourceWidth": asset.get("width"),
                    "sourceHeight": asset.get("height"),
                    "scalePercent": scale_percent,
                    "position": [0.5, 0.5],
                    "anchorPoint": [0.5, 0.5],
                },
                "selection": {
                    "primaryPack": primary_pack,
                    "requestedPack": pack,
                    "selectedPack": selected_pack,
                    "preferredMediaType": preferred_media_type,
                    "selectedMediaType": selected_media_type,
                },
            }
        )
    return mappings, unsupported, theme


def summarize_final_root(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "sequenceAlias": item.get("alias"),
        "projectItemAlias": item.get("projectItemAlias"),
        "nodeId": item.get("nodeId"),
        "name": item.get("name"),
        "treePath": item.get("treePath"),
        "durationSeconds": item.get("durationSeconds"),
        "ownDurationSeconds": item.get("ownDurationSeconds"),
        "maxReferenceDurationSeconds": item.get("maxReferenceDurationSeconds"),
        "clipCount": item.get("clipCount"),
    }


def build_manual_asset_plan(
    *,
    project_path: Path,
    mappings: list[dict[str, Any]],
    status_file: Path,
    step_log_file: Path,
    report_file: Path,
    video_track_index: int,
    start_time_seconds: float,
) -> dict[str, Any]:
    tool_calls: list[dict[str, Any]] = [
        {
            "step": 1,
            "tool": "bind_active_project",
            "args": {
                "projectPath": str(project_path),
            },
        }
    ]
    step = 2
    for index, mapping in enumerate(mappings):
        slot = mapping["slot"]
        asset = mapping["asset"]
        fit = mapping["fit"]
        sequence_alias = slot["sequenceAlias"]
        project_item_alias = slot["projectItemAlias"]
        imported_alias = f"project-item:manual-visual-asset-{index:03d}"
        clip_alias = f"clip:manual-visual-asset-{index:03d}"
        duration_seconds = max(0.1, float(slot.get("durationSeconds") or 5.0))
        source_out_seconds = duration_seconds
        if asset.get("mediaType") == "video" and isinstance(asset.get("durationSeconds"), (int, float)):
            source_out_seconds = max(0.1, min(duration_seconds, float(asset["durationSeconds"])))
        effective_duration_seconds = source_out_seconds
        tool_calls.extend(
            [
                {
                    "step": step,
                    "tool": "register_existing_sequence",
                    "args": {
                        "sequenceAlias": sequence_alias,
                        "projectItemAlias": project_item_alias,
                        "sequenceOrdinalByName": slot.get("sequenceOrdinalByName"),
                        "sequenceName": slot.get("name"),
                    },
                },
                {
                    "step": step + 1,
                    "tool": "import_media_item",
                    "args": {
                        "projectItemAlias": imported_alias,
                        "parentAlias": "project:root",
                        "filePath": str(asset["localPath"]),
                        "allowOffline": False,
                    },
                },
                {
                    "step": step + 2,
                    "tool": "activate_sequence",
                    "args": {
                        "sequenceAlias": sequence_alias,
                    },
                },
                {
                    "step": step + 3,
                    "tool": "create_clip_from_project_item",
                    "args": {
                        "clipAlias": clip_alias,
                        "sequenceAlias": sequence_alias,
                        "projectItemAlias": imported_alias,
                        "trackType": "video",
                        "trackIndex": video_track_index,
                        "startTimeSeconds": start_time_seconds,
                        "sourceInSeconds": 0.0,
                        "sourceOutSeconds": source_out_seconds,
                        "durationSeconds": effective_duration_seconds,
                        "disabled": False,
                        "name": Path(str(asset["localPath"])).name,
                        "sourceType": "project_item",
                        "videoTrackIndex": video_track_index,
                        "audioTrackIndex": -1,
                        "suppressLinkedAudio": True,
                    },
                },
                {
                    "step": step + 4,
                    "tool": "apply_clip_component_snapshot",
                    "args": {
                        "clipAlias": clip_alias,
                        "componentSnapshot": motion_component_snapshot(float(fit["scalePercent"])),
                    },
                },
            ]
        )
        step += 5
    tool_calls.append({"step": step, "tool": "save_project", "args": {}})
    return {
        "version": 3,
        "mode": "insert_manual_visual_assets_into_empty_sequences",
        "project": {
            "name": project_path.name,
            "sourceProjectPath": str(project_path),
        },
        "sourceJsonPath": "",
        "targetProjectPath": str(project_path),
        "toolCalls": tool_calls,
        "automation": {
            "resetPremiereStateBeforeRun": False,
            "statusFilePath": str(status_file),
            "toolStepLogPath": str(step_log_file),
            "toolReportPath": str(report_file),
        },
        "manualAssetInsertion": {
            "slotCount": len(mappings),
            "videoTrackIndex": video_track_index,
            "startTimeSeconds": start_time_seconds,
            "mappings": mappings,
        },
    }


def wait_for_automation_status(
    *,
    status_file: Path,
    timeout_seconds: int,
    poll_seconds: float = 0.5,
    min_status_timestamp: float | None = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    last_stage = None
    while time.monotonic() < deadline:
        payload = parse_status_file(status_file) or latest_uxp_automation_status(status_file)
        if payload:
            payload_timestamp = status_payload_timestamp(payload)
            if (
                min_status_timestamp is not None
                and payload_timestamp is not None
                and payload_timestamp + 1e-6 < min_status_timestamp
            ):
                payload = None
        if payload:
            stage = str(payload.get("stage") or "").strip()
            if stage and stage != last_stage:
                print(f"[wait] manual asset automation stage -> {stage}")
                last_stage = stage
            if stage == "failed":
                error = payload.get("error") or {}
                message = error.get("message") if isinstance(error, dict) else str(error)
                raise RuntimeError(f"Manual asset insertion failed: {message}")
            if stage == "completed":
                return payload
        time.sleep(poll_seconds)
    raise TimeoutError(f"Timed out waiting for manual asset insertion automation: {status_file}")


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    python_executable = sys.executable or "python3"

    project_json_path = Path(args.project_json).expanduser().resolve()
    project_path = Path(args.project_path).expanduser().resolve()
    asset_bank_root = args.asset_bank_root.expanduser().resolve()
    asset_manifest_path = (
        args.asset_manifest.expanduser().resolve()
        if args.asset_manifest
        else asset_bank_root / "asset_bank_manifest.jsonl"
    )
    output_dir = Path(args.output_dir).expanduser().resolve()
    logs_dir = output_dir / "logs"
    case_log_dir = Path(args.case_log_dir).expanduser().resolve() if args.case_log_dir else logs_dir
    plugin_dir = output_dir / "uxp-plugin"
    plan_path = output_dir / "insert_manual_assets.tool_calls.json"
    manifest_path = output_dir / "insert_manual_assets_manifest.json"
    status_file = case_log_dir / "manual_assets.latest.status.json"
    step_log_file = case_log_dir / "manual_assets.latest.steps.jsonl"
    report_file = case_log_dir / "manual_assets.latest.report.json"

    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    case_log_dir.mkdir(parents=True, exist_ok=True)

    exported_json = load_json(project_json_path)
    final_roots, empty_slots = final_subtree_empty_sequences(exported_json)
    manifest: dict[str, Any] = {
        "projectJson": str(project_json_path),
        "projectPath": str(project_path),
        "assetBankRoot": str(asset_bank_root),
        "assetManifest": str(asset_manifest_path),
        "caseId": args.case_id,
        "itemTags": args.item_tags,
        "itemDetails": args.item_details,
        "itemUrl": args.item_url,
        "finalRoots": [summarize_final_root(item) for item in final_roots],
        "emptyFinalSubtreeSlots": [summarize_slot(item, {"supported": None, "reason": "unclassified"}) for item in empty_slots],
        "status": "pending",
    }

    if not asset_manifest_path.is_file():
        manifest["status"] = "skipped_no_asset_manifest"
        write_json(manifest_path, manifest, indent=args.indent)
        print(json.dumps(manifest, ensure_ascii=False, indent=args.indent))
        return 0

    assets = load_asset_manifest(asset_manifest_path, asset_bank_root=asset_bank_root)
    manifest["assetCount"] = len(assets)
    if not final_roots:
        manifest["status"] = "skipped_no_final_roots"
        write_json(manifest_path, manifest, indent=args.indent)
        print(json.dumps(manifest, ensure_ascii=False, indent=args.indent))
        return 0
    if not empty_slots:
        manifest["status"] = "skipped_no_empty_final_subtree_slots"
        write_json(manifest_path, manifest, indent=args.indent)
        print(json.dumps(manifest, ensure_ascii=False, indent=args.indent))
        return 0

    if not args.force:
        empty_slots = [slot for slot in empty_slots if int(slot.get("clipCount") or 0) == 0]

    mappings, unsupported_slots, theme = build_slot_mappings(
        empty_slots=empty_slots,
        assets=assets,
        case_id=args.case_id,
        item_tags=args.item_tags,
        item_details=args.item_details,
        item_url=args.item_url,
        max_slots=max(0, args.max_slots),
        min_width=max(1, args.min_visual_slot_width),
        min_height=max(1, args.min_visual_slot_height),
    )
    manifest.update(
        {
            "theme": theme,
            "slotMappings": mappings,
            "unsupportedEmptySlots": unsupported_slots,
            "insertedSlotCount": len(mappings),
            "unsupportedEmptySlotCount": len(unsupported_slots),
        }
    )
    if not mappings:
        manifest["status"] = "skipped_no_supported_empty_slots"
        write_json(manifest_path, manifest, indent=args.indent)
        print(json.dumps(manifest, ensure_ascii=False, indent=args.indent))
        return 0

    plan = build_manual_asset_plan(
        project_path=project_path,
        mappings=mappings,
        status_file=status_file,
        step_log_file=step_log_file,
        report_file=report_file,
        video_track_index=max(0, args.video_track_index),
        start_time_seconds=max(0.0, args.start_time_seconds),
    )
    write_json(plan_path, plan, indent=args.indent)
    manifest.update(
        {
            "status": "prepared",
            "planPath": str(plan_path),
            "uxpPluginDirectory": str(plugin_dir),
        }
    )
    write_json(manifest_path, manifest, indent=args.indent)
    if args.prepare_only:
        print(json.dumps(manifest, ensure_ascii=False, indent=args.indent))
        return 0

    for log_file in logs_dir.glob("*"):
        if log_file.is_file():
            log_file.unlink()

    run_step(
        "manual assets plugin tool_calls_to_uxp_plugin",
        [
            python_executable,
            str(script_dir / "tool_calls_to_uxp_plugin.py"),
            str(plan_path),
            "--output-dir",
            str(plugin_dir),
            "--overwrite",
            "--plugin-id",
            f"org.prproducer.premiere.manualassets.{int(time.time())}",
            "--plugin-name",
            "Insert Manual Visual Assets",
            "--entrypoint-label",
            "Insert Manual Visual Assets",
            "--min-version",
            "25.6.0",
            "--indent",
            str(args.indent),
        ],
        script_dir,
    )
    modal_watcher = subprocess.Popen(
        [
            python_executable,
            str(script_dir / "dismiss_premiere_modals.py"),
            "--app-name",
            args.premiere_app_name,
            "--timeout-seconds",
            str(max(30, min(args.timeout_seconds, 180))),
        ],
        cwd=str(script_dir),
    )

    try:
        run_step_with_retry(
            "manual assets execute udt_plugin_loader",
            [
                python_executable,
                str(script_dir / "udt_plugin_loader.py"),
                str(plugin_dir),
                "--open-devtools",
                "--devtools-app-name",
                args.udt_app_name,
                "--timeout-seconds",
                str(args.udt_timeout_seconds),
                "--unload-known-before-load",
                *(
                    ["--service-port", str(args.udt_service_port)]
                    if args.udt_service_port
                    else []
                ),
                *(
                    ["--host-version-prefix", args.host_version_prefix]
                    if args.host_version_prefix
                    else []
                ),
            ],
            script_dir,
            attempts=max(1, args.udt_connect_attempts),
            retry_wait_seconds=max(0.0, args.udt_connect_retry_delay_seconds),
        )

        panel_label = load_plugin_panel_label(plugin_dir)
        wait_started_at = time.time()
        panel_opened = run_step_allow_failure(
            "manual assets execute open_premiere_uxp_panel",
            [
                python_executable,
                str(script_dir / "open_premiere_uxp_panel.py"),
                panel_label,
                "--app-name",
                args.premiere_app_name,
                "--timeout-seconds",
                str(max(5, min(args.panel_timeout_seconds, DEFAULT_PANEL_TIMEOUT_SECONDS))),
                "--post-open-click-x",
                "825",
                "--post-open-click-y",
                "417",
            ],
            script_dir,
        )
        status_payload = wait_for_automation_status(
            status_file=status_file,
            timeout_seconds=args.timeout_seconds,
            min_status_timestamp=wait_started_at,
        )
    finally:
        modal_watcher.terminate()
        try:
            modal_watcher.wait(timeout=2)
        except subprocess.TimeoutExpired:
            modal_watcher.kill()
            modal_watcher.wait(timeout=2)

    manifest.update(
        {
            "status": "completed",
            "panelOpened": panel_opened,
            "finalStatus": status_payload,
        }
    )
    write_json(manifest_path, manifest, indent=args.indent)
    print(json.dumps(manifest, ensure_ascii=False, indent=args.indent))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

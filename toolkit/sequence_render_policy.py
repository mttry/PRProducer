"""Classify when a nested sequence needs its rendered video as evidence."""

from __future__ import annotations

import math
from typing import Any


def _track_clips(sequence: dict[str, Any], *track_keys: str) -> list[dict[str, Any]]:
    clips: list[dict[str, Any]] = []
    for track_key in track_keys:
        tracks = sequence.get(track_key)
        if not isinstance(tracks, list):
            continue
        for track in tracks:
            if not isinstance(track, dict):
                continue
            clips.extend(
                clip
                for clip in (track.get("clips") or [])
                if isinstance(clip, dict) and not clip.get("disabled")
            )
    return clips


def _clip_end_seconds(clip: dict[str, Any]) -> float | None:
    value = clip.get("endTimeSeconds")
    if value is None:
        end = clip.get("end")
        value = end.get("seconds") if isinstance(end, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) and numeric > 0 else None


def sequence_render_policy(sequence: dict[str, Any] | None) -> dict[str, Any]:
    """Return a conservative render requirement and recoverable duration."""
    if not isinstance(sequence, dict):
        return {"mode": "unknown", "base_render_required": True, "duration_seconds": None}

    visual_clips = _track_clips(sequence, "videoTracks", "video_tracks")
    audio_clips = _track_clips(sequence, "audioTracks", "audio_tracks")
    ends = [end for clip in visual_clips + audio_clips if (end := _clip_end_seconds(clip))]
    duration = max(ends) if ends else None

    if not visual_clips:
        mode = "empty_placeholder" if not audio_clips else "nonvisual_sequence"
        return {"mode": mode, "base_render_required": False, "duration_seconds": duration}
    if len(visual_clips) == 1:
        return {
            "mode": "single_visual_clip",
            "base_render_required": False,
            "duration_seconds": duration,
        }
    return {
        "mode": "composite_visual",
        "base_render_required": True,
        "duration_seconds": duration,
    }

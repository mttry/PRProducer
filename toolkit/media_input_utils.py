#!/usr/bin/env python3
"""Helpers for preparing multimodal media inputs for training/export."""

from __future__ import annotations

from prp_config import CACHE_ROOT
import hashlib
import json
import os
import shutil
import subprocess
import functools
import math
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any


DEFAULT_AUDIO_CACHE_DIR = CACHE_ROOT / "current_state_video_audio"
DEFAULT_VIDEO_REPAIR_CACHE_DIR = CACHE_ROOT / "repaired_videos"
DEFAULT_TRUNCATED_AUDIO_CACHE_DIR = CACHE_ROOT / "truncated_audios"
DEFAULT_MEDIA_PROBE_CACHE_DB = CACHE_ROOT / "media_probe_cache.sqlite3"
DEFAULT_AUDIO_SAMPLING_RATE = 16000
DEFAULT_SILENT_MAX_VOLUME_DB = -80.0
_MEDIA_PROBE_DB_LOCK = threading.Lock()


def _persistent_probe_cache_disabled() -> bool:
    return os.environ.get("MEDIA_PROBE_DISABLE_PERSISTENT_CACHE", "").lower() in {"1", "true", "yes", "on"}


def _resolve_media_tool(env_name: str, executable_name: str) -> str:
    env_value = os.environ.get(env_name)
    if env_value:
        return env_value
    found = shutil.which(executable_name)
    if found:
        return found
    default_path = Path("/usr/bin") / executable_name
    if default_path.exists():
        return str(default_path)
    return executable_name


def _ffprobe_bin() -> str:
    return _resolve_media_tool("FFPROBE_BIN", "ffprobe")


def _ffmpeg_bin() -> str:
    return _resolve_media_tool("FFMPEG_BIN", "ffmpeg")


def _path_cache_signature(path: Path) -> tuple[str, int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return (str(path), int(stat.st_size), int(stat.st_mtime_ns))


def _media_probe_cache_connection(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(db_path), timeout=5)
    connection.execute("PRAGMA busy_timeout = 5000")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS probe_cache (
            probe_kind TEXT NOT NULL,
            path TEXT NOT NULL,
            st_size INTEGER NOT NULL,
            st_mtime_ns INTEGER NOT NULL,
            payload_json TEXT NOT NULL,
            PRIMARY KEY (probe_kind, path, st_size, st_mtime_ns)
        )
        """
    )
    return connection


def _load_persistent_probe(path: Path, *, probe_kind: str, db_path: Path = DEFAULT_MEDIA_PROBE_CACHE_DB) -> Any | None:
    if _persistent_probe_cache_disabled():
        return None
    signature = _path_cache_signature(path)
    if signature is None:
        return None
    path_text, st_size, st_mtime_ns = signature
    with _MEDIA_PROBE_DB_LOCK:
        try:
            connection = _media_probe_cache_connection(db_path)
            row = connection.execute(
                (
                    "SELECT payload_json FROM probe_cache "
                    "WHERE probe_kind = ? AND path = ? AND st_size = ? AND st_mtime_ns = ?"
                ),
                (probe_kind, path_text, st_size, st_mtime_ns),
            ).fetchone()
        except sqlite3.OperationalError:
            return None
        finally:
            if "connection" in locals():
                connection.close()
    if row is None:
        return None
    try:
        return json.loads(row[0])
    except json.JSONDecodeError:
        return None


def _store_persistent_probe(
    path: Path,
    *,
    probe_kind: str,
    payload: Any,
    db_path: Path = DEFAULT_MEDIA_PROBE_CACHE_DB,
) -> None:
    if _persistent_probe_cache_disabled():
        return
    signature = _path_cache_signature(path)
    if signature is None:
        return
    path_text, st_size, st_mtime_ns = signature
    payload_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    with _MEDIA_PROBE_DB_LOCK:
        try:
            connection = _media_probe_cache_connection(db_path)
            connection.execute(
                (
                    "INSERT OR REPLACE INTO probe_cache "
                    "(probe_kind, path, st_size, st_mtime_ns, payload_json) "
                    "VALUES (?, ?, ?, ?, ?)"
                ),
                (probe_kind, path_text, st_size, st_mtime_ns, payload_text),
            )
            connection.commit()
        except sqlite3.OperationalError:
            return
        finally:
            if "connection" in locals():
                connection.close()


@functools.lru_cache(maxsize=32768)
def _run_ffprobe_json_cached(path_text: str) -> dict[str, Any] | None:
    path_obj = Path(path_text).expanduser().resolve()
    cached_payload = _load_persistent_probe(path_obj, probe_kind="ffprobe_json")
    if isinstance(cached_payload, dict):
        return cached_payload
    try:
        completed = subprocess.run(
            [
                _ffprobe_bin(),
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_streams",
                "-show_format",
                path_text,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except Exception:  # noqa: BLE001
        return None
    try:
        payload = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError:
        return None
    _store_persistent_probe(path_obj, probe_kind="ffprobe_json", payload=payload)
    return payload


def _run_ffprobe_json(path: Path) -> dict[str, Any] | None:
    return _run_ffprobe_json_cached(str(path))


@functools.lru_cache(maxsize=32768)
def _media_probe_cached(path_text: str) -> dict[str, Any]:
    path_obj = Path(path_text).expanduser().resolve()
    if not path_obj.exists():
        return {
            "path": str(path_obj),
            "exists": False,
            "hasAudio": False,
            "hasVideo": False,
        }
    payload = _run_ffprobe_json(path_obj) or {}
    streams = payload.get("streams") or []
    has_audio = any((stream.get("codec_type") == "audio") for stream in streams if isinstance(stream, dict))
    has_video = any((stream.get("codec_type") == "video") for stream in streams if isinstance(stream, dict))
    return {
        "path": str(path_obj),
        "exists": True,
        "hasAudio": has_audio,
        "hasVideo": has_video,
        "streamCount": len(streams),
    }


def media_probe(path: str | Path) -> dict[str, Any]:
    path_obj = Path(path).expanduser().resolve()
    return _media_probe_cached(str(path_obj))


@functools.lru_cache(maxsize=32768)
def _image_dimensions_cached(path_text: str) -> tuple[int, int] | None:
    from PIL import Image

    path_obj = Path(path_text).expanduser().resolve()
    if not path_obj.exists():
        return None
    cached_payload = _load_persistent_probe(path_obj, probe_kind="image_dimensions")
    if isinstance(cached_payload, (list, tuple)) and len(cached_payload) == 2:
        try:
            width_i = int(cached_payload[0])
            height_i = int(cached_payload[1])
        except (TypeError, ValueError):
            return None
        if width_i > 0 and height_i > 0:
            return width_i, height_i
    try:
        with Image.open(path_obj) as image:
            width_i, height_i = image.size
    except Exception:  # noqa: BLE001
        return None
    if width_i <= 0 or height_i <= 0:
        return None
    _store_persistent_probe(path_obj, probe_kind="image_dimensions", payload=[width_i, height_i])
    return width_i, height_i


def image_dimensions(path: str | Path) -> tuple[int, int] | None:
    path_obj = Path(path).expanduser().resolve()
    return _image_dimensions_cached(str(path_obj))


@functools.lru_cache(maxsize=32768)
def _video_dimensions_cached(path_text: str) -> tuple[int, int] | None:
    path_obj = Path(path_text).expanduser().resolve()
    if not path_obj.exists():
        return None
    payload = _run_ffprobe_json(path_obj) or {}
    streams = payload.get("streams") or []
    for stream in streams:
        if not isinstance(stream, dict) or stream.get("codec_type") != "video":
            continue
        width = stream.get("width")
        height = stream.get("height")
        try:
            width_i = int(width)
            height_i = int(height)
        except (TypeError, ValueError):
            return None
        if width_i <= 0 or height_i <= 0:
            return None
        return width_i, height_i
    return None


def video_dimensions(path: str | Path) -> tuple[int, int] | None:
    path_obj = Path(path).expanduser().resolve()
    return _video_dimensions_cached(str(path_obj))


@functools.lru_cache(maxsize=32768)
def _video_frame_count_cached(path_text: str) -> int | None:
    path_obj = Path(path_text).expanduser().resolve()
    if not path_obj.exists():
        return None
    payload = _run_ffprobe_json(path_obj) or {}
    streams = payload.get("streams") or []
    for stream in streams:
        if not isinstance(stream, dict) or stream.get("codec_type") != "video":
            continue
        raw_count = stream.get("nb_frames")
        if raw_count in (None, "", "N/A"):
            return None
        try:
            return int(raw_count)
        except (TypeError, ValueError):
            return None
    return None


def video_frame_count(path: str | Path) -> int | None:
    path_obj = Path(path).expanduser().resolve()
    return _video_frame_count_cached(str(path_obj))


@functools.lru_cache(maxsize=32768)
def _media_duration_seconds_cached(path_text: str) -> float | None:
    path_obj = Path(path_text).expanduser().resolve()
    if not path_obj.exists():
        return None
    payload = _run_ffprobe_json(path_obj) or {}
    format_info = payload.get("format") or {}
    raw_duration = format_info.get("duration")
    if raw_duration not in (None, "", "N/A"):
        try:
            duration = float(raw_duration)
            if duration > 0:
                return duration
        except (TypeError, ValueError):
            pass
    streams = payload.get("streams") or []
    for stream in streams:
        if not isinstance(stream, dict):
            continue
        raw_duration = stream.get("duration")
        if raw_duration in (None, "", "N/A"):
            continue
        try:
            duration = float(raw_duration)
            if duration > 0:
                return duration
        except (TypeError, ValueError):
            continue
    return None


def media_duration_seconds(path: str | Path) -> float | None:
    path_obj = Path(path).expanduser().resolve()
    return _media_duration_seconds_cached(str(path_obj))


@functools.lru_cache(maxsize=32768)
def _audio_duration_seconds_cached(path_text: str) -> float | None:
    path_obj = Path(path_text).expanduser().resolve()
    if not path_obj.exists():
        return None
    payload = _run_ffprobe_json(path_obj) or {}
    format_info = payload.get("format") or {}
    raw_duration = format_info.get("duration")
    if raw_duration not in (None, "", "N/A"):
        try:
            duration = float(raw_duration)
            if duration > 0:
                return duration
        except (TypeError, ValueError):
            pass
    streams = payload.get("streams") or []
    for stream in streams:
        if not isinstance(stream, dict) or stream.get("codec_type") != "audio":
            continue
        raw_duration = stream.get("duration")
        if raw_duration in (None, "", "N/A"):
            continue
        try:
            duration = float(raw_duration)
            if duration > 0:
                return duration
        except (TypeError, ValueError):
            continue
    return None


def audio_duration_seconds(path: str | Path) -> float | None:
    path_obj = Path(path).expanduser().resolve()
    return _audio_duration_seconds_cached(str(path_obj))


@functools.lru_cache(maxsize=32768)
def _audio_max_volume_db_cached(path_text: str) -> float | None:
    path_obj = Path(path_text).expanduser().resolve()
    if not path_obj.exists():
        return None
    cached_payload = _load_persistent_probe(path_obj, probe_kind="audio_max_volume_db")
    if isinstance(cached_payload, dict) and cached_payload.get("maxVolumeDb") is not None:
        try:
            return float(cached_payload["maxVolumeDb"])
        except (TypeError, ValueError):
            pass
    try:
        completed = subprocess.run(
            [
                _ffmpeg_bin(),
                "-hide_banner",
                "-nostats",
                "-v",
                "info",
                "-i",
                str(path_obj),
                "-vn",
                "-af",
                "volumedetect",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except Exception:  # noqa: BLE001
        return None
    if completed.returncode != 0:
        return None
    match = re.search(r"max_volume:\s+(-?inf|-?\d+(?:\.\d+)?)\s+dB", completed.stderr)
    if match is None:
        return None
    raw_value = match.group(1)
    try:
        value = float(raw_value)
    except ValueError:
        return None
    _store_persistent_probe(path_obj, probe_kind="audio_max_volume_db", payload={"maxVolumeDb": value})
    return value


def audio_max_volume_db(path: str | Path) -> float | None:
    path_obj = Path(path).expanduser().resolve()
    return _audio_max_volume_db_cached(str(path_obj))


def audio_has_audible_content(
    path: str | Path,
    *,
    silent_max_volume_db: float = DEFAULT_SILENT_MAX_VOLUME_DB,
) -> bool | None:
    value = audio_max_volume_db(path)
    if value is None:
        return None
    if math.isinf(value) and value < 0:
        return False
    return value > silent_max_volume_db


@functools.lru_cache(maxsize=32768)
def _ensure_minimum_video_frames_cached(
    video_path_text: str,
    *,
    min_frames: int = 2,
    cache_dir_text: str,
) -> str:
    video_path_obj = Path(video_path_text).expanduser().resolve()
    frame_count = video_frame_count(video_path_obj)
    if frame_count is None or frame_count >= min_frames:
        return str(video_path_obj)
    if frame_count <= 0:
        raise ValueError(f"Video has no decodable frames: {video_path_obj}")

    cache_root = Path(cache_dir_text).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    stat = video_path_obj.stat()
    digest = hashlib.sha1(
        f"{video_path_obj}|{stat.st_size}|{stat.st_mtime_ns}|{min_frames}".encode("utf-8")
    ).hexdigest()[:20]
    target_path = cache_root / f"{digest}.mp4"
    if target_path.exists() and target_path.stat().st_size > 0:
        return str(target_path)

    temp_path = target_path.with_suffix(".tmp.mp4")
    extra_duration = max(min_frames - frame_count, 1) / 30.0
    subprocess.run(
        [
            _ffmpeg_bin(),
            "-y",
            "-i",
            str(video_path_obj),
            "-vf",
            f"fps=30,tpad=stop_mode=clone:stop_duration={extra_duration}",
            "-frames:v",
            str(min_frames),
            "-an",
            "-pix_fmt",
            "yuv420p",
            str(temp_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    os.replace(temp_path, target_path)
    return str(target_path)


def ensure_minimum_video_frames(
    video_path: str | Path,
    *,
    min_frames: int = 2,
    cache_dir: str | Path = DEFAULT_VIDEO_REPAIR_CACHE_DIR,
) -> str:
    video_path_obj = Path(video_path).expanduser().resolve()
    cache_root = Path(cache_dir).expanduser().resolve()
    return _ensure_minimum_video_frames_cached(
        str(video_path_obj),
        min_frames=min_frames,
        cache_dir_text=str(cache_root),
    )


@functools.lru_cache(maxsize=32768)
def _ensure_max_audio_duration_cached(
    audio_path_text: str,
    *,
    max_seconds: float | None,
    max_samples: int | None,
    cache_dir_text: str,
    sampling_rate: int,
) -> str:
    audio_path_obj = Path(audio_path_text).expanduser().resolve()
    if not audio_path_obj.exists():
        raise FileNotFoundError(f"Audio path does not exist: {audio_path_obj}")

    duration_limit_seconds: float | None = None
    if max_seconds is not None:
        duration_limit_seconds = float(max_seconds)
    if max_samples is not None:
        samples_limit_seconds = float(max_samples) / float(sampling_rate)
        duration_limit_seconds = (
            samples_limit_seconds
            if duration_limit_seconds is None
            else min(duration_limit_seconds, samples_limit_seconds)
        )
    if duration_limit_seconds is None or duration_limit_seconds <= 0:
        return str(audio_path_obj)

    duration = audio_duration_seconds(audio_path_obj)
    if duration is not None and duration <= duration_limit_seconds + 1e-6:
        return str(audio_path_obj)

    cache_root = Path(cache_dir_text).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    stat = audio_path_obj.stat()
    digest = hashlib.sha1(
        (
            f"{audio_path_obj}|{stat.st_size}|{stat.st_mtime_ns}|"
            f"{duration_limit_seconds:.6f}|{sampling_rate}"
        ).encode("utf-8")
    ).hexdigest()[:20]
    target_path = cache_root / f"{digest}.wav"
    if target_path.exists() and target_path.stat().st_size > 0:
        return str(target_path)

    temp_path = target_path.with_suffix(".tmp.wav")
    subprocess.run(
        [
            _ffmpeg_bin(),
            "-y",
            "-i",
            str(audio_path_obj),
            "-t",
            f"{duration_limit_seconds:.6f}",
            "-ac",
            "1",
            "-ar",
            str(sampling_rate),
            "-f",
            "wav",
            str(temp_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    os.replace(temp_path, target_path)
    return str(target_path)


def ensure_max_audio_duration(
    audio_path: str | Path,
    *,
    max_seconds: float | None = None,
    max_samples: int | None = None,
    cache_dir: str | Path = DEFAULT_TRUNCATED_AUDIO_CACHE_DIR,
    sampling_rate: int = DEFAULT_AUDIO_SAMPLING_RATE,
) -> str:
    audio_path_obj = Path(audio_path).expanduser().resolve()
    cache_root = Path(cache_dir).expanduser().resolve()
    return _ensure_max_audio_duration_cached(
        str(audio_path_obj),
        max_seconds=max_seconds,
        max_samples=max_samples,
        cache_dir_text=str(cache_root),
        sampling_rate=sampling_rate,
    )


@functools.lru_cache(maxsize=32768)
def _current_state_video_audio_path_cached(
    video_path_text: str,
    *,
    cache_dir_text: str,
    sampling_rate: int,
    silent_max_volume_db: float,
) -> str | None:
    video_path_obj = Path(video_path_text).expanduser().resolve()
    probe = media_probe(video_path_obj)
    if not probe.get("exists") or not probe.get("hasAudio"):
        return None
    audible = audio_has_audible_content(video_path_obj, silent_max_volume_db=silent_max_volume_db)
    if audible is False:
        return None

    cache_root = Path(cache_dir_text).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    stat = video_path_obj.stat()
    digest = hashlib.sha1(
        f"{video_path_obj}|{stat.st_size}|{stat.st_mtime_ns}|{sampling_rate}".encode("utf-8")
    ).hexdigest()[:20]
    target_path = cache_root / f"{digest}.wav"
    if target_path.exists() and target_path.stat().st_size > 0:
        return str(target_path)

    temp_path = target_path.with_suffix(".tmp.wav")
    subprocess.run(
        [
            _ffmpeg_bin(),
            "-y",
            "-i",
            str(video_path_obj),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sampling_rate),
            "-f",
            "wav",
            str(temp_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    os.replace(temp_path, target_path)
    return str(target_path)


def current_state_video_audio_path(
    video_path: str | Path,
    *,
    cache_dir: str | Path = DEFAULT_AUDIO_CACHE_DIR,
    sampling_rate: int = DEFAULT_AUDIO_SAMPLING_RATE,
    silent_max_volume_db: float = DEFAULT_SILENT_MAX_VOLUME_DB,
) -> str | None:
    video_path_obj = Path(video_path).expanduser().resolve()
    cache_root = Path(cache_dir).expanduser().resolve()
    return _current_state_video_audio_path_cached(
        str(video_path_obj),
        cache_dir_text=str(cache_root),
        sampling_rate=sampling_rate,
        silent_max_volume_db=silent_max_volume_db,
    )

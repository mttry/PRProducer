#!/usr/bin/env python3
"""Recoverable two-stage semantic annotation for FilmEditing cases.

The module intentionally uses the Python standard library. ffmpeg/ffprobe are
optional runtime dependencies for real media sampling. tiktoken is optional and
token counts remain unknown when it is unavailable.
"""

from __future__ import annotations

from prp_config import CREATIVEPR_ROOT
import argparse
import base64
import copy
import collections
import contextlib
import dataclasses
import datetime as dt
import fcntl
import hashlib
import json
import math
import mimetypes
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


TRAIN_IDS = Path(
    "data/creativepr_splits/"
    "train.case_ids.txt"
)
VALIDATION_IDS = Path(
    "data/creativepr_splits/"
    "validation.case_ids.txt"
)
SELECTION_SUMMARY = Path(
    "data/creativepr_splits/"
    "case_selection_summary.json"
)
DATA_ROOT = CREATIVEPR_ROOT
DEFAULT_RUN_ROOT = Path(
    "outputs/semantic_case_annotation_runs/"
    "seed_20260809"
)
DEFAULT_SEED = 20260809
DEFAULT_MODEL = "gpt-5.6-sol"
SCHEMA_VERSION = "semantic-case-annotation-v1"

VISUAL_IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif",
    ".psd", ".exr", ".dpx",
}
VIDEO_EXTS = {
    ".mp4", ".mov", ".mxf", ".avi", ".mkv", ".webm", ".m4v", ".mts",
    ".m2ts", ".wmv",
}
AUDIO_EXTS = {
    ".wav", ".mp3", ".aac", ".m4a", ".flac", ".ogg", ".aif", ".aiff",
    ".wma",
}
MEDIA_EXTS = VISUAL_IMAGE_EXTS | VIDEO_EXTS | AUDIO_EXTS
RENDER_RE = re.compile(r"sequence-([^.]+)\.base\.raw\.mp4$", re.I)


class PipelineError(RuntimeError):
    """A recoverable pipeline error with a stable stage."""

    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage


@dataclasses.dataclass(frozen=True)
class Config:
    train_ids: Path = TRAIN_IDS
    validation_ids: Path = VALIDATION_IDS
    selection_summary: Path = SELECTION_SUMMARY
    data_root: Path = DATA_ROOT
    run_root: Path = DEFAULT_RUN_ROOT
    seed: int = DEFAULT_SEED
    train_sample_size: int = 100
    expected_train_count: int = 4693
    expected_validation_count: int = 60
    model: str = DEFAULT_MODEL
    reasoning_effort: str = "high"
    backend: str = "none"
    max_retries: int = 3
    ffmpeg_timeout: int = 180
    model_timeout: int = 900


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        tmp_path.unlink(missing_ok=True)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode())


def read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError("input", f"cannot read JSON {path}: {exc}") from exc


def read_ids(path: Path) -> list[str]:
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise PipelineError("audit", f"cannot read ID file {path}: {exc}") from exc
    ids: list[str] = []
    for line_no, raw in enumerate(lines, 1):
        value = raw.strip()
        if not value or value.startswith("#"):
            continue
        if not re.fullmatch(r"[A-Za-z0-9._-]+", value):
            raise PipelineError("audit", f"invalid ID at {path}:{line_no}: {value!r}")
        ids.append(value)
    duplicates = sorted({value for value in ids if ids.count(value) > 1})
    if duplicates:
        raise PipelineError("audit", f"duplicate IDs in {path}: {duplicates[:10]}")
    return ids


@contextlib.contextmanager
def file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def append_jsonl_locked(path: Path, value: Mapping[str, Any]) -> None:
    with file_lock(path.with_suffix(path.suffix + ".lock")):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(canonical_json(value) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def run_command(argv: Sequence[str], timeout: int) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(argv), check=True, capture_output=True, text=True, timeout=timeout
        )
    except FileNotFoundError as exc:
        raise PipelineError("media", f"required executable not found: {argv[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise PipelineError("media", f"command timed out after {timeout}s: {argv[0]}") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()[-2000:]
        raise PipelineError("media", f"command failed ({exc.returncode}): {detail}") from exc


def json_walk(value: Any, path: tuple[Any, ...] = ()) -> Iterator[tuple[tuple[Any, ...], Any]]:
    yield path, value
    if isinstance(value, dict):
        for key, child in value.items():
            yield from json_walk(child, path + (key,))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from json_walk(child, path + (index,))


def first_value(obj: Mapping[str, Any], keys: Sequence[str]) -> Any:
    lowered = {str(key).lower(): value for key, value in obj.items()}
    for key in keys:
        if key.lower() in lowered:
            return lowered[key.lower()]
    return None


def scalar_seconds(value: Any) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return round(float(value), 6)
    if isinstance(value, dict):
        seconds = first_value(value, ("seconds", "second", "time_seconds"))
        if isinstance(seconds, (int, float)) and math.isfinite(float(seconds)):
            return round(float(seconds), 6)
    return None


def case_directory(data_root: Path, case_id: str) -> tuple[Path | None, list[str]]:
    exact = data_root / f"{case_id}_training_dataset"
    if exact.is_dir():
        return exact, []
    candidates = sorted(path for path in data_root.glob(f"{case_id}*") if path.is_dir())
    if len(candidates) == 1:
        return candidates[0], ["nonstandard_case_directory_name"]
    if not candidates:
        return None, ["case_directory_missing"]
    return None, ["ambiguous_case_directories:" + ",".join(str(p) for p in candidates)]


def validate_id_populations(config: Config) -> tuple[list[str], list[str], dict[str, Any]]:
    train = read_ids(config.train_ids)
    validation = read_ids(config.validation_ids)
    problems: list[str] = []
    if len(train) != config.expected_train_count:
        problems.append(f"train_count={len(train)} expected={config.expected_train_count}")
    if len(validation) != config.expected_validation_count:
        problems.append(
            f"validation_count={len(validation)} expected={config.expected_validation_count}"
        )
    overlap = sorted(set(train) & set(validation))
    if overlap:
        problems.append(f"train_validation_overlap={overlap[:20]}")
    if not config.selection_summary.is_file():
        problems.append(f"selection_summary_missing={config.selection_summary}")
    report = {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now(),
        "train_ids_path": str(config.train_ids),
        "validation_ids_path": str(config.validation_ids),
        "selection_summary_path": str(config.selection_summary),
        "train_count": len(train),
        "validation_count": len(validation),
        "overlap_count": len(overlap),
        "problems": problems,
    }
    if problems:
        raise PipelineError("audit", "; ".join(problems))
    return train, validation, report


def fixed_train_sample(train_ids: Sequence[str], seed: int, size: int) -> list[str]:
    population = sorted(set(train_ids))
    if len(population) < size:
        raise PipelineError("prepare", f"cannot sample {size} from {len(population)} IDs")
    return sorted(random.Random(seed).sample(population, size))


def json_fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def choose_project_json(case_dir: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Choose a stable final-project JSON, recording all scored candidates."""
    preferred = [
        case_dir / "pipeline" / "_preflight_export.json",
        case_dir / "pipeline" / "reverse" / "_preflight_export.json",
    ]
    candidates: list[Path] = [path for path in preferred if path.is_file()]
    if not candidates:
        for path in case_dir.rglob("*.json"):
            lowered = path.name.lower()
            if any(part in path.parts for part in ("annotation_trial", "annotation_trial_with_asset_captions")):
                continue
            if any(term in lowered for term in ("preflight", "project", "forward_steps")):
                candidates.append(path)
    candidates = list(dict.fromkeys(candidates))
    scored: list[tuple[int, int, Path, dict[str, Any]]] = []
    for path in candidates:
        try:
            size = path.stat().st_size
            if size <= 2:
                continue
            with path.open("r", encoding="utf-8") as handle:
                prefix = handle.read(min(size, 2_000_000))
            score = 0
            name = path.name.lower()
            if name == "_preflight_export.json":
                score += 100
            if "preflight" in name:
                score += 40
            for marker, weight in (
                ('"tracks"', 12), ('"clips"', 12), ('"sequences"', 10),
                ('"components"', 5), ('"project_items"', 5),
            ):
                if marker in prefix:
                    score += weight
            if "forward_steps" in name:
                score -= 30
            detail = {"path": str(path), "size_bytes": size, "score": score}
            scored.append((score, size, path, detail))
        except OSError:
            continue
    if not scored:
        raise PipelineError("discovery", f"no project JSON candidate in {case_dir}")
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return scored[0][2], [item[3] for item in scored]


def choose_semantic_project(
    case_dir: Path, fallback_project: Any, fallback_path: Path
) -> tuple[Any, dict[str, Any]]:
    """Use the most complete training-clean state for stable training aliases."""
    best: tuple[tuple[int, int, int], Mapping[str, Any], Path, int] | None = None
    for path in sorted(case_dir.rglob("*.training_clean.forward_steps.json")):
        try:
            payload = read_json(path)
        except PipelineError:
            continue
        steps = payload.get("steps") if isinstance(payload, dict) else None
        if not isinstance(steps, list):
            continue
        for step_index, step in enumerate(steps):
            metadata = (
                step.get("currentProjectStateMetadata")
                if isinstance(step, dict) else None
            )
            if not isinstance(metadata, dict):
                continue
            sequences = metadata.get("sequences")
            if not isinstance(sequences, list):
                continue
            clip_count = 0
            for sequence in sequences:
                if not isinstance(sequence, dict):
                    continue
                for key in ("videoTracks", "audioTracks", "tracks"):
                    tracks = sequence.get(key)
                    if not isinstance(tracks, list):
                        continue
                    clip_count += sum(
                        len(track.get("clips", []))
                        for track in tracks
                        if isinstance(track, dict) and isinstance(track.get("clips"), list)
                    )
            score = (len(sequences), clip_count, step_index)
            if best is None or score > best[0]:
                best = (score, metadata, path, step_index)
    if best is None:
        return fallback_project, {
            "kind": "preflight_fallback",
            "path": str(fallback_path),
            "sha256": sha256_file(fallback_path),
        }
    score, metadata, path, step_index = best
    return metadata, {
        "kind": "training_clean_final_state",
        "path": str(path),
        "sha256": sha256_file(path),
        "step_index": step_index,
        "sequence_count": score[0],
        "clip_count": score[1],
    }


def normalize_alias(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.startswith("sequence:"):
        return text
    if re.fullmatch(r"[0-9a-fA-F]{6,}", text):
        return f"sequence:{text.lower()}"
    return text


def sequence_identity(obj: Mapping[str, Any]) -> tuple[str | None, str | None]:
    project_item = first_value(obj, ("project_item", "projectItem"))
    project_item_alias = (
        first_value(project_item, ("node_id", "nodeId"))
        if isinstance(project_item, dict) else None
    )
    alias = first_value(obj, ("alias", "sequenceAlias", "sequence_alias"))
    if alias is None:
        alias = project_item_alias
    if alias is None:
        alias = first_value(obj, ("node_id", "nodeId", "sequenceId", "sequence_id", "id"))
    name = first_value(obj, ("sequenceName", "sequence_name", "display_name", "name"))
    return normalize_alias(alias), str(name) if name is not None else None


def export_bin_sequence_ids(project: Any) -> dict[str, str | None]:
    result: dict[str, str | None] = {}

    def descendants(value: Any) -> Iterator[Mapping[str, Any]]:
        for _, child in json_walk(value):
            if isinstance(child, dict):
                yield child

    for _, value in json_walk(project):
        if not isinstance(value, dict):
            continue
        name = first_value(value, ("name", "display_name", "bin_name"))
        if not isinstance(name, str) or "export" not in name.lower():
            continue
        for child in descendants(value):
            is_sequence = first_value(child, ("is_sequence", "isSequence"))
            kind = str(first_value(child, ("kind", "type", "item_type")) or "").lower()
            if is_sequence is True or kind == "sequence":
                alias, sequence_name = sequence_identity(child)
                if alias:
                    result[alias] = sequence_name
    return result


def manifest_full_exports(case_dir: Path) -> dict[str, dict[str, Any]]:
    manifests = sorted(case_dir.rglob("*manifest*.json"))
    result: dict[str, dict[str, Any]] = {}
    for path in manifests:
        try:
            data = read_json(path)
        except PipelineError:
            continue
        for _, value in json_walk(data):
            if not isinstance(value, dict):
                continue
            action = str(first_value(value, ("action", "command", "operation", "tool")) or "")
            export_full = first_value(value, ("exportFull", "export_full", "fullExport"))
            success = first_value(value, ("result", "success", "ok"))
            if "export_sequence" not in action.lower() and export_full is not True:
                continue
            if export_full is False or success is False:
                continue
            alias = normalize_alias(
                first_value(value, ("sequenceAlias", "sequence_alias", "sequenceId", "sequence_id"))
            )
            if not alias:
                continue
            result[alias] = {
                "sequence_name": first_value(value, ("sequenceName", "sequence_name", "name")),
                "manifest": str(path),
                "evidence": "successful_full_export",
            }
    return result


def summary_top_sequence(case_dir: Path) -> tuple[str | None, str | None, str | None]:
    summary_path = case_dir / "build_summary.json"
    if not summary_path.is_file():
        return None, None, None
    data = read_json(summary_path)
    if not isinstance(data, dict):
        return None, None, None
    alias = normalize_alias(
        first_value(data, ("topLevelSequenceAlias", "top_level_sequence_alias"))
    )
    name = first_value(data, ("topLevelSequenceName", "top_level_sequence_name"))
    source = first_value(
        data,
        ("finalRenderedVideoDurationSource", "final_rendered_video_duration_source"),
    )
    return alias, str(name) if name else None, str(source) if source else None


def discover_final_renders(case_dir: Path, project: Any) -> tuple[list[dict[str, Any]], list[str]]:
    render_dirs = [case_dir / "pipeline" / "reverse" / "renders"]
    render_files: list[Path] = []
    for render_dir in render_dirs:
        if render_dir.is_dir():
            render_files.extend(sorted(render_dir.glob("sequence-*.base.raw.mp4")))
    if not render_files:
        render_files = sorted(case_dir.rglob("sequence-*.base.raw.mp4"))
    by_alias: dict[str, Path] = {}
    for path in render_files:
        match = RENDER_RE.search(path.name)
        if match:
            by_alias[f"sequence:{match.group(1).lower()}"] = path

    export_bin = export_bin_sequence_ids(project)
    manifest = manifest_full_exports(case_dir)
    summary_alias, summary_name, summary_source = summary_top_sequence(case_dir)
    selected: dict[str, dict[str, Any]] = {}

    for alias, name in export_bin.items():
        if alias in by_alias:
            selected[alias] = {
                "sequence_alias": alias,
                "sequence_name": name,
                "path": str(by_alias[alias]),
                "evidence": ["project_export_bin"],
            }
    for alias, item in manifest.items():
        if alias in by_alias and alias in export_bin:
            record = selected.setdefault(
                alias,
                {
                    "sequence_alias": alias,
                    "sequence_name": item.get("sequence_name"),
                    "path": str(by_alias[alias]),
                    "evidence": [],
                },
            )
            record["evidence"].append("manifest_successful_full_export")
    if summary_alias and summary_alias in by_alias:
        record = selected.setdefault(
            summary_alias,
            {
                "sequence_alias": summary_alias,
                "sequence_name": summary_name,
                "path": str(by_alias[summary_alias]),
                "evidence": [],
            },
        )
        record["evidence"].append("build_summary_top_level")
        if not record.get("sequence_name"):
            record["sequence_name"] = summary_name

    warnings: list[str] = []
    if not by_alias:
        warnings.append("no_final_render_available")
        return [], warnings
    if not selected and len(by_alias) == 1:
        alias, path = next(iter(by_alias.items()))
        selected[alias] = {
            "sequence_alias": alias,
            "sequence_name": None,
            "path": str(path),
            "evidence": ["single_render_fallback"],
        }
        warnings.append("final_render_selected_by_single_file_fallback")
    if not selected:
        raise PipelineError(
            "discovery",
            f"cannot confidently identify final render among {len(by_alias)} base renders",
        )
    if not export_bin and len(by_alias) > 1 and summary_alias:
        warnings.append(
            "multiple_base_renders_but_only_build_summary_top_level_is_final_evidence"
        )
    for record in selected.values():
        record["sha256"] = sha256_file(Path(record["path"]))
    return sorted(selected.values(), key=lambda item: item["sequence_alias"]), warnings


DROP_KEYS = {
    "gttoolcalls", "gt_tool_calls", "toolcalls", "tool_calls", "history",
    "forwardsteps", "forward_steps", "reversesteps", "reverse_steps",
    "currentrendervideo", "current_render_video", "renderpath", "render_path",
    "filepath", "file_path", "absolutepath", "absolute_path", "cachepath",
    "cache_path", "guid", "uuid", "hash", "sha256", "checksum", "ticks",
    "tick", "styleruns", "style_runs", "parametercontroltype",
    "parameter_control_type", "duration", "durationseconds",
}
KEEP_DEFAULT_KEYS = {
    "name", "display_name", "node_id", "id", "alias", "sequencealias", "sequence_alias",
    "sequenceid", "sequence_id", "sequencename", "sequence_name", "is_sequence",
    "tracks", "track", "tracktype", "track_type", "trackindex", "track_index",
    "clips", "clip", "start", "end", "starttimeseconds", "endtimeseconds",
    "sourceinseconds", "sourceoutseconds", "in", "out", "seconds", "media_type",
    "mediatype", "project_item", "projectitem", "nested_sequence", "components",
    "effects", "effect", "properties", "property", "value", "keyframes",
    "times", "values", "interpolation", "text", "style", "fontname", "fontsize",
    "fillcolor", "fillvisible", "strokecolor", "strokewidth", "strokevisible",
    "tracking", "leading", "alignment", "blendmode", "blend_mode", "opacity",
    "motion", "position", "scale", "rotation", "anchorpoint", "anchor_point",
    "mask", "matte", "enabled", "label",
    "framesize", "frame_size", "framerect", "frame_rect", "resolution",
    "width", "height", "framewidth", "frame_width", "frameheight", "frame_height",
}


def constant_or_column(values: Sequence[Any]) -> Any:
    if values and all(value == values[0] for value in values[1:]):
        return {"constant": values[0]}
    return list(values)


def compact_keyframes(keyframes: Sequence[Any]) -> dict[str, Any]:
    rows = [item for item in keyframes if isinstance(item, dict)]
    result: dict[str, Any] = {
        "times": [
            scalar_seconds(first_value(item, ("time", "seconds", "timeSeconds")))
            for item in rows
        ],
        "values": [semantic_prune(item.get("value"), depth=1) for item in rows],
    }
    curve_keys: set[str] = set()
    for item in rows:
        curve = item.get("curve")
        if isinstance(curve, dict):
            curve_keys.update(str(key) for key in curve)
    if curve_keys:
        curves: dict[str, Any] = {}
        for key in sorted(curve_keys):
            values = [
                semantic_prune(item.get("curve", {}).get(key), depth=1)
                if isinstance(item.get("curve"), dict) else None
                for item in rows
            ]
            curves[key] = constant_or_column(values)
        result["curves"] = curves
    return result


def compact_properties(properties: Sequence[Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for ordinal, item in enumerate(properties):
        if not isinstance(item, dict):
            continue
        name = first_value(item, ("display_name", "displayName", "name", "match_name"))
        base_key = str(name) if name is not None else f"property_{ordinal}"
        key = base_key
        if key in result:
            index = first_value(item, ("index", "id"))
            key = f"{base_key}#{index if index is not None else ordinal}"
        entry: Any = semantic_prune(item.get("value"), depth=1)
        keyframes = first_value(item, ("keyframes", "key_frames"))
        if isinstance(keyframes, list) and keyframes:
            entry = {"value": entry, "keyframes": compact_keyframes(keyframes)}
        result[key] = entry
    return result


def compact_components(components: Sequence[Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in components:
        if not isinstance(item, dict):
            continue
        component: dict[str, Any] = {}
        name = first_value(item, ("display_name", "displayName", "name"))
        match_name = first_value(item, ("match_name", "matchName"))
        if name is not None:
            component["name"] = str(name)
        if match_name is not None:
            component["match_name"] = str(match_name)
        properties = first_value(item, ("properties", "params", "parameters"))
        if isinstance(properties, list):
            component["properties"] = compact_properties(properties)
        elif isinstance(properties, dict):
            # Semantic views may be projected more than once while request
            # packets are assembled. Preserve the already compact property map.
            component["properties"] = semantic_prune(properties, depth=1)
        result.append(component)
    return result


def semantic_prune(value: Any, *, depth: int = 0) -> Any:
    """Remove management/training data while preserving editing semantics."""
    if depth > 80:
        raise PipelineError("projection", "project JSON nesting exceeds 80 levels")
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    if isinstance(value, list):
        return [semantic_prune(item, depth=depth + 1) for item in value]
    if not isinstance(value, dict):
        return str(value)
    result: dict[str, Any] = {}
    for key, child in value.items():
        normalized = str(key).replace("-", "_").lower()
        if normalized in DROP_KEYS:
            continue
        if any(term in normalized for term in ("binary", "base64", "thumbnail", "waveform")):
            continue
        if isinstance(child, str) and len(child) > 20_000:
            continue
        if normalized == "components" and isinstance(child, list):
            projected = compact_components(child)
        elif normalized == "properties" and isinstance(child, list):
            projected = compact_properties(child)
        elif normalized in {"keyframes", "key_frames"} and isinstance(child, list):
            projected = compact_keyframes(child)
        else:
            projected = semantic_prune(child, depth=depth + 1)
        if projected in (None, [], {}):
            continue
        # Unknown containers are retained only when they contain known semantic
        # descendants. This allows schema variants without retaining metadata.
        if normalized not in KEEP_DEFAULT_KEYS and isinstance(projected, dict):
            if not any(
                str(grandchild).replace("-", "_").lower() in KEEP_DEFAULT_KEYS
                for grandchild in projected
            ):
                nested_text = canonical_json(projected).lower()
                if not any(f'"{known}"' in nested_text for known in KEEP_DEFAULT_KEYS):
                    continue
        result[str(key)] = projected
    return result


def looks_like_sequence(obj: Mapping[str, Any]) -> bool:
    if first_value(obj, ("is_sequence", "isSequence")) is True:
        return True
    if first_value(
        obj, ("tracks", "videoTracks", "audioTracks", "video_tracks", "audio_tracks")
    ) is not None:
        alias, _ = sequence_identity(obj)
        return alias is not None
    return False


def extract_sequences(project: Any) -> list[dict[str, Any]]:
    sequences: dict[str, dict[str, Any]] = {}
    for _, value in json_walk(project):
        if not isinstance(value, dict) or not looks_like_sequence(value):
            continue
        alias, name = sequence_identity(value)
        if not alias:
            continue
        candidate = semantic_prune(value)
        if not isinstance(candidate, dict):
            continue
        current = sequences.get(alias)
        if current is None or len(canonical_json(candidate)) > len(canonical_json(current["view"])):
            sequences[alias] = {
                "sequence_alias": alias,
                "sequence_name": name,
                "view": candidate,
            }
    if not sequences:
        raise PipelineError("projection", "no sequence structures found in project JSON")
    return sorted(sequences.values(), key=lambda item: item["sequence_alias"])


def clip_objects(sequence_view: Any) -> list[Mapping[str, Any]]:
    clips: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for path, value in json_walk(sequence_view):
        if not isinstance(value, dict):
            continue
        if len(path) < 2 or str(path[-2]).replace("-", "_").lower() not in {
            "clips", "clip_items", "clipitems",
        }:
            continue
        start = first_value(
            value, ("start", "startTime", "start_time", "startTimeSeconds")
        )
        end = first_value(value, ("end", "endTime", "end_time", "endTimeSeconds"))
        project_item = first_value(
            value, ("project_item", "projectItem", "projectItemAlias", "asset")
        )
        alias = first_value(value, ("alias", "clip_id", "clipId", "node_id", "id"))
        if start is None and end is None and project_item is None and alias is None:
            continue
        fingerprint = json_fingerprint(semantic_prune(value))
        if fingerprint not in seen:
            clips.append(value)
            seen.add(fingerprint)
    return clips


def clip_directory(sequence: Mapping[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for index, clip in enumerate(clip_objects(sequence.get("view"))):
        clip_id = first_value(clip, ("alias", "clip_id", "clipId", "node_id", "id"))
        name = first_value(clip, ("name", "display_name"))
        project_item = first_value(clip, ("project_item", "projectItem", "asset"))
        if isinstance(project_item, dict):
            asset_name = first_value(project_item, ("name", "display_name"))
            project_item_id = first_value(
                project_item, ("node_id", "nodeId", "project_item_id", "id")
            )
            nested = normalize_alias(
                first_value(project_item, ("sequenceAlias", "sequence_id", "node_id"))
            ) if first_value(project_item, ("is_sequence", "isSequence")) else None
        else:
            source_type = str(first_value(clip, ("sourceType", "source_type")) or "").lower()
            project_item_alias = first_value(
                clip, ("projectItemAlias", "project_item_alias")
            )
            project_item_id = project_item_alias
            asset_name = name if source_type == "project_item" else None
            nested = None
            if source_type == "sequence" and project_item_alias is not None:
                nested = normalize_alias(
                    str(project_item_alias).replace("project-item:", "sequence:", 1)
                )
        result.append(
            {
                "clip_id": str(clip_id) if clip_id is not None else f"clip:{index}",
                "name": str(name) if name is not None else None,
                "asset_name": str(asset_name) if asset_name is not None else None,
                "asset_id": normalize_project_item_id(project_item_id),
                "nested_sequence_alias": nested,
                "start_seconds": scalar_seconds(
                    first_value(clip, ("start", "startTime", "startTimeSeconds"))
                ),
                "end_seconds": scalar_seconds(
                    first_value(clip, ("end", "endTime", "endTimeSeconds"))
                ),
            }
        )
    return result


def normalize_project_item_id(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value)
    for prefix in ("project-item:", "project_item:"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):]
            break
    return normalized or None


TRACK_CONTAINERS = (
    "videoTracks", "audioTracks", "tracks", "video_tracks", "audio_tracks",
)


def track_clip_inventory(sequence_view: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Enumerate direct timeline clips without treating transitions as clips."""
    records: list[dict[str, Any]] = []
    for container in TRACK_CONTAINERS:
        tracks = sequence_view.get(container)
        if not isinstance(tracks, list):
            continue
        container_lower = container.lower()
        for track_ordinal, track in enumerate(tracks):
            if not isinstance(track, dict):
                continue
            track_index = first_value(track, ("index", "trackIndex", "track_index"))
            if not isinstance(track_index, int):
                track_index = track_ordinal
            clips = track.get("clips")
            if not isinstance(clips, list):
                continue
            for clip_ordinal, clip in enumerate(clips):
                if not isinstance(clip, dict):
                    continue
                explicit_type = str(
                    first_value(clip, ("trackType", "track_type", "media_type", "mediaType"))
                    or ""
                ).lower()
                if "audio" in container_lower or "audio" in explicit_type:
                    track_type = "audio"
                elif "video" in container_lower or "video" in explicit_type:
                    track_type = "video"
                else:
                    track_type = explicit_type or "unknown"
                project_item_alias = first_value(
                    clip, ("projectItemAlias", "project_item_alias")
                )
                project_item = first_value(clip, ("project_item", "projectItem"))
                if project_item_alias is None and isinstance(project_item, dict):
                    project_item_alias = first_value(
                        project_item, ("node_id", "nodeId", "id")
                    )
                source_id = str(project_item_alias or "")
                for prefix in ("project-item:", "sequence:"):
                    if source_id.startswith(prefix):
                        source_id = source_id[len(prefix):]
                start = scalar_seconds(
                    first_value(clip, ("startTimeSeconds", "start", "startTime"))
                )
                end = scalar_seconds(
                    first_value(clip, ("endTimeSeconds", "end", "endTime"))
                )
                source_in = scalar_seconds(
                    first_value(clip, ("sourceInSeconds", "in_point", "inPoint"))
                )
                source_out = scalar_seconds(
                    first_value(clip, ("sourceOutSeconds", "out_point", "outPoint"))
                )
                signature_value = {
                    "track_type": track_type,
                    "track_index": track_index,
                    "name": str(first_value(clip, ("name", "display_name")) or ""),
                    "source_id": source_id,
                    "start": start,
                    "end": end,
                    "disabled": bool(first_value(clip, ("disabled",)) or False),
                }
                records.append(
                    {
                        **signature_value,
                        "signature": canonical_json(signature_value),
                        "container": container,
                        "clip_ordinal": clip_ordinal,
                        "source_alias": first_value(
                            clip, ("alias", "clip_id", "clipId", "node_id", "id")
                        ),
                        "clip": clip,
                    }
                )
    return records


def nested_sequence_alias_for_clip(clip: Mapping[str, Any]) -> str | None:
    project_item = first_value(clip, ("project_item", "projectItem"))
    if isinstance(project_item, Mapping):
        if not first_value(project_item, ("is_sequence", "isSequence")):
            return None
        node_id = first_value(
            project_item, ("sequenceAlias", "sequence_id", "node_id", "nodeId", "id")
        )
        return normalize_alias(node_id) if node_id is not None else None
    source_type = str(first_value(clip, ("sourceType", "source_type")) or "").lower()
    project_item_alias = first_value(
        clip, ("projectItemAlias", "project_item_alias")
    )
    if source_type == "sequence" and project_item_alias is not None:
        return normalize_alias(
            str(project_item_alias).replace("project-item:", "sequence:", 1)
        )
    return None


def _linked_av_key(record: Mapping[str, Any]) -> tuple[Any, ...] | None:
    source_id = str(record.get("source_id") or "")
    if not source_id:
        return None
    return (
        source_id,
        record.get("start"),
        record.get("end"),
        record.get("source_in"),
        record.get("source_out"),
        record.get("disabled"),
    )


def _remove_track_clip_objects(view: Mapping[str, Any], removed: set[int]) -> None:
    for container in TRACK_CONTAINERS:
        tracks = view.get(container)
        if not isinstance(tracks, list):
            continue
        for track in tracks:
            if not isinstance(track, dict) or not isinstance(track.get("clips"), list):
                continue
            track["clips"] = [
                clip for clip in track["clips"] if id(clip) not in removed
            ]


def logical_stage2_sequences(
    sequences: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collapse physical linked A/V placements into one Stage2 annotation unit."""
    logical = copy.deepcopy(list(sequences))
    by_alias = {str(item["sequence_alias"]): item for item in logical}
    linked_pairs: list[dict[str, Any]] = []
    silent_nested_audio: list[dict[str, Any]] = []

    for sequence in logical:
        view = sequence.get("view")
        if not isinstance(view, dict):
            continue
        records = track_clip_inventory(view)
        video_by_key: dict[tuple[Any, ...], list[dict[str, Any]]] = collections.defaultdict(list)
        audio_by_key: dict[tuple[Any, ...], list[dict[str, Any]]] = collections.defaultdict(list)
        for record in records:
            key = _linked_av_key(record)
            if key is None:
                continue
            if record["track_type"] == "video":
                video_by_key[key].append(record)
            elif record["track_type"] == "audio":
                audio_by_key[key].append(record)
        removed: set[int] = set()
        for key in sorted(set(video_by_key) & set(audio_by_key), key=str):
            videos = video_by_key[key]
            audios = audio_by_key[key]
            for video, audio in zip(videos, audios):
                video_clip = video["clip"]
                audio_clip = audio["clip"]
                video_clip["_linkedAudio"] = {
                    "trackIndex": int(audio["track_index"]),
                    "clipAlias": first_value(
                        audio_clip, ("alias", "clip_id", "clipId", "node_id", "id")
                    ),
                }
                removed.add(id(audio_clip))
                linked_pairs.append(
                    {
                        "sequence_alias": sequence["sequence_alias"],
                        "video_clip_alias": first_value(
                            video_clip, ("alias", "clip_id", "clipId", "node_id", "id")
                        ),
                        "audio_clip_alias": video_clip["_linkedAudio"]["clipAlias"],
                        "video_track_index": video["track_index"],
                        "audio_track_index": audio["track_index"],
                        "source_id": video["source_id"],
                    }
                )
        _remove_track_clip_objects(view, removed)

    audio_cache: dict[str, bool] = {}

    def has_independent_audio(alias: str, visiting: set[str] | None = None) -> bool:
        if alias in audio_cache:
            return audio_cache[alias]
        visiting = set(visiting or ())
        if alias in visiting:
            return True
        visiting.add(alias)
        sequence = by_alias.get(alias)
        if sequence is None or not isinstance(sequence.get("view"), Mapping):
            audio_cache[alias] = True
            return True
        for record in track_clip_inventory(sequence["view"]):
            clip = record["clip"]
            nested = nested_sequence_alias_for_clip(clip)
            if record["track_type"] == "audio":
                if nested is None or has_independent_audio(nested, visiting):
                    audio_cache[alias] = True
                    return True
            linked = clip.get("_linkedAudio")
            if record["track_type"] == "video" and isinstance(linked, Mapping):
                if nested is None or has_independent_audio(nested, visiting):
                    audio_cache[alias] = True
                    return True
        audio_cache[alias] = False
        return False

    for sequence in logical:
        view = sequence.get("view")
        if not isinstance(view, dict):
            continue
        removed: set[int] = set()
        for record in track_clip_inventory(view):
            if record["track_type"] != "audio":
                continue
            nested = nested_sequence_alias_for_clip(record["clip"])
            if nested is None or has_independent_audio(nested):
                continue
            removed.add(id(record["clip"]))
            silent_nested_audio.append(
                {
                    "sequence_alias": sequence["sequence_alias"],
                    "audio_clip_alias": first_value(
                        record["clip"],
                        ("alias", "clip_id", "clipId", "node_id", "id"),
                    ),
                    "track_index": record["track_index"],
                    "nested_sequence_alias": nested,
                }
            )
        _remove_track_clip_objects(view, removed)

    return logical, {
        "linked_av_pair_count": len(linked_pairs),
        "silent_nested_audio_count": len(silent_nested_audio),
        "linked_av_pairs": linked_pairs,
        "silent_nested_audio": silent_nested_audio,
    }


def normalized_sequence_name(sequence: Mapping[str, Any]) -> str:
    return " ".join(str(sequence.get("sequence_name") or "").lower().split())


def pair_source_semantic_sequences(
    source_sequences: Sequence[Mapping[str, Any]],
    semantic_sequences: Sequence[Mapping[str, Any]],
) -> tuple[
    list[tuple[Mapping[str, Any], Mapping[str, Any], str]],
    list[Mapping[str, Any]],
    list[Mapping[str, Any]],
]:
    """Pair sequence views while tolerating reconstruction alias drift."""
    source_remaining = {
        str(item["sequence_alias"]): item for item in source_sequences
    }
    semantic_remaining = {
        str(item["sequence_alias"]): item for item in semantic_sequences
    }
    pairs: list[tuple[Mapping[str, Any], Mapping[str, Any], str]] = []

    source_names: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    semantic_names: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for item in source_remaining.values():
        source_names[normalized_sequence_name(item)].append(item)
    for item in semantic_remaining.values():
        semantic_names[normalized_sequence_name(item)].append(item)
    for name in sorted(set(source_names) & set(semantic_names)):
        if not name or len(source_names[name]) != 1 or len(semantic_names[name]) != 1:
            continue
        source = source_names[name][0]
        semantic = semantic_names[name][0]
        pairs.append((source, semantic, "unique_name"))
        source_remaining.pop(str(source["sequence_alias"]), None)
        semantic_remaining.pop(str(semantic["sequence_alias"]), None)

    for alias in sorted(set(source_remaining) & set(semantic_remaining)):
        pairs.append(
            (source_remaining.pop(alias), semantic_remaining.pop(alias), "alias")
        )
    return pairs, list(source_remaining.values()), list(semantic_remaining.values())


def track_clip_timeline_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        record.get("track_type"), record.get("track_index"),
        record.get("start"), record.get("end"), record.get("disabled"),
    )


def track_clip_identity(record: Mapping[str, Any]) -> tuple[str, str] | None:
    """Return the stable clip node ID; timeline position is not clip identity."""
    alias = str(record.get("source_alias") or "")
    if alias.startswith("clip:"):
        alias = alias[len("clip:"):]
    if not alias:
        return None
    return str(record.get("track_type") or ""), alias


def identity_clip_match_allowed(source: Mapping[str, Any], semantic: Mapping[str, Any]) -> bool:
    """Node IDs can be reassigned during clean replay; verify what they name."""
    if source.get("track_type") != semantic.get("track_type"):
        return False
    source_item, semantic_item = source.get("source_id"), semantic.get("source_id")
    if source_item and semantic_item and source_item != semantic_item:
        return False
    if not source_item or not semantic_item:
        if (source.get("name") != semantic.get("name")
                or source.get("track_index") != semantic.get("track_index")):
            return False
    return True


def fallback_clip_match_allowed(
    source: Mapping[str, Any], semantic: Mapping[str, Any], match_kind: str
) -> bool:
    # Reconstructed clips can acquire new node IDs. A complete exact content
    # signature is still usable; a bare timeline slot is not.
    if match_kind == "timeline_slot":
        source_id = source.get("source_id")
        return (bool(source_id) and source_id == semantic.get("source_id")
                and source.get("name") == semantic.get("name"))
    return True


def match_track_clip_records(
    source_records: Sequence[Mapping[str, Any]],
    semantic_records: Sequence[Mapping[str, Any]],
) -> tuple[
    list[Mapping[str, Any]],
    list[Mapping[str, Any]],
    list[dict[str, Any]],
]:
    """Match stable clip IDs before comparing timeline/source attributes."""
    source_unmatched = list(range(len(source_records)))
    semantic_unmatched = list(range(len(semantic_records)))
    matches: list[dict[str, Any]] = []
    source_ids: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    semantic_ids: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    for index, record in enumerate(source_records):
        identity = track_clip_identity(record)
        if identity is not None:
            source_ids[identity].append(index)
    for index, record in enumerate(semantic_records):
        identity = track_clip_identity(record)
        if identity is not None:
            semantic_ids[identity].append(index)
    matched_source: set[int] = set()
    matched_semantic: set[int] = set()
    for identity, source_indices in source_ids.items():
        semantic_indices = semantic_ids.get(identity, [])
        if len(source_indices) != 1 or len(semantic_indices) != 1:
            continue  # Ambiguous IDs must not be paired by a coincident timeline slot.
        source_index, semantic_index = source_indices[0], semantic_indices[0]
        if not identity_clip_match_allowed(
            source_records[source_index], semantic_records[semantic_index]
        ):
            continue
        matched_source.add(source_index)
        matched_semantic.add(semantic_index)
        matches.append({"source_index": source_index,
                        "semantic_index": semantic_index, "match_kind": "identity"})
    source_unmatched = [i for i in source_unmatched if i not in matched_source]
    semantic_unmatched = [i for i in semantic_unmatched if i not in matched_semantic]
    key_specs = (
        ("exact", lambda item: item["signature"]),
        ("timeline_slot", track_clip_timeline_key),
    )
    for match_kind, key_fn in key_specs:
        available: dict[Any, list[int]] = collections.defaultdict(list)
        for semantic_index in semantic_unmatched:
            available[key_fn(semantic_records[semantic_index])].append(semantic_index)
        next_source_unmatched: list[int] = []
        used_semantic: set[int] = set()
        for source_index in source_unmatched:
            candidates = available.get(key_fn(source_records[source_index]), [])
            source_record = source_records[source_index]
            if match_kind == "timeline_slot" and len(candidates) != 1:
                next_source_unmatched.append(source_index)
                continue
            semantic_index = next(
                (index for index in candidates
                 if index not in used_semantic
                 and fallback_clip_match_allowed(
                     source_record, semantic_records[index], match_kind
                 )),
                None,
            )
            if semantic_index is None:
                next_source_unmatched.append(source_index)
                continue
            candidates.remove(semantic_index)
            used_semantic.add(semantic_index)
            matches.append(
                {
                    "source_index": source_index,
                    "semantic_index": semantic_index,
                    "match_kind": match_kind,
                }
            )
        source_unmatched = next_source_unmatched
        semantic_unmatched = [
            index for index in semantic_unmatched if index not in used_semantic
        ]
    return (
        [source_records[index] for index in source_unmatched],
        [semantic_records[index] for index in semantic_unmatched],
        matches,
    )


def recovered_track_clip(
    record: Mapping[str, Any], sequence_alias: str,
    sequence_alias_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    source_alias = str(record.get("source_alias") or "")
    if not source_alias:
        source_alias = hashlib.sha256(str(record["signature"]).encode()).hexdigest()[:16]
    recovered = semantic_prune(copy.deepcopy(record["clip"]))
    if not isinstance(recovered, dict):
        recovered = {}
    project_item = recovered.get("project_item")
    if isinstance(project_item, dict) and project_item.get("is_sequence") is True:
        old = str(project_item.get("node_id") or "")
        mapped = (sequence_alias_map or {}).get("sequence:" + old.removeprefix("sequence:"))
        if mapped:
            project_item["node_id"] = mapped.removeprefix("sequence:")
    track_type = str(record["track_type"])
    recovered.update(
        {
            "alias": f"clip:preflight-{track_type}:{source_alias}",
            "sequenceAlias": sequence_alias,
            "trackType": track_type,
            "trackIndex": int(record["track_index"]),
            "startTimeSeconds": record.get("start"),
            "endTimeSeconds": record.get("end"),
            "sourceInSeconds": record.get("source_in"),
            "sourceOutSeconds": record.get("source_out"),
            "recoveredFrom": "preflight_track_clip",
            "preflightNodeId": source_alias,
        }
    )
    return {key: value for key, value in recovered.items() if value is not None}


def normalized_frame_size(value: Mapping[str, Any]) -> dict[str, Any] | None:
    frame = first_value(
        value,
        ("frameSize", "frame_size", "frameRect", "frame_rect", "resolution"),
    )
    if frame is None and any(
        key in value
        for key in ("width", "frameWidth", "frame_width")
    ):
        frame = value
    if not isinstance(frame, Mapping):
        return None
    width = first_value(frame, ("width", "frameWidth", "frame_width"))
    height = first_value(frame, ("height", "frameHeight", "frame_height"))
    if not isinstance(width, (int, float)) or not isinstance(height, (int, float)):
        return None
    if width <= 0 or height <= 0:
        return None
    return {"width": int(width), "height": int(height)}


def reconcile_source_track_clips(
    semantic_sequences: Sequence[Mapping[str, Any]],
    source_sequences: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Recover source timeline clips omitted by a training-clean reconstruction."""
    reconciled = copy.deepcopy(list(semantic_sequences))
    recovered_records: list[dict[str, Any]] = []
    source_count = sum(
        len(track_clip_inventory(item["view"])) for item in source_sequences
        if isinstance(item.get("view"), dict)
    )
    base_count = sum(
        len(track_clip_inventory(item["view"])) for item in reconciled
        if isinstance(item.get("view"), dict)
    )
    semantic_only: list[dict[str, Any]] = []
    unresolved_source_clips: list[dict[str, Any]] = []
    sequence_pairs, source_only_sequences, semantic_only_sequences = (
        pair_source_semantic_sequences(source_sequences, reconciled)
    )
    if source_count == 0:
        return reconciled, {
            "source_comparable": False,
            "source_sequence_count": len(source_sequences),
            "semantic_sequence_count": len(semantic_sequences),
            "source_track_clip_count": 0,
            "training_clean_track_clip_count": base_count,
            "recovered_track_clip_count": 0,
            "final_semantic_track_clip_count": base_count,
            "recovered_clips": [],
            "source_only_sequences": [],
            "semantic_only_clips": [],
            "unresolved_source_clips": [],
            "sequence_pairing": [],
        }

    pairing_report: list[dict[str, Any]] = []
    sequence_alias_map = {str(source["sequence_alias"]): str(semantic["sequence_alias"])
                          for source, semantic, _ in sequence_pairs}
    for source_sequence, semantic_sequence, pair_kind in sequence_pairs:
        alias = str(semantic_sequence["sequence_alias"])
        semantic_view = semantic_sequence.get("view")
        source_view = source_sequence.get("view")
        if not isinstance(semantic_view, dict) or not isinstance(source_view, dict):
            continue
        semantic_records = track_clip_inventory(semantic_view)
        source_records = track_clip_inventory(source_view)
        source_missing, semantic_extra, matches = match_track_clip_records(
            source_records, semantic_records
        )
        sequence_frame_size = normalized_frame_size(source_view)
        if sequence_frame_size is not None:
            semantic_view["frameSize"] = sequence_frame_size
        for match in matches:
            source_clip = source_records[match["source_index"]]["clip"]
            semantic_clip = semantic_records[match["semantic_index"]]["clip"]
            source_frame_size = normalized_frame_size(source_clip)
            if source_frame_size is not None:
                semantic_clip["sourceFrameSize"] = source_frame_size
        pairing_report.append(
            {
                "source_sequence_alias": source_sequence["sequence_alias"],
                "semantic_sequence_alias": alias,
                "pair_kind": pair_kind,
                "exact_clip_matches": sum(
                    item["match_kind"] == "exact" for item in matches
                ),
                "timeline_slot_matches": sum(
                    item["match_kind"] == "timeline_slot" for item in matches
                ),
            }
        )
        for source_record in source_missing:
            recovered = recovered_track_clip(source_record, alias, sequence_alias_map)
            source_frame_size = normalized_frame_size(source_record["clip"])
            if source_frame_size is not None:
                recovered["sourceFrameSize"] = source_frame_size
            container = (
                "audioTracks" if source_record["track_type"] == "audio" else "videoTracks"
            )
            tracks = semantic_view.setdefault(container, [])
            if not isinstance(tracks, list):
                tracks = []
                semantic_view[container] = tracks
            track = next(
                (
                    item for item in tracks
                    if isinstance(item, dict)
                    and first_value(item, ("index", "trackIndex"))
                    == source_record["track_index"]
                ),
                None,
            )
            if track is None:
                track = {"index": int(source_record["track_index"]), "clips": []}
                tracks.append(track)
            track.setdefault("clips", []).append(recovered)
            recovered_records.append(
                {
                    "sequence_alias": alias,
                    "source_sequence_alias": source_sequence["sequence_alias"],
                    "sequence_name": semantic_sequence.get("sequence_name"),
                    "track_type": source_record["track_type"],
                    "track_index": source_record["track_index"],
                    "source_alias": source_record.get("source_alias"),
                    "recovered_alias": recovered["alias"],
                    "name": source_record.get("name"),
                    "start_seconds": source_record.get("start"),
                    "end_seconds": source_record.get("end"),
                    "disabled": source_record.get("disabled"),
                    "reason": "missing_from_training_clean_track_state",
                }
            )
        semantic_only.extend(
            {"sequence_alias": alias, "signature": item["signature"]}
            for item in semantic_extra
        )
    for sequence in source_only_sequences:
        for item in track_clip_inventory(sequence.get("view", {})):
            unresolved_source_clips.append(
                {
                    "source_sequence_alias": sequence["sequence_alias"],
                    "signature": item["signature"],
                }
            )
    for sequence in semantic_only_sequences:
        semantic_only.extend(
            {
                "sequence_alias": sequence["sequence_alias"],
                "signature": item["signature"],
            }
            for item in track_clip_inventory(sequence.get("view", {}))
        )
    final_count = sum(
        len(track_clip_inventory(item["view"]))
        for item in reconciled if isinstance(item.get("view"), dict)
    )
    return reconciled, {
        "source_comparable": True,
        "source_sequence_count": len(source_sequences),
        "semantic_sequence_count": len(semantic_sequences),
        "source_track_clip_count": source_count,
        "training_clean_track_clip_count": base_count,
        "recovered_track_clip_count": len(recovered_records),
        "final_semantic_track_clip_count": final_count,
        "recovered_clips": recovered_records,
        "source_only_sequences": [
            item["sequence_alias"] for item in source_only_sequences
        ],
        "semantic_only_clips": semantic_only,
        "unresolved_source_clips": unresolved_source_clips,
        "sequence_pairing": pairing_report,
    }


def project_outline(sequences: Sequence[Mapping[str, Any]], final_renders: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "final_render_targets": [
            {
                "sequence_alias": item["sequence_alias"],
                "sequence_name": item.get("sequence_name"),
            }
            for item in final_renders
        ],
        "sequences": [
            {
                "sequence_alias": sequence["sequence_alias"],
                "sequence_name": sequence.get("sequence_name"),
                "clips": clip_directory(sequence),
            }
            for sequence in sequences
        ],
    }


PATH_KEYS = (
    "path", "file_path", "filePath", "media_path", "mediaPath", "source_path",
    "sourcePath", "full_path", "fullPath", "absolute_path", "absolutePath",
)


def referenced_project_items(project: Any) -> tuple[dict[str, dict[str, Any]], set[str], set[str]]:
    """Return project-item facts and the node IDs/names referenced by clips."""
    items: dict[str, dict[str, Any]] = {}
    used_ids: set[str] = set()
    used_names: set[str] = set()
    for path, value in json_walk(project):
        if not isinstance(value, dict):
            continue
        node_id = first_value(value, ("node_id", "nodeId", "project_item_id", "id"))
        name = first_value(value, ("name", "display_name", "filename"))
        source_path = first_value(value, PATH_KEYS)
        is_sequence = first_value(value, ("is_sequence", "isSequence")) is True
        if node_id is not None and (name is not None or source_path is not None):
            key = str(node_id)
            record = items.setdefault(key, {})
            if name is not None:
                record["name"] = str(name)
            if source_path is not None:
                record["source_path"] = str(source_path)
            if is_sequence:
                record["is_sequence"] = True
            if first_value(value, ("generated_type", "synthetic_spec")) is not None:
                record["is_generated"] = True

        path_text = ".".join(str(part).lower() for part in path)
        if "clip" not in path_text:
            continue
        project_item = first_value(value, ("project_item", "projectItem", "asset"))
        if isinstance(project_item, dict):
            ref_id = first_value(
                project_item, ("node_id", "nodeId", "project_item_id", "id")
            )
            ref_name = first_value(project_item, ("name", "display_name", "filename"))
            ref_path = first_value(project_item, PATH_KEYS)
        else:
            ref_id = first_value(value, ("projectItemAlias", "project_item_alias"))
            if ref_id is not None:
                ref_id = str(ref_id).replace("project-item:", "", 1)
            ref_name = first_value(value, ("name", "display_name", "filename"))
            ref_path = first_value(value, PATH_KEYS)
        if ref_id is not None:
            used_ids.add(str(ref_id))
        if ref_name is not None:
            used_names.add(str(ref_name))
        if ref_id is not None:
            record = items.setdefault(str(ref_id), {})
            if ref_name is not None:
                record.setdefault("name", str(ref_name))
            if ref_path is not None:
                record["source_path"] = str(ref_path)
            source_type = str(
                first_value(value, ("sourceType", "source_type")) or ""
            ).lower()
            if source_type == "sequence":
                record["is_sequence"] = True
            elif source_type in {"generated_item", "generated"}:
                record["is_generated"] = True
    return items, used_ids, used_names


def file_name_from_foreign_path(value: str) -> str:
    return re.split(r"[\\/]", value.rstrip("\\/"))[-1]


def _slug(value: str) -> str:
    """Collapse every non-alphanumeric run to a single dash, lowercased."""
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


# Download-tree directory names only equal the case id for motion_array. prmuban
# derives its case id from the pack slug and mangles it on the way: case is folded
# ("2ECM8ZH" -> "prmuban-2ecm8zh-..."), separators are rewritten ("20_Lower_Thirds_128621"
# -> "20-lower-thirds-128621", "Prmuban.com" -> "prmuban-com"), a content hash is
# appended, and long slugs are truncated. Resolving by literal case id therefore
# found nothing, which is why every prmuban case annotated with
# asset_caption_count=0 -- the assets were on disk the whole time.
_CASE_ID_HASH_SUFFIX = re.compile(r"-[0-9a-f]{8,12}$")
_SOURCE_ID_PREFIXES = ("prmuban-", "storyblock-", "storyblocks-")


def download_dir_candidates(download_root: Path, case_id: str) -> list[Path]:
    """Directories under a *_download root that plausibly hold this case's media."""
    direct = download_root / case_id
    if direct.is_dir():
        return [direct]
    if not download_root.is_dir():
        return []

    stem = case_id
    for prefix in _SOURCE_ID_PREFIXES:
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    stem = _CASE_ID_HASH_SUFFIX.sub("", stem)
    wanted = _slug(stem)
    if not wanted:
        return []

    by_slug: dict[str, Path] = {}
    for child in download_root.iterdir():
        if child.is_dir():
            by_slug.setdefault(_slug(child.name), child)
    exact = by_slug.get(wanted)
    if exact is not None:
        return [exact]
    # Long slugs are truncated before the hash is appended, so fall back to a
    # prefix match -- but only when it is unambiguous.
    matches = [path for slug, path in by_slug.items() if slug.startswith(wanted)]
    return matches if len(matches) == 1 else []


def discover_source_roots(case_dir: Path, case_id: str) -> list[Path]:
    roots: list[Path] = [case_dir]
    summary_path = case_dir / "build_summary.json"
    if summary_path.is_file():
        summary = read_json(summary_path)
        for _, value in json_walk(summary):
            if not isinstance(value, str):
                continue
            candidate = Path(value)
            if candidate.is_file() and "extracted" in candidate.parts:
                roots.append(candidate.parent)
            elif candidate.is_dir() and "extracted" in candidate.parts:
                roots.append(candidate)
    sibling_download = case_dir.parent.parent / f"{case_dir.parent.name}_download" / case_id
    if sibling_download.is_dir():
        roots.append(sibling_download)
    else:
        # storyblocks lives under "storyblock_download" (singular), and prmuban's
        # directory name is a mangled slug rather than the case id -- see
        # download_dir_candidates().
        source_name = case_dir.parent.name
        for root_name in (f"{source_name}_download", f"{source_name.rstrip('s')}_download"):
            download_root = case_dir.parent.parent / root_name
            candidates = download_dir_candidates(download_root, case_id)
            if candidates:
                roots.extend(candidates)
                break
    return list(dict.fromkeys(path.resolve() for path in roots if path.is_dir()))


def build_case_media_index(source_roots: Sequence[Path]) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    excluded = {
        "annotation_trial", "annotation_trial_with_asset_captions",
        "semantic_annotation", "annotation_outputs",
    }
    for source_root in source_roots:
        for path in source_root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in MEDIA_EXTS:
                continue
            if any(part in excluded for part in path.parts):
                continue
            if "pipeline/reverse/renders" in path.as_posix() or path.name.startswith("reverse_step_"):
                continue
            index.setdefault(path.name.lower(), []).append(path)
    return index


def resolve_source_path(
    case_dir: Path,
    media_index: Mapping[str, list[Path]],
    name: str | None,
    source_path: str | None,
) -> tuple[Path | None, list[str]]:
    warnings: list[str] = []
    if source_path:
        direct = Path(source_path)
        if case_dir in direct.parents and direct.is_file():
            return direct, warnings
        filename = file_name_from_foreign_path(source_path)
    else:
        filename = name or ""
    candidates = list(media_index.get(filename.lower(), []))
    if not candidates and name:
        candidates = list(media_index.get(file_name_from_foreign_path(name).lower(), []))
    if len(candidates) == 1:
        return candidates[0], warnings
    if len(candidates) > 1:
        hashes: dict[str, list[Path]] = {}
        for candidate in candidates:
            hashes.setdefault(sha256_file(candidate), []).append(candidate)
        if len(hashes) == 1:
            warnings.append("duplicate_source_paths_same_content")
            return sorted(candidates)[0], warnings
        warnings.append("ambiguous_source_asset:" + ",".join(str(path) for path in candidates))
    else:
        warnings.append(f"source_asset_missing:{filename or name}")
    return None, warnings


def discover_used_assets(case_dir: Path, project: Any) -> tuple[list[dict[str, Any]], list[str]]:
    items, used_ids, used_names = referenced_project_items(project)
    match = re.match(r"(.+?)_training_dataset$", case_dir.name)
    case_id = match.group(1) if match else case_dir.name
    source_roots = discover_source_roots(case_dir, case_id)
    media_index = build_case_media_index(source_roots)
    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen_paths: set[Path] = set()

    candidates: list[tuple[str | None, dict[str, Any]]] = []
    for node_id in sorted(used_ids):
        candidates.append((node_id, items.get(node_id, {})))
    known_names = {str(item.get("name")) for _, item in candidates if item.get("name")}
    for name in sorted(used_names - known_names):
        candidates.append((None, {"name": name}))

    for node_id, item in candidates:
        if item.get("is_sequence"):
            continue
        if item.get("is_generated"):
            continue
        name = str(item.get("name")) if item.get("name") else None
        source_path = str(item.get("source_path")) if item.get("source_path") else None
        if not source_path and (not name or Path(name).suffix.lower() not in MEDIA_EXTS):
            continue
        source, item_warnings = resolve_source_path(case_dir, media_index, name, source_path)
        warnings.extend(item_warnings)
        if source is None or source in seen_paths:
            continue
        seen_paths.add(source)
        suffix = source.suffix.lower()
        media_type = (
            "image" if suffix in VISUAL_IMAGE_EXTS else
            "video" if suffix in VIDEO_EXTS else
            "audio" if suffix in AUDIO_EXTS else "unknown"
        )
        records.append(
            {
                "asset_id": node_id or f"path:{len(records)}",
                "name": name or source.name,
                "source_path": str(source),
                "media_type": media_type,
                "sha256": sha256_file(source),
                "warnings": item_warnings,
            }
        )
    return records, sorted(set(warnings))


def ffprobe(path: Path, timeout: int) -> dict[str, Any]:
    completed = run_command(
        (
            "ffprobe", "-v", "error", "-show_format", "-show_streams",
            "-of", "json", str(path),
        ),
        timeout,
    )
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise PipelineError("media", f"invalid ffprobe JSON for {path}") from exc


def media_metadata(path: Path, timeout: int) -> dict[str, Any]:
    probe = ffprobe(path, timeout)
    format_data = probe.get("format") if isinstance(probe.get("format"), dict) else {}
    streams = probe.get("streams") if isinstance(probe.get("streams"), list) else []
    duration = None
    try:
        duration = round(float(format_data.get("duration")), 6)
    except (TypeError, ValueError):
        pass
    result: dict[str, Any] = {"duration_seconds": duration, "streams": []}
    for stream in streams:
        if not isinstance(stream, dict):
            continue
        result["streams"].append(
            {
                key: stream.get(key)
                for key in (
                    "codec_type", "codec_name", "width", "height", "pix_fmt",
                    "sample_rate", "channels", "channel_layout", "avg_frame_rate",
                )
                if stream.get(key) is not None
            }
        )
    return result


def sample_visual_media(
    source: Path,
    output_dir: Path,
    media_type: str,
    frame_count: int,
    timeout: int,
    max_width: int = 1280,
) -> tuple[list[Path], dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = media_metadata(source, timeout)
    duration = metadata.get("duration_seconds")
    if media_type == "image":
        times = [0.0]
    else:
        usable_duration = max(float(duration or 1.0), 0.001)
        times = [usable_duration * (index + 1) / (frame_count + 1) for index in range(frame_count)]
    alpha_stream = next(
        (
            stream for stream in metadata.get("streams", [])
            if isinstance(stream, dict)
            and stream.get("codec_type") == "video"
            and pix_fmt_has_alpha(str(stream.get("pix_fmt") or ""))
        ),
        None,
    )
    samples: list[Path] = []
    for index, timestamp in enumerate(times):
        target = output_dir / f"frame_{index:03d}.jpg"
        if not target.is_file():
            argv = ["ffmpeg", "-v", "error"]
            if media_type != "image":
                argv.extend(("-ss", f"{timestamp:.6f}"))
            argv.extend(
                (
                    "-i", str(source), "-frames:v", "1", "-vf",
                    f"scale=min({max_width}\\,iw):-2", "-q:v", "2", "-y", str(target),
                )
            )
            try:
                run_command(argv, timeout)
            except PipelineError:
                if media_type != "image" or source.suffix.lower() != ".psd":
                    raise
                from caption_psd_image import open_psd_preview

                target.unlink(missing_ok=True)
                preview = output_dir / "source_preview.png"
                with open_psd_preview(source) as decoded:
                    decoded.save(preview)
                return sample_visual_media(
                    preview, output_dir, media_type, frame_count, timeout, max_width
                )
        if not target.is_file() and media_type != "image":
            # A held final frame can extend beyond its PTS; seeking into the hold
            # may return success without a frame. Recover its actual decoded PTS.
            timestamp = previous_decoded_frame_time(source, timestamp, timeout)
            times[index] = timestamp
            run_command([
                "ffmpeg", "-v", "error", "-ss", f"{timestamp:.6f}",
                "-i", str(source), "-frames:v", "1", "-vf",
                f"scale=min({max_width}\\,iw):-2", "-q:v", "2", "-y", str(target),
            ], timeout)
        if not target.is_file():
            raise PipelineError("media", f"frame extraction produced no image for {source}")
        samples.append(target)
    if alpha_stream is not None:
        metadata["alpha_analysis"] = [
            analyze_alpha_plane(source, timestamp, media_type, timeout)
            for timestamp in times
        ]
        for index, alpha in enumerate(metadata["alpha_analysis"]):
            actual_time = alpha["time_seconds"]
            if abs(actual_time - times[index]) > 1e-5:
                times[index] = actual_time
                run_command([
                    "ffmpeg", "-v", "error", "-ss", f"{actual_time:.6f}",
                    "-i", str(source), "-frames:v", "1", "-vf",
                    f"scale=min({max_width}\\,iw):-2", "-q:v", "2", "-y", str(samples[index]),
                ], timeout)
    metadata["sample_times_seconds"] = [round(value, 6) for value in times]
    return samples, metadata


def previous_decoded_frame_time(source: Path, timestamp: float, timeout: int) -> float:
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_frames", "-show_entries", "frame=best_effort_timestamp_time",
        "-of", "json", str(source),
    ], check=True, capture_output=True, timeout=timeout)
    earlier = [float(frame["best_effort_timestamp_time"])
               for frame in json.loads(probe.stdout).get("frames", [])
               if frame.get("best_effort_timestamp_time") is not None
               and float(frame["best_effort_timestamp_time"]) <= timestamp]
    if not earlier:
        raise PipelineError("media", f"no decoded frame at or before {timestamp}: {source}")
    return max(earlier)


def pix_fmt_has_alpha(pix_fmt: str) -> bool:
    normalized = pix_fmt.lower()
    return any(
        marker in normalized
        for marker in ("rgba", "argb", "bgra", "abgr", "gbrap", "yuva", "ya8", "ya16")
    )


def analyze_alpha_plane(
    source: Path, timestamp: float, media_type: str, timeout: int, *, recover_hold: bool = True
) -> dict[str, Any]:
    argv = ["ffmpeg", "-v", "error"]
    if media_type != "image":
        argv.extend(("-ss", f"{timestamp:.6f}"))
    argv.extend(
        (
            "-i", str(source), "-frames:v", "1", "-vf", "alphaextract,format=gray",
            "-f", "rawvideo", "-",
        )
    )
    try:
        completed = subprocess.run(argv, check=True, capture_output=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise PipelineError("media", "required executable not found: ffmpeg") from exc
    except subprocess.TimeoutExpired as exc:
        raise PipelineError("media", f"alpha extraction timed out after {timeout}s") from exc
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode(errors="replace")[-2000:]
        raise PipelineError("media", f"alpha extraction failed: {detail}") from exc
    raw = completed.stdout
    if not raw and media_type != "image" and recover_hold:
        actual_time = previous_decoded_frame_time(source, timestamp, timeout)
        if actual_time < timestamp - 1e-6:
            return analyze_alpha_plane(source, actual_time, media_type, timeout, recover_hold=False)
    if not raw:
        raise PipelineError("media", f"alpha extraction produced no pixels for {source}")
    pixel_count = len(raw)
    transparent = sum(1 for value in raw if value <= 5)
    opaque = sum(1 for value in raw if value >= 250)
    return {
        "time_seconds": round(timestamp, 6),
        "pixel_count": pixel_count,
        "min_alpha": min(raw),
        "max_alpha": max(raw),
        "mean_alpha": round(sum(raw) / pixel_count, 3),
        "transparent_fraction": round(transparent / pixel_count, 6),
        "opaque_fraction": round(opaque / pixel_count, 6),
        "partial_fraction": round((pixel_count - transparent - opaque) / pixel_count, 6),
    }


def analyze_audio(source: Path, timeout: int) -> dict[str, Any]:
    metadata = media_metadata(source, timeout)
    analysis: dict[str, Any] = {
        "metadata": metadata,
        "integrated_lufs": None,
        "true_peak_dbfs": None,
        "silence_intervals": [],
        "analysis_confidence": "signal_only",
    }
    try:
        completed = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-nostats", "-i", str(source), "-af",
                "ebur128=peak=true,silencedetect=noise=-45dB:d=0.5", "-f", "null", "-",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        text = completed.stderr
        integrated = re.findall(r"I:\s*(-?[0-9.]+)\s*LUFS", text)
        peaks = re.findall(r"Peak:\s*(-?[0-9.]+)\s*dBFS", text)
        if integrated:
            analysis["integrated_lufs"] = float(integrated[-1])
        if peaks:
            analysis["true_peak_dbfs"] = float(peaks[-1])
        starts = [float(value) for value in re.findall(r"silence_start:\s*([0-9.]+)", text)]
        ends = [float(value) for value in re.findall(r"silence_end:\s*([0-9.]+)", text)]
        analysis["silence_intervals"] = [
            {"start_seconds": start, "end_seconds": end}
            for start, end in zip(starts, ends)
        ]
    except (FileNotFoundError, subprocess.SubprocessError, ValueError) as exc:
        analysis["analysis_warning"] = f"audio_filter_analysis_failed:{type(exc).__name__}"
    return analysis


def sample_asset(asset: Mapping[str, Any], output_dir: Path, config: Config) -> dict[str, Any]:
    source = Path(str(asset["source_path"]))
    media_type = str(asset["media_type"])
    if media_type in {"image", "video"}:
        samples, metadata = sample_visual_media(
            source, output_dir, media_type, 1 if media_type == "image" else 5,
            config.ffmpeg_timeout,
        )
        return {
            **asset,
            "samples": [str(path) for path in samples],
            "media_metadata": metadata,
            "audio_analysis": None,
        }
    if media_type == "audio":
        return {
            **asset,
            "samples": [],
            "media_metadata": media_metadata(source, config.ffmpeg_timeout),
            "audio_analysis": analyze_audio(source, config.ffmpeg_timeout),
        }
    raise PipelineError("media", f"unsupported media type for {source}")


ASSET_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "caption", "visual_elements", "alpha_or_matte_role", "audio_characteristics",
        "confidence", "uncertainties",
    ],
    "properties": {
        "caption": {"type": "string"},
        "visual_elements": {"type": "array", "items": {"type": "string"}},
        "alpha_or_matte_role": {"type": ["string", "null"]},
        "audio_characteristics": {"type": ["string", "null"]},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "uncertainties": {"type": "array", "items": {"type": "string"}},
    },
}

PROJECT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["render_captions", "project_summary", "sequence_roles", "uncertainties"],
    "properties": {
        "render_captions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["sequence_alias", "sequence_name", "caption"],
                "properties": {
                    "sequence_alias": {"type": "string"},
                    "sequence_name": {"type": ["string", "null"]},
                    "caption": {"type": "string"},
                },
            },
        },
        "project_summary": {"type": "string"},
        "sequence_roles": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["sequence_alias", "sequence_name", "role"],
                "properties": {
                    "sequence_alias": {"type": "string"},
                    "sequence_name": {"type": ["string", "null"]},
                    "role": {"type": "string"},
                },
            },
        },
        "uncertainties": {"type": "array", "items": {"type": "string"}},
    },
}

PROJECT_OVERVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["render_captions", "project_summary", "uncertainties"],
    "properties": {
        "render_captions": PROJECT_SCHEMA["properties"]["render_captions"],
        "project_summary": {"type": "string"},
        "uncertainties": {"type": "array", "items": {"type": "string"}},
    },
}

PROJECT_ROLES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["sequence_roles", "uncertainties"],
    "properties": {
        "sequence_roles": PROJECT_SCHEMA["properties"]["sequence_roles"],
        "uncertainties": {"type": "array", "items": {"type": "string"}},
    },
}

SEQUENCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["sequence_alias", "clips", "uncertainties"],
    "properties": {
        "sequence_alias": {"type": "string"},
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "clip_id", "name", "function", "timing", "layout",
                    "relations", "effects", "keyframes", "confidence",
                ],
                "properties": {
                    "clip_id": {"type": "string"},
                    "name": {"type": ["string", "null"]},
                    "function": {
                        "type": "string",
                        "description": (
                            "One qualitative sentence describing editing purpose and "
                            "what every important effect achieves. Preserve supplied "
                            "numbered names, but never emit exact metadata values. "
                            "A video-track clip never contributes audible content; an "
                            "audio-track placement needs explicit audible-source evidence."
                        ),
                    },
                    "timing": {
                        "type": "string",
                        "description": (
                            "One qualitative sentence covering sequence-relative "
                            "placement and overlap. Describe every internal property "
                            "or effect change separately in keyframes; deterministic "
                            "post-processing appends every keyframe to timing. Never "
                            "use exact times, durations, or parameter values; supplied "
                            "numbered names may be preserved."
                        ),
                    },
                    "layout": {
                        "type": "string",
                        "description": (
                            "One qualitative sentence about approximate placement, "
                            "static scale, layering, confirmed audio role, and the spatial "
                            "direction or region of wipes, masks, mattes, and reveals. "
                            "Do not claim audible content from track type alone. "
                            "Never use coordinates, percentages, track numbers, exact "
                            "values, or ordinals."
                        ),
                    },
                    "relations": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "description": "Qualitative relation or exact supplied ID; no numeric metadata.",
                        },
                    },
                    "effects": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "description": "Qualitative visible effect or exact effect name; no numeric values.",
                        },
                    },
                    "keyframes": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "description": "Qualitative visible change only; no times, values, counts, or ordinals.",
                        },
                    },
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                },
            },
        },
        "uncertainties": {"type": "array", "items": {"type": "string"}},
    },
}


def validate_schema(
    value: Any,
    schema: Mapping[str, Any],
    path: str = "$",
    root_schema: Mapping[str, Any] | None = None,
) -> list[str]:
    root = root_schema or schema
    reference = schema.get("$ref")
    if isinstance(reference, str):
        prefix = "#/$defs/"
        if not reference.startswith(prefix):
            return [f"{path}: unsupported schema reference {reference!r}"]
        definition = (root.get("$defs") or {}).get(reference[len(prefix):])
        if not isinstance(definition, Mapping):
            return [f"{path}: unresolved schema reference {reference!r}"]
        return validate_schema(value, definition, path, root)
    errors: list[str] = []
    expected = schema.get("type")
    types = [expected] if isinstance(expected, str) else list(expected or [])
    actual_ok = False
    for kind in types:
        if kind == "object" and isinstance(value, dict):
            actual_ok = True
        elif kind == "array" and isinstance(value, list):
            actual_ok = True
        elif kind == "string" and isinstance(value, str):
            actual_ok = True
        elif kind == "null" and value is None:
            actual_ok = True
        elif kind == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            actual_ok = True
        elif kind == "integer" and isinstance(value, int) and not isinstance(value, bool):
            actual_ok = True
        elif kind == "boolean" and isinstance(value, bool):
            actual_ok = True
    if types and not actual_ok:
        return [f"{path}: expected {types}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} not in enum")
    if isinstance(value, dict):
        required = set(schema.get("required", []))
        missing = required - set(value)
        errors.extend(f"{path}: missing required key {key}" for key in sorted(missing))
        properties = schema.get("properties", {})
        extra = set(value) - set(properties)
        additional = schema.get("additionalProperties")
        if additional is False:
            errors.extend(f"{path}: unexpected key {key}" for key in sorted(extra))
        for key, child in value.items():
            if key in properties:
                errors.extend(
                    validate_schema(child, properties[key], f"{path}.{key}", root)
                )
            elif isinstance(additional, Mapping):
                errors.extend(
                    validate_schema(child, additional, f"{path}.{key}", root)
                )
    elif isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, child in enumerate(value):
            errors.extend(
                validate_schema(child, schema["items"], f"{path}[{index}]", root)
            )
    return errors


def token_count(text: str, model: str) -> tuple[int | None, str | None]:
    try:
        import tiktoken  # type: ignore
    except ImportError:
        return None, None
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("o200k_base")
    return len(encoding.encode(text)), encoding.name


def image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def extract_response_text(response: Mapping[str, Any]) -> str:
    if isinstance(response.get("output_text"), str):
        return str(response["output_text"])
    chunks: list[str] = []
    output = response.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    chunks.append(part["text"])
    if not chunks:
        raise PipelineError("model", "response contains no output text")
    return "".join(chunks)


def parse_json_output(text: str) -> Any:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise PipelineError("model", f"model output is not valid JSON: {exc}") from exc


def responses_call(
    prompt: str,
    image_paths: Sequence[Path],
    schema_name: str,
    schema: Mapping[str, Any],
    config: Config,
) -> tuple[Any, dict[str, Any]]:
    api_key = os.environ.get("ANNOTATION_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise PipelineError("model", "ANNOTATION_API_KEY/OPENAI_API_KEY is not set")
    base_url = os.environ.get("ANNOTATION_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
    content.extend(
        {"type": "input_image", "image_url": image_data_url(path)} for path in image_paths
    )
    request_body = {
        "model": config.model,
        "reasoning": {"effort": config.reasoning_effort},
        "input": [{"role": "user", "content": content}],
        "text": {
            "format": {
                "type": "json_schema", "name": schema_name,
                "strict": True, "schema": schema,
            }
        },
    }
    request = urllib.request.Request(
        f"{base_url}/responses",
        data=canonical_json(request_body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=config.model_timeout) as response:
            body = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[-4000:]
        raise PipelineError("model", f"Responses API HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise PipelineError("model", f"Responses API failure: {exc}") from exc
    text = extract_response_text(body)
    value = parse_json_output(text)
    return value, {"api_usage": body.get("usage"), "response_id": body.get("id")}


def command_call(
    prompt: str,
    image_paths: Sequence[Path],
    schema_name: str,
    schema: Mapping[str, Any],
    config: Config,
    request_dir: Path,
) -> tuple[Any, dict[str, Any]]:
    raw_argv = os.environ.get("ANNOTATION_COMMAND_JSON")
    if not raw_argv:
        raise PipelineError("model", "ANNOTATION_COMMAND_JSON is not set")
    try:
        argv_template = json.loads(raw_argv)
    except json.JSONDecodeError as exc:
        raise PipelineError("model", "ANNOTATION_COMMAND_JSON is invalid JSON") from exc
    if not isinstance(argv_template, list) or not all(isinstance(item, str) for item in argv_template):
        raise PipelineError("model", "ANNOTATION_COMMAND_JSON must be a JSON argv array")
    request_dir.mkdir(parents=True, exist_ok=True)
    request_path = request_dir / f"{schema_name}.request.json"
    output_path = request_dir / f"{schema_name}.output.json"
    atomic_write_json(
        request_path,
        {
            "model": config.model,
            "reasoning_effort": config.reasoning_effort,
            "prompt": prompt,
            "image_paths": [str(path) for path in image_paths],
            "output_schema": schema,
        },
    )
    argv = [
        item.replace("{request}", str(request_path)).replace("{output}", str(output_path))
        for item in argv_template
    ]
    run_command(argv, config.model_timeout)
    if not output_path.is_file():
        raise PipelineError("model", f"command backend did not create {output_path}")
    return read_json(output_path), {"api_usage": None, "response_id": None}


def codex_call(
    prompt: str,
    image_paths: Sequence[Path],
    schema_name: str,
    schema: Mapping[str, Any],
    config: Config,
    request_dir: Path,
) -> tuple[Any, dict[str, Any]]:
    codex = shutil.which("codex")
    if not codex:
        raise PipelineError("model", "codex CLI is not available")
    request_dir.mkdir(parents=True, exist_ok=True)
    schema_path = request_dir / f"{schema_name}.schema.json"
    output_path = request_dir / f"{schema_name}.output.json"
    prompt_path = request_dir / f"{schema_name}.prompt.txt"
    atomic_write_json(schema_path, schema)
    atomic_write_text(prompt_path, prompt)
    argv = [
        codex, "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-rules",
        "--model", config.model,
        "-c", f'model_reasoning_effort="{config.reasoning_effort}"',
        "--sandbox", "read-only",
        "--output-schema", str(schema_path),
        "--output-last-message", str(output_path),
        "--cd", str(request_dir),
    ]
    if image_paths:
        argv.append("--image")
        argv.extend(str(path) for path in image_paths)
    argv.append("-")
    try:
        completed = subprocess.run(
            argv,
            input=prompt,
            check=True,
            capture_output=True,
            text=True,
            timeout=config.model_timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise PipelineError("model", f"codex call timed out after {config.model_timeout}s") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()[-6000:]
        raise PipelineError("model", f"codex call failed ({exc.returncode}): {detail}") from exc
    if not output_path.is_file():
        raise PipelineError("model", "codex did not create output-last-message")
    value = parse_json_output(output_path.read_text(encoding="utf-8"))
    return value, {
        "api_usage": None,
        "response_id": None,
        "codex_stdout_tail": completed.stdout[-2000:],
    }


def model_call(
    prompt: str,
    image_paths: Sequence[Path],
    schema_name: str,
    schema: Mapping[str, Any],
    config: Config,
    request_dir: Path,
) -> tuple[Any, dict[str, Any]]:
    if config.backend == "responses":
        value, metadata = responses_call(prompt, image_paths, schema_name, schema, config)
    elif config.backend == "codex":
        value, metadata = codex_call(
            prompt, image_paths, schema_name, schema, config, request_dir
        )
    elif config.backend == "command":
        value, metadata = command_call(
            prompt, image_paths, schema_name, schema, config, request_dir
        )
    else:
        raise PipelineError("model", "backend=none does not make model calls")
    errors = validate_schema(value, schema)
    if errors:
        raise PipelineError("schema", "; ".join(errors[:20]))
    output_text = canonical_json(value)
    input_tokens, tokenizer = token_count(prompt, config.model)
    output_tokens, output_tokenizer = token_count(output_text, config.model)
    metadata.update(
        {
            "schema_name": schema_name,
            "model": config.model,
            "backend": config.backend,
            "reasoning_effort": config.reasoning_effort,
            "input_text_tokens": input_tokens,
            "output_text_tokens": output_tokens,
            "tokenizer": tokenizer or output_tokenizer,
            "image_count": len(image_paths),
            "visual_tokens": None,
            "audio_tokens": None,
            "called_at": utc_now(),
        }
    )
    return value, metadata


def asset_prompt(asset: Mapping[str, Any]) -> str:
    return (
        "你在为视频编辑项目做素材事实标注。只描述证据支持的内容，不猜测。"
        "素材名可作为弱线索，但视觉证据优先。透明通道、matte、遮幅、背景、logo、"
        "文字等编辑用途要明确。音频只能根据给出的信号分析做保守描述，不声称听到"
        "未提供的内容。输出严格匹配 JSON schema。\n\n"
        f"素材信息：\n{json.dumps(asset, ensure_ascii=False, indent=2)}"
    )


def project_prompt(
    outline: Mapping[str, Any],
    asset_captions: Sequence[Mapping[str, Any]],
    render_evidence: Sequence[Mapping[str, Any]],
) -> str:
    return (
        "You are annotating a video-editing project. The input contains sampled "
        "frames from every final render, a deterministic project-structure outline, "
        "and the names and captions of assets actually used by the project. "
        "Produce: (1) a factual caption for every final render; (2) a concise "
        "summary of the project's visible content and the editing work performed; "
        "and (3) the role of every sequence in the outline, including how nested "
        "sequences are used by their parent sequences. Do not output track-level or "
        "clip-level details at this stage. Do not invent facts unsupported by the "
        "provided evidence. Every final render and every sequence must appear exactly "
        "once. Write every natural-language output field in English. Preserve names, "
        "IDs, aliases, and literal on-screen text exactly as supplied. The output must "
        "strictly match the JSON schema. Audio semantics are grounded only when an "
        "audio asset caption explicitly reports audible evidence; never infer sound "
        "from visual clips, filenames, or sequence roles.\n\n"
        "render_evidence describes the order of the supplied images; image_index is "
        "one-based.\n\n"
        f"render_evidence:\n{json.dumps(render_evidence, ensure_ascii=False, separators=(',', ':'))}\n\n"
        f"project_outline:\n{json.dumps(outline, ensure_ascii=False, separators=(',', ':'))}\n\n"
        f"asset_captions:\n{json.dumps(asset_captions, ensure_ascii=False, separators=(',', ':'))}"
    )


def project_overview_prompt(
    sequence_context: Mapping[str, Any],
    asset_captions: Sequence[Mapping[str, Any]],
    render_evidence: Sequence[Mapping[str, Any]],
) -> str:
    return (
        "You are annotating a video-editing project. The input contains up to 16 "
        "request-wide sampled frames balanced across the final renders, a normalized sequence tree, concise Stage0 "
        "source-content captions for every sequence, and grounded captions for used "
        "assets. Sequence and clip IDs are request-local identifiers. Each sequence "
        "node is defined once. Nested sequence clips expose only their clip name and "
        "source_type; the child sequence caption appears once on the child node and "
        "is not repeated on the parent clip. Asset clips likewise expose only their "
        "clip name and source_type; asset_name is omitted because grounded asset "
        "captions are supplied separately. Clip entries intentionally omit exact "
        "timing and editing parameters. Produce only: (1) a factual caption for every final render and "
        "(2) a concise summary of the project's visible content and editing work. "
        "Sequence roles are annotated separately and must not be returned. A Stage0 "
        "sequence caption describes what that sequence contains, not why the project "
        "uses it. Use it as grounded content evidence, not as a role label. Do not "
        "invent facts. Every ID in final_render_sequence_ids must appear exactly once "
        "in render_captions.sequence_alias, and no other ID may appear there. Copy "
        "request-local IDs exactly in schema ID fields, but never mention local IDs "
        "such as s0 or c0 inside captions or summaries. Refer to sequences by their "
        "supplied names in natural language. Write every natural-language field in English "
        "while preserving supplied names and literal on-screen text. The output must "
        "strictly match the JSON schema. Audio semantics are grounded only by "
        "explicit audio asset captions; never infer sound from visual clips, "
        "filenames, or sequence roles. Do not expect or add sequence_id, "
        "sequence_caption, or asset_name fields inside clip entries.\n\n"
        "Each render_evidence item is one final render. Its image_indices are multiple "
        "temporal samples of that same render, not separate renders. An empty "
        "image_indices list means that the request-wide image cap left this render "
        "without a frame; use only the supplied structural and caption evidence for it. Return exactly "
        "one render_captions item per render_evidence item; image_index is one-based. "
        "render_evidence.sequence_id is the request-local sequence ID.\n\n"
        f"render_evidence:\n{json.dumps(render_evidence, ensure_ascii=False, separators=(',', ':'))}\n\n"
        f"sequence_context:\n{json.dumps(sequence_context, ensure_ascii=False, separators=(',', ':'))}\n\n"
        f"asset_captions:\n{json.dumps(asset_captions, ensure_ascii=False, separators=(',', ':'))}"
    )


def project_roles_prompt(
    sequence_context: Mapping[str, Any],
    project_overview: Mapping[str, Any],
    scope_aliases: Sequence[str],
) -> str:
    return (
        "You are annotating sequence roles in a video-editing project. The project "
        "overview supplies final-render captions derived from the render videos. The "
        "normalized sequence tree supplies every sequence's Stage0 source-content "
        "caption and every clip's name and source type. Sequence and clip IDs are "
        "request-local identifiers. A sequence caption says what the sequence "
        "contains; infer its role from final-render context, root membership, and the "
        "names/source types of nested sequence clips. Child captions appear once on "
        "their own sequence nodes and are not repeated on parent clips. A nested clip "
        "named X refers to the uniquely named sequence node X when such a node exists. "
        "Match names exactly: never substitute a similarly numbered sequence such as "
        "'Title 2' for 'Title 3', and never shift ordinal labels between wrappers. "
        "If a relationship is not unambiguous from exact names, describe the current "
        "sequence's function without inventing a child or parent relationship. Use the full tree as relationship "
        "context, but output roles only for IDs in "
        "annotation_scope_sequence_aliases. Copy each scoped local ID into "
        "sequence_roles.sequence_alias exactly once and output no other IDs. Describe "
        "each sequence's semantic function and how nested sequences are used by their "
        "parents. Do not expect or add sequence_id, sequence_caption, or asset_name "
        "fields inside clip entries. Local IDs are allowed only in schema ID fields; "
        "never write s0, c0, or any other request-local ID in a natural-language role. "
        "Use supplied sequence names instead. Do not emit track-level, exact-timing, or clip-parameter details. "
        "Do not invent facts. Write every natural-language field in English while "
        "preserving supplied names and literal on-screen text. The output must "
        "strictly match the JSON schema.\n\n"
        f"project_overview:\n{json.dumps(project_overview, ensure_ascii=False, separators=(',', ':'))}\n\n"
        f"annotation_scope_sequence_aliases:\n{json.dumps(list(scope_aliases), ensure_ascii=False, separators=(',', ':'))}\n\n"
        f"sequence_context:\n{json.dumps(sequence_context, ensure_ascii=False, separators=(',', ':'))}"
    )


def sequence_prompt(
    sequence: Mapping[str, Any],
    project_annotation: Mapping[str, Any],
    asset_captions: Sequence[Mapping[str, Any]],
) -> str:
    return (
        "You are annotating the final textual structure of a video-editing sequence. "
        "No video frames or ordered GT steps are provided at this stage. Output "
        "exactly one annotation for every clip in annotation_scope_clip_ids and no "
        "others; all_clip_directory is context for understanding relationships only. "
        "Treat every ID and alias as an opaque identifier. Never infer editing purpose "
        "or provenance from technical prefixes such as preflight, recovered, source, "
        "or synthetic. "
        "Apply these deterministic matte ownership rules when writing semantic descriptions. "
        "A component whose match_name is AE.ADBE Legacy Key Track Matte (displayed as "
        "轨道遮罩键) is attached to the matte CONSUMER, never to the matte source. "
        "In the normal track arrangement, this lower-track consumer provides the "
        "visible content, while the selected higher-track clip provides the mask "
        "shape that controls where the lower-track content is visible. "
        "Preprocessing has already resolved Premiere's selector and temporal overlap "
        "into spatial.matte.source_clip. Describe the effect-bearing clip as being "
        "revealed or constrained by that source; describe source_clip as providing "
        "the matte. Never reverse these roles and never calculate a track number. "
        "Because Premiere stores the native effect only on the consumer, preprocessing "
        "also adds a derived component with match "
        "FILMEDITING.REVERSE_TRACK_MATTE_SOURCE to every resolved higher-track matte "
        "clip. Its properties.consumers lists the lower-track clips masked by it. "
        "This is a reverse relationship lookup, not Premiere's inverted-mask setting. "
        "For a clip carrying this derived component, prioritize its mask function in "
        "function: explicitly say that it provides the alpha or luma matte for the "
        "named consumer clips. Its visible shape or asset appearance is supporting "
        "detail and must not replace or obscure that masking role. "
        "For AE.ADBE Set Matte2 (Set Matte), use the same precompiled spatial.matte "
        "relationship. "
        "Apply the following HARD audio-evidence rules without exception. A clip on a "
        "video track is visual-only for this annotation and must NEVER be described as "
        "providing, carrying, synchronizing, or contributing audio. An audio-track "
        "placement is only a structural timeline placement and does not prove that "
        "audible content exists. A video_audio clip represents one linked A/V timeline "
        "item and receives one annotation, not separate video and audio annotations; "
        "the linked audio side still does not prove audible content exists. Track type "
        "and Stage 1 sequence role answer different "
        "questions: preserve track type as the structural timeline placement, and use "
        "the Stage 1 role only as semantic evidence about what the nested sequence "
        "contains. Never replace or contradict either fact. When the Stage 1 role "
        "describes text, graphics, an image, a placeholder, or visual compositing and "
        "no asset caption or nested-sequence context explicitly establishes audio, "
        "sound, music, speech, or ambience, treat the audio-side instance as a silent "
        "linked counterpart. For such a clip, describe only its visual semantics and "
        "omit all audio claims and audio-denial boilerplate from every output field. "
        "Claim an audible contribution only when an asset caption or "
        "nested-sequence context explicitly establishes an audible source. "
        "Forbidden unsupported phrases include provides audio, carries the audio "
        "component, synchronized audio, background audio, sound design, music, sound "
        "effects, ambience, and voice-over. Do not record missing audio evidence as an "
        "uncertainty when the clip has a complete visual description. "
        "Interpret Premiere spatial properties according to these rules. Position is "
        "the clip anchor's normalized location in the current sequence canvas: "
        "the x axis increases from left to right and the y axis increases from top "
        "to bottom. Therefore lower x means left, higher x means right, lower y means "
        "upper, and higher y means lower. [0.5,0.5] is centered, values near an edge "
        "indicate that region, and values outside [0,1] place the anchor outside the "
        "frame. Each precompiled position endpoint has separate horizontal and vertical "
        "labels. Horizontal labels progress as near_left_edge, far_left, "
        "left_of_center, slightly_left_of_center, center, slightly_right_of_center, "
        "right_of_center, far_right, and near_right_edge; offscreen_left and "
        "offscreen_right are outside the canvas. Vertical labels progress as "
        "near_top_edge, upper, above_center, slightly_above_center, center, "
        "slightly_below_center, below_center, lower, and near_bottom_edge; "
        "offscreen_above and offscreen_below are outside the canvas. These labels are "
        "authoritative. Render them in idiomatic English, for example slightly left of "
        "center, on the far left, near the left edge, slightly below center, or near "
        "the bottom edge. They describe the anchor location, not the visible content "
        "bounds, so never say that content touches or reaches an edge from a position "
        "label alone. When position.host_value_region is present, Premiere's exposed "
        "property value differs qualitatively from the keyframe endpoints. Preserve it "
        "as secondary host-state evidence, while treating start/end as the animation "
        "endpoints; do not silently merge or discard either fact. Scale is a percentage of "
        "the source frame, not a percentage of the sequence canvas: Scale=100 keeps "
        "the source at source-pixel size and does NOT by itself mean fills the frame. "
        "For example, a small logo at Scale=100 remains small, while a source whose "
        "frame matches the canvas may fill it when centered. Rotation turns the clip "
        "around its Anchor Point; zero means unrotated, and rotation alone does not "
        "change the clip's center position. Anchor Point is the transform pivot inside "
        "the source, not the clip's canvas placement. Use the rule-compiled spatial "
        "object as the authoritative geometry summary. Its occupancy combines canvas "
        "size, source size, scale, position, and alpha sparsity. Say fills the frame "
        "only when spatial.occupancy.end is fills_frame; when it is unknown, never "
        "guess frame coverage. Canvas dimensions, source dimensions, ratios, raw "
        "coordinates, and parameter values are evidence only and must not be copied "
        "into natural-language output. "
        "Use spatial.layering for relative layer relationships. Use spatial.matte as "
        "the authoritative Track Matte result: source_clip is already resolved from "
        "Premiere's one-based selector and temporal overlap, so do not recalculate a "
        "track number or name a track index. Describe the consumer as constrained or "
        "revealed by source_clip and the source clip as providing the matte. Treat "
        "FILMEDITING.REVERSE_TRACK_MATTE_SOURCE on a higher-track clip as the "
        "authoritative reverse statement of the same relation, and make that clip's "
        "masking contribution the main point of its function field. "
        "A source caption describes what an asset contains or what a nested sequence "
        "builds internally. It may support function and content wording, but it does "
        "not describe the parent clip's placement. The parent clip's layout must use "
        "that clip's own spatial object, effects, and layer relationships. Nested "
        "internal composition never replaces parent-level position, scale, rotation, "
        "occupancy, matte, or layering evidence. "
        "For each clip, preserve three complementary and collectively self-contained "
        "semantic fields. Function states what the clip contributes and what every "
        "important effect achieves. The timing field generated by the model covers the "
        "clip's coarse placement, overlap, and ordering in the sequence. Put every "
        "internal property or effect change in the keyframes array, including "
        "keyframed scale, position, rotation, opacity, blur, color, masks, mattes, "
        "wipes, and transition progress. Deterministic post-processing appends every "
        "generated keyframe item verbatim to timing under an Internal changes section, "
        "so do not rely on timing to replace or omit a keyframe. Layout covers "
        "settled or representative position, scale, orientation, track/layer "
        "relationship, and any audio "
        "role explicitly established by source evidence, "
        "and the spatial direction or region of wipes, masks, mattes, and reveals. "
        "Animated changes belong in keyframes and therefore timing; layout may state "
        "the settled endpoint qualitatively but must not narrate the motion path. "
        "Do not add a combined "
        "summary: function, timing, and layout are the complete primary annotation. "
        "All three are intent-level labels, not a "
        "transcription of project metadata. "
        "Use phrases such as at the beginning, in the latter part, briefly before or "
        "after another named clip, near the center, in the lower area, slightly "
        "smaller, or filling the frame. Never include exact seconds, durations, track "
        "indices, coordinates, percentages, dimensions, angles, parameter values, or "
        "keyframe values. This also forbids spelling numeric values out as words, such "
        "as 'nine seconds', 'the first second', or 'seventy-five percent'. Do not "
        "claim exact or precise alignment; use coarse relative language. Do not "
        "refer to clips as the first, second, or third element; use an exact supplied "
        "clip name when useful, or a qualitative phrase such as another pre-rendered "
        "layer. Likewise, do not number slides, slots, effect controls, corners, or "
        "other structural elements. Do not mechanically translate numeric metadata. "
        "Standard coarse layout terms such as lower-third are allowed. "
        "Use semantic rewrites: say another slideshow image instead of a second slide, "
        "say a soft blur clears instead of decreasing to zero, say a warp returns to "
        "neutral instead of returning to zero, and say perspective geometry instead "
        "of counting Corner Pin controls. Say briefly desaturates and recovers instead "
        "of saying saturation drops to zero. Say feathering sharpens to a clean edge "
        "instead of saying feathering sharpens to zero. Say around the cut between the outgoing "
        "and incoming placeholders instead of between two placeholder shots. "
        "The effects and keyframes arrays are audit fields. Every important internal "
        "change must appear as its own qualitative keyframe item; post-processing will "
        "make timing self-contained. Keep those audit fields qualitative and short: "
        "describe the intended visible "
        "change, such as a brief fade-in, a gentle zoom, or a soft transition, without "
        "numbers. Pay particular attention to motion, opacity, position, scale, "
        "rotation, masks, mattes, blend modes, effects, and keyframes. Base every claim "
        "only on the final structure, the project summary, the current sequence's "
        "role and Stage0 caption, each nested sequence's Stage0 caption, and relevant "
        "asset captions. A nested sequence caption describes what that child contains; "
        "do not replace it with the child's project role. Do not expand default values "
        "into unsupported semantics; "
        "record unresolved facts as uncertainties. The keyframes array must describe "
        "actual keyframed value changes only. Put constant visual styling in effects "
        "or layout, and leave keyframes empty when the source has no keyframes. "
        "Relations may preserve exact supplied clip and sequence IDs, but must not add "
        "numeric timing or layout details. Write "
        "every natural-language output "
        "field in English. Preserve names, IDs, aliases, effect names, parameter names, "
        "and literal on-screen text exactly as supplied. The output must strictly match "
        "the JSON schema.\n\n"
        f"project_annotation:\n{json.dumps(project_annotation, ensure_ascii=False, separators=(',', ':'))}\n\n"
        f"asset_captions:\n{json.dumps(asset_captions, ensure_ascii=False, separators=(',', ':'))}\n\n"
        f"sequence_semantic_view:\n{json.dumps(sequence, ensure_ascii=False, separators=(',', ':'))}"
    )


def remove_clip_payloads(value: Any, parent_key: str = "") -> Any:
    normalized = parent_key.replace("-", "_").lower()
    if normalized in {"clips", "clip_items", "clipitems"} and isinstance(value, list):
        return "<clip structures supplied in clip_structures>"
    if isinstance(value, dict):
        return {key: remove_clip_payloads(child, str(key)) for key, child in value.items()}
    if isinstance(value, list):
        return [remove_clip_payloads(child, parent_key) for child in value]
    return value


def sequence_annotation_packets(
    sequence: Mapping[str, Any],
    max_clips_per_packet: int | None = None,
) -> list[dict[str, Any]]:
    directory = clip_directory(sequence)
    clips = clip_objects(sequence.get("view"))
    if len(directory) != len(clips):
        raise PipelineError("projection", "clip directory and structure count differ")
    entries = [
        {"clip_id": item["clip_id"], "structure": semantic_prune(clip)}
        for item, clip in zip(directory, clips)
    ]
    context = remove_clip_payloads(sequence.get("view"))
    packet_size = max_clips_per_packet or len(entries) or 1
    chunks = [entries[start : start + packet_size] for start in range(0, len(entries), packet_size)]
    return [
        {
            "sequence_alias": sequence["sequence_alias"],
            "sequence_name": sequence.get("sequence_name"),
            "chunk_index": chunk_index,
            "chunk_count": len(chunks),
            "all_clip_directory": directory,
            "annotation_scope_clip_ids": [entry["clip_id"] for entry in chunk_entries],
            "sequence_context_without_clip_payloads": context,
            "clip_structures": chunk_entries,
        }
        for chunk_index, chunk_entries in enumerate(chunks)
    ]


def sequence_dependency_context(
    sequence: Mapping[str, Any],
    all_sequences: Sequence[Mapping[str, Any]],
) -> tuple[set[str], set[str]]:
    sequence_by_alias = {item["sequence_alias"]: item for item in all_sequences}
    relevant_aliases: set[str] = set()
    relevant_asset_names: set[str] = set()

    def visit(alias: str) -> None:
        if alias in relevant_aliases:
            return
        relevant_aliases.add(alias)
        current = sequence_by_alias.get(alias)
        if current is None:
            return
        for clip in clip_directory(current):
            if clip.get("asset_name"):
                relevant_asset_names.add(str(clip["asset_name"]))
            nested = clip.get("nested_sequence_alias")
            if nested:
                visit(str(nested))

    visit(str(sequence["sequence_alias"]))
    return relevant_aliases, relevant_asset_names


def relevant_sequence_context(
    sequence: Mapping[str, Any],
    all_sequences: Sequence[Mapping[str, Any]],
    project_annotation: Mapping[str, Any],
    asset_captions: Sequence[Mapping[str, Any]],
    sequence_captions: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[Mapping[str, Any]]]:
    def caption_for(alias: str) -> str | None:
        value = (sequence_captions or {}).get(alias)
        if isinstance(value, Mapping):
            value = value.get("caption")
        if value in (None, ""):
            return None
        return str(value).strip() or None

    sequence_by_alias = {item["sequence_alias"]: item for item in all_sequences}
    roles = {
        item["sequence_alias"]: item["role"]
        for item in project_annotation.get("sequence_roles", [])
    }
    relevant_aliases, relevant_asset_names = sequence_dependency_context(
        sequence, all_sequences
    )
    relevant_asset_ids = {
        str(clip["asset_id"])
        for alias in relevant_aliases
        for clip in clip_directory(sequence_by_alias.get(alias, {}))
        if clip.get("asset_id") and not clip.get("nested_sequence_alias")
    }
    current_alias = str(sequence["sequence_alias"])
    reduced_project = {
        "project_summary": project_annotation.get("project_summary"),
        "current_sequence_role": {
            "sequence_alias": current_alias,
            "sequence_name": sequence.get("sequence_name"),
            "role": roles.get(current_alias),
            "caption": caption_for(current_alias),
        },
        "referenced_sequence_captions": [
            {
                "sequence_alias": alias,
                "sequence_name": sequence_by_alias.get(alias, {}).get("sequence_name"),
                "caption": caption_for(alias),
            }
            for alias in sorted(relevant_aliases - {current_alias})
        ],
    }
    relevant_assets = []
    for item in asset_captions:
        caption_id = normalize_project_item_id(first_value(
            item, ("asset_id", "project_item_id", "node_id", "id")
        ))
        if (
            caption_id in relevant_asset_ids
            or str(item.get("name")) in relevant_asset_names
        ):
            relevant_assets.append(item)
    return reduced_project, relevant_assets


def invalidate_asset_dependent_outputs(
    work_dir: Path,
    semantic_views: Mapping[str, Any],
    new_asset_names: set[str],
) -> list[str]:
    """Invalidate only model stages whose prompts gain newly discovered assets."""
    if not new_asset_names:
        return []
    sequences = semantic_views.get("sequences", [])
    affected_aliases = {
        str(sequence["sequence_alias"])
        for sequence in sequences
        if sequence_dependency_context(sequence, sequences)[1] & new_asset_names
    }
    changed = False
    project_path = work_dir / "project_annotation.json"
    if project_path.is_file():
        project_path.unlink()
        changed = True
    partial_path = work_dir / "sequence_annotations.partial.json"
    if partial_path.is_file():
        partial = read_json(partial_path)
        retained = [
            item for item in partial.get("sequences", [])
            if str(item.get("sequence_alias")) not in affected_aliases
        ]
        if len(retained) != len(partial.get("sequences", [])):
            atomic_write_json(
                partial_path,
                {"schema_version": SCHEMA_VERSION, "sequences": retained},
            )
            changed = True
    for alias in affected_aliases:
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", alias)
        receipt_dir = work_dir / "sequence_chunks" / slug
        if receipt_dir.is_dir():
            shutil.rmtree(receipt_dir)
            changed = True
    for name in ("sequence_annotations.json", "token_report.json"):
        path = work_dir / name
        if path.is_file():
            path.unlink()
            changed = True
    if changed:
        append_jsonl_locked(
            work_dir / "asset_dependency_invalidations.jsonl",
            {
                "invalidated_at": utc_now(),
                "new_asset_names": sorted(new_asset_names),
                "affected_sequence_aliases": sorted(affected_aliases),
            },
        )
    return sorted(affected_aliases)


def request_packet(
    prompt: str,
    image_paths: Sequence[Path],
    schema_name: str,
    schema: Mapping[str, Any],
    config: Config,
) -> dict[str, Any]:
    input_tokens, tokenizer = token_count(prompt, config.model)
    return {
        "model": config.model,
        "reasoning_effort": config.reasoning_effort,
        "schema_name": schema_name,
        "prompt": prompt,
        "image_paths": [str(path) for path in image_paths],
        "output_schema": schema,
        "input_text_tokens": input_tokens,
        "tokenizer": tokenizer,
        "image_count": len(image_paths),
        "visual_tokens": None,
        "audio_tokens": None,
    }


def validate_project_annotation(value: Any, outline: Mapping[str, Any]) -> None:
    errors = validate_schema(value, PROJECT_SCHEMA)
    if errors:
        raise PipelineError("schema", "; ".join(errors[:20]))
    expected_renders = {
        item["sequence_alias"] for item in outline.get("final_render_targets", [])
    }
    actual_renders = [item["sequence_alias"] for item in value["render_captions"]]
    expected_sequences = {item["sequence_alias"] for item in outline.get("sequences", [])}
    actual_sequences = [item["sequence_alias"] for item in value["sequence_roles"]]
    detail: list[str] = []
    if set(actual_renders) != expected_renders or len(actual_renders) != len(set(actual_renders)):
        detail.append(
            f"render aliases expected={sorted(expected_renders)} actual={actual_renders}"
        )
    if set(actual_sequences) != expected_sequences or len(actual_sequences) != len(set(actual_sequences)):
        detail.append(
            f"sequence aliases expected={sorted(expected_sequences)} actual={actual_sequences}"
        )
    if detail:
        raise PipelineError("schema", "; ".join(detail))


def validate_project_overview(value: Any, outline: Mapping[str, Any]) -> None:
    errors = validate_schema(value, PROJECT_OVERVIEW_SCHEMA)
    if errors:
        raise PipelineError("schema", "; ".join(errors[:20]))
    expected = {
        item["sequence_alias"] for item in outline.get("final_render_targets", [])
    }
    actual = [item["sequence_alias"] for item in value["render_captions"]]
    if set(actual) != expected or len(actual) != len(set(actual)):
        raise PipelineError(
            "schema", f"render aliases expected={sorted(expected)} actual={actual}"
        )


def validate_project_roles(value: Any, scope_aliases: Sequence[str]) -> None:
    errors = validate_schema(value, PROJECT_ROLES_SCHEMA)
    if errors:
        raise PipelineError("schema", "; ".join(errors[:20]))
    expected = set(scope_aliases)
    actual = [item["sequence_alias"] for item in value["sequence_roles"]]
    if set(actual) != expected or len(actual) != len(set(actual)):
        raise PipelineError(
            "schema", f"sequence aliases expected={sorted(expected)} actual={actual}"
        )


KEYFRAME_TIMING_PREFIX = "Internal changes:"


def merge_keyframes_into_timing(value: Any) -> int:
    """Append every model-generated keyframe to timing, idempotently."""
    if not isinstance(value, dict) or not isinstance(value.get("clips"), list):
        return 0
    changed = 0
    for clip in value["clips"]:
        if not isinstance(clip, dict):
            continue
        timing = str(clip.get("timing") or "").strip()
        base_timing = timing.split(KEYFRAME_TIMING_PREFIX, 1)[0].rstrip()
        keyframes = [
            str(item).strip()
            for item in clip.get("keyframes") or []
            if str(item).strip()
        ]
        if not keyframes:
            merged = base_timing
        else:
            sentences = " ".join(
                item if item.endswith((".", "!", "?")) else f"{item}."
                for item in keyframes
            )
            merged = f"{base_timing} {KEYFRAME_TIMING_PREFIX} {sentences}".strip()
        if merged != timing:
            clip["timing"] = merged
            changed += 1
    return changed


def validate_sequence_annotation(
    value: Any,
    sequence: Mapping[str, Any],
    expected_clip_ids: Sequence[str] | None = None,
    allowed_numeric_names_extra: Sequence[str] | None = None,
) -> None:
    errors = validate_schema(value, SEQUENCE_SCHEMA)
    if errors:
        raise PipelineError("schema", "; ".join(errors[:20]))
    merge_keyframes_into_timing(value)

    # Keep useful semantic ordinals such as "third scene" or "first loop", but
    # remove wording that falsely claims frame-exact alignment. This is a
    # deterministic softening step, so harmless phrasing does not exhaust the
    # model retries and fail an otherwise valid case.
    for clip in value["clips"]:
        for field in ("function", "timing", "layout"):
            softened = re.sub(
                r"\b(?:exactly|precisely)\b\s*",
                "",
                str(clip.get(field) or ""),
                flags=re.IGNORECASE,
            )
            softened = re.sub(
                r"\b(?:(?:a|an)\s+)?(?:preflight|recovered|synthetic)\s+"
                r"(clip|layer|segment|asset)\b",
                r"another \1",
                softened,
                flags=re.IGNORECASE,
            )
            softened = re.sub(
                r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\s+"
                r"percentage\s+(?:symbols?|signs?)\b",
                "several percentage symbols",
                softened,
                flags=re.IGNORECASE,
            )
            # "One layer of the shot" is an article-like description, not a
            # layer index or an attempt to spell out numeric metadata.
            softened = re.sub(
                r"\bone\s+layer\b",
                "a layer",
                softened,
                flags=re.IGNORECASE,
            )
            softened = re.sub(
                r"\bnested\s+sequence\s+\d+\b",
                "the nested sequence",
                softened,
                flags=re.IGNORECASE,
            )
            clip[field] = re.sub(
                r"\bslide\s+one\b",
                "opening slide",
                softened,
                flags=re.IGNORECASE,
            ).strip()
        for field in ("relations", "effects", "keyframes"):
            clip[field] = [
                re.sub(
                    r"\bslide\s+one\b",
                    "opening slide",
                        re.sub(
                            r"\b(?:exactly|precisely)\b\s*",
                            "",
                            re.sub(
                            r"\b(?:(?:a|an)\s+)?(?:preflight|recovered|synthetic)\s+"
                            r"(clip|layer|segment|asset)\b",
                            r"another \1",
                            str(text),
                                flags=re.IGNORECASE,
                            ),
                            flags=re.IGNORECASE,
                        ),
                    flags=re.IGNORECASE,
                ).strip()
                for text in (clip.get(field) or [])
            ]
    expected_alias = sequence["sequence_alias"]
    if value["sequence_alias"] != expected_alias:
        raise PipelineError(
            "schema", f"sequence alias expected={expected_alias} actual={value['sequence_alias']}"
        )
    allowed_numeric_names = {
        str(item.get("name") or "").strip()
        for item in clip_directory(sequence)
        if str(item.get("name") or "").strip()
    }
    allowed_numeric_names.update(
        str(item).strip()
        for item in (allowed_numeric_names_extra or [])
        if str(item).strip()
    )

    def collect_supplied_names(node: Any) -> None:
        if isinstance(node, Mapping):
            for key, child in node.items():
                normalized_key = str(key).replace("-", "_").lower()
                semantic_name_key = normalized_key in {
                    "name",
                    "sequence_name",
                    "display_name",
                    "match_name",
                    "text",
                    "text_content",
                    "textcontent",
                }
                if semantic_name_key and isinstance(child, str) and child.strip():
                    allowed_numeric_names.add(child.strip())
                    supplied_path = Path(child.strip())
                    stem = supplied_path.stem
                    if supplied_path.suffix and stem and stem != child.strip():
                        allowed_numeric_names.add(stem)
                elif semantic_name_key and isinstance(child, Sequence) and not isinstance(
                    child, (str, bytes, bytearray)
                ):
                    allowed_numeric_names.update(
                        str(item).strip()
                        for item in child
                        if isinstance(item, str) and item.strip()
                    )
                collect_supplied_names(child)
        elif isinstance(node, Sequence) and not isinstance(
            node, (str, bytes, bytearray)
        ):
            for child in node:
                collect_supplied_names(child)

    collect_supplied_names(sequence)
    sequence_name = str(sequence.get("sequence_name") or "").strip()
    if sequence_name:
        allowed_numeric_names.add(sequence_name)
    allowed_numeric_names.update(
        normalized
        for supplied_name in list(allowed_numeric_names)
        for normalized in [
            re.sub(r"[\x00-\x1f\x7f\s]+", " ", supplied_name).strip()
        ]
        if normalized
    )
    for clip in value["clips"]:
        semantic_axes = {
            field: str(clip.get(field) or "").strip()
            for field in ("function", "timing", "layout")
        }
        for field, content in semantic_axes.items():
            if not content:
                raise PipelineError("schema", f"clip {field} must be nonempty")
            max_chars = 1600 if field == "timing" else 320
            if "\n" in content or len(content) > max_chars:
                raise PipelineError(
                    "schema",
                    f"clip {field} exceeds its concise text limit ({max_chars} chars)",
                )
        # Digits embedded in supplied names/IDs (for example Prerender_01.mov) are
        # allowed; standalone numeric metadata is not part of an intent-level label.
        semantic_fields = {
            **{field: [content] for field, content in semantic_axes.items()},
            "relations": clip.get("relations") or [],
            "effects": clip.get("effects") or [],
            "keyframes": clip.get("keyframes") or [],
        }
        for field, texts in semantic_fields.items():
            for text in texts:
                content = str(text)
                if re.search(r"\b(?:exactly|precisely)\b", content, re.IGNORECASE):
                    raise PipelineError(
                        "schema",
                        f"clip {field} uses over-precise alignment language: {text}",
                    )
                if re.search(
                    r"\b(?:preflight|recovered|synthetic)\s+"
                    r"(?:clip|layer|segment|asset)\b",
                    content,
                    re.IGNORECASE,
                ):
                    raise PipelineError(
                        "schema",
                        f"clip {field} infers meaning from an opaque ID prefix: {text}",
                    )
                numeric_check = re.sub(
                    r"\b[23]D\b", "", content, flags=re.IGNORECASE
                )
                for supplied_name in sorted(
                    allowed_numeric_names, key=len, reverse=True
                ):
                    numeric_check = re.sub(
                        re.escape(supplied_name),
                        "",
                        numeric_check,
                        flags=re.IGNORECASE,
                    )
                numeric_check = re.sub(
                    r"\b(?:Title|Transition|Mask|Scene|Shot|Image|Logo|Text|Shape|"
                    r"Gradient|Animation|Effect|Preset)\s+\d+\b",
                    "",
                    numeric_check,
                    flags=re.IGNORECASE,
                )
                numeric_check = re.sub(
                    r"\b(?:first|second|latter)\s+(?:half|part)\b",
                    "",
                    numeric_check,
                    flags=re.IGNORECASE,
                )
                numeric_check = re.sub(
                    r"\b(?:lower|upper)[ -]third\b",
                    "",
                    numeric_check,
                    flags=re.IGNORECASE,
                )
                numeric_units = re.search(
                    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
                    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
                    r"eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
                    r"eighty|ninety|hundred|thousand)"
                    r"(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?\s+"
                    r"(?:seconds?|minutes?|hours?|percent(?:age)?|degrees?|pixels?)\b",
                    numeric_check,
                    flags=re.IGNORECASE,
                )
                numeric_one = re.search(
                    r"\b(?:track|clip|slide|slot|layer|control|corner|placeholder|shot)"
                    r"s?\s+(?:number\s+)?one\b|\bone\s+(?:track|clip|slide|slot|"
                    r"layer|control|corner|placeholder|shot)s?\b",
                    numeric_check,
                    flags=re.IGNORECASE,
                )
                numeric_index = re.search(
                    r"\b(?:video\s+|audio\s+)?(?:track|layer|slot|control|"
                    r"placeholder|shot)\s+(?:number\s+)?(?:\d+|one|two|three|"
                    r"four|five|six|seven|eight|nine|ten)\b",
                    numeric_check,
                    flags=re.IGNORECASE,
                )
                exact_numeric_value = re.search(
                    r"(?:\b(?:to|at|from|value(?:\s+of)?|set\s+to)\s*)"
                    r"-?\d+(?:\.\d+)?\b"
                    r"|\b\d+(?:\.\d+)?\s*(?:s|sec(?:onds?)?|minutes?|hours?|"
                    r"%|percent(?:age)?|degrees?|pixels?|px)\b"
                    r"|\b\d+\s*[-xX×]\s*\d+\b"
                    r"|[\[(]\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?",
                    numeric_check,
                    flags=re.IGNORECASE,
                )
                if (
                    exact_numeric_value
                    or numeric_units
                    or numeric_one
                    or numeric_index
                ):
                    raise PipelineError(
                        "schema",
                        f"clip {field} contains exact numeric metadata: {text}",
                    )
    expected_clips = (
        list(expected_clip_ids)
        if expected_clip_ids is not None
        else [item["clip_id"] for item in clip_directory(sequence)]
    )
    actual_clips = [item["clip_id"] for item in value["clips"]]
    if set(actual_clips) != set(expected_clips) or len(actual_clips) != len(set(actual_clips)):
        raise PipelineError(
            "schema", f"clip IDs expected={expected_clips} actual={actual_clips}"
        )


def stage_state_path(config: Config, case_id: str) -> Path:
    return config.run_root / "state" / f"{case_id}.json"


def update_case_state(config: Config, case_id: str, **changes: Any) -> dict[str, Any]:
    path = stage_state_path(config, case_id)
    if path.is_file():
        try:
            state = read_json(path)
        except PipelineError:
            state = {}
    else:
        state = {}
    clear_keys = {key for key, value in changes.items() if value is None}
    state.update(
        {
            "schema_version": SCHEMA_VERSION,
            "case_id": case_id,
            "updated_at": utc_now(),
            **{key: value for key, value in changes.items() if value is not None},
        }
    )
    for key in clear_keys:
        state.pop(key, None)
    atomic_write_json(path, state)
    return state


def discover_case_inputs(case_id: str, case_dir: Path, work_dir: Path, config: Config) -> dict[str, Any]:
    project_path, project_candidates = choose_project_json(case_dir)
    project = read_json(project_path)
    semantic_project, semantic_source = choose_semantic_project(
        case_dir, project, project_path
    )
    final_renders, render_warnings = discover_final_renders(case_dir, project)
    source_sequences = extract_sequences(project)
    semantic_sequences = extract_sequences(semantic_project)
    sequences, clip_reconciliation = reconcile_source_track_clips(
        semantic_sequences, source_sequences
    )
    assets, asset_warnings = discover_used_assets(case_dir, [project, semantic_project])
    if not clip_reconciliation["source_comparable"]:
        asset_warnings.append("source_project_has_no_extractable_sequence_timeline")
    outline = project_outline(sequences, final_renders)
    semantic_views = {
        "schema_version": SCHEMA_VERSION,
        "geometry_version": "stage2-spatial-evidence-v1",
        "case_id": case_id,
        "sequences": sequences,
    }
    input_manifest = {
        "schema_version": SCHEMA_VERSION,
        "geometry_version": "stage2-spatial-evidence-v1",
        "case_id": case_id,
        "case_dir": str(case_dir),
        "project_json": str(project_path),
        "project_json_sha256": sha256_file(project_path),
        "project_json_candidates": project_candidates,
        "semantic_project_source": semantic_source,
        "clip_reconciliation": clip_reconciliation,
        "final_renders": final_renders,
        "used_assets": assets,
        "warnings": sorted(set(render_warnings + asset_warnings)),
        "discovered_at": utc_now(),
    }
    atomic_write_json(work_dir / "input_manifest.json", input_manifest)
    atomic_write_json(work_dir / "project_outline.json", outline)
    atomic_write_json(work_dir / "sequence_semantic_views.json", semantic_views)
    return {
        "input_manifest": input_manifest,
        "outline": outline,
        "semantic_views": semantic_views,
    }


def prepare_asset_samples(
    assets: Sequence[Mapping[str, Any]], work_dir: Path, config: Config
) -> list[dict[str, Any]]:
    sampled: list[dict[str, Any]] = []
    for asset in assets:
        sample_dir = work_dir / "media" / "assets" / str(asset["sha256"])
        sampled.append(sample_asset(asset, sample_dir, config))
    atomic_write_json(work_dir / "sampled_assets.json", sampled)
    return sampled


def prepare_render_samples(
    renders: Sequence[Mapping[str, Any]], work_dir: Path, config: Config
) -> list[dict[str, Any]]:
    sampled: list[dict[str, Any]] = []
    for render in renders:
        alias_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(render["sequence_alias"]))
        samples, metadata = sample_visual_media(
            Path(str(render["path"])), work_dir / "media" / "renders" / alias_slug,
            "video", 9, config.ffmpeg_timeout,
        )
        # Some VFR renders report a nominal duration beyond their final
        # decodable frame. ffmpeg can exit successfully without creating the
        # last requested JPEG; retain the other valid evidence frames.
        samples = [path for path in samples if path.is_file()]
        if not samples:
            # A one-frame render has no decodable frame after a positive seek.
            first_frame = work_dir / "media" / "renders" / alias_slug / "first_frame.jpg"
            run_command([
                "ffmpeg", "-v", "error", "-i", str(render["path"]),
                "-frames:v", "1", "-vf", "scale=min(1280\\,iw):-2",
                "-q:v", "2", "-y", str(first_frame),
            ], config.ffmpeg_timeout)
            if first_frame.is_file() and first_frame.stat().st_size:
                samples = [first_frame]
                metadata["sample_times_seconds"] = [0.0]
                metadata["sampling_fallback"] = "first_decodable_frame"
        if not samples:
            raise PipelineError(
                "media", f"final render sampling produced no frames: {render['path']}"
            )
        sampled.append(
            {**render, "samples": [str(path) for path in samples], "media_metadata": metadata}
        )
    atomic_write_json(work_dir / "sampled_final_renders.json", sampled)
    return sampled


def caption_one_asset(
    asset: Mapping[str, Any], work_dir: Path, config: Config, token_calls: list[dict[str, Any]]
) -> dict[str, Any]:
    sha = str(asset["sha256"])
    cache_dir = config.run_root / "asset_cache" / sha
    cache_path = cache_dir / "asset_captions.json"
    lock_path = config.run_root / "asset_cache" / ".locks" / f"{sha}.lock"
    metadata = asset.get("media_metadata")
    has_alpha_evidence = (
        isinstance(metadata, dict) and bool(metadata.get("alpha_analysis"))
    )
    contract_version = (
        f"{SCHEMA_VERSION}+alpha-raw-v1" if has_alpha_evidence else SCHEMA_VERSION
    )
    with file_lock(lock_path):
        if cache_path.is_file():
            cached = read_json(cache_path)
            errors = (
                validate_schema(cached.get("caption"), ASSET_SCHEMA)
                if isinstance(cached, dict) else ["not object"]
            )
            if (
                not errors
                and cached.get("sha256") == sha
                and cached.get("contract_version") == contract_version
            ):
                return {**asset, "caption": cached["caption"], "cache_hit": True}
        model_input = {
            "name": asset.get("name"),
            "media_type": asset.get("media_type"),
            "media_metadata": asset.get("media_metadata"),
            "audio_analysis": asset.get("audio_analysis"),
        }
        prompt = asset_prompt(model_input)
        image_paths = [Path(path) for path in asset.get("samples", [])]
        value, usage = model_call(
            prompt, image_paths, f"asset_{sha[:16]}", ASSET_SCHEMA, config,
            work_dir / "requests" / "assets" / sha,
        )
        token_calls.append(usage)
        cached = {
            "schema_version": SCHEMA_VERSION,
            "contract_version": contract_version,
            "sha256": sha,
            "caption": value,
            "created_at": utc_now(),
            "model": config.model,
        }
        atomic_write_json(cache_path, cached)
        return {**asset, "caption": value, "cache_hit": False}


def create_request_packs(
    sampled_assets: Sequence[Mapping[str, Any]],
    sampled_renders: Sequence[Mapping[str, Any]],
    outline: Mapping[str, Any],
    semantic_views: Mapping[str, Any],
    work_dir: Path,
    config: Config,
) -> None:
    request_root = work_dir / "request_packs"
    if request_root.exists():
        shutil.rmtree(request_root)
    asset_placeholders: list[dict[str, Any]] = []
    for asset in sampled_assets:
        model_input = {
            "name": asset.get("name"),
            "media_type": asset.get("media_type"),
            "media_metadata": asset.get("media_metadata"),
            "audio_analysis": asset.get("audio_analysis"),
        }
        packet = request_packet(
            asset_prompt(model_input), [Path(path) for path in asset.get("samples", [])],
            f"asset_{str(asset['sha256'])[:16]}", ASSET_SCHEMA, config,
        )
        atomic_write_json(request_root / "assets" / f"{asset['sha256']}.json", packet)
        asset_placeholders.append(
            {
                "asset_id": asset.get("asset_id"), "name": asset.get("name"),
                "sha256": asset.get("sha256"), "caption": "<asset-caption-stage-output>",
            }
        )
    render_images = [
        Path(path) for render in sampled_renders for path in render.get("samples", [])
    ]
    render_evidence: list[dict[str, Any]] = []
    image_cursor = 1
    for render in sampled_renders:
        count = len(render.get("samples", []))
        render_evidence.append(
            {
                "sequence_alias": render["sequence_alias"],
                "sequence_name": render.get("sequence_name"),
                "image_indices": list(range(image_cursor, image_cursor + count)),
                "media_metadata": render.get("media_metadata"),
            }
        )
        image_cursor += count
    atomic_write_json(
        request_root / "project.json",
        request_packet(
            project_prompt(outline, asset_placeholders, render_evidence), render_images,
            "project_annotation", PROJECT_SCHEMA, config,
        ),
    )
    project_placeholder = {
        "project_summary": "<stage-1-output>",
        "sequence_roles": [
            {
                "sequence_alias": item["sequence_alias"],
                "sequence_name": item.get("sequence_name"),
                "role": "<stage-1-output>",
            }
            for item in outline.get("sequences", [])
        ],
    }
    for sequence in semantic_views.get("sequences", []):
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", sequence["sequence_alias"])
        reduced_project, relevant_assets = relevant_sequence_context(
            sequence, semantic_views.get("sequences", []), project_placeholder,
            asset_placeholders,
        )
        for packet in sequence_annotation_packets(sequence):
            chunk = int(packet["chunk_index"])
            atomic_write_json(
                request_root / "sequences" / f"{slug}.chunk-{chunk:03d}.json",
                request_packet(
                    sequence_prompt(packet, reduced_project, relevant_assets), [],
                    f"sequence_{slug}_chunk_{chunk}", SEQUENCE_SCHEMA, config,
                ),
            )
    packets = [read_json(path) for path in sorted(request_root.rglob("*.json"))]
    input_values = [packet.get("input_text_tokens") for packet in packets]
    preview = {
        "schema_version": SCHEMA_VERSION,
        "status": "planned_calls_only",
        "call_count": len(packets),
        "input_text_tokens": (
            sum(int(value) for value in input_values)
            if input_values and all(value is not None for value in input_values) else None
        ),
        "output_text_tokens": None,
        "image_count": sum(int(packet.get("image_count") or 0) for packet in packets),
        "visual_tokens": None,
        "audio_tokens": None,
        "tokenizer": next(
            (packet.get("tokenizer") for packet in packets if packet.get("tokenizer")), None
        ),
        "note": "No model call was made; output and modality token usage are unknown.",
    }
    atomic_write_json(work_dir / "token_report.preview.json", preview)


def aggregate_token_report(calls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def sum_known(key: str) -> int | None:
        values = [item.get(key) for item in calls]
        if not values or any(value is None for value in values):
            return None
        return sum(int(value) for value in values)

    return {
        "schema_version": SCHEMA_VERSION,
        "calls": list(calls),
        "totals": {
            "input_text_tokens": sum_known("input_text_tokens"),
            "output_text_tokens": sum_known("output_text_tokens"),
            "image_count": sum(int(item.get("image_count") or 0) for item in calls),
            "visual_tokens": None,
            "audio_tokens": None,
        },
        "note": "visual/audio tokens are unknown unless explicitly reported by the backend",
    }


COMPLETE_FILES = (
    "input_manifest.json",
    "asset_captions.json",
    "project_outline.json",
    "project_annotation.json",
    "sequence_semantic_views.json",
    "sequence_annotations.json",
    "token_report.json",
    "status.json",
)


def source_clip_coverage_report(case_output: Path) -> dict[str, Any]:
    """Compare final semantic clips against the independent preflight timeline."""
    manifest = read_json(case_output / "input_manifest.json")
    semantic = read_json(case_output / "sequence_semantic_views.json")
    annotations = read_json(case_output / "sequence_annotations.json")
    project_path = Path(str(manifest["project_json"]))
    source_sequences = extract_sequences(read_json(project_path))
    semantic_sequences = semantic.get("sequences", [])
    annotation_by_alias = {
        str(item["sequence_alias"]): item for item in annotations.get("sequences", [])
    }
    missing: list[dict[str, Any]] = []
    extra: list[dict[str, Any]] = []
    source_count = sum(
        len(track_clip_inventory(item["view"])) for item in source_sequences
        if isinstance(item.get("view"), dict)
    )
    semantic_count = sum(
        len(track_clip_inventory(item["view"])) for item in semantic_sequences
        if isinstance(item.get("view"), dict)
    )
    sequence_pairs, source_only, semantic_only = pair_source_semantic_sequences(
        source_sequences, semantic_sequences
    )
    for source_sequence, semantic_sequence, pair_kind in sequence_pairs:
        source_missing, semantic_extra, _ = match_track_clip_records(
            track_clip_inventory(source_sequence.get("view", {})),
            track_clip_inventory(semantic_sequence.get("view", {})),
        )
        for item in source_missing:
            missing.append(
                {
                    "source_sequence_alias": source_sequence["sequence_alias"],
                    "sequence_alias": semantic_sequence["sequence_alias"],
                    "pair_kind": pair_kind,
                    **json.loads(item["signature"]),
                }
            )
        for item in semantic_extra:
            extra.append(
                {
                    "source_sequence_alias": source_sequence["sequence_alias"],
                    "sequence_alias": semantic_sequence["sequence_alias"],
                    "pair_kind": pair_kind,
                    **json.loads(item["signature"]),
                }
            )
    for source_sequence in source_only:
        for item in track_clip_inventory(source_sequence.get("view", {})):
            missing.append(
                {
                    "source_sequence_alias": source_sequence["sequence_alias"],
                    "sequence_alias": None,
                    "pair_kind": "unmatched_source_sequence",
                    **json.loads(item["signature"]),
                }
            )
    for semantic_sequence in semantic_only:
        for item in track_clip_inventory(semantic_sequence.get("view", {})):
            extra.append(
                {
                    "source_sequence_alias": None,
                    "sequence_alias": semantic_sequence["sequence_alias"],
                    "pair_kind": "unmatched_semantic_sequence",
                    **json.loads(item["signature"]),
                }
            )
    labeled_clip_count = sum(
        len(item.get("clips", [])) for item in annotation_by_alias.values()
    )
    source_comparable = source_count > 0
    return {
        "project_json": str(project_path),
        "source_comparable": source_comparable,
        "source_sequence_count": len(source_sequences),
        "semantic_sequence_count": len(semantic_sequences),
        "source_track_clip_count": source_count,
        "semantic_track_clip_count": semantic_count,
        "labeled_clip_count": labeled_clip_count,
        "missing_from_semantic": missing,
        "extra_in_semantic": extra,
        "valid": (
            labeled_clip_count == semantic_count
            and (
                not source_comparable
                or not missing
            )
        ),
    }


def semantic_asset_coverage_report(case_output: Path) -> dict[str, Any]:
    """Derive resolvable external assets from semantic clips, independent of manifest."""
    manifest = read_json(case_output / "input_manifest.json")
    semantic = read_json(case_output / "sequence_semantic_views.json")
    captions = read_json(case_output / "asset_captions.json")
    case_dir = Path(str(manifest["case_dir"]))
    semantic_assets, warnings = discover_used_assets(case_dir, semantic)
    semantic_hashes = {str(item["sha256"]) for item in semantic_assets}
    manifest_hashes = {
        str(item["sha256"]) for item in manifest.get("used_assets", [])
    }
    caption_hashes = {
        str(item["sha256"]) for item in captions if isinstance(item, dict)
    }
    return {
        "semantic_assets": semantic_assets,
        "warnings": warnings,
        "semantic_asset_count": len(semantic_hashes),
        "manifest_asset_count": len(manifest_hashes),
        "caption_asset_count": len(caption_hashes),
        "missing_from_manifest": sorted(semantic_hashes - manifest_hashes),
        "missing_from_captions": sorted(semantic_hashes - caption_hashes),
        "manifest_missing_from_captions": sorted(manifest_hashes - caption_hashes),
        "caption_extras": sorted(caption_hashes - manifest_hashes),
    }


def validate_complete_case(case_output: Path) -> list[str]:
    errors: list[str] = []
    for name in COMPLETE_FILES:
        if not (case_output / name).is_file():
            errors.append(f"missing {name}")
    if errors:
        return errors
    try:
        outline = read_json(case_output / "project_outline.json")
        project = read_json(case_output / "project_annotation.json")
        semantic = read_json(case_output / "sequence_semantic_views.json")
        sequence_annotations = read_json(case_output / "sequence_annotations.json")
        status = read_json(case_output / "status.json")
        validate_project_annotation(project, outline)
        annotations_by_alias = {
            item.get("sequence_alias"): item
            for item in sequence_annotations.get("sequences", [])
            if isinstance(item, dict)
        }
        expected_aliases: set[str] = set()
        for sequence in semantic.get("sequences", []):
            alias = sequence["sequence_alias"]
            expected_aliases.add(alias)
            if alias not in annotations_by_alias:
                errors.append(f"missing sequence annotation {alias}")
            else:
                validate_sequence_annotation(annotations_by_alias[alias], sequence)
        if set(annotations_by_alias) != expected_aliases:
            errors.append("sequence annotation aliases differ from semantic views")
        source_coverage = source_clip_coverage_report(case_output)
        if not source_coverage["valid"]:
            errors.append(
                "source/semantic/stage2 clip coverage differs: "
                f"source={source_coverage['source_track_clip_count']} "
                f"semantic={source_coverage['semantic_track_clip_count']} "
                f"labeled={source_coverage['labeled_clip_count']} "
                f"missing={len(source_coverage['missing_from_semantic'])} "
                f"extra={len(source_coverage['extra_in_semantic'])}"
            )
        asset_coverage = semantic_asset_coverage_report(case_output)
        if asset_coverage["missing_from_manifest"]:
            errors.append(
                "semantic assets missing from manifest: "
                + ",".join(asset_coverage["missing_from_manifest"])
            )
        if asset_coverage["manifest_missing_from_captions"]:
            errors.append(
                "manifest assets missing captions: "
                + ",".join(asset_coverage["manifest_missing_from_captions"])
            )
        if status.get("status") != "complete":
            errors.append("status is not complete")
    except (PipelineError, KeyError, TypeError) as exc:
        errors.append(str(exc))
    return errors


def commit_case(work_dir: Path, case_output: Path) -> None:
    errors = []
    for name in COMPLETE_FILES:
        if not (work_dir / name).is_file():
            errors.append(name)
    if errors:
        raise PipelineError("commit", f"cannot commit; missing files: {errors}")
    case_output.parent.mkdir(parents=True, exist_ok=True)
    temp_output = case_output.parent / f".{case_output.name}.commit-{os.getpid()}"
    if temp_output.exists():
        shutil.rmtree(temp_output)
    temp_output.mkdir()
    try:
        for name in COMPLETE_FILES:
            shutil.copy2(work_dir / name, temp_output / name)
        validation_errors = validate_complete_case(temp_output)
        if validation_errors:
            raise PipelineError("commit", "; ".join(validation_errors))
        if case_output.exists():
            existing_errors = validate_complete_case(case_output)
            if not existing_errors:
                shutil.rmtree(temp_output)
                return
            quarantine = case_output.parent / f".{case_output.name}.invalid-{int(time.time())}"
            os.replace(case_output, quarantine)
        os.replace(temp_output, case_output)
    finally:
        if temp_output.exists():
            shutil.rmtree(temp_output)


def run_model_stages(
    sampled_assets: Sequence[Mapping[str, Any]],
    sampled_renders: Sequence[Mapping[str, Any]],
    outline: Mapping[str, Any],
    semantic_views: Mapping[str, Any],
    work_dir: Path,
    config: Config,
) -> None:
    token_path = work_dir / "token_calls.json"
    token_calls = read_json(token_path) if token_path.is_file() else []
    if not isinstance(token_calls, list):
        token_calls = []

    asset_output_path = work_dir / "asset_captions.json"
    asset_captions = read_json(asset_output_path) if asset_output_path.is_file() else []
    if not isinstance(asset_captions, list):
        asset_captions = []
    completed_assets = {
        item.get("sha256"): item
        for item in asset_captions
        if isinstance(item, dict) and item.get("sha256")
    }
    new_asset_names = {
        str(asset.get("name"))
        for asset in sampled_assets
        if asset.get("sha256") not in completed_assets and asset.get("name")
    }
    invalidate_asset_dependent_outputs(work_dir, semantic_views, new_asset_names)
    for asset in sampled_assets:
        sha = asset["sha256"]
        if sha not in completed_assets:
            completed_assets[sha] = caption_one_asset(asset, work_dir, config, token_calls)
            asset_captions = [completed_assets[key] for key in sorted(completed_assets)]
            atomic_write_json(token_path, token_calls)
            atomic_write_json(asset_output_path, asset_captions)
    asset_captions = [completed_assets[key] for key in sorted(completed_assets)]
    # An empty caption list is still a required, schema-valid stage artifact.
    if not asset_output_path.is_file():
        atomic_write_json(asset_output_path, asset_captions)

    project_output_path = work_dir / "project_annotation.json"
    if project_output_path.is_file():
        project_annotation = read_json(project_output_path)
        validate_project_annotation(project_annotation, outline)
    else:
        render_images = [
            Path(path) for render in sampled_renders for path in render.get("samples", [])
        ]
        render_evidence: list[dict[str, Any]] = []
        image_cursor = 1
        for render in sampled_renders:
            count = len(render.get("samples", []))
            render_evidence.append(
                {
                    "sequence_alias": render["sequence_alias"],
                    "sequence_name": render.get("sequence_name"),
                    "image_indices": list(range(image_cursor, image_cursor + count)),
                    "media_metadata": render.get("media_metadata"),
                }
            )
            image_cursor += count
        prompt = project_prompt(outline, asset_captions, render_evidence)
        project_annotation, usage = model_call(
            prompt, render_images, "project_annotation", PROJECT_SCHEMA, config,
            work_dir / "requests" / "project",
        )
        validate_project_annotation(project_annotation, outline)
        token_calls.append(usage)
        atomic_write_json(token_path, token_calls)
        atomic_write_json(project_output_path, project_annotation)

    partial_path = work_dir / "sequence_annotations.partial.json"
    partial = read_json(partial_path) if partial_path.is_file() else {"sequences": []}
    if not isinstance(partial, dict) or not isinstance(partial.get("sequences"), list):
        partial = {"sequences": []}
    completed = {
        item.get("sequence_alias"): item
        for item in partial["sequences"]
        if isinstance(item, dict) and item.get("sequence_alias")
    }
    for sequence in semantic_views.get("sequences", []):
        alias = sequence["sequence_alias"]
        if alias in completed:
            try:
                validate_sequence_annotation(completed[alias], sequence)
            except PipelineError:
                del completed[alias]
            else:
                continue
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", alias)
        reduced_project, relevant_assets = relevant_sequence_context(
            sequence, semantic_views.get("sequences", []), project_annotation,
            asset_captions,
        )
        merged_clips: list[dict[str, Any]] = []
        merged_uncertainties: list[str] = []
        for packet in sequence_annotation_packets(sequence):
            chunk = int(packet["chunk_index"])
            schema_name = f"sequence_{slug}_chunk_{chunk}"
            receipt_path = (
                work_dir / "sequence_chunks" / slug / f"chunk-{chunk:03d}.json"
            )
            receipt_valid = False
            if receipt_path.is_file():
                receipt = read_json(receipt_path)
                annotation = receipt["annotation"]
                usage = receipt["usage"]
                try:
                    validate_sequence_annotation(
                        annotation, sequence, packet["annotation_scope_clip_ids"]
                    )
                except PipelineError:
                    receipt_valid = False
                else:
                    receipt_valid = True
            if not receipt_valid:
                prompt = sequence_prompt(packet, reduced_project, relevant_assets)
                annotation, usage = model_call(
                    prompt, [], schema_name, SEQUENCE_SCHEMA, config,
                    work_dir / "requests" / "sequences" / slug / f"chunk-{chunk:03d}",
                )
                atomic_write_json(
                    receipt_path, {"annotation": annotation, "usage": usage}
                )
            validate_sequence_annotation(
                annotation, sequence, packet["annotation_scope_clip_ids"]
            )
            merged_clips.extend(annotation["clips"])
            merged_uncertainties.extend(annotation["uncertainties"])
            usage_key = (usage.get("schema_name"), usage.get("called_at"))
            if not any(
                (item.get("schema_name"), item.get("called_at")) == usage_key
                for item in token_calls
            ):
                token_calls.append(usage)
            atomic_write_json(token_path, token_calls)
        merged = {
            "sequence_alias": alias,
            "clips": merged_clips,
            "uncertainties": list(dict.fromkeys(merged_uncertainties)),
        }
        validate_sequence_annotation(merged, sequence)
        completed[alias] = merged
        partial = {
            "schema_version": SCHEMA_VERSION,
            "sequences": [completed[key] for key in sorted(completed)],
        }
        atomic_write_json(partial_path, partial)
        atomic_write_json(token_path, token_calls)

    final_sequences = {
        "schema_version": SCHEMA_VERSION,
        "sequences": [completed[key] for key in sorted(completed)],
    }
    atomic_write_json(work_dir / "sequence_annotations.json", final_sequences)
    atomic_write_json(work_dir / "token_report.json", aggregate_token_report(token_calls))


def process_case(case_id: str, config: Config, *, prepare_only: bool = False) -> dict[str, Any]:
    case_output = config.run_root / "cases" / case_id
    if case_output.is_dir() and not validate_complete_case(case_output):
        return {"case_id": case_id, "status": "skipped_complete", "path": str(case_output)}
    case_lock = config.run_root / "locks" / f"{case_id}.lock"
    with file_lock(case_lock):
        if case_output.is_dir() and not validate_complete_case(case_output):
            return {"case_id": case_id, "status": "skipped_complete", "path": str(case_output)}
        case_dir, warnings = case_directory(config.data_root, case_id)
        if case_dir is None:
            raise PipelineError("discovery", f"case directory unavailable: {warnings}")
        work_dir = config.run_root / "work" / case_id
        work_dir.mkdir(parents=True, exist_ok=True)
        update_case_state(
            config, case_id, status="running", stage="discovery", warnings=warnings,
            attempt=None, error=None,
        )
        discovered = discover_case_inputs(case_id, case_dir, work_dir, config)
        update_case_state(config, case_id, status="running", stage="media_sampling")
        sampled_assets = prepare_asset_samples(
            discovered["input_manifest"]["used_assets"], work_dir, config
        )
        sampled_renders = prepare_render_samples(
            discovered["input_manifest"]["final_renders"], work_dir, config
        )
        create_request_packs(
            sampled_assets, sampled_renders, discovered["outline"],
            discovered["semantic_views"], work_dir, config,
        )
        if prepare_only or config.backend == "none":
            state = update_case_state(
                config, case_id, status="prepared", stage="request_packs_ready",
                request_pack_path=str(work_dir / "request_packs"),
            )
            atomic_write_json(work_dir / "status.json", state)
            return {"case_id": case_id, "status": "prepared", "path": str(work_dir)}

        update_case_state(config, case_id, status="running", stage="model_annotation")
        run_model_stages(
            sampled_assets, sampled_renders, discovered["outline"],
            discovered["semantic_views"], work_dir, config,
        )
        state = update_case_state(
            config, case_id, status="complete", stage="complete",
            output_path=str(case_output), attempt=None, error=None,
        )
        atomic_write_json(work_dir / "status.json", state)
        commit_case(work_dir, case_output)
        return {"case_id": case_id, "status": "complete", "path": str(case_output)}


def process_with_retries(case_id: str, config: Config, *, prepare_only: bool = False) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, config.max_retries + 1):
        try:
            return process_case(case_id, config, prepare_only=prepare_only)
        except Exception as exc:  # noqa: BLE001 - boundary records all failures
            last_error = exc
            stage = exc.stage if isinstance(exc, PipelineError) else "unexpected"
            record = {
                "schema_version": SCHEMA_VERSION,
                "case_id": case_id,
                "attempt": attempt,
                "stage": stage,
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(limit=12),
                "timestamp": utc_now(),
            }
            append_jsonl_locked(config.run_root / "errors.jsonl", record)
            update_case_state(
                config, case_id, status="retrying" if attempt < config.max_retries else "failed",
                stage=stage, attempt=attempt, error=str(exc),
            )
            if attempt < config.max_retries:
                time.sleep(min(2 ** (attempt - 1), 30))
    assert last_error is not None
    return {
        "case_id": case_id,
        "status": "failed",
        "error": str(last_error),
        "path": str(config.run_root / "work" / case_id),
    }


def machine_snapshot() -> dict[str, Any]:
    memory_kib = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                memory_kib = int(line.split()[1])
                break
    except (OSError, ValueError):
        pass
    codex_login = None
    codex = shutil.which("codex")
    if codex:
        try:
            completed = subprocess.run(
                [codex, "login", "status"], capture_output=True, text=True, timeout=20
            )
            codex_login = {
                "returncode": completed.returncode,
                "status": (completed.stdout or completed.stderr).strip(),
            }
        except subprocess.SubprocessError as exc:
            codex_login = {"error": type(exc).__name__}
    _, tokenizer = token_count("tokenizer probe", DEFAULT_MODEL)
    return {
        "cpu_count": os.cpu_count(),
        "memory_total_bytes": memory_kib * 1024 if memory_kib else None,
        "executables": {
            name: shutil.which(name)
            for name in ("python", "ffmpeg", "ffprobe", "codex", "npu-smi")
        },
        "credentials_present": {
            "ANNOTATION_API_KEY": bool(os.environ.get("ANNOTATION_API_KEY")),
            "OPENAI_API_KEY": bool(os.environ.get("OPENAI_API_KEY")),
            "ANNOTATION_BASE_URL": bool(os.environ.get("ANNOTATION_BASE_URL")),
            "ANNOTATION_COMMAND_JSON": bool(os.environ.get("ANNOTATION_COMMAND_JSON")),
        },
        "codex_login": codex_login,
        "tiktoken_encoding": tokenizer,
        "recommended_workers": 2,
        "recommendation_reason": (
            "Model requests dominate cost; begin with 2 case workers and raise only after "
            "observing API rate limits, ffmpeg load, and output validation success."
        ),
    }


def scan_existing_annotation_code(training_root: Path) -> list[dict[str, Any]]:
    patterns = re.compile(
        r"asset_captions|sequence_semantic_views|annotation_trial|gpt-5\.6|"
        r"responses\.create|codex\s+exec",
        re.I,
    )
    matches: list[dict[str, Any]] = []
    excluded = {
        ".git", ".venv", ".venvs", "outputs", "wandb", "__pycache__",
        "node_modules", "semantic_case_annotation_runs",
    }
    inspected = 0
    for root, dirs, files in os.walk(training_root):
        dirs[:] = [name for name in dirs if name not in excluded]
        for filename in files:
            if Path(filename).suffix.lower() not in {".py", ".sh", ".md"}:
                continue
            path = Path(root) / filename
            if path == Path(__file__):
                continue
            inspected += 1
            if inspected > 20_000:
                return matches + [{"warning": "scan_stopped_after_20000_files"}]
            try:
                if path.stat().st_size > 2_000_000:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            found = sorted({match.group(0) for match in patterns.finditer(text)})
            if found:
                matches.append({"path": str(path), "terms": found})
                if len(matches) >= 200:
                    return matches + [{"warning": "matches_truncated_at_200"}]
    return matches


def inspect_sample_artifacts(sample_case_dir: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"case_dir": str(sample_case_dir), "artifacts": []}
    for directory_name in ("annotation_trial", "annotation_trial_with_asset_captions"):
        directory = sample_case_dir / directory_name
        record: dict[str, Any] = {
            "directory": str(directory),
            "exists": directory.is_dir(),
            "files": [],
        }
        if directory.is_dir():
            for path in sorted(directory.glob("*.json")):
                item: dict[str, Any] = {"name": path.name, "size_bytes": path.stat().st_size}
                try:
                    value = read_json(path)
                    item["top_level_type"] = type(value).__name__
                    item["top_level_keys"] = sorted(value) if isinstance(value, dict) else None
                except PipelineError as exc:
                    item["error"] = str(exc)
                record["files"].append(item)
        result["artifacts"].append(record)
    return result


def audit_command(config: Config) -> dict[str, Any]:
    train = read_ids(config.train_ids)
    validation = read_ids(config.validation_ids)
    overlap = sorted(set(train) & set(validation))
    problems: list[str] = []
    if len(train) != config.expected_train_count:
        problems.append(f"train_count={len(train)} expected={config.expected_train_count}")
    if len(validation) != config.expected_validation_count:
        problems.append(
            f"validation_count={len(validation)} expected={config.expected_validation_count}"
        )
    if overlap:
        problems.append(f"split_overlap_count={len(overlap)}")
    missing_train: list[str] = []
    nonstandard_train: list[dict[str, Any]] = []
    for case_id in train:
        directory, warnings = case_directory(config.data_root, case_id)
        if directory is None:
            missing_train.append(case_id)
        elif warnings:
            nonstandard_train.append(
                {"case_id": case_id, "case_dir": str(directory), "warnings": warnings}
            )
    missing_validation: list[str] = []
    nonstandard_validation: list[dict[str, Any]] = []
    for case_id in validation:
        directory, warnings = case_directory(config.data_root, case_id)
        if directory is None:
            missing_validation.append(case_id)
        elif warnings:
            nonstandard_validation.append(
                {"case_id": case_id, "case_dir": str(directory), "warnings": warnings}
            )
    if missing_train:
        problems.append(f"missing_train_case_dirs={len(missing_train)}")
    if missing_validation:
        problems.append(f"missing_validation_case_dirs={len(missing_validation)}")
    report = {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now(),
        "authoritative_inputs": {
            "train_ids": str(config.train_ids),
            "validation_ids": str(config.validation_ids),
            "selection_summary": str(config.selection_summary),
            "data_root": str(config.data_root),
        },
        "id_file_format": "one non-empty case ID per line; UTF-8/UTF-8-BOM accepted",
        "counts": {
            "train": len(train),
            "validation": len(validation),
            "overlap": len(overlap),
            "train_case_dirs_found": len(train) - len(missing_train),
            "validation_case_dirs_found": len(validation) - len(missing_validation),
        },
        "case_directory_rule": "<case_id>_training_dataset; unique <case_id>* fallback is audited",
        "project_json_rule": (
            "prefer pipeline/_preflight_export.json; otherwise score project/preflight JSON "
            "candidates and record every candidate"
        ),
        "final_render_rule": (
            "all rendered sequences explicitly inside an Export bin; otherwise only the "
            "build_summary topLevelSequence; manifest full exports are availability evidence"
        ),
        "source_asset_rule": (
            "only non-sequence timeline references with external media extensions; resolve "
            "from build_summary primaryProject/extracted and sibling motion_array_download"
        ),
        "missing_train_case_ids": missing_train,
        "missing_validation_case_ids": missing_validation,
        "nonstandard_train_cases": nonstandard_train,
        "nonstandard_validation_cases": nonstandard_validation,
        "selection_summary_exists": config.selection_summary.is_file(),
        "existing_annotation_code": scan_existing_annotation_code(config.train_ids.parent.parent),
        "sample_268445": inspect_sample_artifacts(
            config.data_root / "268445_training_dataset"
        ),
        "machine": machine_snapshot(),
        "problems": problems,
    }
    config.run_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(config.run_root / "audit_report.json", report)
    return report


def prepare_command(config: Config) -> dict[str, Any]:
    train, validation, base_report = validate_id_populations(config)
    selected_train = fixed_train_sample(train, config.seed, config.train_sample_size)
    selected_path = config.run_root / "selected_train_100.case_ids.txt"
    selected_text = "".join(f"{case_id}\n" for case_id in selected_train)
    if selected_path.is_file() and selected_path.read_text(encoding="utf-8") != selected_text:
        raise PipelineError(
            "prepare", f"existing fixed selection differs; refusing to overwrite {selected_path}"
        )
    atomic_write_text(selected_path, selected_text)
    rows: list[dict[str, Any]] = []
    for split, ids in (("train", selected_train), ("validation", sorted(validation))):
        for case_id in ids:
            directory, warnings = case_directory(config.data_root, case_id)
            rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "case_id": case_id,
                    "split": split,
                    "selection_seed": config.seed if split == "train" else None,
                    "case_dir": str(directory) if directory else None,
                    "discovery_status": "found" if directory else "missing_or_ambiguous",
                    "warnings": warnings,
                }
            )
    manifest_path = config.run_root / "all_160.manifest.jsonl"
    manifest_text = "".join(canonical_json(row) + "\n" for row in rows)
    if manifest_path.is_file() and manifest_path.read_text(encoding="utf-8") != manifest_text:
        raise PipelineError(
            "prepare", f"existing manifest differs; refusing to overwrite {manifest_path}"
        )
    atomic_write_text(manifest_path, manifest_text)
    metadata = {
        **base_report,
        "selection_seed": config.seed,
        "selected_train_count": len(selected_train),
        "selected_validation_count": len(validation),
        "manifest_count": len(rows),
        "selected_train_sha256": hashlib.sha256(selected_text.encode()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_text.encode()).hexdigest(),
        "selected_train_path": str(selected_path),
        "manifest_path": str(manifest_path),
    }
    atomic_write_json(config.run_root / "selection_metadata.json", metadata)
    return metadata


def load_manifest(config: Config) -> list[dict[str, Any]]:
    path = config.run_root / "all_160.manifest.jsonl"
    if not path.is_file():
        prepare_command(config)
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PipelineError("manifest", f"invalid JSON at {path}:{line_no}") from exc
        rows.append(row)
    if len(rows) != 160:
        raise PipelineError("manifest", f"expected 160 rows, found {len(rows)}")
    return rows


def reset_stale_case_states(case_ids: Sequence[str], config: Config) -> None:
    for case_id in case_ids:
        state_path = stage_state_path(config, case_id)
        if not state_path.is_file():
            continue
        try:
            state = read_json(state_path)
        except PipelineError:
            continue
        if state.get("status") in {"running", "retrying"}:
            update_case_state(
                config, case_id, status="not_started", stage="queued_after_restart",
                attempt=None, error=None,
            )


def run_cases(
    case_ids: Sequence[str], config: Config, workers: int, *, prepare_only: bool
) -> list[dict[str, Any]]:
    config.run_root.mkdir(parents=True, exist_ok=True)
    reset_stale_case_states(case_ids, config)
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(process_with_retries, case_id, config, prepare_only=prepare_only): case_id
            for case_id in case_ids
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            append_jsonl_locked(config.run_root / "run_events.jsonl", {**result, "at": utc_now()})
            print(canonical_json(result), flush=True)
    return sorted(results, key=lambda item: item["case_id"])


def validate_run(config: Config, allow_prepared: bool) -> dict[str, Any]:
    rows = load_manifest(config)
    statuses: dict[str, int] = {}
    errors: dict[str, list[str]] = {}
    for row in rows:
        case_id = row["case_id"]
        case_output = config.run_root / "cases" / case_id
        if case_output.is_dir():
            case_errors = validate_complete_case(case_output)
            status = "complete" if not case_errors else "invalid_complete"
            if case_errors:
                errors[case_id] = case_errors
        else:
            state_path = stage_state_path(config, case_id)
            state = read_json(state_path) if state_path.is_file() else {}
            status = str(state.get("status") or "not_started")
            if status == "prepared" and not allow_prepared:
                errors[case_id] = ["prepared only; model annotation not complete"]
        statuses[status] = statuses.get(status, 0) + 1
    report = {
        "schema_version": SCHEMA_VERSION,
        "validated_at": utc_now(),
        "manifest_count": len(rows),
        "statuses": statuses,
        "error_case_count": len(errors),
        "errors": errors,
        "allow_prepared": allow_prepared,
    }
    atomic_write_json(config.run_root / "validation_report.json", report)
    return report


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--train-ids", type=Path, default=TRAIN_IDS)
    parser.add_argument("--validation-ids", type=Path, default=VALIDATION_IDS)
    parser.add_argument("--selection-summary", type=Path, default=SELECTION_SUMMARY)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--model", default=os.environ.get("ANNOTATION_MODEL", DEFAULT_MODEL))
    parser.add_argument("--reasoning-effort", default="high")


def config_from_args(args: argparse.Namespace) -> Config:
    return Config(
        train_ids=args.train_ids,
        validation_ids=args.validation_ids,
        selection_summary=args.selection_summary,
        data_root=args.data_root,
        run_root=args.run_root,
        seed=args.seed,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        backend=getattr(args, "backend", "none"),
        max_retries=getattr(args, "max_retries", 3),
        ffmpeg_timeout=getattr(args, "ffmpeg_timeout", 180),
        model_timeout=getattr(args, "model_timeout", 900),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit", help="audit IDs, data, scripts and machine")
    add_common_arguments(audit)
    prepare = subparsers.add_parser("prepare", help="freeze train-100 and 160 manifest")
    add_common_arguments(prepare)

    smoke = subparsers.add_parser("smoke", help="sample media and build 1-3 request packs")
    add_common_arguments(smoke)
    smoke.add_argument("--case-ids", nargs="+", required=True)
    smoke.add_argument(
        "--backend", choices=("none", "codex", "responses", "command"), default="none"
    )
    smoke.add_argument("--workers", type=int, default=1)
    smoke.add_argument("--max-retries", type=int, default=1)
    smoke.add_argument("--ffmpeg-timeout", type=int, default=180)
    smoke.add_argument("--model-timeout", type=int, default=900)

    run = subparsers.add_parser("run", help="run recoverable model annotation")
    add_common_arguments(run)
    run.add_argument("--backend", choices=("codex", "responses", "command"), required=True)
    run.add_argument("--workers", type=int, default=2)
    run.add_argument("--max-retries", type=int, default=3)
    run.add_argument("--ffmpeg-timeout", type=int, default=180)
    run.add_argument("--model-timeout", type=int, default=900)
    run.add_argument("--split", choices=("all", "train", "validation"), default="all")
    run.add_argument("--case-ids", nargs="*")

    validate = subparsers.add_parser("validate", help="validate manifest and outputs")
    add_common_arguments(validate)
    validate.add_argument("--allow-prepared", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = config_from_args(args)
    try:
        if args.command == "audit":
            result = audit_command(config)
        elif args.command == "prepare":
            result = prepare_command(config)
        elif args.command == "smoke":
            if len(args.case_ids) > 3:
                raise PipelineError("smoke", "smoke accepts at most 3 case IDs")
            result = {
                "results": run_cases(
                    args.case_ids, config, args.workers,
                    prepare_only=(args.backend == "none"),
                )
            }
        elif args.command == "run":
            manifest = load_manifest(config)
            allowed = {
                row["case_id"]
                for row in manifest
                if args.split == "all" or row["split"] == args.split
            }
            if args.case_ids:
                requested = set(args.case_ids)
                outside = sorted(requested - allowed)
                if outside:
                    raise PipelineError(
                        "run", f"requested IDs are outside the selected manifest/split: {outside}"
                    )
                selected_ids = sorted(requested)
            else:
                selected_ids = sorted(allowed)
            result = {
                "requested_count": len(selected_ids),
                "results": run_cases(
                    selected_ids, config, args.workers, prepare_only=False
                ),
            }
        elif args.command == "validate":
            result = validate_run(config, args.allow_prepared)
        else:
            parser.error(f"unknown command {args.command}")
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except PipelineError as exc:
        print(
            json.dumps(
                {"status": "error", "stage": exc.stage, "message": str(exc)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

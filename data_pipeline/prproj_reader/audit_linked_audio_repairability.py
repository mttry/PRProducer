#!/usr/bin/env python3
"""Audit whether existing linked-audio reverse renders can be repaired without Premiere."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prproj_reverse_steps_to_video import (  # type: ignore
    compute_post_delete_effective_range,
    count_sequence_clips_excluding,
    intersect_time_ranges,
    normalize_time_range,
    removed_entity_aliases_from_reverse_step,
)


DEFAULT_DATASET_ROOT = Path(os.environ.get("PRPRODUCER_CREATIVEPR_ROOT", "data/creativepr"))
DEFAULT_DOWNLOAD_ROOT = Path(os.environ.get("PRPRODUCER_CREATIVEPR_SOURCE_ROOT", "data/creativepr_sources"))
DEFAULT_SILENT_MAX_VOLUME_DB = -80.0
DEFAULT_SELECTED_CASE_IDS = Path(
    "outputs/"
    "overfit_diff_rendered_full_v7p5k_a7p5k_t7p5k_64f_repaired_gtonly_pruned328_compactnoise_textslim_p4_easy100/"
    "selected_case_ids.json"
)

IMAGE_EXTENSIONS = {
    ".ai",
    ".bmp",
    ".gif",
    ".jpeg",
    ".jpg",
    ".png",
    ".psb",
    ".psd",
    ".svg",
    ".tga",
    ".tif",
    ".tiff",
    ".webp",
}


@dataclass(frozen=True)
class AudioStatus:
    value: str
    reason: str
    path: str | None = None

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"value": self.value, "reason": self.reason}
        if self.path:
            payload["path"] = self.path
        return payload


SILENT = AudioStatus("silent", "no_audio_source")
UNKNOWN = AudioStatus("unknown", "unresolved_source")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def alias_node_id(alias: str | None) -> str | None:
    if not isinstance(alias, str) or ":" not in alias:
        return None
    prefix, node_id = alias.split(":", 1)
    if not prefix or not node_id:
        return None
    return node_id


def clip_alias_from_node(node_id: Any) -> str | None:
    if not isinstance(node_id, str) or not node_id.strip():
        return None
    return f"clip:{node_id}"


def time_range_from_clip(clip: dict[str, Any]) -> tuple[float, float] | None:
    return normalize_time_range(clip.get("startTimeSeconds"), clip.get("endTimeSeconds"))


def snapshot_audio_clips(snapshot: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(snapshot, dict):
        return []
    clips: list[dict[str, Any]] = []
    for track in snapshot.get("audioTracks") or []:
        if not isinstance(track, dict):
            continue
        for clip in track.get("clips") or []:
            if isinstance(clip, dict):
                clips.append(clip)
    return clips


def resolve_dataset_dirs(args: argparse.Namespace) -> list[Path]:
    root = Path(args.dataset_root).expanduser().resolve()
    raw_inputs: list[str] = []
    if args.case_ids_json:
        payload = load_json(Path(args.case_ids_json).expanduser().resolve())
        if isinstance(payload, list):
            raw_inputs.extend(str(value) for value in payload)
        else:
            raise ValueError(f"Expected a JSON list in {args.case_ids_json}")
    raw_inputs.extend(str(value) for value in (args.inputs or []))
    if not raw_inputs:
        raw_inputs = [path.name.removesuffix("_training_dataset") for path in sorted(root.glob("*_training_dataset"))]
    if args.limit is not None:
        raw_inputs = raw_inputs[: args.limit]
    result = []
    for raw in raw_inputs:
        value = Path(raw).expanduser()
        if value.exists():
            path = value.resolve()
            if path.is_file() and path.name.endswith(".reverse.tool_calls.json"):
                result.append(path.parents[2])
            else:
                result.append(path)
            continue
        case_id = str(raw).removesuffix("_training_dataset")
        result.append(root / f"{case_id}_training_dataset")
    return result


def find_reverse_tool_calls(reverse_dir: Path) -> Path | None:
    candidates = sorted(reverse_dir.glob("*.reverse.tool_calls.json"))
    return candidates[0] if candidates else None


def find_project_json(reverse_tool_calls_path: Path) -> Path | None:
    name = reverse_tool_calls_path.name.removesuffix(".reverse.tool_calls.json") + ".json"
    path = reverse_tool_calls_path.with_name(name)
    return path if path.exists() else None


class ProjectAudioResolver:
    def __init__(
        self,
        exported_json: dict[str, Any],
        *,
        case_id: str,
        download_root: Path,
        silent_max_volume_db: float,
        media_probe_cache: dict[str, AudioStatus] | None = None,
    ) -> None:
        self.exported_json = exported_json
        self.case_id = case_id
        self.download_root = download_root
        self.silent_max_volume_db = silent_max_volume_db
        self.sequences_by_node: dict[str, dict[str, Any]] = {}
        self.project_items_by_node: dict[str, dict[str, Any]] = {}
        self.project_item_nodes_by_name: dict[str, list[str]] = defaultdict(list)
        self.sequence_nodes_by_name: dict[str, list[str]] = defaultdict(list)
        self.clip_by_alias: dict[str, dict[str, Any]] = {}
        self.clip_project_item_by_alias: dict[str, dict[str, Any]] = {}
        self.media_probe_cache = media_probe_cache if media_probe_cache is not None else {}
        self.item_status_cache: dict[str, AudioStatus] = {}
        self.sequence_status_cache: dict[str, AudioStatus] = {}
        self._build_indexes()

    def _build_indexes(self) -> None:
        project = self.exported_json.get("project") if isinstance(self.exported_json, dict) else None
        sequences = project.get("sequences") if isinstance(project, dict) else None
        if not isinstance(sequences, list):
            return
        for sequence in sequences:
            if not isinstance(sequence, dict):
                continue
            project_item = sequence.get("project_item")
            if isinstance(project_item, dict):
                node_id = project_item.get("node_id")
                if isinstance(node_id, str) and node_id:
                    self.sequences_by_node[node_id] = sequence
                    self._index_project_item(project_item)
                    name = str(project_item.get("name") or sequence.get("name") or "").strip()
                    if name:
                        self.sequence_nodes_by_name[name].append(node_id)
            for track_key in ("video_tracks", "audio_tracks"):
                for track in sequence.get(track_key) or []:
                    if not isinstance(track, dict):
                        continue
                    for clip in track.get("clips") or []:
                        if not isinstance(clip, dict):
                            continue
                        alias = clip_alias_from_node(clip.get("node_id"))
                        if alias:
                            self.clip_by_alias[alias] = clip
                        clip_item = clip.get("project_item")
                        if isinstance(clip_item, dict):
                            self._index_project_item(clip_item)
                            if alias:
                                self.clip_project_item_by_alias[alias] = clip_item

    def _index_project_item(self, item: dict[str, Any]) -> None:
        node_id = item.get("node_id")
        if not isinstance(node_id, str) or not node_id:
            return
        if node_id not in self.project_items_by_node:
            self.project_items_by_node[node_id] = item
        name = str(item.get("name") or "").strip()
        if name and node_id not in self.project_item_nodes_by_name[name]:
            self.project_item_nodes_by_name[name].append(node_id)

    def audio_status_for_alias(
        self,
        alias: str | None,
        *,
        fallback_name: str | None = None,
        project_item_alias: str | None = None,
    ) -> AudioStatus:
        if project_item_alias:
            status = self.audio_status_for_project_item_alias(project_item_alias)
            if status.value != "unknown":
                return status
        if isinstance(alias, str):
            clip = self.clip_by_alias.get(alias)
            if clip is not None:
                return self.audio_status_for_clip(clip)
            item = self.clip_project_item_by_alias.get(alias)
            if item is not None:
                return self.audio_status_for_project_item(item)
        if fallback_name:
            return self.audio_status_for_name(fallback_name)
        return UNKNOWN

    def audio_status_for_clip(self, clip: dict[str, Any]) -> AudioStatus:
        if clip.get("disabled") is True:
            return AudioStatus("silent", "clip_disabled")
        project_item = clip.get("project_item")
        if isinstance(project_item, dict):
            return self.audio_status_for_project_item(project_item)
        if clip.get("text_content") or str(clip.get("name") or "").lower() == "graphic":
            return AudioStatus("silent", "graphic_clip")
        alias = clip_alias_from_node(clip.get("node_id"))
        if alias and alias in self.clip_project_item_by_alias:
            return self.audio_status_for_project_item(self.clip_project_item_by_alias[alias])
        name = str(clip.get("name") or "").strip()
        if name:
            return self.audio_status_for_name(name)
        return UNKNOWN

    def audio_status_for_name(self, name: str) -> AudioStatus:
        candidates: list[str] = []
        candidates.extend(self.sequence_nodes_by_name.get(name) or [])
        for node_id in self.project_item_nodes_by_name.get(name) or []:
            if node_id not in candidates:
                candidates.append(node_id)
        if not candidates:
            if name.lower() == "graphic":
                return AudioStatus("silent", "graphic_name")
            return AudioStatus("unknown", f"name_not_found:{name}")
        statuses = [self.audio_status_for_node(node_id) for node_id in candidates]
        values = {status.value for status in statuses}
        if values == {"silent"}:
            return AudioStatus("silent", f"all_name_candidates_silent:{name}")
        if values == {"audible"}:
            return AudioStatus("audible", f"all_name_candidates_audible:{name}")
        if "audible" not in values and "unknown" in values:
            return AudioStatus("unknown", f"name_candidates_unknown:{name}")
        return AudioStatus("unknown", f"ambiguous_name_audio_status:{name}")

    def audio_status_for_project_item_alias(self, project_item_alias: str) -> AudioStatus:
        node_id = alias_node_id(project_item_alias)
        if not node_id:
            return UNKNOWN
        return self.audio_status_for_node(node_id)

    def audio_status_for_node(self, node_id: str) -> AudioStatus:
        if node_id in self.sequences_by_node:
            return self.audio_status_for_sequence_node(node_id, stack=())
        item = self.project_items_by_node.get(node_id)
        if item is None:
            return AudioStatus("unknown", f"node_not_found:{node_id}")
        return self.audio_status_for_project_item(item)

    def audio_status_for_project_item(self, item: dict[str, Any]) -> AudioStatus:
        node_id = item.get("node_id")
        if isinstance(node_id, str) and node_id in self.sequences_by_node:
            return self.audio_status_for_sequence_node(node_id, stack=())
        if isinstance(node_id, str) and node_id in self.item_status_cache:
            return self.item_status_cache[node_id]
        media_path = self._project_item_media_path(item)
        if not media_path:
            if item.get("is_sequence") is True and isinstance(node_id, str):
                status = self.audio_status_for_sequence_node(node_id, stack=())
            elif item.get("text_content") or item.get("generated_components"):
                status = AudioStatus("silent", "generated_no_media")
            else:
                status = AudioStatus("unknown", "missing_media_path")
        else:
            status = self.audio_status_for_media_path(media_path)
        if isinstance(node_id, str):
            self.item_status_cache[node_id] = status
        return status

    def audio_status_for_sequence_node(self, node_id: str, *, stack: tuple[str, ...]) -> AudioStatus:
        if node_id in self.sequence_status_cache:
            return self.sequence_status_cache[node_id]
        if node_id in stack:
            return AudioStatus("unknown", f"sequence_cycle:{node_id}")
        sequence = self.sequences_by_node.get(node_id)
        if sequence is None:
            return AudioStatus("unknown", f"sequence_not_found:{node_id}")
        statuses: list[AudioStatus] = []
        for track in sequence.get("audio_tracks") or []:
            if not isinstance(track, dict):
                continue
            for clip in track.get("clips") or []:
                if not isinstance(clip, dict):
                    continue
                statuses.append(self.audio_status_for_sequence_clip(clip, stack=stack + (node_id,)))
        if not statuses:
            status = AudioStatus("silent", "sequence_has_no_audio_clips")
        elif any(item.value == "audible" for item in statuses):
            status = AudioStatus("audible", "sequence_contains_audible_audio")
        elif any(item.value == "unknown" for item in statuses):
            status = AudioStatus("unknown", "sequence_contains_unknown_audio")
        else:
            status = AudioStatus("silent", "sequence_audio_clips_silent")
        self.sequence_status_cache[node_id] = status
        return status

    def audio_status_for_sequence_clip(self, clip: dict[str, Any], *, stack: tuple[str, ...]) -> AudioStatus:
        if clip.get("disabled") is True:
            return AudioStatus("silent", "clip_disabled")
        project_item = clip.get("project_item")
        if isinstance(project_item, dict):
            node_id = project_item.get("node_id")
            if isinstance(node_id, str) and node_id in self.sequences_by_node:
                return self.audio_status_for_sequence_node(node_id, stack=stack)
            return self.audio_status_for_project_item(project_item)
        name = str(clip.get("name") or "").strip()
        if name:
            return self.audio_status_for_name(name)
        return UNKNOWN

    def audio_status_for_media_path(self, media_path: str) -> AudioStatus:
        resolved = self.resolve_media_path(media_path)
        key = str(resolved or media_path)
        cached = self.media_probe_cache.get(key)
        if cached is not None:
            return cached
        suffix = Path(media_path).suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            status = AudioStatus("silent", "image_media", str(resolved or media_path))
        elif resolved is None or not resolved.exists():
            status = AudioStatus("unknown", "media_path_missing", str(resolved or media_path))
        else:
            status = probe_media_audio_stream(resolved, silent_max_volume_db=self.silent_max_volume_db)
        self.media_probe_cache[key] = status
        return status

    def resolve_media_path(self, media_path: str) -> Path | None:
        if not media_path:
            return None
        normalized = media_path.replace("\\", "/").replace("//", "/")
        raw_path = Path(normalized)
        if raw_path.exists():
            return raw_path
        markers = [
            f"/motionarray_new/{self.case_id}/",
            f"motionarray_new/{self.case_id}/",
            f"/motion_array_download/{self.case_id}/",
            f"motion_array_download/{self.case_id}/",
        ]
        for marker in markers:
            index = normalized.find(marker)
            if index < 0:
                continue
            suffix = normalized[index + len(marker) :]
            candidate = self.download_root / self.case_id / suffix
            if candidate.exists():
                return candidate
            return candidate
        return raw_path

    @staticmethod
    def _project_item_media_path(item: dict[str, Any]) -> str:
        for key in ("media_path", "filePath", "file_path", "path"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return ""


def probe_media_audio_stream(path: Path, *, silent_max_volume_db: float) -> AudioStatus:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index,codec_type,codec_name,duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return AudioStatus("unknown", f"ffprobe_failed:{type(error).__name__}", str(path))
    if completed.returncode != 0:
        return AudioStatus("unknown", f"ffprobe_returncode:{completed.returncode}", str(path))
    try:
        payload = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError:
        return AudioStatus("unknown", "ffprobe_invalid_json", str(path))
    streams = payload.get("streams") or []
    if not any(isinstance(stream, dict) and stream.get("codec_type") == "audio" for stream in streams):
        return AudioStatus("silent", "media_has_no_audio_stream", str(path))
    volume = probe_media_max_volume_db(path)
    if volume is None:
        return AudioStatus("unknown", "media_audio_stream_volume_unknown", str(path))
    if math.isinf(volume) and volume < 0:
        return AudioStatus("silent", "media_audio_stream_silent_volume", str(path))
    if volume <= silent_max_volume_db:
        return AudioStatus("silent", f"media_audio_stream_silent_volume:{volume:.1f}dB", str(path))
    return AudioStatus("audible", f"media_audio_stream_audible_volume:{volume:.1f}dB", str(path))


def probe_media_max_volume_db(path: Path) -> float | None:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-v",
        "info",
        "-i",
        str(path),
        "-vn",
        "-af",
        "volumedetect",
        "-f",
        "null",
        "-",
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    match = re.search(r"max_volume:\s+(-?inf|-?\d+(?:\.\d+)?)\s+dB", completed.stderr)
    if match is None:
        return None
    value = match.group(1)
    if value in {"-inf", "inf"}:
        return float(value)
    try:
        return float(value)
    except ValueError:
        return None


def step_render_range(reverse_step: dict[str, Any]) -> tuple[float, float] | None:
    return normalize_time_range(
        reverse_step.get("exportRangeStartSeconds"),
        reverse_step.get("exportRangeEndSeconds"),
    )


def head_call_args(reverse_step: dict[str, Any]) -> dict[str, Any]:
    calls = reverse_step.get("originalGtToolCalls") or []
    if not calls or not isinstance(calls[0], dict):
        return {}
    args = calls[0].get("args")
    return args if isinstance(args, dict) else {}


def classify_overlap_pair(left: AudioStatus, right: AudioStatus) -> str:
    if left.value == "silent" or right.value == "silent":
        return "provably_fixable"
    if left.value == "audible" and right.value == "audible":
        return "unfixable"
    return "unknown"


def audit_reverse_step(reverse_step: dict[str, Any], resolver: ProjectAudioResolver) -> dict[str, Any]:
    args = head_call_args(reverse_step)
    removed_aliases = removed_entity_aliases_from_reverse_step(reverse_step)
    snapshot = reverse_step.get("currentSequenceSnapshotBeforeDelete")
    snapshot = snapshot if isinstance(snapshot, dict) else None
    result: dict[str, Any] = {
        "reverseIndex": reverse_step.get("reverseIndex"),
        "sequenceName": reverse_step.get("sequenceName"),
        "entityAlias": reverse_step.get("entityAlias"),
        "removedEntityAliases": sorted(removed_aliases),
        "category": "no_linked_alias",
    }

    has_linked_alias = any(
        isinstance(args.get(key), str) and args.get(key)
        for key in ("linkedAudioClipAlias", "linkedVideoClipAlias")
    )
    if not has_linked_alias:
        return result

    if not snapshot:
        result["category"] = "missing_snapshot"
        return result

    remaining_after = count_sequence_clips_excluding(snapshot, removed_aliases)
    post_delete_range = compute_post_delete_effective_range(snapshot, removed_entity_aliases=removed_aliases)
    result["remainingClipCountAfterLinkedDelete"] = remaining_after
    if post_delete_range is None:
        result["postDeleteEffectiveRange"] = None
    else:
        result["postDeleteEffectiveRange"] = [post_delete_range[0], post_delete_range[1]]
    if remaining_after == 0 or post_delete_range is None:
        result["category"] = "synthetic_empty_fixable"
        return result

    audio_clips = snapshot_audio_clips(snapshot)
    removed_audio_clips = [clip for clip in audio_clips if clip.get("alias") in removed_aliases]
    if not removed_audio_clips:
        result["category"] = "no_removed_audio_clip"
        return result

    render_range = step_render_range(reverse_step)
    if render_range is not None:
        result["renderRange"] = [render_range[0], render_range[1]]

    pair_results: list[dict[str, Any]] = []
    removed_statuses: list[AudioStatus] = []
    for removed_clip in removed_audio_clips:
        removed_alias = removed_clip.get("alias")
        project_item_alias = args.get("projectItemAlias") if removed_alias == args.get("linkedAudioClipAlias") else None
        removed_status = resolver.audio_status_for_alias(
            removed_alias,
            fallback_name=removed_clip.get("name"),
            project_item_alias=project_item_alias,
        )
        removed_statuses.append(removed_status)
        removed_range = time_range_from_clip(removed_clip)
        if render_range is not None:
            removed_range = intersect_time_ranges(removed_range, render_range)
        if removed_range is None:
            continue
        for remaining_clip in audio_clips:
            if remaining_clip.get("alias") in removed_aliases:
                continue
            remaining_range = time_range_from_clip(remaining_clip)
            overlap = intersect_time_ranges(removed_range, remaining_range)
            if overlap is None:
                continue
            remaining_status = resolver.audio_status_for_alias(
                remaining_clip.get("alias"),
                fallback_name=remaining_clip.get("name"),
            )
            pair_category = classify_overlap_pair(removed_status, remaining_status)
            pair_results.append(
                {
                    "removedAudioAlias": removed_alias,
                    "removedAudioName": removed_clip.get("name"),
                    "removedAudioStatus": removed_status.to_json(),
                    "remainingAudioAlias": remaining_clip.get("alias"),
                    "remainingAudioName": remaining_clip.get("name"),
                    "remainingAudioStatus": remaining_status.to_json(),
                    "overlapRange": [overlap[0], overlap[1]],
                    "pairCategory": pair_category,
                }
            )

    result["removedAudioStatuses"] = [status.to_json() for status in removed_statuses]
    result["overlapPairs"] = pair_results
    if not pair_results:
        result["category"] = "audio_nonoverlap_fixable"
    elif any(pair.get("pairCategory") == "unfixable" for pair in pair_results):
        result["category"] = "audio_overlap_unfixable"
    elif any(pair.get("pairCategory") == "unknown" for pair in pair_results):
        result["category"] = "audio_overlap_unknown"
    elif all((status.value == "silent") for status in removed_statuses):
        result["category"] = "linked_audio_silent_overlap_fixable"
    else:
        result["category"] = "audio_overlap_only_silent_fixable"
    return result


def classify_case(step_reports: list[dict[str, Any]]) -> str:
    categories = [str(step.get("category")) for step in step_reports]
    linked_categories = [category for category in categories if category != "no_linked_alias"]
    if not linked_categories:
        return "no_linked_aliases"
    if "audio_overlap_unfixable" in linked_categories:
        return "has_audio_overlap_unfixable"
    if "audio_overlap_unknown" in linked_categories or "missing_snapshot" in linked_categories:
        return "has_audio_overlap_unknown"
    if any("silent" in category for category in linked_categories):
        return "has_silent_audio_overlap_fixable"
    if "audio_nonoverlap_fixable" in linked_categories:
        return "has_audio_nonoverlap_fixable"
    if all(category == "synthetic_empty_fixable" for category in linked_categories):
        return "has_synthetic_empty_fixable_only"
    return "linked_fixable_other"


def process_dataset(
    dataset_dir: Path,
    *,
    download_root: Path,
    silent_max_volume_db: float,
    media_probe_cache: dict[str, AudioStatus] | None = None,
) -> dict[str, Any]:
    case_id = dataset_dir.name.removesuffix("_training_dataset")
    report: dict[str, Any] = {
        "caseId": case_id,
        "datasetDir": str(dataset_dir),
        "caseCategory": "skipped",
        "skipReason": None,
        "steps": [],
    }
    reverse_dir = dataset_dir / "pipeline" / "reverse"
    if not reverse_dir.is_dir():
        report["skipReason"] = "missing_reverse_dir"
        return report
    reverse_tool_calls_path = find_reverse_tool_calls(reverse_dir)
    if reverse_tool_calls_path is None:
        report["skipReason"] = "missing_reverse_tool_calls"
        return report
    project_json_path = find_project_json(reverse_tool_calls_path)
    if project_json_path is None:
        report["skipReason"] = "missing_project_json"
        return report
    try:
        reverse_doc = load_json(reverse_tool_calls_path)
        project_doc = load_json(project_json_path)
    except (OSError, json.JSONDecodeError) as error:
        report["skipReason"] = f"load_failed:{type(error).__name__}"
        return report
    resolver = ProjectAudioResolver(
        project_doc,
        case_id=case_id,
        download_root=download_root,
        silent_max_volume_db=silent_max_volume_db,
        media_probe_cache=media_probe_cache,
    )
    step_reports = [
        audit_reverse_step(step, resolver)
        for step in (reverse_doc.get("reverseSteps") or [])
        if isinstance(step, dict)
    ]
    report["caseCategory"] = classify_case(step_reports)
    report["steps"] = step_reports
    report["reverseToolCallsPath"] = str(reverse_tool_calls_path)
    report["projectJsonPath"] = str(project_json_path)
    return report


def summarize(reports: list[dict[str, Any]]) -> dict[str, Any]:
    case_counts = Counter(report.get("caseCategory") for report in reports)
    step_counts: Counter[str] = Counter()
    linked_step_counts: Counter[str] = Counter()
    for report in reports:
        for step in report.get("steps") or []:
            category = str(step.get("category"))
            step_counts[category] += 1
            if category != "no_linked_alias":
                linked_step_counts[category] += 1
    unfixable_cases = [
        report.get("caseId")
        for report in reports
        if report.get("caseCategory") == "has_audio_overlap_unfixable"
    ]
    unknown_cases = [
        report.get("caseId")
        for report in reports
        if report.get("caseCategory") == "has_audio_overlap_unknown"
    ]
    return {
        "caseCategoryCounts": dict(sorted(case_counts.items())),
        "stepCategoryCounts": dict(sorted(step_counts.items())),
        "linkedStepCategoryCounts": dict(sorted(linked_step_counts.items())),
        "unfixableCaseIds": unfixable_cases,
        "unknownCaseIds": unknown_cases,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", help="Case ids or *_training_dataset directories.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--download-root", default=str(DEFAULT_DOWNLOAD_ROOT))
    parser.add_argument("--case-ids-json", default=str(DEFAULT_SELECTED_CASE_IDS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-report", help="Optional JSON report path.")
    parser.add_argument("--compact", action="store_true", help="Omit no-linked step entries from the JSON report.")
    parser.add_argument("--progress-interval", type=int, default=50, help="Print progress every N cases.")
    parser.add_argument(
        "--silent-max-volume-db",
        type=float,
        default=DEFAULT_SILENT_MAX_VOLUME_DB,
        help="Treat audio streams with max_volume at or below this dB as silent.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download_root = Path(args.download_root).expanduser().resolve()
    paths = resolve_dataset_dirs(args)
    media_probe_cache: dict[str, AudioStatus] = {}
    reports = []
    for index, path in enumerate(paths, start=1):
        reports.append(
            process_dataset(
                path,
                download_root=download_root,
                silent_max_volume_db=args.silent_max_volume_db,
                media_probe_cache=media_probe_cache,
            )
        )
        if args.progress_interval and (index == 1 or index % args.progress_interval == 0 or index == len(paths)):
            print(
                f"[linked-audio-audit] {index}/{len(paths)} "
                f"mediaProbeCache={len(media_probe_cache)} path={path.name}",
                file=sys.stderr,
                flush=True,
            )
    if args.compact:
        for report in reports:
            report["steps"] = [
                step for step in (report.get("steps") or []) if step.get("category") != "no_linked_alias"
            ]
    payload = {
        "generatedAt": now_iso(),
        "datasetCount": len(reports),
        "silentMaxVolumeDb": args.silent_max_volume_db,
        "summary": summarize(reports),
        "reports": reports,
    }
    if args.output_report:
        write_json(Path(args.output_report).expanduser().resolve(), payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

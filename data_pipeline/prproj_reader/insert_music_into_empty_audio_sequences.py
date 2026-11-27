#!/usr/bin/env python3
"""Insert an external music file into an opened Premiere project when the target sequence has no audio clips."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from render_video import load_plugin_panel_label, latest_uxp_automation_status, parse_status_file, status_payload_timestamp


DEFAULT_PREMIERE_APP_NAME = "Adobe Premiere Pro 2026"
DEFAULT_UDT_APP_NAME = "Adobe UXP Developer Tools"
DEFAULT_TIMEOUT_SECONDS = 180
DEFAULT_UDT_TIMEOUT_SECONDS = 10
DEFAULT_UDT_CONNECT_ATTEMPTS = 3
DEFAULT_UDT_CONNECT_RETRY_DELAY_SECONDS = 1.0
DEFAULT_PANEL_TIMEOUT_SECONDS = 10
MUSIC_EXTENSIONS = {".mp3"}
PRIMARY_SEQUENCE_HINT = re.compile(r"(final|render|master|main|output|成片|输出|主)", re.I)
PRIMARY_SEQUENCE_FOLDER_HINT = re.compile(r"(final comps?|final comp|final|main comps?|main comp|output|master|成片|输出|主)", re.I)
NESTED_SEQUENCE_COVERAGE_THRESHOLD = 0.9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Given an exported PRPROJ JSON and an already-opened/converted Premiere project, "
            "import a music file and place it into the selected empty-audio sequence."
        )
    )
    parser.add_argument("project_json", help="Path to the first prproj_to_json output.")
    parser.add_argument("--project-path", required=True, help="Path of the opened/converted .prproj.")
    parser.add_argument("--music-root", required=True, help="Example directory that contains package/*.mp3.")
    parser.add_argument("--output-dir", required=True, help="Working directory for the generated UXP plugin.")
    parser.add_argument("--case-log-dir", help="Optional external per-case log directory for UXP status/step/report files.")
    parser.add_argument("--sequence-name", help="Explicit sequence name to receive music.")
    parser.add_argument("--sequence-alias", help="Explicit sequence alias, e.g. sequence:000f425e.")
    parser.add_argument("--music-file", help="Explicit music file path. Defaults to package/*.mp3 under --music-root.")
    parser.add_argument("--audio-track-index", type=int, default=0)
    parser.add_argument("--start-time-seconds", type=float, default=0.0)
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
    parser.add_argument("--force", action="store_true", help="Insert even if the selected sequence already has audio clips.")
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


def sequence_alias_from_node_id(node_id: str | None) -> str | None:
    return f"sequence:{node_id}" if node_id else None


def project_item_alias_from_node_id(node_id: str | None) -> str | None:
    return f"project-item:{node_id}" if node_id else None


def sequence_raw_audio_clip_count(sequence: dict[str, Any]) -> int:
    return sum(len(track.get("clips") or []) for track in sequence.get("audio_tracks") or [])


def paired_video_sequence_node_ids(sequence: dict[str, Any]) -> set[str]:
    node_ids: set[str] = set()
    for track in sequence.get("video_tracks") or []:
        for clip in track.get("clips") or []:
            project_item = clip.get("project_item") or {}
            if not project_item.get("is_sequence"):
                continue
            node_id = str(project_item.get("node_id") or "").strip()
            if node_id:
                node_ids.add(node_id)
    return node_ids


def is_effective_audio_clip(clip: dict[str, Any], paired_video_node_ids: set[str]) -> bool:
    if clip.get("disabled") is True:
        return False
    if clip_duration_seconds(clip) <= 0:
        return False
    project_item = clip.get("project_item") or {}
    node_id = str(project_item.get("node_id") or "").strip()
    if project_item.get("is_sequence") and node_id and node_id in paired_video_node_ids:
        return False
    return True


def sequence_audio_clip_count(sequence: dict[str, Any]) -> int:
    paired_node_ids = paired_video_sequence_node_ids(sequence)
    count = 0
    for track in sequence.get("audio_tracks") or []:
        for clip in track.get("clips") or []:
            if is_effective_audio_clip(clip, paired_node_ids):
                count += 1
    return count


def sequence_video_clip_count(sequence: dict[str, Any]) -> int:
    return sum(len(track.get("clips") or []) for track in sequence.get("video_tracks") or [])


def sequence_audio_track_count(sequence: dict[str, Any]) -> int:
    return len(sequence.get("audio_tracks") or [])


def sequence_duration_seconds(sequence: dict[str, Any]) -> float:
    duration = 0.0
    for track_name in ("video_tracks", "audio_tracks"):
        for track in sequence.get(track_name) or []:
            for clip in track.get("clips") or []:
                end_seconds = (((clip.get("end") or {}).get("seconds")))
                if isinstance(end_seconds, (int, float)):
                    duration = max(duration, float(end_seconds))
    project_item = sequence.get("project_item") or {}
    out_seconds = ((project_item.get("out_point") or {}).get("seconds"))
    if isinstance(out_seconds, (int, float)):
        duration = max(duration, float(out_seconds))
    return duration


def find_music_file(music_root: Path, explicit_music_file: str | None) -> Path | None:
    if explicit_music_file:
        path = Path(explicit_music_file).expanduser().resolve()
        return path if path.is_file() else None
    package_dir = music_root / "package"
    if not package_dir.is_dir():
        return None
    candidates = sorted(
        path
        for path in package_dir.glob("*.mp3")
        if path.is_file() and path.suffix.lower() in MUSIC_EXTENSIONS and not path.name.startswith("._")
    )
    return candidates[0].resolve() if candidates else None


def probe_media_duration_seconds(path: Path) -> float | None:
    try:
        completed = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    text = completed.stdout.strip()
    if not text:
        return None
    try:
        duration = float(text)
    except ValueError:
        return None
    return duration if duration > 0 else None


def annotate_sequence(sequence: dict[str, Any]) -> dict[str, Any]:
    project_item = sequence.get("project_item") or {}
    node_id = project_item.get("node_id")
    tree_path = str(project_item.get("tree_path") or "")
    return {
        "sequence": sequence,
        "alias": sequence_alias_from_node_id(node_id),
        "projectItemAlias": project_item_alias_from_node_id(node_id),
        "nodeId": node_id,
        "name": str(sequence.get("name") or "").strip(),
        "treePath": tree_path,
        "rawAudioClipCount": sequence_raw_audio_clip_count(sequence),
        "audioClipCount": sequence_audio_clip_count(sequence),
        "audioTrackCount": sequence_audio_track_count(sequence),
        "videoClipCount": sequence_video_clip_count(sequence),
        "durationSeconds": sequence_duration_seconds(sequence),
        "selectionReason": None,
        "coverageRatio": None,
        "parentSequenceAlias": None,
        "parentSequenceName": None,
        "nestedReferenceCount": 0,
    }


def tree_path_segments(tree_path: str) -> list[str]:
    return [segment.strip() for segment in tree_path.split("\\") if segment.strip()]


def referenced_sequence_counts(annotated: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in annotated:
        for track in (item.get("sequence") or {}).get("video_tracks") or []:
            for clip in track.get("clips") or []:
                project_item = clip.get("project_item") or {}
                if not project_item.get("is_sequence"):
                    continue
                node_id = str(project_item.get("node_id") or "").strip()
                if not node_id:
                    continue
                counts[node_id] = counts.get(node_id, 0) + 1
    return counts


def sequence_folder_hint_score(item: dict[str, Any]) -> int:
    segments = tree_path_segments(str(item.get("treePath") or ""))
    # Ignore the project filename itself; we care about the bins/folders underneath.
    folder_segments = segments[1:-1] if len(segments) >= 2 else []
    score = 0
    for segment in folder_segments:
        if PRIMARY_SEQUENCE_FOLDER_HINT.search(segment):
            score += 1
    return score


def find_final_sequence(annotated: list[dict[str, Any]]) -> dict[str, Any] | None:
    referenced_counts = referenced_sequence_counts(annotated)
    for item in annotated:
        node_id = str(item.get("nodeId") or "")
        item["nestedReferenceCount"] = int(referenced_counts.get(node_id, 0))

    base_candidates = [item for item in annotated if item["alias"] and item["videoClipCount"] > 0]
    root_candidates = [item for item in base_candidates if int(item.get("nestedReferenceCount") or 0) == 0]
    candidates = root_candidates or base_candidates
    if not candidates:
        return None
    return sorted(
        candidates,
        key=lambda item: (
            int(item.get("nestedReferenceCount") or 0) == 0,
            sequence_folder_hint_score(item),
            PRIMARY_SEQUENCE_HINT.search(item["name"]) is not None,
            item["durationSeconds"],
            item["videoClipCount"],
        ),
        reverse=True,
    )[0]


def clip_duration_seconds(clip: dict[str, Any]) -> float:
    duration_seconds = ((clip.get("duration") or {}).get("seconds"))
    if isinstance(duration_seconds, (int, float)):
        return max(0.0, float(duration_seconds))
    start_seconds = ((clip.get("start") or {}).get("seconds"))
    end_seconds = ((clip.get("end") or {}).get("seconds"))
    if isinstance(start_seconds, (int, float)) and isinstance(end_seconds, (int, float)):
        return max(0.0, float(end_seconds) - float(start_seconds))
    return 0.0


def clip_interval_seconds(clip: dict[str, Any]) -> tuple[float, float] | None:
    start_seconds = ((clip.get("start") or {}).get("seconds"))
    end_seconds = ((clip.get("end") or {}).get("seconds"))
    if isinstance(start_seconds, (int, float)) and isinstance(end_seconds, (int, float)):
        start = float(start_seconds)
        end = float(end_seconds)
        if end > start:
            return start, end
    duration = clip_duration_seconds(clip)
    if duration <= 0:
        return None
    return 0.0, duration


def clip_source_interval_seconds(clip: dict[str, Any]) -> tuple[float, float] | None:
    start_seconds = ((clip.get("in_point") or {}).get("seconds"))
    end_seconds = ((clip.get("out_point") or {}).get("seconds"))
    if isinstance(start_seconds, (int, float)) and isinstance(end_seconds, (int, float)):
        start = float(start_seconds)
        end = float(end_seconds)
        if end > start:
            return start, end
    return None


def merged_interval_duration(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
    return sum(end - start for start, end in merged)


def find_covering_empty_nested_sequence(
    final_sequence: dict[str, Any],
    sequences_by_node_id: dict[str, dict[str, Any]],
    *,
    threshold: float = NESTED_SEQUENCE_COVERAGE_THRESHOLD,
) -> dict[str, Any] | None:
    final_duration = max(float(final_sequence.get("durationSeconds") or 0.0), 1e-6)
    intervals_by_node_id: dict[str, list[tuple[float, float]]] = {}
    source_intervals_by_node_id: dict[str, list[tuple[float, float]]] = {}
    video_nested_node_ids: set[str] = set()
    for track in (final_sequence.get("sequence") or {}).get("video_tracks") or []:
        for clip in track.get("clips") or []:
            project_item = clip.get("project_item") or {}
            if not project_item.get("is_sequence"):
                continue
            node_id = str(project_item.get("node_id") or "").strip()
            if node_id:
                video_nested_node_ids.add(node_id)

    for track in (final_sequence.get("sequence") or {}).get("audio_tracks") or []:
        for clip in track.get("clips") or []:
            project_item = clip.get("project_item") or {}
            if not project_item.get("is_sequence"):
                continue
            node_id = str(project_item.get("node_id") or "").strip()
            if not node_id:
                continue
            # Treat sequence clips that also appear on video tracks as linked/paired content
            # and avoid inserting music into them.
            if node_id in video_nested_node_ids:
                continue
            nested = sequences_by_node_id.get(node_id)
            if not nested:
                continue
            if nested["audioClipCount"] > 0:
                continue
            interval = clip_interval_seconds(clip)
            if not interval:
                continue
            intervals_by_node_id.setdefault(node_id, []).append(interval)
            source_interval = clip_source_interval_seconds(clip)
            if source_interval:
                source_intervals_by_node_id.setdefault(node_id, []).append(source_interval)

    candidates: list[dict[str, Any]] = []
    for node_id, intervals in intervals_by_node_id.items():
        nested = sequences_by_node_id[node_id]
        coverage_duration = merged_interval_duration(intervals)
        coverage = coverage_duration / final_duration
        if coverage < threshold:
            continue
        source_intervals = source_intervals_by_node_id.get(node_id) or []
        if source_intervals:
            target_start = min(start for start, _end in source_intervals)
            target_end = max(end for _start, end in source_intervals)
            target_duration = max(0.0, target_end - target_start)
        else:
            target_start = 0.0
            target_duration = coverage_duration
        candidate = nested.copy()
        candidate.update(
            {
                "selectionReason": "nested_sequence_covers_final",
                "coverageRatio": coverage,
                "coverageDurationSeconds": coverage_duration,
                "targetStartTimeSeconds": target_start,
                "targetDurationSeconds": target_duration,
                "parentSequenceAlias": final_sequence.get("alias"),
                "parentSequenceName": final_sequence.get("name"),
            }
        )
        candidates.append(candidate)
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: item["coverageRatio"], reverse=True)[0]


def select_target_sequence(
    exported_json: dict[str, Any],
    *,
    sequence_alias: str | None,
    sequence_name: str | None,
) -> dict[str, Any] | None:
    sequences = (exported_json.get("project") or {}).get("sequences") or []
    if not sequences:
        return None

    annotated: list[dict[str, Any]] = []
    for sequence in sequences:
        annotated.append(annotate_sequence(sequence))
    sequences_by_node_id = {
        str(item["nodeId"]): item
        for item in annotated
        if item.get("nodeId")
    }

    if sequence_alias:
        for item in annotated:
            if item["alias"] == sequence_alias:
                item = item.copy()
                item["selectionReason"] = "explicit_sequence_alias"
                return item
        return None

    if sequence_name:
        wanted = sequence_name.strip().casefold()
        matches = [item for item in annotated if item["name"].casefold() == wanted]
        if matches:
            item = sorted(matches, key=lambda item: item["durationSeconds"], reverse=True)[0].copy()
            item["selectionReason"] = "explicit_sequence_name"
            return item
        return None

    final_sequence = find_final_sequence(annotated)
    if not final_sequence:
        return None
    nested_sequence = find_covering_empty_nested_sequence(final_sequence, sequences_by_node_id)
    if nested_sequence:
        return nested_sequence
    fallback = final_sequence.copy()
    fallback.update(
        {
            "selectionReason": "final_sequence_new_audio_track",
            "coverageRatio": None,
        }
    )
    return fallback


def summarize_selected_sequence(selected_sequence: dict[str, Any] | None) -> dict[str, Any] | None:
    if not selected_sequence:
        return None
    return {
        "alias": selected_sequence.get("alias"),
        "projectItemAlias": selected_sequence.get("projectItemAlias"),
        "name": selected_sequence.get("name"),
        "treePath": selected_sequence.get("treePath"),
        "rawAudioClipCount": selected_sequence.get("rawAudioClipCount"),
        "audioClipCount": selected_sequence.get("audioClipCount"),
        "videoClipCount": selected_sequence.get("videoClipCount"),
        "audioTrackCount": selected_sequence.get("audioTrackCount"),
        "durationSeconds": selected_sequence.get("durationSeconds"),
        "selectionReason": selected_sequence.get("selectionReason"),
        "coverageRatio": selected_sequence.get("coverageRatio"),
        "coverageDurationSeconds": selected_sequence.get("coverageDurationSeconds"),
        "targetStartTimeSeconds": selected_sequence.get("targetStartTimeSeconds"),
        "targetDurationSeconds": selected_sequence.get("targetDurationSeconds"),
        "parentSequenceAlias": selected_sequence.get("parentSequenceAlias"),
        "parentSequenceName": selected_sequence.get("parentSequenceName"),
        "nestedReferenceCount": selected_sequence.get("nestedReferenceCount"),
    }


def build_music_plan(
    *,
    project_path: Path,
    music_file: Path,
    music_duration_seconds: float | None,
    selected_sequence: dict[str, Any],
    status_file: Path,
    step_log_file: Path,
    report_file: Path,
    audio_track_index: int,
    start_time_seconds: float,
) -> dict[str, Any]:
    sequence_alias = selected_sequence["alias"]
    project_item_alias = selected_sequence.get("projectItemAlias")
    sequence_name = selected_sequence["name"]
    selected_duration_seconds = float(selected_sequence.get("durationSeconds") or 0.0)
    target_start_base_seconds = float(selected_sequence.get("targetStartTimeSeconds") or 0.0)
    target_span_seconds = float(selected_sequence.get("targetDurationSeconds") or selected_duration_seconds)
    insertion_start_seconds = target_start_base_seconds + start_time_seconds
    target_duration_seconds = max(0.0, target_span_seconds - start_time_seconds)

    segments: list[dict[str, float]] = []
    if target_duration_seconds > 0:
        if music_duration_seconds and music_duration_seconds > 0:
            elapsed = 0.0
            # Loop short music as needed and trim the last repetition so the audio
            # span ends exactly with the selected sequence.
            while elapsed + 1e-6 < target_duration_seconds and len(segments) < 1000:
                duration = min(music_duration_seconds, target_duration_seconds - elapsed)
                segments.append(
                    {
                        "startTimeSeconds": insertion_start_seconds + elapsed,
                        "sourceInSeconds": 0.0,
                        "sourceOutSeconds": duration,
                        "durationSeconds": duration,
                    }
                )
                elapsed += duration
        else:
            segments.append(
                {
                    "startTimeSeconds": insertion_start_seconds,
                    "sourceInSeconds": 0.0,
                    "sourceOutSeconds": target_duration_seconds,
                    "durationSeconds": target_duration_seconds,
                }
            )

    tool_calls = [
        {
            "step": 1,
            "tool": "bind_active_project",
            "args": {
                "projectPath": str(project_path),
            },
        },
        {
            "step": 2,
            "tool": "register_existing_sequence",
            "args": {
                "sequenceAlias": sequence_alias,
                "projectItemAlias": project_item_alias,
                "sequenceName": sequence_name,
            },
        },
        {
            "step": 3,
            "tool": "import_media_item",
            "args": {
                "projectItemAlias": "project-item:external-music",
                "parentAlias": "project:root",
                "filePath": str(music_file),
                "allowOffline": False,
            },
        },
        {
            "step": 4,
            "tool": "activate_sequence",
            "args": {
                "sequenceAlias": sequence_alias,
            },
        },
    ]
    for index, segment in enumerate(segments, start=1):
        alias_suffix = f"{index:03d}" if len(segments) > 1 else "001"
        tool_calls.append(
            {
                "step": len(tool_calls) + 1,
                "tool": "create_clip_from_project_item",
                "args": {
                    "clipAlias": f"clip:external-music-{alias_suffix}",
                    "sequenceAlias": sequence_alias,
                    "projectItemAlias": "project-item:external-music",
                    "trackType": "audio",
                    "trackIndex": audio_track_index,
                    "startTimeSeconds": segment["startTimeSeconds"],
                    "sourceInSeconds": segment["sourceInSeconds"],
                    "sourceOutSeconds": segment["sourceOutSeconds"],
                    "durationSeconds": segment["durationSeconds"],
                    "disabled": False,
                    "name": music_file.name if len(segments) == 1 else f"{music_file.name} #{index}",
                    "sourceType": "project_item",
                    "videoTrackIndex": -1,
                    "audioTrackIndex": audio_track_index,
                    "suppressLinkedVideo": True,
                },
            }
        )
    tool_calls.append(
        {
            "step": len(tool_calls) + 1,
            "tool": "save_project",
            "args": {},
        }
    )

    return {
        "version": 3,
        "mode": "insert_music_into_empty_audio_sequence",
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
        "musicInsertion": {
            "musicFile": str(music_file),
            "musicDurationSeconds": music_duration_seconds,
            "sequenceAlias": sequence_alias,
            "sequenceName": sequence_name,
            "audioTrackIndex": audio_track_index,
            "startTimeSeconds": insertion_start_seconds,
            "requestedStartOffsetSeconds": start_time_seconds,
            "targetDurationSeconds": target_duration_seconds,
            "segmentCount": len(segments),
            "segments": segments,
            "selectionReason": selected_sequence.get("selectionReason"),
            "coverageRatio": selected_sequence.get("coverageRatio"),
            "parentSequenceAlias": selected_sequence.get("parentSequenceAlias"),
            "parentSequenceName": selected_sequence.get("parentSequenceName"),
        },
    }


def resolve_audio_track_index(selected_sequence: dict[str, Any], requested_track_index: int) -> int:
    if selected_sequence.get("selectionReason") == "final_sequence_new_audio_track":
        return max(0, int(selected_sequence.get("audioTrackCount") or 0))
    return requested_track_index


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
                print(f"[wait] music automation stage -> {stage}")
                last_stage = stage
            if stage == "failed":
                error = payload.get("error") or {}
                message = error.get("message") if isinstance(error, dict) else str(error)
                raise RuntimeError(f"Music insertion failed: {message}")
            if stage == "completed":
                return payload
        time.sleep(poll_seconds)
    raise TimeoutError(f"Timed out waiting for music insertion automation: {status_file}")


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    python_executable = sys.executable or "python3"

    project_json_path = Path(args.project_json).expanduser().resolve()
    project_path = Path(args.project_path).expanduser().resolve()
    music_root = Path(args.music_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    logs_dir = output_dir / "logs"
    case_log_dir = Path(args.case_log_dir).expanduser().resolve() if args.case_log_dir else logs_dir
    plugin_dir = output_dir / "uxp-plugin"
    plan_path = output_dir / "insert_music.tool_calls.json"
    manifest_path = output_dir / "insert_music_manifest.json"
    status_file = case_log_dir / "music.latest.status.json"
    step_log_file = case_log_dir / "music.latest.steps.jsonl"
    report_file = case_log_dir / "music.latest.report.json"

    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    case_log_dir.mkdir(parents=True, exist_ok=True)

    exported_json = load_json(project_json_path)
    selected_sequence = select_target_sequence(
        exported_json,
        sequence_alias=args.sequence_alias,
        sequence_name=args.sequence_name,
    )
    music_file = find_music_file(music_root, args.music_file)
    music_duration_seconds = probe_media_duration_seconds(music_file) if music_file else None

    manifest: dict[str, Any] = {
        "projectJson": str(project_json_path),
        "projectPath": str(project_path),
        "musicRoot": str(music_root),
        "musicFile": str(music_file) if music_file else None,
        "musicDurationSeconds": music_duration_seconds,
        "selectedSequence": summarize_selected_sequence(selected_sequence),
        "status": "pending",
    }

    if not music_file:
        manifest["status"] = "skipped_no_music_file"
        write_json(manifest_path, manifest, indent=args.indent)
        print(json.dumps(manifest, ensure_ascii=False, indent=args.indent))
        return 0

    if not selected_sequence:
        manifest["status"] = "skipped_no_empty_target_sequence"
        write_json(manifest_path, manifest, indent=args.indent)
        print(json.dumps(manifest, ensure_ascii=False, indent=args.indent))
        return 0

    if selected_sequence["audioClipCount"] > 0 and not args.force:
        manifest["status"] = "skipped_target_has_audio"
        write_json(manifest_path, manifest, indent=args.indent)
        print(json.dumps(manifest, ensure_ascii=False, indent=args.indent))
        return 0

    resolved_audio_track_index = resolve_audio_track_index(selected_sequence, args.audio_track_index)
    manifest["audioTrackIndex"] = resolved_audio_track_index

    plan = build_music_plan(
        project_path=project_path,
        music_file=music_file,
        music_duration_seconds=music_duration_seconds,
        selected_sequence=selected_sequence,
        status_file=status_file,
        step_log_file=step_log_file,
        report_file=report_file,
        audio_track_index=resolved_audio_track_index,
        start_time_seconds=args.start_time_seconds,
    )
    write_json(plan_path, plan, indent=args.indent)

    manifest.update(
        {
            "status": "prepared",
            "targetDurationSeconds": (plan.get("musicInsertion") or {}).get("targetDurationSeconds"),
            "segmentCount": (plan.get("musicInsertion") or {}).get("segmentCount"),
            "segments": (plan.get("musicInsertion") or {}).get("segments"),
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
        "music plugin tool_calls_to_uxp_plugin",
        [
            python_executable,
            str(script_dir / "tool_calls_to_uxp_plugin.py"),
            str(plan_path),
            "--output-dir",
            str(plugin_dir),
            "--overwrite",
            "--plugin-id",
            f"org.prproducer.premiere.music.{int(time.time())}",
            "--plugin-name",
            "Insert Music Into Empty Sequence",
            "--entrypoint-label",
            "Insert Music Into Empty Sequence",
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
            "music execute udt_plugin_loader",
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
            "music execute open_premiere_uxp_panel",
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

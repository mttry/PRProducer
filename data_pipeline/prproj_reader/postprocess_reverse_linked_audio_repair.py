#!/usr/bin/env python3
"""Repair existing reverse manifests/videos for linked video/audio deletes."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from audit_linked_audio_repairability import (  # type: ignore
    DEFAULT_DOWNLOAD_ROOT,
    DEFAULT_SELECTED_CASE_IDS,
    DEFAULT_SILENT_MAX_VOLUME_DB,
    ProjectAudioResolver,
    head_call_args,
    snapshot_audio_clips,
    time_range_from_clip,
)
from prproj_reverse_steps_to_video import (  # type: ignore
    compute_post_delete_effective_range,
    count_sequence_clips_excluding,
    find_entity_range_in_sequence_snapshot,
    infer_range_from_head_call,
    intersect_time_ranges,
    normalize_time_range,
    removed_entity_aliases_from_reverse_step,
)


DEFAULT_DATASET_ROOT = Path(os.environ.get("PRPRODUCER_CREATIVEPR_ROOT", "data/creativepr"))
RANGE_EPSILON_SECONDS = 1e-3
REPAIR_VERSION = 2


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def backup_file_once(path: Path) -> Path:
    backup_path = path.with_name(f"{path.name}.linked_audio_repair_v{REPAIR_VERSION}.backup")
    if not backup_path.exists():
        shutil.copy2(path, backup_path)
    return backup_path


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def resolve_inputs(args: argparse.Namespace) -> list[Path]:
    root = Path(args.dataset_root).expanduser().resolve()
    raw_inputs: list[str] = []
    if args.case_ids_json:
        payload = load_json(Path(args.case_ids_json).expanduser().resolve())
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON list in {args.case_ids_json}")
        raw_inputs.extend(str(value) for value in payload)
    raw_inputs.extend(str(value) for value in (args.inputs or []))
    if not raw_inputs:
        raw_inputs = [path.name.removesuffix("_training_dataset") for path in sorted(root.glob("*_training_dataset"))]
    if args.limit is not None:
        raw_inputs = raw_inputs[: args.limit]

    paths: list[Path] = []
    for raw in raw_inputs:
        value = Path(raw).expanduser()
        if value.exists():
            path = value.resolve()
            paths.append(path.parents[2] if path.is_file() and path.name.endswith(".reverse.tool_calls.json") else path)
        else:
            case_id = str(raw).removesuffix("_training_dataset")
            paths.append(root / f"{case_id}_training_dataset")
    return paths


def find_reverse_tool_calls(reverse_dir: Path) -> Path | None:
    candidates = sorted(reverse_dir.glob("*.reverse.tool_calls.json"))
    return candidates[0] if candidates else None


def find_project_json(reverse_tool_calls_path: Path) -> Path | None:
    path = reverse_tool_calls_path.with_name(
        reverse_tool_calls_path.name.removesuffix(".reverse.tool_calls.json") + ".json"
    )
    return path if path.exists() else None


def numeric_range(start: Any, end: Any) -> tuple[float, float] | None:
    return normalize_time_range(start, end)


def current_render_range(reverse_step: dict[str, Any]) -> tuple[float, float] | None:
    render_range = numeric_range(reverse_step.get("renderRangeStartSeconds"), reverse_step.get("renderRangeEndSeconds"))
    if render_range is not None:
        return render_range
    impact_range = numeric_range(reverse_step.get("impactRangeStartSeconds"), reverse_step.get("impactRangeEndSeconds"))
    if impact_range is not None:
        return impact_range
    snapshot = reverse_step.get("currentSequenceSnapshotBeforeDelete")
    if isinstance(snapshot, dict):
        return find_entity_range_in_sequence_snapshot(snapshot, reverse_step.get("entityAlias"))
    args = head_call_args(reverse_step)
    head_tool = ((reverse_step.get("originalGtToolCalls") or [{}])[0] or {}).get("tool")
    return infer_range_from_head_call(head_tool, args)


def old_effective_range_for_step(step: dict[str, Any] | None) -> tuple[float, float] | None:
    if not isinstance(step, dict):
        return None
    return numeric_range(step.get("postDeleteEffectiveStartSeconds"), step.get("postDeleteEffectiveEndSeconds"))


def step_by_reverse_index(doc: dict[str, Any] | None) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    if not isinstance(doc, dict):
        return result
    for step in doc.get("reverseSteps") or []:
        if not isinstance(step, dict):
            continue
        reverse_index = step.get("reverseIndex")
        if isinstance(reverse_index, int):
            result[reverse_index] = step
    return result


def raw_export_windows_from_tool_calls(doc: dict[str, Any]) -> dict[str, tuple[float, float]]:
    sequence_windows: dict[str, tuple[float, float]] = {}
    result: dict[str, tuple[float, float]] = {}
    for call in doc.get("toolCalls") or []:
        if not isinstance(call, dict):
            continue
        tool = call.get("tool")
        args = call.get("args") or {}
        if not isinstance(args, dict):
            continue
        sequence_alias = str(args.get("sequenceAlias") or "")
        if tool == "set_sequence_in_out":
            window = numeric_range(args.get("inPointSeconds"), args.get("outPointSeconds"))
            if sequence_alias and window is not None:
                sequence_windows[sequence_alias] = window
            continue
        if tool != "export_sequence_video" or bool(args.get("exportFull", True)):
            continue
        output_file = args.get("outputFile")
        window = sequence_windows.get(sequence_alias)
        if isinstance(output_file, str) and output_file and window is not None:
            result[Path(output_file.replace("\\", "/")).name] = window
    return result


def patch_doc_step(step: dict[str, Any], patch: dict[str, Any]) -> bool:
    changed = False
    for key, value in patch.items():
        if step.get(key) != value:
            step[key] = value
            changed = True
    return changed


def resolve_render_path(path_text: str | None, *, case_id: str, case_dir: Path, reverse_dir: Path) -> Path | None:
    if not path_text:
        return None
    raw = Path(path_text).expanduser()
    if not raw.is_absolute():
        return (reverse_dir / raw).resolve()
    if raw.exists():
        return raw.resolve()
    normalized = path_text.replace("\\", "/")
    marker = f"/{case_id}_training_dataset/"
    if marker in normalized:
        suffix = normalized.split(marker, 1)[1]
        return (case_dir / suffix).resolve()
    return raw.resolve()


def probe_video(path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    payload = json.loads(completed.stdout or "{}")
    streams = payload.get("streams") or []
    return {
        "durationSeconds": float((payload.get("format") or {}).get("duration") or 0.0),
        "hasAudio": any(isinstance(stream, dict) and stream.get("codec_type") == "audio" for stream in streams),
        "hasVideo": any(isinstance(stream, dict) and stream.get("codec_type") == "video" for stream in streams),
    }


def ranges_equal(left: tuple[float, float] | None, right: tuple[float, float] | None) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(left[0] - right[0]) <= RANGE_EPSILON_SECONDS and abs(left[1] - right[1]) <= RANGE_EPSILON_SECONDS


def build_audio_filter(
    *,
    trim_start: float,
    trim_end: float,
    mute_intervals: list[tuple[float, float]],
) -> str:
    filters = [f"atrim=start={trim_start:.6f}:end={trim_end:.6f}", "asetpts=PTS-STARTPTS"]
    for start_seconds, end_seconds in mute_intervals:
        if end_seconds <= start_seconds + RANGE_EPSILON_SECONDS:
            continue
        filters.append(
            f"volume=enable='between(t,{start_seconds:.6f},{end_seconds:.6f})':volume=0"
        )
    return ",".join(filters)


def rewrite_video(
    path: Path,
    *,
    old_window: tuple[float, float] | None,
    new_window: tuple[float, float],
    mute_timeline_intervals: list[tuple[float, float]],
    drop_audio: bool,
    in_place: bool,
) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "action": "missing"}
    old_start, old_end = old_window if old_window is not None else (new_window[0], new_window[1])
    trim_start = max(0.0, new_window[0] - old_start)
    trim_end_from_window = max(trim_start, new_window[1] - old_start)
    local_mute_intervals = []
    for start_seconds, end_seconds in mute_timeline_intervals:
        overlap = intersect_time_ranges((start_seconds, end_seconds), new_window)
        if overlap is None:
            continue
        local_mute_intervals.append((overlap[0] - new_window[0], overlap[1] - new_window[0]))

    if not in_place:
        return {
            "path": str(path),
            "action": "would_rewrite",
            "trimStartSeconds": trim_start,
            "trimEndSeconds": trim_end_from_window,
            "dropAudio": drop_audio,
            "muteIntervals": [list(item) for item in local_mute_intervals],
        }

    info = probe_video(path)
    if not info["hasVideo"]:
        return {"path": str(path), "action": "no_video_stream"}

    duration = float(info["durationSeconds"] or 0.0)
    trim_end = min(duration, trim_end_from_window)
    if trim_end <= trim_start + RANGE_EPSILON_SECONDS:
        return {
            "path": str(path),
            "action": "invalid_trim",
            "oldWindow": list(old_window) if old_window else None,
            "newWindow": list(new_window),
            "durationSeconds": duration,
        }

    trim_needed = abs(trim_start) > RANGE_EPSILON_SECONDS or abs(trim_end - duration) > 0.08
    audio_action_needed = bool(drop_audio and info["hasAudio"]) or bool(local_mute_intervals and info["hasAudio"])
    if not trim_needed and not audio_action_needed:
        return {"path": str(path), "action": "unchanged"}

    tmp_path = path.with_name(f"{path.stem}.linked_audio_repair.tmp{path.suffix}")
    filter_parts = [
        f"[0:v]trim=start={trim_start:.6f}:end={trim_end:.6f},setpts=PTS-STARTPTS[vout]"
    ]
    command = ["ffmpeg", "-y", "-i", str(path), "-filter_complex"]
    if info["hasAudio"] and not drop_audio:
        filter_parts.append(
            f"[0:a]{build_audio_filter(trim_start=trim_start, trim_end=trim_end, mute_intervals=local_mute_intervals)}[aout]"
        )
        command.extend(
            [
                ";".join(filter_parts),
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "18",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(tmp_path),
            ]
        )
    else:
        command.extend(
            [
                ";".join(filter_parts),
                "-map",
                "[vout]",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "18",
                "-movflags",
                "+faststart",
                str(tmp_path),
            ]
        )
    backup_path = path.with_name(f"{path.stem}.linked_audio_repair_v{REPAIR_VERSION}.original{path.suffix}")
    if not backup_path.exists():
        os.link(path, backup_path)
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.replace(tmp_path, path)
    return {
        "path": str(path),
        "action": "rewritten",
        "trimStartSeconds": trim_start,
        "trimEndSeconds": trim_end,
        "dropAudio": bool(drop_audio),
        "muteIntervals": [list(item) for item in local_mute_intervals],
        "backupPath": str(backup_path),
    }


def audio_status_for_clip(
    clip: dict[str, Any],
    *,
    resolver: ProjectAudioResolver,
    linked_project_item_alias: str | None = None,
) -> str:
    status = resolver.audio_status_for_alias(
        clip.get("alias"),
        fallback_name=clip.get("name"),
        project_item_alias=linked_project_item_alias,
    )
    return status.value


def analyze_audio_repair(
    reverse_step: dict[str, Any],
    *,
    resolver: ProjectAudioResolver,
    removed_aliases: set[str],
    previously_removed_aliases: set[str],
    new_effective_range: tuple[float, float] | None,
) -> dict[str, Any]:
    if new_effective_range is None:
        return {
            "remainingAudible": False,
            "removedAudibleIntervals": [],
            "removedAudioStatuses": [],
            "remainingAudioStatuses": [],
        }
    args = head_call_args(reverse_step)
    removed_audio_statuses: list[dict[str, Any]] = []
    remaining_audio_statuses: list[dict[str, Any]] = []
    removed_audible_intervals: list[tuple[float, float]] = []
    remaining_audible = False
    for clip in snapshot_audio_clips(reverse_step.get("currentSequenceSnapshotBeforeDelete")):
        if clip.get("alias") in previously_removed_aliases:
            continue
        clip_range = time_range_from_clip(clip)
        if clip_range is None or intersect_time_ranges(clip_range, new_effective_range) is None:
            continue
        alias = clip.get("alias")
        if alias in removed_aliases:
            linked_project_item_alias = args.get("projectItemAlias") if alias == args.get("linkedAudioClipAlias") else None
            status = audio_status_for_clip(clip, resolver=resolver, linked_project_item_alias=linked_project_item_alias)
            removed_audio_statuses.append({"alias": alias, "name": clip.get("name"), "status": status})
            if status == "audible":
                removed_audible_intervals.append(clip_range)
        else:
            status = audio_status_for_clip(clip, resolver=resolver)
            remaining_audio_statuses.append({"alias": alias, "name": clip.get("name"), "status": status})
            if status == "audible":
                remaining_audible = True
    return {
        "remainingAudible": remaining_audible,
        "removedAudibleIntervals": removed_audible_intervals,
        "removedAudioStatuses": removed_audio_statuses,
        "remainingAudioStatuses": remaining_audio_statuses,
    }


def build_step_patch(
    reverse_step: dict[str, Any],
    *,
    previously_removed_aliases: set[str],
) -> dict[str, Any] | None:
    args = head_call_args(reverse_step)
    has_linked_alias = any(args.get(key) for key in ("linkedAudioClipAlias", "linkedVideoClipAlias"))
    if not has_linked_alias and not previously_removed_aliases:
        return None
    snapshot = reverse_step.get("currentSequenceSnapshotBeforeDelete")
    if not isinstance(snapshot, dict):
        return None
    removed_aliases = removed_entity_aliases_from_reverse_step(reverse_step)
    if not removed_aliases:
        return None
    cumulative_removed_aliases = previously_removed_aliases | removed_aliases
    remaining_after = count_sequence_clips_excluding(snapshot, cumulative_removed_aliases)
    new_effective_range = compute_post_delete_effective_range(
        snapshot,
        removed_entity_aliases=cumulative_removed_aliases,
    )
    render_range = current_render_range(reverse_step)
    export_range = intersect_time_ranges(render_range, new_effective_range)
    patch: dict[str, Any] = {
        "removedEntityAliases": sorted(removed_aliases),
        "remainingClipCountAfterStep": remaining_after,
        "postDeleteEffectiveStartSeconds": new_effective_range[0] if new_effective_range else None,
        "postDeleteEffectiveEndSeconds": new_effective_range[1] if new_effective_range else None,
        "exportRangeStartSeconds": export_range[0] if export_range else None,
        "exportRangeEndSeconds": export_range[1] if export_range else None,
    }
    if render_range is not None:
        patch["renderRangeStartSeconds"] = render_range[0]
        patch["renderRangeEndSeconds"] = render_range[1]
    if remaining_after == 0 or new_effective_range is None:
        patch.update(
            {
                "renderMode": "synthetic_empty",
                "rawRenderVideoPath": None,
                "rawRenderDurationSeconds": None,
                "rawUseStartSeconds": None,
                "rawUseEndSeconds": None,
            }
        )
    elif export_range is None:
        patch.update(
            {
                "renderMode": "uxp_export_partial_empty",
                "rawRenderVideoPath": None,
                "rawRenderDurationSeconds": None,
                "rawUseStartSeconds": None,
                "rawUseEndSeconds": None,
            }
        )
    patch["linkedAudioRepair"] = {
        "version": REPAIR_VERSION,
        "cumulativeStateApplied": True,
        "previouslyRemovedAliases": sorted(previously_removed_aliases),
    }
    return patch


def process_dataset(
    dataset_dir: Path,
    *,
    args: argparse.Namespace,
    media_probe_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    case_id = dataset_dir.name.removesuffix("_training_dataset")
    reverse_dir = dataset_dir / "pipeline" / "reverse"
    report: dict[str, Any] = {
        "caseId": case_id,
        "datasetDir": str(dataset_dir),
        "candidateLinkedStepCount": 0,
        "patchedStepCount": 0,
        "rewrittenVideoCount": 0,
        "skipReason": None,
        "steps": [],
    }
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

    reverse_tool_doc = load_json(reverse_tool_calls_path)
    project_doc = load_json(project_json_path)
    reverse_manifest_path = reverse_dir / "reverse_pipeline_manifest.json"
    headless_manifest_path = reverse_dir / "headless_compose_manifest.json"
    reverse_manifest_doc = load_json(reverse_manifest_path) if reverse_manifest_path.exists() else None
    headless_manifest_doc = load_json(headless_manifest_path) if headless_manifest_path.exists() else None
    reverse_manifest_by_index = step_by_reverse_index(reverse_manifest_doc)
    headless_by_index = step_by_reverse_index(headless_manifest_doc)
    raw_export_windows = raw_export_windows_from_tool_calls(reverse_tool_doc)
    headless_pending = headless_manifest_doc is not None and not (reverse_dir / "headless_compose_result.json").exists()

    resolver = ProjectAudioResolver(
        project_doc,
        case_id=case_id,
        download_root=Path(args.download_root).expanduser().resolve(),
        silent_max_volume_db=args.silent_max_volume_db,
        media_probe_cache=media_probe_cache,
    )
    changed_docs: set[Path] = set()
    previously_removed_by_sequence: dict[str, set[str]] = {}

    for reverse_step in reverse_tool_doc.get("reverseSteps") or []:
        if not isinstance(reverse_step, dict):
            continue
        reverse_index = reverse_step.get("reverseIndex")
        if not isinstance(reverse_index, int):
            continue
        sequence_alias = str(reverse_step.get("sequenceAlias") or "")
        previously_removed_aliases = set(previously_removed_by_sequence.get(sequence_alias, set()))
        current_removed_aliases = removed_entity_aliases_from_reverse_step(reverse_step)
        has_linked_alias = len(current_removed_aliases) > 1
        patch = build_step_patch(
            reverse_step,
            previously_removed_aliases=previously_removed_aliases,
        )
        if has_linked_alias or previously_removed_aliases:
            previously_removed_by_sequence.setdefault(sequence_alias, set()).update(current_removed_aliases)
        if patch is None:
            continue
        if has_linked_alias:
            report["candidateLinkedStepCount"] += 1

        old_manifest_step = (
            headless_by_index.get(reverse_index)
            or reverse_manifest_by_index.get(reverse_index)
            or reverse_step
        )
        old_range = old_effective_range_for_step(old_manifest_step)
        new_range = numeric_range(patch.get("postDeleteEffectiveStartSeconds"), patch.get("postDeleteEffectiveEndSeconds"))
        new_export_range = numeric_range(patch.get("exportRangeStartSeconds"), patch.get("exportRangeEndSeconds"))
        removed_aliases = set(patch.get("removedEntityAliases") or [])
        audio_repair = analyze_audio_repair(
            reverse_step,
            resolver=resolver,
            removed_aliases=removed_aliases,
            previously_removed_aliases=previously_removed_aliases,
            new_effective_range=new_range,
        )
        step_report: dict[str, Any] = {
            "reverseIndex": reverse_index,
            "sequenceName": reverse_step.get("sequenceName"),
            "entityAlias": reverse_step.get("entityAlias"),
            "patch": patch,
            "oldEffectiveRange": list(old_range) if old_range else None,
            "newEffectiveRange": list(new_range) if new_range else None,
            "remainingAudible": audio_repair["remainingAudible"],
            "removedAudioStatuses": audio_repair["removedAudioStatuses"],
            "remainingAudioStatuses": audio_repair["remainingAudioStatuses"],
            "patchChangedExistingDocs": False,
            "videoActions": [],
        }

        existing_repair = reverse_step.get("linkedAudioRepair")
        repair_metadata = dict(existing_repair) if isinstance(existing_repair, dict) else {}
        repair_metadata.update(patch.get("linkedAudioRepair") or {})
        target_render_mode = patch.get("renderMode", old_manifest_step.get("renderMode"))
        raw_path_text = old_manifest_step.get("rawRenderVideoPath") or reverse_step.get("rawRenderVideoPath")
        raw_path = resolve_render_path(
            raw_path_text,
            case_id=case_id,
            case_dir=dataset_dir,
            reverse_dir=reverse_dir,
        )
        if raw_path is None:
            candidate = reverse_dir / "renders" / f"reverse_step_{reverse_index:04d}.raw.mp4"
            raw_path = candidate if candidate.exists() else None
        raw_source_window = raw_export_windows.get(raw_path.name) if raw_path is not None else None

        if (
            headless_pending
            and target_render_mode == "uxp_export_partial"
            and new_export_range is not None
            and raw_path is not None
            and raw_source_window is not None
        ):
            already_prepared = bool(
                repair_metadata.get("version") == REPAIR_VERSION
                and repair_metadata.get("rawPrepared")
                and ranges_equal(
                    numeric_range(*(repair_metadata.get("targetExportWindow") or [None, None])),
                    new_export_range,
                )
            )
            if already_prepared:
                raw_action = {
                    "path": str(raw_path),
                    "action": "already_prepared",
                }
            else:
                mute_intervals = list(audio_repair["removedAudibleIntervals"]) if has_linked_alias else []
                if has_linked_alias and not audio_repair["remainingAudible"]:
                    mute_intervals = [new_export_range]
                raw_action = rewrite_video(
                    raw_path,
                    old_window=raw_source_window,
                    new_window=new_export_range,
                    mute_timeline_intervals=mute_intervals,
                    drop_audio=False,
                    in_place=args.in_place and not args.no_video_rewrite,
                )
            step_report["videoActions"].append({"target": "raw", **raw_action})
            if raw_action.get("action") == "rewritten":
                report["rewrittenVideoCount"] += 1

            if args.in_place and not args.no_video_rewrite and raw_action.get("action") in {
                "rewritten",
                "unchanged",
                "already_prepared",
            }:
                raw_duration = float(probe_video(raw_path).get("durationSeconds") or 0.0)
                patch["rawRenderDurationSeconds"] = raw_duration
                patch["rawUseStartSeconds"] = 0.0
                patch["rawUseEndSeconds"] = raw_duration
                repair_metadata.update(
                    {
                        "rawPrepared": True,
                        "rawSourceWindow": list(raw_source_window),
                        "targetExportWindow": list(new_export_range),
                    }
                )
            else:
                patch["rawUseStartSeconds"] = max(0.0, new_export_range[0] - raw_source_window[0])
                patch["rawUseEndSeconds"] = max(
                    patch["rawUseStartSeconds"],
                    new_export_range[1] - raw_source_window[0],
                )
        patch["linkedAudioRepair"] = repair_metadata

        step_changed = False
        if patch_doc_step(reverse_step, patch):
            changed_docs.add(reverse_tool_calls_path)
            step_changed = True
        for path, doc_index in (
            (reverse_manifest_path, reverse_manifest_by_index),
            (headless_manifest_path, headless_by_index),
        ):
            target_step = doc_index.get(reverse_index)
            if target_step is not None and patch_doc_step(target_step, patch):
                changed_docs.add(path)
                step_changed = True
        step_report["patchChangedExistingDocs"] = step_changed

        if not headless_pending and new_range is not None and patch.get("renderMode") != "synthetic_empty":
            final_path = resolve_render_path(
                old_manifest_step.get("renderVideoPath"),
                case_id=case_id,
                case_dir=dataset_dir,
                reverse_dir=reverse_dir,
            )
            if final_path is not None:
                should_rewrite = (
                    not args.in_place
                    or args.no_video_rewrite
                    or step_changed
                    or args.rewrite_unchanged_steps
                )
                if should_rewrite:
                    action = rewrite_video(
                        final_path,
                        old_window=old_range,
                        new_window=new_range,
                        mute_timeline_intervals=audio_repair["removedAudibleIntervals"],
                        drop_audio=not bool(audio_repair["remainingAudible"]),
                        in_place=args.in_place and not args.no_video_rewrite,
                    )
                else:
                    action = {
                        "path": str(final_path),
                        "action": "skipped_unchanged_patch",
                    }
                step_report["videoActions"].append(action)
                if action.get("action") == "rewritten":
                    report["rewrittenVideoCount"] += 1
        report["steps"].append(step_report)
        if step_changed:
            report["patchedStepCount"] += 1

    if args.in_place:
        if reverse_tool_calls_path in changed_docs:
            backup_file_once(reverse_tool_calls_path)
            write_json(reverse_tool_calls_path, reverse_tool_doc)
        if reverse_manifest_doc is not None and reverse_manifest_path in changed_docs:
            backup_file_once(reverse_manifest_path)
            write_json(reverse_manifest_path, reverse_manifest_doc)
        if headless_manifest_doc is not None and headless_manifest_path in changed_docs:
            backup_file_once(headless_manifest_path)
            write_json(headless_manifest_path, headless_manifest_doc)
    return report


def summarize(reports: list[dict[str, Any]]) -> dict[str, Any]:
    case_counts = Counter()
    total_steps = 0
    total_videos = 0
    for report in reports:
        if report.get("skipReason"):
            case_counts["skipped"] += 1
        elif report.get("patchedStepCount"):
            case_counts["patched"] += 1
        else:
            case_counts["unchanged"] += 1
        total_steps += int(report.get("patchedStepCount") or 0)
        total_videos += int(report.get("rewrittenVideoCount") or 0)
    return {
        "caseCounts": dict(case_counts),
        "patchedStepCount": total_steps,
        "rewrittenVideoCount": total_videos,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", help="Case ids or *_training_dataset dirs.")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--download-root", default=str(DEFAULT_DOWNLOAD_ROOT))
    parser.add_argument("--case-ids-json", default=str(DEFAULT_SELECTED_CASE_IDS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--in-place", action="store_true", help="Write JSON patches and rewrite videos.")
    parser.add_argument("--no-video-rewrite", action="store_true", help="Patch JSON only; do not rewrite mp4 files.")
    parser.add_argument(
        "--rewrite-unchanged-steps",
        action="store_true",
        help="Also rewrite videos for linked steps whose JSON/manifests already match the repaired values.",
    )
    parser.add_argument("--silent-max-volume-db", type=float, default=DEFAULT_SILENT_MAX_VOLUME_DB)
    parser.add_argument("--output-report", help="Optional JSON report path.")
    parser.add_argument("--patched-only-report", action="store_true")
    parser.add_argument("--progress-interval", type=int, default=50, help="Print progress every N cases.")
    parser.add_argument("--workers", type=int, default=1, help="Process cases in parallel with this many workers.")
    return parser.parse_args()


def _process_dataset_worker(item: tuple[int, Path, argparse.Namespace]) -> tuple[int, dict[str, Any]]:
    index, path, args = item
    return index, process_dataset(path, args=args, media_probe_cache={})


def main() -> None:
    args = parse_args()
    paths = resolve_inputs(args)
    reports_by_index: list[dict[str, Any] | None] = [None] * len(paths)
    workers = max(1, int(args.workers or 1))
    if workers == 1:
        media_probe_cache: dict[str, Any] = {}
        for index, path in enumerate(paths, start=1):
            reports_by_index[index - 1] = process_dataset(path, args=args, media_probe_cache=media_probe_cache)
            if args.progress_interval and (index == 1 or index % args.progress_interval == 0 or index == len(paths)):
                print(
                    f"[linked-audio-repair] {index}/{len(paths)} "
                    f"mediaProbeCache={len(media_probe_cache)} path={path.name}",
                    file=sys.stderr,
                    flush=True,
                )
    else:
        completed_count = 0
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(_process_dataset_worker, (index, path, args))
                for index, path in enumerate(paths, start=1)
            ]
            for future in as_completed(futures):
                index, report = future.result()
                reports_by_index[index - 1] = report
                completed_count += 1
                if (
                    args.progress_interval
                    and (
                        completed_count == 1
                        or completed_count % args.progress_interval == 0
                        or completed_count == len(paths)
                    )
                ):
                    print(
                        f"[linked-audio-repair] {completed_count}/{len(paths)} "
                        f"workers={workers} last={Path(report.get('datasetDir', '')).name}",
                        file=sys.stderr,
                        flush=True,
                    )
    reports = [report for report in reports_by_index if report is not None]
    if args.patched_only_report:
        reports = [report for report in reports if report.get("patchedStepCount") or report.get("skipReason")]
    payload = {
        "generatedAt": now_iso(),
        "inPlace": bool(args.in_place),
        "videoRewrite": bool(args.in_place and not args.no_video_rewrite),
        "datasetCount": len(reports),
        "summary": summarize(reports),
        "reports": reports,
    }
    if args.output_report:
        write_json(Path(args.output_report).expanduser().resolve(), payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

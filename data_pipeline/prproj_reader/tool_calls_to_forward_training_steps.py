#!/usr/bin/env python3
"""Convert a forward reconstruction tool-call plan into training steps for an editing agent.

Step types:
1. `clip_insert`: one complete clip insertion action, including owned follow-up property calls.
2. `transition_insert`: one transition addition after its endpoint clips exist.
3. `sequence_complete`: marks that the current sequence is fully constructed and should be rendered.

Each step carries project/sequence state metadata rather than raw context tool-calls.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CLIP_STEP_TOOLS = {"create_clip_from_project_item", "create_graphic_clip"}
TRANSITION_STEP_TOOLS = {"create_transition_from_snapshot"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a forward tool_calls.json plan into sequence-aware training steps "
            "for an editing model."
        )
    )
    parser.add_argument("input", help="Path to tool_calls.json")
    parser.add_argument("-o", "--output", help="Output path. Defaults to <input>.forward_steps.json")
    parser.add_argument("--indent", type=int, default=2, help="JSON indentation. Defaults to 2.")
    return parser.parse_args()


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any, indent: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=indent)
        handle.write("\n")


def get_tool_name(call: dict[str, Any]) -> str:
    return str(call.get("tool") or call.get("toolName") or call.get("name") or "")


def get_args(call: dict[str, Any]) -> dict[str, Any]:
    args = call.get("args")
    return args if isinstance(args, dict) else {}


def sanitize_keyframes_for_training(keyframes: Any) -> list[dict[str, Any]] | None:
    if not isinstance(keyframes, list):
        return None
    sanitized_frames: list[dict[str, Any]] = []
    for frame in keyframes:
        if not isinstance(frame, dict):
            continue
        curve = frame.get("curve")
        if not isinstance(curve, dict) or not curve:
            continue
        sanitized_frame = copy.deepcopy(frame)
        sanitized_frame.pop("bakedCurve", None)
        sanitized_frames.append(sanitized_frame)
    return sanitized_frames or None


def sanitize_property_snapshot_for_training(prop: dict[str, Any]) -> dict[str, Any]:
    sanitized = copy.deepcopy(prop)

    keyframes = sanitize_keyframes_for_training(sanitized.get("keyframes"))
    if keyframes:
        sanitized["keyframes"] = keyframes
    else:
        sanitized.pop("keyframes", None)

    for nested_key in ("properties", "internalProperties"):
        nested = sanitized.get(nested_key)
        if isinstance(nested, list):
            sanitized[nested_key] = [
                sanitize_property_snapshot_for_training(child)
                for child in nested
                if isinstance(child, dict)
            ]
            if not sanitized[nested_key]:
                sanitized.pop(nested_key, None)

    return sanitized


def sanitize_component_snapshot_for_training(component_snapshot: dict[str, Any]) -> dict[str, Any]:
    sanitized = copy.deepcopy(component_snapshot)
    for prop_key in ("properties", "internalProperties"):
        properties = sanitized.get(prop_key)
        if isinstance(properties, list):
            sanitized[prop_key] = [
                sanitize_property_snapshot_for_training(prop)
                for prop in properties
                if isinstance(prop, dict)
            ]
            if not sanitized[prop_key]:
                sanitized.pop(prop_key, None)
    return sanitized


def sanitize_call_for_training(call: dict[str, Any]) -> dict[str, Any]:
    sanitized = copy.deepcopy(call)
    if get_tool_name(sanitized) != "apply_clip_component_snapshot":
        return sanitized
    args = get_args(sanitized)
    component_snapshot = args.get("componentSnapshot")
    if isinstance(component_snapshot, dict):
        args["componentSnapshot"] = sanitize_component_snapshot_for_training(component_snapshot)
    return sanitized


def is_owned_followup(step_head: dict[str, Any], candidate: dict[str, Any]) -> bool:
    head_tool = get_tool_name(step_head)
    candidate_tool = get_tool_name(candidate)
    head_args = get_args(step_head)
    candidate_args = get_args(candidate)

    if head_tool in CLIP_STEP_TOOLS:
        return (
            candidate_tool == "apply_clip_component_snapshot"
            and candidate_args.get("clipAlias") == head_args.get("clipAlias")
        )
    return False


def build_project_item_index(tool_calls: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for call in tool_calls:
        tool = get_tool_name(call)
        args = get_args(call)
        if tool == "import_media_item":
            alias = args.get("projectItemAlias")
            if alias:
                index[alias] = {
                    "kind": "media",
                    "name": Path(str(args.get("filePath") or alias)).name,
                    "filePath": args.get("filePath"),
                    "allowOffline": bool(args.get("allowOffline", False)),
                }
        elif tool == "create_sequence_asset":
            alias = args.get("projectItemAlias")
            if alias:
                index[alias] = {
                    "kind": "sequence_asset",
                    "name": args.get("name"),
                    "sequenceAlias": args.get("sequenceAlias"),
                }
        elif tool == "create_generated_project_item":
            alias = args.get("projectItemAlias")
            if alias:
                index[alias] = {
                    "kind": "generated_item",
                    "name": args.get("name"),
                    "generatorType": args.get("generatorType"),
                }
    return index


def infer_source_asset(
    step_head: dict[str, Any],
    project_item_index: dict[str, dict[str, Any]],
    sequence_complete_step_by_alias: dict[str, int],
) -> dict[str, Any] | None:
    tool = get_tool_name(step_head)
    args = get_args(step_head)

    if tool == "create_graphic_clip":
        source_asset = {
            "kind": "text_graphic",
            "name": args.get("name"),
            "textContent": copy.deepcopy(args.get("textContent") or []),
            "graphicCacheKey": args.get("graphicCacheKey"),
            "aeProjectPath": args.get("aeProjectPath"),
            "mogrtPath": args.get("mogrtPath"),
        }
        if args.get("sourceProjectItemAlias") is not None:
            source_asset["sourceProjectItemAlias"] = args.get("sourceProjectItemAlias")
        if isinstance(args.get("sourceMaterial"), dict):
            source_asset["sourceMaterial"] = copy.deepcopy(args.get("sourceMaterial"))
        return source_asset

    project_item_alias = args.get("projectItemAlias")
    if not project_item_alias:
        return None
    item = project_item_index.get(project_item_alias)
    if not item:
        return {
            "kind": "unknown_project_item",
            "projectItemAlias": project_item_alias,
        }

    if item["kind"] == "media":
        file_path = item.get("filePath")
        suffix = Path(str(file_path or "")).suffix.lower()
        media_kind = "unknown"
        if suffix in {".mp4", ".mov", ".mxf", ".avi", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg", ".wmv", ".flv"}:
            media_kind = "video"
        elif suffix in {".mp3", ".wav", ".aif", ".aiff", ".m4a", ".aac", ".flac", ".ogg"}:
            media_kind = "audio"
        elif suffix in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp", ".psd", ".ai", ".svg", ".exr"}:
            media_kind = "image"
        return {
            "kind": media_kind,
            "name": item.get("name"),
            "projectItemAlias": project_item_alias,
            "filePath": file_path,
            "allowOffline": item.get("allowOffline"),
        }

    if item["kind"] == "sequence_asset":
        return {
            "kind": "sequence_render",
            "name": item.get("name"),
            "projectItemAlias": project_item_alias,
            "sequenceAlias": item.get("sequenceAlias"),
            "upstreamSequenceCompleteStepIndex": sequence_complete_step_by_alias.get(str(item.get("sequenceAlias"))),
        }

    return copy.deepcopy(item)


def infer_media_type(file_path: str | None) -> str:
    if not file_path:
        return "unknown"
    suffix = Path(file_path).suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp", ".psd", ".ai", ".svg", ".exr"}:
        return "image"
    if suffix in {".mp4", ".mov", ".mxf", ".avi", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg", ".wmv", ".flv"}:
        return "video"
    if suffix in {".mp3", ".wav", ".aif", ".aiff", ".m4a", ".aac", ".flac", ".ogg"}:
        return "audio"
    return "unknown"


def ensure_sequence_track(sequence_entry: dict[str, Any], track_type: str, track_index: int) -> dict[str, Any]:
    key = "videoTracks" if track_type == "video" else "audioTracks"
    tracks: dict[int, dict[str, Any]] = sequence_entry[key]
    if track_index not in tracks:
        tracks[track_index] = {
            "index": track_index,
            "clips": [],
            "transitions": [],
        }
    return tracks[track_index]


def component_identity(component_snapshot: dict[str, Any]) -> tuple[Any, Any, Any]:
    return (
        component_snapshot.get("index"),
        component_snapshot.get("matchName"),
        component_snapshot.get("displayName"),
    )


def upsert_component_snapshot(clip_entry: dict[str, Any], component_snapshot: dict[str, Any]) -> None:
    identity = component_identity(component_snapshot)
    components = clip_entry["components"]
    for index, existing in enumerate(components):
        if component_identity(existing) == identity:
            components[index] = copy.deepcopy(component_snapshot)
            return
    components.append(copy.deepcopy(component_snapshot))


def normalize_clip_end_time(args: dict[str, Any]) -> tuple[float | None, float | None]:
    start_time = args.get("startTimeSeconds")
    if start_time is None:
        start_time = 0.0
    start_time = float(start_time)

    if args.get("durationSeconds") is not None:
        duration = float(args["durationSeconds"])
    else:
        source_in = float(args.get("sourceInSeconds") or 0.0)
        source_out = float(args.get("sourceOutSeconds") or source_in)
        duration = max(0.0, source_out - source_in)
    return duration, start_time + duration


def make_empty_state(tool_plan: dict[str, Any]) -> dict[str, Any]:
    project_meta = tool_plan.get("project") or {}
    return {
        "project": {
            "name": project_meta.get("name"),
            "sourceProjectPath": project_meta.get("sourceProjectPath"),
            "targetProjectPath": tool_plan.get("targetProjectPath"),
        },
        "activeSequenceAlias": None,
        "bins": {},
        "projectItems": {},
        "sequences": {},
        "clipIndex": {},
        "transitionIndex": {},
    }


def apply_call_to_state(state: dict[str, Any], call: dict[str, Any]) -> None:
    tool = get_tool_name(call)
    args = get_args(call)

    if tool == "create_project":
        project_entry = state["project"]
        project_entry["name"] = args.get("projectName", project_entry.get("name"))
        project_entry["targetProjectPath"] = args.get("projectPath", project_entry.get("targetProjectPath"))
        return

    if tool == "create_bin":
        alias = args.get("itemAlias")
        if alias:
            state["bins"][alias] = {
                "alias": alias,
                "name": args.get("name"),
                "parentAlias": args.get("parentAlias"),
            }
        return

    if tool == "import_media_item":
        alias = args.get("projectItemAlias")
        if alias:
            file_path = args.get("filePath")
            state["projectItems"][alias] = {
                "alias": alias,
                "kind": "media",
                "name": Path(file_path).name if file_path else alias,
                "filePath": file_path,
                "mediaType": infer_media_type(file_path),
                "parentAlias": args.get("parentAlias"),
                "allowOffline": bool(args.get("allowOffline", False)),
            }
        return

    if tool == "create_generated_project_item":
        alias = args.get("projectItemAlias")
        if alias:
            state["projectItems"][alias] = {
                "alias": alias,
                "kind": "generated_item",
                "name": args.get("name"),
                "generatorType": args.get("generatorType"),
                "parentAlias": args.get("parentAlias"),
            }
        return

    if tool == "create_sequence_asset":
        sequence_alias = args.get("sequenceAlias")
        project_item_alias = args.get("projectItemAlias")
        if sequence_alias:
            state["sequences"][sequence_alias] = {
                "alias": sequence_alias,
                "projectItemAlias": project_item_alias,
                "name": args.get("name"),
                "parentAlias": args.get("parentAlias"),
                "videoTrackCount": 0,
                "audioTrackCount": 0,
                "videoTracks": {},
                "audioTracks": {},
                "markers": [],
            }
        if project_item_alias:
            state["projectItems"][project_item_alias] = {
                "alias": project_item_alias,
                "kind": "sequence_asset",
                "name": args.get("name"),
                "sequenceAlias": sequence_alias,
                "parentAlias": args.get("parentAlias"),
            }
        return

    if tool == "activate_sequence":
        state["activeSequenceAlias"] = args.get("sequenceAlias")
        return

    if tool == "ensure_sequence_track_count":
        sequence_alias = args.get("sequenceAlias")
        sequence_entry = state["sequences"].get(sequence_alias)
        if not sequence_entry:
            return
        video_count = int(args.get("videoTrackCount") or 0)
        audio_count = int(args.get("audioTrackCount") or 0)
        sequence_entry["videoTrackCount"] = max(sequence_entry["videoTrackCount"], video_count)
        sequence_entry["audioTrackCount"] = max(sequence_entry["audioTrackCount"], audio_count)
        for track_index in range(video_count):
            ensure_sequence_track(sequence_entry, "video", track_index)
        for track_index in range(audio_count):
            ensure_sequence_track(sequence_entry, "audio", track_index)
        return

    if tool == "create_clip_from_project_item":
        sequence_alias = args.get("sequenceAlias")
        track_type = str(args.get("trackType") or "video")
        track_index = int(args.get("trackIndex") or 0)
        clip_alias = args.get("clipAlias")
        sequence_entry = state["sequences"].get(sequence_alias)
        if not clip_alias or not sequence_entry:
            return
        track_entry = ensure_sequence_track(sequence_entry, track_type, track_index)
        duration, end_time = normalize_clip_end_time(args)
        clip_entry = {
            "alias": clip_alias,
            "kind": "project_item_clip",
            "name": args.get("name"),
            "sequenceAlias": sequence_alias,
            "trackType": track_type,
            "trackIndex": track_index,
            "projectItemAlias": args.get("projectItemAlias"),
            "sourceType": args.get("sourceType"),
            "startTimeSeconds": float(args.get("startTimeSeconds") or 0.0),
            "durationSeconds": duration,
            "endTimeSeconds": end_time,
            "sourceInSeconds": float(args.get("sourceInSeconds") or 0.0),
            "sourceOutSeconds": float(args.get("sourceOutSeconds") or 0.0),
            "disabled": bool(args.get("disabled", False)),
            "components": [],
        }
        # Only project it when reversed: this dict is not None-filtered, and the
        # state JSON is token-sensitive (~85% of clips play forward).
        if args.get("playBackwards"):
            clip_entry["playBackwards"] = True
        track_entry["clips"].append(clip_entry)
        state["clipIndex"][clip_alias] = clip_entry
        return

    if tool == "create_graphic_clip":
        sequence_alias = args.get("sequenceAlias")
        track_index = int(args.get("trackIndex") or 0)
        clip_alias = args.get("clipAlias")
        sequence_entry = state["sequences"].get(sequence_alias)
        if not clip_alias or not sequence_entry:
            return
        track_entry = ensure_sequence_track(sequence_entry, "video", track_index)
        duration, end_time = normalize_clip_end_time(args)
        clip_entry = {
            "alias": clip_alias,
            "kind": "graphic_clip",
            "name": args.get("name"),
            "sequenceAlias": sequence_alias,
            "trackType": "video",
            "trackIndex": track_index,
            "startTimeSeconds": float(args.get("startTimeSeconds") or 0.0),
            "durationSeconds": duration,
            "endTimeSeconds": end_time,
            "disabled": bool(args.get("disabled", False)),
            "playBackwards": True if args.get("playBackwards") else None,
            "textContent": copy.deepcopy(args.get("textContent") or []),
            "graphicCacheKey": args.get("graphicCacheKey"),
            "aeProjectPath": args.get("aeProjectPath"),
            "mogrtPath": args.get("mogrtPath"),
            "sourceProjectItemAlias": args.get("sourceProjectItemAlias"),
            "sourceMaterial": copy.deepcopy(args.get("sourceMaterial")) if isinstance(args.get("sourceMaterial"), dict) else None,
            "components": [],
        }
        clip_entry = {key: value for key, value in clip_entry.items() if value is not None}
        track_entry["clips"].append(clip_entry)
        state["clipIndex"][clip_alias] = clip_entry
        return

    if tool == "apply_clip_component_snapshot":
        clip_alias = args.get("clipAlias")
        component_snapshot = args.get("componentSnapshot")
        if clip_alias and isinstance(component_snapshot, dict):
            clip_entry = state["clipIndex"].get(clip_alias)
            if clip_entry is not None:
                upsert_component_snapshot(
                    clip_entry,
                    sanitize_component_snapshot_for_training(component_snapshot),
                )
        return

    if tool == "create_transition_from_snapshot":
        sequence_alias = args.get("sequenceAlias")
        track_type = str(args.get("trackType") or "video")
        track_index = int(args.get("trackIndex") or 0)
        transition_alias = args.get("transitionAlias")
        sequence_entry = state["sequences"].get(sequence_alias)
        if not transition_alias or not sequence_entry:
            return
        track_entry = ensure_sequence_track(sequence_entry, track_type, track_index)
        snapshot = copy.deepcopy(args.get("snapshot") or {})
        transition_entry = {
            "alias": transition_alias,
            "name": snapshot.get("name"),
            "matchName": snapshot.get("matchName"),
            "sequenceAlias": sequence_alias,
            "trackType": track_type,
            "trackIndex": track_index,
            "nearTimeSeconds": float(args.get("nearTimeSeconds") or 0.0),
            "startTimeSeconds": snapshot.get("startTimeSeconds"),
            "endTimeSeconds": snapshot.get("endTimeSeconds"),
            "durationSeconds": snapshot.get("durationSeconds"),
            "disabled": snapshot.get("disabled"),
            "snapshot": snapshot,
        }
        track_entry["transitions"].append(transition_entry)
        state["transitionIndex"][transition_alias] = transition_entry
        return

    if tool == "add_sequence_marker":
        sequence_alias = args.get("sequenceAlias")
        sequence_entry = state["sequences"].get(sequence_alias)
        if sequence_entry is None:
            return
        sequence_entry["markers"].append(
            {
                "name": args.get("name"),
                "comments": args.get("comments"),
                "markerType": args.get("markerType"),
                "startTimeSeconds": float(args.get("startTimeSeconds") or 0.0),
                "durationSeconds": float(args.get("durationSeconds") or 0.0),
            }
        )
        return


def sorted_clip_snapshots(clips: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def key(entry: dict[str, Any]) -> tuple[Any, Any, Any]:
        return (
            entry.get("startTimeSeconds", 0.0),
            entry.get("trackIndex", 0),
            entry.get("alias", ""),
        )

    return [copy.deepcopy(entry) for entry in sorted(clips, key=key)]


def sorted_transition_snapshots(transitions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def key(entry: dict[str, Any]) -> tuple[Any, Any]:
        return (
            entry.get("nearTimeSeconds", 0.0),
            entry.get("alias", ""),
        )

    return [copy.deepcopy(entry) for entry in sorted(transitions, key=key)]


def snapshot_sequence(sequence_entry: dict[str, Any]) -> dict[str, Any]:
    video_tracks = []
    for track_index in sorted(sequence_entry["videoTracks"]):
        track_entry = sequence_entry["videoTracks"][track_index]
        video_tracks.append(
            {
                "index": track_index,
                "clips": sorted_clip_snapshots(track_entry["clips"]),
                "transitions": sorted_transition_snapshots(track_entry["transitions"]),
            }
        )

    audio_tracks = []
    for track_index in sorted(sequence_entry["audioTracks"]):
        track_entry = sequence_entry["audioTracks"][track_index]
        audio_tracks.append(
            {
                "index": track_index,
                "clips": sorted_clip_snapshots(track_entry["clips"]),
                "transitions": sorted_transition_snapshots(track_entry["transitions"]),
            }
        )

    markers = sorted(
        (copy.deepcopy(marker) for marker in sequence_entry["markers"]),
        key=lambda marker: (marker.get("startTimeSeconds", 0.0), marker.get("name") or ""),
    )

    return {
        "alias": sequence_entry["alias"],
        "projectItemAlias": sequence_entry.get("projectItemAlias"),
        "name": sequence_entry.get("name"),
        "parentAlias": sequence_entry.get("parentAlias"),
        "videoTrackCount": sequence_entry.get("videoTrackCount", 0),
        "audioTrackCount": sequence_entry.get("audioTrackCount", 0),
        "videoTracks": video_tracks,
        "audioTracks": audio_tracks,
        "markers": markers,
    }


def snapshot_state(state: dict[str, Any]) -> dict[str, Any]:
    bins = [copy.deepcopy(entry) for _, entry in sorted(state["bins"].items())]
    project_items = [copy.deepcopy(entry) for _, entry in sorted(state["projectItems"].items())]
    sequences = [snapshot_sequence(entry) for _, entry in sorted(state["sequences"].items())]
    return {
        "project": copy.deepcopy(state["project"]),
        "activeSequenceAlias": state.get("activeSequenceAlias"),
        "bins": bins,
        "projectItems": project_items,
        "sequences": sequences,
    }


def summarize_state(state: dict[str, Any]) -> dict[str, Any]:
    clip_count = 0
    graphic_clip_count = 0
    transition_count = 0
    marker_count = 0
    for sequence_entry in state["sequences"].values():
        marker_count += len(sequence_entry["markers"])
        for track_entry in sequence_entry["videoTracks"].values():
            clip_count += len(track_entry["clips"])
            transition_count += len(track_entry["transitions"])
            graphic_clip_count += sum(1 for clip in track_entry["clips"] if clip.get("kind") == "graphic_clip")
        for track_entry in sequence_entry["audioTracks"].values():
            clip_count += len(track_entry["clips"])
            transition_count += len(track_entry["transitions"])
    return {
        "binCount": len(state["bins"]),
        "projectItemCount": len(state["projectItems"]),
        "sequenceCount": len(state["sequences"]),
        "clipCount": clip_count,
        "graphicClipCount": graphic_clip_count,
        "transitionCount": transition_count,
        "markerCount": marker_count,
        "activeSequenceAlias": state.get("activeSequenceAlias"),
    }


def snapshot_current_sequence_state(state: dict[str, Any], sequence_alias: str | None) -> dict[str, Any] | None:
    if not sequence_alias:
        return None
    sequence_entry = state["sequences"].get(sequence_alias)
    if sequence_entry is None:
        return None
    return snapshot_sequence(sequence_entry)


def group_calls_by_sequence(tool_calls: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    preamble: list[dict[str, Any]] = []
    sequence_blocks: list[dict[str, Any]] = []
    active_block: dict[str, Any] | None = None

    index = 0
    while index < len(tool_calls):
        call = tool_calls[index]
        tool = get_tool_name(call)
        args = get_args(call)

        if tool == "create_sequence_asset":
            active_block = {
                "sequenceAlias": args.get("sequenceAlias"),
                "sequenceName": args.get("name"),
                "sequenceToolCalls": [copy.deepcopy(call)],
            }
            sequence_blocks.append(active_block)
            index += 1
            continue

        if active_block is None:
            preamble.append(copy.deepcopy(call))
        else:
            active_block["sequenceToolCalls"].append(copy.deepcopy(call))
        index += 1

    return preamble, sequence_blocks


def build_steps_payload(tool_plan: dict[str, Any], input_path: Path) -> dict[str, Any]:
    raw_tool_calls = tool_plan.get("toolCalls")
    if not isinstance(raw_tool_calls, list):
        raise ValueError("Input file does not contain a `toolCalls` list.")

    project_item_index = build_project_item_index(raw_tool_calls)
    preamble, sequence_blocks = group_calls_by_sequence(raw_tool_calls)
    state = make_empty_state(tool_plan)
    for call in preamble:
        apply_call_to_state(state, call)
    steps: list[dict[str, Any]] = []
    sequence_step_indexes: dict[str, list[int]] = defaultdict(list)
    sequence_complete_step_by_alias: dict[str, int] = {}
    step_index = 1

    for block in sequence_blocks:
        sequence_alias = block.get("sequenceAlias")
        sequence_name = block.get("sequenceName")
        sequence_calls = block.get("sequenceToolCalls") or []
        call_index = 0
        while call_index < len(sequence_calls):
            call = sequence_calls[call_index]
            tool = get_tool_name(call)

            if tool in CLIP_STEP_TOOLS:
                gt_calls = [sanitize_call_for_training(call)]
                call_index += 1
                while call_index < len(sequence_calls) and is_owned_followup(call, sequence_calls[call_index]):
                    gt_calls.append(sanitize_call_for_training(sequence_calls[call_index]))
                    call_index += 1

                step_record = {
                    "index": step_index,
                    "stepType": "clip_insert",
                    "sequenceAlias": sequence_alias,
                    "sequenceName": sequence_name,
                    "sourceAsset": infer_source_asset(call, project_item_index, sequence_complete_step_by_alias),
                    "currentProjectStateMetadata": snapshot_state(state),
                    "currentSequenceStateMetadata": snapshot_current_sequence_state(state, sequence_alias),
                    "currentStateSummary": summarize_state(state),
                    "currentRenderVideo": None,
                    "gtToolCalls": gt_calls,
                    "gtToolSteps": [entry.get("step") for entry in gt_calls],
                }
                steps.append(step_record)
                if sequence_alias:
                    sequence_step_indexes[str(sequence_alias)].append(step_index)
                for gt_call in gt_calls:
                    apply_call_to_state(state, gt_call)
                step_index += 1
                continue

            if tool in TRANSITION_STEP_TOOLS:
                gt_calls = [sanitize_call_for_training(call)]
                step_record = {
                    "index": step_index,
                    "stepType": "transition_insert",
                    "sequenceAlias": sequence_alias,
                    "sequenceName": sequence_name,
                    "sourceAsset": None,
                    "currentProjectStateMetadata": snapshot_state(state),
                    "currentSequenceStateMetadata": snapshot_current_sequence_state(state, sequence_alias),
                    "currentStateSummary": summarize_state(state),
                    "currentRenderVideo": None,
                    "gtToolCalls": gt_calls,
                    "gtToolSteps": [entry.get("step") for entry in gt_calls],
                }
                steps.append(step_record)
                if sequence_alias:
                    sequence_step_indexes[str(sequence_alias)].append(step_index)
                apply_call_to_state(state, gt_calls[0])
                step_index += 1
                call_index += 1
                continue

            apply_call_to_state(state, call)
            call_index += 1

        # After the last clip-like step in this sequence, emit a sequence completion step.
        completion_step = {
            "index": step_index,
            "stepType": "sequence_complete",
            "sequenceAlias": sequence_alias,
            "sequenceName": sequence_name,
            "sourceAsset": None,
            "currentProjectStateMetadata": snapshot_state(state),
            "currentSequenceStateMetadata": snapshot_current_sequence_state(state, sequence_alias),
            "currentStateSummary": summarize_state(state),
            "currentRenderVideo": None,
            "gtToolCalls": [],
            "gtToolSteps": [],
            "gtRenderTarget": {
                "sequenceAlias": sequence_alias,
                "sequenceName": sequence_name,
            },
        }
        steps.append(completion_step)
        if sequence_alias:
            sequence_step_indexes[str(sequence_alias)].append(step_index)
            sequence_complete_step_by_alias[str(sequence_alias)] = step_index
        step_index += 1

    return {
        "version": 1,
        "generatedAt": now_iso(),
        "sourceToolCallsPath": str(input_path),
        "sourceJsonPath": tool_plan.get("sourceJsonPath"),
        "targetProjectPath": tool_plan.get("targetProjectPath"),
        "project": copy.deepcopy(tool_plan.get("project") or {}),
        "sequenceBuildOrder": copy.deepcopy(tool_plan.get("sequenceBuildOrder") or []),
        "initialProjectStateMetadata": snapshot_state(make_empty_state(tool_plan)),
        "steps": steps,
        "sequenceStepIndexes": dict(sequence_step_indexes),
        "stats": {
            "sequenceCount": len(sequence_blocks),
            "stepCount": len(steps),
            "clipInsertStepCount": sum(1 for step in steps if step["stepType"] == "clip_insert"),
            "transitionInsertStepCount": sum(1 for step in steps if step["stepType"] == "transition_insert"),
            "sequenceCompleteStepCount": sum(1 for step in steps if step["stepType"] == "sequence_complete"),
            "maxSequenceDepth": max((item.get("depth", 0) for item in tool_plan.get("sequenceBuildOrder") or [] if isinstance(item, dict)), default=0),
        },
        "warnings": copy.deepcopy(tool_plan.get("warnings") or []),
    }


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve() if args.output else input_path.with_suffix(".forward_steps.json")

    tool_plan = load_json(input_path)
    output = build_steps_payload(tool_plan, input_path)
    write_json(output_path, output, indent=args.indent)

    print(
        json.dumps(
            {
                "outputPath": str(output_path),
                "stats": output["stats"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

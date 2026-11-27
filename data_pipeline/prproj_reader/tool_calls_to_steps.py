#!/usr/bin/env python3
"""Convert a reconstruction tool-call plan into clip/transition training steps.

Output schema:
1. `setupToolCalls`: non-step calls that must run before the first clip/transition step.
2. `steps[*].contextToolCallsBefore`: non-step calls between the previous step and this step.
3. `steps[*].sourceAsset`: source material descriptor for clip steps.
4. `steps[*].gtToolCalls`: the clip/transition creation call plus its owned follow-up calls.
5. `steps[*].currentRenderVideo`: reserved placeholder for later rendering.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TARGET_STEP_TOOLS = {
    "create_clip_from_project_item": ("clip", "project_item"),
    "create_graphic_clip": ("clip", "graphic"),
    "create_transition_from_snapshot": ("transition", None),
}

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".webp",
    ".psd",
    ".ai",
    ".svg",
    ".exr",
}
VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".mxf",
    ".avi",
    ".mkv",
    ".webm",
    ".m4v",
    ".mpeg",
    ".mpg",
    ".wmv",
    ".flv",
}
AUDIO_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".aif",
    ".aiff",
    ".m4a",
    ".aac",
    ".flac",
    ".ogg",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Split a reconstruction tool-call plan into step-wise clip/transition "
            "examples for training-data construction."
        )
    )
    parser.add_argument("input", help="Path to the tool_calls.json file.")
    parser.add_argument(
        "-o",
        "--output",
        help="Output path. Defaults to <input>.steps.json",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="Indentation for the generated JSON output. Defaults to 2.",
    )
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
    if isinstance(args, dict):
        return args
    return {}


def infer_media_type(file_path: str | None) -> str:
    if not file_path:
        return "unknown"
    suffix = Path(file_path).suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    if suffix in AUDIO_EXTENSIONS:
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
                upsert_component_snapshot(clip_entry, component_snapshot)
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

    if tool == "save_project":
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


def is_owned_followup(step_head: dict[str, Any], candidate: dict[str, Any]) -> bool:
    head_tool = get_tool_name(step_head)
    candidate_tool = get_tool_name(candidate)
    head_args = get_args(step_head)
    candidate_args = get_args(candidate)

    if head_tool in {"create_clip_from_project_item", "create_graphic_clip"}:
        return (
            candidate_tool == "apply_clip_component_snapshot"
            and candidate_args.get("clipAlias") == head_args.get("clipAlias")
        )
    return False


def partition_tool_calls(tool_calls: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    setup_tool_calls: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    pending_context: list[dict[str, Any]] = []

    index = 0
    while index < len(tool_calls):
        call = tool_calls[index]
        tool = get_tool_name(call)
        if tool in TARGET_STEP_TOOLS:
            gt_tool_calls = [call]
            index += 1
            while index < len(tool_calls) and is_owned_followup(call, tool_calls[index]):
                gt_tool_calls.append(tool_calls[index])
                index += 1

            if not steps:
                setup_tool_calls = pending_context
                context_before = []
            else:
                context_before = pending_context

            steps.append(
                {
                    "headTool": tool,
                    "contextToolCallsBefore": copy.deepcopy(context_before),
                    "gtToolCalls": copy.deepcopy(gt_tool_calls),
                }
            )
            pending_context = []
            continue

        pending_context.append(call)
        index += 1

    trailing_tool_calls = copy.deepcopy(pending_context)
    return copy.deepcopy(setup_tool_calls), steps, trailing_tool_calls


def sequence_alias_to_step_indexes(steps: list[dict[str, Any]]) -> dict[str, list[int]]:
    step_indexes: dict[str, list[int]] = defaultdict(list)
    for step_index, step in enumerate(steps, start=1):
        head_args = get_args(step["gtToolCalls"][0])
        sequence_alias = head_args.get("sequenceAlias")
        if sequence_alias:
            step_indexes[str(sequence_alias)].append(step_index)
    return step_indexes


def describe_source_asset(
    step_head: dict[str, Any],
    state: dict[str, Any],
    sequence_step_indexes: dict[str, list[int]],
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

    if tool != "create_clip_from_project_item":
        return None

    project_item_alias = args.get("projectItemAlias")
    if not project_item_alias:
        return None

    project_item = state["projectItems"].get(project_item_alias)
    if project_item is None:
        return {
            "kind": "unknown_project_item",
            "projectItemAlias": project_item_alias,
        }

    if project_item.get("kind") == "media":
        return {
            "kind": project_item.get("mediaType"),
            "name": project_item.get("name"),
            "projectItemAlias": project_item_alias,
            "filePath": project_item.get("filePath"),
            "allowOffline": project_item.get("allowOffline"),
        }

    if project_item.get("kind") == "sequence_asset":
        sequence_alias = project_item.get("sequenceAlias")
        upstream_steps = copy.deepcopy(sequence_step_indexes.get(str(sequence_alias), []))
        return {
            "kind": "sequence_render",
            "name": project_item.get("name"),
            "projectItemAlias": project_item_alias,
            "sequenceAlias": sequence_alias,
            "upstreamStepIndexes": upstream_steps,
            "upstreamLastStepIndex": upstream_steps[-1] if upstream_steps else None,
            "renderVideo": None,
        }

    return {
        "kind": str(project_item.get("kind") or "unknown"),
        "projectItemAlias": project_item_alias,
        "name": project_item.get("name"),
    }


def clip_stub_for_context(clip_entry: dict[str, Any] | None) -> dict[str, Any] | None:
    if clip_entry is None:
        return None
    return {
        "alias": clip_entry.get("alias"),
        "name": clip_entry.get("name"),
        "kind": clip_entry.get("kind"),
        "trackType": clip_entry.get("trackType"),
        "trackIndex": clip_entry.get("trackIndex"),
        "startTimeSeconds": clip_entry.get("startTimeSeconds"),
        "endTimeSeconds": clip_entry.get("endTimeSeconds"),
        "durationSeconds": clip_entry.get("durationSeconds"),
    }


def describe_transition_context(step_head: dict[str, Any], state: dict[str, Any]) -> dict[str, Any] | None:
    args = get_args(step_head)
    sequence_alias = args.get("sequenceAlias")
    track_type = str(args.get("trackType") or "video")
    track_index = int(args.get("trackIndex") or 0)
    near_time = float(args.get("nearTimeSeconds") or 0.0)

    sequence_entry = state["sequences"].get(sequence_alias)
    if sequence_entry is None:
        return None
    track_key = "videoTracks" if track_type == "video" else "audioTracks"
    track_entry = sequence_entry[track_key].get(track_index)
    if track_entry is None:
        return None

    clips = sorted(
        track_entry["clips"],
        key=lambda clip: (clip.get("startTimeSeconds", 0.0), clip.get("endTimeSeconds", 0.0), clip.get("alias", "")),
    )
    left_clip = None
    right_clip = None
    for clip in clips:
        clip_start = float(clip.get("startTimeSeconds") or 0.0)
        clip_end = float(clip.get("endTimeSeconds") or clip_start)
        if clip_end <= near_time and (left_clip is None or clip_end >= float(left_clip.get("endTimeSeconds") or 0.0)):
            left_clip = clip
        if clip_start >= near_time and (right_clip is None or clip_start <= float(right_clip.get("startTimeSeconds") or clip_start)):
            right_clip = clip
        if clip_start <= near_time <= clip_end:
            if left_clip is None or abs(near_time - clip_end) < abs(near_time - float(left_clip.get("endTimeSeconds") or 0.0)):
                left_clip = clip
            if right_clip is None or abs(clip_start - near_time) < abs(float(right_clip.get("startTimeSeconds") or clip_start) - near_time):
                right_clip = clip

    return {
        "sequenceAlias": sequence_alias,
        "trackType": track_type,
        "trackIndex": track_index,
        "nearTimeSeconds": near_time,
        "leftClip": clip_stub_for_context(left_clip),
        "rightClip": clip_stub_for_context(right_clip),
    }


def sequence_name(state: dict[str, Any], sequence_alias: str | None) -> str | None:
    if not sequence_alias:
        return None
    sequence_entry = state["sequences"].get(sequence_alias)
    if sequence_entry is None:
        return None
    return sequence_entry.get("name")


def build_step_record(
    step_index: int,
    step_group: dict[str, Any],
    state: dict[str, Any],
    sequence_step_indexes: dict[str, list[int]],
) -> dict[str, Any]:
    head_call = step_group["gtToolCalls"][0]
    head_tool = get_tool_name(head_call)
    head_args = get_args(head_call)
    entity_type, clip_kind = TARGET_STEP_TOOLS[head_tool]

    sequence_alias = head_args.get("sequenceAlias")
    if entity_type == "clip":
        entity_alias = head_args.get("clipAlias")
    else:
        entity_alias = head_args.get("transitionAlias")

    start_time = head_args.get("startTimeSeconds")
    if entity_type == "transition":
        start_time = head_args.get("nearTimeSeconds")

    step_record = {
        "index": step_index,
        "entityType": entity_type,
        "clipKind": clip_kind,
        "entityAlias": entity_alias,
        "sequenceAlias": sequence_alias,
        "sequenceName": sequence_name(state, sequence_alias),
        "trackType": head_args.get("trackType", "video" if head_tool == "create_graphic_clip" else None),
        "trackIndex": head_args.get("trackIndex"),
        "timelineStartSeconds": start_time,
        "originalToolSteps": [call.get("step") for call in step_group["gtToolCalls"]],
        "contextToolCallsBefore": copy.deepcopy(step_group["contextToolCallsBefore"]),
        "contextToolStepsBefore": [call.get("step") for call in step_group["contextToolCallsBefore"]],
        "currentStateSummary": summarize_state(state),
        "currentRenderVideo": None,
        "sourceAsset": describe_source_asset(head_call, state, sequence_step_indexes),
        "transitionContext": describe_transition_context(head_call, state) if entity_type == "transition" else None,
        "gtToolCalls": copy.deepcopy(step_group["gtToolCalls"]),
    }
    return step_record


def build_steps_payload(tool_plan: dict[str, Any], input_path: Path) -> dict[str, Any]:
    raw_tool_calls = tool_plan.get("toolCalls")
    if not isinstance(raw_tool_calls, list):
        raise ValueError("Input file does not contain a `toolCalls` list.")

    setup_tool_calls, grouped_steps, trailing_tool_calls = partition_tool_calls(raw_tool_calls)
    sequence_step_indexes = sequence_alias_to_step_indexes(grouped_steps)

    state = make_empty_state(tool_plan)
    for call in setup_tool_calls:
        apply_call_to_state(state, call)
    setup_state_json = snapshot_state(state)

    steps_output: list[dict[str, Any]] = []
    for step_index, step_group in enumerate(grouped_steps, start=1):
        for call in step_group["contextToolCallsBefore"]:
            apply_call_to_state(state, call)
        step_record = build_step_record(step_index, step_group, state, sequence_step_indexes)
        steps_output.append(step_record)
        for call in step_group["gtToolCalls"]:
            apply_call_to_state(state, call)

    state_before_trailing = snapshot_state(state)
    for call in trailing_tool_calls:
        apply_call_to_state(state, call)

    step_counts = Counter(step["entityType"] for step in steps_output)
    output = {
        "version": 1,
        "generatedAt": now_iso(),
        "sourceToolCallsPath": str(input_path),
        "sourceJsonPath": tool_plan.get("sourceJsonPath"),
        "targetProjectPath": tool_plan.get("targetProjectPath"),
        "toolDefinitionPath": tool_plan.get("toolDefinitionPath"),
        "project": copy.deepcopy(tool_plan.get("project") or {}),
        "sequenceBuildOrder": copy.deepcopy(tool_plan.get("sequenceBuildOrder") or []),
        "setupToolCalls": copy.deepcopy(setup_tool_calls),
        "setupStateJson": setup_state_json,
        "steps": steps_output,
        "trailingToolCalls": copy.deepcopy(trailing_tool_calls),
        "stateBeforeTrailingToolCalls": state_before_trailing,
        "finalStateJson": snapshot_state(state),
        "stats": {
            "setupToolCallCount": len(setup_tool_calls),
            "stepCount": len(steps_output),
            "clipStepCount": step_counts.get("clip", 0),
            "transitionStepCount": step_counts.get("transition", 0),
            "trailingToolCallCount": len(trailing_tool_calls),
            "stepToolCounts": dict(Counter(get_tool_name(step["gtToolCalls"][0]) for step in grouped_steps)),
        },
        "warnings": copy.deepcopy(tool_plan.get("warnings") or []),
    }
    return output


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve() if args.output else input_path.with_suffix(".steps.json")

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

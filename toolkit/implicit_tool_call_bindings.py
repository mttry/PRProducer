#!/usr/bin/env python3
from __future__ import annotations

import copy
import hashlib
from typing import Any, Iterable


CREATE_TOOL = "create_clip_from_project_item"
GRAPHIC_CREATE_TOOL = "insert_graphic_clip"
IMPLICIT_CREATE_KEYS = {"clipAlias", "sequenceAlias", "projectItemAlias"}


def omit_audio_only_video_args(args: dict[str, Any]) -> None:
    """Omit the redundant no-linked-video pair for audio-only inserts."""
    if (str(args.get("trackType") or "").lower() == "audio"
            and args.get("suppressLinkedVideo") is True
            and args.get("videoTrackIndex", -1) == -1):
        args.pop("videoTrackIndex", None)
        args.pop("suppressLinkedVideo", None)


def omit_video_only_audio_args(args: dict[str, Any]) -> None:
    """Omit the no-linked-audio pair for video-only inserts."""
    if (str(args.get("trackType") or "").lower() == "video"
            and args.get("suppressLinkedAudio") is True
            and args.get("audioTrackIndex", -1) == -1
            and not any(key in args for key in (
                "linkedAudioClipAlias", "linkedAudioTrackIndex", "linkedInsertMode"))):
        args.pop("audioTrackIndex", None)
        args.pop("suppressLinkedAudio", None)


def strip_implicit_create_bindings(calls: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove context-derived sequence, asset, and current-clip operands."""
    result = copy.deepcopy(list(calls))
    created_aliases = {
        call.get("args", {}).get("clipAlias")
        for call in result
        if call.get("tool") == CREATE_TOOL and isinstance(call.get("args"), dict)
    }
    current_graphic_alias: str | None = None
    for call in result:
        if not isinstance(call.get("args"), dict):
            continue
        args = call["args"]
        if call.get("tool") == CREATE_TOOL:
            current_graphic_alias = None
            omit_audio_only_video_args(args)
            omit_video_only_audio_args(args)
            for key in IMPLICIT_CREATE_KEYS:
                args.pop(key, None)
        elif call.get("tool") == GRAPHIC_CREATE_TOOL:
            current_graphic_alias = args.get("clipAlias")
            args.pop("clipAlias", None)
            args.pop("sequenceAlias", None)
        elif call.get("tool") == "add_graphic_text_layer" and args.get("clipAlias") == current_graphic_alias:
            args.pop("clipAlias", None)
        elif args.get("clipAlias") in created_aliases:
            args.pop("clipAlias", None)
    return result


def _uses_current_clip(tool: Any) -> bool:
    name = str(tool or "")
    return (
        name.startswith("apply_")
        or name.startswith("set_clip_")
        or name in {
            "ensure_clip_effect",
            "set_graphic_group_transform",
            "add_graphic_text_layer",
            "add_graphic_shape_layer",
        }
    )


def _inferred_created_clip_alias(
    calls: list[dict[str, Any]], create_index: int, unavailable: set[str]
) -> str | None:
    for call in calls[create_index + 1 :]:
        if call.get("tool") in {CREATE_TOOL, GRAPHIC_CREATE_TOOL}:
            break
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        alias = args.get("clipAlias")
        if isinstance(alias, str) and alias and alias not in unavailable:
            return alias
    return None


def _allocated_clip_alias(
    calls: list[dict[str, Any]],
    create_index: int,
    sequence_alias: str | None,
    project_item_alias: str | None,
    unavailable: set[str],
) -> str:
    seed = f"{sequence_alias}|{project_item_alias}|{create_index}|{calls[create_index]}"
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:8]
    candidate = f"clip:{digest}"
    suffix = 1
    while candidate in unavailable:
        candidate = f"clip:{digest}{suffix:x}"
        suffix += 1
    return candidate


def complete_implicit_create_bindings(
    calls: Iterable[dict[str, Any]],
    *,
    default_sequence_alias: str | None = None,
    default_project_item_alias: str | None = None,
    existing_clip_aliases: Iterable[str] = (),
    preferred_bindings: Iterable[dict[str, Any]] = (),
    bind_insert_to_new_clip: bool = False,
) -> list[dict[str, Any]]:
    """Restore runtime operands omitted by the model-facing protocol.

    By default, a following call's clipAlias can identify the new clip for
    legacy data. With bind_insert_to_new_clip, the step input supplies the
    sequence/source and the renderer allocates an ID without consulting any
    model-predicted clip IDs; follow-up edits address that inserted clip.
    """
    result = copy.deepcopy(list(calls))
    unavailable = {value for value in existing_clip_aliases if isinstance(value, str)}
    preferred = [value for value in preferred_bindings if isinstance(value, dict)]
    create_ordinal = 0
    current_clip_alias: str | None = None
    for index, call in enumerate(result):
        if not isinstance(call.get("args"), dict):
            continue
        tool = call.get("tool")
        if tool not in {CREATE_TOOL, GRAPHIC_CREATE_TOOL}:
            args = call["args"]
            if (
                current_clip_alias
                and _uses_current_clip(call.get("tool"))
                and (bind_insert_to_new_clip or not isinstance(args.get("clipAlias"), str))
            ):
                args["clipAlias"] = current_clip_alias
            continue
        args = call["args"]
        if (tool == CREATE_TOOL and str(args.get("trackType") or "").lower() == "audio"
                and "videoTrackIndex" not in args and "suppressLinkedVideo" not in args):
            args["videoTrackIndex"] = -1
            args["suppressLinkedVideo"] = True
        if (tool == CREATE_TOOL and str(args.get("trackType") or "").lower() == "video"
                and "suppressLinkedAudio" not in args
                and args.get("audioTrackIndex", -1) == -1
                and not any(key in args for key in (
                    "linkedAudioClipAlias", "linkedAudioTrackIndex", "linkedInsertMode"))):
            args.setdefault("audioTrackIndex", -1)
            args["suppressLinkedAudio"] = True
        binding = preferred[create_ordinal] if tool == CREATE_TOOL and create_ordinal < len(preferred) else {}
        if tool == CREATE_TOOL:
            create_ordinal += 1
        if bind_insert_to_new_clip and default_sequence_alias:
            args["sequenceAlias"] = default_sequence_alias
        elif not isinstance(args.get("sequenceAlias"), str) and default_sequence_alias:
            args["sequenceAlias"] = default_sequence_alias
        if not isinstance(args.get("sequenceAlias"), str) and isinstance(binding.get("sequenceAlias"), str):
            args["sequenceAlias"] = binding["sequenceAlias"]
        if tool == CREATE_TOOL and bind_insert_to_new_clip and default_project_item_alias:
            args["projectItemAlias"] = default_project_item_alias
        elif tool == CREATE_TOOL and not isinstance(args.get("projectItemAlias"), str) and default_project_item_alias:
            args["projectItemAlias"] = default_project_item_alias
        if tool == CREATE_TOOL and not isinstance(args.get("projectItemAlias"), str) and isinstance(binding.get("projectItemAlias"), str):
            args["projectItemAlias"] = binding["projectItemAlias"]
        clip_alias = args.get("clipAlias")
        if bind_insert_to_new_clip:
            # Identify this insertion from its operation and source, not from
            # any model-predicted object ID in this or later tool calls.
            seed_args = {key: value for key, value in args.items() if not key.endswith("Alias")}
            seed_calls = [{"tool": tool, "args": seed_args}]
            clip_alias = _allocated_clip_alias(
                seed_calls,
                0,
                args.get("sequenceAlias"),
                args.get("projectItemAlias"),
                unavailable,
            )
            args["clipAlias"] = clip_alias
        elif not isinstance(clip_alias, str) or not clip_alias:
            clip_alias = binding.get("clipAlias") if isinstance(binding.get("clipAlias"), str) else None
            clip_alias = clip_alias or _inferred_created_clip_alias(result, index, unavailable)
            if not clip_alias:
                clip_alias = _allocated_clip_alias(
                    result,
                    index,
                    args.get("sequenceAlias"),
                    args.get("projectItemAlias"),
                    unavailable,
                )
            args["clipAlias"] = clip_alias
        current_clip_alias = clip_alias
        unavailable.add(clip_alias)
    return result


def adapt_text_graphic_inserts(calls, source_asset):
    """Accept either create tool for a source explicitly described as new text."""
    result = copy.deepcopy(list(calls))
    if source_asset.get('kind') != 'text_graphic' or source_asset.get('projectItemAlias'):
        return result
    for call in result:
        args = call.get('args', {})
        if call.get('tool') != CREATE_TOOL or args.get('projectItemAlias'):
            continue
        if str(args.get('trackType', 'video')).lower() != 'video':
            continue
        duration = args.get('durationSeconds')
        if duration is None:
            duration = float(args.get('sourceOutSeconds', 0)) - float(args.get('sourceInSeconds', 0))
        if duration < 0:
            raise ValueError('Graphic duration must not be negative')
        call['tool'] = 'insert_graphic_clip'
        call['args'] = {key: value for key, value in args.items() if key in {
            'clipAlias', 'sequenceAlias', 'trackIndex', 'startTimeSeconds', 'name',
            'disabled', 'playBackwards', 'sourceMaterial'}}
        call['args']['durationSeconds'] = duration
    return result

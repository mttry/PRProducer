#!/usr/bin/env python3
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from compact_v2_codec import collect_opaque_ids, decode_local_ids, encode_local_ids, encode_local_index, expand_root_item
from implicit_tool_call_bindings import complete_implicit_create_bindings


PROJECT_STATE_LABEL = "project_state_json"
ROLLOUT_HISTORY_LABEL = "previous_rollout_tool_calls_json"
ROLLOUT_HISTORY_HEADER = (
    "Self-forcing history:\n"
    "- The following previous tool calls are model rollout outputs, not GT.\n"
    "- Current/source render media are still GT renders for this step.\n"
    f"\n{ROLLOUT_HISTORY_LABEL}:\n"
)
SOURCE_ASSET_MARKER = "\nsource_asset_json:\n"
CURRENT_VIDEO_PATTERN = re.compile(r"Current state video:\s*<video>\s*", re.MULTILINE)
SIMULATED_CURRENT_STATE_TEXT = "Current state video omitted: using simulated self-forcing project state."
COMPACT_V2_CODEC = "compact-v2-root-local-id"
RASTER_IMAGE_SUFFIXES = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".psd", ".tif", ".tiff", ".webp"}
MEDIA_LIST_KEYS = {"image": "images", "video": "videos", "audio": "audios"}


def validate_payload_media_paths(payload: dict[str, Any]) -> dict[str, Any]:
    validated = copy.deepcopy(payload)
    missing: list[str] = []
    for list_key in MEDIA_LIST_KEYS.values():
        for media_path in validated.get(list_key) or []:
            path_text = str(media_path)
            if path_text.startswith(("http://", "https://", "data:")):
                continue
            if not Path(path_text).exists():
                missing.append(path_text)
    if missing:
        raise FileNotFoundError(
            "Self-forcing input media must match SFT; refusing to omit missing paths: "
            + ", ".join(missing[:3])
        )
    return validated


def unsupported_sft_media_paths(payload: dict[str, Any]) -> list[str]:
    unsupported: list[str] = []
    for media_path in payload.get("images") or []:
        path_text = str(media_path)
        if path_text.startswith(("http://", "https://", "data:")):
            continue
        suffix = Path(path_text).suffix.lower()
        if suffix and suffix not in RASTER_IMAGE_SUFFIXES:
            unsupported.append(path_text)
    return unsupported


def align_prompt_media_with_ms_swift(prompt_conversation: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mirror Swift's Qwen2.5-Omni template: media elements carry only their path."""
    aligned = copy.deepcopy(prompt_conversation)
    for message in aligned:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item_index, item in enumerate(content):
            if not isinstance(item, dict):
                continue
            media_type = item.get("type")
            if media_type not in MEDIA_LIST_KEYS:
                continue
            media_path = item.get(media_type)
            path_text = str(media_path) if media_path is not None else ""
            is_remote = path_text.startswith(("http://", "https://", "data:"))
            if path_text and not is_remote and not Path(path_text).exists():
                raise FileNotFoundError(
                    f"Self-forcing input media must match SFT; missing {media_type}: {path_text}"
                )
            if media_type == "image":
                suffix = Path(path_text).suffix.lower() if path_text else ""
                if suffix and suffix not in RASTER_IMAGE_SUFFIXES:
                    raise ValueError(f"Unsupported SFT image type for self-forcing: {path_text}")
            content[item_index] = {"type": media_type, media_type: media_path}
    return aligned


def sft_aligned_processor_kwargs() -> dict[str, Any]:
    # Swift preprocesses media before calling Qwen2_5OmniProcessor and passes no
    # per-row fps/nframes/pixel kwargs to that processor.
    return {}


def is_skippable_media_error(error: BaseException) -> bool:
    message = str(error).lower()
    return any(
        marker in message
        for marker in (
            "nframes should in interval",
            "total_frames=0",
            "total frames is 0",
            "absolute aspect ratio must be smaller than",
            "cannot identify image file",
            "failed to read video",
            "could not open",
        )
    )


def assistant_content(row: dict[str, Any]) -> str:
    for message in row.get("messages") or []:
        if isinstance(message, dict) and message.get("role") == "assistant":
            content = message.get("content")
            return content if isinstance(content, str) else ""
    return ""


def user_message(row: dict[str, Any]) -> dict[str, Any]:
    messages = row.get("messages") or []
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            return message
    raise ValueError("row does not contain a user message")


def try_parse_json_fragment(text: str) -> tuple[Any | None, str | None]:
    stripped = text.strip()
    if not stripped:
        return None, "empty_prediction"
    decoder = json.JSONDecoder(strict=False)
    last_error = None
    starts = sorted({start for char in ("{", "[") if (start := stripped.find(char)) >= 0})
    for start in starts:
        try:
            value, _end = decoder.raw_decode(stripped[start:])
            return value, None
        except json.JSONDecodeError as error:
            last_error = f"{type(error).__name__}: {error}"
    return None, last_error or "no_json_object_found"


def repair_missing_json_closers(text: str) -> Any | None:
    """Parse a complete payload whose model omitted only structural closers.

    This deliberately refuses text truncated inside a string or primitive and
    only runs when the emitted suffix is already a closing brace/bracket.  It
    may therefore restore a missing call/envelope closer, but cannot invent a
    tool name, argument key, or argument value.
    """
    stripped = text.strip()
    if not stripped or stripped[-1] not in "}]":
        return None
    starts = [index for index in (stripped.find("{"), stripped.find("[")) if index >= 0]
    if not starts:
        return None
    fragment = stripped[min(starts):]
    output: list[str] = []
    stack: list[str] = []
    expected = {"{": "}", "[": "]"}
    in_string = False
    escaped = False
    changed = False
    for character in fragment:
        if in_string:
            output.append(character)
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
            output.append(character)
        elif character in expected:
            stack.append(character)
            output.append(character)
        elif character in "}]":
            while stack and expected[stack[-1]] != character:
                output.append(expected[stack.pop()])
                changed = True
            if not stack:
                return None
            stack.pop()
            output.append(character)
        else:
            output.append(character)
    if in_string:
        return None
    while stack:
        output.append(expected[stack.pop()])
        changed = True
    if not changed:
        return None
    try:
        return json.loads("".join(output), strict=False)
    except json.JSONDecodeError:
        return None


def normalize_tool_call_payload(payload: Any) -> tuple[list[dict[str, Any]] | None, str | None]:
    if isinstance(payload, dict) and isinstance(payload.get("ToolCalls"), list):
        calls = payload["ToolCalls"]
    elif isinstance(payload, dict) and isinstance(payload.get("gtToolCalls"), list):
        # Read legacy compact-v1/v2 outputs during migration; compact-v3 writes ToolCalls.
        calls = payload["gtToolCalls"]
    elif isinstance(payload, dict):
        # Evaluation is concerned with the emitted tool calls, not the name of
        # the surrounding envelope.  Older checkpoints used several casing
        # and separator variants (for example ``toolCalls`` and
        # ``tool_calls``), sometimes alongside a free-form reasoning field.
        calls = None
        for key, value in payload.items():
            normalized_key = "".join(character for character in str(key).lower() if character.isalnum())
            if normalized_key.endswith("toolcalls") and isinstance(value, list):
                calls = value
                break
        if calls is None and isinstance(payload.get("action"), str):
            # Legacy single-call envelope.  Some generations nest parameters
            # under ``args`` while others put them next to ``action``.
            if isinstance(payload.get("args"), dict):
                args = payload["args"]
            else:
                args = {
                    key: value
                    for key, value in payload.items()
                    if key not in {"action", "reasoning", "expected_result", "expected_results"}
                }
            calls = [{"tool": payload["action"], "args": args}]
        if calls is None:
            return None, "missing_tool_call_list"
    elif isinstance(payload, list):
        calls = payload
    else:
        return None, "missing_tool_call_list"
    normalized: list[dict[str, Any]] = []
    errors: list[str] = []
    for index, call in enumerate(calls):
        if not isinstance(call, dict):
            errors.append(f"tool_call_{index}_is_not_object")
            continue
        if call.get("component") == "fast_blur" and isinstance(call.get("properties"), dict):
            properties = copy.deepcopy(call["properties"])
            flattened = {
                key: value
                for key, value in properties.items()
                if isinstance(value, dict)
                and isinstance(value.get("timeSeconds"), list)
                and isinstance(value.get("values"), list)
            }
            if flattened:
                for key in flattened:
                    properties.pop(key)
                properties["keyframesByProperty"] = flattened
            call = {
                **{key: value for key, value in call.items() if key not in {"component", "properties"}},
                "tool": "apply_fast_blur_effect",
                "args": properties,
            }
        if not isinstance(call.get("tool"), str) or not call.get("tool"):
            errors.append(f"tool_call_{index}_has_no_tool_name")
            continue
        if not isinstance(call.get("args"), dict):
            errors.append(f"tool_call_{index}_args_is_not_object")
            continue
        normalized.append(call)
    if not normalized and errors:
        return None, "; ".join(errors)
    return normalized, "; ".join(errors) if errors else None


def recover_unwrapped_tool_calls(text: str) -> list[dict[str, Any]]:
    """Recover only independently valid model-emitted {tool,args} objects."""
    decoder = json.JSONDecoder(strict=False)
    calls: list[dict[str, Any]] = []
    cursor = 0
    while cursor < len(text):
        start = text.find("{", cursor)
        if start < 0:
            break
        try:
            value, consumed = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            cursor = start + 1
            continue
        if isinstance(value, dict) and value.get("component") == "fast_blur" and isinstance(value.get("properties"), dict):
            value = {
                **{key: item for key, item in value.items() if key not in {"component", "properties"}},
                "tool": "apply_fast_blur_effect",
                "args": value["properties"],
            }
        if (
            isinstance(value, dict)
            and isinstance(value.get("tool"), str)
            and isinstance(value.get("args"), dict)
        ):
            calls.append(value)
            cursor = start + consumed
        else:
            cursor = start + 1
    return calls


def parse_assistant_tool_calls(text: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    payload, parse_error = try_parse_json_fragment(text)
    if parse_error is None:
        calls, payload_error = normalize_tool_call_payload(payload)
        if calls is not None:
            return calls, payload_error
        parse_error = payload_error
    repaired_payload = repair_missing_json_closers(text)
    if repaired_payload is not None:
        calls, payload_error = normalize_tool_call_payload(repaired_payload)
        if calls is not None:
            return calls, payload_error
    recovered = recover_unwrapped_tool_calls(text)
    if recovered and re.search(r'"ToolCalls"\s*:', text):
        # A broken envelope can contain a malformed creation call followed by
        # valid effects. Never execute that suffix after losing the insertion.
        return None, parse_error or "Invalid ToolCalls envelope; partial recovery refused"
    if recovered:
        # A non-standard outer envelope is not a semantic tool-call failure.
        # Every recovered item has already been independently validated as a
        # {tool: string, args: object} call, so downstream rollout and scoring
        # must treat it as a successful prediction.
        return recovered, None
    return None, parse_error


def row_gt_tool_calls(row: dict[str, Any]) -> list[dict[str, Any]]:
    calls, error = parse_assistant_tool_calls(assistant_content(row))
    if calls is None:
        raise ValueError(f"cannot parse GT assistant tool calls: {error}")
    return complete_tool_calls_for_row(row, calls)


def implicit_tool_call_context(row: dict[str, Any]) -> tuple[str | None, str | None]:
    text = str(user_message(row).get("content") or "")
    sequence_alias = None
    project_item_alias = None
    try:
        state, _start, _end = extract_json_after_label(text, PROJECT_STATE_LABEL)
        project = state.get("project") if isinstance(state, dict) else None
        value = project.get("active_sequence_alias") if isinstance(project, dict) else None
        if isinstance(value, str) and value:
            sequence_alias = value
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        pass
    try:
        source, _start, _end = extract_json_after_label(text, "source_asset_json")
        value = source.get("projectItemAlias") if isinstance(source, dict) else None
        if isinstance(value, str) and value:
            project_item_alias = value
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        pass
    # Compatibility for previously exported rows whose generated-item source
    # omitted its project item identity. This is runtime binding metadata only;
    # it is never restored into the model-facing target.
    if project_item_alias is None:
        raw_calls, _error = parse_assistant_tool_calls(assistant_content(row))
        for call in raw_calls or []:
            if call.get("tool") != "create_clip_from_project_item":
                continue
            args = call.get("args") if isinstance(call.get("args"), dict) else {}
            candidate = args.get("projectItemAlias")
            if isinstance(candidate, str) and candidate:
                project_item_alias = candidate
                break
    id_map = compact_v2_id_map(row) or []
    if id_map:
        sequence_alias = decode_local_ids(sequence_alias, id_map) if sequence_alias else None
        project_item_alias = decode_local_ids(project_item_alias, id_map) if project_item_alias else None
    return sequence_alias, project_item_alias


def complete_tool_calls_for_row(
    row: dict[str, Any], calls: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    sequence_alias, project_item_alias = implicit_tool_call_context(row)
    bindings = (row.get("metadata") or {}).get("implicitCreateBindings") or []
    id_map = compact_v2_id_map(row) or []
    if id_map:
        bindings = decode_compact_v2_value(bindings, id_map)
    return complete_implicit_create_bindings(
        calls,
        default_sequence_alias=sequence_alias,
        default_project_item_alias=project_item_alias,
        preferred_bindings=bindings,
    )


def row_case_id(row: dict[str, Any]) -> str:
    return str((row.get("metadata") or {}).get("case_id"))


def row_step_index(row: dict[str, Any]) -> int:
    value = (row.get("metadata") or {}).get("step_index")
    return int(value) if value is not None else 0


def extract_json_after_label(text: str, label: str) -> tuple[Any, int, int]:
    marker = f"{label}:\n"
    start = text.find(marker)
    if start < 0:
        raise ValueError(f"missing label: {label}")
    json_start = start + len(marker)
    decoder = json.JSONDecoder()
    value, end_offset = decoder.raw_decode(text[json_start:].lstrip())
    leading_ws = len(text[json_start:]) - len(text[json_start:].lstrip())
    return value, json_start + leading_ws, json_start + leading_ws + end_offset


def replace_json_after_label(text: str, label: str, payload: Any) -> str:
    _old_value, start, end = extract_json_after_label(text, label)
    replacement = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return text[:start] + replacement + text[end:]


def remove_existing_rollout_history(text: str) -> str:
    start = text.find("Self-forcing history:\n")
    if start < 0:
        return text
    marker_start = text.find(SOURCE_ASSET_MARKER, start)
    if marker_start < 0:
        return text
    return text[:start] + text[marker_start + 1 :]


def inject_rollout_history(text: str, history: list[dict[str, Any]], *, max_history_steps: int) -> str:
    text = remove_existing_rollout_history(text)
    clipped = history[-max_history_steps:] if max_history_steps > 0 else history
    payload = [
        {
            "step_index": item.get("step_index"),
            "sequence_name": item.get("sequence_name"),
            "source": item.get("source"),
            "tool_calls": item.get("tool_calls") or [],
        }
        for item in clipped
    ]
    block = ROLLOUT_HISTORY_HEADER + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n\n"
    marker_start = text.find(SOURCE_ASSET_MARKER)
    if marker_start < 0:
        return text + "\n\n" + block
    return text[: marker_start + 1] + block + text[marker_start + 1 :]


def omit_gt_current_render(row: dict[str, Any], user_text: str) -> tuple[str, bool]:
    """Remove the GT current-state render while preserving source media placeholders."""
    replaced, count = CURRENT_VIDEO_PATTERN.subn(f"{SIMULATED_CURRENT_STATE_TEXT}\n\n", user_text, count=1)
    if not count:
        return user_text, False
    videos = row.get("videos")
    if isinstance(videos, list) and videos:
        row["videos"] = videos[1:]
    return replaced, True


def replace_gt_current_render(
    row: dict[str, Any],
    user_text: str,
    observation_video: str,
) -> tuple[str, bool]:
    """Replace the first GT current-state video with an online observation.

    Source video placeholders and paths retain their original ordering.  The
    prompt text itself already contains the first ``<video>`` placeholder, so
    only the corresponding first entry of ``row['videos']`` changes.
    """
    if not CURRENT_VIDEO_PATTERN.search(user_text):
        return user_text, False
    videos = row.get("videos")
    if not isinstance(videos, list) or not videos:
        return user_text, False
    videos[0] = str(observation_video)
    return user_text, True


def seconds_payload(seconds: float | int | None) -> dict[str, Any] | None:
    if seconds is None:
        return None
    return {"seconds": float(seconds)}


def alias_node_id(alias: str | None) -> str | None:
    if not isinstance(alias, str) or ":" not in alias:
        return None
    return alias.split(":", 1)[1]


def active_sequence_alias(project_state: dict[str, Any]) -> str | None:
    project = project_state.get("project") or {}
    value = project.get("active_sequence_alias")
    return value if isinstance(value, str) else None


def active_sequence(project_state: dict[str, Any]) -> dict[str, Any] | None:
    project = project_state.get("project") or {}
    sequences = project.get("sequences") or []
    if not isinstance(sequences, list):
        return None
    active_alias = active_sequence_alias(project_state)
    active_node_id = alias_node_id(active_alias)
    if active_node_id:
        for sequence in sequences:
            if not isinstance(sequence, dict):
                continue
            project_item = sequence.get("project_item") or {}
            if str(project_item.get("node_id") or "") == active_node_id:
                return sequence
    return sequences[0] if sequences and isinstance(sequences[0], dict) else None


def empty_sequence_from_gt(sequence: dict[str, Any]) -> dict[str, Any]:
    cloned = copy.deepcopy(sequence)
    for track_key in ("video_tracks", "audio_tracks"):
        for track in cloned.get(track_key) or []:
            if isinstance(track, dict):
                track.pop("clips", None)
                track.pop("transitions", None)
    cloned.pop("markers", None)
    return cloned


def sync_track_layout_from_gt(sequence: dict[str, Any], gt_sequence: dict[str, Any]) -> None:
    """Expose the current GT track layout without copying any GT timeline content."""
    for track_key in ("video_tracks", "audio_tracks"):
        tracks = sequence.setdefault(track_key, [])
        gt_tracks = gt_sequence.get(track_key) or []
        if not isinstance(tracks, list) or not isinstance(gt_tracks, list):
            continue
        for ordinal, gt_track in enumerate(gt_tracks):
            if not isinstance(gt_track, dict):
                continue
            try:
                track_index = int(gt_track.get("index", ordinal))
            except (TypeError, ValueError):
                track_index = ordinal
            if track_index < 0:
                continue
            while len(tracks) <= track_index:
                media_type = "Audio" if track_key == "audio_tracks" else "Video"
                tracks.append(
                    {
                        "index": len(tracks),
                        "id": len(tracks) + 1,
                        "name": f"{'音频' if media_type == 'Audio' else '视频'} {len(tracks) + 1}",
                        "media_type": media_type,
                    }
                )
            track = tracks[track_index]
            if not isinstance(track, dict):
                track = {}
                tracks[track_index] = track
            for key, value in gt_track.items():
                if key not in {"clips", "transitions"}:
                    track[key] = copy.deepcopy(value)


def decode_compact_v2_value(value: Any, id_map: list[str]) -> Any:
    if isinstance(value, str):
        return decode_local_ids(value, id_map)
    if isinstance(value, list):
        return [decode_compact_v2_value(item, id_map) for item in value]
    if isinstance(value, dict):
        return {
            decode_local_ids(key, id_map): decode_compact_v2_value(item, id_map)
            for key, item in value.items()
        }
    return copy.deepcopy(value)


def compact_v2_id_map(row: dict[str, Any]) -> list[str] | None:
    metadata = row.get("metadata") or {}
    if metadata.get("codec") != COMPACT_V2_CODEC:
        return None
    id_map = metadata.get("localIdMap")
    if not isinstance(id_map, list) or any(not isinstance(value, str) for value in id_map):
        raise ValueError("compact-v2 row metadata.localIdMap must be an array of strings")
    return list(id_map)


def encode_compact_v2_content(
    content: str, id_map: list[str], *, runtime_clip_ids: list[str] | None = None,
) -> tuple[str, list[str]]:
    extended = list(id_map)
    known = {value.lower() for value in extended}
    for value in collect_opaque_ids([content]):
        if value.lower() not in known:
            extended.append(value)
            known.add(value.lower())
    # Generated clip IDs do not have Premiere's 000f prefix. Register only
    # identities actually known by the rollout, not arbitrary hex-like text.
    runtime_ids = list(dict.fromkeys(runtime_clip_ids or []))
    for value in runtime_ids:
        if value.lower() not in known:
            extended.append(value)
            known.add(value.lower())
    encoded = encode_local_ids(content, extended)
    non_pr_ids = [value for value in runtime_ids if not re.fullmatch(r"000f[0-9a-fA-F]+", value)]
    if non_pr_ids:
        indices = {value.lower(): index for index, value in enumerate(extended)}
        pattern = re.compile(
            r"(?<![a-zA-Z0-9_])(?:" + "|".join(re.escape(value) for value in sorted(non_pr_ids, key=len, reverse=True))
            + r")(?![a-zA-Z0-9_])", re.IGNORECASE,
        )
        encoded = pattern.sub(lambda match: encode_local_index(indices[match.group(0).lower()]), encoded)
    return encoded, extended


def compact_online_state_for_prompt(state: dict[str, Any]) -> dict[str, Any]:
    """Apply the training exporter contract at the online prompt boundary.

    Keep the simulator's internal state untouched. Compact-v2 source rows
    already have an array-encoded root, which must be expanded before the
    training converter's dictionary-based root pruning and encoded afterward.
    """
    from compact_v2_codec import compact_project_root, expand_project_root
    from export_ms_swift_qwen_omni_dataset import (
        compact_model_payload, compact_numeric_precision, compact_state_for_prompt,
        reduce_dense_linear_keyframes,
    )

    source = copy.deepcopy(state)
    array_root = isinstance((source.get("project") or {}).get("root_item"), list)
    if array_root:
        source = expand_project_root(source)
    result = compact_numeric_precision(compact_model_payload(
        compact_state_for_prompt(reduce_dense_linear_keyframes(source)),
        omit_clip_duration=True,
    ))
    return compact_project_root(result) if array_root else result


def compact_online_state_for_prompt_v3_l1(
    state: dict[str, Any], *, item_kinds: dict[str, str],
    source_sizes: dict[str, tuple[float, float]],
    sequence_duration_seconds: float,
) -> dict[str, Any]:
    """Opt-in v3 clock and L1 state view; the existing v2 path is unchanged.

    Kind and intrinsic size maps use the local-ID tokens in the compact state.
    The offline L1 exporter invokes the same final slimming function.
    """
    from v3_timebase_transform import convert_state
    from slim_state_for_prompt_l1 import slim_state_for_prompt_l1

    compact = compact_online_state_for_prompt(state)
    converted, _ = convert_state(compact, item_kinds)
    return slim_state_for_prompt_l1(
        converted, item_kinds=item_kinds, source_sizes=source_sizes,
        sequence_duration_seconds=sequence_duration_seconds,
    )


def ensure_track(sequence: dict[str, Any], track_type: str, track_index: int) -> dict[str, Any]:
    key = "audio_tracks" if track_type == "audio" else "video_tracks"
    tracks = sequence.setdefault(key, [])
    while len(tracks) <= track_index:
        tracks.append(
            {
                "index": len(tracks),
                "id": len(tracks) + 1,
                "name": f"{'音频' if key == 'audio_tracks' else '视频'} {len(tracks) + 1}",
                "media_type": "Audio" if key == "audio_tracks" else "Video",
            }
        )
    track = tracks[track_index]
    track.setdefault("clips", [])
    return track


def infer_media_type(track_type: str) -> str:
    return "Audio" if track_type == "audio" else "Video"


def find_project_item(project_state: dict[str, Any], project_item_alias: str | None) -> dict[str, Any] | None:
    node_id = alias_node_id(project_item_alias)
    if not node_id:
        return None

    def visit(node: Any) -> dict[str, Any] | None:
        if not isinstance(node, dict):
            return None
        if str(node.get("node_id") or "") == node_id:
            return {
                "name": node.get("name"),
                "node_id": node.get("node_id"),
                "is_sequence": node.get("is_sequence"),
            }
        for child in node.get("children") or []:
            found = visit(child)
            if found is not None:
                return found
        return None

    root_item = (project_state.get("project") or {}).get("root_item")
    if isinstance(root_item, list):
        root_item = expand_root_item(root_item)
    return visit(root_item)


def find_project_item_by_name(project_state: dict[str, Any], name: Any) -> dict[str, Any] | None:
    if not isinstance(name, str) or not name:
        return None
    matches: dict[str, dict[str, Any]] = {}

    def visit(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if node.get("name") == name and node.get("node_id") is not None:
            matches[str(node["node_id"])] = {
                "name": node.get("name"),
                "node_id": node.get("node_id"),
                "is_sequence": node.get("is_sequence"),
            }
        for child in node.get("children") or []:
            visit(child)

    root_item = (project_state.get("project") or {}).get("root_item")
    if isinstance(root_item, list):
        root_item = expand_root_item(root_item)
    visit(root_item)
    return next(iter(matches.values())) if len(matches) == 1 else None


def project_item_for_insert(project_state: dict[str, Any], args: dict[str, Any]) -> dict[str, Any] | None:
    item = find_project_item(project_state, args.get("projectItemAlias")) or find_project_item_by_name(
        project_state, args.get("name")
    )
    if item is not None:
        return item
    # Some source assets are supplied for the current step without appearing
    # in the compact project tree. Keep their source identity for caption lookup.
    node_id = alias_node_id(args.get("projectItemAlias"))
    if node_id:
        return {"name": args.get("name"), "node_id": node_id, "is_sequence": None}
    return None


def normalize_clip_times(args: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    start = float(args.get("startTimeSeconds") or 0)
    if args.get("durationSeconds") is not None:
        duration = float(args.get("durationSeconds") or 0)
        end = start + duration
    else:
        source_in = float(args.get("sourceInSeconds") or 0)
        source_out = float(args.get("sourceOutSeconds") or source_in)
        duration = max(0.0, source_out - source_in)
        end = start + duration
    return seconds_payload(start) or {}, seconds_payload(end) or {}, seconds_payload(duration) or {}


def call_tool(call: dict[str, Any]) -> str:
    return str(call.get("tool") or call.get("toolName") or call.get("name") or "")


def call_args(call: dict[str, Any]) -> dict[str, Any]:
    args = call.get("args")
    return args if isinstance(args, dict) else {}


COMPONENT_DISPLAY_NAMES = {
    "set_clip_motion": "Motion",
    "set_clip_opacity": "Opacity",
    "set_graphic_group_transform": "Graphic Group",
    "add_graphic_text_layer": "Text",
    "add_graphic_shape_layer": "Shape",
    "apply_procamp_effect": "ProcAmp",
}


def compact_properties(args: dict[str, Any], excluded: set[str]) -> dict[str, Any]:
    values = [(key, value) for key, value in args.items() if key not in excluded]
    return {f"{index}:{key}": copy.deepcopy(value) for index, (key, value) in enumerate(values)}


def component_match_name(component_alias: str, fallback: str) -> str:
    suffix = component_alias.rsplit(":", 1)[-1].replace("_", " ")
    return suffix if suffix and suffix != component_alias else fallback


def compact_component_from_call(call: dict[str, Any]) -> dict[str, Any] | None:
    tool = call_tool(call)
    args = call_args(call)
    component_alias = args.get("componentAlias")
    if not isinstance(component_alias, str):
        clip_alias = args.get("clipAlias")
        if not isinstance(clip_alias, str):
            return None
        component_alias = f"component:{clip_alias}:{tool}"
    if tool in {"set_clip_effect_param", "set_clip_effect_param_keyframes"}:
        return None
    if not (
        tool.startswith("apply_")
        or tool in {
            "set_clip_motion",
            "set_clip_opacity",
            "set_graphic_group_transform",
            "add_graphic_text_layer",
            "add_graphic_shape_layer",
            "ensure_clip_effect",
        }
    ):
        return None
    display_name = args.get("displayName") or COMPONENT_DISPLAY_NAMES.get(tool) or tool.removeprefix("apply_").removesuffix("_effect")
    match_name = args.get("matchName") or component_match_name(component_alias, tool)
    excluded = {"clipAlias", "componentAlias", "displayName", "matchName"}
    return {
        "tool": tool,
        "display_name": display_name,
        "match_name": match_name,
        "component_alias": component_alias,
        "properties": compact_properties(args, excluded),
    }


@dataclass
class PromptRolloutState:
    sequence_by_alias: dict[str, dict[str, Any]] = field(default_factory=dict)
    clip_alias_to_sequence: dict[str, str] = field(default_factory=dict)
    clip_alias_to_track_type: dict[str, str] = field(default_factory=dict)
    last_gt_project_state: dict[str, Any] | None = None
    applied_tool_counts: dict[str, int] = field(default_factory=dict)
    ignored_tool_counts: dict[str, int] = field(default_factory=dict)

    def record_tool(self, tool: str, *, applied: bool) -> None:
        counts = self.applied_tool_counts if applied else self.ignored_tool_counts
        counts[tool] = counts.get(tool, 0) + 1

    def project_state_for_prompt(self, gt_project_state: dict[str, Any]) -> dict[str, Any]:
        self.last_gt_project_state = copy.deepcopy(gt_project_state)
        active_alias = active_sequence_alias(gt_project_state)
        gt_sequence = active_sequence(gt_project_state)
        if active_alias and gt_sequence is not None and active_alias not in self.sequence_by_alias:
            self.sequence_by_alias[active_alias] = empty_sequence_from_gt(gt_sequence)
        if active_alias and gt_sequence is not None and active_alias in self.sequence_by_alias:
            sync_track_layout_from_gt(self.sequence_by_alias[active_alias], gt_sequence)
            # Captions describe the inserted source media, not its predicted
            # timeline placement. Carry them into the online state only when
            # that source has one unambiguous caption in the current input.
            source_captions: dict[tuple[str, str], set[str]] = {}
            for track_key in ("video_tracks", "audio_tracks"):
                for track in gt_sequence.get(track_key) or []:
                    for clip in track.get("clips") or []:
                        if not isinstance(clip, dict):
                            continue
                        item = clip.get("project_item") or {}
                        item_id = item.get("node_id") if isinstance(item, dict) else None
                        caption = clip.get("caption")
                        if isinstance(item_id, str) and isinstance(caption, str) and caption.strip():
                            source_captions.setdefault((item_id, str(clip.get("media_type") or "")), set()).add(caption)
            for track_key in ("video_tracks", "audio_tracks"):
                for track in self.sequence_by_alias[active_alias].get(track_key) or []:
                    for clip in track.get("clips") or []:
                        if not isinstance(clip, dict) or clip.get("caption"):
                            continue
                        item = clip.get("project_item") or {}
                        item_id = item.get("node_id") if isinstance(item, dict) else None
                        captions = source_captions.get((item_id, str(clip.get("media_type") or "")), set())
                        if len(captions) == 1:
                            clip["caption"] = next(iter(captions))

        forced_state = copy.deepcopy(gt_project_state)
        if active_alias and active_alias in self.sequence_by_alias:
            project = forced_state.setdefault("project", {})
            project["sequences"] = [copy.deepcopy(self.sequence_by_alias[active_alias])]
        return forced_state

    def apply_tool_calls(
        self,
        calls: list[dict[str, Any]],
        *,
        gt_project_state: dict[str, Any],
        default_sequence_alias: str | None,
        default_project_item_alias: str | None = None,
    ) -> None:
        if default_sequence_alias and default_sequence_alias not in self.sequence_by_alias:
            gt_sequence = active_sequence(gt_project_state)
            if gt_sequence is not None:
                self.sequence_by_alias[default_sequence_alias] = empty_sequence_from_gt(gt_sequence)
        calls = complete_implicit_create_bindings(
            calls,
            default_sequence_alias=default_sequence_alias,
            default_project_item_alias=default_project_item_alias,
            existing_clip_aliases=self.clip_alias_to_sequence,
        )
        for call in calls:
            self.apply_tool_call(call, gt_project_state=gt_project_state, default_sequence_alias=default_sequence_alias)

    def apply_tool_call(
        self,
        call: dict[str, Any],
        *,
        gt_project_state: dict[str, Any],
        default_sequence_alias: str | None,
    ) -> None:
        tool = call_tool(call)
        args = call_args(call)
        create_tools = {"create_clip_from_project_item", "create_graphic_clip", "insert_graphic_clip"}
        component_tools = {
            "set_clip_motion",
            "set_clip_opacity",
            "set_graphic_group_transform",
            "add_graphic_text_layer",
            "add_graphic_shape_layer",
            "ensure_clip_effect",
            "set_clip_effect_param",
            "set_clip_effect_param_keyframes",
        }
        if tool not in create_tools and tool not in component_tools and not tool.startswith("apply_"):
            self.record_tool(tool, applied=False)
            return

        if tool in create_tools:
            sequence_alias = args.get("sequenceAlias") if isinstance(args.get("sequenceAlias"), str) else default_sequence_alias
            if not sequence_alias:
                self.record_tool(tool, applied=False)
                return
            if sequence_alias not in self.sequence_by_alias:
                gt_sequence = active_sequence(gt_project_state)
                if gt_sequence is None:
                    self.record_tool(tool, applied=False)
                    return
                self.sequence_by_alias[sequence_alias] = empty_sequence_from_gt(gt_sequence)
            sequence = self.sequence_by_alias[sequence_alias]
            track_type = str(args.get("trackType") or "video")
            try:
                track_index = int(args.get("trackIndex") or 0)
            except (TypeError, ValueError):
                self.record_tool(tool, applied=False)
                return
            if track_index < 0 or track_type not in {"video", "audio"}:
                self.record_tool(tool, applied=False)
                return
            start, end, _duration = normalize_clip_times(args)
            clip_alias = args.get("clipAlias")
            if not isinstance(clip_alias, str):
                self.record_tool(tool, applied=False)
                return
            clip = {
                "index": len(ensure_track(sequence, track_type, track_index).get("clips") or []),
                "kind": "graphic_clip" if tool in {"create_graphic_clip", "insert_graphic_clip"} else "clip",
                "name": args.get("name"),
                "node_id": alias_node_id(clip_alias),
                "media_type": infer_media_type(track_type),
                "start": start,
                "end": end,
                "project_item": project_item_for_insert(gt_project_state, args),
                "components": [],
            }
            if tool == "create_clip_from_project_item":
                source_in = float(args.get("sourceInSeconds") or 0)
                source_out = (
                    source_in + max(0.0, float(args["durationSeconds"]))
                    if args.get("durationSeconds") is not None
                    else float(args.get("sourceOutSeconds") or source_in)
                )
                clip["in_point"] = seconds_payload(source_in) or {}
                clip["out_point"] = seconds_payload(source_out) or {}
            if tool == "create_graphic_clip":
                clip["text_content"] = copy.deepcopy(args.get("textContent") or [])
            track = ensure_track(sequence, track_type, track_index)
            track.setdefault("clips", []).append(clip)
            self.clip_alias_to_sequence[clip_alias] = sequence_alias
            self.clip_alias_to_track_type[clip_alias] = track_type
            linked_alias = args.get("linkedAudioClipAlias")
            linked_mode = args.get("linkedInsertMode")
            has_linked_audio = (
                track_type == "video"
                and isinstance(linked_alias, str)
                and bool(linked_alias)
                and args.get("suppressLinkedAudio") is not True
                and linked_mode not in {None, "video_only", "none"}
            )
            if has_linked_audio and linked_alias not in self.clip_alias_to_sequence:
                try:
                    linked_track_index = int(
                        args.get("linkedAudioTrackIndex", args.get("audioTrackIndex", 0))
                    )
                except (TypeError, ValueError):
                    linked_track_index = -1
                if linked_track_index >= 0:
                    audio_track = ensure_track(sequence, "audio", linked_track_index)
                    audio_clip = {
                        "index": len(audio_track.get("clips") or []),
                        "kind": "clip",
                        "name": args.get("name"),
                        "node_id": alias_node_id(linked_alias),
                        "media_type": infer_media_type("audio"),
                        "start": copy.deepcopy(start),
                        "end": copy.deepcopy(end),
                        "project_item": project_item_for_insert(gt_project_state, args),
                        "components": [],
                    }
                    audio_track.setdefault("clips", []).append(audio_clip)
                    self.clip_alias_to_sequence[linked_alias] = sequence_alias
                    self.clip_alias_to_track_type[linked_alias] = "audio"
            self.record_tool(tool, applied=True)
            return

        clip_alias = args.get("clipAlias")
        if not isinstance(clip_alias, str):
            component_alias = args.get("componentAlias")
            if isinstance(component_alias, str):
                match = re.search(r"clip[_:]([0-9a-fA-F]+)", component_alias)
                if match:
                    clip_alias = f"clip:{match.group(1)}"
        if not isinstance(clip_alias, str):
            self.record_tool(tool, applied=False)
            return
        sequence_alias = self.clip_alias_to_sequence.get(clip_alias)
        if not sequence_alias:
            self.record_tool(tool, applied=False)
            return
        sequence = self.sequence_by_alias.get(sequence_alias)
        if sequence is None:
            self.record_tool(tool, applied=False)
            return
        for track_key in ("video_tracks", "audio_tracks"):
            for track in sequence.get(track_key) or []:
                for clip in track.get("clips") or []:
                    if clip.get("node_id") == alias_node_id(clip_alias):
                        components = clip.setdefault("components", [])
                        component_alias = args.get("componentAlias")
                        existing = next(
                            (
                                item
                                for item in components
                                if isinstance(item, dict) and item.get("component_alias") == component_alias
                            ),
                            None,
                        )
                        if tool in {"set_clip_effect_param", "set_clip_effect_param_keyframes"}:
                            if existing is None:
                                existing = {
                                    "display_name": component_match_name(str(component_alias), tool),
                                    "match_name": component_match_name(str(component_alias), tool),
                                    "component_alias": component_alias,
                                    "properties": {},
                                }
                                components.append(existing)
                            properties = existing.setdefault("properties", {})
                            param_name = str(args.get("paramName") or "value")
                            value_key = "keyframes" if tool.endswith("_keyframes") else "value"
                            value = args.get(value_key)
                            matching_key = next((key for key in properties if key.partition(":")[2] == param_name), None)
                            properties[matching_key or f"{len(properties)}:{param_name}"] = copy.deepcopy(value)
                        else:
                            component = compact_component_from_call(call)
                            if component is None:
                                self.record_tool(tool, applied=False)
                                return
                            if existing is None:
                                components.append(component)
                            else:
                                existing.update(component)
                        self.record_tool(tool, applied=True)
                        return
        self.record_tool(tool, applied=False)


def build_self_forced_row(
    row: dict[str, Any],
    rollout_state: PromptRolloutState,
    history: list[dict[str, Any]],
    *,
    replace_project_state: bool = True,
    include_rollout_history: bool = True,
    max_history_steps: int = 12,
    omit_current_render: bool = True,
    current_render_override: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    output = copy.deepcopy(row)
    user = user_message(output)
    content = user.get("content")
    if not isinstance(content, str):
        raise ValueError("user message content must be text")
    id_map = compact_v2_id_map(output)
    if id_map is not None:
        content = decode_local_ids(content, id_map)
    project_state_error = None
    try:
        gt_project_state, _start, _end = extract_json_after_label(content, PROJECT_STATE_LABEL)
    except Exception as error:  # noqa: BLE001
        gt_project_state = {}
        project_state_error = f"{type(error).__name__}: {error}"
    if replace_project_state and project_state_error is None:
        forced_state = rollout_state.project_state_for_prompt(gt_project_state)
        if id_map is not None:
            forced_state = compact_online_state_for_prompt(forced_state)
        content = replace_json_after_label(content, PROJECT_STATE_LABEL, forced_state)
    if include_rollout_history:
        content = inject_rollout_history(content, history, max_history_steps=max_history_steps)
    current_render_omitted = False
    current_render_replaced = False
    if current_render_override is not None:
        content, current_render_replaced = replace_gt_current_render(
            output,
            content,
            current_render_override,
        )
        if current_render_replaced:
            content = content.replace(
                "- Current/source render media are still GT renders for this step.",
                "- Current state video is the previous online simulator render; source media remain this step's inputs.",
            )
        if not current_render_replaced:
            content, current_render_omitted = omit_gt_current_render(output, content)
    elif omit_current_render:
        content, current_render_omitted = omit_gt_current_render(output, content)
    metadata = output.setdefault("metadata", {})
    # Hugging Face infers JSON list element types independently for early
    # Arrow chunks. Most rows have no path repairs (list<null>) while a later
    # row may contain repair structs, which cannot be cast back to list<null>.
    # Metadata is not a model input, so preserve the audit payload as a stable
    # JSON string instead of a variably typed nested list.
    media_path_replacements = metadata.pop("self_forcing_media_path_replacements", [])
    metadata["self_forcing_media_path_replacements_json"] = json.dumps(
        media_path_replacements,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    if id_map is not None:
        content, id_map = encode_compact_v2_content(
            content, id_map,
            runtime_clip_ids=[alias_node_id(alias) for alias in rollout_state.clip_alias_to_sequence],
        )
        metadata["localIdMap"] = id_map
    user["content"] = content

    metadata.setdefault("self_forcing", {})
    metadata["self_forcing"].update(
        {
            "replaceProjectState": replace_project_state,
            "includeRolloutHistory": include_rollout_history,
            "historySteps": (
                min(len(history), max_history_steps) if max_history_steps > 0 else len(history)
            )
            if include_rollout_history
            else 0,
            "projectStateParseError": project_state_error,
            "gtCurrentRenderOmitted": current_render_omitted,
            "gtCurrentRenderReplaced": current_render_replaced,
            "onlineObservationVideo": current_render_override if current_render_replaced else None,
        }
    )
    return output, gt_project_state

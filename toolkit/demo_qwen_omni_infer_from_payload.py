#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_ms_swift_qwen_omni_dataset import (  # noqa: E402
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TASK_INSTRUCTION,
    build_media_prefix_and_payloads,
    build_user_text,
    compact_numeric_precision,
    compact_source_asset_for_prompt,
    expand_compact_model_payload,
    truncate_text,
)
from compact_v2_codec import (  # noqa: E402
    CODEC_VERSION as COMPACT_V2_CODEC_VERSION,
    LOCAL_ID_CODEC_VERSION,
    ROOT_CODEC_VERSION,
    LocalIdRowCodec,
    compact_project_root,
)
from media_input_utils import ensure_max_audio_duration  # noqa: E402


DEFAULT_MODEL_DIR = "Qwen/Qwen2.5-Omni-7B"
DEFAULT_ADAPTER_DIR = ""
DEFAULT_ATTN_IMPL = "sdpa"
DEFAULT_MAX_NEW_TOKENS = 1024
DEFAULT_AUDIO_MAX_SECONDS = 45.0
DEFAULT_AUDIO_MAX_SAMPLES = 720000
DEFAULT_MAX_PROMPT_STATE_CHARS = 1_000_000
PAYLOAD_CODEC_AUTO = "auto"
PAYLOAD_CODEC_COMPACT_V1 = "compact-v1"
PAYLOAD_CODEC_COMPACT_V2 = COMPACT_V2_CODEC_VERSION
PAYLOAD_CODEC_RAW = "raw"
PAYLOAD_CODECS = (
    PAYLOAD_CODEC_AUTO,
    PAYLOAD_CODEC_COMPACT_V2,
    PAYLOAD_CODEC_COMPACT_V1,
    PAYLOAD_CODEC_RAW,
)
STATE_START = "\nproject_state_json:\n"
STATE_END = "\n\nReturn the exact JSON tool calls for this step."
PLACEHOLDER_PATTERN = re.compile(r"(<video>|<image>|<audio>)")
CURRENT_VIDEO_BLOCK_PATTERN = re.compile(r"Current state video:\s*<video>\s*", re.MULTILINE)
EMPTY_CURRENT_STATE_TEXT = "Current state video omitted: active sequence is empty."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one Qwen2.5-Omni inference from a payload JSON. "
            "Designed for ssh/scp-based local-Mac -> server demo orchestration."
        )
    )
    parser.add_argument("--payload", required=True, help="Path to the payload JSON on the server.")
    parser.add_argument("--output", help="Optional result JSON path on the server.")
    parser.add_argument("--base-model", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument(
        "--attn-impl",
        default=DEFAULT_ATTN_IMPL,
        choices=["sdpa", "eager", "flash_attn", "flash_attention_2"],
    )
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--fps-min-frames", type=int, default=4)
    parser.add_argument("--fps-max-frames", type=int, default=64)
    parser.add_argument("--min-pixels", type=int, default=37632)
    parser.add_argument("--max-pixels", type=int, default=99568)
    parser.add_argument("--video-min-pixels", type=int, default=37632)
    parser.add_argument("--video-max-pixels", type=int, default=99568)
    parser.add_argument("--video-total-pixels", type=int, default=5880000)
    parser.add_argument("--max-ratio", type=int, default=300)
    parser.add_argument("--audio-max-seconds", type=float, default=DEFAULT_AUDIO_MAX_SECONDS)
    parser.add_argument("--audio-max-samples", type=int, default=DEFAULT_AUDIO_MAX_SAMPLES)
    parser.add_argument("--max-prompt-state-chars", type=int, default=DEFAULT_MAX_PROMPT_STATE_CHARS)
    parser.add_argument(
        "--tokenizer-manifest",
        help=(
            "Optional compact-v2 tokenizer manifest override. By default it is resolved from the "
            "adapter training dataset manifest."
        ),
    )
    parser.add_argument(
        "--payload-codec",
        choices=PAYLOAD_CODECS,
        default=PAYLOAD_CODEC_AUTO,
        help=(
            "Prompt/output schema. 'auto' reads the adapter training dataset manifest; "
            "use 'raw' for checkpoints trained before compact-v1."
        ),
    )
    parser.add_argument("--skip-media-checks", action="store_true")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output.")
    return parser.parse_args()


def load_payload(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object.")
    return payload


def extract_json_after_label(text: str, label: str) -> Any | None:
    marker = f"{label}:\n"
    start = text.find(marker)
    if start < 0:
        return None
    start += len(marker)
    decoder = json.JSONDecoder()
    try:
        value, _end = decoder.raw_decode(text[start:].lstrip())
    except json.JSONDecodeError:
        return None
    return value


def sequence_has_timeline_clips(sequence: dict[str, Any]) -> bool:
    for track_key in ("video_tracks", "audio_tracks"):
        tracks = sequence.get(track_key) or []
        if not isinstance(tracks, list):
            continue
        for track in tracks:
            if not isinstance(track, dict):
                continue
            for clips_key in ("clips", "items", "trackItems", "track_items"):
                clips = track.get(clips_key)
                if isinstance(clips, list) and clips:
                    return True
    return False


def find_active_sequence(project_state: dict[str, Any]) -> dict[str, Any] | None:
    project = project_state.get("project") if isinstance(project_state.get("project"), dict) else project_state
    if not isinstance(project, dict):
        return None
    active_alias = project.get("active_sequence_alias")
    active_node_id = str(active_alias).split(":", 1)[1] if isinstance(active_alias, str) and ":" in active_alias else None
    sequences = project.get("sequences") or []
    if not isinstance(sequences, list):
        return None
    if active_node_id:
        for sequence in sequences:
            if not isinstance(sequence, dict):
                continue
            project_item = sequence.get("project_item") or {}
            if str(project_item.get("node_id") or "") == active_node_id:
                return sequence
    return sequences[0] if len(sequences) == 1 and isinstance(sequences[0], dict) else None


def parse_case_id_from_user_text(user_text: str) -> str | None:
    match = re.search(r"^case_id:\s*([^\n]+)\s*$", user_text, flags=re.MULTILINE)
    return match.group(1).strip() if match else None


def localize_motion_array_path(path_text: str, *, case_id: str | None = None) -> Path:
    path = Path(path_text).expanduser()
    if path.exists():
        return path
    normalized = path_text.replace("\\", "/")
    if case_id:
        marker = f"/{case_id}_training_dataset/"
        if marker in normalized:
            return Path(os.environ.get("PRPRODUCER_CREATIVEPR_ROOT", "data/creativepr")) / f"{case_id}_training_dataset" / normalized.split(marker, 1)[1]
    return path


def first_video_is_synthetic_empty(payload: dict[str, Any], *, user_text: str | None = None) -> bool:
    videos = payload.get("videos") or []
    if not videos or not isinstance(videos[0], str):
        return False
    case_id = parse_case_id_from_user_text(user_text or "") if user_text else None
    video_path = localize_motion_array_path(videos[0], case_id=case_id)
    normalized = str(video_path).replace("\\", "/")
    match = re.search(r"/(?P<case_id>[^/]+)_training_dataset/pipeline/reverse/renders/(?P<name>reverse_step_\d+\.mp4)$", normalized)
    if not match:
        return False
    case_id = match.group("case_id")
    render_name = match.group("name")
    manifest_path = (
        Path(os.environ.get("PRPRODUCER_CREATIVEPR_ROOT", "data/creativepr"))
        / f"{case_id}_training_dataset"
        / "pipeline"
        / "reverse"
        / "reverse_pipeline_manifest.json"
    )
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    for step in manifest.get("reverseSteps") or []:
        if not isinstance(step, dict):
            continue
        render_path = step.get("renderVideoPath")
        if isinstance(render_path, str) and Path(render_path).name == render_name:
            return step.get("renderMode") == "synthetic_empty"
    return False


def is_sequence_empty(sequence: dict[str, Any] | None) -> bool:
    if not isinstance(sequence, dict):
        return False
    return not sequence_has_timeline_clips(sequence)


def infer_current_sequence_empty(payload: dict[str, Any]) -> bool:
    input_payload = payload.get("input")
    if isinstance(input_payload, dict):
        if input_payload.get("current_render_is_empty") is True:
            return True
        current_sequence = input_payload.get("current_sequence_state_json")
        if is_sequence_empty(current_sequence):
            return True

    messages = payload.get("messages")
    if isinstance(messages, list) and len(messages) >= 2 and isinstance(messages[1], dict):
        user_text = messages[1].get("content")
        if isinstance(user_text, str):
            if EMPTY_CURRENT_STATE_TEXT in user_text:
                return True
            project_state = extract_json_after_label(user_text, "project_state_json")
            if isinstance(project_state, dict) and is_sequence_empty(find_active_sequence(project_state)):
                return True
            if first_video_is_synthetic_empty(payload, user_text=user_text):
                return True
    return False


def remove_current_video_from_user_text(user_text: str) -> tuple[str, bool]:
    if EMPTY_CURRENT_STATE_TEXT in user_text:
        return user_text, False

    replaced, count = CURRENT_VIDEO_BLOCK_PATTERN.subn(f"{EMPTY_CURRENT_STATE_TEXT}\n\n", user_text, count=1)
    if count:
        return replaced, True

    stripped = user_text.lstrip()
    leading_ws_len = len(user_text) - len(stripped)
    if stripped.startswith("<video>"):
        prefix = user_text[:leading_ws_len]
        return prefix + f"{EMPTY_CURRENT_STATE_TEXT}\n\n" + stripped[len("<video>") :], True

    return f"{EMPTY_CURRENT_STATE_TEXT}\n\n{user_text}", False


def align_empty_current_sequence_media(payload: dict[str, Any]) -> dict[str, Any]:
    if not infer_current_sequence_empty(payload):
        return payload

    normalized = copy.deepcopy(payload)
    input_payload = normalized.get("input")
    if isinstance(input_payload, dict):
        input_payload["current_render_is_empty"] = True

    messages = normalized.get("messages")
    if not (isinstance(messages, list) and len(messages) >= 2 and isinstance(messages[1], dict)):
        return normalized
    user_text = messages[1].get("content")
    if not isinstance(user_text, str):
        return normalized

    new_user_text, removed_current_video = remove_current_video_from_user_text(user_text)
    messages[1]["content"] = new_user_text
    if removed_current_video:
        videos = copy.deepcopy(normalized.get("videos") or [])
        if videos:
            normalized["videos"] = videos[1:]
    return normalized


def split_user_text_with_placeholders(
    user_text: str,
    *,
    videos: list[str],
    images: list[str],
    audios: list[str],
    media_kwargs: dict[str, Any],
    audio_max_seconds: float | None,
    audio_max_samples: int | None,
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    video_idx = 0
    image_idx = 0
    audio_idx = 0
    for part in PLACEHOLDER_PATTERN.split(user_text):
        if not part:
            continue
        if part == "<video>":
            if video_idx >= len(videos):
                raise ValueError("Payload user_text contains <video> placeholder but videos list is too short.")
            entry = {"type": "video", "video": videos[video_idx]}
            entry.update(copy.deepcopy(media_kwargs))
            content.append(entry)
            video_idx += 1
            continue
        if part == "<image>":
            if image_idx >= len(images):
                raise ValueError("Payload user_text contains <image> placeholder but images list is too short.")
            entry = {"type": "image", "image": images[image_idx]}
            entry.update(copy.deepcopy(media_kwargs))
            content.append(entry)
            image_idx += 1
            continue
        if part == "<audio>":
            if audio_idx >= len(audios):
                raise ValueError("Payload user_text contains <audio> placeholder but audios list is too short.")
            audio_path = ensure_max_audio_duration(
                audios[audio_idx],
                max_seconds=audio_max_seconds,
                max_samples=audio_max_samples,
            )
            content.append({"type": "audio", "audio": audio_path})
            audio_idx += 1
            continue
        content.append({"type": "text", "text": part})
    if video_idx != len(videos) or image_idx != len(images) or audio_idx != len(audios):
        raise ValueError(
            "Unused media found in payload. "
            f"used videos={video_idx}/{len(videos)} images={image_idx}/{len(images)} audios={audio_idx}/{len(audios)}"
        )
    return content


def normalize_payload_to_prompt_conversation(
    payload: dict[str, Any],
    *,
    audio_max_seconds: float | None,
    audio_max_samples: int | None,
) -> tuple[list[dict[str, Any]], str]:
    if "messages" in payload:
        messages = copy.deepcopy(payload["messages"])
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError("Payload messages must contain at least system and user.")
        system_message = messages[0]
        user_message = messages[1]
        if not isinstance(system_message, dict) or not isinstance(user_message, dict):
            raise ValueError("Payload messages entries must be objects.")

        videos = copy.deepcopy(payload.get("videos") or [])
        images = copy.deepcopy(payload.get("images") or [])
        audios = copy.deepcopy(payload.get("audios") or [])
        media_kwargs = copy.deepcopy(payload.get("chat_template_kwargs") or {})
        user_text = user_message.get("content") or ""
        if not isinstance(user_text, str):
            raise ValueError("Payload user message content must be a string.")
        user_content = split_user_text_with_placeholders(
            user_text,
            videos=videos,
            images=images,
            audios=audios,
            media_kwargs=media_kwargs,
            audio_max_seconds=audio_max_seconds,
            audio_max_samples=audio_max_samples,
        )
        prompt_conversation = [
            {"role": "system", "content": [{"type": "text", "text": str(system_message.get("content") or "")}]},
            {"role": "user", "content": user_content},
        ]
        return prompt_conversation, user_text

    system_prompt = str(payload.get("system_prompt") or "")
    user_text = payload.get("user_text")
    if not isinstance(user_text, str):
        raise ValueError("Payload must provide either messages or a user_text string.")
    videos = copy.deepcopy(payload.get("videos") or [])
    images = copy.deepcopy(payload.get("images") or [])
    audios = copy.deepcopy(payload.get("audios") or [])
    media_kwargs = copy.deepcopy(payload.get("chat_template_kwargs") or {})
    user_content = split_user_text_with_placeholders(
        user_text,
        videos=videos,
        images=images,
        audios=audios,
        media_kwargs=media_kwargs,
        audio_max_seconds=audio_max_seconds,
        audio_max_samples=audio_max_samples,
    )
    prompt_conversation = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": user_content},
    ]
    return prompt_conversation, user_text


def split_project_state_text(user_text: str) -> tuple[str, str, str]:
    start = user_text.find(STATE_START)
    if start < 0:
        raise ValueError("User prompt is missing the project_state_json marker required by compact-v2.")
    state_start = start + len(STATE_START)
    end = user_text.find(STATE_END, state_start)
    if end < 0:
        raise ValueError("User prompt is missing the project_state_json terminator required by compact-v2.")
    return user_text[:state_start], user_text[state_start:end], user_text[end:]


def encode_record_as_compact_v2(record: dict[str, Any]) -> dict[str, Any]:
    """Apply the same root/local-ID migration used to create compact-v2 training rows."""
    normalized = copy.deepcopy(record)
    metadata = normalized.get("metadata")
    if isinstance(metadata, dict) and metadata.get("codec") == PAYLOAD_CODEC_COMPACT_V2:
        id_map = metadata.get("localIdMap")
        if not isinstance(id_map, list) or any(not isinstance(value, str) for value in id_map):
            raise ValueError("A compact-v2 payload must provide metadata.localIdMap as an array of strings.")
        return normalized

    messages = normalized.get("messages")
    if not isinstance(messages, list):
        raise ValueError("compact-v2 encoding requires a messages array.")
    user_messages = [
        message
        for message in messages
        if isinstance(message, dict) and message.get("role") == "user" and isinstance(message.get("content"), str)
    ]
    if len(user_messages) != 1:
        raise ValueError("compact-v2 encoding requires exactly one string user message.")

    user = user_messages[0]
    prefix, state_text, suffix = split_project_state_text(user["content"])
    state = json.loads(state_text)
    compact_state_text = json.dumps(
        compact_project_root(state),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    pre_local_user = prefix + compact_state_text + suffix
    assistant_messages = [
        message
        for message in messages
        if isinstance(message, dict) and message.get("role") == "assistant" and isinstance(message.get("content"), str)
    ]
    local_codec = LocalIdRowCodec.from_texts(
        pre_local_user,
        *(message["content"] for message in assistant_messages),
    )
    user["content"] = local_codec.encode(pre_local_user)
    for message in assistant_messages:
        message["content"] = local_codec.encode(message["content"])

    if not isinstance(metadata, dict):
        metadata = {}
        normalized["metadata"] = metadata
    metadata.update(
        {
            "codec": PAYLOAD_CODEC_COMPACT_V2,
            "rootCodec": ROOT_CODEC_VERSION,
            "localIdCodec": LOCAL_ID_CODEC_VERSION,
            "localIdMap": local_codec.id_map,
        }
    )
    return normalized


def build_record_for_inference(payload: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    media_prefix, images, videos, audios, has_valid_primary_video, skipped_media = build_media_prefix_and_payloads(
        payload,
        vision_min_pixels=args.min_pixels,
        vision_max_pixels=args.max_pixels,
        max_ratio=args.max_ratio,
        audio_max_seconds=args.audio_max_seconds,
        audio_max_samples=args.audio_max_samples,
        skip_media_checks=args.skip_media_checks,
    )
    if not has_valid_primary_video:
        raise ValueError(
            json.dumps(
                {
                    "reason": "invalid_current_state_video",
                    "caseId": payload.get("case_id"),
                    "stepIndex": payload.get("step_index"),
                    "sequenceName": payload.get("sequence_name"),
                    "skippedMedia": skipped_media,
                },
                ensure_ascii=False,
            )
        )

    if args.resolved_payload_codec in (PAYLOAD_CODEC_COMPACT_V1, PAYLOAD_CODEC_COMPACT_V2):
        user_body_text, prompt_state_truncation = build_user_text(payload, args.max_prompt_state_chars)
    else:
        user_body_text, prompt_state_truncation = build_raw_user_text(payload, args.max_prompt_state_chars)
    user_text = media_prefix + user_body_text
    record: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        "metadata": {
            "case_id": payload.get("case_id"),
            "step_index": payload.get("step_index"),
            "sequence_name": payload.get("sequence_name"),
            "truncation": {
                "promptState": prompt_state_truncation,
            },
        },
        "chat_template_kwargs": {
            "fps": args.fps,
            "nframes": args.fps_max_frames,
            "min_pixels": args.min_pixels,
            "max_pixels": args.max_pixels,
        },
    }
    if images:
        record["images"] = images
    if videos:
        record["videos"] = videos
    if audios:
        record["audios"] = audios
    if skipped_media:
        record["skippedMedia"] = skipped_media
    if args.resolved_payload_codec == PAYLOAD_CODEC_COMPACT_V2:
        record = encode_record_as_compact_v2(record)
    return record


def build_raw_prompt_state_view(sample: dict[str, Any]) -> dict[str, Any]:
    input_payload = sample.get("input")
    if not isinstance(input_payload, dict):
        raise ValueError("Raw codec requires payload.input.")
    full_state = input_payload.get("state_json")
    if not isinstance(full_state, dict):
        raise ValueError(
            "Raw codec requires payload.input.state_json; a compact prompt_state_json cannot restore "
            "removed duration/styleRuns fields."
        )
    project = full_state.get("project")
    if not isinstance(project, dict):
        raise ValueError("Raw codec requires payload.input.state_json.project.")

    current_sequence = input_payload.get("current_sequence_state_json")
    if not isinstance(current_sequence, dict):
        current_sequence = find_active_sequence(full_state)

    prompt_project: dict[str, Any] = {}
    for key in ("name", "path", "target_project_path", "active_sequence_alias"):
        if project.get(key) is not None:
            prompt_project[key] = copy.deepcopy(project[key])
    if "root_item" in project:
        prompt_project["root_item"] = copy.deepcopy(project.get("root_item"))
    prompt_project["sequences"] = [copy.deepcopy(current_sequence)] if isinstance(current_sequence, dict) else []
    return {"project": prompt_project}


def build_raw_user_text(sample: dict[str, Any], max_prompt_state_chars: int) -> tuple[str, dict[str, Any]]:
    raw_state = compact_numeric_precision(build_raw_prompt_state_view(sample))
    state_json_text, state_truncation = truncate_text(
        json.dumps(raw_state, ensure_ascii=False, separators=(",", ":")),
        max_prompt_state_chars,
    )
    source_asset_text = json.dumps(
        compact_numeric_precision(compact_source_asset_for_prompt(sample["input"].get("source_asset"), sample=sample)),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return (
        "\n".join(
            [
                DEFAULT_TASK_INSTRUCTION,
                "",
                f"case_id: {sample['case_id']}",
                f"step_index: {sample['step_index']}",
                f"sequence_name: {sample['sequence_name']}",
                "",
                "Media role guide:",
                "- 'Current state video' means the rendered timeline state before this editing step.",
                "- 'Source asset ...' means the asset that should be inserted or manipulated in this step.",
                "- In project_state_json below, the full project tree is kept so you can see all sequence introductions and hierarchy.",
                "- In project_state_json below, only the active sequence listed in active_sequence_alias has detailed timeline state under project.sequences.",
                "",
                "source_asset_json:",
                source_asset_text,
                "",
                "project_state_json:",
                state_json_text,
                "",
                "Return the exact JSON tool calls for this step.",
            ]
        ),
        state_truncation,
    )


def normalize_raw_state_keyframes(value: Any) -> Any:
    """Convert prproj_to_json keyframe times to the training prompt schema."""
    if isinstance(value, list):
        return [normalize_raw_state_keyframes(item) for item in value]
    if not isinstance(value, dict):
        return value

    normalized = {
        key: normalize_raw_state_keyframes(item)
        for key, item in value.items()
    }
    keyframes = normalized.get("keyframes")
    if not isinstance(keyframes, list):
        return normalized

    for keyframe in keyframes:
        if not isinstance(keyframe, dict) or "timeSeconds" in keyframe:
            continue
        time_value = keyframe.get("time")
        if not isinstance(time_value, dict):
            continue
        seconds = time_value.get("seconds")
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            continue
        keyframe["timeSeconds"] = seconds
        keyframe.pop("time", None)
    return normalized


def normalize_raw_state_payload(payload: dict[str, Any]) -> dict[str, Any]:
    input_payload = payload.get("input")
    if not isinstance(input_payload, dict):
        return payload
    normalized = copy.deepcopy(payload)
    normalized_input = normalized["input"]
    for key in ("state_json", "current_sequence_state_json", "prompt_state_json"):
        if key in normalized_input:
            normalized_input[key] = normalize_raw_state_keyframes(normalized_input[key])
    return normalized


def preprocess_payload(payload: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    payload = align_empty_current_sequence_media(payload)
    if "messages" in payload:
        if args.resolved_payload_codec == PAYLOAD_CODEC_COMPACT_V2:
            return encode_record_as_compact_v2(payload)
        return payload
    if isinstance(payload.get("input"), dict) and payload.get("case_id") is not None and payload.get("step_index") is not None:
        payload = normalize_raw_state_payload(payload)
        return build_record_for_inference(payload, args)
    return payload


def try_parse_json_fragment(text: str) -> tuple[Any | None, str | None]:
    stripped = text.strip()
    if not stripped:
        return None, "empty_prediction"
    decoder = json.JSONDecoder()
    for start_char in ("{", "["):
        start = stripped.find(start_char)
        if start < 0:
            continue
        try:
            value, _end = decoder.raw_decode(stripped[start:])
            return value, None
        except json.JSONDecodeError as error:
            last_error = f"{type(error).__name__}: {error}"
            continue
    return None, last_error if "last_error" in locals() else "no_json_object_found"


def decode_compact_v2_local_ids(value: Any, id_map: list[str]) -> Any:
    codec = LocalIdRowCodec(id_map)
    if isinstance(value, str):
        return codec.decode(value)
    if isinstance(value, list):
        return [decode_compact_v2_local_ids(item, id_map) for item in value]
    if isinstance(value, dict):
        decoded: dict[Any, Any] = {}
        for key, item in value.items():
            decoded_key = codec.decode(key) if isinstance(key, str) else key
            if decoded_key in decoded:
                raise ValueError(f"local-ID decoding created a duplicate object key: {decoded_key!r}")
            decoded[decoded_key] = decode_compact_v2_local_ids(item, id_map)
        return decoded
    return value


def decode_prediction_for_execution(
    parsed_model_json: Any | None,
    parse_error: str | None,
    payload_codec: str = PAYLOAD_CODEC_COMPACT_V1,
    local_id_map: list[str] | None = None,
) -> tuple[Any | None, str | None]:
    if parsed_model_json is None:
        return None, parse_error
    if payload_codec == PAYLOAD_CODEC_RAW:
        return parsed_model_json, parse_error
    if payload_codec not in (PAYLOAD_CODEC_COMPACT_V1, PAYLOAD_CODEC_COMPACT_V2):
        return None, f"unsupported_payload_codec: {payload_codec}"
    try:
        compact_payload = parsed_model_json
        if payload_codec == PAYLOAD_CODEC_COMPACT_V2:
            if local_id_map is None:
                raise ValueError("compact-v2 output decoding requires the prompt metadata.localIdMap")
            compact_payload = decode_compact_v2_local_ids(compact_payload, local_id_map)
        return expand_compact_model_payload(compact_payload), parse_error
    except (TypeError, ValueError) as error:
        error_prefix = "compact_v2" if payload_codec == PAYLOAD_CODEC_COMPACT_V2 else "compact_v1"
        return None, f"{error_prefix}_decode_error: {type(error).__name__}: {error}"


def configure_runtime_env(args: argparse.Namespace) -> None:
    os.environ.pop("FORCE_QWENVL_VIDEO_READER", None)
    os.environ["ENABLE_AUDIO_OUTPUT"] = "False"
    os.environ["USE_AUDIO_IN_VIDEO"] = "False"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["MAX_RATIO"] = str(args.max_ratio)
    os.environ["FPS"] = str(args.fps)
    os.environ["FPS_MIN_FRAMES"] = str(args.fps_min_frames)
    os.environ["FPS_MAX_FRAMES"] = str(args.fps_max_frames)
    os.environ["MIN_PIXELS"] = str(args.min_pixels)
    os.environ["MAX_PIXELS"] = str(args.max_pixels)
    os.environ["VIDEO_MIN_PIXELS"] = str(args.video_min_pixels)
    os.environ["VIDEO_MAX_PIXELS"] = str(args.video_max_pixels)
    os.environ["VIDEO_TOTAL_PIXELS"] = str(args.video_total_pixels)


def normalize_processor_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in kwargs.items() if key != "nframes" and value is not None}


def summarize_processed_media(items: Any) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    if not isinstance(items, list):
        return summary
    for item in items:
        entry: dict[str, Any] = {"type": type(item).__name__}
        shape = getattr(item, "shape", None)
        if shape is not None:
            with_context = [int(value) for value in shape] if all(isinstance(value, int) for value in shape) else list(shape)
            entry["shape"] = with_context
        if isinstance(item, (str, int, float, bool)) or item is None:
            entry["value"] = item
        summary.append(entry)
    return summary


def tensor_shape(value: Any) -> list[int] | None:
    shape = getattr(value, "shape", None)
    if shape is None:
        return None
    return [int(item) for item in shape]


def local_path_candidates(path: Path) -> list[Path]:
    candidates = [path]
    path_text = str(path)
    from prp_config import alias_path
    if str(alias_path(path_text)) != path_text:
        candidates.append(alias_path(path_text))
    return candidates


def first_existing_path(path: Path) -> Path | None:
    return next((candidate for candidate in local_path_candidates(path) if candidate.exists()), None)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json_object(path: Path, *, description: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{description} must be a JSON object: {path}")
    return value


def load_adapter_training_args(adapter_path: str) -> tuple[dict[str, Any] | None, Path | None]:
    requested_path = Path(adapter_path).expanduser() / "args.json"
    args_path = first_existing_path(requested_path)
    if args_path is None:
        return None, None
    training_args = load_json_object(args_path, description="Adapter args")
    return training_args, args_path


def adapter_dataset_paths(training_args: dict[str, Any]) -> list[Path]:
    paths: list[Path] = []
    for key in ("dataset", "train_dataset"):
        value = training_args.get(key)
        values = value if isinstance(value, list) else [value]
        for item in values:
            if isinstance(item, str) and item.strip():
                paths.append(Path(item).expanduser())
    return paths


def resolve_payload_codec(
    requested_codec: str,
    training_args: dict[str, Any] | None,
) -> tuple[str, str]:
    if requested_codec != PAYLOAD_CODEC_AUTO:
        return requested_codec, "command_line"
    if training_args is None:
        raise ValueError(
            "Cannot auto-detect payload codec because adapter args.json was not found. "
            "Pass --payload-codec raw or --payload-codec compact-v1 explicitly."
        )

    detected: list[tuple[str, Path]] = []
    for dataset_path in adapter_dataset_paths(training_args):
        resolved_dataset = first_existing_path(dataset_path) or dataset_path
        for filename in ("version_metadata.json", "split_manifest.json"):
            metadata_path = resolved_dataset.parent / filename
            if not metadata_path.exists():
                continue
            metadata = load_json_object(metadata_path, description="Dataset metadata")
            codec = metadata.get("codecVersion")
            if codec in (PAYLOAD_CODEC_COMPACT_V1, PAYLOAD_CODEC_COMPACT_V2):
                detected.append((codec, metadata_path))
            elif codec in (None, "", PAYLOAD_CODEC_RAW):
                detected.append((PAYLOAD_CODEC_RAW, metadata_path))
            else:
                raise ValueError(f"Unsupported adapter dataset codec {codec!r}: {metadata_path}")

    codec_values = {codec for codec, _path in detected}
    if len(codec_values) > 1:
        details = ", ".join(f"{path}={codec}" for codec, path in detected)
        raise ValueError(f"Conflicting payload codecs in adapter datasets: {details}")
    if len(codec_values) == 1:
        codec = next(iter(codec_values))
        source = next(str(path) for value, path in detected if value == codec)
        return codec, source
    raise ValueError(
        "Cannot auto-detect payload codec from adapter dataset manifests. "
        "Pass --payload-codec explicitly."
    )


def resolve_compact_v2_tokenizer_manifest(
    requested_path: str | None,
    payload_codec: str,
    training_args: dict[str, Any] | None,
) -> tuple[Path | None, str | None]:
    if payload_codec != PAYLOAD_CODEC_COMPACT_V2:
        if requested_path:
            raise ValueError("--tokenizer-manifest is only valid with compact-v2 payloads.")
        return None, None

    if requested_path:
        resolved = first_existing_path(Path(requested_path).expanduser())
        if resolved is None:
            raise FileNotFoundError(f"compact-v2 tokenizer manifest does not exist: {requested_path}")
        return resolved.resolve(), "command_line"
    if training_args is None:
        raise ValueError("Cannot resolve the compact-v2 tokenizer manifest without adapter args.json.")

    candidates: list[tuple[Path, str, str | None]] = []
    for dataset_path in adapter_dataset_paths(training_args):
        resolved_dataset = first_existing_path(dataset_path) or dataset_path
        dataset_dir = resolved_dataset.parent
        for filename in ("split_manifest.json", "version_metadata.json"):
            metadata_path = dataset_dir / filename
            if not metadata_path.exists():
                continue
            metadata = load_json_object(metadata_path, description="Dataset metadata")
            tokenizer_ref = metadata.get("tokenizerManifest")
            if isinstance(tokenizer_ref, dict) and isinstance(tokenizer_ref.get("path"), str):
                manifest_path = first_existing_path(Path(tokenizer_ref["path"]).expanduser())
                if manifest_path is not None:
                    candidates.append((manifest_path.resolve(), str(metadata_path), tokenizer_ref.get("sha256")))
        adjacent = dataset_dir / "compact_v2_tokenizer_manifest.json"
        if adjacent.exists():
            candidates.append((adjacent.resolve(), str(adjacent), None))

    unique: dict[Path, tuple[str, str | None]] = {}
    for path, source, expected_sha in candidates:
        if expected_sha and sha256_file(path) != expected_sha:
            raise ValueError(f"compact-v2 tokenizer manifest hash mismatch: {path}")
        unique[path] = (source, expected_sha)
    if not unique:
        raise ValueError("Cannot find compact_v2_tokenizer_manifest.json for the adapter training dataset.")

    hashes = {sha256_file(path) for path in unique}
    if len(hashes) != 1:
        raise ValueError(f"Conflicting compact-v2 tokenizer manifests: {[str(path) for path in unique]}")
    path = next(iter(unique))
    source, _expected_sha = unique[path]
    manifest = load_json_object(path, description="compact-v2 tokenizer manifest")
    if manifest.get("codecVersion") != PAYLOAD_CODEC_COMPACT_V2:
        raise ValueError(
            f"Tokenizer manifest codec does not match {PAYLOAD_CODEC_COMPACT_V2}: "
            f"{manifest.get('codecVersion')!r}"
        )
    return path, source


def validate_adapter_token_alignment(adapter_path: str, tokenizer_manifest: dict[str, Any] | None) -> Path | None:
    if tokenizer_manifest is None:
        return None
    requested = Path(adapter_path).expanduser() / "adapter_config.json"
    config_path = first_existing_path(requested)
    if config_path is None:
        raise FileNotFoundError(f"Adapter config does not exist: {requested}")
    config = load_json_object(config_path, description="Adapter config")
    expected_ids = [int(item["tokenId"]) for item in tokenizer_manifest.get("tokens") or []]
    if len(expected_ids) != int(tokenizer_manifest.get("addedTokenCount", -1)):
        raise ValueError("Tokenizer manifest addedTokenCount does not match its token list.")
    configured = config.get("trainable_token_indices")
    expected_modules = ("thinker.model.embed_tokens", "thinker.lm_head")
    mismatches = {
        module: configured.get(module) if isinstance(configured, dict) else None
        for module in expected_modules
        if not isinstance(configured, dict) or configured.get(module) != expected_ids
    }
    if mismatches:
        raise ValueError(
            "Adapter trainable token rows do not match the compact-v2 tokenizer manifest: "
            + json.dumps(mismatches, ensure_ascii=False, sort_keys=True)
        )
    return config_path


def validate_adapter_training_args(args: argparse.Namespace, training_args: dict[str, Any] | None) -> None:
    if training_args is None:
        return
    # max_new_tokens is a generation budget, not a training-shape invariant.
    # The demo needs to raise it for real tool-call JSON generation while keeping
    # model/runtime compatibility checks strict.
    expected = {
        "model": args.base_model,
        "temperature": 0.0,
        "attn_impl": args.attn_impl,
        "torch_dtype": "bfloat16",
    }
    mismatches = {
        key: {"training": training_args.get(key), "inference": value}
        for key, value in expected.items()
        if training_args.get(key) != value
    }
    if mismatches:
        raise ValueError(
            "Inference defaults do not match adapter training args: "
            + json.dumps(mismatches, ensure_ascii=False, sort_keys=True)
        )


def main() -> int:
    args = parse_args()

    import torch
    from peft import PeftModel
    from qwen_omni_utils import process_mm_info
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    from compact_v2_ms_swift_runtime import (
        add_manifest_tokens,
        load_manifest,
        patch_qwen_omni_embedding_accessors,
    )

    training_args, adapter_args_path = load_adapter_training_args(args.adapter)
    validate_adapter_training_args(args, training_args)
    args.resolved_payload_codec, args.payload_codec_source = resolve_payload_codec(args.payload_codec, training_args)
    tokenizer_manifest_path, tokenizer_manifest_source = resolve_compact_v2_tokenizer_manifest(
        args.tokenizer_manifest,
        args.resolved_payload_codec,
        training_args,
    )
    tokenizer_manifest = load_manifest(tokenizer_manifest_path) if tokenizer_manifest_path else None
    adapter_config_path = validate_adapter_token_alignment(args.adapter, tokenizer_manifest)
    configure_runtime_env(args)

    payload_path = Path(args.payload).expanduser().resolve()
    raw_payload = load_payload(payload_path)
    payload = preprocess_payload(raw_payload, args)
    prompt_conversation, plain_user_text = normalize_payload_to_prompt_conversation(
        payload,
        audio_max_seconds=args.audio_max_seconds,
        audio_max_samples=args.audio_max_samples,
    )
    prompt_conversations = [prompt_conversation]

    processor = Qwen2_5OmniProcessor.from_pretrained(args.base_model)
    compact_v2_token_ids = add_manifest_tokens(processor, tokenizer_manifest) if tokenizer_manifest else []
    prompt = processor.apply_chat_template(prompt_conversations, add_generation_prompt=True, tokenize=False)

    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map=args.device,
        attn_implementation=args.attn_impl,
    )
    if tokenizer_manifest is not None:
        patch_qwen_omni_embedding_accessors(model)
    model = PeftModel.from_pretrained(model, args.adapter)
    base_model = model.get_base_model()
    if hasattr(base_model, "disable_talker"):
        base_model.disable_talker()
    model.eval()

    audios, images, videos = process_mm_info(prompt_conversations, use_audio_in_video=False)
    processor_kwargs = normalize_processor_kwargs(copy.deepcopy(payload.get("chat_template_kwargs") or {}))
    inputs = processor(
        text=prompt,
        videos=copy.deepcopy(videos),
        images=copy.deepcopy(images),
        audio=copy.deepcopy(audios),
        return_tensors="pt",
        padding=True,
        use_audio_in_video=False,
        **processor_kwargs,
    )
    inputs = {k: (v.to(args.device) if hasattr(v, "to") else v) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            thinker_max_new_tokens=args.max_new_tokens,
            do_sample=False,
            return_audio=False,
            use_audio_in_video=False,
        )

    input_len = int(inputs["input_ids"].shape[1])
    gen_ids = outputs[0][input_len:].detach().cpu()
    pred_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
    pred_text_with_specials = processor.tokenizer.decode(gen_ids, skip_special_tokens=False)
    parsed_model_json, parse_error = try_parse_json_fragment(pred_text)
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    local_id_map = metadata.get("localIdMap") if args.resolved_payload_codec == PAYLOAD_CODEC_COMPACT_V2 else None
    parsed_local_id_decoded_json = (
        decode_compact_v2_local_ids(parsed_model_json, local_id_map)
        if parsed_model_json is not None and isinstance(local_id_map, list)
        else None
    )
    parsed_json, parse_error = decode_prediction_for_execution(
        parsed_model_json,
        parse_error,
        args.resolved_payload_codec,
        local_id_map,
    )

    result = {
        "ok": True,
        "payloadPath": str(payload_path),
        "payloadCodec": args.resolved_payload_codec,
        "payloadCodecSource": args.payload_codec_source,
        "adapterArgsPath": str(adapter_args_path) if adapter_args_path else None,
        "adapterConfigPath": str(adapter_config_path) if adapter_config_path else None,
        "tokenizerManifestPath": str(tokenizer_manifest_path) if tokenizer_manifest_path else None,
        "tokenizerManifestSource": tokenizer_manifest_source,
        "tokenizerLength": len(processor.tokenizer),
        "compactV2TokenIdRange": (
            [min(compact_v2_token_ids), max(compact_v2_token_ids)] if compact_v2_token_ids else None
        ),
        "device": args.device,
        "predTokenLen": int(gen_ids.numel()),
        "predTokenIds": gen_ids.tolist(),
        "predText": pred_text,
        "predTextWithSpecials": pred_text_with_specials,
        "parsedModelJson": parsed_model_json,
        "parsedLocalIdDecodedJson": parsed_local_id_decoded_json,
        "parsedCompactJson": (
            parsed_local_id_decoded_json
            if args.resolved_payload_codec == PAYLOAD_CODEC_COMPACT_V2
            else parsed_model_json if args.resolved_payload_codec == PAYLOAD_CODEC_COMPACT_V1 else None
        ),
        "parsedJson": parsed_json,
        "parseError": parse_error,
        "inputSummary": {
            "payloadMode": "messages" if "messages" in raw_payload else "raw_step_sample",
            "videos": payload.get("videos") or [],
            "images": payload.get("images") or [],
            "audios": payload.get("audios") or [],
            "chatTemplateKwargs": payload.get("chat_template_kwargs") or {},
            "userTextChars": len(plain_user_text),
            "metadata": payload.get("metadata"),
        },
        "modelInput": {
            "plainUserText": plain_user_text,
            "plainUserTextChars": len(plain_user_text),
            "promptConversation": prompt_conversations,
            "finalPrompt": prompt,
            "finalPromptType": type(prompt).__name__,
            "finalPromptChars": len(prompt) if isinstance(prompt, str) else None,
            "finalPromptItemChars": [len(item) for item in prompt] if isinstance(prompt, list) else None,
            "processorKwargs": processor_kwargs,
            "processedMediaSummary": {
                "audios": summarize_processed_media(audios),
                "images": summarize_processed_media(images),
                "videos": summarize_processed_media(videos),
            },
            "tensorShapes": {
                key: tensor_shape(value)
                for key, value in inputs.items()
                if tensor_shape(value) is not None
            },
        },
    }
    output_text = json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None) + "\n"
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output_text, encoding="utf-8")
    print(output_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

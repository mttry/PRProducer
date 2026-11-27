from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image


def _media_url(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"expected a non-empty media path or URL, got {value!r}")
    if "://" in value or value.startswith("data:"):
        return value
    return Path(value).expanduser().resolve().as_uri()


def _video_jpeg_data_url(video: Any) -> str:
    if isinstance(video, tuple):
        video = video[0]
    if hasattr(video, "detach"):
        video = video.detach().cpu().numpy()
    frames = np.asarray(video)
    if frames.ndim != 4:
        raise ValueError(f"expected a 4D video tensor, got shape={frames.shape}")
    if frames.shape[1] in (1, 3, 4):
        frames = np.transpose(frames, (0, 2, 3, 1))
    if np.issubdtype(frames.dtype, np.floating):
        if float(frames.max(initial=0)) <= 1.0:
            frames = frames * 255.0
        frames = np.clip(frames, 0, 255).astype(np.uint8)
    elif frames.dtype != np.uint8:
        frames = np.clip(frames, 0, 255).astype(np.uint8)

    encoded_frames: list[str] = []
    for frame in frames:
        if frame.shape[-1] == 1:
            frame = frame[..., 0]
        elif frame.shape[-1] == 4:
            frame = frame[..., :3]
        output = BytesIO()
        Image.fromarray(frame).save(output, format="JPEG", quality=95)
        encoded_frames.append(base64.b64encode(output.getvalue()).decode("ascii"))
    return "data:video/jpeg;base64," + ",".join(encoded_frames)


def to_openai_messages(
    conversation: list[dict[str, Any]],
    *,
    preprocessed_videos: list[Any] | None = None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    video_index = 0
    for message in conversation:
        converted_content: list[dict[str, Any]] = []
        content = message.get("content")
        if isinstance(content, str):
            converted_content.append({"type": "text", "text": content})
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    raise TypeError(f"unsupported conversation item: {item!r}")
                item_type = item.get("type")
                if item_type == "text":
                    converted_content.append({"type": "text", "text": str(item.get("text", ""))})
                elif item_type in {"image", "video", "audio"}:
                    if item_type == "video" and preprocessed_videos is not None:
                        if video_index >= len(preprocessed_videos):
                            raise ValueError("conversation contains more videos than preprocessed media")
                        url = _video_jpeg_data_url(preprocessed_videos[video_index])
                        video_index += 1
                    else:
                        url = _media_url(item.get(item_type))
                    converted_content.append(
                        {
                            "type": f"{item_type}_url",
                            f"{item_type}_url": {"url": url},
                        }
                    )
                else:
                    raise ValueError(f"unsupported conversation item type: {item_type!r}")
        else:
            raise TypeError(f"unsupported message content: {content!r}")
        messages.append({"role": message["role"], "content": converted_content})
    if preprocessed_videos is not None and video_index != len(preprocessed_videos):
        raise ValueError(
            f"conversation consumed {video_index} videos, got {len(preprocessed_videos)} preprocessed videos"
        )
    return messages


def chat_completion(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    timeout_seconds: float,
    mm_processor_kwargs: dict[str, Any] | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    logprobs: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "stream": False,
    }
    if seed is not None:
        payload["seed"] = int(seed)
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 0
    if mm_processor_kwargs:
        payload["mm_processor_kwargs"] = mm_processor_kwargs
    request = Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            result = json.load(response)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"vLLM HTTP {error.code}: {detail}") from error
    choices = result.get("choices") or []
    if not choices:
        raise RuntimeError(f"vLLM response has no choices: {result}")
    message = choices[0].get("message") or {}
    content_logprobs = ((choices[0].get("logprobs") or {}).get("content") or [])
    return {
        "text": message.get("content") or "",
        "usage": result.get("usage") or {},
        "finish_reason": choices[0].get("finish_reason"),
        "content_logprobs": content_logprobs,
        "raw": result,
    }

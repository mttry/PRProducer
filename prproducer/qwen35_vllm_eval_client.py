"""Validation60 Qwen3.5 vLLM HTTP client with training-time saliency sampling."""

from __future__ import annotations

import json
import base64
import os
import re
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from prproducer.qwen35_saliency_video import install as install_saliency_video
from vllm_omni_client import _video_jpeg_data_url


PLACEHOLDER = re.compile(r"(<image>|<video>|<audio>)")


def openai_messages(row: dict) -> list[dict]:
    media = {key: iter(row.get(key) or []) for key in ("images", "videos", "audios")}
    messages = []
    for message in row["messages"]:
        if message["role"] == "assistant":
            break
        content = message["content"]
        if not isinstance(content, str):
            raise TypeError("expected string chat content")
        if not PLACEHOLDER.search(content):
            messages.append({"role": message["role"], "content": content})
            continue
        parts = []
        for segment in PLACEHOLDER.split(content):
            if not segment:
                continue
            if segment == "<image>":
                from qwen_vl_utils import fetch_image

                source = next(media["images"])
                image = fetch_image(
                    {"image": source, "min_pixels": 37632, "max_pixels": 99568},
                    image_patch_size=16,
                )
                buffer = BytesIO()
                image.save(buffer, format="PNG")
                url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
                parts.append({"type": "image_url", "image_url": {"url": url}})
            elif segment == "<video>":
                from qwen_vl_utils import fetch_video

                source = next(media["videos"])
                install_saliency_video()
                selected, metadata = fetch_video(
                    {"video": source, "min_pixels": 37632, "max_pixels": 99568, "total_pixels": 5880000},
                    image_patch_size=16,
                    return_video_metadata=True,
                )
                if len(selected) == 1:
                    # The training processor pads one frame to a two-frame
                    # temporal patch; the vLLM processor rejects t=1 first.
                    selected = selected.repeat((2, 1, 1, 1))
                    metadata = dict(metadata, frames_indices=list(metadata["frames_indices"]) * 2)
                metadata = dict(metadata, duration=metadata["total_num_frames"] / metadata["fps"])
                header = base64.b64encode(json.dumps(metadata).encode("utf-8")).decode("ascii")
                video_url = _video_jpeg_data_url(selected).replace(
                    "data:video/jpeg;base64,", f"data:video/jpeg;base64,qwen35meta:{header},", 1
                )
                parts.append({"type": "video_url", "video_url": {"url": video_url}})
            elif segment == "<audio>":
                raise ValueError("audio must be converted to timestamped captions before vLLM inference")
            else:
                parts.append({"type": "text", "text": segment})
        messages.append({"role": message["role"], "content": parts})
    for kind, iterator in media.items():
        if next(iterator, None) is not None:
            raise ValueError(f"unused {kind} in evaluation row")
    return messages


class Qwen35VllmEvalClient:
    def __init__(self, base_url: str, model: str, max_input_tokens: int, timeout_seconds: float = 240):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_input_tokens = max_input_tokens
        self.timeout_seconds = timeout_seconds
        self._alignment_loaded = False
        self.last_inference_alignment = None

    def inference_alignment(self):
        if not self._alignment_loaded:
            from prproducer.qwen35_inference_alignment import discover_alignment
            try:
                request = Request(self.base_url + '/v1/models')
                with build_opener(ProxyHandler({})).open(request, timeout=min(self.timeout_seconds, 10)) as response:
                    models = json.load(response)
            except (OSError, ValueError):
                # Retry discovery on the next call after a transient metadata
                # failure; do not permanently cache an unavailable service.
                return None
            self.last_inference_alignment = discover_alignment(models, self.model)
            self._alignment_loaded = True
        return self.last_inference_alignment

    def post(self, route: str, payload: dict) -> dict:
        request = Request(
            self.base_url + route,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with build_opener(ProxyHandler({})).open(request, timeout=self.timeout_seconds) as response:
                return json.load(response)
        except HTTPError as error:
            body = error.read(3000).decode("utf-8", errors="replace")
            raise RuntimeError(f"vLLM HTTP {error.code}: {body}") from error

    def infer_row(self, row: dict, max_tokens: int, temperature: float = 0.0) -> tuple[str, str | None, int | None]:
        from swift.template.base import MaxLengthError

        self.last_reasoning = ""
        messages = openai_messages(row)
        try:
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            # Legacy checkpoint-19300 was trained with CoT inside the answer
            # JSON rather than Qwen's separate thinking channel. Keep the
            # default unchanged for current checkpoints and allow its dedicated
            # evaluation launcher to restore the native chat-template mode.
            enable_thinking = os.environ.get("QWEN35_ENABLE_THINKING")
            if enable_thinking is not None:
                payload["chat_template_kwargs"] = {
                    "enable_thinking": enable_thinking.strip().lower()
                    in {"1", "true", "yes", "on"}
                }
            from prproducer.qwen35_inference_alignment import aligned_payload
            payload = aligned_payload(payload, self.inference_alignment())
            result = self.post("/v1/chat/completions", payload)
        except RuntimeError as error:
            detail = str(error).lower()
            if "http 400" in detail and any(
                phrase in detail for phrase in ("context length", "max_model_len", "maximum number of tokens")
            ):
                raise MaxLengthError(str(error)) from error
            raise
        choice = result["choices"][0]
        message = choice.get("message") or {}
        self.last_reasoning = str(message.get("reasoning") or message.get("reasoning_content") or "")
        usage = result.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        if prompt_tokens is None:
            raise RuntimeError("vLLM response has no prompt token count; cannot enforce the configured input limit")
        if int(prompt_tokens) > self.max_input_tokens:
            raise MaxLengthError(f"vLLM input {prompt_tokens} tokens exceeds {self.max_input_tokens}")
        return str(message.get("content") or ""), choice.get("finish_reason"), usage.get("completion_tokens")

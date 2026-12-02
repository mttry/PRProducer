"""OpenAI-compatible API Editor transport using the existing external-editor media/schema protocol."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from prproducer.stock_fetch import common_messages
from prp_config import LLM_BASE_URL


class ApiEditorClient:
    def __init__(self, model: str, key_file: str, timeout_seconds: float = 660):
        self.model = model
        self.key_file = Path(key_file)
        self.timeout_seconds = timeout_seconds
        self.last_reasoning = ""

    def infer_row(self, row: dict, max_tokens: int, temperature: float = 0.0) -> tuple[str, str | None, int | None]:
        from semantic_case_annotation.caption_assets_shared import load_api_key

        messages = common_messages(row)
        # External editors need the explicit tool definition matching the row's
        # clocks and state contract. Legacy bbox runs retain their old schema.
        if row.get('metadata', {}).get('toolContract') == 'v3':
            system = Path(__file__).resolve().parents[1] / 'schemas/tool_schema_v3/system_prompt.txt'
            messages[0] = {'role': 'system', 'content': system.read_text()}
        payload = {"model": self.model, "messages": messages,
                   "temperature": 0, "max_tokens": max_tokens}
        if os.environ.get("CREATIVE_EDITOR_THINKING") == "disabled":
            payload["thinking"] = {"type": "disabled"}
        request = Request(
            os.environ.get("CREATIVE_EDITOR_BASE_URL", LLM_BASE_URL).rstrip("/") + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": "Bearer " + load_api_key(self.key_file),
                     "Content-Type": "application/json"},
        )
        opener = build_opener(ProxyHandler({}))
        for attempt in range(3):
            try:
                with opener.open(request, timeout=self.timeout_seconds) as response:
                    result = json.load(response)
                break
            except HTTPError as error:
                detail = error.read(3000).decode("utf-8", errors="replace")
                if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                    raise RuntimeError(f"Editor API HTTP {error.code}: {detail}") from error
            except (TimeoutError, URLError) as error:
                if attempt == 2:
                    raise RuntimeError(f"Editor API transport error: {error}") from error
            time.sleep(5 * (attempt + 1))
        choice = result["choices"][0]
        message = choice.get("message") or {}
        self.last_reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "")
        return (str(message.get("content") or ""), choice.get("finish_reason"),
                (result.get("usage") or {}).get("completion_tokens"))

#!/usr/bin/env python3
"""Caption FilmEditing assets with Qwen 3.6 27B through ModelProxy."""

from __future__ import annotations

from prp_config import CAPTION_BASE_URL
import argparse
import base64
import ctypes
import gc
import json
import mimetypes
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantic_case_annotation import caption_assets_shared as shared
from semantic_case_annotation.pipeline import (
    ASSET_SCHEMA,
    PipelineError,
    append_jsonl_locked,
    read_json,
    utc_now,
    validate_schema,
)


# Caption models are served through an OpenAI-compatible endpoint.
DEFAULT_MODEL = "qwen3p6-27B"
DEFAULT_BASE_URL = CAPTION_BASE_URL
DEFAULT_RUN_ROOT = Path(
    "outputs/"
    "semantic_case_annotation_runs/gemini35_flash_val60_train1000_seed20260810"
)


def release_process_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError):
        pass


def ensure_local_no_proxy(base_urls: Sequence[str] = ()) -> None:
    hosts = ["127.0.0.1", "localhost"]
    for base_url in base_urls:
        hostname = urllib.parse.urlparse(str(base_url)).hostname
        if hostname and hostname not in hosts:
            hosts.append(hostname)
    for key in ("no_proxy", "NO_PROXY"):
        current = [value for value in os.environ.get(key, "").split(",") if value]
        for host in hosts:
            if host not in current:
                current.append(host)
        os.environ[key] = ",".join(current)


def json_candidates(text: str) -> list[Any]:
    """Return complete JSON values, prioritizing content inside answer tags."""
    sources = [
        match.group(1)
        for match in re.finditer(r"<answer>\s*(.*?)\s*</answer>", text, re.S)
    ]
    sources.append(text)
    decoder = json.JSONDecoder()
    candidates: list[Any] = []
    for source in sources:
        stripped = source.strip()
        if not stripped:
            continue
        try:
            candidates.append(json.loads(stripped))
            continue
        except json.JSONDecodeError:
            pass
        for index, character in enumerate(stripped):
            if character not in "{[":
                continue
            try:
                value, _ = decoder.raw_decode(stripped[index:])
            except json.JSONDecodeError:
                continue
            candidates.append(value)
    return candidates


def reusable_complete_status(
    case_id: str, args: argparse.Namespace
) -> dict[str, Any] | None:
    """Fast-resume a fully validated caption case without rediscovering its project."""
    if args.force or not args.reuse_valid_existing_captions:
        return None
    work_dir = args.run_root / "work" / case_id
    status_path = work_dir / "caption_status.json"
    captions_path = work_dir / "asset_captions.json"
    if not status_path.is_file() or not captions_path.is_file():
        return None
    try:
        status = read_json(status_path)
        captions = read_json(captions_path)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(status, dict) or status.get("stage") != "asset_captions_complete":
        return None
    if not isinstance(captions, list) or status.get("asset_count") != len(captions):
        return None
    hashes = set()
    for item in captions:
        if not isinstance(item, dict) or not item.get("sha256"):
            return None
        if validate_schema(item.get("caption"), ASSET_SCHEMA):
            return None
        hashes.add(str(item["sha256"]))
    if len(hashes) != len(captions):
        return None
    return {**status, "resume": "validated_complete"}


class Qwen36CaptionClient:
    """OpenAI-compatible multimodal client for Qwen 3.6 27B on ModelProxy."""

    caption_contract_prefix = "qwen3p6-27b-api-no-thinking-asset-caption-v2"

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        models: Sequence[str] | None = None,
        base_url: str = DEFAULT_BASE_URL,
        route_base_urls: Mapping[str, str] | None = None,
        route_served_models: Mapping[str, str] | None = None,
        route_api_keys: Mapping[str, str] | None = None,
        timeout: int = 300,
        retries: int = 8,
        max_tokens: int = 1024,
        route_max_token_overrides: Mapping[str, int] | None = None,
        request_start_interval: float = 0.25,
        route_concurrency: int = 3,
        route_concurrency_overrides: Mapping[str, int] | None = None,
        attempt_usage_log: Path | None = None,
    ) -> None:
        configured_models = [str(item).strip() for item in (models or [model])]
        self.models = tuple(dict.fromkeys(item for item in configured_models if item))
        if not self.models:
            raise ValueError("at least one Qwen model route is required")
        self.model = self.models[0]
        self.base_url = base_url.rstrip("/")
        configured_base_urls = route_base_urls or {}
        unknown_endpoints = set(configured_base_urls) - set(self.models)
        if unknown_endpoints:
            raise ValueError(
                "endpoint overrides reference unknown routes: "
                + ", ".join(sorted(unknown_endpoints))
            )
        self.route_base_urls = {
            route: str(configured_base_urls.get(route, self.base_url)).rstrip("/")
            for route in self.models
        }
        ensure_local_no_proxy(tuple(self.route_base_urls.values()))
        configured_served_models = route_served_models or {}
        unknown_served_models = set(configured_served_models) - set(self.models)
        if unknown_served_models:
            raise ValueError(
                "served-model overrides reference unknown routes: "
                + ", ".join(sorted(unknown_served_models))
            )
        self.route_served_models = {
            route: str(configured_served_models.get(route, route))
            for route in self.models
        }
        configured_api_keys = route_api_keys or {}
        unknown_api_keys = set(configured_api_keys) - set(self.models)
        if unknown_api_keys:
            raise ValueError(
                "API-key overrides reference unknown routes: "
                + ", ".join(sorted(unknown_api_keys))
            )
        self.route_api_keys = {
            route: str(configured_api_keys.get(route, "")).strip()
            for route in self.models
        }
        self.timeout = timeout
        self.retries = retries
        self.max_tokens = max_tokens
        configured_max_tokens = route_max_token_overrides or {}
        unknown_max_tokens = set(configured_max_tokens) - set(self.models)
        if unknown_max_tokens:
            raise ValueError(
                "max-token overrides reference unknown routes: "
                + ", ".join(sorted(unknown_max_tokens))
            )
        self._route_max_tokens = {
            route: int(configured_max_tokens.get(route, max_tokens))
            for route in self.models
        }
        if any(value < 1 for value in self._route_max_tokens.values()):
            raise ValueError("route max tokens must be at least 1")
        self.request_start_interval = request_start_interval
        self.attempt_usage_log = attempt_usage_log
        self._route_concurrency = route_concurrency
        configured_concurrency = route_concurrency_overrides or {}
        unknown_concurrency = set(configured_concurrency) - set(self.models)
        if unknown_concurrency:
            raise ValueError(
                "concurrency overrides reference unknown routes: "
                + ", ".join(sorted(unknown_concurrency))
            )
        self._route_concurrency_by_route = {
            route: int(configured_concurrency.get(route, route_concurrency))
            for route in self.models
        }
        if any(value < 1 for value in self._route_concurrency_by_route.values()):
            raise ValueError("route concurrency must be at least 1")
        self._route_condition = threading.Condition()
        self._route_states: dict[str, dict[str, Any]] = {
            route: {
                "inflight": 0,
                "ewma_latency_seconds": 60.0,
                "samples": 0,
                "assignments": 0,
                "successes": 0,
                "failures": 0,
                "consecutive_failures": 0,
                "cooldown_until": 0.0,
            }
            for route in self.models
        }
        self._pace_lock = threading.Lock()
        self._next_start = {route: 0.0 for route in self.models}

    def pace_request(self, route: str) -> None:
        with self._pace_lock:
            now = time.monotonic()
            scheduled = max(self._next_start[route], now)
            self._next_start[route] = scheduled + self.request_start_interval
        delay = scheduled - now
        if delay > 0:
            time.sleep(delay)

    def acquire_route(self) -> str:
        """Reserve the route with the shortest estimated completion time."""
        with self._route_condition:
            while True:
                now = time.monotonic()
                available = [
                    (route, state)
                    for route, state in self._route_states.items()
                    if state["inflight"] < self._route_concurrency_by_route[route]
                    and state["cooldown_until"] <= now
                ]
                if available:
                    # Keep one request on every healthy configured route so a slower
                    # service still contributes capacity and its live latency remains
                    # observable. Additional work follows shortest-completion scoring.
                    idle = [item for item in available if item[1]["inflight"] == 0]
                    candidates = idle or available
                    route, state = min(
                        candidates,
                        key=lambda item: (
                            item[1]["ewma_latency_seconds"]
                            * (item[1]["inflight"] + 1)
                            * (1.0 + min(item[1]["consecutive_failures"], 3)),
                            item[1]["assignments"],
                            item[0],
                        ),
                    )
                    state["inflight"] += 1
                    state["assignments"] += 1
                    return route

                cooldowns = [
                    state["cooldown_until"] - now
                    for route, state in self._route_states.items()
                    if state["inflight"] < self._route_concurrency_by_route[route]
                    and state["cooldown_until"] > now
                ]
                timeout = max(0.05, min(cooldowns, default=1.0))
                self._route_condition.wait(timeout=min(timeout, 1.0))

    def release_route(
        self, route: str, *, latency_seconds: float, success: bool
    ) -> dict[str, Any]:
        """Update live route speed and return the post-request scheduler state."""
        with self._route_condition:
            state = self._route_states[route]
            state["inflight"] -= 1
            if success:
                alpha = 0.3
                if state["samples"] == 0:
                    state["ewma_latency_seconds"] = latency_seconds
                else:
                    state["ewma_latency_seconds"] = (
                        alpha * latency_seconds
                        + (1.0 - alpha) * state["ewma_latency_seconds"]
                    )
                state["samples"] += 1
                state["successes"] += 1
                state["consecutive_failures"] = 0
                state["cooldown_until"] = 0.0
            else:
                state["failures"] += 1
                state["consecutive_failures"] += 1
                # Cap the exponent: a permanently dead route drives
                # consecutive_failures past 1023, where 2.0 ** n raises
                # OverflowError(34, 'Numerical result out of range') and kills
                # the whole case. The outer min() already caps cooldown at 30s.
                cooldown = min(30.0, 2.0 ** min(state["consecutive_failures"], 10))
                state["cooldown_until"] = time.monotonic() + cooldown
            snapshot = {
                "inflight": state["inflight"],
                "ewma_latency_seconds": round(
                    float(state["ewma_latency_seconds"]), 3
                ),
                "assignments": state["assignments"],
                "successes": state["successes"],
                "failures": state["failures"],
                "consecutive_failures": state["consecutive_failures"],
            }
            self._route_condition.notify_all()
            return snapshot

    def route_snapshot(self) -> dict[str, dict[str, Any]]:
        with self._route_condition:
            return {
                route: {
                    "source_endpoint": self.route_base_urls[route],
                    "authenticated": bool(self.route_api_keys[route]),
                    "concurrency_limit": self._route_concurrency_by_route[route],
                    "max_tokens": self._route_max_tokens[route],
                    "inflight": state["inflight"],
                    "ewma_latency_seconds": round(
                        float(state["ewma_latency_seconds"]), 3
                    ),
                    "assignments": state["assignments"],
                    "successes": state["successes"],
                    "failures": state["failures"],
                    "consecutive_failures": state["consecutive_failures"],
                }
                for route, state in self._route_states.items()
            }

    def _post(
        self, payload: Mapping[str, Any], *, base_url: str, api_key: str = ""
    ) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers=headers,
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[-2000:]
            raise PipelineError("model", f"Qwen Editor API HTTP {exc.code}: {detail}") from exc
        except json.JSONDecodeError as exc:
            raise PipelineError("model", f"Qwen ModelProxy returned invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise PipelineError("model", "Qwen ModelProxy returned a non-object response")
        return body

    def call(
        self,
        prompt: str,
        image_paths: Sequence[Path],
        schema_name: str,
        schema: Mapping[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        schema_instruction = (
            "\n\nThe final JSON must match this JSON Schema named "
            f"{schema_name}:\n"
            + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        )
        content: list[dict[str, Any]] = [
            {"type": "text", "text": prompt + schema_instruction}
        ]
        for path in image_paths:
            mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime};base64,{encoded}",
                        "detail": "high",
                    },
                }
            )
        payload = {
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a factual video-editing semantic annotation assistant. "
                        "Output <answer>{valid JSON}</answer>. "
                        "The answer tag may contain JSON only, with no Markdown."
                    ),
                },
                {"role": "user", "content": content},
            ],
            "temperature": 0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            route = self.acquire_route()
            source_endpoint = self.route_base_urls[route]
            served_model = self.route_served_models[route]
            started = time.monotonic()
            attempt_usage: dict[str, Any] = {
                "schema_name": schema_name,
                "model": route,
                "source_model": served_model,
                "source_endpoint": source_endpoint,
                "backend": "openai_chat_completions",
                "image_count": len(image_paths),
                "attempt": attempt,
                "requested_max_tokens": self._route_max_tokens[route],
                "started_at": utc_now(),
            }
            success = False
            result: tuple[Any, dict[str, Any]] | None = None
            try:
                self.pace_request(route)
                request_payload = {
                    **payload,
                    "model": served_model,
                    "max_tokens": self._route_max_tokens[route],
                }
                if (
                    served_model.startswith("qwen3.8")
                    and source_endpoint.startswith(("http://", "https://"))
                ):
                    request_payload["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema_name,
                            "strict": True,
                            "schema": schema,
                        },
                    }
                body = self._post(
                    request_payload,
                    base_url=source_endpoint,
                    api_key=self.route_api_keys[route],
                )
                choices = body.get("choices") or []
                first = choices[0] if choices else {}
                message = first.get("message") if isinstance(first, Mapping) else {}
                usage = body.get("usage") or {}
                attempt_usage.update(
                    {
                        "response_model": body.get("model"),
                        "api_usage": {
                            "promptTokenCount": usage.get("prompt_tokens"),
                            "candidatesTokenCount": usage.get("completion_tokens"),
                            "totalTokenCount": usage.get("total_tokens"),
                        },
                        "response_id": body.get("id"),
                        "finish_reason": (
                            first.get("finish_reason")
                            if isinstance(first, Mapping)
                            else None
                        ),
                        "received_at": utc_now(),
                    }
                )
                text = message.get("content") if isinstance(message, Mapping) else None
                if not isinstance(text, str) or not text.strip():
                    raise PipelineError(
                        "model",
                        "Qwen response contains no visible content; "
                        f"finish={attempt_usage['finish_reason']}; usage={usage}",
                    )
                candidate_errors: list[str] = []
                for value in json_candidates(text):
                    errors = validate_schema(value, schema)
                    if not errors:
                        success = True
                        result = (value, attempt_usage)
                        break
                    candidate_errors.append("; ".join(errors[:5]))
                if result is None:
                    detail = (
                        candidate_errors[-1]
                        if candidate_errors
                        else "no complete JSON value"
                    )
                    raise PipelineError("schema", detail)
            except (OSError, TimeoutError, urllib.error.URLError, PipelineError) as exc:
                last_error = exc
                attempt_usage["error"] = str(exc)
            finally:
                latency = time.monotonic() - started
                attempt_usage["latency_seconds"] = round(latency, 3)
                attempt_usage["route_state"] = self.release_route(
                    route, latency_seconds=latency, success=success
                )
                if self.attempt_usage_log is not None:
                    append_jsonl_locked(self.attempt_usage_log, attempt_usage)
            if result is not None:
                return result[0], {**attempt_usage, "called_at": utc_now()}
            if attempt < self.retries:
                time.sleep(min(2.0**attempt, 16.0) + random.random())
        if isinstance(last_error, PipelineError):
            raise last_error
        raise PipelineError("model", f"Qwen ModelProxy request failed: {last_error}")


def build_parser() -> argparse.ArgumentParser:
    parser = shared.build_parser()
    parser.description = __doc__
    parser.set_defaults(
        model=DEFAULT_MODEL,
        api_url=DEFAULT_BASE_URL,
        run_root=DEFAULT_RUN_ROOT,
        workers=1,
        asset_workers=3,
        retries=8,
        max_tokens=1024,
        video_frames=5,
        sample_max_width=512,
        reuse_valid_existing_captions=True,
    )
    parser.add_argument("--route-concurrency", type=int, default=3)
    parser.add_argument(
        "--route-concurrency-override",
        action="append",
        default=[],
        metavar="MODEL=COUNT",
        help="Per-model concurrency override; may be specified more than once",
    )
    parser.add_argument(
        "--max-tokens-override",
        action="append",
        default=[],
        metavar="MODEL=COUNT",
        help="Per-model output-token limit; may be specified more than once",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="ModelProxy routes balanced by live EWMA latency and in-flight load",
    )
    parser.add_argument(
        "--model-endpoint",
        action="append",
        default=[],
        metavar="MODEL=URL",
        help="Per-model OpenAI-compatible endpoint; may be specified more than once",
    )
    parser.add_argument(
        "--model-served-model",
        action="append",
        default=[],
        metavar="ROUTE=MODEL",
        help="Map a route alias to the model name accepted by its endpoint",
    )
    parser.add_argument(
        "--model-api-key-file",
        action="append",
        default=[],
        metavar="ROUTE=PATH",
        help="Read a Bearer token for one route from a mode-0600 file",
    )
    parser.add_argument("--attempt-usage-log", type=Path)
    parser.add_argument(
        "--require-assets",
        action="store_true",
        help="Fail discovery instead of accepting an empty asset-caption result",
    )
    return parser


def parse_model_endpoints(values: Sequence[str]) -> dict[str, str]:
    endpoints: dict[str, str] = {}
    for value in values:
        model, separator, endpoint = value.partition("=")
        if not separator or not model.strip() or not endpoint.strip():
            raise ValueError(f"invalid model endpoint {value!r}; expected MODEL=URL")
        endpoints[model.strip()] = endpoint.strip().rstrip("/")
    return endpoints


def parse_route_served_models(values: Sequence[str]) -> dict[str, str]:
    served_models: dict[str, str] = {}
    for value in values:
        route, separator, model = value.partition("=")
        if not separator or not route.strip() or not model.strip():
            raise ValueError(f"invalid served model {value!r}; expected ROUTE=MODEL")
        served_models[route.strip()] = model.strip()
    return served_models


def parse_route_api_key_files(values: Sequence[str]) -> dict[str, str]:
    api_keys: dict[str, str] = {}
    for value in values:
        route, separator, path_text = value.partition("=")
        if not separator or not route.strip() or not path_text.strip():
            raise ValueError(
                f"invalid API-key file mapping {value!r}; expected ROUTE=PATH"
            )
        path = Path(path_text.strip()).expanduser()
        try:
            api_key = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ValueError(f"cannot read API-key file for {route.strip()}: {path}") from exc
        if not api_key:
            raise ValueError(f"API-key file is empty for {route.strip()}: {path}")
        api_keys[route.strip()] = api_key
    return api_keys


def parse_route_concurrency_overrides(values: Sequence[str]) -> dict[str, int]:
    overrides: dict[str, int] = {}
    for value in values:
        model, separator, count = value.partition("=")
        try:
            parsed = int(count)
        except ValueError as exc:
            raise ValueError(
                f"invalid route concurrency {value!r}; expected MODEL=COUNT"
            ) from exc
        if not separator or not model.strip() or parsed < 1:
            raise ValueError(
                f"invalid route concurrency {value!r}; expected MODEL=COUNT"
            )
        overrides[model.strip()] = parsed
    return overrides


def parse_route_max_token_overrides(values: Sequence[str]) -> dict[str, int]:
    overrides: dict[str, int] = {}
    for value in values:
        model, separator, count = value.partition("=")
        try:
            parsed = int(count)
        except ValueError as exc:
            raise ValueError(
                f"invalid max-token override {value!r}; expected MODEL=COUNT"
            ) from exc
        if not separator or not model.strip() or parsed < 1:
            raise ValueError(
                f"invalid max-token override {value!r}; expected MODEL=COUNT"
            )
        overrides[model.strip()] = parsed
    return overrides


def validate_args(args: argparse.Namespace, argv: Sequence[str] | None) -> None:
    if args.workers < 1 or args.asset_workers < 1:
        raise SystemExit("--workers and --asset-workers must be at least 1")
    if args.asset_workers > args.route_concurrency:
        raise SystemExit("--asset-workers cannot exceed --route-concurrency")
    if args.video_frames < 1 or args.sample_max_width < 32 or args.max_tokens < 1:
        raise SystemExit("invalid media sampling or output-token configuration")
    if args.route_concurrency < 1 or args.min_request_interval < 0:
        raise SystemExit("invalid route concurrency or request interval")
    try:
        parse_model_endpoints(args.model_endpoint)
        parse_route_served_models(args.model_served_model)
        parse_route_api_key_files(args.model_api_key_file)
        parse_route_concurrency_overrides(args.route_concurrency_override)
        parse_route_max_token_overrides(args.max_tokens_override)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not args.case_ids and not args.manifest and "--split" not in (
        argv or sys.argv[1:]
    ):
        raise SystemExit(
            "Refusing to caption every case implicitly. Specify --case-ids, "
            "--manifest, or an explicit --split."
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_args(args, argv)
    ensure_local_no_proxy()
    args.run_root.mkdir(parents=True, exist_ok=True)
    client = Qwen36CaptionClient(
        model=args.model,
        models=args.models,
        base_url=args.api_url,
        route_base_urls=parse_model_endpoints(args.model_endpoint),
        route_served_models=parse_route_served_models(args.model_served_model),
        route_api_keys=parse_route_api_key_files(args.model_api_key_file),
        timeout=args.request_timeout,
        retries=args.retries,
        max_tokens=args.max_tokens,
        route_max_token_overrides=parse_route_max_token_overrides(
            args.max_tokens_override
        ),
        request_start_interval=args.min_request_interval,
        route_concurrency=args.route_concurrency,
        route_concurrency_overrides=parse_route_concurrency_overrides(
            args.route_concurrency_override
        ),
        attempt_usage_log=args.attempt_usage_log,
    )
    case_ids = shared.selected_case_ids(args)
    failures = 0
    if args.workers == 1:
        for case_id in case_ids:
            try:
                result = reusable_complete_status(case_id, args)
                if result is None:
                    result = shared.process_case(case_id, args=args, client=client)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                result = {"case_id": case_id, "status": "failed", "error": str(exc)}
            print(json.dumps(result, ensure_ascii=False), flush=True)
            release_process_memory()
        return 1 if failures else 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                lambda selected: reusable_complete_status(selected, args)
                or shared.process_case(selected, args=args, client=client),
                case_id,
            ): case_id
            for case_id in case_ids
        }
        for future in as_completed(futures):
            case_id = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                failures += 1
                result = {"case_id": case_id, "status": "failed", "error": str(exc)}
            print(json.dumps(result, ensure_ascii=False), flush=True)
            release_process_memory()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

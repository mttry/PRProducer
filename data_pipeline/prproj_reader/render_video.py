#!/usr/bin/env python3
"""Render a rebuilt Premiere project from an existing tool_calls.json plan."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


DEFAULT_AFTER_EFFECTS_APP = "/Applications/Adobe After Effects 2026/Adobe After Effects 2026.app"
DEFAULT_PREMIERE_APP = "/Applications/Adobe Premiere Pro 2026/Adobe Premiere Pro 2026.app"
DEFAULT_UDT_APP_NAME = "Adobe UXP Developer Tools"
DEFAULT_TIMEOUT_SECONDS = 7200
DEFAULT_AE_TIMEOUT_SECONDS = 900
DEFAULT_UDT_TIMEOUT_SECONDS = 60
DEFAULT_UDT_LOAD_ATTEMPTS = 5
DEFAULT_UDT_RETRY_DELAY_SECONDS = 5.0
DEFAULT_POLL_SECONDS = 2.0
DEFAULT_STABLE_POLLS = 3
UXP_AUTOMATION_STATUS_MARKER = "__AUTOMATION_STATUS__ "
DEFAULT_PRESET_CANDIDATES = (
    "/Applications/Adobe Media Encoder 2026/Adobe Media Encoder 2026.app/"
    "Contents/MediaIO/systempresets/4E49434B_48323634/00 - Match Source - High bitrate.epr",
    "/Applications/Adobe Media Encoder 2026/Adobe Media Encoder 2026.app/"
    "Contents/MediaIO/systempresets/4E49434B_48323634/YouTube 1080p HD.epr",
)
PRIMARY_SEQUENCE_HINT = re.compile(r"(main|master|final|comp|output|render|主|成片|输出)", re.I)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Take an existing tool_calls.json plan, append a render step, generate AE JSX "
            "and a Premiere UXP plugin, execute them, and wait for the rendered video."
        )
    )
    parser.add_argument("input", help="Path to an existing tool_calls.json file.")
    parser.add_argument(
        "-o",
        "--output-dir",
        help=(
            "Automation output directory. Defaults to <input stem>.render-run next to the input."
        ),
    )
    parser.add_argument(
        "--output-video",
        help="Optional rendered video path. Defaults to <output dir>/<input stem>.render.mp4.",
    )
    parser.add_argument(
        "--preset-file",
        help=(
            "Optional Adobe Media Encoder .epr preset. "
            "If omitted, a local built-in H.264 preset is used when available."
        ),
    )
    parser.add_argument(
        "--sequence-alias",
        help="Optional explicit sequence alias to render.",
    )
    parser.add_argument(
        "--sequence-name",
        help="Optional explicit sequence name to render.",
    )
    parser.add_argument(
        "--plugin-id",
        help="Optional UXP plugin id override for the generated automation plugin.",
    )
    parser.add_argument(
        "--plugin-name",
        help="Optional UXP plugin name override for the generated automation plugin.",
    )
    parser.add_argument(
        "--entrypoint-label",
        help="Optional UXP panel label override for the generated automation plugin.",
    )
    parser.add_argument(
        "--min-version",
        default="25.6.0",
        help="Premiere Pro minimum version for the generated plugin manifest.",
    )
    parser.add_argument(
        "--after-effects-app",
        default=DEFAULT_AFTER_EFFECTS_APP,
        help=f"Path to the After Effects app bundle. Defaults to {DEFAULT_AFTER_EFFECTS_APP}.",
    )
    parser.add_argument(
        "--premiere-app",
        default=DEFAULT_PREMIERE_APP,
        help=f"Path to the Premiere Pro app bundle. Defaults to {DEFAULT_PREMIERE_APP}.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Overall wait timeout in seconds. Defaults to {DEFAULT_TIMEOUT_SECONDS}.",
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=DEFAULT_POLL_SECONDS,
        help=f"Polling interval in seconds. Defaults to {DEFAULT_POLL_SECONDS}.",
    )
    parser.add_argument(
        "--stable-polls",
        type=int,
        default=DEFAULT_STABLE_POLLS,
        help=(
            "How many unchanged size polls are required before the rendered file is treated as stable. "
            f"Defaults to {DEFAULT_STABLE_POLLS}."
        ),
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation for generated files. Defaults to 2.",
    )
    parser.add_argument(
        "--ae-timeout-seconds",
        type=int,
        default=DEFAULT_AE_TIMEOUT_SECONDS,
        help=f"Timeout for the AE JSX runner. Defaults to {DEFAULT_AE_TIMEOUT_SECONDS}.",
    )
    parser.add_argument(
        "--udt-app-name",
        default=DEFAULT_UDT_APP_NAME,
        help=f"Adobe UXP Developer Tools application name. Defaults to {DEFAULT_UDT_APP_NAME!r}.",
    )
    parser.add_argument(
        "--udt-service-port",
        type=int,
        help="Optional UXP Developer Tools websocket service port.",
    )
    parser.add_argument(
        "--udt-timeout-seconds",
        type=int,
        default=DEFAULT_UDT_TIMEOUT_SECONDS,
        help=f"Timeout for UDT connection and panel opening. Defaults to {DEFAULT_UDT_TIMEOUT_SECONDS}.",
    )
    parser.add_argument(
        "--host-version-prefix",
        help="Optional UDT host version prefix, for example 26.",
    )
    parser.add_argument(
        "--skip-ae",
        action="store_true",
        help="Skip executing the generated AE JSX.",
    )
    parser.add_argument(
        "--skip-ae-if-assets-exist",
        action="store_true",
        help=(
            "Check expected MOGRT assets before running AE. If every expected "
            "asset already exists and is non-empty, skip AE execution."
        ),
    )
    parser.add_argument(
        "--skip-premiere",
        action="store_true",
        help="Skip loading the generated plugin into Premiere and waiting for the render.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output directory if it already exists.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Generate the augmented plan, JSX, and plugin, but do not execute Adobe apps.",
    )
    return parser.parse_args()


def sanitize_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "render"


def sanitize_plugin_id(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9.]+", ".", value).strip(".")
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    return cleaned or "org.prproducer.premiere.render.generated"


def load_document(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict) or not isinstance(document.get("toolCalls"), list):
        raise ValueError("Input file must be a tool_calls.json object containing toolCalls.")
    return document


def expected_ae_asset_paths(document: dict[str, Any]) -> list[Path]:
    seen: set[str] = set()
    paths: list[Path] = []
    for call in document.get("toolCalls") or []:
        if call.get("tool") != "create_graphic_clip":
            continue
        args = call.get("args") or {}
        mogrt_path = str(args.get("mogrtPath") or "").strip()
        if not mogrt_path:
            continue
        path = Path(mogrt_path).expanduser().resolve()
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        paths.append(path)
    return paths


def missing_ae_asset_paths(document: dict[str, Any]) -> list[Path]:
    missing: list[Path] = []
    for path in expected_ae_asset_paths(document):
        try:
            if not path.is_file() or path.stat().st_size <= 0:
                missing.append(path)
        except OSError:
            missing.append(path)
    return missing


def should_execute_ae(args: argparse.Namespace, document: dict[str, Any]) -> bool:
    if args.skip_ae:
        print("[ae-assets] --skip-ae enabled; AE execution skipped.")
        return False
    if not args.skip_ae_if_assets_exist:
        return True

    expected = expected_ae_asset_paths(document)
    if not expected:
        print("[ae-assets] no expected MOGRT assets found; AE execution skipped.")
        return False

    missing = missing_ae_asset_paths(document)
    if not missing:
        print(f"[ae-assets] all {len(expected)} expected MOGRT assets exist; AE execution skipped.")
        return False

    preview = ", ".join(str(path) for path in missing[:5])
    suffix = "" if len(missing) <= 5 else f", ... +{len(missing) - 5} more"
    print(
        f"[ae-assets] {len(missing)} / {len(expected)} expected MOGRT assets missing; "
        f"executing AE. Missing: {preview}{suffix}"
    )
    return True


def ensure_output_dir(path: Path, overwrite: bool, *, preserve_existing: bool = False) -> None:
    if path.exists():
        if preserve_existing:
            path.mkdir(parents=True, exist_ok=True)
            return
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {path}. Use --overwrite to replace it."
            )
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Any, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")


def run_step(label: str, command: Sequence[str], cwd: Path) -> None:
    printable = " ".join(str(part) for part in command)
    print(f"[{label}] {printable}")
    subprocess.run(command, cwd=str(cwd), check=True)


def restart_app(app_name: str, *, settle_seconds: float = 2.0) -> None:
    subprocess.run(
        ["osascript", "-e", f'tell application "{app_name}" to quit'],
        check=False,
        capture_output=True,
        text=True,
    )
    time.sleep(max(0.0, settle_seconds))
    open_app(app_name)


def run_step_with_retryable_failures(
    label: str,
    command: Sequence[str],
    cwd: Path,
    *,
    attempts: int,
    retry_delay_seconds: float,
    retryable_markers: Sequence[str],
    restart_app_name: str | None = None,
) -> None:
    printable = " ".join(str(part) for part in command)
    for attempt in range(1, max(1, attempts) + 1):
        print(f"[{label}] {printable}")
        completed = subprocess.run(
            command,
            cwd=str(cwd),
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.stdout:
            print(completed.stdout, end="")
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr)
        if completed.returncode == 0:
            return

        combined_output = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
        is_retryable = any(marker in combined_output for marker in retryable_markers)
        if not is_retryable or attempt >= attempts:
            raise subprocess.CalledProcessError(
                completed.returncode,
                command,
                output=completed.stdout,
                stderr=completed.stderr,
            )

        print(
            f"[{label}] retryable failure on attempt {attempt}/{attempts}; retrying in "
            f"{retry_delay_seconds:.1f}s",
            file=sys.stderr,
        )
        if restart_app_name:
            restart_app(restart_app_name)
        time.sleep(max(0.0, retry_delay_seconds))


def detect_default_preset() -> Path | None:
    for candidate in DEFAULT_PRESET_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            return path
    return None


def safe_step_number(call: dict[str, Any], fallback_index: int) -> int:
    step = call.get("step")
    if isinstance(step, int):
        return step
    if isinstance(step, float) and step.is_integer():
        return int(step)
    return fallback_index + 1


def build_sequence_graph(document: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, set[str]]]:
    sequences: dict[str, dict[str, Any]] = {}
    graph: dict[str, set[str]] = {}

    for index, item in enumerate(document.get("sequenceBuildOrder") or []):
        if not isinstance(item, dict):
            continue
        alias = str(item.get("sequenceAlias") or "").strip()
        if not alias:
            continue
        sequences.setdefault(alias, {})
        sequences[alias].update(
            {
                "alias": alias,
                "name": str(item.get("name") or "").strip() or alias,
                "nodeId": str(item.get("nodeId") or "").strip() or None,
                "createdStep": index + 1,
            }
        )
        child_aliases: set[str] = set()
        for node_id in item.get("childSequenceNodeIds") or []:
            node_id_str = str(node_id or "").strip()
            if not node_id_str:
                continue
            for other in document.get("sequenceBuildOrder") or []:
                if str((other or {}).get("nodeId") or "").strip() == node_id_str:
                    other_alias = str((other or {}).get("sequenceAlias") or "").strip()
                    if other_alias:
                        child_aliases.add(other_alias)
        graph.setdefault(alias, set()).update(child_aliases)

    for index, call in enumerate(document.get("toolCalls") or []):
        if not isinstance(call, dict) or call.get("tool") != "create_sequence_asset":
            continue
        args = call.get("args") or {}
        alias = str(args.get("sequenceAlias") or "").strip()
        if not alias:
            continue
        sequences.setdefault(alias, {})
        sequences[alias].update(
            {
                "alias": alias,
                "name": str(args.get("name") or "").strip() or alias,
                "nodeId": sequences[alias].get("nodeId"),
                "createdStep": safe_step_number(call, index),
            }
        )
        graph.setdefault(alias, set())

    return sequences, graph


def estimate_sequence_stats(document: dict[str, Any]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}

    def ensure(alias: str) -> dict[str, float]:
        return stats.setdefault(alias, {"duration": 0.0, "clipCount": 0.0})

    for call in document.get("toolCalls") or []:
        if not isinstance(call, dict):
            continue
        tool = call.get("tool")
        args = call.get("args") or {}
        alias = str(args.get("sequenceAlias") or "").strip()
        if not alias:
            continue

        if tool == "create_clip_from_project_item":
            start = float(args.get("startTimeSeconds") or 0.0)
            source_in = float(args.get("sourceInSeconds") or 0.0)
            source_out = float(args.get("sourceOutSeconds") or source_in)
            duration = max(0.0, source_out - source_in)
            entry = ensure(alias)
            entry["duration"] = max(entry["duration"], start + duration)
            entry["clipCount"] += 1.0
        elif tool == "create_graphic_clip":
            start = float(args.get("startTimeSeconds") or 0.0)
            duration = float(args.get("durationSeconds") or 0.0)
            entry = ensure(alias)
            entry["duration"] = max(entry["duration"], start + max(0.0, duration))
            entry["clipCount"] += 1.0

    return stats


def compute_descendant_count(alias: str, graph: dict[str, set[str]], memo: dict[str, int]) -> int:
    if alias in memo:
        return memo[alias]
    descendants: set[str] = set()
    for child in graph.get(alias) or set():
        descendants.add(child)
        descendants.update(collect_descendants(child, graph))
    count = len(descendants)
    memo[alias] = count
    return count


def collect_descendants(alias: str, graph: dict[str, set[str]], visited: set[str] | None = None) -> set[str]:
    seen = set() if visited is None else set(visited)
    results: set[str] = set()
    for child in graph.get(alias) or set():
        if child in seen:
            continue
        seen.add(child)
        results.add(child)
        results.update(collect_descendants(child, graph, seen))
    return results


def select_export_sequence(
    document: dict[str, Any],
    *,
    override_alias: str | None = None,
    override_name: str | None = None,
) -> dict[str, Any]:
    sequences, graph = build_sequence_graph(document)
    if not sequences:
        raise ValueError("No sequence assets were found in the tool-call document.")

    if override_alias:
        alias = override_alias.strip()
        if alias not in sequences:
            raise ValueError(f"Requested sequence alias was not found: {alias}")
        return {
            "alias": alias,
            "name": sequences[alias].get("name") or alias,
            "reason": "explicit_alias",
        }

    normalized_name = override_name.strip().casefold() if override_name else None
    if normalized_name:
        matches = [
            seq
            for seq in sequences.values()
            if str(seq.get("name") or "").strip().casefold() == normalized_name
        ]
        if not matches:
            raise ValueError(f"Requested sequence name was not found: {override_name}")
        match = sorted(matches, key=lambda item: item.get("createdStep") or 0)[-1]
        return {
            "alias": match["alias"],
            "name": match.get("name") or match["alias"],
            "reason": "explicit_name",
        }

    stats = estimate_sequence_stats(document)
    referenced_children = {child for children in graph.values() for child in children}
    memo: dict[str, int] = {}
    candidates: list[tuple[tuple[float, float, float, float, float], dict[str, Any]]] = []

    for alias, sequence in sequences.items():
        entry = stats.get(alias) or {"duration": 0.0, "clipCount": 0.0}
        name = str(sequence.get("name") or alias).strip() or alias
        is_root = alias not in referenced_children
        hint_score = 1.0 if PRIMARY_SEQUENCE_HINT.search(name) else 0.0
        duration_score = float(entry.get("duration") or 0.0)
        descendant_score = float(compute_descendant_count(alias, graph, memo))
        clip_score = float(entry.get("clipCount") or 0.0)
        root_score = 1.0 if is_root else 0.0
        created_step = float(sequence.get("createdStep") or 0.0)
        ranking = (root_score, hint_score, duration_score, descendant_score, clip_score + created_step / 1000000.0)
        candidates.append(
            (
                ranking,
                {
                    "alias": alias,
                    "name": name,
                    "reason": "heuristic_root_duration",
                    "isRoot": is_root,
                    "durationSeconds": duration_score,
                    "descendantCount": int(descendant_score),
                    "clipCount": int(clip_score),
                },
            )
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def build_augmented_document(
    document: dict[str, Any],
    *,
    status_file_path: Path,
    tool_step_log_path: Path,
    tool_report_path: Path | None = None,
    video_output_path: Path,
    selected_sequence: dict[str, Any],
    preset_file: Path | None,
) -> dict[str, Any]:
    augmented = copy.deepcopy(document)
    original_calls = [
        call
        for call in augmented.get("toolCalls") or []
        if isinstance(call, dict) and call.get("tool") != "export_sequence_video"
    ]

    max_step = 0
    for index, call in enumerate(original_calls):
        max_step = max(max_step, safe_step_number(call, index))

    tool_calls = list(original_calls)
    if not tool_calls or tool_calls[-1].get("tool") != "save_project":
        max_step += 1
        tool_calls.append({"step": max_step, "tool": "save_project", "args": {}})

    max_step += 1
    tool_calls.append(
        {
            "step": max_step,
            "tool": "activate_sequence",
            "args": {
                "sequenceAlias": selected_sequence["alias"],
            },
        }
    )

    export_args: dict[str, Any] = {
        "sequenceAlias": selected_sequence["alias"],
        "outputFile": str(video_output_path),
        "exportFull": True,
    }
    if preset_file:
        export_args["presetFile"] = str(preset_file)

    max_step += 1
    tool_calls.append(
        {
            "step": max_step,
            "tool": "export_sequence_video",
            "args": export_args,
        }
    )

    augmented["toolCalls"] = tool_calls
    augmented["automation"] = {
        "resetPremiereStateBeforeRun": True,
        "statusFilePath": str(status_file_path),
        "toolStepLogPath": str(tool_step_log_path),
        "toolReportPath": str(tool_report_path) if tool_report_path else None,
        "videoOutputPath": str(video_output_path),
        "selectedSequenceAlias": selected_sequence["alias"],
        "selectedSequenceName": selected_sequence.get("name"),
        "presetFile": str(preset_file) if preset_file else None,
    }
    return augmented


def load_plugin_panel_label(plugin_dir: Path) -> str:
    manifest_path = plugin_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entrypoints = manifest.get("entrypoints") or []
    if not entrypoints:
        raise ValueError(f"Generated plugin manifest has no entrypoints: {manifest_path}")
    label = ((entrypoints[0].get("label") or {}).get("default") or "").strip()
    if not label:
        raise ValueError(f"Generated plugin manifest entrypoint has no default label: {manifest_path}")
    return label


def run_ae_jsx(after_effects_app: Path, jsx_path: Path, timeout_seconds: int) -> None:
    if not after_effects_app.exists():
        raise FileNotFoundError(f"After Effects app not found: {after_effects_app}")
    if not jsx_path.exists():
        raise FileNotFoundError(f"AE JSX file not found: {jsx_path}")

    applescript = f"""
with timeout of 7200 seconds
  tell application "{after_effects_app.stem}"
    launch
    activate
    delay 2
    DoScriptFile POSIX file "{jsx_path}"
  end tell
end timeout
"""
    subprocess.run(
        ["osascript", "-"],
        input=applescript,
        text=True,
        check=True,
        timeout=max(30, timeout_seconds),
    )


def open_app(app_name: str) -> None:
    env = os.environ.copy()
    env.pop("ELECTRON_RUN_AS_NODE", None)
    subprocess.run(["open", "-a", app_name], check=True, env=env)


def parse_status_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def read_recent_text(path: Path, *, max_bytes: int = 2_000_000) -> str:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def latest_uxp_automation_status(status_file_path: Path) -> dict[str, Any] | None:
    log_dir = (
        Path.home()
        / "Library"
        / "Logs"
        / "Adobe"
        / "Adobe Premiere Pro 2026"
    )
    if not log_dir.is_dir():
        return None

    target_path = str(status_file_path)
    latest_payload: dict[str, Any] | None = None
    try:
        log_paths = sorted(
            log_dir.glob("UXPLogs_*.log"),
            key=lambda item: item.stat().st_mtime,
        )[-8:]
    except OSError:
        return None

    for log_path in log_paths:
        text = read_recent_text(log_path)
        if UXP_AUTOMATION_STATUS_MARKER not in text:
            continue
        for line in text.splitlines():
            marker_index = line.find(UXP_AUTOMATION_STATUS_MARKER)
            if marker_index < 0:
                continue
            raw_payload = line[marker_index + len(UXP_AUTOMATION_STATUS_MARKER) :].strip()
            try:
                payload = json.loads(raw_payload)
            except json.JSONDecodeError:
                continue
            automation = payload.get("automation") if isinstance(payload, dict) else None
            if not isinstance(automation, dict):
                continue
            if automation.get("statusFilePath") != target_path:
                continue
            latest_payload = payload

    return latest_payload


def parse_status_timestamp(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        timestamp = datetime.fromisoformat(text)
    except ValueError:
        return None
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.timestamp()


def status_payload_timestamp(status_payload: dict[str, Any]) -> float | None:
    for key in ("updatedAt", "failedAt", "startedAt"):
        parsed = parse_status_timestamp(status_payload.get(key))
        if parsed is not None:
            return parsed
    return None


def wait_for_render_completion(
    *,
    status_file_path: Path,
    video_output_path: Path,
    timeout_seconds: int,
    poll_seconds: float,
    stable_polls: int,
    min_status_timestamp: float | None = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    last_stage: str | None = None
    stable_count = 0
    last_size: int | None = None
    completed_status: dict[str, Any] | None = None

    while time.monotonic() < deadline:
        status_payload = parse_status_file(status_file_path)
        if not status_payload:
            status_payload = latest_uxp_automation_status(status_file_path)
        if status_payload:
            payload_timestamp = status_payload_timestamp(status_payload)
            if (
                min_status_timestamp is not None
                and payload_timestamp is not None
                and payload_timestamp + 1e-6 < min_status_timestamp
            ):
                status_payload = None
        if status_payload:
            stage = str(status_payload.get("stage") or "").strip() or None
            if stage and stage != last_stage:
                print(f"[wait] automation stage -> {stage}")
                last_stage = stage
            if stage == "failed":
                error = status_payload.get("error") or {}
                message = error.get("message") if isinstance(error, dict) else str(error)
                raise RuntimeError(f"Premiere automation failed: {message}")
            if stage == "completed":
                completed_status = status_payload

        if video_output_path.exists():
            current_size = video_output_path.stat().st_size
            if current_size > 0 and current_size == last_size:
                stable_count += 1
            else:
                stable_count = 0
            last_size = current_size

            if stable_count >= stable_polls:
                if completed_status:
                    return completed_status
                return {
                    "stage": "completed_without_status",
                    "videoOutputPath": str(video_output_path),
                    "updatedAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }

        time.sleep(poll_seconds)

    raise TimeoutError(
        f"Timed out waiting for rendered video after {timeout_seconds} seconds. "
        f"Last status file: {status_file_path}"
    )


def build_pipeline_manifest(
    *,
    input_tool_calls: Path,
    output_dir: Path,
    augmented_tool_calls: Path,
    ae_jsx_path: Path,
    plugin_dir: Path,
    status_file_path: Path,
    tool_step_log_path: Path,
    video_output_path: Path,
    selected_sequence: dict[str, Any],
    preset_file: Path | None,
) -> dict[str, Any]:
    return {
        "inputToolCalls": str(input_tool_calls),
        "outputDirectory": str(output_dir),
        "augmentedToolCalls": str(augmented_tool_calls),
        "aeJsx": str(ae_jsx_path),
        "uxpPluginDirectory": str(plugin_dir),
        "statusFile": str(status_file_path),
        "toolStepLog": str(tool_step_log_path),
        "videoOutput": str(video_output_path),
        "selectedSequence": selected_sequence,
        "presetFile": str(preset_file) if preset_file else None,
    }


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input tool_calls.json not found: {input_path}")

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else input_path.with_suffix("").with_name(f"{input_path.stem}.render-run")
    )
    ensure_output_dir(
        output_dir,
        args.overwrite,
        preserve_existing=args.skip_ae_if_assets_exist,
    )

    document = load_document(input_path)
    selected_sequence = select_export_sequence(
        document,
        override_alias=args.sequence_alias,
        override_name=args.sequence_name,
    )
    print(
        "[sequence] "
        f"{selected_sequence['alias']} "
        f"({selected_sequence.get('name') or selected_sequence['alias']}) "
        f"via {selected_sequence.get('reason')}"
    )

    default_video_path = output_dir / f"{input_path.stem}.render.mp4"
    video_output_path = (
        Path(args.output_video).expanduser().resolve() if args.output_video else default_video_path
    )
    video_output_path.parent.mkdir(parents=True, exist_ok=True)

    preset_file = Path(args.preset_file).expanduser().resolve() if args.preset_file else detect_default_preset()
    if preset_file and not preset_file.is_file():
        raise FileNotFoundError(f"Export preset not found: {preset_file}")

    status_file_path = output_dir / "render.status.json"
    tool_step_log_path = output_dir / "uxp_tool_steps.jsonl"
    augmented_tool_calls_path = output_dir / f"{input_path.stem}.render.tool_calls.json"
    ae_jsx_path = output_dir / f"{input_path.stem}.ae-build.jsx"
    plugin_dir = output_dir / "uxp-plugin"

    augmented_document = build_augmented_document(
        document,
        status_file_path=status_file_path,
        tool_step_log_path=tool_step_log_path,
        video_output_path=video_output_path,
        selected_sequence=selected_sequence,
        preset_file=preset_file,
    )
    write_json(augmented_tool_calls_path, augmented_document, indent=args.indent)

    python_executable = sys.executable or "python3"
    tool_calls_to_ae_cmd = [
        python_executable,
        str(script_dir / "tool_calls_to_ae_jsx.py"),
        str(augmented_tool_calls_path),
        "--output",
        str(ae_jsx_path),
        "--indent",
        str(args.indent),
    ]

    project_name = str((document.get("project") or {}).get("name") or input_path.stem).strip()
    plugin_name = args.plugin_name or f"{Path(project_name).stem} Render Runner"
    plugin_id = sanitize_plugin_id(
        args.plugin_id or f"org.prproducer.premiere.render.{sanitize_slug(output_dir.name)}"
    )
    entrypoint_label = args.entrypoint_label or plugin_name
    tool_calls_to_uxp_cmd = [
        python_executable,
        str(script_dir / "tool_calls_to_uxp_plugin.py"),
        str(augmented_tool_calls_path),
        "--output-dir",
        str(plugin_dir),
        "--overwrite",
        "--plugin-id",
        plugin_id,
        "--plugin-name",
        plugin_name,
        "--entrypoint-label",
        entrypoint_label,
        "--min-version",
        args.min_version,
        "--indent",
        str(args.indent),
    ]

    run_step("1/2 tool_calls_to_ae_jsx", tool_calls_to_ae_cmd, script_dir)
    run_step("2/2 tool_calls_to_uxp_plugin", tool_calls_to_uxp_cmd, script_dir)

    panel_label = load_plugin_panel_label(plugin_dir)

    manifest_path = output_dir / "render_pipeline_manifest.json"
    write_json(
        manifest_path,
        build_pipeline_manifest(
            input_tool_calls=input_path,
            output_dir=output_dir,
            augmented_tool_calls=augmented_tool_calls_path,
            ae_jsx_path=ae_jsx_path,
            plugin_dir=plugin_dir,
            status_file_path=status_file_path,
            tool_step_log_path=tool_step_log_path,
            video_output_path=video_output_path,
            selected_sequence=selected_sequence,
            preset_file=preset_file,
        ),
        indent=args.indent,
    )

    print(f"[output] augmented tool calls -> {augmented_tool_calls_path}")
    print(f"[output] AE JSX -> {ae_jsx_path}")
    print(f"[output] UXP plugin -> {plugin_dir}")
    print(f"[output] target video -> {video_output_path}")
    print(f"[output] status file -> {status_file_path}")
    print(f"[output] UXP step log -> {tool_step_log_path}")
    if preset_file:
        print(f"[output] export preset -> {preset_file}")

    if args.prepare_only:
        print("[done] prepare-only mode enabled; Adobe apps were not executed.")
        return 0

    if status_file_path.exists():
        status_file_path.unlink()
    if tool_step_log_path.exists():
        tool_step_log_path.unlink()
    if video_output_path.exists():
        video_output_path.unlink()

    graphic_call_count = sum(
        1 for call in augmented_document.get("toolCalls") or [] if call.get("tool") == "create_graphic_clip"
    )
    after_effects_app = Path(args.after_effects_app).expanduser().resolve()
    premiere_app = Path(args.premiere_app).expanduser().resolve()

    if should_execute_ae(args, augmented_document) and graphic_call_count > 0:
        print(f"[execute] running AE JSX for {graphic_call_count} graphic clips")
        run_ae_jsx(after_effects_app, ae_jsx_path, args.ae_timeout_seconds)
    else:
        if graphic_call_count <= 0:
            print("[execute] no graphic clips detected; skipping AE JSX")

    if args.skip_premiere:
        print("[done] Premiere execution skipped by --skip-premiere.")
        return 0

    print(f"[execute] opening Premiere app -> {premiere_app.stem}")
    open_app(premiere_app.stem)

    load_plugin_cmd = [
        python_executable,
        str(script_dir / "udt_plugin_loader.py"),
        str(plugin_dir),
        "--open-devtools",
        "--devtools-app-name",
        args.udt_app_name,
        "--timeout-seconds",
        str(args.udt_timeout_seconds),
    ]
    if args.udt_service_port:
        load_plugin_cmd.extend(["--service-port", str(args.udt_service_port)])
    if args.host_version_prefix:
        load_plugin_cmd.extend(["--host-version-prefix", args.host_version_prefix])
    run_step_with_retryable_failures(
        "execute udt_plugin_loader",
        load_plugin_cmd,
        script_dir,
        attempts=DEFAULT_UDT_LOAD_ATTEMPTS,
        retry_delay_seconds=DEFAULT_UDT_RETRY_DELAY_SECONDS,
        retryable_markers=(
            "Timed out waiting for UDT websocket readiness.",
            "Unexpected websocket EOF.",
            "Timed out waiting for UDT service port",
            "Timed out waiting for connected host app",
            "readyState 2 (CLOSING)",
        ),
    )

    open_panel_cmd = [
        python_executable,
        str(script_dir / "open_premiere_uxp_panel.py"),
        panel_label,
        "--app-name",
        premiere_app.stem,
        "--timeout-seconds",
        str(args.udt_timeout_seconds),
        "--post-open-click-x",
        "825",
        "--post-open-click-y",
        "417",
    ]
    run_step_with_retryable_failures(
        "execute open_premiere_uxp_panel",
        open_panel_cmd,
        script_dir,
        attempts=5,
        retry_delay_seconds=5.0,
        retryable_markers=(
            "无效的索引",
            "Failed to find Premiere UXP panel menu item",
            "System Events",
        ),
    )

    wait_started_at = time.time()
    status_payload = wait_for_render_completion(
        status_file_path=status_file_path,
        video_output_path=video_output_path,
        timeout_seconds=args.timeout_seconds,
        poll_seconds=args.poll_seconds,
        stable_polls=max(1, args.stable_polls),
        min_status_timestamp=wait_started_at,
    )

    print("[done] render completed")
    print(f"[done] video -> {video_output_path}")
    print(f"[done] status -> {status_payload.get('stage')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

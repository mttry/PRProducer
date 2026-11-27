#!/usr/bin/env python3
"""Build reverse-order training artifacts by deleting and exporting many times inside one UXP run."""

from __future__ import annotations

import argparse
import copy
import gzip
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from subprocess import CalledProcessError
from typing import Any

from compose_reverse_renders_headless import materialize_render_outputs_from_manifest
from render_video import (
    latest_uxp_automation_status,
    load_plugin_panel_label,
    parse_status_file,
    read_recent_text,
    select_export_sequence,
    status_payload_timestamp,
)


DEFAULT_PREMIERE_APP_NAME = "Adobe Premiere Pro 2026"
DEFAULT_UDT_APP_NAME = "Adobe UXP Developer Tools"
DEFAULT_TIMEOUT_SECONDS = 7200
DEFAULT_PROJECT_OPEN_TIMEOUT_SECONDS = 180
DEFAULT_UDT_TIMEOUT_SECONDS = 10
DEFAULT_UDT_CONNECT_ATTEMPTS = 3
DEFAULT_UDT_CONNECT_RETRY_DELAY_SECONDS = 1.0
DEFAULT_PANEL_TIMEOUT_SECONDS = 10
DEFAULT_APP_OPEN_SETTLE_SECONDS = 1.0
DEFAULT_POLL_SECONDS = 0.33
DEFAULT_STABLE_POLLS = 3
DEFAULT_MAX_PIXELS = 768 * 28 * 28
DEFAULT_DIFFERENTIAL_PADDING_SECONDS = 0.0
DEFAULT_SAVE_PROJECT_EVERY_STEPS = 5
DEFAULT_SAVE_PROJECT_RESCUE_TIMEOUT_SECONDS = 20.0
DEFAULT_EXPORT_SEQUENCE_TIMEOUT_SECONDS = 180.0
DEFAULT_STEP_LOG_IDLE_TIMEOUT_SECONDS = 90.0
DEFAULT_PREMIERE_CRASH_GRACE_SECONDS = 5.0
DEFAULT_CRASH_REPORTER_PROCESS_NAME = "AdobeCrashReport"
DEFAULT_SAVE_PROJECT_RESCUE_CLICK_X = 897
DEFAULT_SAVE_PROJECT_RESCUE_CLICK_Y = 495
RANGE_EPSILON_SECONDS = 1e-3
FRAME_WINDOW_TOLERANCE_SECONDS = 0.05
MAX_DURATION_DRIFT_SECONDS = 0.25
LOCKED_TRACK_PATTERN = re.compile(r"^[ \t]*<IsLocked>\s*true\s*</IsLocked>\s*\r?\n?", re.MULTILINE)
PREVIEW_MEDIA_BLOCK_PATTERN = re.compile(r"<Media\b[^>]*>.*?</Media>", re.DOTALL)
MEDIA_PATH_TAG_PATTERN = re.compile(
    r"<(?P<tag>FilePath|ActualMediaFilePath|MediaFilePath|RelativePath)>"
    r"(?P<value>.*?)"
    r"</(?P=tag)>",
    re.DOTALL,
)
MEDIA_TITLE_TAG_PATTERN = re.compile(r"<Title>(?P<value>.*?)</Title>", re.DOTALL)
MEDIA_OBJECT_UID_PATTERN = re.compile(r'<Media\b[^>]*\bObjectUID="(?P<uid>[^"]+)"')
PREVIEW_RENDER_FILENAME_PATTERN = re.compile(r"^Rendered - [0-9a-fA-F-]{20,}\.(?:mpe?g|mp4|mov)$", re.IGNORECASE)
PREVIEW_PATH_MARKERS = (
    "adobe premiere pro preview files/",
    "adobe premiere pro video previews/",
    "adobe premiere pro audio previews/",
    "/preview files/",
    ".prv/",
)


class ComplexCaseSkipped(RuntimeError):
    """Raised when a single export step is too slow for the simple-case pipeline."""

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        timeout_seconds: float,
        watchdog_event_path: Path,
        latest_step: dict[str, Any] | None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.timeout_seconds = timeout_seconds
        self.watchdog_event_path = watchdog_event_path
        self.latest_step = latest_step


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export a Premiere project to tool calls / steps, then execute reverse deletion "
            "and repeated exports inside one UXP run on one working project."
        )
    )
    parser.add_argument("input", help="Path to the source .prproj file.")
    parser.add_argument("-o", "--output-dir", help="Output directory.")
    parser.add_argument("--case-log-dir", help="Optional external per-case log directory for UXP status/step/report files.")
    parser.add_argument("--sequence-alias", help="Optional explicit export sequence alias.")
    parser.add_argument("--sequence-name", help="Optional explicit export sequence name.")
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--default-width", type=int, default=1920)
    parser.add_argument("--default-height", type=int, default=1080)
    parser.add_argument("--premiere-app-name", default=DEFAULT_PREMIERE_APP_NAME)
    parser.add_argument("--udt-app-name", default=DEFAULT_UDT_APP_NAME)
    parser.add_argument("--udt-service-port", type=int)
    parser.add_argument("--host-version-prefix")
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--project-open-timeout-seconds", type=int, default=DEFAULT_PROJECT_OPEN_TIMEOUT_SECONDS)
    parser.add_argument(
        "--export-sequence-timeout-seconds",
        type=float,
        default=DEFAULT_EXPORT_SEQUENCE_TIMEOUT_SECONDS,
        help=(
            "Maximum wall-clock seconds for one export_sequence_video step. "
            "Defaults to 180; exceeding it marks the case as complex and skips it."
        ),
    )
    parser.add_argument("--udt-timeout-seconds", type=int, default=DEFAULT_UDT_TIMEOUT_SECONDS)
    parser.add_argument("--udt-connect-attempts", type=int, default=DEFAULT_UDT_CONNECT_ATTEMPTS)
    parser.add_argument("--udt-connect-retry-delay-seconds", type=float, default=DEFAULT_UDT_CONNECT_RETRY_DELAY_SECONDS)
    parser.add_argument("--panel-timeout-seconds", type=int, default=DEFAULT_PANEL_TIMEOUT_SECONDS)
    parser.add_argument("--app-open-settle-seconds", type=float, default=DEFAULT_APP_OPEN_SETTLE_SECONDS)
    parser.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS)
    parser.add_argument("--stable-polls", type=int, default=DEFAULT_STABLE_POLLS)
    parser.add_argument("--render-ready-wait-seconds", type=float, default=0.05)
    parser.add_argument(
        "--post-export-settle-seconds",
        type=float,
        default=1.0,
        help="Seconds to wait after each Premiere export before the next timeline mutation. Defaults to 1.0.",
    )
    parser.add_argument(
        "--differential-padding-seconds",
        type=float,
        default=DEFAULT_DIFFERENTIAL_PADDING_SECONDS,
        help="Optional padding applied around each locally re-rendered time range. Defaults to 0.",
    )
    parser.add_argument("--indent", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--music-root",
        help="Directory containing external music assets to insert after the first project parse.",
    )
    parser.add_argument(
        "--music-file",
        help="Explicit music file to insert. Defaults to the first mp3/wav/m4a under --music-root.",
    )
    parser.add_argument(
        "--music-sequence-name",
        help="Explicit sequence name to receive music. Defaults to the selected empty final/render sequence.",
    )
    parser.add_argument(
        "--music-sequence-alias",
        help="Explicit sequence alias to receive music.",
    )
    parser.add_argument(
        "--skip-music-insertion",
        action="store_true",
        help="Disable the post-conversion music insertion step.",
    )
    parser.add_argument(
        "--force-music-insertion",
        action="store_true",
        help="Insert music even if the selected target sequence already has audio clips.",
    )
    parser.add_argument(
        "--manual-asset-bank-root",
        help="Stock asset bank root used to fill empty final-subtree visual sequences.",
    )
    parser.add_argument(
        "--manual-asset-manifest",
        help="Explicit stock asset manifest JSONL. Defaults to <manual-asset-bank-root>/asset_bank_manifest.jsonl.",
    )
    parser.add_argument(
        "--manual-asset-max-slots",
        type=int,
        default=64,
        help="Maximum empty visual sequences to fill in one project. Defaults to 64.",
    )
    parser.add_argument(
        "--motionarray-case-id",
        default="",
        help="Motion Array case id used for deterministic manual asset selection.",
    )
    parser.add_argument("--motionarray-item-tags", default="", help="Motion Array metadata tags for theme selection.")
    parser.add_argument("--motionarray-item-details", default="", help="Motion Array metadata details for theme selection.")
    parser.add_argument("--motionarray-item-url", default="", help="Motion Array source URL for theme selection.")
    parser.add_argument(
        "--skip-manual-asset-insertion",
        action="store_true",
        help="Disable the post-conversion stock visual insertion step.",
    )
    parser.add_argument(
        "--patch-media-paths",
        action="store_true",
        help="Copy the source project and patch media paths before conversion. Disabled by default.",
    )
    parser.add_argument(
        "--restart-premiere",
        action="store_true",
        help=(
            "Quit and relaunch Premiere before preparing the project. Disabled by default; "
            "the default is to keep the converted project active."
        ),
    )
    parser.add_argument(
        "--close-premiere-projects-before-run",
        action="store_true",
        help=(
            "Close all open Premiere projects at the start of the UXP run, then reopen "
            "the prepared project. Disabled by default because reopening can retrigger startup modals."
        ),
    )
    parser.add_argument(
        "--restart-udt",
        action="store_true",
        help="Quit Adobe UXP Developer Tools before loading. Disabled by default.",
    )
    parser.add_argument(
        "--no-unload-udt-plugins",
        action="store_true",
        help="Do not best-effort unload previously loaded UDT plugins before loading this run.",
    )
    parser.add_argument(
        "--enable-differential-render",
        action="store_true",
        help="Enable differential render plus ffmpeg stitching.",
    )
    parser.add_argument("--disable-differential-render", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--defer-compose-to-headless",
        action="store_true",
        help=(
            "After differential render exports raw clips, skip local ffmpeg stitching and instead "
            "write a headless Linux compose manifest/script for later server-side assembly."
        ),
    )
    parser.add_argument(
        "--compose-locally",
        action="store_true",
        help="Override the default headless compose mode and stitch final reverse videos on this machine.",
    )
    parser.add_argument("--no-close-premiere-projects-before-run", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-restart-premiere", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-restart-udt", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def ensure_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {path}. Use --overwrite to replace it.")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _tail_output(text: str | None, *, max_lines: int = 20) -> str:
    if not text:
        return ""
    lines = [line for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return ""
    return "\n".join(lines[-max_lines:])


def _process_lines_by_exact_name(process_name: str) -> list[str]:
    completed = subprocess.run(
        ["pgrep", "-x", process_name],
        text=True,
        capture_output=True,
        check=False,
    )
    pids = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if not pids:
        return []
    details = subprocess.run(
        ["ps", "-o", "pid,ppid,stat,lstart,command", "-p", ",".join(pids)],
        text=True,
        capture_output=True,
        check=False,
    )
    return [line for line in details.stdout.splitlines() if line.strip()]


def premiere_crash_reporter_is_visible() -> bool:
    return bool(_process_lines_by_exact_name(DEFAULT_CRASH_REPORTER_PROCESS_NAME))


def _adobe_crash_reporter_ui_snapshot() -> str:
    script = r'''
try
  tell application "System Events"
    if exists process "AdobeCrashReport" then
      tell process "AdobeCrashReport"
        set frontmost to true
        delay 0.1
        set outputLines to {"process: AdobeCrashReport", "window_count: " & ((count of windows) as text)}
        repeat with i from 1 to count of windows
          set w to window i
          set end of outputLines to "window[" & i & "] name: " & (name of w as text)
          try
            repeat with t in value of every static text of w
              set end of outputLines to "static_text: " & (t as text)
            end repeat
          end try
          try
            repeat with b in name of every button of w
              set end of outputLines to "button: " & (b as text)
            end repeat
          end try
        end repeat
        set AppleScript's text item delimiters to linefeed
        return outputLines as text
      end tell
    else
      return "process_not_found: AdobeCrashReport"
    end if
  end tell
on error errMsg number errNum
  return "ERROR " & errNum & ": " & errMsg
end try
'''
    completed = subprocess.run(
        ["osascript", "-e", script],
        text=True,
        capture_output=True,
        check=False,
        timeout=5,
    )
    text = (completed.stdout or completed.stderr or "").strip()
    return text or f"osascript_returncode={completed.returncode}"


def record_premiere_crash_report_window(
    *,
    case_log_dir: Path,
    premiere_app_name: str,
    label: str,
) -> Path:
    case_log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    safe_timestamp = timestamp.replace(":", "").replace("+", "Z")
    crash_process_lines = _process_lines_by_exact_name(DEFAULT_CRASH_REPORTER_PROCESS_NAME)
    premiere_processes = subprocess.run(
        ["pgrep", "-fl", premiere_app_name],
        text=True,
        capture_output=True,
        check=False,
    )
    payload = {
        "detectedAt": timestamp,
        "label": label,
        "signal": DEFAULT_CRASH_REPORTER_PROCESS_NAME,
        "action": "close_crash_report_window_and_premiere_then_fail_case",
        "premiereAppName": premiere_app_name,
        "crashReporterProcesses": crash_process_lines,
        "premiereProcesses": [
            line for line in premiere_processes.stdout.splitlines() if line.strip()
        ],
        "uiSnapshot": _adobe_crash_reporter_ui_snapshot(),
    }
    latest_path = case_log_dir / "premiere_crash_report.latest.json"
    timestamped_path = case_log_dir / f"premiere_crash_report.{safe_timestamp}.json"
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    latest_path.write_text(text, encoding="utf-8")
    timestamped_path.write_text(text, encoding="utf-8")
    return latest_path


def close_premiere_after_crash(premiere_app_name: str) -> None:
    subprocess.run(
        ["osascript", "-e", 'tell application "AdobeCrashReport" to quit'],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["pkill", "-x", DEFAULT_CRASH_REPORTER_PROCESS_NAME],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    quit_app(premiere_app_name)


def fail_if_premiere_crash_report_window_visible(
    *,
    premiere_app_name: str,
    case_log_dir: Path,
    label: str,
) -> None:
    if not premiere_crash_reporter_is_visible():
        return
    record_path = record_premiere_crash_report_window(
        case_log_dir=case_log_dir,
        premiere_app_name=premiere_app_name,
        label=label,
    )
    close_premiere_after_crash(premiere_app_name)
    raise RuntimeError(
        f"Premiere crash report window detected during {label}; "
        f"closed AdobeCrashReport and {premiere_app_name}. Recorded at: {record_path}"
    )


def run_command_capture(
    label: str,
    command: list[str],
    cwd: Path,
    *,
    premiere_app_name: str | None = None,
    case_log_dir: Path | None = None,
    timeout_seconds: float | None = None,
) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryFile("w+", encoding="utf-8") as stdout_file, tempfile.TemporaryFile(
        "w+", encoding="utf-8"
    ) as stderr_file:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            stdout=stdout_file,
            stderr=stderr_file,
            text=True,
        )
        started_at = time.monotonic()
        timed_out = False
        try:
            while process.poll() is None:
                if timeout_seconds is not None and time.monotonic() - started_at >= timeout_seconds:
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=2)
                    timed_out = True
                    break
                if premiere_app_name and case_log_dir:
                    try:
                        fail_if_premiere_crash_report_window_visible(
                            premiere_app_name=premiere_app_name,
                            case_log_dir=case_log_dir,
                            label=label,
                        )
                    except RuntimeError:
                        process.terminate()
                        try:
                            process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=2)
                        raise
                time.sleep(0.5)
        finally:
            stdout_file.seek(0)
            stderr_file.seek(0)

        stdout = stdout_file.read()
        stderr = stderr_file.read()
        if timed_out:
            raise subprocess.TimeoutExpired(
                command,
                timeout_seconds,
                output=stdout,
                stderr=stderr,
            )
        return subprocess.CompletedProcess(
            command,
            process.returncode,
            stdout,
            stderr,
        )


def write_command_log(
    log_path: Path,
    *,
    label: str,
    cwd: Path,
    completed: subprocess.CompletedProcess[str],
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        f"label: {label}\n"
        f"cwd: {cwd}\n"
        f"command: {' '.join(str(part) for part in completed.args)}\n"
        f"returncode: {completed.returncode}\n\n"
        "=== STDOUT ===\n"
        f"{completed.stdout or ''}\n\n"
        "=== STDERR ===\n"
        f"{completed.stderr or ''}\n"
    )
    log_path.write_text(text, encoding="utf-8")


def write_command_log_from_error(
    log_path: Path,
    *,
    label: str,
    cwd: Path,
    command: list[str],
    error: subprocess.CalledProcessError,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        f"label: {label}\n"
        f"cwd: {cwd}\n"
        f"command: {' '.join(str(part) for part in command)}\n"
        f"returncode: {error.returncode}\n\n"
        "=== STDOUT ===\n"
        f"{error.output or ''}\n\n"
        "=== STDERR ===\n"
        f"{error.stderr or ''}\n"
    )
    log_path.write_text(text, encoding="utf-8")


def run_step(
    label: str,
    command: list[str],
    cwd: Path,
    *,
    premiere_app_name: str | None = None,
    case_log_dir: Path | None = None,
    command_log_path: Path | None = None,
    timeout_seconds: float | None = None,
) -> None:
    print(f"[{label}]")
    completed = run_command_capture(
        label,
        command,
        cwd,
        premiere_app_name=premiere_app_name,
        case_log_dir=case_log_dir,
        timeout_seconds=timeout_seconds,
    )
    if command_log_path is not None:
        write_command_log(command_log_path, label=label, cwd=cwd, completed=completed)
    if completed.returncode == 0:
        return
    stderr_tail = _tail_output(completed.stderr)
    stdout_tail = _tail_output(completed.stdout)
    if stderr_tail:
        print(f"[error] {label} stderr:\n{stderr_tail}", file=sys.stderr)
    elif stdout_tail:
        print(f"[error] {label} stdout:\n{stdout_tail}", file=sys.stderr)
    raise subprocess.CalledProcessError(
        completed.returncode,
        command,
        output=completed.stdout,
        stderr=completed.stderr,
    )


def run_step_allow_failure(
    label: str,
    command: list[str],
    cwd: Path,
    *,
    premiere_app_name: str | None = None,
    case_log_dir: Path | None = None,
    command_log_path: Path | None = None,
) -> bool:
    print(f"[{label}]")
    try:
        completed = run_command_capture(
            label,
            command,
            cwd,
            premiere_app_name=premiere_app_name,
            case_log_dir=case_log_dir,
        )
        if command_log_path is not None:
            write_command_log(command_log_path, label=label, cwd=cwd, completed=completed)
        if completed.returncode != 0:
            stderr_tail = _tail_output(completed.stderr)
            stdout_tail = _tail_output(completed.stdout)
            if stderr_tail:
                print(f"[warn] {label} stderr:\n{stderr_tail}", file=sys.stderr)
            elif stdout_tail:
                print(f"[warn] {label} stdout:\n{stdout_tail}", file=sys.stderr)
            raise CalledProcessError(
                completed.returncode,
                command,
                output=completed.stdout,
                stderr=completed.stderr,
            )
        return True
    except CalledProcessError as exc:
        print(f"[warn] {label} failed with exit code {exc.returncode}; checking whether automation started anyway.")
        return False


def run_step_with_retry(
    label: str,
    command: list[str],
    cwd: Path,
    *,
    attempts: int,
    retry_wait_seconds: float,
    premiere_app_name: str | None = None,
    case_log_dir: Path | None = None,
    command_log_path: Path | None = None,
) -> None:
    last_error: subprocess.CalledProcessError | None = None
    total_attempts = max(1, attempts)
    for attempt in range(1, total_attempts + 1):
        try:
            run_step(
                label if attempt == 1 else f"{label} retry {attempt}",
                command,
                cwd,
                premiere_app_name=premiere_app_name,
                case_log_dir=case_log_dir,
                command_log_path=command_log_path,
            )
            return
        except subprocess.CalledProcessError as error:
            last_error = error
            if command_log_path is not None:
                write_command_log_from_error(
                    command_log_path,
                    label=label if attempt == 1 else f"{label} retry {attempt}",
                    cwd=cwd,
                    command=command,
                    error=error,
                )
            if attempt >= total_attempts:
                break
            print(
                f"[warn] {label} failed with exit code {error.returncode}; "
                f"retrying in {retry_wait_seconds}s ({attempt + 1}/{total_attempts}).",
                file=sys.stderr,
            )
            time.sleep(max(0.0, retry_wait_seconds))
    if last_error is not None:
        raise last_error


def wait_for_any_render_file(renders_dir: Path, *, timeout_seconds: float = 8.0, poll_seconds: float = 0.5) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if any(renders_dir.glob("*.mp4")):
            return True
        time.sleep(poll_seconds)
    return any(renders_dir.glob("*.mp4"))


def parse_step_log_timestamp(value: Any) -> float | None:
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


def latest_step_log_entry_from_path(step_log_path: Path) -> dict[str, Any] | None:
    latest_entry: dict[str, Any] | None = None
    try:
        with step_log_path.open("r", encoding="utf-8", errors="replace") as handle:
            for raw_line in handle:
                text = raw_line.strip()
                if not text:
                    continue
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    latest_entry = payload
    except OSError:
        return None
    return latest_entry


def latest_step_log_entry(step_log_path: Path) -> dict[str, Any] | None:
    candidates: list[Path] = []
    resolved_path = latest_uxp_log_path_resolution(
        step_log_path,
        marker_name="__TOOL_CALL_STEP_LOG_PATH__",
    )
    if resolved_path is not None and resolved_path.is_file():
        candidates.append(resolved_path)
    if step_log_path.is_file():
        candidates.append(step_log_path)

    best_entry: dict[str, Any] | None = None
    best_timestamp: float | None = None
    seen_paths: set[Path] = set()
    for candidate_path in candidates:
        if candidate_path in seen_paths:
            continue
        seen_paths.add(candidate_path)
        entry = latest_step_log_entry_from_path(candidate_path)
        if entry is None:
            continue
        timestamp = parse_step_log_timestamp(entry.get("updatedAt"))
        if best_entry is None:
            best_entry = entry
            best_timestamp = timestamp
            continue
        if timestamp is not None and (best_timestamp is None or timestamp >= best_timestamp):
            best_entry = entry
            best_timestamp = timestamp
    return best_entry


def latest_uxp_log_path_resolution(
    requested_path: Path,
    *,
    marker_name: str,
) -> Path | None:
    log_dir = (
        Path.home()
        / "Library"
        / "Logs"
        / "Adobe"
        / "Adobe Premiere Pro 2026"
    )
    if not log_dir.is_dir():
        return None

    latest_path: Path | None = None
    target_path = str(requested_path)
    marker = f"{marker_name} "
    try:
        log_paths = sorted(
            log_dir.glob("UXPLogs_*.log"),
            key=lambda item: item.stat().st_mtime,
        )[-8:]
    except OSError:
        return None

    for log_path in log_paths:
        text = read_recent_text(log_path)
        if marker not in text:
            continue
        for line in text.splitlines():
            marker_index = line.find(marker)
            if marker_index < 0:
                continue
            raw_payload = line[marker_index + len(marker) :].strip()
            try:
                payload = json.loads(raw_payload)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            if payload.get("requestedPath") != target_path:
                continue
            actual_path = payload.get("actualPath")
            if isinstance(actual_path, str) and actual_path.strip():
                latest_path = Path(actual_path.strip()).expanduser()

    return latest_path


def copy_artifact_if_distinct(source_path: Path, destination_path: Path) -> bool:
    source_path = source_path.expanduser()
    destination_path = destination_path.expanduser()
    if source_path.resolve() == destination_path.resolve():
        return False
    if destination_path.exists():
        try:
            if os.path.samefile(source_path, destination_path):
                return False
        except OSError:
            pass
    shutil.copy2(source_path, destination_path)
    return True


def sync_reverse_case_log_artifacts(
    *,
    case_log_dir: Path,
    status_file_path: Path,
    step_log_path: Path,
    report_log_path: Path,
    plugin_id: str | None = None,
) -> None:
    case_log_dir.mkdir(parents=True, exist_ok=True)

    status_payload = parse_status_file(status_file_path)
    if status_payload is None:
        status_payload = latest_uxp_automation_status(status_file_path)

    actual_step_path = latest_uxp_log_path_resolution(
        step_log_path,
        marker_name="__TOOL_CALL_STEP_LOG_PATH__",
    )
    if actual_step_path is not None and actual_step_path.is_file():
        copy_artifact_if_distinct(actual_step_path, step_log_path)

    actual_report_path = latest_uxp_log_path_resolution(
        report_log_path,
        marker_name="__TOOL_CALL_REPORT_LOG_PATH__",
    )
    if actual_report_path is not None and actual_report_path.is_file():
        copy_artifact_if_distinct(actual_report_path, report_log_path)

    if plugin_id:
        sync_reverse_plugin_data_artifacts(
            plugin_id=plugin_id,
            step_log_path=step_log_path,
            report_log_path=report_log_path,
        )

    report_status_payload = status_payload_from_reverse_report(report_log_path)
    if report_status_payload is not None:
        status_payload = report_status_payload
    if status_payload is not None:
        status_file_path.write_text(
            json.dumps(status_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def reverse_plugin_data_dirs(plugin_id: str) -> list[Path]:
    root = Path.home() / "Library" / "Application Support" / "Adobe" / "UXP" / "PluginsStorage" / "PPRO"
    if not root.is_dir():
        return []
    candidates: list[Path] = []
    for version_dir in root.glob("*"):
        plugin_data_dir = version_dir / "Developer" / plugin_id / "PluginData"
        if plugin_data_dir.is_dir():
            candidates.append(plugin_data_dir)
    candidates.sort(key=lambda path: path.stat().st_mtime if path.exists() else 0.0, reverse=True)
    return candidates


def sync_reverse_plugin_data_artifacts(
    *,
    plugin_id: str,
    step_log_path: Path,
    report_log_path: Path,
) -> Path | None:
    for plugin_data_dir in reverse_plugin_data_dirs(plugin_id):
        report_source = plugin_data_dir / "reverse.latest.report.json"
        if not report_source.is_file():
            continue
        step_source = plugin_data_dir / "reverse.latest.steps.jsonl"
        copy_artifact_if_distinct(report_source, report_log_path)
        if step_source.is_file():
            copy_artifact_if_distinct(step_source, step_log_path)
        return plugin_data_dir
    return None


def status_payload_from_reverse_report(report_log_path: Path) -> dict[str, Any] | None:
    if not report_log_path.is_file():
        return None
    try:
        report = json.loads(report_log_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(report, dict) or "success" not in report:
        return None
    success = bool(report.get("success"))
    payload: dict[str, Any] = {
        "stage": "completed" if success else "failed",
        "updatedAt": report.get("finishedAt") or datetime.now(timezone.utc).isoformat(),
        "targetProjectPath": report.get("filePath"),
        "report": report,
        "statusText": "执行完成" if success else "执行失败",
        "syncedFromReport": str(report_log_path),
    }
    if not success:
        payload["error"] = report.get("error") or {"message": "Premiere automation failed."}
    return payload


def clear_reverse_latest_logs(case_log_dir: Path) -> None:
    patterns = (
        "reverse.latest.status.json",
        "reverse.latest.steps.jsonl",
        "reverse.latest.report.json",
        "reverse.watchdog.latest.json",
    )
    for name in patterns:
        path = case_log_dir / name
        if not path.exists() or not path.is_file():
            continue
        try:
            path.unlink()
        except OSError:
            pass


def record_reverse_watchdog_event(
    *,
    case_log_dir: Path,
    status_file_path: Path,
    event: str,
    message: str,
    action: str,
    latest_step: dict[str, Any] | None = None,
    video_output_path: Path | None = None,
    status_stage: str = "failed",
    status_type: str = "watchdog",
    skip_reason: str | None = None,
) -> Path:
    case_log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    safe_timestamp = timestamp.replace(":", "").replace("+", "Z")
    video_info: dict[str, Any] | None = None
    if video_output_path is not None:
        video_info = {
            "path": str(video_output_path),
            "exists": video_output_path.exists(),
        }
        if video_output_path.exists():
            try:
                stat = video_output_path.stat()
                video_info.update(
                    {
                        "size": stat.st_size,
                        "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                    }
                )
            except OSError as error:
                video_info["statError"] = str(error)

    payload = {
        "detectedAt": timestamp,
        "event": event,
        "message": message,
        "action": action,
        "latestStep": latest_step,
        "videoOutput": video_info,
    }
    latest_path = case_log_dir / "reverse.watchdog.latest.json"
    timestamped_path = case_log_dir / f"reverse.watchdog.{safe_timestamp}.json"
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    latest_path.write_text(text, encoding="utf-8")
    timestamped_path.write_text(text, encoding="utf-8")

    status_payload = {
        "stage": status_stage,
        "updatedAt": timestamp,
        "watchdogEventPath": str(latest_path),
    }
    if status_stage == "skipped":
        status_payload["skipReason"] = skip_reason or event
        status_payload["skip"] = {
            "type": status_type,
            "event": event,
            "message": message,
        }
    else:
        status_payload["error"] = {
            "type": status_type,
            "event": event,
            "message": message,
        }
    status_file_path.write_text(
        json.dumps(status_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return latest_path


def latest_uxp_tool_call_step() -> dict[str, Any] | None:
    log_dir = (
        Path.home()
        / "Library"
        / "Logs"
        / "Adobe"
        / "Adobe Premiere Pro 2026"
    )
    if not log_dir.is_dir():
        return None

    latest_payload: dict[str, Any] | None = None
    try:
        log_paths = sorted(
            log_dir.glob("UXPLogs_*.log"),
            key=lambda item: item.stat().st_mtime,
        )[-8:]
    except OSError:
        return None

    marker = "__TOOL_CALL_STEP__ "
    for log_path in log_paths:
        text = read_recent_text(log_path)
        if marker not in text:
            continue
        for line in text.splitlines():
            marker_index = line.find(marker)
            if marker_index < 0:
                continue
            raw_payload = line[marker_index + len(marker) :].strip()
            try:
                payload = json.loads(raw_payload)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                latest_payload = payload

    return latest_payload


def click_save_project_rescue() -> None:
    subprocess.run(
        ["cliclick", f"c:{DEFAULT_SAVE_PROJECT_RESCUE_CLICK_X},{DEFAULT_SAVE_PROJECT_RESCUE_CLICK_Y}"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def wait_for_reverse_completion_with_watchdogs(
    *,
    status_file_path: Path,
    step_log_path: Path,
    report_log_path: Path | None,
    plugin_id: str | None,
    video_output_path: Path,
    export_output_path_by_step: dict[int, Path],
    case_log_dir: Path,
    timeout_seconds: int,
    poll_seconds: float,
    stable_polls: int,
    premiere_app_name: str,
    min_status_timestamp: float | None = None,
    step_log_idle_timeout_seconds: float = DEFAULT_STEP_LOG_IDLE_TIMEOUT_SECONDS,
    save_project_rescue_timeout_seconds: float = DEFAULT_SAVE_PROJECT_RESCUE_TIMEOUT_SECONDS,
    export_sequence_timeout_seconds: float = DEFAULT_EXPORT_SEQUENCE_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    last_stage: str | None = None
    stable_count = 0
    last_size: int | None = None
    video_ready = False
    completed_status: dict[str, Any] | None = None
    last_step_event_at = time.monotonic()
    active_save_key: tuple[Any, Any, Any] | None = None
    active_save_started_at = 0.0
    active_save_rescued = False
    active_export_key: tuple[Any, Any, Any] | None = None
    active_export_output_path: Path | None = None
    active_export_started_at = 0.0
    active_export_last_progress_at = 0.0
    active_export_last_size: int | None = None
    active_export_last_mtime_ns: int | None = None
    automation_started_seen = False
    premiere_missing_since: float | None = None

    while time.monotonic() < deadline:
        fail_if_premiere_crash_report_window_visible(
            premiere_app_name=premiere_app_name,
            case_log_dir=case_log_dir,
            label="wait_for_reverse_completion",
        )

        if report_log_path is not None and plugin_id:
            sync_reverse_case_log_artifacts(
                case_log_dir=case_log_dir,
                status_file_path=status_file_path,
                step_log_path=step_log_path,
                report_log_path=report_log_path,
                plugin_id=plugin_id,
            )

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
            if stage in {"started", "completed", "failed"}:
                automation_started_seen = True
            if stage == "failed":
                error = status_payload.get("error") or {}
                message = error.get("message") if isinstance(error, dict) else str(error)
                raise RuntimeError(f"Premiere automation failed: {message}")
            if stage == "completed":
                completed_status = status_payload

        latest_step = latest_step_log_entry(step_log_path)
        latest_step_is_case_scoped = latest_step is not None
        if latest_step is None:
            latest_step = latest_uxp_tool_call_step()
        if latest_step is not None:
            latest_step_ts = parse_step_log_timestamp(latest_step.get("updatedAt"))
            if latest_step_ts is not None:
                if min_status_timestamp is None or latest_step_ts + 1e-6 >= min_status_timestamp:
                    last_step_event_at = time.monotonic()
            stage = latest_step.get("stage")
            tool = latest_step.get("tool")
            step_key = (latest_step.get("step"), latest_step.get("index"), tool)
            if stage == "started" and tool == "save_project":
                if active_save_key != step_key:
                    active_save_key = step_key
                    active_save_started_at = time.monotonic()
                    active_save_rescued = False
            elif active_save_key == step_key and stage in {"completed", "failed"}:
                active_save_key = None
                active_save_started_at = 0.0
                active_save_rescued = False
            if stage == "started" and tool == "export_sequence_video":
                if active_export_key != step_key:
                    active_export_key = step_key
                    active_export_output_path = export_output_path_by_step.get(int(latest_step.get("step") or 0))
                    active_export_started_at = time.monotonic()
                    active_export_last_progress_at = time.monotonic()
                    active_export_last_size = None
                    active_export_last_mtime_ns = None
            elif active_export_key == step_key and stage in {"completed", "failed"}:
                active_export_key = None
                active_export_output_path = None
                active_export_started_at = 0.0
                active_export_last_progress_at = 0.0
                active_export_last_size = None
                active_export_last_mtime_ns = None
            if latest_step_is_case_scoped and stage == "failed":
                error = latest_step.get("error") or {}
                message = error.get("message") if isinstance(error, dict) else str(error)
                raise RuntimeError(
                    f"Premiere automation step failed: step={latest_step.get('step')}, "
                    f"tool={tool}, error={message}"
                )

        if automation_started_seen:
            if app_is_running(premiere_app_name):
                premiere_missing_since = None
            else:
                now = time.monotonic()
                if premiere_missing_since is None:
                    premiere_missing_since = now
                elif now - premiere_missing_since >= DEFAULT_PREMIERE_CRASH_GRACE_SECONDS:
                    raise RuntimeError(
                        f"Premiere appears to have exited during automation: {premiere_app_name}"
                    )

        if (
            active_save_key is not None
            and not active_save_rescued
            and time.monotonic() - active_save_started_at >= save_project_rescue_timeout_seconds
        ):
            print("[watchdog] save_project exceeded 20s; sending cliclick rescue.")
            click_save_project_rescue()
            active_save_rescued = True

        if active_export_key is not None and active_export_output_path is not None:
            try:
                if active_export_output_path.exists():
                    stat = active_export_output_path.stat()
                    current_size = stat.st_size
                    current_mtime_ns = getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9))
                    if (
                        active_export_last_size is None
                        or current_size != active_export_last_size
                        or current_mtime_ns != active_export_last_mtime_ns
                    ):
                        active_export_last_progress_at = time.monotonic()
                        active_export_last_size = current_size
                        active_export_last_mtime_ns = current_mtime_ns
            except OSError:
                pass

        if (
            active_export_key is not None
            and time.monotonic() - active_export_started_at >= export_sequence_timeout_seconds
        ):
            message = (
                f"Single export_sequence_video exceeded {export_sequence_timeout_seconds} seconds wall-clock time: "
                f"{active_export_output_path or step_log_path}"
            )
            record_path = record_reverse_watchdog_event(
                case_log_dir=case_log_dir,
                status_file_path=status_file_path,
                event="complex_case_export_sequence_timeout",
                message=message,
                action="restart_premiere_and_skip_current_case",
                latest_step=latest_step,
                video_output_path=video_output_path,
                status_stage="skipped",
                status_type="complex_case",
                skip_reason="complex_case_export_sequence_timeout",
            )
            print(
                f"[watchdog] export_sequence_video exceeded {export_sequence_timeout_seconds}s; "
                f"recorded {record_path}; restarting Premiere and skipping current case.",
                file=sys.stderr,
            )
            restart_app_to_clean_state(premiere_app_name)
            raise ComplexCaseSkipped(
                message,
                reason="complex_case_export_sequence_timeout",
                timeout_seconds=export_sequence_timeout_seconds,
                watchdog_event_path=record_path,
                latest_step=latest_step,
            )

        if time.monotonic() - last_step_event_at >= step_log_idle_timeout_seconds:
            message = f"Step log idle for over {step_log_idle_timeout_seconds} seconds: {step_log_path}"
            record_path = record_reverse_watchdog_event(
                case_log_dir=case_log_dir,
                status_file_path=status_file_path,
                event="step_log_idle_timeout",
                message=message,
                action="restart_premiere_and_fail_current_case",
                latest_step=latest_step,
                video_output_path=video_output_path,
            )
            print(
                f"[watchdog] latest.steps.jsonl idle for over {step_log_idle_timeout_seconds}s; "
                f"recorded {record_path}; restarting Premiere and failing current case.",
                file=sys.stderr,
            )
            restart_app_to_clean_state(premiere_app_name)
            raise TimeoutError(message)

        if video_output_path.exists():
            current_size = video_output_path.stat().st_size
            if current_size > 0 and current_size == last_size:
                stable_count += 1
            else:
                stable_count = 0
            last_size = current_size
            video_ready = stable_count >= stable_polls
        else:
            stable_count = 0
            last_size = None
            video_ready = False

        if completed_status and video_ready:
            return completed_status

        time.sleep(poll_seconds)

    raise TimeoutError(
        f"Timed out waiting for rendered video after {timeout_seconds} seconds. "
        f"Last status file: {status_file_path}"
    )


def quit_app(app_name: str) -> None:
    print(f"[restart] force killing {app_name}")
    subprocess.run(
        ["pkill", "-9", "-f", app_name],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def open_app_environment() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("ELECTRON_RUN_AS_NODE", None)
    return env


def open_app(app_name: str, *paths: Path | str) -> None:
    command = ["open", "-a", app_name]
    command.extend(str(path) for path in paths)
    subprocess.run(command, check=True, env=open_app_environment())


def app_is_running(app_name_fragment: str) -> bool:
    completed = subprocess.run(
        ["pgrep", "-fl", app_name_fragment],
        text=True,
        capture_output=True,
        check=False,
    )
    return completed.returncode == 0


def restart_app_to_clean_state(app_name: str, *, wait_seconds: float = 5.0) -> None:
    if app_is_running(app_name):
        print(f"[restart] quitting {app_name}")
        quit_app(app_name)
        time.sleep(wait_seconds)
        if app_is_running(app_name):
            print(f"[restart] {app_name} is still running; forcing quit")
            subprocess.run(
                ["pkill", "-9", "-f", app_name],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(wait_seconds)
    print(f"[restart] launching {app_name}")
    open_app(app_name)
    time.sleep(wait_seconds)


def should_retry_after_sequence_resolution_failure(error: Exception) -> bool:
    message = str(error)
    if "Could not resolve existing sequence" not in message:
        return False
    if "tool=register_existing_sequence" in message:
        return True
    return (
        "Premiere automation failed:" in message
        or "Premiere automation step failed:" in message
    )


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")


def latest_saved_project_variant(project_path: Path, *, since_timestamp: float) -> Path:
    """Return the project file Premiere actually updated, including auto-suffixed _1 copies."""
    project_path = project_path.expanduser().resolve()
    root_stem = re.sub(r"_\d+$", "", project_path.stem)
    candidates: list[Path] = []
    for candidate in project_path.parent.glob(f"{root_stem}*.prproj"):
        stem = candidate.stem
        if stem != root_stem and not re.fullmatch(re.escape(root_stem) + r"_\d+", stem):
            continue
        try:
            mtime = candidate.stat().st_mtime
        except OSError:
            continue
        if mtime + 1e-6 >= since_timestamp:
            candidates.append(candidate.resolve())
    if not candidates:
        return project_path
    return max(candidates, key=lambda path: path.stat().st_mtime)


def read_prproj_xml_text(path: Path) -> tuple[str, bool]:
    try:
        with gzip.open(path, "rb") as handle:
            return handle.read().decode("utf-8"), True
    except OSError:
        return path.read_text(encoding="utf-8"), False


def write_prproj_xml_text(path: Path, text: str, *, gzip_compressed: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if gzip_compressed:
        with gzip.open(path, "wb") as handle:
            handle.write(text.encode("utf-8"))
    else:
        path.write_text(text, encoding="utf-8")


def _decode_xml_text(value: str) -> str:
    return html.unescape(value or "").strip()


def _encode_xml_text(value: str) -> str:
    return html.escape(value, quote=False)


def _media_filename_from_value(value: str) -> str:
    text = _decode_xml_text(value)
    if not text:
        return ""
    normalized = text.replace("\\", "/").rstrip("/")
    return normalized.rsplit("/", 1)[-1].strip()


def _preview_path_marker_seen(value: str) -> bool:
    normalized = _decode_xml_text(value).replace("\\", "/").lower()
    return any(marker in normalized for marker in PREVIEW_PATH_MARKERS)


def _preview_render_filename(path_values: list[str], title_values: list[str]) -> str | None:
    if not any(_preview_path_marker_seen(value) for value in path_values):
        return None

    for value in path_values + title_values:
        filename = _media_filename_from_value(value)
        if PREVIEW_RENDER_FILENAME_PATTERN.fullmatch(filename):
            return filename
    return None


def patch_preview_render_media_paths(input_path: Path, output_dir: Path) -> dict[str, Any]:
    xml_text, gzip_compressed = read_prproj_xml_text(input_path)
    placeholder_dir = output_dir / "preview-render-placeholders"
    replacement_count = 0
    replaced_path_tag_count = 0
    placeholders: dict[str, Path] = {}
    replacements: list[dict[str, Any]] = []

    def placeholder_for(filename: str) -> Path:
        cached = placeholders.get(filename)
        if cached is not None:
            return cached

        placeholder_path = (placeholder_dir / filename).resolve()
        if not placeholder_path.is_file():
            create_empty_video(
                placeholder_path,
                width=320,
                height=240,
                fps=25,
                duration_seconds=1.0,
            )
        placeholders[filename] = placeholder_path
        return placeholder_path

    def replace_media_block(match: re.Match[str]) -> str:
        nonlocal replacement_count, replaced_path_tag_count

        block = match.group(0)
        path_matches = list(MEDIA_PATH_TAG_PATTERN.finditer(block))
        path_values = [path_match.group("value") for path_match in path_matches]
        title_values = [title_match.group("value") for title_match in MEDIA_TITLE_TAG_PATTERN.finditer(block)]
        filename = _preview_render_filename(path_values, title_values)
        if filename is None:
            return block

        placeholder_path = placeholder_for(filename)
        placeholder_text = _encode_xml_text(placeholder_path.as_posix())
        block_path_tag_count = 0

        def replace_path_tag(path_match: re.Match[str]) -> str:
            nonlocal block_path_tag_count
            block_path_tag_count += 1
            tag = path_match.group("tag")
            return f"<{tag}>{placeholder_text}</{tag}>"

        patched_block = MEDIA_PATH_TAG_PATTERN.sub(replace_path_tag, block)
        if patched_block == block:
            return block

        uid_match = MEDIA_OBJECT_UID_PATTERN.search(block)
        replacement_count += 1
        replaced_path_tag_count += block_path_tag_count
        replacements.append(
            {
                "objectUID": uid_match.group("uid") if uid_match else None,
                "title": _decode_xml_text(title_values[0]) if title_values else filename,
                "originalFilename": filename,
                "placeholderPath": str(placeholder_path),
                "pathTagCount": block_path_tag_count,
                "originalPaths": sorted({_decode_xml_text(value) for value in path_values if _decode_xml_text(value)}),
            }
        )
        return patched_block

    patched_text = PREVIEW_MEDIA_BLOCK_PATTERN.sub(replace_media_block, xml_text)
    if replacement_count <= 0:
        return {
            "enabled": True,
            "source": str(input_path),
            "output": str(input_path),
            "createdWorkingCopy": False,
            "gzipCompressed": gzip_compressed,
            "replacementCount": 0,
            "replacedPathTagCount": 0,
            "placeholderDir": str(placeholder_dir),
            "replacements": [],
        }

    output_path = output_dir / f"{input_path.stem}.preview_sanitized.prproj"
    write_prproj_xml_text(output_path, patched_text, gzip_compressed=gzip_compressed)
    return {
        "enabled": True,
        "source": str(input_path),
        "output": str(output_path),
        "createdWorkingCopy": True,
        "gzipCompressed": gzip_compressed,
        "replacementCount": replacement_count,
        "replacedPathTagCount": replaced_path_tag_count,
        "placeholderDir": str(placeholder_dir),
        "replacements": replacements,
    }


def unlock_prproj_track_locks(input_path: Path, output_path: Path | None = None) -> dict[str, Any]:
    xml_text, gzip_compressed = read_prproj_xml_text(input_path)
    unlocked_text, removed_count = LOCKED_TRACK_PATTERN.subn("", xml_text)
    target_path = output_path if removed_count > 0 and output_path is not None else input_path

    if removed_count > 0:
        write_prproj_xml_text(target_path, unlocked_text, gzip_compressed=gzip_compressed)

    return {
        "source": str(input_path),
        "output": str(target_path),
        "removedIsLockedTagCount": removed_count,
        "createdWorkingCopy": removed_count > 0 and target_path != input_path,
        "gzipCompressed": gzip_compressed,
    }


def relativize_path(path: Path, *, base_dir: Path) -> str:
    return str(path.resolve().relative_to(base_dir.resolve()).as_posix())


def create_empty_video(output_path: Path, *, width: int, height: int, fps: int = 25, duration_seconds: float = 1.0) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s={width}x{height}:r={fps}",
            "-t",
            str(duration_seconds),
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def sanitize_slug(value: str) -> str:
    import re

    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "reverse"


def probe_media_info(video_path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(completed.stdout or "{}")
    streams = payload.get("streams") or []
    format_payload = payload.get("format") or {}
    duration_seconds = float(format_payload.get("duration") or 0.0)
    has_audio = any(stream.get("codec_type") == "audio" for stream in streams)
    has_video = any(stream.get("codec_type") == "video" for stream in streams)
    return {
        "durationSeconds": duration_seconds,
        "hasAudio": has_audio,
        "hasVideo": has_video,
        "streams": streams,
    }


def shortest_stream_duration(media_info: dict[str, Any]) -> float:
    durations: list[float] = []
    for stream in media_info.get("streams") or []:
        if stream.get("codec_type") not in {"audio", "video"}:
            continue
        try:
            duration = float(stream.get("duration") or 0.0)
        except (TypeError, ValueError):
            continue
        if duration > 0.0:
            durations.append(duration)
    if durations:
        return min(durations)
    return float(media_info.get("durationSeconds") or 0.0)


def annotate_raw_render_usage(reverse_steps: list[dict[str, Any]]) -> None:
    for reverse_step in reverse_steps:
        raw_path_value = reverse_step.get("rawRenderVideoPath")
        if not raw_path_value:
            reverse_step["rawRenderDurationSeconds"] = None
            reverse_step["rawUseStartSeconds"] = None
            reverse_step["rawUseEndSeconds"] = None
            continue

        raw_path = Path(raw_path_value)
        if not raw_path.exists():
            reverse_step["rawRenderDurationSeconds"] = None
            reverse_step["rawUseStartSeconds"] = None
            reverse_step["rawUseEndSeconds"] = None
            continue

        media_info = probe_media_info(raw_path)
        actual_duration = float(media_info.get("durationSeconds") or 0.0)
        reverse_step["rawRenderDurationSeconds"] = actual_duration

        if reverse_step.get("renderMode") != "uxp_export_partial":
            reverse_step["rawUseStartSeconds"] = 0.0
            reverse_step["rawUseEndSeconds"] = actual_duration
            continue

        # For uxp_export_partial we explicitly set sequence in/out to exportRange
        # before export_sequence_video(exportFull=False), so the raw render already
        # contains only the needed export window. Use the whole raw file.
        reverse_step["rawUseStartSeconds"] = 0.0
        reverse_step["rawUseEndSeconds"] = actual_duration


def copy_render_output(source_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, output_path)


def trim_video_segment(
    *,
    input_video: Path,
    output_video: Path,
    start_seconds: float,
    end_seconds: float,
) -> None:
    if end_seconds <= start_seconds + RANGE_EPSILON_SECONDS:
        raise RuntimeError(f"Invalid trim range: start={start_seconds}, end={end_seconds}")
    target_duration = end_seconds - start_seconds
    output_video.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_video),
            "-filter_complex",
            (
                f"[0:v]trim=start={start_seconds:.6f}:end={end_seconds:.6f},setpts=PTS-STARTPTS,"
                f"tpad=stop_mode=clone:stop_duration={target_duration:.6f},"
                f"trim=duration={target_duration:.6f},setpts=PTS-STARTPTS[vout];"
                f"[0:a]atrim=start={start_seconds:.6f}:end={end_seconds:.6f},asetpts=PTS-STARTPTS,"
                f"apad=pad_dur={target_duration:.6f},atrim=duration={target_duration:.6f},"
                "asetpts=PTS-STARTPTS[aout]"
            ),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_video),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def compose_full_video_from_partial(
    *,
    previous_full_video: Path,
    partial_video: Path,
    output_video: Path,
    previous_effective_start_seconds: float,
    previous_effective_end_seconds: float,
    current_effective_start_seconds: float,
    current_effective_end_seconds: float,
    export_range_start_seconds: float,
    export_range_end_seconds: float,
    partial_use_start_seconds: float | None = None,
    partial_use_end_seconds: float | None = None,
) -> None:
    previous_info = probe_media_info(previous_full_video)
    partial_info = probe_media_info(partial_video)
    if not previous_info["hasVideo"] or not partial_info["hasVideo"]:
        raise RuntimeError("Differential compose requires both the previous and partial renders to contain video.")
    if not previous_info["hasAudio"] or not partial_info["hasAudio"]:
        raise RuntimeError("Differential compose currently expects both the previous and partial renders to contain audio.")

    previous_duration = float(previous_info["durationSeconds"] or 0.0)
    previous_effective_duration = float(previous_effective_end_seconds) - float(previous_effective_start_seconds)
    if abs(previous_duration - previous_effective_duration) > MAX_DURATION_DRIFT_SECONDS:
        raise RuntimeError(
            f"Previous full duration mismatch: file={previous_duration}, effective={previous_effective_duration}"
        )

    current_effective_window = normalize_time_range(current_effective_start_seconds, current_effective_end_seconds)
    export_window = normalize_time_range(export_range_start_seconds, export_range_end_seconds)
    if current_effective_window is None:
        raise RuntimeError(
            f"Invalid current effective range: start={current_effective_start_seconds}, end={current_effective_end_seconds}"
        )
    if export_window is None:
        raise RuntimeError(
            f"Invalid export range: start={export_range_start_seconds}, end={export_range_end_seconds}"
        )
    current_effective_start, current_effective_end = current_effective_window
    export_start, export_end = export_window

    if not (
        float(previous_effective_start_seconds) - FRAME_WINDOW_TOLERANCE_SECONDS
        <= current_effective_start
        <= export_start
        <= export_end
        <= current_effective_end
        <= float(previous_effective_end_seconds) + FRAME_WINDOW_TOLERANCE_SECONDS
    ):
        raise RuntimeError(
            "Effective/export window mismatch: "
            f"prev=[{previous_effective_start_seconds},{previous_effective_end_seconds}] "
            f"current=[{current_effective_start},{current_effective_end}] "
            f"export=[{export_start},{export_end}]"
        )

    filter_parts: list[str] = []
    concat_inputs: list[str] = []
    segment_index = 0

    def append_normalized_segment(
        *,
        input_index: int,
        start_seconds: float,
        end_seconds: float,
        target_duration_seconds: float,
        source_duration_seconds: float,
    ) -> None:
        nonlocal segment_index
        if target_duration_seconds <= RANGE_EPSILON_SECONDS:
            return
        if source_duration_seconds <= RANGE_EPSILON_SECONDS:
            raise RuntimeError(f"Cannot compose from an empty source stream on input {input_index}.")
        safe_start = max(
            0.0,
            min(start_seconds, max(0.0, source_duration_seconds - FRAME_WINDOW_TOLERANCE_SECONDS)),
        )
        safe_end = min(source_duration_seconds, max(end_seconds, safe_start + RANGE_EPSILON_SECONDS))
        if safe_end <= safe_start + RANGE_EPSILON_SECONDS:
            safe_start = max(0.0, source_duration_seconds - FRAME_WINDOW_TOLERANCE_SECONDS)
            safe_end = source_duration_seconds
        v_label = f"v{segment_index}"
        a_label = f"a{segment_index}"
        filter_parts.append(
            f"[{input_index}:v]trim=start={safe_start:.6f}:end={safe_end:.6f},setpts=PTS-STARTPTS,"
            f"tpad=stop_mode=clone:stop_duration={target_duration_seconds:.6f},"
            f"trim=duration={target_duration_seconds:.6f},setpts=PTS-STARTPTS[{v_label}]"
        )
        filter_parts.append(
            f"[{input_index}:a]atrim=start={safe_start:.6f}:end={safe_end:.6f},asetpts=PTS-STARTPTS,"
            f"apad=pad_dur={target_duration_seconds:.6f},atrim=duration={target_duration_seconds:.6f},"
            f"asetpts=PTS-STARTPTS[{a_label}]"
        )
        concat_inputs.extend([f"[{v_label}]", f"[{a_label}]"])
        segment_index += 1

    local_current_start = current_effective_start - float(previous_effective_start_seconds)
    local_export_start = export_start - float(previous_effective_start_seconds)
    local_export_end = export_end - float(previous_effective_start_seconds)
    local_current_end = current_effective_end - float(previous_effective_start_seconds)
    export_duration = export_end - export_start
    previous_stream_duration = shortest_stream_duration(previous_info)

    partial_duration = float(partial_info["durationSeconds"] or 0.0)
    partial_stream_duration = shortest_stream_duration(partial_info)
    partial_start = 0.0
    partial_end = partial_duration
    if (
        isinstance(partial_use_start_seconds, (int, float))
        and isinstance(partial_use_end_seconds, (int, float))
        and float(partial_use_end_seconds) > float(partial_use_start_seconds) + RANGE_EPSILON_SECONDS
    ):
        partial_start = float(partial_use_start_seconds)
        partial_end = float(partial_use_end_seconds)

    declared_partial_duration = partial_end - partial_start
    current_effective_duration = current_effective_end - current_effective_start
    if declared_partial_duration > export_duration + MAX_DURATION_DRIFT_SECONDS:
        if abs(partial_duration - current_effective_duration) > MAX_DURATION_DRIFT_SECONDS:
            raise RuntimeError(
                "Partial render duration does not match either the export window or full effective window: "
                f"file={partial_duration}, use=[{partial_start},{partial_end}], export=[{export_start},{export_end}], "
                f"current=[{current_effective_start},{current_effective_end}]"
            )
        partial_start = export_start - current_effective_start
        partial_end = partial_start + export_duration
        print(
            "Detected a full-window partial render; using the manifest export window "
            f"[{partial_start},{partial_end}] from {partial_video}.",
            file=sys.stderr,
        )

    append_normalized_segment(
        input_index=0,
        start_seconds=local_current_start,
        end_seconds=local_export_start,
        target_duration_seconds=export_start - current_effective_start,
        source_duration_seconds=previous_stream_duration,
    )
    append_normalized_segment(
        input_index=1,
        start_seconds=partial_start,
        end_seconds=partial_end,
        target_duration_seconds=export_duration,
        source_duration_seconds=partial_stream_duration,
    )
    append_normalized_segment(
        input_index=0,
        start_seconds=local_export_end,
        end_seconds=local_current_end,
        target_duration_seconds=current_effective_end - export_end,
        source_duration_seconds=previous_stream_duration,
    )

    filter_parts.append(
        "".join(concat_inputs) + f"concat=n={segment_index}:v=1:a=1[vout][aout]"
    )

    output_video.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(previous_full_video),
            "-i",
            str(partial_video),
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_video),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def materialize_render_outputs(
    reverse_steps: list[dict[str, Any]],
    *,
    width: int,
    height: int,
) -> None:
    previous_full_by_sequence: dict[str, Path] = {}
    base_full_by_sequence: dict[str, Path] = {}
    previous_effective_window_by_sequence: dict[str, tuple[float, float]] = {}

    for reverse_step in reverse_steps:
        sequence_alias = str(reverse_step.get("sequenceAlias") or "")
        render_mode = reverse_step.get("renderMode")
        final_render_path = Path(reverse_step["renderVideoPath"])

        if render_mode == "synthetic_empty":
            create_empty_video(
                final_render_path,
                width=width,
                height=height,
                fps=25,
                duration_seconds=1.0,
            )
            previous_full_by_sequence[sequence_alias] = final_render_path
            continue

        base_render_path_value = reverse_step.get("baseRenderVideoPath")
        if base_render_path_value:
            base_render_path = Path(base_render_path_value)
            base_full_by_sequence[sequence_alias] = base_render_path
            if sequence_alias not in previous_full_by_sequence:
                previous_full_by_sequence[sequence_alias] = base_render_path
            base_duration = float(probe_media_info(base_render_path).get("durationSeconds") or 0.0)
            previous_effective_window_by_sequence.setdefault(sequence_alias, (0.0, base_duration))

        raw_render_path = Path(reverse_step["rawRenderVideoPath"])
        if render_mode == "uxp_export_full":
            current_start = reverse_step.get("postDeleteEffectiveStartSeconds")
            current_end = reverse_step.get("postDeleteEffectiveEndSeconds")
            if isinstance(current_start, (int, float)) and isinstance(current_end, (int, float)):
                trim_video_segment(
                    input_video=raw_render_path,
                    output_video=final_render_path,
                    start_seconds=0.0,
                    end_seconds=float(current_end) - float(current_start),
                )
                previous_effective_window_by_sequence[sequence_alias] = (float(current_start), float(current_end))
            else:
                copy_render_output(raw_render_path, final_render_path)
                raw_duration = float(probe_media_info(raw_render_path).get("durationSeconds") or 0.0)
                previous_effective_window_by_sequence[sequence_alias] = (0.0, raw_duration)
            previous_full_by_sequence[sequence_alias] = final_render_path
            continue

        if render_mode == "uxp_export_partial":
            previous_full = previous_full_by_sequence.get(sequence_alias) or base_full_by_sequence.get(sequence_alias)
            if previous_full is None:
                raise RuntimeError(
                    f"No previous full render available for differential compose on sequence {sequence_alias} "
                    f"(reverse step {reverse_step['reverseIndex']})."
                )
            previous_effective_window = previous_effective_window_by_sequence.get(sequence_alias)
            if previous_effective_window is None:
                prev_duration = float(probe_media_info(previous_full).get("durationSeconds") or 0.0)
                previous_effective_window = (0.0, prev_duration)
            compose_full_video_from_partial(
                previous_full_video=previous_full,
                partial_video=raw_render_path,
                output_video=final_render_path,
                previous_effective_start_seconds=float(previous_effective_window[0]),
                previous_effective_end_seconds=float(previous_effective_window[1]),
                current_effective_start_seconds=float(reverse_step["postDeleteEffectiveStartSeconds"]),
                current_effective_end_seconds=float(reverse_step["postDeleteEffectiveEndSeconds"]),
                export_range_start_seconds=float(reverse_step["exportRangeStartSeconds"]),
                export_range_end_seconds=float(reverse_step["exportRangeEndSeconds"]),
                partial_use_start_seconds=reverse_step.get("rawUseStartSeconds"),
                partial_use_end_seconds=reverse_step.get("rawUseEndSeconds"),
            )
            previous_full_by_sequence[sequence_alias] = final_render_path
            previous_effective_window_by_sequence[sequence_alias] = (
                float(reverse_step["postDeleteEffectiveStartSeconds"]),
                float(reverse_step["postDeleteEffectiveEndSeconds"]),
            )
            continue

        if render_mode == "uxp_export_partial_empty":
            previous_full = previous_full_by_sequence.get(sequence_alias) or base_full_by_sequence.get(sequence_alias)
            if previous_full is None:
                raise RuntimeError(
                    f"No previous full render available for empty differential compose on sequence {sequence_alias} "
                    f"(reverse step {reverse_step['reverseIndex']})."
                )
            previous_effective_window = previous_effective_window_by_sequence.get(sequence_alias)
            if previous_effective_window is None:
                prev_duration = float(probe_media_info(previous_full).get("durationSeconds") or 0.0)
                previous_effective_window = (0.0, prev_duration)
            trim_video_segment(
                input_video=previous_full,
                output_video=final_render_path,
                start_seconds=float(reverse_step["postDeleteEffectiveStartSeconds"]) - float(previous_effective_window[0]),
                end_seconds=float(reverse_step["postDeleteEffectiveEndSeconds"]) - float(previous_effective_window[0]),
            )
            previous_full_by_sequence[sequence_alias] = final_render_path
            previous_effective_window_by_sequence[sequence_alias] = (
                float(reverse_step["postDeleteEffectiveStartSeconds"]),
                float(reverse_step["postDeleteEffectiveEndSeconds"]),
            )
            continue

        raise RuntimeError(f"Unknown render mode for reverse step {reverse_step['reverseIndex']}: {render_mode}")


def build_headless_compose_manifest(
    *,
    output_dir: Path,
    reverse_steps: list[dict[str, Any]],
    width: int,
    height: int,
    fps: int = 25,
) -> dict[str, Any]:
    return {
        "version": 1,
        "mode": "headless_reverse_compose",
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "videoSettings": {
            "width": width,
            "height": height,
            "fps": fps,
        },
        "reverseSteps": [
            {
                "reverseIndex": step.get("reverseIndex"),
                "entityAlias": step.get("entityAlias"),
                "sequenceAlias": step.get("sequenceAlias"),
                "sequenceName": step.get("sequenceName"),
                "removedEntityAliases": step.get("removedEntityAliases"),
                "remainingClipCountBeforeStep": step.get("remainingClipCountBeforeStep"),
                "remainingClipCountAfterStep": step.get("remainingClipCountAfterStep"),
                "impactRangeStartSeconds": step.get("impactRangeStartSeconds"),
                "impactRangeEndSeconds": step.get("impactRangeEndSeconds"),
                "renderMode": step.get("renderMode"),
                "renderRangeStartSeconds": step.get("renderRangeStartSeconds"),
                "renderRangeEndSeconds": step.get("renderRangeEndSeconds"),
                "postDeleteEffectiveStartSeconds": step.get("postDeleteEffectiveStartSeconds"),
                "postDeleteEffectiveEndSeconds": step.get("postDeleteEffectiveEndSeconds"),
                "exportRangeStartSeconds": step.get("exportRangeStartSeconds"),
                "exportRangeEndSeconds": step.get("exportRangeEndSeconds"),
                "baseRenderVideoPath": (
                    relativize_path(Path(step["baseRenderVideoPath"]), base_dir=output_dir)
                    if step.get("baseRenderVideoPath")
                    else None
                ),
                "rawRenderVideoPath": (
                    relativize_path(Path(step["rawRenderVideoPath"]), base_dir=output_dir)
                    if step.get("rawRenderVideoPath")
                    else None
                ),
                "rawRenderDurationSeconds": step.get("rawRenderDurationSeconds"),
                "rawUseStartSeconds": step.get("rawUseStartSeconds"),
                "rawUseEndSeconds": step.get("rawUseEndSeconds"),
                "renderVideoPath": relativize_path(Path(step["renderVideoPath"]), base_dir=output_dir),
            }
            for step in reverse_steps
        ],
    }


def compute_scaled_dimensions(source_width: int, source_height: int, max_pixels: int) -> tuple[int, int]:
    if source_width <= 0 or source_height <= 0:
        raise ValueError("source dimensions must be positive")
    # Prefer 540p exports for speed while preserving aspect ratio.
    if source_width >= source_height:
        target_height = min(540, source_height)
        scale = target_height / float(source_height)
    else:
        target_width = min(540, source_width)
        scale = target_width / float(source_width)
    width = max(2, int(source_width * scale))
    height = max(2, int(source_height * scale))
    width -= width % 2
    height -= height % 2
    return max(2, width), max(2, height)


def extract_sequence_dimensions(
    exported_json: dict[str, Any],
    sequence_name: str | None,
    *,
    default_width: int,
    default_height: int,
) -> tuple[int, int]:
    project = exported_json.get("project") if isinstance(exported_json, dict) else None
    sequences = project.get("sequences") if isinstance(project, dict) else None
    if isinstance(sequences, list) and sequence_name:
        for sequence in sequences:
            if not isinstance(sequence, dict):
                continue
            if str(sequence.get("name") or "").strip() != sequence_name:
                continue
            width = sequence.get("frame_width") or sequence.get("frameWidth")
            height = sequence.get("frame_height") or sequence.get("frameHeight")
            try:
                width_i = int(width)
                height_i = int(height)
            except (TypeError, ValueError):
                break
            if width_i > 0 and height_i > 0:
                return width_i, height_i
    return default_width, default_height


def build_exported_sequence_duration_index(exported_json: dict[str, Any]) -> dict[str, float]:
    project = exported_json.get("project") if isinstance(exported_json, dict) else None
    sequences = project.get("sequences") if isinstance(project, dict) else None
    index: dict[str, float] = {}
    if not isinstance(sequences, list):
        return index
    for sequence in sequences:
        if not isinstance(sequence, dict):
            continue
        project_item = sequence.get("project_item") or {}
        node_id = project_item.get("node_id")
        if not node_id:
            continue
        alias = f"sequence:{node_id}"
        duration_seconds = ((project_item.get("out_point") or {}).get("seconds"))
        if isinstance(duration_seconds, (int, float)):
            index[alias] = float(duration_seconds)
    return index


def build_sequence_registration_index(exported_json: dict[str, Any]) -> dict[str, dict[str, Any]]:
    project = exported_json.get("project") if isinstance(exported_json, dict) else None
    sequences = project.get("sequences") if isinstance(project, dict) else None
    index: dict[str, dict[str, Any]] = {}
    if not isinstance(sequences, list):
        return index

    occurrence_by_name: dict[str, int] = {}
    for sequence in sequences:
        if not isinstance(sequence, dict):
            continue
        project_item = sequence.get("project_item") or {}
        node_id = project_item.get("node_id")
        if not node_id:
            continue
        alias = f"sequence:{node_id}"
        name = str(sequence.get("name") or "").strip()
        ordinal = occurrence_by_name.get(name, 0)
        occurrence_by_name[name] = ordinal + 1
        index[alias] = {
            "sequenceAlias": alias,
            "sequenceName": name,
            "projectItemAlias": f"project-item:{node_id}",
            "sequenceOrdinalByName": ordinal,
        }
    return index


def build_exported_sequence_snapshot_index(exported_json: dict[str, Any]) -> dict[str, dict[str, Any]]:
    project = exported_json.get("project") if isinstance(exported_json, dict) else None
    sequences = project.get("sequences") if isinstance(project, dict) else None
    index: dict[str, dict[str, Any]] = {}
    if not isinstance(sequences, list):
        return index

    for sequence in sequences:
        if not isinstance(sequence, dict):
            continue
        project_item = sequence.get("project_item") or {}
        node_id = project_item.get("node_id")
        if not node_id:
            continue
        alias = f"sequence:{node_id}"
        index[alias] = {
            "alias": alias,
            "projectItemAlias": f"project-item:{node_id}",
            "name": sequence.get("name"),
            "videoTrackCount": len(sequence.get("video_tracks") or []),
            "audioTrackCount": len(sequence.get("audio_tracks") or []),
            "durationSeconds": sequence_snapshot_duration_seconds_from_export(sequence),
            "videoTracks": normalize_exported_tracks(sequence.get("video_tracks") or [], kind="video"),
            "audioTracks": normalize_exported_tracks(sequence.get("audio_tracks") or [], kind="audio"),
            "markers": [],
        }
    return index


def sequence_snapshot_duration_seconds_from_export(sequence: dict[str, Any]) -> float:
    duration = 0.0
    for track_key in ("video_tracks", "audio_tracks"):
        for track in sequence.get(track_key) or []:
            for clip in track.get("clips") or []:
                end_seconds = ((clip.get("end") or {}).get("seconds"))
                if isinstance(end_seconds, (int, float)):
                    duration = max(duration, float(end_seconds))
            for transition in track.get("transitions") or []:
                end_seconds = ((transition.get("end") or {}).get("seconds"))
                if isinstance(end_seconds, (int, float)):
                    duration = max(duration, float(end_seconds))
    return duration


def normalize_exported_tracks(tracks: list[dict[str, Any]], *, kind: str) -> list[dict[str, Any]]:
    normalized_tracks: list[dict[str, Any]] = []
    for index, track in enumerate(tracks):
        if not isinstance(track, dict):
            continue
        normalized_track = {
            "index": int(track.get("index", index) or 0),
            "clips": [],
            "transitions": [],
        }
        for clip in track.get("clips") or []:
            if not isinstance(clip, dict):
                continue
            node_id = clip.get("node_id")
            normalized_track["clips"].append(
                {
                    "alias": f"clip:{node_id}" if node_id else None,
                    "name": clip.get("name"),
                    "trackType": kind,
                    "trackIndex": normalized_track["index"],
                    "startTimeSeconds": ((clip.get("start") or {}).get("seconds")),
                    "endTimeSeconds": ((clip.get("end") or {}).get("seconds")),
                }
            )
        for transition in track.get("transitions") or []:
            if not isinstance(transition, dict):
                continue
            node_id = transition.get("node_id")
            normalized_track["transitions"].append(
                {
                    "alias": f"transition:{node_id}" if node_id else None,
                    "trackType": kind,
                    "trackIndex": normalized_track["index"],
                    "startTimeSeconds": ((transition.get("start") or {}).get("seconds")),
                    "endTimeSeconds": ((transition.get("end") or {}).get("seconds")),
                }
            )
        normalized_tracks.append(normalized_track)
    return normalized_tracks


def count_sequence_clips(sequence_snapshot: dict[str, Any]) -> int:
    total = 0
    for track in sequence_snapshot.get("videoTracks") or []:
        total += len(track.get("clips") or [])
    for track in sequence_snapshot.get("audioTracks") or []:
        total += len(track.get("clips") or [])
    return total


def sequence_snapshot_duration_seconds(sequence_snapshot: dict[str, Any]) -> float:
    duration = 0.0
    for track_key in ("videoTracks", "audioTracks"):
        for track in sequence_snapshot.get(track_key) or []:
            for clip in track.get("clips") or []:
                end_seconds = clip.get("endTimeSeconds")
                if isinstance(end_seconds, (int, float)):
                    duration = max(duration, float(end_seconds))
            for transition in track.get("transitions") or []:
                end_seconds = transition.get("endTimeSeconds")
                if isinstance(end_seconds, (int, float)):
                    duration = max(duration, float(end_seconds))
    explicit_duration = sequence_snapshot.get("durationSeconds")
    if isinstance(explicit_duration, (int, float)):
        duration = max(duration, float(explicit_duration))
    return duration


def find_sequence_snapshot(current_state: dict[str, Any], sequence_alias: str | None) -> dict[str, Any] | None:
    if not sequence_alias:
        return None
    for sequence in current_state.get("sequences") or []:
        if sequence.get("alias") == sequence_alias:
            return sequence
    return None


def normalize_time_range(
    start_seconds: float | None,
    end_seconds: float | None,
    *,
    duration_seconds: float | None = None,
    padding_seconds: float = 0.0,
) -> tuple[float, float] | None:
    if not isinstance(start_seconds, (int, float)) or not isinstance(end_seconds, (int, float)):
        return None
    start_value = float(start_seconds) - max(0.0, padding_seconds)
    end_value = float(end_seconds) + max(0.0, padding_seconds)
    if duration_seconds is not None:
        end_value = min(end_value, float(duration_seconds))
    start_value = max(0.0, start_value)
    if end_value <= start_value + RANGE_EPSILON_SECONDS:
        return None
    return start_value, end_value


def find_entity_range_in_sequence_snapshot(
    sequence_snapshot: dict[str, Any],
    entity_alias: str | None,
) -> tuple[float, float] | None:
    if not entity_alias:
        return None
    for track_key in ("videoTracks", "audioTracks"):
        for track in sequence_snapshot.get(track_key) or []:
            for clip in track.get("clips") or []:
                if clip.get("alias") == entity_alias:
                    return normalize_time_range(
                        clip.get("startTimeSeconds"),
                        clip.get("endTimeSeconds"),
                    )
            for transition in track.get("transitions") or []:
                if transition.get("alias") == entity_alias:
                    return normalize_time_range(
                        transition.get("startTimeSeconds"),
                        transition.get("endTimeSeconds"),
                    )
    return None


def compute_post_delete_effective_range(
    sequence_snapshot: dict[str, Any] | None,
    *,
    removed_entity_aliases: set[str] | None,
) -> tuple[float, float] | None:
    if not sequence_snapshot:
        return None
    removed = removed_entity_aliases or set()
    remaining_start: float | None = None
    remaining_end: float | None = None
    for track_key in ("videoTracks", "audioTracks"):
        for track in sequence_snapshot.get(track_key) or []:
            for clip in track.get("clips") or []:
                if clip.get("alias") in removed:
                    continue
                start_seconds = clip.get("startTimeSeconds")
                end_seconds = clip.get("endTimeSeconds")
                if not isinstance(start_seconds, (int, float)) or not isinstance(end_seconds, (int, float)):
                    continue
                if remaining_start is None or float(start_seconds) < remaining_start:
                    remaining_start = float(start_seconds)
                if remaining_end is None or float(end_seconds) > remaining_end:
                    remaining_end = float(end_seconds)
    if (
        remaining_start is None
        or remaining_end is None
        or remaining_end <= remaining_start + RANGE_EPSILON_SECONDS
    ):
        return None
    return remaining_start, remaining_end


def removed_entity_aliases_from_reverse_step(reverse_step: dict[str, Any]) -> set[str]:
    aliases = {
        alias
        for alias in (reverse_step.get("entityAlias"),)
        if isinstance(alias, str) and alias.strip()
    }
    head_call = (reverse_step.get("originalGtToolCalls") or [{}])[0]
    args = head_call.get("args") if isinstance(head_call, dict) else {}
    if isinstance(args, dict):
        for key in ("clipAlias", "linkedAudioClipAlias", "linkedVideoClipAlias"):
            alias = args.get(key)
            if isinstance(alias, str) and alias.strip():
                aliases.add(alias)
    return aliases


def count_sequence_clips_excluding(sequence_snapshot: dict[str, Any], removed_aliases: set[str]) -> int:
    total = 0
    for track_key in ("videoTracks", "audioTracks"):
        for track in sequence_snapshot.get(track_key) or []:
            for clip in track.get("clips") or []:
                if clip.get("alias") not in removed_aliases:
                    total += 1
    return total


def remove_entity_from_sequence_snapshot(
    sequence_snapshot: dict[str, Any] | None,
    *,
    entity_aliases: set[str] | None,
) -> None:
    if not sequence_snapshot or not entity_aliases:
        return
    for track_key, collection_key in (("videoTracks", "clips"), ("audioTracks", "clips")):
        for track in sequence_snapshot.get(track_key) or []:
            track[collection_key] = [
                clip for clip in (track.get(collection_key) or []) if clip.get("alias") not in entity_aliases
            ]
            track["transitions"] = [
                transition
                for transition in (track.get("transitions") or [])
                if transition.get("alias") not in entity_aliases
            ]


def intersect_time_ranges(
    left: tuple[float, float] | None,
    right: tuple[float, float] | None,
) -> tuple[float, float] | None:
    if left is None or right is None:
        return None
    start_value = max(float(left[0]), float(right[0]))
    end_value = min(float(left[1]), float(right[1]))
    if end_value <= start_value + RANGE_EPSILON_SECONDS:
        return None
    return start_value, end_value


def infer_range_from_head_call(
    head_tool: str | None,
    args: dict[str, Any],
) -> tuple[float, float] | None:
    if head_tool == "create_transition_from_snapshot":
        snapshot = args.get("snapshot") or {}
        return normalize_time_range(
            snapshot.get("startTimeSeconds"),
            snapshot.get("endTimeSeconds"),
        )
    if head_tool == "create_graphic_clip":
        start_seconds = args.get("startTimeSeconds")
        duration_seconds = args.get("durationSeconds")
        if isinstance(start_seconds, (int, float)) and isinstance(duration_seconds, (int, float)):
            return normalize_time_range(float(start_seconds), float(start_seconds) + float(duration_seconds))
    if head_tool == "create_clip_from_project_item":
        start_seconds = args.get("startTimeSeconds")
        if isinstance(start_seconds, (int, float)):
            if isinstance(args.get("durationSeconds"), (int, float)):
                end_seconds = float(start_seconds) + float(args["durationSeconds"])
                return normalize_time_range(float(start_seconds), end_seconds)
            if isinstance(args.get("sourceInSeconds"), (int, float)) and isinstance(args.get("sourceOutSeconds"), (int, float)):
                duration_seconds = float(args["sourceOutSeconds"]) - float(args["sourceInSeconds"])
                end_seconds = float(start_seconds) + max(0.0, duration_seconds)
                return normalize_time_range(float(start_seconds), end_seconds)
    return None


def annotate_reverse_steps_for_differential_render(
    reverse_steps: list[dict[str, Any]],
    *,
    padding_seconds: float,
    sequence_duration_by_alias: dict[str, float],
    exported_sequence_snapshot_by_alias: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    simulated_snapshots = copy.deepcopy(exported_sequence_snapshot_by_alias)

    for reverse_step in reverse_steps:
        sequence_alias = reverse_step.get("sequenceAlias")
        sequence_snapshot = simulated_snapshots.get(str(sequence_alias)) if sequence_alias else None
        reverse_step["currentSequenceSnapshotBeforeDelete"] = copy.deepcopy(sequence_snapshot)
        sequence_duration = float(sequence_duration_by_alias.get(str(sequence_alias), 0.0) or 0.0)
        if sequence_duration <= 0:
            sequence_duration = sequence_snapshot_duration_seconds(sequence_snapshot or {})
        reverse_step["currentSequenceDurationSeconds"] = sequence_duration

        head_call = (reverse_step.get("originalGtToolCalls") or [{}])[0]
        head_tool = head_call.get("tool")
        args = head_call.get("args") or {}

        impact_range = infer_range_from_head_call(head_tool, args)
        if impact_range is None and sequence_snapshot is not None:
            impact_range = find_entity_range_in_sequence_snapshot(sequence_snapshot, reverse_step.get("entityAlias"))
        if impact_range is not None:
            impact_range = normalize_time_range(
                impact_range[0],
                impact_range[1],
                padding_seconds=padding_seconds,
            )
        reverse_step["impactRangeStartSeconds"] = impact_range[0] if impact_range else None
        reverse_step["impactRangeEndSeconds"] = impact_range[1] if impact_range else None
        removed_aliases = removed_entity_aliases_from_reverse_step(reverse_step)
        reverse_step["removedEntityAliases"] = sorted(removed_aliases)
        post_delete_effective_range = compute_post_delete_effective_range(
            sequence_snapshot,
            removed_entity_aliases=removed_aliases,
        )
        reverse_step["postDeleteEffectiveStartSeconds"] = (
            post_delete_effective_range[0] if post_delete_effective_range else None
        )
        reverse_step["postDeleteEffectiveEndSeconds"] = (
            post_delete_effective_range[1] if post_delete_effective_range else None
        )

        # renderRange marks the timeline window affected by deleting this target clip.
        # exportRange is the part of that window that still overlaps remaining post-delete content
        # and therefore should actually be rendered from Premiere.
        render_range = impact_range
        export_range = intersect_time_ranges(impact_range, post_delete_effective_range)
        reverse_step["renderRangeStartSeconds"] = render_range[0] if render_range else None
        reverse_step["renderRangeEndSeconds"] = render_range[1] if render_range else None
        reverse_step["exportRangeStartSeconds"] = export_range[0] if export_range else None
        reverse_step["exportRangeEndSeconds"] = export_range[1] if export_range else None

        remove_entity_from_sequence_snapshot(
            simulated_snapshots.get(str(sequence_alias)) if sequence_alias else None,
            entity_aliases=removed_aliases,
        )

    return reverse_steps


def build_reverse_steps(steps_document: dict[str, Any]) -> list[dict[str, Any]]:
    original_steps = steps_document.get("steps") or []
    sequence_order = [item.get("sequenceAlias") for item in steps_document.get("sequenceBuildOrder") or [] if isinstance(item, dict)]
    order_rank = {alias: index for index, alias in enumerate(sequence_order)}

    grouped_steps: dict[str, list[dict[str, Any]]] = {}
    for forward_step in original_steps:
        sequence_alias = forward_step.get("sequenceAlias")
        if not sequence_alias:
            continue
        grouped_steps.setdefault(sequence_alias, []).append(forward_step)

    def reverse_delete_priority(forward_step: dict[str, Any]) -> tuple[int, int]:
        gt_calls = forward_step.get("gtToolCalls") or []
        head_call = gt_calls[0] if gt_calls else {}
        head_tool = head_call.get("tool")
        head_args = head_call.get("args") or {}
        track_type = str(
            head_args.get("trackType")
            or ("video" if head_tool == "create_graphic_clip" else "video")
        ).strip().lower()
        track_priority = 0 if track_type == "audio" else 1
        return (track_priority, -int(forward_step.get("index") or 0))

    ordered_forward_steps: list[dict[str, Any]] = []
    for sequence_alias in sorted(grouped_steps.keys(), key=lambda alias: order_rank.get(alias, -1), reverse=True):
        ordered_forward_steps.extend(
            sorted(grouped_steps[sequence_alias], key=reverse_delete_priority)
        )

    reverse_steps = []
    for reverse_index, forward_step in enumerate(ordered_forward_steps, start=1):
        reverse_steps.append(
            {
                "reverseIndex": reverse_index,
                "forwardStepIndex": forward_step.get("index"),
                "entityType": forward_step.get("entityType"),
                "entityAlias": forward_step.get("entityAlias"),
                "sequenceAlias": forward_step.get("sequenceAlias"),
                "sequenceName": forward_step.get("sequenceName"),
                "sourceAsset": copy.deepcopy(forward_step.get("sourceAsset")),
                "transitionContext": copy.deepcopy(forward_step.get("transitionContext")),
                "originalGtToolCalls": copy.deepcopy(forward_step.get("gtToolCalls")),
            }
        )
    return reverse_steps


def linked_clip_removal_specs(args: dict[str, Any]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    start_time = args.get("startTimeSeconds")
    if not isinstance(start_time, (int, float)):
        return specs

    linked_audio_alias = args.get("linkedAudioClipAlias")
    linked_audio_track_index = args.get("linkedAudioTrackIndex")
    if isinstance(linked_audio_alias, str) and linked_audio_alias.strip() and isinstance(linked_audio_track_index, (int, float)):
        specs.append(
            {
                "clipAlias": linked_audio_alias,
                "trackType": "audio",
                "trackIndex": linked_audio_track_index,
                "startTimeSeconds": start_time,
            }
        )

    linked_video_alias = args.get("linkedVideoClipAlias")
    linked_video_track_index = args.get("linkedVideoTrackIndex")
    if isinstance(linked_video_alias, str) and linked_video_alias.strip() and isinstance(linked_video_track_index, (int, float)):
        specs.append(
            {
                "clipAlias": linked_video_alias,
                "trackType": "video",
                "trackIndex": linked_video_track_index,
                "startTimeSeconds": start_time,
            }
        )
    return specs


def build_reverse_plan(
    *,
    input_path: Path,
    steps_document: dict[str, Any],
    reverse_steps: list[dict[str, Any]],
    selected_sequence: dict[str, Any],
    working_project_path: Path,
    renders_dir: Path,
    logs_dir: Path,
    case_log_dir: Path,
    preset_path: Path,
    render_ready_wait_seconds: float,
    post_export_settle_seconds: float,
    close_premiere_projects_before_run: bool,
    differential_render_enabled: bool,
    sequence_registration_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    tool_calls: list[dict[str, Any]] = []
    step_number = 1
    post_export_settle_seconds = max(0.0, post_export_settle_seconds)
    reverse_status_file = case_log_dir / "reverse.latest.status.json"
    reverse_step_log_file = case_log_dir / "reverse.latest.steps.jsonl"
    reverse_report_file = case_log_dir / "reverse.latest.report.json"

    first_tool = "open_existing_project" if close_premiere_projects_before_run else "bind_active_project"
    tool_calls.append(
        {
            "step": step_number,
            "tool": first_tool,
            "args": {"projectPath": str(working_project_path)},
        }
    )
    step_number += 1

    sequence_bindings: dict[str, dict[str, Any]] = {}
    for reverse_step in reverse_steps:
        if reverse_step.get("sequenceAlias"):
            alias = reverse_step["sequenceAlias"]
            sequence_bindings[alias] = copy.deepcopy(
                sequence_registration_index.get(alias)
                or {
                    "sequenceAlias": alias,
                    "sequenceName": reverse_step.get("sequenceName"),
                    "projectItemAlias": None,
                    "sequenceOrdinalByName": None,
                }
            )
    sequence_bindings[selected_sequence["alias"]] = copy.deepcopy(
        sequence_registration_index.get(selected_sequence["alias"])
        or {
            "sequenceAlias": selected_sequence["alias"],
            "sequenceName": selected_sequence.get("name"),
            "projectItemAlias": None,
            "sequenceOrdinalByName": None,
        }
    )

    for seq_alias, binding in sequence_bindings.items():
        tool_calls.append(
            {
                "step": step_number,
                "tool": "register_existing_sequence",
                "args": {
                    "sequenceAlias": seq_alias,
                    "sequenceName": binding.get("sequenceName"),
                    "projectItemAlias": binding.get("projectItemAlias"),
                    "sequenceOrdinalByName": binding.get("sequenceOrdinalByName"),
                },
            }
        )
        step_number += 1

    selected_sequence_alias = selected_sequence["alias"]
    selected_base_render_path = renders_dir / f"{sanitize_slug(selected_sequence_alias)}.base.raw.mp4"
    tool_calls.append(
        {
            "step": step_number,
            "tool": "activate_sequence",
            "args": {"sequenceAlias": selected_sequence_alias},
        }
    )
    step_number += 1
    tool_calls.append(
        {
            "step": step_number,
            "tool": "wait_seconds",
            "args": {"seconds": render_ready_wait_seconds},
        }
    )
    step_number += 1
    tool_calls.append(
        {
            "step": step_number,
            "tool": "export_sequence_video",
            "args": {
                "sequenceAlias": selected_sequence_alias,
                "outputFile": str(selected_base_render_path),
                "presetFile": str(preset_path),
                "exportFull": True,
            },
        }
    )
    step_number += 1
    if post_export_settle_seconds > 0:
        tool_calls.append(
            {
                "step": step_number,
                "tool": "wait_seconds",
                "args": {"seconds": post_export_settle_seconds},
            }
        )
        step_number += 1

    pre_emitted_base_export_paths: dict[str, Path] = {selected_sequence_alias: selected_base_render_path}
    emitted_base_export_for_sequence: set[str] = {selected_sequence_alias}
    pending_reverse_steps_since_save = 0

    for reverse_step in reverse_steps:
        head_call = (reverse_step.get("originalGtToolCalls") or [{}])[0]
        head_tool = head_call.get("tool")
        args = head_call.get("args") or {}
        render_path = renders_dir / f"reverse_step_{reverse_step['reverseIndex']:04d}.mp4"
        raw_render_path = renders_dir / f"reverse_step_{reverse_step['reverseIndex']:04d}.raw.mp4"
        reverse_step["exportSequenceAlias"] = reverse_step.get("sequenceAlias")
        reverse_step["exportSequenceName"] = reverse_step.get("sequenceName")
        current_sequence_snapshot = reverse_step.get("currentSequenceSnapshotBeforeDelete")
        remaining_clip_count = count_sequence_clips(current_sequence_snapshot or {})
        reverse_step["remainingClipCountBeforeStep"] = remaining_clip_count
        removed_aliases = set(reverse_step.get("removedEntityAliases") or [])
        if not removed_aliases:
            removed_aliases = removed_entity_aliases_from_reverse_step(reverse_step)
            reverse_step["removedEntityAliases"] = sorted(removed_aliases)
        reverse_step["remainingClipCountAfterStep"] = count_sequence_clips_excluding(
            current_sequence_snapshot or {},
            removed_aliases,
        )

        pre_emitted_base_render_path = pre_emitted_base_export_paths.pop(reverse_step["exportSequenceAlias"], None)
        if pre_emitted_base_render_path is not None:
            reverse_step["baseRenderVideoPath"] = str(pre_emitted_base_render_path)
        elif reverse_step["exportSequenceAlias"] not in emitted_base_export_for_sequence:
            base_render_path = renders_dir / f"{sanitize_slug(reverse_step['exportSequenceAlias'])}.base.raw.mp4"
            reverse_step["baseRenderVideoPath"] = str(base_render_path)
            tool_calls.append(
                {
                    "step": step_number,
                    "tool": "activate_sequence",
                    "args": {"sequenceAlias": reverse_step["exportSequenceAlias"]},
                }
            )
            step_number += 1
            tool_calls.append(
                {
                    "step": step_number,
                    "tool": "wait_seconds",
                    "args": {"seconds": render_ready_wait_seconds},
                }
            )
            step_number += 1
            tool_calls.append(
                {
                    "step": step_number,
                    "tool": "export_sequence_video",
                    "args": {
                        "sequenceAlias": reverse_step["exportSequenceAlias"],
                        "outputFile": str(base_render_path),
                        "presetFile": str(preset_path),
                        "exportFull": True,
                    },
                }
            )
            step_number += 1
            if post_export_settle_seconds > 0:
                tool_calls.append(
                    {
                        "step": step_number,
                        "tool": "wait_seconds",
                        "args": {"seconds": post_export_settle_seconds},
                    }
                )
                step_number += 1
            emitted_base_export_for_sequence.add(reverse_step["exportSequenceAlias"])
        else:
            reverse_step["baseRenderVideoPath"] = None

        reverse_step["renderVideoPath"] = str(render_path)
        if head_tool == "create_transition_from_snapshot":
            tool_calls.append(
                {
                    "step": step_number,
                    "tool": "remove_transition_from_snapshot",
                    "args": {
                        "transitionAlias": reverse_step.get("entityAlias"),
                        "sequenceAlias": args.get("sequenceAlias"),
                        "trackType": args.get("trackType"),
                        "trackIndex": args.get("trackIndex"),
                        "nearTimeSeconds": args.get("nearTimeSeconds"),
                    },
                }
            )
            step_number += 1
        else:
            tool_calls.append(
                {
                    "step": step_number,
                    "tool": "remove_clip_from_sequence",
                    "args": {
                        "clipAlias": args.get("clipAlias"),
                        "sequenceAlias": args.get("sequenceAlias"),
                        "trackType": args.get("trackType", "video" if head_tool == "create_graphic_clip" else "video"),
                        "trackIndex": args.get("trackIndex"),
                        "startTimeSeconds": args.get("startTimeSeconds"),
                        "projectItemAlias": args.get("projectItemAlias"),
                        "name": args.get("name"),
                        "ripple": False,
                    },
                }
            )
            step_number += 1
            for linked_spec in linked_clip_removal_specs(args):
                if linked_spec.get("clipAlias") == args.get("clipAlias"):
                    continue
                tool_calls.append(
                    {
                        "step": step_number,
                        "tool": "remove_clip_from_sequence",
                        "args": {
                            "clipAlias": linked_spec.get("clipAlias"),
                            "sequenceAlias": args.get("sequenceAlias"),
                            "trackType": linked_spec.get("trackType"),
                            "trackIndex": linked_spec.get("trackIndex"),
                            "startTimeSeconds": linked_spec.get("startTimeSeconds"),
                            "projectItemAlias": args.get("projectItemAlias"),
                            "name": args.get("name"),
                            "ripple": False,
                            "allowMissing": True,
                            "linkedRemoval": True,
                        },
                    }
                )
                step_number += 1

        pending_reverse_steps_since_save += 1
        if pending_reverse_steps_since_save >= DEFAULT_SAVE_PROJECT_EVERY_STEPS:
            tool_calls.append({"step": step_number, "tool": "save_project", "args": {}})
            step_number += 1
            pending_reverse_steps_since_save = 0

        tool_calls.append(
            {
                "step": step_number,
                "tool": "activate_sequence",
                "args": {"sequenceAlias": reverse_step["exportSequenceAlias"]},
            }
        )
        step_number += 1
        tool_calls.append(
            {
                "step": step_number,
                "tool": "wait_seconds",
                "args": {"seconds": render_ready_wait_seconds},
            }
        )
        step_number += 1
        if remaining_clip_count > 0:
            render_range_start = reverse_step.get("renderRangeStartSeconds")
            render_range_end = reverse_step.get("renderRangeEndSeconds")
            export_range_start = reverse_step.get("exportRangeStartSeconds")
            export_range_end = reverse_step.get("exportRangeEndSeconds")
            sequence_duration = float(reverse_step.get("currentSequenceDurationSeconds") or 0.0)
            has_post_delete_effective_range = (
                isinstance(reverse_step.get("postDeleteEffectiveStartSeconds"), (int, float))
                and isinstance(reverse_step.get("postDeleteEffectiveEndSeconds"), (int, float))
                and float(reverse_step.get("postDeleteEffectiveEndSeconds"))
                > float(reverse_step.get("postDeleteEffectiveStartSeconds")) + RANGE_EPSILON_SECONDS
            )
            has_export_range = (
                isinstance(export_range_start, (int, float))
                and isinstance(export_range_end, (int, float))
                and float(export_range_end) > float(export_range_start) + RANGE_EPSILON_SECONDS
            )
            export_range_covers_full_sequence = (
                has_export_range
                and sequence_duration > 0
                and abs(float(export_range_start)) <= RANGE_EPSILON_SECONDS
                and abs(float(export_range_end) - float(sequence_duration)) <= RANGE_EPSILON_SECONDS
            )
            use_differential_render = (
                differential_render_enabled
                and has_export_range
                and not export_range_covers_full_sequence
            )
            has_post_delete_effective_range = (
                isinstance(reverse_step.get("postDeleteEffectiveStartSeconds"), (int, float))
                and isinstance(reverse_step.get("postDeleteEffectiveEndSeconds"), (int, float))
                and float(reverse_step.get("postDeleteEffectiveEndSeconds"))
                > float(reverse_step.get("postDeleteEffectiveStartSeconds")) + RANGE_EPSILON_SECONDS
            )
            reverse_step["rawRenderVideoPath"] = str(raw_render_path)
            if not has_post_delete_effective_range:
                reverse_step["renderMode"] = "synthetic_empty"
                reverse_step["rawRenderVideoPath"] = None
            elif use_differential_render:
                tool_calls.append(
                    {
                        "step": step_number,
                        "tool": "set_sequence_in_out",
                        "args": {
                            "sequenceAlias": reverse_step["exportSequenceAlias"],
                            "inPointSeconds": float(export_range_start),
                            "outPointSeconds": float(export_range_end),
                        },
                    }
                )
                step_number += 1
                tool_calls.append(
                    {
                        "step": step_number,
                        "tool": "export_sequence_video",
                        "args": {
                            "sequenceAlias": reverse_step["exportSequenceAlias"],
                            "outputFile": str(raw_render_path),
                            "presetFile": str(preset_path),
                            "exportFull": False,
                        },
                    }
                )
                reverse_step["renderMode"] = "uxp_export_partial"
                step_number += 1
                if post_export_settle_seconds > 0:
                    tool_calls.append(
                        {
                            "step": step_number,
                            "tool": "wait_seconds",
                            "args": {"seconds": post_export_settle_seconds},
                        }
                    )
                    step_number += 1
            elif differential_render_enabled and not has_export_range:
                reverse_step["renderMode"] = "uxp_export_partial_empty"
                reverse_step["rawRenderVideoPath"] = None
            else:
                tool_calls.append(
                    {
                        "step": step_number,
                        "tool": "export_sequence_video",
                        "args": {
                            "sequenceAlias": reverse_step["exportSequenceAlias"],
                            "outputFile": str(raw_render_path),
                            "presetFile": str(preset_path),
                            "exportFull": True,
                        },
                    }
                )
                reverse_step["renderMode"] = "uxp_export_full"
                step_number += 1
                if post_export_settle_seconds > 0:
                    tool_calls.append(
                        {
                            "step": step_number,
                            "tool": "wait_seconds",
                            "args": {"seconds": post_export_settle_seconds},
                        }
                    )
                    step_number += 1
        else:
            reverse_step["renderMode"] = "synthetic_empty"
            reverse_step["rawRenderVideoPath"] = None

    if pending_reverse_steps_since_save > 0:
        tool_calls.append({"step": step_number, "tool": "save_project", "args": {}})
        step_number += 1

    return {
        "version": 3,
        "mode": "reverse_delete_export_in_one_uxp",
        "project": {
            "name": input_path.name,
            "sourceProjectPath": str(input_path),
        },
        "sourceJsonPath": str(input_path),
        "targetProjectPath": str(working_project_path),
        "toolCalls": tool_calls,
        "automation": {
            "resetPremiereStateBeforeRun": close_premiere_projects_before_run,
            "statusFilePath": str(reverse_status_file),
            "toolStepLogPath": str(reverse_step_log_file),
            "toolReportPath": str(reverse_report_file),
            "videoOutputPath": str(
                next(
                    (
                        Path(step["rawRenderVideoPath"])
                        for step in reversed(reverse_steps)
                        if step.get("renderMode") in {"uxp_export_full", "uxp_export_partial"} and step.get("rawRenderVideoPath")
                    ),
                    renders_dir / "last.mp4",
                )
            ) if reverse_steps else "",
            "selectedSequenceAlias": selected_sequence["alias"],
            "selectedSequenceName": selected_sequence.get("name"),
            "selectedSequenceBaseRenderVideoPath": str(selected_base_render_path),
            "presetFile": str(preset_path),
        },
        "selectedSequence": copy.deepcopy(selected_sequence),
        "selectedSequenceBaseRenderVideoPath": str(selected_base_render_path),
        "reverseSteps": reverse_steps,
        "sequenceBuildOrder": copy.deepcopy(steps_document.get("sequenceBuildOrder") or []),
    }


def main() -> int:
    script_started_at = time.time()
    args = parse_args()
    defer_compose_to_headless = not bool(args.compose_locally)
    script_dir = Path(__file__).resolve().parent
    python_executable = sys.executable or "python3"

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input .prproj not found: {input_path}")

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else input_path.with_suffix("").with_name(f"{input_path.stem}.reverse-steps")
    )
    run_id = time.strftime("%Y%m%d%H%M%S")
    ensure_output_dir(output_dir, args.overwrite)

    exported_json_path = output_dir / f"{input_path.stem}.json"
    tool_calls_path = output_dir / f"{input_path.stem}.tool_calls.json"
    steps_path = output_dir / f"{input_path.stem}.tool_calls.steps.json"
    working_project_path = input_path
    preset_path = output_dir / "qwen_reverse_lowres.epr"
    renders_dir = output_dir / "renders"
    logs_dir = output_dir / "logs"
    case_log_dir = Path(args.case_log_dir).expanduser().resolve() if args.case_log_dir else logs_dir
    plugin_dir = output_dir / "uxp-plugin"
    reverse_plan_path = output_dir / f"{input_path.stem}.reverse.tool_calls.json"
    manifest_path = output_dir / "reverse_pipeline_manifest.json"
    headless_compose_manifest_path = output_dir / "headless_compose_manifest.json"
    reverse_status_file = case_log_dir / "reverse.latest.status.json"
    reverse_step_log_file = case_log_dir / "reverse.latest.steps.jsonl"
    reverse_report_file = case_log_dir / "reverse.latest.report.json"
    udt_loader_log_file = case_log_dir / "udt_plugin_loader.log"
    open_panel_log_file = case_log_dir / "open_premiere_uxp_panel.log"
    track_unlock_log_path = logs_dir / "track_unlock.json"
    preview_render_patch_log_path = logs_dir / "preview_render_media_patch.json"

    renders_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    case_log_dir.mkdir(parents=True, exist_ok=True)
    fail_if_premiere_crash_report_window_visible(
        premiere_app_name=args.premiere_app_name,
        case_log_dir=case_log_dir,
        label="preflight",
    )

    close_premiere_projects_before_run = (
        bool(args.close_premiere_projects_before_run)
        and not args.no_close_premiere_projects_before_run
    )

    if args.restart_premiere:
        restart_app_to_clean_state(args.premiere_app_name)

    if args.patch_media_paths:
        working_project_path = input_path.with_name(f"{input_path.stem}.reverse_working.prproj")
        shutil.copy2(input_path, working_project_path)
        run_step(
            "patch_prproj_media_paths",
            [
                python_executable,
                str(script_dir / "patch_prproj_media_paths.py"),
                str(working_project_path),
                "--search-root",
                str(input_path.parent),
            ],
            script_dir,
            timeout_seconds=120.0,
        )
        track_unlock = unlock_prproj_track_locks(working_project_path)
    else:
        unlocked_project_path = input_path.with_name(f"{input_path.stem}.unlocked.prproj")
        track_unlock = unlock_prproj_track_locks(input_path, unlocked_project_path)
        if track_unlock["removedIsLockedTagCount"] > 0:
            working_project_path = Path(track_unlock["output"]).expanduser().resolve()

    write_json(track_unlock_log_path, track_unlock, indent=args.indent)
    if track_unlock["removedIsLockedTagCount"] > 0:
        print(
            "[track_unlock] removed "
            f"{track_unlock['removedIsLockedTagCount']} locked-track flags -> {track_unlock['output']}"
        )

    preview_render_patch = patch_preview_render_media_paths(working_project_path, output_dir)
    write_json(preview_render_patch_log_path, preview_render_patch, indent=args.indent)
    if preview_render_patch["replacementCount"] > 0:
        working_project_path = Path(preview_render_patch["output"]).expanduser().resolve()
        print(
            "[preview_render_patch] replaced "
            f"{preview_render_patch['replacementCount']} preview media refs -> {working_project_path}"
        )

    conversion_log_path = logs_dir / "premiere_prepare.json"
    conversion_completed = run_command_capture(
        "ensure_premiere_project_converted",
        [
            python_executable,
            str(script_dir / "ensure_premiere_project_converted.py"),
            str(working_project_path),
            "--app-name",
            args.premiere_app_name,
            "--timeout-seconds",
            str(args.project_open_timeout_seconds),
            "--converted-name",
            f"{input_path.stem}_converted",
            "--log-json",
            str(conversion_log_path),
        ],
        script_dir,
        premiere_app_name=args.premiere_app_name,
        case_log_dir=case_log_dir,
    )
    if conversion_completed.returncode != 0:
        stderr_tail = _tail_output(conversion_completed.stderr)
        stdout_tail = _tail_output(conversion_completed.stdout)
        if stderr_tail:
            print(f"[error] ensure_premiere_project_converted stderr:\n{stderr_tail}", file=sys.stderr)
        elif stdout_tail:
            print(f"[error] ensure_premiere_project_converted stdout:\n{stdout_tail}", file=sys.stderr)
        raise subprocess.CalledProcessError(
            conversion_completed.returncode,
            conversion_completed.args,
            output=conversion_completed.stdout,
            stderr=conversion_completed.stderr,
        )
    converted_project_output = conversion_completed.stdout.strip()
    if converted_project_output:
        working_project_path = Path(converted_project_output).expanduser().resolve()
    analysis_input_path = working_project_path

    run_step(
        "1/4 prproj_to_json",
        [python_executable, str(script_dir / "prproj_to_json.py"), str(analysis_input_path), "--output", str(exported_json_path)],
        script_dir,
    )

    manual_asset_manifest_path = None
    if not args.skip_manual_asset_insertion and (args.manual_asset_bank_root or args.manual_asset_manifest):
        manual_asset_output_dir = output_dir / "manual-asset-insertion"
        manual_asset_command = [
            python_executable,
            str(script_dir / "insert_manual_assets_into_empty_sequences.py"),
            str(exported_json_path),
            "--project-path",
            str(working_project_path),
            "--asset-bank-root",
            str(
                Path(args.manual_asset_bank_root).expanduser().resolve()
                if args.manual_asset_bank_root
                else Path(args.manual_asset_manifest).expanduser().resolve().parent
            ),
            "--output-dir",
            str(manual_asset_output_dir),
            "--case-log-dir",
            str(case_log_dir),
            "--case-id",
            args.motionarray_case_id,
            "--item-tags",
            args.motionarray_item_tags,
            "--item-details",
            args.motionarray_item_details,
            "--item-url",
            args.motionarray_item_url,
            "--max-slots",
            str(max(0, args.manual_asset_max_slots)),
            "--premiere-app-name",
            args.premiere_app_name,
            "--udt-app-name",
            args.udt_app_name,
            "--timeout-seconds",
            str(args.project_open_timeout_seconds),
            "--udt-timeout-seconds",
            str(args.udt_timeout_seconds),
            "--udt-connect-attempts",
            str(max(1, args.udt_connect_attempts)),
            "--udt-connect-retry-delay-seconds",
            str(max(0.0, args.udt_connect_retry_delay_seconds)),
            "--panel-timeout-seconds",
            str(max(5, min(args.panel_timeout_seconds, DEFAULT_PANEL_TIMEOUT_SECONDS))),
            "--indent",
            str(args.indent),
            *(
                ["--asset-manifest", str(Path(args.manual_asset_manifest).expanduser().resolve())]
                if args.manual_asset_manifest
                else []
            ),
            *(
                ["--udt-service-port", str(args.udt_service_port)]
                if args.udt_service_port
                else []
            ),
            *(
                ["--host-version-prefix", args.host_version_prefix]
                if args.host_version_prefix
                else []
            ),
        ]
        manual_asset_insert_succeeded = False
        try:
            manual_asset_insert_started_at = time.time() - 1.0
            run_step(
                "1.25/4 insert_manual_assets_into_empty_sequences",
                manual_asset_command,
                script_dir,
                premiere_app_name=args.premiere_app_name,
                case_log_dir=case_log_dir,
            )
            manual_asset_manifest_path = manual_asset_output_dir / "insert_manual_assets_manifest.json"
            manual_asset_manifest = load_json(manual_asset_manifest_path) if manual_asset_manifest_path.is_file() else {}
            manual_asset_insert_succeeded = manual_asset_manifest.get("status") == "completed"
        except CalledProcessError:
            print("[warn] insert_manual_assets_into_empty_sequences failed; continuing without manual visual insertion.")
            manual_asset_manifest_path = manual_asset_output_dir / "insert_manual_assets_manifest.json"
        if manual_asset_insert_succeeded:
            saved_project_path = latest_saved_project_variant(
                working_project_path,
                since_timestamp=manual_asset_insert_started_at,
            )
            if saved_project_path != working_project_path:
                print(f"[manual-assets] using Premiere-saved project variant: {saved_project_path}")
                working_project_path = saved_project_path
                analysis_input_path = saved_project_path
            run_step(
                "1.35/4 prproj_to_json_after_manual_assets",
                [
                    python_executable,
                    str(script_dir / "prproj_to_json.py"),
                    str(analysis_input_path),
                    "--output",
                    str(exported_json_path),
                ],
                script_dir,
            )

    music_manifest_path = None
    if not args.skip_music_insertion and (args.music_root or args.music_file):
        music_output_dir = output_dir / "music-insertion"
        music_command = [
            python_executable,
                str(script_dir / "insert_music_into_empty_audio_sequences.py"),
                str(exported_json_path),
                "--project-path",
                str(working_project_path),
                "--music-root",
                str(Path(args.music_root).expanduser().resolve() if args.music_root else Path(args.music_file).expanduser().resolve().parent),
                "--output-dir",
                str(music_output_dir),
                "--case-log-dir",
                str(case_log_dir),
                "--premiere-app-name",
                args.premiere_app_name,
            "--udt-app-name",
            args.udt_app_name,
            "--timeout-seconds",
            str(args.project_open_timeout_seconds),
            "--udt-timeout-seconds",
            str(args.udt_timeout_seconds),
            "--udt-connect-attempts",
            str(max(1, args.udt_connect_attempts)),
            "--udt-connect-retry-delay-seconds",
            str(max(0.0, args.udt_connect_retry_delay_seconds)),
            "--panel-timeout-seconds",
            str(max(5, min(args.panel_timeout_seconds, DEFAULT_PANEL_TIMEOUT_SECONDS))),
            "--indent",
            str(args.indent),
            *(
                ["--music-file", str(Path(args.music_file).expanduser().resolve())]
                if args.music_file
                else []
            ),
            *(
                ["--sequence-name", args.music_sequence_name]
                if args.music_sequence_name
                else []
            ),
            *(
                ["--sequence-alias", args.music_sequence_alias]
                if args.music_sequence_alias
                else []
            ),
            *(["--force"] if args.force_music_insertion else []),
            *(
                ["--udt-service-port", str(args.udt_service_port)]
                if args.udt_service_port
                else []
            ),
            *(
                ["--host-version-prefix", args.host_version_prefix]
                if args.host_version_prefix
                else []
            ),
        ]
        music_insert_succeeded = False
        try:
            music_insert_started_at = time.time() - 1.0
            run_step(
                "1.5/4 insert_music_into_empty_audio_sequences",
                music_command,
                script_dir,
                premiere_app_name=args.premiere_app_name,
                case_log_dir=case_log_dir,
            )
            music_manifest_path = music_output_dir / "insert_music_manifest.json"
            music_manifest = load_json(music_manifest_path) if music_manifest_path.is_file() else {}
            music_insert_succeeded = music_manifest.get("status") == "completed"
        except CalledProcessError:
            print("[warn] insert_music_into_empty_audio_sequences failed; continuing with --skip-music-insertion fallback.")
            music_manifest_path = music_output_dir / "insert_music_manifest.json"
        if music_insert_succeeded:
            saved_project_path = latest_saved_project_variant(
                working_project_path,
                since_timestamp=music_insert_started_at,
            )
            if saved_project_path != working_project_path:
                print(f"[music] using Premiere-saved project variant: {saved_project_path}")
                working_project_path = saved_project_path
                analysis_input_path = saved_project_path
            run_step(
                "1.6/4 prproj_to_json_after_music",
                [
                    python_executable,
                    str(script_dir / "prproj_to_json.py"),
                    str(analysis_input_path),
                    "--output",
                    str(exported_json_path),
                ],
                script_dir,
            )
    run_step(
        "2/4 generate_synthetic_assets",
        [
            python_executable,
            str(script_dir / "generate_synthetic_assets.py"),
            str(exported_json_path),
            "--output-dir",
            str(output_dir / f"{input_path.stem}.synthetic-assets"),
        ],
        script_dir,
    )
    run_step(
        "3/4 json_to_tool_calls",
        [
            python_executable,
            str(script_dir / "json_to_tool_calls.py"),
            str(exported_json_path),
            "--output",
            str(tool_calls_path),
            "--target-project",
            str(output_dir / f"{input_path.stem}.metadata_dummy.prproj"),
            "--graphic-artifacts-dir",
            str(output_dir / f"{input_path.stem}.graphic-assets"),
            "--synthetic-assets-dir",
            str(output_dir / f"{input_path.stem}.synthetic-assets"),
            "--indent",
            str(args.indent),
        ],
        script_dir,
    )
    run_step(
        "4/4 tool_calls_to_steps",
        [
            python_executable,
            str(script_dir / "tool_calls_to_steps.py"),
            str(tool_calls_path),
            "--output",
            str(steps_path),
            "--indent",
            str(args.indent),
        ],
        script_dir,
    )

    tool_plan = load_json(tool_calls_path)
    steps_document = load_json(steps_path)
    exported_json = load_json(exported_json_path)
    selected_sequence = select_export_sequence(
        tool_plan,
        override_alias=args.sequence_alias,
        override_name=args.sequence_name,
    )

    source_width, source_height = extract_sequence_dimensions(
        exported_json,
        selected_sequence.get("name"),
        default_width=args.default_width,
        default_height=args.default_height,
    )
    sequence_duration_by_alias = build_exported_sequence_duration_index(exported_json)
    sequence_registration_index = build_sequence_registration_index(exported_json)
    exported_sequence_snapshot_by_alias = build_exported_sequence_snapshot_index(exported_json)
    scaled_width, scaled_height = compute_scaled_dimensions(source_width, source_height, args.max_pixels)

    run_step(
        "preset create_lowres_h264_preset",
        [
            python_executable,
            str(script_dir / "create_lowres_h264_preset.py"),
            "--output",
            str(preset_path),
            "--width",
            str(scaled_width),
            "--height",
            str(scaled_height),
            "--preset-name",
            f"{input_path.stem} Reverse Lowres {scaled_width}x{scaled_height}",
        ],
        script_dir,
    )

    differential_render_enabled = not args.disable_differential_render
    reverse_steps = build_reverse_steps(steps_document)
    annotate_reverse_steps_for_differential_render(
        reverse_steps,
        padding_seconds=max(0.0, args.differential_padding_seconds),
        sequence_duration_by_alias=sequence_duration_by_alias,
        exported_sequence_snapshot_by_alias=exported_sequence_snapshot_by_alias,
    )
    reverse_plan = build_reverse_plan(
        input_path=analysis_input_path,
        steps_document=steps_document,
        reverse_steps=reverse_steps,
        selected_sequence=selected_sequence,
        working_project_path=working_project_path,
        renders_dir=renders_dir,
        logs_dir=logs_dir,
        case_log_dir=case_log_dir,
        preset_path=preset_path,
        render_ready_wait_seconds=args.render_ready_wait_seconds,
        post_export_settle_seconds=args.post_export_settle_seconds,
        close_premiere_projects_before_run=close_premiere_projects_before_run,
        differential_render_enabled=differential_render_enabled,
        sequence_registration_index=sequence_registration_index,
    )
    write_json(reverse_plan_path, reverse_plan, indent=args.indent)

    reverse_plugin_id = f"org.prproducer.premiere.reverse.{sanitize_slug(output_dir.name)}.{run_id}"
    run_step(
        "plugin tool_calls_to_uxp_plugin",
        [
            python_executable,
            str(script_dir / "tool_calls_to_uxp_plugin.py"),
            str(reverse_plan_path),
            "--output-dir",
            str(plugin_dir),
            "--overwrite",
            "--plugin-id",
            reverse_plugin_id,
            "--plugin-name",
            f"{input_path.stem} Reverse Step Runner {run_id}",
            "--entrypoint-label",
            f"{input_path.stem} Reverse Step Runner {run_id}",
            "--min-version",
            "25.6.0",
            "--indent",
            str(args.indent),
        ],
        script_dir,
    )

    manifest = {
        "inputPrproj": str(input_path),
        "analysisPrproj": str(analysis_input_path),
        "workingProject": str(working_project_path),
        "workingProjectCopy": str(working_project_path)
        if args.patch_media_paths or track_unlock.get("createdWorkingCopy") or preview_render_patch.get("createdWorkingCopy")
        else None,
        "premierePrepareLog": str(conversion_log_path),
        "trackUnlockLog": str(track_unlock_log_path),
        "trackUnlock": track_unlock,
        "previewRenderMediaPatchLog": str(preview_render_patch_log_path),
        "previewRenderMediaPatch": preview_render_patch,
        "manualAssetInsertionManifest": str(manual_asset_manifest_path) if manual_asset_manifest_path else None,
        "musicInsertionManifest": str(music_manifest_path) if music_manifest_path else None,
        "exportedJson": str(exported_json_path),
        "toolCalls": str(tool_calls_path),
        "steps": str(steps_path),
        "reverseToolCalls": str(reverse_plan_path),
        "uxpPluginDirectory": str(plugin_dir),
        "uxpPluginId": reverse_plugin_id,
        "presetFile": str(preset_path),
        "selectedSequence": selected_sequence,
        "selectedSequenceBaseRenderVideoPath": reverse_plan.get("selectedSequenceBaseRenderVideoPath"),
        "lowresSize": {
            "sourceWidth": source_width,
            "sourceHeight": source_height,
            "outputWidth": scaled_width,
            "outputHeight": scaled_height,
            "maxPixels": args.max_pixels,
        },
        "renderReadyWaitSeconds": args.render_ready_wait_seconds,
        "postExportSettleSeconds": args.post_export_settle_seconds,
        "differentialRender": {
            "enabled": differential_render_enabled,
            "paddingSeconds": max(0.0, args.differential_padding_seconds),
            "deferComposeToHeadless": defer_compose_to_headless,
        },
        "mediaPathPatch": {
            "enabled": bool(args.patch_media_paths),
        },
        "premiereStateReset": {
            "restartPremiere": bool(args.restart_premiere),
            "closeProjectsBeforeUxPRun": close_premiere_projects_before_run,
        },
        "udtStateReset": {
            "restartUdt": bool(args.restart_udt),
            "unloadKnownPluginsBeforeLoad": not args.no_unload_udt_plugins,
        },
        "reverseStepCount": len(reverse_steps),
        "reverseSteps": [
            {
                "reverseIndex": step["reverseIndex"],
                "entityAlias": step.get("entityAlias"),
                "sequenceAlias": step.get("sequenceAlias"),
                "sequenceName": step.get("sequenceName"),
                "exportSequenceAlias": step.get("exportSequenceAlias"),
                "exportSequenceName": step.get("exportSequenceName"),
                "removedEntityAliases": step.get("removedEntityAliases"),
                "remainingClipCountBeforeStep": step.get("remainingClipCountBeforeStep"),
                "remainingClipCountAfterStep": step.get("remainingClipCountAfterStep"),
                "impactRangeStartSeconds": step.get("impactRangeStartSeconds"),
                "impactRangeEndSeconds": step.get("impactRangeEndSeconds"),
                "renderRangeStartSeconds": step.get("renderRangeStartSeconds"),
                "renderRangeEndSeconds": step.get("renderRangeEndSeconds"),
                "postDeleteEffectiveStartSeconds": step.get("postDeleteEffectiveStartSeconds"),
                "postDeleteEffectiveEndSeconds": step.get("postDeleteEffectiveEndSeconds"),
                "exportRangeStartSeconds": step.get("exportRangeStartSeconds"),
                "exportRangeEndSeconds": step.get("exportRangeEndSeconds"),
                "renderMode": step.get("renderMode"),
                "baseRenderVideoPath": step.get("baseRenderVideoPath"),
                "rawRenderVideoPath": step.get("rawRenderVideoPath"),
                "rawRenderDurationSeconds": step.get("rawRenderDurationSeconds"),
                "rawUseStartSeconds": step.get("rawUseStartSeconds"),
                "rawUseEndSeconds": step.get("rawUseEndSeconds"),
                "renderVideoPath": step.get("renderVideoPath"),
            }
            for step in reverse_steps
        ],
    }
    write_json(manifest_path, manifest, indent=args.indent)

    if args.prepare_only:
        manifest["runTiming"] = {
            "startedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(script_started_at)),
            "finishedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "durationSeconds": round(time.time() - script_started_at, 3),
        }
        write_json(manifest_path, manifest, indent=args.indent)
        print("[done] prepare-only mode enabled; one-UXP reverse export plan was generated.")
        return 0

    if args.restart_udt:
        quit_app(args.udt_app_name)
        time.sleep(1.5)

    for render_file in renders_dir.glob("*.mp4"):
        render_file.unlink()
    preserved_log_paths = {conversion_log_path, track_unlock_log_path, preview_render_patch_log_path}
    for log_file in logs_dir.glob("*"):
        if log_file.is_file() and log_file not in preserved_log_paths:
            log_file.unlink()
    clear_reverse_latest_logs(case_log_dir)

    open_app(args.udt_app_name)
    time.sleep(max(0.0, args.app_open_settle_seconds))
    fail_if_premiere_crash_report_window_visible(
        premiere_app_name=args.premiere_app_name,
        case_log_dir=case_log_dir,
        label="open_udt",
    )
    open_app(args.premiere_app_name)
    time.sleep(max(0.0, args.app_open_settle_seconds))
    fail_if_premiere_crash_report_window_visible(
        premiere_app_name=args.premiere_app_name,
        case_log_dir=case_log_dir,
        label="open_premiere",
    )

    modal_watcher = subprocess.Popen(
        [
            python_executable,
            str(script_dir / "dismiss_premiere_modals.py"),
            "--app-name",
            args.premiere_app_name,
            "--timeout-seconds",
            str(max(30, min(args.timeout_seconds, 300))),
        ],
        cwd=str(script_dir),
    )

    try:
        panel_label = load_plugin_panel_label(plugin_dir)
        last_render_path = next(
            (
                step.get("rawRenderVideoPath")
                for step in reversed(reverse_steps)
                if step.get("renderMode") in {"uxp_export_full", "uxp_export_partial"} and step.get("rawRenderVideoPath")
            ),
            None,
        )
        if last_render_path is None:
            manifest["finalStatus"] = {
                "stage": "completed_without_exports",
                "message": "No reverse step required video export because each target sequence was empty after deletion.",
            }
            manifest["runTiming"] = {
                "startedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(script_started_at)),
                "finishedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "durationSeconds": round(time.time() - script_started_at, 3),
            }
            write_json(manifest_path, manifest, indent=args.indent)
            print("[done] reverse plan completed; no non-empty sequence remained to export.")
            return 0

        last_render = Path(last_render_path)
        export_output_path_by_step = {
            int(call.get("step")): Path(str((call.get("args") or {}).get("outputFile"))).expanduser().resolve()
            for call in (reverse_plan.get("toolCalls") or [])
            if call.get("tool") == "export_sequence_video"
            and isinstance((call.get("args") or {}).get("outputFile"), str)
            and str((call.get("args") or {}).get("outputFile")).strip()
        }

        def run_uxp_flow() -> float:
            run_step_with_retry(
                "execute udt_plugin_loader",
                [
                    python_executable,
                    str(script_dir / "udt_plugin_loader.py"),
                    str(plugin_dir),
                    "--open-devtools",
                    "--devtools-app-name",
                    args.udt_app_name,
                    "--timeout-seconds",
                    str(args.udt_timeout_seconds),
                    *([] if args.no_unload_udt_plugins else ["--unload-known-before-load"]),
                    *(
                        ["--service-port", str(args.udt_service_port)]
                        if args.udt_service_port
                        else []
                    ),
                    *(
                        ["--host-version-prefix", args.host_version_prefix]
                        if args.host_version_prefix
                        else []
                    ),
                ],
                script_dir,
                attempts=max(1, args.udt_connect_attempts),
                retry_wait_seconds=max(0.0, args.udt_connect_retry_delay_seconds),
                premiere_app_name=args.premiere_app_name,
                case_log_dir=case_log_dir,
                command_log_path=udt_loader_log_file,
            )
            wait_started_at_local = time.time()
            panel_opened = run_step_allow_failure(
                "execute open_premiere_uxp_panel",
                [
                    python_executable,
                    str(script_dir / "open_premiere_uxp_panel.py"),
                    panel_label,
                    "--app-name",
                    args.premiere_app_name,
                    "--timeout-seconds",
                    str(max(5, min(args.panel_timeout_seconds, DEFAULT_PANEL_TIMEOUT_SECONDS))),
                    "--post-open-click-x",
                    "825",
                    "--post-open-click-y",
                    "417",
                ],
                script_dir,
                premiere_app_name=args.premiere_app_name,
                case_log_dir=case_log_dir,
                command_log_path=open_panel_log_file,
            )
            if not panel_opened and not wait_for_any_render_file(renders_dir):
                raise RuntimeError("Opening the Premiere UXP panel failed and no render output appeared.")
            return wait_started_at_local

        wait_started_at = run_uxp_flow()
        sequence_resolution_retry_used = False
        status_payload: dict[str, Any] | None = None
        skipped_complex_case: ComplexCaseSkipped | None = None
        try:
            while True:
                try:
                    status_payload = wait_for_reverse_completion_with_watchdogs(
                        status_file_path=reverse_status_file,
                        step_log_path=reverse_step_log_file,
                        report_log_path=reverse_report_file,
                        plugin_id=reverse_plugin_id,
                        video_output_path=last_render,
                        export_output_path_by_step=export_output_path_by_step,
                        case_log_dir=case_log_dir,
                        timeout_seconds=args.timeout_seconds,
                        poll_seconds=args.poll_seconds,
                        stable_polls=max(1, args.stable_polls),
                        premiere_app_name=args.premiere_app_name,
                        min_status_timestamp=wait_started_at,
                        export_sequence_timeout_seconds=max(0.0, args.export_sequence_timeout_seconds),
                    )
                    break
                except ComplexCaseSkipped as skipped:
                    skipped_complex_case = skipped
                    break
                except RuntimeError as error:
                    if sequence_resolution_retry_used or not should_retry_after_sequence_resolution_failure(error):
                        raise
                    sequence_resolution_retry_used = True
                    print(
                        "[recover] register_existing_sequence failed; reopening current project and retrying UXP once.",
                        file=sys.stderr,
                    )
                    clear_reverse_latest_logs(case_log_dir)
                    open_app(args.premiere_app_name, working_project_path)
                    time.sleep(max(0.0, args.app_open_settle_seconds))
                    fail_if_premiere_crash_report_window_visible(
                        premiere_app_name=args.premiere_app_name,
                        case_log_dir=case_log_dir,
                        label="retry_open_project_after_sequence_resolution_failure",
                    )
                    wait_started_at = run_uxp_flow()
        finally:
            sync_reverse_case_log_artifacts(
                case_log_dir=case_log_dir,
                status_file_path=reverse_status_file,
                step_log_path=reverse_step_log_file,
                report_log_path=reverse_report_file,
                plugin_id=reverse_plugin_id,
            )
        if skipped_complex_case is not None:
            skipped_status = parse_status_file(reverse_status_file) or {
                "stage": "skipped",
                "skipReason": skipped_complex_case.reason,
                "updatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            skipped_status.update(
                {
                    "stage": "skipped",
                    "skipReason": skipped_complex_case.reason,
                    "exportSequenceTimeoutSeconds": skipped_complex_case.timeout_seconds,
                    "watchdogEventPath": str(skipped_complex_case.watchdog_event_path),
                    "latestStep": skipped_complex_case.latest_step,
                }
            )
            manifest["finalStatus"] = skipped_status
            manifest["headlessCompose"] = {
                "enabled": False,
                "manifestPath": None,
                "command": None,
            }
            manifest["runTiming"] = {
                "startedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(script_started_at)),
                "finishedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "durationSeconds": round(time.time() - script_started_at, 3),
            }
            write_json(manifest_path, manifest, indent=args.indent)
            print(
                "[skip] single export_sequence_video exceeded "
                f"{skipped_complex_case.timeout_seconds}s; marked as complex case."
            )
            return 0
        manifest["finalStatus"] = status_payload
        annotate_raw_render_usage(reverse_steps)
        headless_manifest = build_headless_compose_manifest(
            output_dir=output_dir,
            reverse_steps=reverse_steps,
            width=scaled_width,
            height=scaled_height,
            fps=25,
        )
        write_json(headless_compose_manifest_path, headless_manifest, indent=args.indent)
        if defer_compose_to_headless:
            manifest["headlessCompose"] = {
                "enabled": True,
                "manifestPath": str(headless_compose_manifest_path),
                "command": (
                    "python3 compose_reverse_renders_headless.py "
                    f"{headless_compose_manifest_path.name}"
                ),
            }
        else:
            materialize_render_outputs_from_manifest(headless_compose_manifest_path, headless_manifest)
            manifest["headlessCompose"] = {
                "enabled": False,
                "manifestPath": None,
                "command": None,
            }

        manifest["runTiming"] = {
            "startedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(script_started_at)),
            "finishedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "durationSeconds": round(time.time() - script_started_at, 3),
        }
        write_json(manifest_path, manifest, indent=args.indent)
        print(f"[done] one UXP reverse export completed -> {renders_dir}")
        return 0
    finally:
        try:
            modal_watcher.terminate()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())

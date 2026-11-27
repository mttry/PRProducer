#!/usr/bin/env python3
"""Diagnose which Premiere prepare/conversion automation pieces work on this machine."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_APP_NAME = "Adobe Premiere Pro 2026"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Probe macOS/Premiere automation permissions and optionally run "
            "ensure_premiere_project_converted.py on one .prproj."
        )
    )
    parser.add_argument("--project", help="Optional .prproj path for a real conversion/opening test.")
    parser.add_argument("--app-name", default=DEFAULT_APP_NAME)
    parser.add_argument("--output-dir", required=True, help="Directory for JSON logs and the summary report.")
    parser.add_argument("--timeout-seconds", type=int, default=180)
    parser.add_argument(
        "--run-ensure",
        action="store_true",
        help="Actually run ensure_premiere_project_converted.py. This opens Premiere and may dismiss modals.",
    )
    parser.add_argument(
        "--click-screen-confirm",
        action="store_true",
        help="Run the blue-button screen click helper once. This may click the visible blue confirm button.",
    )
    parser.add_argument("--indent", type=int, default=2)
    return parser.parse_args()


def run_command(command: list[str], *, timeout: float, input_text: str | None = None) -> dict[str, Any]:
    started = time.time()
    try:
        completed = subprocess.run(
            command,
            input=input_text,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        return {
            "ok": completed.returncode == 0,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "durationSeconds": round(time.time() - started, 3),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "returncode": None,
            "stdout": exc.stdout if isinstance(exc.stdout, str) else "",
            "stderr": exc.stderr if isinstance(exc.stderr, str) else "",
            "error": f"timeout after {timeout}s",
            "durationSeconds": round(time.time() - started, 3),
        }
    except Exception as exc:
        return {
            "ok": False,
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "error": str(exc),
            "durationSeconds": round(time.time() - started, 3),
        }


def run_applescript(script: str, *, timeout: float = 6.0) -> dict[str, Any]:
    return run_command(["osascript", "-"], timeout=timeout, input_text=script)


def write_json(path: Path, payload: Any, *, indent: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")


def build_accessibility_probe_script() -> str:
    return """
tell application "System Events"
  set processNames to name of every process
  return "process_count=" & ((count of processNames) as text)
end tell
"""


def build_premiere_window_dump_script(app_name: str) -> str:
    escaped_app = app_name.replace('"', '\\"')
    return f"""
set targetName to "{escaped_app}"
set outputText to ""

tell application "System Events"
  set premiereProcesses to every process whose name contains "Premiere"
  set outputText to outputText & "premiere_process_count=" & ((count of premiereProcesses) as text) & linefeed
  repeat with proc in premiereProcesses
    try
      set outputText to outputText & "process=" & (name of proc as text) & ", frontmost=" & ((frontmost of proc) as text) & linefeed
    end try
    tell proc
      try
        set windowCount to count of windows
        set outputText to outputText & "window_count=" & (windowCount as text) & linefeed
      end try
      repeat with win in windows
        try
          set winTitle to name of win as text
        on error
          set winTitle to ""
        end try
        set outputText to outputText & "window_title=" & winTitle & linefeed
        try
          set buttonNames to name of every button of win
          set outputText to outputText & "window_buttons=" & (buttonNames as text) & linefeed
        end try
        try
          set staticValues to value of every static text of win
          set outputText to outputText & "window_static_text=" & (staticValues as text) & linefeed
        end try
        try
          if exists sheet 1 of win then
            try
              set sheetTitle to name of sheet 1 of win as text
            on error
              set sheetTitle to ""
            end try
            set outputText to outputText & "sheet_title=" & sheetTitle & linefeed
            try
              set sheetButtons to name of every button of sheet 1 of win
              set outputText to outputText & "sheet_buttons=" & (sheetButtons as text) & linefeed
            end try
            try
              set sheetTexts to value of every static text of sheet 1 of win
              set outputText to outputText & "sheet_static_text=" & (sheetTexts as text) & linefeed
            end try
          end if
        end try
      end repeat
    end tell
  end repeat
end tell

return outputText
"""


def summarize_ensure_log(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"exists": False}
    payload = json.loads(path.read_text(encoding="utf-8"))
    events = payload.get("log") or []
    counter = Counter(
        f"{event.get('stage')}::{event.get('event') or event.get('status')}"
        for event in events
        if isinstance(event, dict)
    )
    return {
        "exists": True,
        "input": payload.get("input"),
        "output": payload.get("output"),
        "eventCount": len(events),
        "eventSummary": dict(counter),
        "lastEvents": events[-10:],
    }


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "appName": args.app_name,
        "outputDir": str(output_dir),
        "tests": {},
    }

    report["tests"]["accessibilitySystemEvents"] = run_applescript(build_accessibility_probe_script())
    report["tests"]["premiereWindowDump"] = run_applescript(
        build_premiere_window_dump_script(args.app_name),
        timeout=8.0,
    )
    report["tests"]["swiftAvailable"] = run_command(["swift", "--version"], timeout=8.0)

    if args.click_screen_confirm:
        report["tests"]["screenClickBlueConfirm"] = run_command(
            [
                "swift",
                str(script_dir / "screen_click_blue_confirm.swift"),
                "--app-name",
                args.app_name,
            ],
            timeout=20.0,
        )
    else:
        report["tests"]["screenClickBlueConfirm"] = {
            "skipped": True,
            "reason": "pass --click-screen-confirm to run the helper; it may click a visible blue button",
        }

    if args.run_ensure:
        if not args.project:
            raise ValueError("--run-ensure requires --project")
        project_path = Path(args.project).expanduser().resolve()
        ensure_log_path = output_dir / "ensure_premiere_project_converted.log.json"
        converted_name = f"{project_path.stem}_prepare_test_{int(time.time())}"
        report["tests"]["ensurePremiereProjectConverted"] = run_command(
            [
                sys.executable or "python3",
                str(script_dir / "ensure_premiere_project_converted.py"),
                str(project_path),
                "--app-name",
                args.app_name,
                "--timeout-seconds",
                str(args.timeout_seconds),
                "--converted-name",
                converted_name,
                "--log-json",
                str(ensure_log_path),
            ],
            timeout=args.timeout_seconds + 60,
        )
        report["tests"]["ensureLogSummary"] = summarize_ensure_log(ensure_log_path)
    else:
        report["tests"]["ensurePremiereProjectConverted"] = {
            "skipped": True,
            "reason": "pass --run-ensure --project <path> to run the real prepare flow",
        }

    report_path = output_dir / "premiere_prepare_capabilities.report.json"
    write_json(report_path, report, indent=args.indent)
    print(json.dumps({"report": str(report_path), "tests": list(report["tests"].keys())}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

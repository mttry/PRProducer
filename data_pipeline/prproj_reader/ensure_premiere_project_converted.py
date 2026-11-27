#!/usr/bin/env python3
"""Open a Premiere project, walk through conversion/media modals, then keep the converted project active."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


DEFAULT_APP_NAME = "Adobe Premiere Pro 2026"
DEFAULT_TIMEOUT_SECONDS = 180
OSASCRIPT_TIMEOUT_SECONDS = 5.0
NO_DIALOG_GRACE_SECONDS = 5.0
STAGE_POLL_SECONDS = 0.6
MAX_STARTUP_CONFIRM_ATTEMPTS = 2
STARTUP_CONFIRM_INTERVAL_SECONDS = 2.0
CONVERSION_CONFIRM_INTERVAL_SECONDS = 1.25
MAX_SCREEN_CONFIRM_CLICKS = 1
MAX_KEYBOARD_CONFIRM_FALLBACK_ATTEMPTS = 2
DEFAULT_CONVERT_CLICK_X = 1017
DEFAULT_CONVERT_CLICK_Y = 369
DEFAULT_CONVERT_CLICK_INTERVAL_SECONDS = 0.75
DEFAULT_CONVERT_CLICK_TIMEOUT_SECONDS = 8.0
DEFAULT_UPGRADE_CLICK_X = 939
DEFAULT_UPGRADE_CLICK_Y = 542
DEFAULT_UPGRADE_CLICK_COUNT = 2
DEFAULT_UPGRADE_CLICK_INTERVAL_SECONDS = 0.25
DEFAULT_FONT_MISSING_CLICK_X = 962
DEFAULT_FONT_MISSING_CLICK_Y = 624
DEFAULT_FONT_MISSING_CLICK_COUNT = 1
DEFAULT_FONT_MISSING_CLICK_INTERVAL_SECONDS = 0.2
DEFAULT_RENDER_CLOSE_CLICK_X = 879
DEFAULT_RENDER_CLOSE_CLICK_Y = 490
DEFAULT_MEDIA_LINK_SKIP_CLICK_X = 1115
DEFAULT_MEDIA_LINK_SKIP_CLICK_Y = 847
DEFAULT_MEDIA_LINK_SKIP_CLICK_COUNT = 0
DEFAULT_MEDIA_LINK_SKIP_CLICK_INTERVAL_SECONDS = 0.5
DEFAULT_OPEN_CONVERTED_WAIT_SECONDS = 1.0

CONVERT_BUTTON_LABELS = ["确定", "转换", "继续", "好", "OK", "Convert", "Continue"]
MEDIA_LINK_BUTTON_LABELS = [
    "全部跳过",
    "Skip All",
    "全部脱机",
    "Offline All",
    "跳过",
    "Skip",
    "脱机",
    "Offline",
    "继续",
    "Continue",
]
UPGRADE_BUTTON_LABELS = ["确定", "应用", "继续", "好", "OK", "Apply", "Continue"]
FONT_MISSING_BUTTON_LABELS = ["确定", "继续", "好", "OK", "Continue"]

CONVERT_TITLE_KEYWORDS = ["转换项目", "Convert Project"]
MEDIA_LINK_TITLE_KEYWORDS = ["链接媒体", "链接预览", "Link Media", "Link Preview"]
UPGRADE_TITLE_KEYWORDS = ["升级旧版字幕", "Legacy captions", "字体"]
FONT_MISSING_TITLE_KEYWORDS = ["字体", "font", "missing"]

CONVERT_KEYWORDS = [
    "转换项目",
    "Convert Project",
    "必须进行转换",
    "must be converted",
    "Mercury Playback Engine",
    "旧版 Adobe Premiere Pro",
    "Metal GPU",
]

MEDIA_LINK_KEYWORDS = [
    "链接媒体",
    "链接预览",
    "Link Media",
    "Link Preview",
    "缺少这些剪辑的媒体",
    "缺少预览文件",
    "预览文件",
    "missing media",
    "missing preview",
    "preview files",
    "找不到",
    "offline",
]

UPGRADE_KEYWORDS = [
    "升级旧版字幕",
    "不再支持旧版字幕",
    "Legacy captions",
    "captions",
    "字体",
    "font",
    "missing",
]

FONT_MISSING_KEYWORDS = [
    "字体",
    "font",
    "missing",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ensure a Premiere project is converted and all expected startup modals are cleared."
    )
    parser.add_argument("input", help="Path to the source .prproj file.")
    parser.add_argument(
        "--app-name",
        default=DEFAULT_APP_NAME,
        help=f"Premiere application name. Defaults to {DEFAULT_APP_NAME!r}.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"How long to wait for conversion/opening. Defaults to {DEFAULT_TIMEOUT_SECONDS}.",
    )
    parser.add_argument(
        "--converted-name",
        help="Optional desired converted project stem (without extension).",
    )
    parser.add_argument(
        "--log-json",
        help="Optional path to write detailed stage actions for debugging.",
    )
    parser.add_argument("--disable-cliclick", action="store_true", help="Disable fixed-position cliclick fallback.")
    parser.add_argument("--convert-click-x", type=int, default=DEFAULT_CONVERT_CLICK_X)
    parser.add_argument("--convert-click-y", type=int, default=DEFAULT_CONVERT_CLICK_Y)
    parser.add_argument(
        "--convert-click-interval-seconds",
        type=float,
        default=DEFAULT_CONVERT_CLICK_INTERVAL_SECONDS,
    )
    parser.add_argument(
        "--convert-click-timeout-seconds",
        type=float,
        default=DEFAULT_CONVERT_CLICK_TIMEOUT_SECONDS,
    )
    parser.add_argument(
        "--assume-current-after-convert-click-timeout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "If no converted file appears after the fixed convert-click window, assume the opened "
            "project did not need conversion and continue with the current project."
        ),
    )
    parser.add_argument("--upgrade-click-x", type=int, default=DEFAULT_UPGRADE_CLICK_X)
    parser.add_argument("--upgrade-click-y", type=int, default=DEFAULT_UPGRADE_CLICK_Y)
    parser.add_argument("--upgrade-click-count", type=int, default=DEFAULT_UPGRADE_CLICK_COUNT)
    parser.add_argument(
        "--upgrade-click-interval-seconds",
        type=float,
        default=DEFAULT_UPGRADE_CLICK_INTERVAL_SECONDS,
    )
    parser.add_argument("--font-missing-click-x", type=int, default=DEFAULT_FONT_MISSING_CLICK_X)
    parser.add_argument("--font-missing-click-y", type=int, default=DEFAULT_FONT_MISSING_CLICK_Y)
    parser.add_argument("--font-missing-click-count", type=int, default=DEFAULT_FONT_MISSING_CLICK_COUNT)
    parser.add_argument(
        "--font-missing-click-interval-seconds",
        type=float,
        default=DEFAULT_FONT_MISSING_CLICK_INTERVAL_SECONDS,
    )
    parser.add_argument(
        "--font-missing-send-enter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "After the fixed font-missing click, send the confirm key sequence. "
            "Disabled by default to avoid triggering unrelated Premiere shortcuts when no modal is present."
        ),
    )
    parser.add_argument("--media-link-skip-click-x", type=int, default=DEFAULT_MEDIA_LINK_SKIP_CLICK_X)
    parser.add_argument("--media-link-skip-click-y", type=int, default=DEFAULT_MEDIA_LINK_SKIP_CLICK_Y)
    parser.add_argument("--media-link-skip-click-count", type=int, default=DEFAULT_MEDIA_LINK_SKIP_CLICK_COUNT)
    parser.add_argument(
        "--media-link-skip-click-interval-seconds",
        type=float,
        default=DEFAULT_MEDIA_LINK_SKIP_CLICK_INTERVAL_SECONDS,
    )
    parser.add_argument(
        "--open-converted-wait-seconds",
        type=float,
        default=DEFAULT_OPEN_CONVERTED_WAIT_SECONDS,
    )
    parser.add_argument(
        "--reopen-converted",
        action="store_true",
        help="Reopen the converted project after conversion. Disabled by default to avoid repeated startup modals.",
    )
    return parser.parse_args()


def run_applescript(script: str) -> str:
    completed = subprocess.run(
        ["osascript", "-"],
        input=script,
        text=True,
        capture_output=True,
        timeout=OSASCRIPT_TIMEOUT_SECONDS,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "unknown osascript error"
        raise RuntimeError(detail)
    return completed.stdout.strip()


def open_app_environment() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("ELECTRON_RUN_AS_NODE", None)
    return env


def open_app(app_name: str, *paths: Path | str) -> None:
    command = ["open", "-a", app_name]
    command.extend(str(path) for path in paths)
    subprocess.run(command, check=True, env=open_app_environment())


def cliclick_available() -> bool:
    return shutil.which("cliclick") is not None


def click_screen_point(
    *,
    x: int,
    y: int,
    action_log: list[dict[str, object]],
    stage_name: str,
    event_name: str,
    attempt: int,
) -> bool:
    if not cliclick_available():
        action_log.append(
            {
                "stage": stage_name,
                "event": f"{event_name}_unavailable",
                "attempt": attempt,
                "message": "cliclick not found; install with: brew install cliclick",
                "timestamp": time.time(),
            }
        )
        return False
    command = ["cliclick", f"c:{x},{y}"]
    completed = subprocess.run(command, text=True, capture_output=True)
    action_log.append(
        {
            "stage": stage_name,
            "event": event_name,
            "attempt": attempt,
            "command": command,
            "returncode": completed.returncode,
            "stdout": (completed.stdout or "").strip(),
            "stderr": (completed.stderr or "").strip(),
            "timestamp": time.time(),
        }
    )
    return completed.returncode == 0


def click_media_link_skip_fallback(
    *,
    app_name: str,
    x: int,
    y: int,
    count: int,
    interval_seconds: float,
    action_log: list[dict[str, object]],
) -> None:
    if count <= 0:
        return
    subprocess.run(
        ["open", "-a", app_name],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=open_app_environment(),
    )
    time.sleep(0.15)
    for attempt in range(1, count + 1):
        click_screen_point(
            x=x,
            y=y,
            action_log=action_log,
            stage_name="dismiss_link_media",
            event_name="media_link_skip_cliclick",
            attempt=attempt,
        )
        time.sleep(max(0.0, interval_seconds))


def build_modal_probe_script(
    *,
    app_name: str,
    title_keywords: list[str],
    keywords: list[str],
    button_labels: list[str],
    desired_name: str | None = None,
    allow_blind_confirm: bool = False,
    click_buttons: bool = True,
    allow_last_button_fallback: bool = True,
) -> str:
    title_list = "{" + ", ".join(f'"{value}"' for value in title_keywords) + "}"
    keyword_list = "{" + ", ".join(f'"{value}"' for value in keywords) + "}"
    button_list = "{" + ", ".join(f'"{value}"' for value in button_labels) + "}"
    escaped_app = app_name.replace('"', '\\"')
    escaped_name = (desired_name or "").replace('"', '\\"')
    return f"""
set targetApp to "{escaped_app}"
set titleKeywords to {title_list}
set bodyKeywords to {keyword_list}
set buttonCandidates to {button_list}
set desiredName to "{escaped_name}"
set allowBlindConfirm to {"true" if allow_blind_confirm else "false"}
set clickButtons to {"true" if click_buttons else "false"}
set allowLastButtonFallback to {"true" if allow_last_button_fallback else "false"}

on titleMatches(candidateTitle, titleKeywords)
  repeat with keywordItem in titleKeywords
    if candidateTitle contains (contents of keywordItem) then
      return true
    end if
  end repeat
  return false
end titleMatches

on bodyMatches(uiContainer, bodyKeywords)
  tell application "System Events"
    try
      set textItems to every static text of uiContainer
      repeat with textItem in textItems
        try
          set textValue to value of textItem as text
        on error
          try
            set textValue to name of textItem as text
          on error
            set textValue to ""
          end try
        end try
        repeat with keywordItem in bodyKeywords
          if textValue contains (contents of keywordItem) then
            return true
          end if
        end repeat
      end repeat
    end try
  end tell
  return false
end bodyMatches

on clickLastButton(targetContainer)
  tell application "System Events"
    try
      set buttonCount to count of buttons of targetContainer
      if buttonCount > 0 then
        click button buttonCount of targetContainer
        return true
      end if
    end try
  end tell
  return false
end clickLastButton

tell application "System Events"
  tell process targetApp
    repeat with win in windows
      try
        set winTitle to name of win as text
      on error
        set winTitle to ""
      end try
      set matchedTitle to my titleMatches(winTitle, titleKeywords)
      set matchedBody to my bodyMatches(win, bodyKeywords)
      if matchedTitle is false or matchedBody is false then
        try
          if exists sheet 1 of win then
            try
              set sheetTitle to name of sheet 1 of win as text
            on error
              set sheetTitle to ""
            end try
            if matchedTitle is false then
              set matchedTitle to my titleMatches(sheetTitle, titleKeywords)
            end if
            if matchedBody is false then
              set matchedBody to my bodyMatches(sheet 1 of win, bodyKeywords)
            end if
          end if
        end try
      end if
      if matchedTitle or matchedBody then
        try
          set frontmost to true
        end try
        try
          perform action "AXRaise" of win
        end try
        try
          if exists sheet 1 of win then
            perform action "AXRaise" of sheet 1 of win
          end if
        end try
        if desiredName is not "" then
          try
            set value of text field 1 of win to desiredName
          end try
          try
            set value of text field 1 of sheet 1 of win to desiredName
          end try
        end if
        if clickButtons then
          repeat with buttonLabel in buttonCandidates
            try
              click button (contents of buttonLabel) of win
              return "clicked"
            end try
            try
              click button (contents of buttonLabel) of sheet 1 of win
              return "clicked"
            end try
          end repeat
          if allowLastButtonFallback then
            try
              if exists sheet 1 of win then
                if my clickLastButton(sheet 1 of win) then return "clicked"
              end if
            end try
            if my clickLastButton(win) then return "clicked"
          end if
        end if
        return "seen"
      end if
    end repeat
  end tell
end tell

if allowBlindConfirm then
  tell application "System Events"
    try
      set premiereProcesses to every process whose name contains "Premiere"
      if (count of premiereProcesses) > 0 then
        set frontmost of item 1 of premiereProcesses to true
      end if
    end try
    delay 0.05
    try
      keystroke return
      return "blind"
    end try
  end tell
end if
return "noop"
"""


def build_activate_app_script(app_name: str) -> str:
    escaped_app = app_name.replace('"', '\\"')
    return f"""
tell application "System Events"
  try
    set targetProcesses to every process whose name contains "{escaped_app}"
    if (count of targetProcesses) > 0 then
      set frontmost of item 1 of targetProcesses to true
    end if
  end try
end tell
return "ok"
"""


def build_press_return_script(app_name: str) -> str:
    escaped_app = app_name.replace('"', '\\"')
    return f"""
tell application "System Events"
  try
    set premiereProcesses to every process whose name contains "Premiere"
    if (count of premiereProcesses) > 0 then
      set frontmost of item 1 of premiereProcesses to true
    end if
  end try
  delay 0.1
  try
    key code 36
  end try
  delay 0.08
  try
    key code 48
  end try
  delay 0.08
  try
    key code 36
  end try
  delay 0.08
  try
    key code 49
  end try
  delay 0.08
  try
    key code 36
  end try
end tell
return "blind"
"""


def send_confirm_sequence(
    app_name: str,
    action_log: list[dict[str, object]],
    stage_name: str,
    *,
    attempt: int,
) -> None:
    try:
        run_applescript(build_press_return_script(app_name))
        action_log.append(
            {
                "stage": stage_name,
                "event": "confirm_sequence",
                "attempt": attempt,
                "timestamp": time.time(),
            }
        )
        click_screen_point(
            x=DEFAULT_RENDER_CLOSE_CLICK_X,
            y=DEFAULT_RENDER_CLOSE_CLICK_Y,
            action_log=action_log,
            stage_name=stage_name,
            event_name="post_confirm_render_close_cliclick",
            attempt=attempt,
        )
    except Exception as exc:
        action_log.append(
            {
                "stage": stage_name,
                "event": "confirm_sequence_error",
                "attempt": attempt,
                "error": str(exc),
                "timestamp": time.time(),
            }
        )


def modal_is_visible(
    *,
    app_name: str,
    title_keywords: list[str],
    keywords: list[str],
) -> bool:
    script = build_modal_probe_script(
        app_name=app_name,
        title_keywords=title_keywords,
        keywords=keywords,
        button_labels=[],
        desired_name=None,
        allow_blind_confirm=False,
        click_buttons=False,
    )
    try:
        result = run_applescript(script).strip() or "noop"
    except Exception:
        return False
    return result == "seen"


def try_screen_click_blue_confirm(
    *,
    app_name: str,
    action_log: list[dict[str, object]],
    stage_name: str,
    attempt: int,
) -> tuple[bool, str]:
    script_dir = Path(__file__).resolve().parent
    completed = subprocess.run(
        [
            "swift",
            str(script_dir / "screen_click_blue_confirm.swift"),
            "--app-name",
            app_name,
        ],
        text=True,
        capture_output=True,
    )
    stdout = (completed.stdout or "").strip()
    stderr = (completed.stderr or "").strip()
    try:
        payload = json.loads(stdout) if stdout else {}
    except Exception:
        payload = {"status": "parse_error", "stdout": stdout, "stderr": stderr}
    action_log.append(
        {
            "stage": stage_name,
            "event": "screen_click_blue_confirm",
            "attempt": attempt,
            "returncode": completed.returncode,
            "payload": payload,
            "stderr": stderr,
            "timestamp": time.time(),
        }
    )
    status = str(payload.get("status") or "")
    return completed.returncode == 0 and status == "clicked", status


def send_confirm_burst(app_name: str, action_log: list[dict[str, object]], stage_name: str) -> None:
    for attempt in range(MAX_STARTUP_CONFIRM_ATTEMPTS):
        clicked, _status = try_screen_click_blue_confirm(
            app_name=app_name,
            action_log=action_log,
            stage_name=stage_name,
            attempt=attempt + 1,
        )
        if clicked:
            time.sleep(0.5)
            continue
        send_confirm_sequence(app_name, action_log, stage_name, attempt=attempt + 1)
        if attempt < MAX_STARTUP_CONFIRM_ATTEMPTS - 1:
            time.sleep(STARTUP_CONFIRM_INTERVAL_SECONDS)


def wait_for_converted_project_with_confirm_loop(
    *,
    app_name: str,
    parent_dir: Path,
    started_at: float,
    input_path: Path,
    timeout_seconds: int,
    action_log: list[dict[str, object]],
    log_json_path: Path | None = None,
    use_cliclick: bool = True,
    convert_click_x: int = DEFAULT_CONVERT_CLICK_X,
    convert_click_y: int = DEFAULT_CONVERT_CLICK_Y,
    convert_click_interval_seconds: float = DEFAULT_CONVERT_CLICK_INTERVAL_SECONDS,
    convert_click_timeout_seconds: float = DEFAULT_CONVERT_CLICK_TIMEOUT_SECONDS,
    assume_current_after_click_timeout: bool = True,
) -> Path | None:
    deadline = time.monotonic() + timeout_seconds
    attempt = 0
    screen_click_count = 0
    keyboard_fallback_count = 0
    fixed_click_deadline = time.monotonic() + convert_click_timeout_seconds
    while time.monotonic() < deadline:
        converted_path = find_converted_project(parent_dir, started_at=started_at, input_path=input_path)
        if converted_path is not None:
            return converted_path
        attempt += 1

        if use_cliclick and time.monotonic() < fixed_click_deadline:
            click_screen_point(
                x=convert_click_x,
                y=convert_click_y,
                action_log=action_log,
                stage_name="convert_project_loop",
                event_name="convert_cliclick",
                attempt=attempt,
            )
            if log_json_path:
                write_stage_log(log_json_path, input_path=input_path, output_path=None, action_log=action_log)
            time.sleep(convert_click_interval_seconds)
            continue

        if use_cliclick and assume_current_after_click_timeout:
            action_log.append(
                {
                    "stage": "convert_project_loop",
                    "event": "assume_current_project_after_convert_click_timeout",
                    "attempt": attempt,
                    "timeoutSeconds": convert_click_timeout_seconds,
                    "timestamp": time.time(),
                }
            )
            return input_path

        clicked = False
        if not use_cliclick and screen_click_count < MAX_SCREEN_CONFIRM_CLICKS:
            screen_click_count += 1
            clicked, screen_status = try_screen_click_blue_confirm(
                app_name=app_name,
                action_log=action_log,
                stage_name="convert_project_loop",
                attempt=attempt,
            )
            if screen_status == "capture_failed":
                action_log.append(
                    {
                        "stage": "convert_project_loop",
                        "event": "disable_screen_click_after_capture_failed",
                        "attempt": attempt,
                        "timestamp": time.time(),
                    }
                )
                screen_click_count = MAX_SCREEN_CONFIRM_CLICKS

        if not use_cliclick and not clicked and keyboard_fallback_count < MAX_KEYBOARD_CONFIRM_FALLBACK_ATTEMPTS:
            keyboard_fallback_count += 1
            send_confirm_sequence(app_name, action_log, "convert_project_loop", attempt=attempt)
        if log_json_path:
            write_stage_log(log_json_path, input_path=input_path, output_path=None, action_log=action_log)
        time.sleep(CONVERSION_CONFIRM_INTERVAL_SECONDS)
    return find_converted_project(parent_dir, started_at=started_at, input_path=input_path)


def write_stage_log(
    path: Path,
    *,
    input_path: Path,
    output_path: Path | None,
    action_log: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "input": str(input_path),
                "output": str(output_path) if output_path else None,
                "log": action_log,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def try_ax_modal_ack(
    *,
    app_name: str,
    title_keywords: list[str],
    button_labels: list[str],
    click_fallback: bool,
    action_log: list[dict[str, object]],
    stage_name: str,
) -> bool:
    script_dir = Path(__file__).resolve().parent
    command = [
        "swift",
        str(script_dir / "premiere_ax_modal_ack.swift"),
        "--app-name",
        app_name,
    ]
    for keyword in title_keywords:
        command.extend(["--title-keyword", keyword])
    for label in button_labels:
        command.extend(["--button-label", label])
    if click_fallback:
        command.append("--click-fallback")

    completed = subprocess.run(command, text=True, capture_output=True)
    stdout = (completed.stdout or "").strip()
    stderr = (completed.stderr or "").strip()
    if completed.returncode != 0:
        action_log.append(
            {
                "stage": stage_name,
                "event": "ax_helper_error",
                "returncode": completed.returncode,
                "stderr": stderr,
                "timestamp": time.time(),
            }
        )
        return False

    try:
        payload = json.loads(stdout) if stdout else {}
    except Exception:
        action_log.append(
            {
                "stage": stage_name,
                "event": "ax_helper_parse_error",
                "stdout": stdout,
                "stderr": stderr,
                "timestamp": time.time(),
            }
        )
        return False

    status = str(payload.get("status") or "")
    action_log.append(
        {
            "stage": stage_name,
            "event": "ax_helper",
            "status": status,
            "payload": payload,
            "timestamp": time.time(),
        }
    )
    return status in {"pressed_button", "clicked_fallback"}


def find_converted_project(parent_dir: Path, *, started_at: float, input_path: Path) -> Path | None:
    candidates: list[tuple[float, Path]] = []
    for path in parent_dir.glob("*.prproj"):
        if path.resolve() == input_path.resolve():
            continue
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        if mtime >= started_at:
            candidates.append((mtime, path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1].resolve()


def wait_and_handle_stage(
    *,
    app_name: str,
    timeout_seconds: float,
    title_keywords: list[str],
    keywords: list[str],
    button_labels: list[str],
    desired_name: str | None,
    action_log: list[dict[str, object]],
    stage_name: str,
    stop_when_idle: bool = True,
    idle_grace_seconds: float = NO_DIALOG_GRACE_SECONDS,
    poll_seconds: float = STAGE_POLL_SECONDS,
    allow_blind_confirm: bool = False,
    allow_ax_click_fallback: bool = False,
    use_ax_helper: bool = False,
    allow_last_button_fallback: bool = True,
) -> bool:
    script = build_modal_probe_script(
        app_name=app_name,
        title_keywords=title_keywords,
        keywords=keywords,
        button_labels=button_labels,
        desired_name=desired_name,
        allow_blind_confirm=allow_blind_confirm,
        allow_last_button_fallback=allow_last_button_fallback,
    )
    deadline = time.monotonic() + timeout_seconds
    idle_deadline = time.monotonic() + idle_grace_seconds
    saw_dialog = False

    while time.monotonic() < deadline:
        result = "noop"
        if use_ax_helper and try_ax_modal_ack(
            app_name=app_name,
            title_keywords=title_keywords,
            button_labels=button_labels,
            click_fallback=allow_ax_click_fallback,
            action_log=action_log,
            stage_name=stage_name,
        ):
            result = "clicked"
        try:
            if result == "noop":
                result = run_applescript(script).strip() or "noop"
        except Exception as exc:
            action_log.append({"stage": stage_name, "event": "probe_error", "error": str(exc)})

        if result in {"clicked", "seen", "blind"}:
            saw_dialog = True
            idle_deadline = time.monotonic() + min(2.0, idle_grace_seconds)
            action_log.append({"stage": stage_name, "event": result, "timestamp": time.time()})
        elif result == "noop":
            action_log.append({"stage": stage_name, "event": "noop", "timestamp": time.time()})

        if stop_when_idle and saw_dialog and time.monotonic() >= idle_deadline:
            return True
        if stop_when_idle and not saw_dialog and time.monotonic() >= idle_deadline:
            return False

        time.sleep(poll_seconds)

    return saw_dialog


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input project not found: {input_path}")

    converted_name = args.converted_name or f"{input_path.stem}_converted"
    parent_dir = input_path.parent
    stage_log: list[dict[str, object]] = []
    started_at = time.time()
    log_json_path = Path(args.log_json).expanduser().resolve() if args.log_json else None

    open_app(args.app_name, input_path)
    stage_log.append({"stage": "open_original", "event": "open", "path": str(input_path), "timestamp": started_at})
    if log_json_path:
        write_stage_log(log_json_path, input_path=input_path, output_path=None, action_log=stage_log)
    time.sleep(1.2)

    converted_path = wait_for_converted_project_with_confirm_loop(
        app_name=args.app_name,
        parent_dir=parent_dir,
        started_at=started_at,
        input_path=input_path,
        timeout_seconds=args.timeout_seconds,
        action_log=stage_log,
        log_json_path=log_json_path,
        use_cliclick=not args.disable_cliclick,
        convert_click_x=args.convert_click_x,
        convert_click_y=args.convert_click_y,
        convert_click_interval_seconds=args.convert_click_interval_seconds,
        convert_click_timeout_seconds=args.convert_click_timeout_seconds,
        assume_current_after_click_timeout=args.assume_current_after_convert_click_timeout,
    )

    link_media_seen = wait_and_handle_stage(
        app_name=args.app_name,
        timeout_seconds=3.0,
        title_keywords=MEDIA_LINK_TITLE_KEYWORDS,
        keywords=MEDIA_LINK_KEYWORDS,
        button_labels=MEDIA_LINK_BUTTON_LABELS,
        desired_name=None,
        action_log=stage_log,
        stage_name="dismiss_link_media",
        stop_when_idle=True,
        idle_grace_seconds=1.0,
        poll_seconds=0.2,
        allow_blind_confirm=False,
        allow_ax_click_fallback=False,
        use_ax_helper=True,
        allow_last_button_fallback=False,
    )
    if link_media_seen and not args.disable_cliclick:
        click_media_link_skip_fallback(
            app_name=args.app_name,
            x=args.media_link_skip_click_x,
            y=args.media_link_skip_click_y,
            count=args.media_link_skip_click_count,
            interval_seconds=args.media_link_skip_click_interval_seconds,
            action_log=stage_log,
        )
    else:
        stage_log.append(
            {
                "stage": "dismiss_link_media",
                "event": "skip_media_link_blind_cliclick",
                "reason": "no_matching_modal_seen" if not link_media_seen else "cliclick_disabled",
                "timestamp": time.time(),
            }
        )

    if converted_path is None:
        converted_path = input_path
        stage_log.append(
            {
                "stage": "conversion_result",
                "event": "fallback_to_original",
                "path": str(input_path),
                "timestamp": time.time(),
            }
        )
    else:
        stage_log.append(
            {
                "stage": "conversion_result",
                "event": "converted_project_detected",
                "path": str(converted_path),
                "timestamp": time.time(),
            }
        )

    if converted_path != input_path and args.reopen_converted:
        open_app(args.app_name, converted_path)
        stage_log.append(
            {
                "stage": "open_converted",
                "event": "open",
                "path": str(converted_path),
                "timestamp": time.time(),
            }
        )
    else:
        stage_log.append(
            {
                "stage": "open_converted",
                "event": "skip_reopen_keep_active_project",
                "path": str(converted_path),
                "timestamp": time.time(),
            }
        )
        try:
            run_applescript(build_activate_app_script(args.app_name))
        except Exception:
            pass

    if not args.disable_cliclick:
        time.sleep(args.open_converted_wait_seconds)

        def run_upgrade_click(attempt: int) -> None:
            click_screen_point(
                x=args.upgrade_click_x,
                y=args.upgrade_click_y,
                action_log=stage_log,
                stage_name="dismiss_upgrade_legacy_captions",
                event_name="upgrade_cliclick",
                attempt=attempt,
            )
            if log_json_path:
                write_stage_log(log_json_path, input_path=input_path, output_path=converted_path, action_log=stage_log)

        def run_font_click(attempt: int) -> None:
            click_screen_point(
                x=args.font_missing_click_x,
                y=args.font_missing_click_y,
                action_log=stage_log,
                stage_name="dismiss_font_missing",
                event_name="font_missing_cliclick",
                attempt=attempt,
            )
            if args.font_missing_send_enter:
                send_confirm_sequence(
                    args.app_name,
                    stage_log,
                    "dismiss_font_missing",
                    attempt=attempt,
                )
            else:
                stage_log.append(
                    {
                        "stage": "dismiss_font_missing",
                        "event": "confirm_sequence_disabled",
                        "attempt": attempt,
                        "timestamp": time.time(),
                    }
                )
            if log_json_path:
                write_stage_log(log_json_path, input_path=input_path, output_path=converted_path, action_log=stage_log)

        # Default sequence should be upgrade -> font -> upgrade.
        if args.upgrade_click_count > 0:
            run_upgrade_click(1)
            if args.font_missing_click_count > 0 or args.upgrade_click_count > 1:
                time.sleep(args.upgrade_click_interval_seconds)

        for index in range(args.font_missing_click_count):
            run_font_click(index + 1)
            if index < args.font_missing_click_count - 1 or args.upgrade_click_count > 1:
                time.sleep(args.font_missing_click_interval_seconds)

        for index in range(1, args.upgrade_click_count):
            run_upgrade_click(index + 1)
            if index < args.upgrade_click_count - 1:
                time.sleep(args.upgrade_click_interval_seconds)

    wait_and_handle_stage(
        app_name=args.app_name,
        timeout_seconds=min(30, args.timeout_seconds),
        title_keywords=FONT_MISSING_TITLE_KEYWORDS,
        keywords=FONT_MISSING_KEYWORDS,
        button_labels=FONT_MISSING_BUTTON_LABELS,
        desired_name=None,
        action_log=stage_log,
        stage_name="dismiss_font_missing",
        stop_when_idle=True,
        idle_grace_seconds=1.0,
        allow_blind_confirm=False,
        allow_ax_click_fallback=True,
        use_ax_helper=True,
    )

    wait_and_handle_stage(
        app_name=args.app_name,
        timeout_seconds=min(60, args.timeout_seconds),
        title_keywords=UPGRADE_TITLE_KEYWORDS,
        keywords=UPGRADE_KEYWORDS,
        button_labels=UPGRADE_BUTTON_LABELS,
        desired_name=None,
        action_log=stage_log,
        stage_name="dismiss_upgrade_legacy_captions",
        stop_when_idle=True,
        idle_grace_seconds=1.0,
        allow_blind_confirm=False,
        allow_ax_click_fallback=True,
        use_ax_helper=True,
    )

    if log_json_path:
        write_stage_log(log_json_path, input_path=input_path, output_path=converted_path, action_log=stage_log)

    print(str(converted_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

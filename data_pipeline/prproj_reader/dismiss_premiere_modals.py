#!/usr/bin/env python3
"""Best-effort background watcher that dismisses common Premiere modal dialogs."""

from __future__ import annotations

import argparse
import subprocess
import time


DEFAULT_APP_NAME = "Adobe Premiere Pro 2026"
BUTTON_LABELS = [
    "全部跳过",
    "Skip All",
    "全部脱机",
    "Offline All",
    "跳过",
    "Skip",
    "脱机",
    "Offline",
    "确定",
    "转换",
    "继续",
    "好",
    "应用",
    "OK",
    "Convert",
    "Continue",
    "Apply",
]
BODY_KEYWORDS = [
    "转换项目",
    "Convert Project",
    "必须进行转换",
    "Mercury Playback Engine",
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
    "offline",
    "升级旧版字幕",
    "不再支持旧版字幕",
    "源图形",
    "Legacy captions",
    "captions",
    "字体",
    "font",
    "missing",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dismiss common Premiere modal dialogs in the background.")
    parser.add_argument("--app-name", default=DEFAULT_APP_NAME)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    return parser.parse_args()


def run_applescript(script: str) -> str:
    completed = subprocess.run(["osascript", "-"], input=script, text=True, capture_output=True)
    if completed.returncode != 0:
        return ""
    return completed.stdout.strip()


def build_script(app_name: str) -> str:
    button_list = "{" + ", ".join(f'"{label}"' for label in BUTTON_LABELS) + "}"
    keyword_list = "{" + ", ".join(f'"{keyword}"' for keyword in BODY_KEYWORDS) + "}"
    escaped_app = app_name.replace('"', '\\"')
    return f"""
set targetApp to "{escaped_app}"
set buttonCandidates to {button_list}
set bodyKeywords to {keyword_list}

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
      set matchedBody to my bodyMatches(win, bodyKeywords)
      if matchedBody is false then
        try
          if exists sheet 1 of win then
            set matchedBody to my bodyMatches(sheet 1 of win, bodyKeywords)
          end if
        end try
      end if
      if matchedBody then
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
        -- Do not fall back to the last button here. For Premiere link-preview/link-media
        -- dialogs the last button is usually "Find", which opens a file picker and
        -- leaves automation stuck behind another modal.
      end if
    end repeat
  end tell
end tell

return "noop"
"""


def main() -> int:
    args = parse_args()
    deadline = time.monotonic() + args.timeout_seconds
    script = build_script(args.app_name)
    while time.monotonic() < deadline:
        result = run_applescript(script)
        time.sleep(0.4 if result == "clicked" else 0.8)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

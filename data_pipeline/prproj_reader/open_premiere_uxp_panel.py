#!/usr/bin/env python3
"""Open a Premiere UXP panel via macOS UI scripting."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import time
from pathlib import Path


DEFAULT_APP_NAME = "Adobe Premiere Pro 2026"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Open a loaded Premiere UXP panel through macOS System Events."
    )
    parser.add_argument("plugin_label", help="Panel label shown in Premiere's Window menu.")
    parser.add_argument(
        "--app-name",
        default=DEFAULT_APP_NAME,
        help=f"Premiere application name. Defaults to {DEFAULT_APP_NAME!r}.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=60,
        help="How long to keep retrying menu lookup. Defaults to 60 seconds.",
    )
    parser.add_argument("--post-open-click-x", type=int, help="Optional cliclick x coordinate after opening the panel.")
    parser.add_argument("--post-open-click-y", type=int, help="Optional cliclick y coordinate after opening the panel.")
    parser.add_argument(
        "--post-open-click-count",
        type=int,
        default=1,
        help="How many cliclick focus clicks to send after opening the panel. Defaults to 1.",
    )
    parser.add_argument(
        "--post-open-click-interval-seconds",
        type=float,
        default=0.12,
        help="Delay between post-open cliclick focus clicks. Defaults to 0.12s.",
    )
    return parser.parse_args()


def build_applescript(plugin_label: str, app_name: str, timeout_seconds: int) -> str:
    retries = max(1, timeout_seconds * 2)
    applescript_timeout = max(5, timeout_seconds + 2)
    escaped_label = plugin_label.replace('"', '\\"')
    escaped_app = app_name.replace('"', '\\"')
    return f"""
on clickMenuItemIfExists(targetMenu, itemLabel)
  tell application "System Events"
    try
      if exists menu item itemLabel of targetMenu then
        click menu item itemLabel of targetMenu
        return true
      end if
    end try
  end tell
  return false
end clickMenuItemIfExists

on clickNestedMenuItemIfExists(targetMenu, containerLabel, itemLabel)
  tell application "System Events"
    try
      if exists menu item containerLabel of targetMenu then
        set containerItem to menu item containerLabel of targetMenu
        if exists menu 1 of containerItem then
          if my clickMenuItemIfExists(menu 1 of containerItem, itemLabel) then
            return true
          end if
        end if
      end if
    end try
  end tell
  return false
end clickNestedMenuItemIfExists

on clickWindowMenu(pluginLabel, appName)
  tell application "System Events"
    tell process appName
      try
        set menuBarRef to menu bar 1
      on error
        return false
      end try
      set windowMenuNames to {{"Window", "窗口"}}
      set submenuNames to {{"Extensions", "扩展", "UXP Panels", "UXP 面板", "Adobe UXP", "UXP 增效工具", "增效工具"}}

      repeat with topMenuName in windowMenuNames
        try
          if exists menu bar item (contents of topMenuName) of menuBarRef then
            set windowMenu to menu 1 of menu bar item (contents of topMenuName) of menuBarRef

            if my clickMenuItemIfExists(windowMenu, pluginLabel) then
              return true
            end if

            repeat with submenuName in submenuNames
              if my clickNestedMenuItemIfExists(windowMenu, (contents of submenuName), pluginLabel) then
                return true
              end if
            end repeat
          end if
        end try
      end repeat
    end tell
  end tell
  return false
end clickWindowMenu

on refocusLargestPremiereWindow(appName)
  tell application "System Events"
    tell process appName
      if (count of windows) is 0 then
        return false
      end if

      set targetWindow to missing value
      set bestArea to -1

      repeat with candidateWindow in windows
        try
          set {{winWidth, winHeight}} to size of candidateWindow
          set currentArea to (winWidth * winHeight)
          if currentArea > bestArea then
            set bestArea to currentArea
            set targetWindow to candidateWindow
          end if
        end try
      end repeat

      if targetWindow is missing value then
        return false
      end if

      try
        set {{winPosX, winPosY}} to position of targetWindow
        set {{winWidth, winHeight}} to size of targetWindow
      on error
        return false
      end try

      set clickX to winPosX + 140
      if clickX > (winPosX + winWidth - 40) then
        set clickX to winPosX + (winWidth div 2)
      end if

      set clickY to winPosY + 140
      if clickY > (winPosY + winHeight - 40) then
        set clickY to winPosY + (winHeight div 2)
      end if

      click at {{clickX, clickY}}
      return true
    end tell
  end tell
end refocusLargestPremiereWindow

set pluginLabel to "{escaped_label}"
set appName to "{escaped_app}"
set retryCount to {retries}

with timeout of {applescript_timeout} seconds
  tell application "System Events"
    try
      tell process appName
        set frontmost to true
      end tell
    end try
  end tell
  delay 3

  repeat with attemptIndex from 1 to retryCount
    try
      tell application "System Events"
        tell process appName
          set frontmost to true
        end tell
      end tell
    end try

    if my clickWindowMenu(pluginLabel, appName) then
      delay 0.15
      try
        my refocusLargestPremiereWindow(appName)
      end try
      return "ok"
    end if

    delay 0.5
  end repeat

  error "Failed to find Premiere UXP panel menu item: " & pluginLabel
end timeout
"""


def run_applescript(script: str, *, timeout_seconds: int) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".applescript", delete=False, encoding="utf-8") as handle:
        handle.write(script)
        script_path = Path(handle.name)

    try:
        completed = subprocess.run(
            ["osascript", str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip() or "unknown osascript error"
            raise RuntimeError(detail)
        return completed.stdout.strip()
    finally:
        script_path.unlink(missing_ok=True)


def run_post_open_click(
    *,
    x: int | None,
    y: int | None,
    click_count: int,
    interval_seconds: float,
) -> None:
    if x is None or y is None:
        return
    for index in range(max(1, click_count)):
        subprocess.run(["cliclick", f"c:{x},{y}"], check=True)
        if index < max(1, click_count) - 1:
            time.sleep(max(0.0, interval_seconds))


def main() -> int:
    args = parse_args()
    subprocess.run(["open", "-a", args.app_name], check=True)
    output = run_applescript(
        build_applescript(
            plugin_label=args.plugin_label,
            app_name=args.app_name,
            timeout_seconds=args.timeout_seconds,
        ),
        timeout_seconds=max(5, args.timeout_seconds + 5),
    )
    run_post_open_click(
        x=args.post_open_click_x,
        y=args.post_open_click_y,
        click_count=args.post_open_click_count,
        interval_seconds=args.post_open_click_interval_seconds,
    )
    if output:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

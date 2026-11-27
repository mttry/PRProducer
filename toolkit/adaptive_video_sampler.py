#!/usr/bin/env python3
"""Select timestamped video frames using inexpensive visual-change signals."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class VideoInfo:
    duration: float
    width: int
    height: int
    fps: float


def run(argv: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[bytes]:
    if argv[0] in {"ffmpeg", "ffprobe"}:
        executable = shutil.which(argv[0])
        if executable is None and Path("/usr/bin", argv[0]).is_file():
            executable = str(Path("/usr/bin", argv[0]))
        if executable is None:
            raise FileNotFoundError(f"required media executable is unavailable: {argv[0]}")
        argv = [executable, *argv[1:]]
    return subprocess.run(
        argv,
        check=True,
        stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def video_info(path: Path) -> VideoInfo:
    completed = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture=True,
    )
    payload = json.loads(completed.stdout)
    if not payload.get("streams"):
        raise RuntimeError("source contains no visual stream")
    stream = payload["streams"][0]
    numerator, denominator = str(stream["avg_frame_rate"]).split("/", 1)
    return VideoInfo(
        duration=float(payload["format"]["duration"]),
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=float(numerator) / max(float(denominator), 1e-9),
    )


def even_scaled_height(info: VideoInfo, width: int) -> int:
    return max(2, int(round(info.height * width / info.width / 2.0) * 2))


def scan_frames(path: Path, info: VideoInfo, scan_fps: float, width: int) -> np.ndarray:
    height = even_scaled_height(info, width)
    completed = run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-an",
            "-vf",
            f"fps={scan_fps:.8f},scale={width}:{height},format=gray",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        capture=True,
    )
    frame_bytes = width * height
    count = len(completed.stdout) // frame_bytes
    if count == 0:
        # The fps filter can drop every frame of a sub-frame-interval video.
        completed = run([
            "ffmpeg", "-v", "error", "-i", str(path), "-an",
            "-frames:v", "1", "-vf", f"scale={width}:{height},format=gray",
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ], capture=True)
        count = len(completed.stdout) // frame_bytes
        if count == 0:
            raise RuntimeError("source contains no decodable video frames")
    return np.frombuffer(completed.stdout[: count * frame_bytes], dtype=np.uint8).reshape(
        count, height, width
    )


def robust_unit(values: np.ndarray) -> np.ndarray:
    low = float(np.percentile(values, 10))
    high = float(np.percentile(values, 95))
    if high <= low + 1e-9:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)


def change_signals(frames: np.ndarray, scan_fps: float) -> dict[str, np.ndarray]:
    # A small box blur and finite-difference edge map keep this dependency-light
    # on inference workers where OpenCV is intentionally not installed.
    padded = np.pad(frames.astype(np.float32), ((0, 0), (1, 1), (1, 1)), mode="edge")
    blurred = sum(
        padded[:, dy : dy + frames.shape[1], dx : dx + frames.shape[2]]
        for dy in range(3)
        for dx in range(3)
    ) / 9.0
    frame_count = len(blurred)
    adjacent = np.zeros(frame_count, dtype=np.float32)
    long_gap = np.zeros(frame_count, dtype=np.float32)
    brightness = np.zeros(frame_count, dtype=np.float32)
    edge_change = np.zeros(frame_count, dtype=np.float32)
    lag = max(2, int(round(scan_fps * 0.5)))

    edge_x = np.abs(np.diff(blurred, axis=2, prepend=blurred[:, :, :1]))
    edge_y = np.abs(np.diff(blurred, axis=1, prepend=blurred[:, :1, :]))
    edges = np.clip(edge_x + edge_y, 0, 255)
    means = blurred.mean(axis=(1, 2))
    for index in range(1, frame_count):
        adjacent[index] = np.mean(
            np.abs(blurred[index] - blurred[index - 1]), dtype=np.float64
        ) / 255.0
        brightness[index] = abs(float(means[index] - means[index - 1])) / 255.0
        edge_change[index] = np.mean(
            np.abs(edges[index] - edges[index - 1]), dtype=np.float64
        ) / 255.0
        previous = max(0, index - lag)
        long_gap[index] = np.mean(
            np.abs(blurred[index] - blurred[previous]), dtype=np.float64
        ) / 255.0

    score = (
        0.30 * robust_unit(adjacent)
        + 0.40 * robust_unit(long_gap)
        + 0.20 * robust_unit(edge_change)
        + 0.10 * robust_unit(brightness)
    )
    if frame_count >= 3:
        score = np.convolve(score, np.array([0.2, 0.6, 0.2]), mode="same")
    return {
        "score": score,
        "adjacent": adjacent,
        "long_gap": long_gap,
        "edge_change": edge_change,
        "brightness": brightness,
    }


def nearest_index(timestamp: float, scan_fps: float, frame_count: int) -> int:
    return min(frame_count - 1, max(0, int(round(timestamp * scan_fps))))


def select_indices(
    signals: dict[str, np.ndarray],
    duration: float,
    scan_fps: float,
    frame_budget: int,
) -> tuple[list[int], dict[int, str]]:
    scores = signals["score"]
    frame_count = len(scores)
    reasons: dict[int, str] = {0: "start", frame_count - 1: "end"}

    for part in range(1, 5):
        index = nearest_index(duration * part / 5.0, scan_fps, frame_count)
        reasons.setdefault(index, "uniform")

    local_peaks = [
        index
        for index in range(1, frame_count - 1)
        if scores[index] >= scores[index - 1] and scores[index] >= scores[index + 1]
    ]
    peak_floor = max(0.005, float(np.percentile(scores, 60)))
    local_peaks = [index for index in local_peaks if scores[index] >= peak_floor]
    local_peaks.sort(key=lambda index: float(scores[index]), reverse=True)
    peak_spacing = max(1, int(round(scan_fps * 0.65)))
    event_peaks: list[int] = []
    for index in local_peaks:
        if all(abs(index - selected) >= peak_spacing for selected in event_peaks):
            event_peaks.append(index)
        if len(event_peaks) >= 4:
            break

    neighbor_offset = max(1, int(round(scan_fps * 0.25)))
    for index in event_peaks:
        reasons.setdefault(index, "change_peak")
    for index in event_peaks[:3]:
        reasons.setdefault(max(0, index - neighbor_offset), "before_change")
        reasons.setdefault(min(frame_count - 1, index + neighbor_offset), "after_change")

    # Fill any remaining slots with high-scoring, temporally distinct candidates.
    minimum_gap = max(1, int(round(scan_fps * 0.18)))
    for index in np.argsort(scores)[::-1].tolist():
        if len(reasons) >= frame_budget:
            break
        if all(abs(index - selected) >= minimum_gap for selected in reasons):
            reasons[index] = "high_change"

    # If mandatory candidates exceeded the budget, preserve endpoints and choose
    # the remaining timestamps by a blend of change score and temporal coverage.
    selected = {0, frame_count - 1}
    candidates = set(reasons) - selected
    while len(selected) < min(frame_budget, frame_count) and candidates:
        def utility(index: int) -> float:
            distance = min(abs(index - prior) for prior in selected) / max(frame_count - 1, 1)
            reason_bonus = 0.25 if reasons[index] in {"change_peak", "uniform"} else 0.0
            return 0.62 * float(scores[index]) + 0.38 * distance + reason_bonus

        choice = max(candidates, key=utility)
        selected.add(choice)
        candidates.remove(choice)

    return sorted(selected), {index: reasons[index] for index in selected}


def extract_frame(source: Path, timestamp: float, target: Path, width: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{timestamp:.6f}",
            "-i",
            str(source),
            "-frames:v",
            "1",
            "-vf",
            f"scale=min({width}\\,iw):-2",
            "-q:v",
            "2",
            "-y",
            str(target),
        ]
    )


def extract_frames_once(
    source: Path,
    info: VideoInfo,
    timestamps: list[float],
    targets: list[Path],
    width: int,
) -> None:
    """Decode the source once and emit all selected frames."""
    if len(timestamps) != len(targets):
        raise ValueError("timestamps and targets must have equal lengths")
    if not targets:
        return
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
    frame_numbers = [max(0, int(round(timestamp * info.fps))) for timestamp in timestamps]
    expression = "+".join(f"eq(n\\,{number})" for number in frame_numbers)
    pattern = targets[0].parent / "selected_%03d.jpg"
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(source),
            "-an",
            "-vf",
            f"select='{expression}',scale=min({width}\\,iw):-2",
            "-vsync",
            "0",
            "-q:v",
            "2",
            "-y",
            str(pattern),
        ]
    )
    emitted = sorted(targets[0].parent.glob("selected_*.jpg"))
    if len(emitted) != len(targets):
        for path in emitted:
            path.unlink(missing_ok=True)
        for timestamp, target in zip(timestamps, targets, strict=True):
            extract_frame(source, timestamp, target, width)
        return
    for source_path, target in zip(emitted, targets, strict=True):
        source_path.replace(target)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def contact_sheet(rows: list[dict[str, Any]], target: Path, columns: int = 4) -> None:
    images = [Image.open(row["path"]).convert("RGB") for row in rows]
    cell_width = max(image.width for image in images)
    image_height = max(image.height for image in images)
    label_height = 48
    row_count = math.ceil(len(images) / columns)
    sheet = Image.new("RGB", (columns * cell_width, row_count * (image_height + label_height)), "#101216")
    draw = ImageDraw.Draw(sheet)
    font = load_font(22)
    for ordinal, (image, row) in enumerate(zip(images, rows, strict=True)):
        x = ordinal % columns * cell_width
        y = ordinal // columns * (image_height + label_height)
        sheet.paste(image, (x, y))
        label = f"#{ordinal + 1:02d}  {row['time_seconds']:.3f}s  {row['reason']}"
        draw.text((x + 10, y + image_height + 10), label, fill="#f4f6fa", font=font)
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target, quality=94)
    for image in images:
        image.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--scan-fps", type=float, default=8.0)
    parser.add_argument("--scan-width", type=int, default=320)
    parser.add_argument("--output-width", type=int, default=640)
    args = parser.parse_args()

    started = time.monotonic()
    info = video_info(args.video)
    frames = scan_frames(args.video, info, args.scan_fps, args.scan_width)
    signals = change_signals(frames, args.scan_fps)
    indices, reasons = select_indices(
        signals, info.duration, args.scan_fps, args.frames
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    targets: list[Path] = []
    timestamps: list[float] = []
    for ordinal, index in enumerate(indices):
        timestamp = min(index / args.scan_fps, max(0.0, info.duration - 1.0 / info.fps))
        target = args.output_dir / "frames" / f"frame_{ordinal:02d}_{timestamp:.3f}s.jpg"
        targets.append(target)
        timestamps.append(timestamp)
        rows.append(
            {
                "ordinal": ordinal + 1,
                "scan_frame_index": index,
                "time_seconds": round(timestamp, 6),
                "reason": reasons[index],
                "change_score": round(float(signals["score"][index]), 6),
                "path": str(target),
            }
        )
    extract_frames_once(args.video, info, timestamps, targets, args.output_width)

    sheet_path = args.output_dir / "contact_sheet_4x4.jpg"
    contact_sheet(rows, sheet_path)
    manifest = {
        "source": str(args.video),
        "video": info.__dict__,
        "settings": {
            "frame_budget": args.frames,
            "scan_fps": args.scan_fps,
            "scan_width": args.scan_width,
            "output_width": args.output_width,
            "signals": "adjacent_absdiff+0.5s_absdiff+edge_diff+brightness_diff",
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "contact_sheet": str(sheet_path),
        "frames": rows,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

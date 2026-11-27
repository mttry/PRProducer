#!/usr/bin/env python3
"""Compose reverse-render outputs from raw partial/full renders on a headless machine."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


RANGE_EPSILON_SECONDS = 1e-3
FRAME_WINDOW_TOLERANCE_SECONDS = 0.05
MAX_DURATION_DRIFT_SECONDS = 0.25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compose full reverse step videos from raw reverse renders using ffmpeg. "
            "Designed to run on a headless Linux server after uploading the reverse output directory."
        )
    )
    parser.add_argument(
        "manifest",
        nargs="?",
        default="headless_compose_manifest.json",
        help="Path to the generated headless compose manifest. Defaults to ./headless_compose_manifest.json",
    )
    parser.add_argument("--indent", type=int, default=2)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")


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
    if end_seconds <= start_seconds:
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


def normalize_time_range(start_seconds: float | None, end_seconds: float | None, *, duration_seconds: float | None = None) -> tuple[float, float] | None:
    if not isinstance(start_seconds, (int, float)) or not isinstance(end_seconds, (int, float)):
        return None
    start_value = max(0.0, float(start_seconds))
    end_value = float(end_seconds)
    if duration_seconds is not None:
        end_value = min(end_value, float(duration_seconds))
    if end_value <= start_value:
        return None
    return start_value, end_value


def resolve_partial_source_range(
    *,
    partial_duration: float,
    partial_start: float,
    partial_end: float,
    export_start: float,
    export_end: float,
    current_effective_start: float,
    current_effective_end: float,
) -> tuple[float, float, str]:
    export_duration = export_end - export_start
    declared_partial_duration = partial_end - partial_start
    if declared_partial_duration <= export_duration + MAX_DURATION_DRIFT_SECONDS:
        return partial_start, partial_end, "export_window"

    current_effective_duration = current_effective_end - current_effective_start
    is_zero_based_timeline = (
        abs(partial_start) <= FRAME_WINDOW_TOLERANCE_SECONDS
        and partial_duration + MAX_DURATION_DRIFT_SECONDS >= current_effective_end
        and declared_partial_duration + MAX_DURATION_DRIFT_SECONDS >= current_effective_end
    )
    if is_zero_based_timeline:
        return export_start, export_end, "zero_based_timeline"

    if abs(partial_duration - current_effective_duration) <= MAX_DURATION_DRIFT_SECONDS:
        source_start = export_start - current_effective_start
        return source_start, source_start + export_duration, "current_effective_window"

    raise RuntimeError(
        "Partial render duration does not match the export window, current effective window, "
        "or zero-based timeline: "
        f"file={partial_duration}, use=[{partial_start},{partial_end}], export=[{export_start},{export_end}], "
        f"current=[{current_effective_start},{current_effective_end}]"
    )


def is_complete_render_output(
    path: Path,
    *,
    expected_duration: float,
    require_audio: bool = True,
) -> bool:
    if not path.is_file():
        return False
    try:
        info = probe_media_info(path)
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError):
        return False
    duration = float(info.get("durationSeconds") or 0.0)
    return bool(
        info.get("hasVideo")
        and (info.get("hasAudio") or not require_audio)
        and abs(duration - expected_duration) <= MAX_DURATION_DRIFT_SECONDS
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
        raise RuntimeError("Differential compose requires both previous and partial renders to contain video.")
    if not previous_info["hasAudio"] or not partial_info["hasAudio"]:
        raise RuntimeError("Differential compose currently expects both previous and partial renders to contain audio.")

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

    partial_start, partial_end, partial_range_mode = resolve_partial_source_range(
        partial_duration=partial_duration,
        partial_start=partial_start,
        partial_end=partial_end,
        export_start=export_start,
        export_end=export_end,
        current_effective_start=current_effective_start,
        current_effective_end=current_effective_end,
    )
    if partial_range_mode != "export_window":
        print(
            f"Detected a {partial_range_mode} partial render; using the manifest export window "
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

    filter_parts.append("".join(concat_inputs) + f"concat=n={segment_index}:v=1:a=1[vout][aout]")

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


def compose_full_video_with_empty_patch(
    *,
    previous_full_video: Path,
    output_video: Path,
    range_start_seconds: float,
    range_end_seconds: float,
    width: int,
    height: int,
    fps: int = 25,
) -> None:
    previous_info = probe_media_info(previous_full_video)
    previous_duration = float(previous_info.get("durationSeconds") or 0.0)
    normalized_range = normalize_time_range(
        range_start_seconds,
        range_end_seconds,
        duration_seconds=previous_duration,
    )
    if normalized_range is None:
        raise RuntimeError(f"Invalid empty-patch range: start={range_start_seconds}, end={range_end_seconds}")
    start_seconds, end_seconds = normalized_range
    patch_duration = end_seconds - start_seconds

    filter_parts: list[str] = []
    concat_inputs: list[str] = []
    segment_index = 0

    if start_seconds > 1e-6:
        filter_parts.append(
            f"[0:v]trim=start=0.000000:end={start_seconds:.6f},setpts=PTS-STARTPTS[v{segment_index}]"
        )
        filter_parts.append(
            f"[0:a]atrim=start=0.000000:end={start_seconds:.6f},asetpts=PTS-STARTPTS[a{segment_index}]"
        )
        concat_inputs.extend([f"[v{segment_index}]", f"[a{segment_index}]"])
        segment_index += 1

    filter_parts.append(
        f"color=c=black:s={width}x{height}:r={fps}:d={patch_duration:.6f},setpts=PTS-STARTPTS[v{segment_index}]"
    )
    filter_parts.append(
        f"anullsrc=r=48000:cl=stereo:d={patch_duration:.6f},asetpts=PTS-STARTPTS[a{segment_index}]"
    )
    concat_inputs.extend([f"[v{segment_index}]", f"[a{segment_index}]"])
    segment_index += 1

    if end_seconds < previous_duration - 1e-6:
        filter_parts.append(
            f"[0:v]trim=start={end_seconds:.6f}:end={previous_duration:.6f},setpts=PTS-STARTPTS[v{segment_index}]"
        )
        filter_parts.append(
            f"[0:a]atrim=start={end_seconds:.6f}:end={previous_duration:.6f},asetpts=PTS-STARTPTS[a{segment_index}]"
        )
        concat_inputs.extend([f"[v{segment_index}]", f"[a{segment_index}]"])
        segment_index += 1

    filter_parts.append("".join(concat_inputs) + f"concat=n={segment_index}:v=1:a=1[vout][aout]")
    output_video.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(previous_full_video),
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


def resolve_relative(path_text: str | None, *, base_dir: Path) -> Path | None:
    if not path_text:
        return None
    path = Path(path_text)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def materialize_render_outputs_from_manifest(manifest_path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    base_dir = manifest_path.parent
    reverse_steps = payload.get("reverseSteps") or []
    video_settings = payload.get("videoSettings") or {}
    width = int(video_settings.get("width") or 960)
    height = int(video_settings.get("height") or 540)
    fps = int(video_settings.get("fps") or 25)
    previous_full_by_sequence: dict[str, Path] = {}
    base_full_by_sequence: dict[str, Path] = {}
    previous_effective_window_by_sequence: dict[str, tuple[float, float]] = {}

    composed = 0
    reused = 0
    for reverse_step in reverse_steps:
        sequence_alias = str(reverse_step.get("sequenceAlias") or "")
        render_mode = reverse_step.get("renderMode")
        final_render_path = resolve_relative(reverse_step.get("renderVideoPath"), base_dir=base_dir)
        if final_render_path is None:
            raise RuntimeError(f"Missing renderVideoPath for reverse step {reverse_step.get('reverseIndex')}")

        base_render_path = resolve_relative(reverse_step.get("baseRenderVideoPath"), base_dir=base_dir)
        if base_render_path is not None:
            base_full_by_sequence[sequence_alias] = base_render_path
            if sequence_alias not in previous_full_by_sequence:
                previous_full_by_sequence[sequence_alias] = base_render_path
            base_duration = float(probe_media_info(base_render_path).get("durationSeconds") or 0.0)
            previous_effective_window_by_sequence.setdefault(sequence_alias, (0.0, base_duration))

        current_start = reverse_step.get("postDeleteEffectiveStartSeconds")
        current_end = reverse_step.get("postDeleteEffectiveEndSeconds")
        expected_duration: float | None = None
        effective_window: tuple[float, float] | None = None
        if render_mode == "synthetic_empty":
            expected_duration = 1.0
            effective_window = (0.0, 1.0)
        elif (
            isinstance(current_start, (int, float))
            and isinstance(current_end, (int, float))
            and float(current_end) > float(current_start)
        ):
            expected_duration = float(current_end) - float(current_start)
            effective_window = (float(current_start), float(current_end))
        if (
            expected_duration is not None
            and effective_window is not None
            and is_complete_render_output(
                final_render_path,
                expected_duration=expected_duration,
                require_audio=render_mode != "synthetic_empty",
            )
        ):
            previous_full_by_sequence[sequence_alias] = final_render_path
            previous_effective_window_by_sequence[sequence_alias] = effective_window
            composed += 1
            reused += 1
            continue

        if render_mode == "synthetic_empty":
            create_empty_video(final_render_path, width=width, height=height, fps=fps, duration_seconds=1.0)
            previous_full_by_sequence[sequence_alias] = final_render_path
            previous_effective_window_by_sequence[sequence_alias] = (0.0, 1.0)
            composed += 1
            continue

        if render_mode == "uxp_export_full":
            raw_render_path = resolve_relative(reverse_step.get("rawRenderVideoPath"), base_dir=base_dir)
            if raw_render_path is None:
                raise RuntimeError(f"Missing rawRenderVideoPath for reverse step {reverse_step.get('reverseIndex')}")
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
            composed += 1
            continue

        if render_mode == "uxp_export_partial":
            raw_render_path = resolve_relative(reverse_step.get("rawRenderVideoPath"), base_dir=base_dir)
            if raw_render_path is None:
                raise RuntimeError(f"Missing rawRenderVideoPath for reverse step {reverse_step.get('reverseIndex')}")
            previous_full = previous_full_by_sequence.get(sequence_alias) or base_full_by_sequence.get(sequence_alias)
            if previous_full is None:
                raise RuntimeError(
                    f"No previous full render available for differential compose on sequence {sequence_alias} "
                    f"(reverse step {reverse_step.get('reverseIndex')})."
                )
            previous_effective_window = previous_effective_window_by_sequence.get(sequence_alias)
            if previous_effective_window is None:
                previous_duration = float(probe_media_info(previous_full).get("durationSeconds") or 0.0)
                previous_effective_window = (0.0, previous_duration)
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
            composed += 1
            continue

        if render_mode == "uxp_export_partial_empty":
            previous_full = previous_full_by_sequence.get(sequence_alias) or base_full_by_sequence.get(sequence_alias)
            if previous_full is None:
                raise RuntimeError(
                    f"No previous full render available for empty differential compose on sequence {sequence_alias} "
                    f"(reverse step {reverse_step.get('reverseIndex')})."
                )
            current_start = reverse_step.get("postDeleteEffectiveStartSeconds")
            current_end = reverse_step.get("postDeleteEffectiveEndSeconds")
            if not isinstance(current_start, (int, float)) or not isinstance(current_end, (int, float)):
                create_empty_video(
                    final_render_path,
                    width=width,
                    height=height,
                    fps=25,
                    duration_seconds=1.0,
                )
                previous_full_by_sequence[sequence_alias] = final_render_path
                previous_effective_window_by_sequence[sequence_alias] = (0.0, 1.0)
                composed += 1
                continue
            previous_effective_window = previous_effective_window_by_sequence.get(sequence_alias)
            if previous_effective_window is None:
                previous_duration = float(probe_media_info(previous_full).get("durationSeconds") or 0.0)
                previous_effective_window = (0.0, previous_duration)
            trim_video_segment(
                input_video=previous_full,
                output_video=final_render_path,
                start_seconds=float(current_start) - float(previous_effective_window[0]),
                end_seconds=float(current_end) - float(previous_effective_window[0]),
            )
            previous_full_by_sequence[sequence_alias] = final_render_path
            previous_effective_window_by_sequence[sequence_alias] = (
                float(current_start),
                float(current_end),
            )
            composed += 1
            continue

        raise RuntimeError(f"Unknown render mode for reverse step {reverse_step.get('reverseIndex')}: {render_mode}")

    return {
        "composedStepCount": composed,
        "reusedStepCount": reused,
        "reverseStepCount": len(reverse_steps),
        "baseDirectory": str(base_dir),
    }


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest).expanduser().resolve()
    payload = load_json(manifest_path)
    summary = materialize_render_outputs_from_manifest(manifest_path, payload)
    write_json(manifest_path.with_name("headless_compose_result.json"), summary, indent=args.indent)
    print(json.dumps(summary, ensure_ascii=False, indent=args.indent))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

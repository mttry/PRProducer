"""Caption-aligned change sampling for Qwen3.5 video inputs."""
from __future__ import annotations

import math
from pathlib import Path


def frame_budget(duration: float) -> int:
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('video must have a positive finite duration')
    if duration < 0.5:
        return 1
    budget = min(16, math.floor(duration * 2 + 1e-8))
    # Prefer complete temporal patches without exceeding the sampling budget.
    return budget if budget == 1 else budget // 2 * 2


def select_frame_numbers(path: str, total_frames: int, fps: float) -> list[int]:
    duration = total_frames / fps
    if duration < 0.5:
        # A single-frame exception has no temporal selection to optimize.
        return [(total_frames - 1) // 2]
    import adaptive_video_sampler as sampler
    info = sampler.video_info(Path(path))
    budget = min(frame_budget(duration), total_frames)
    scan_fps = min(8.0, max(0.25, 320.0 / max(info.duration, 1.0)))
    frames = sampler.scan_frames(Path(path), info, scan_fps, 320)
    signals = sampler.change_signals(frames, scan_fps)
    if budget == 1:
        indices = [int(signals['score'].argmax())]
    else:
        indices, _ = sampler.select_indices(signals, info.duration, scan_fps, budget)
    return sorted({min(total_frames - 1, round(index / scan_fps * fps)) for index in indices})


def _read_selected_frames_pyav(path: str, indices: list[int]):
    """Decode selected frames when Decord cannot batch variable-size frames."""
    import av
    import numpy as np
    from PIL import ImageOps

    wanted = set(indices)
    selected = {}
    with av.open(path) as container:
        for number, frame in enumerate(container.decode(video=0)):
            if number in wanted:
                selected[number] = frame.to_image().convert('RGB')
                if len(selected) == len(wanted):
                    break
    missing = wanted.difference(selected)
    if missing:
        raise RuntimeError(f"PyAV could not decode selected frames {sorted(missing)} from {path}")
    size = selected[indices[0]].size
    return np.stack([
        np.asarray(ImageOps.pad(selected[number], size, color=(0, 0, 0)))
        for number in indices
    ])


def _probe_video_ffmpeg(path: str):
    """Measure frames when Decord cannot initialize a valid video container."""
    import json
    import subprocess
    from fractions import Fraction

    result = subprocess.run([
        'ffprobe', '-v', 'error', '-threads', '8', '-count_frames',
        '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,avg_frame_rate,r_frame_rate,nb_read_frames',
        '-of', 'json', path,
    ], check=True, capture_output=True, text=True, timeout=180)
    if result.stderr.strip():
        raise RuntimeError(f'FFprobe reported video errors for {path}: {result.stderr}')
    stream = json.loads(result.stdout)['streams'][0]
    rate = stream['avg_frame_rate']
    if rate in ('0/0', '0/1', 'N/A'):
        rate = stream['r_frame_rate']
    fps = float(Fraction(rate))
    total_frames = int(stream['nb_read_frames'])
    if not math.isfinite(fps) or fps <= 0 or total_frames <= 0:
        raise ValueError(f'Invalid frame metadata for {path}')
    return total_frames, fps, int(stream['width']), int(stream['height'])


def _read_selected_frames_ffmpeg(path: str, indices: list[int], width: int, height: int):
    import subprocess
    import numpy as np

    selection = '+'.join(f'eq(n,{number})' for number in indices)
    result = subprocess.run([
        'ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-threads', '8', '-filter_threads', '1', '-i', path,
        '-an', '-vf', f'select={selection.replace(",", chr(92) + ",")},format=rgb24',
        '-vsync', '0', '-frames:v', str(len(indices)), '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-threads', '1', 'pipe:1',
    ], check=True, capture_output=True, timeout=180)
    expected = len(indices) * height * width * 3
    if len(result.stdout) != expected:
        raise RuntimeError(f'FFmpeg could not decode all selected frames from {path}')
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(len(indices), height, width, 3).copy()


def read_video(ele):
    import decord
    import torch
    if ele.get('video_start') is not None or ele.get('video_end') is not None:
        raise ValueError('saliency sampling currently requires a complete video, not a time slice')
    path = str(ele['video']).removeprefix('file://')
    try:
        reader = decord.VideoReader(path, num_threads=1)
        fps = float(reader.get_avg_fps())
        total_frames = len(reader)
        if not math.isfinite(fps) or fps <= 0 or total_frames <= 0:
            raise ValueError(f'Decord returned invalid frame metadata for {path}')
    except (decord.DECORDError, ValueError) as error:
        import sys
        print(f'[qwen35_saliency] Decord initialization failed; FFmpeg fallback: {path}: {error}', file=sys.stderr)
        total_frames, fps, width, height = _probe_video_ffmpeg(path)
        reader = None
    indices = select_frame_numbers(path, total_frames, fps)
    try:
        frames = (_read_selected_frames_ffmpeg(path, indices, width, height)
                  if reader is None else reader.get_batch(indices).asnumpy())
    except decord.DECORDError as error:
        import sys
        print(f"[qwen35_saliency] Decord batch decode failed; PyAV fallback: {path}: {error}", file=sys.stderr)
        frames = _read_selected_frames_pyav(path, indices)
    video = torch.from_numpy(frames).permute(0, 3, 1, 2)
    metadata = dict(fps=fps, frames_indices=indices, total_num_frames=total_frames)
    return video, metadata, len(indices) / (total_frames / fps)


def install():
    from qwen_vl_utils import vision_process
    import os
    if False:  # profiling hook from the research runtime (profile_short_train) is not shipped
        from profile_short_train import record
        import time
        import qwen_vl_utils
        original = vision_process.fetch_video
        def measured(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                record('video_load', seconds=time.perf_counter()-start)
        measured._profiled = True
        vision_process.fetch_video = qwen_vl_utils.fetch_video = measured
    # ms-swift later rewrites VIDEO_READER_BACKENDS while loading the model.
    # Pin its assignments too, or training silently reverts to uniform sampling
    # and fails on the one-frame short-video exception.
    class PinnedSaliencyBackends(dict):
        def __setitem__(self, name, backend):
            if name in self:
                backend = read_video
            super().__setitem__(name, backend)

    vision_process.VIDEO_READER_BACKENDS = PinnedSaliencyBackends(
        {name: read_video for name in vision_process.VIDEO_READER_BACKENDS}
    )

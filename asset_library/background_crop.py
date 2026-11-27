"""Prepare full-frame backgrounds before visual candidate review."""
from __future__ import annotations

from prp_config import alias_path
import json
import math
from pathlib import Path
import subprocess

from PIL import Image, ImageOps


def _can_reuse_video(stream, width, height):
    """Reuse only a matching canvas with square pixels and no display transform."""
    from fractions import Fraction
    if (stream.get('width'), stream.get('height')) != (width, height):
        return False
    sar = stream.get('sample_aspect_ratio')
    # Unspecified SAR is displayed as square pixels, just as setsar=1 below.
    if sar not in (None, 'N/A', '0:1'):
        try:
            if Fraction(str(sar).replace(':', '/')) != 1:
                return False
        except (ValueError, ZeroDivisionError):
            return False
    try:
        rotation = float(stream.get('tags', {}).get('rotate', 0))
    except (TypeError, ValueError):
        return False
    if not math.isfinite(rotation) or rotation % 360:
        return False
    # A display matrix may also mirror/skew the image; let FFmpeg handle it.
    return not any('rotation' in side or side.get('side_data_type') == 'Display Matrix'
                   for side in stream.get('side_data_list', []))


def prepare_background(candidate, kind, width, height, directory):
    """Prepare a centered background, reusing matching videos; never overwrite input."""
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (width, height)):
        raise ValueError('Background cropping requires positive integer output dimensions')
    if kind not in ('image', 'video'):
        raise ValueError('Only image/video backgrounds can be cropped')
    source = Path(candidate.get('source_path') or candidate.get('path') or '')
    source = alias_path(source)
    from prproducer.creative_local_cache import cached_source
    source = cached_source(source)
    if not source.is_file():
        raise ValueError('Background source is unavailable: ' + str(source))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ('background.png' if kind == 'image' else 'background.mp4')
    if source.resolve() == target.resolve():
        raise ValueError('Background crop must not overwrite its source')
    operation = 'scale_to_cover_center_crop'
    if kind == 'image':
        with Image.open(source) as original:
            image = ImageOps.exif_transpose(original).convert('RGBA')
            source_width, source_height = image.size
            ratio = max(width / source_width, height / source_height)
            scaled = (math.ceil(source_width * ratio), math.ceil(source_height * ratio))
            image = image.resize(scaled, Image.Resampling.LANCZOS)
            left, top = (scaled[0] - width) // 2, (scaled[1] - height) // 2
            image.crop((left, top, left + width, top + height)).save(target)
    else:
        if width % 2 or height % 2:
            raise ValueError('Video background output dimensions must be even')
        metadata = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_streams', '-of', 'json', str(source)]))
        stream = metadata['streams'][0]
        source_width, source_height = stream['width'], stream['height']
        if _can_reuse_video(stream, width, height):
            target = source
            operation = 'reuse_matching_background'
        else:
            # No frame-rate or time-range override: preserve the complete source.
            subprocess.run([
                'ffmpeg', '-v', 'error', '-y', '-i', str(source),
                '-map', '0:v:0', '-map', '0:a?',
                '-vf', f'scale={width}:{height}:force_original_aspect_ratio=increase:force_divisible_by=2,'
                       f'crop={width}:{height}:(iw-ow)/2:(ih-oh)/2,setsar=1',
                '-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p',
                '-c:a', 'aac', '-movflags', '+faststart', '-threads', '2', str(target)
            ], check=True, capture_output=True)
    report = {'operation': operation, 'original_path': str(source),
              'prepared_path': str(target), 'source_dimensions': [source_width, source_height],
              'output_dimensions': [width, height]}
    (directory / 'background_crop.json').write_text(json.dumps(report, indent=2))
    prepared = {**candidate, 'path': str(target), 'source_path': str(target),
                'width': width, 'height': height, 'background_crop': report}
    # Captions describing the original framing are not evidence for the crop.
    prepared.pop('caption', None)
    return prepared

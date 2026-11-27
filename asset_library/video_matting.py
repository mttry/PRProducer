"""General-object framewise video cutout; no color-key or human-only model."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import tempfile

from asset_library.alpha_validation import inspect_alpha


def needs_cutout(item):
    if item.get('type') != 'video' or item.get('composition_role') != 'foreground':
        return False
    if item.get('asset_class') in ('effect', 'mask'):
        raise ValueError('Effect/mask segmentation is forbidden')
    decision = item.get('_fulfillment', {}).get('result', {}).get('cutout_decision', {})
    if not isinstance(decision.get('needs_cutout'), bool):
        raise ValueError('Foreground video is missing the visual reviewer cutout decision')
    return decision['needs_cutout']


def probe(path):
    result = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-show_streams', '-of', 'json', str(path)]))
    video = next(s for s in result['streams'] if s['codec_type'] == 'video')
    rate = Fraction(video['r_frame_rate'])
    if rate <= 0 or Fraction(video['avg_frame_rate']) != rate:
        raise ValueError('Video cutout currently requires constant frame rate; will not silently retime VFR')
    return video


def read_frame(pipe, size):
    data = bytearray()
    while len(data) < size:
        chunk = pipe.read(size - len(data))
        if not chunk:
            if data:
                raise ValueError('Incomplete decoded video frame')
            return None
        data.extend(chunk)
    return bytes(data)


def cutout_file(source, target, segment=None):
    """Preserve dimensions, frame count, frame rate, audio and original file."""
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise ValueError('Cutout must not overwrite its source')
    existing = inspect_alpha(source, 'video')
    if existing['usable']:
        return {'mode': 'existing_alpha', 'path': str(source), 'alpha_validation': existing}
    video = probe(source)
    width, height, rate = video['width'], video['height'], video['r_frame_rate']
    if segment is None:
        from rembg import new_session, remove
        os.environ.setdefault('U2NET_HOME', str(Path(__file__).parent / 'models/matting'))
        os.environ.setdefault('OMP_NUM_THREADS', '1')
        session = new_session('isnet-general-use', providers=['CPUExecutionProvider'])
        # Use the model's soft alpha directly. Image-style iterative foreground
        # estimation is very expensive on near-empty particle animation frames.
        segment = lambda frame: remove(frame, session=session, alpha_matting=False).convert('RGBA')
    from PIL import Image
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='video-matting-', dir=target.parent) as temporary:
        working = Path(temporary) / 'foreground.mov'
        with tempfile.TemporaryFile() as decode_errors, tempfile.TemporaryFile() as encode_errors:
            decoder = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', str(source),
                '-map', '0:v:0', '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                '-threads', '1', 'pipe:1'], stdout=subprocess.PIPE, stderr=decode_errors)
            encoder = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo',
                '-pix_fmt', 'rgba', '-s', f'{width}x{height}', '-r', rate, '-i', 'pipe:0',
                '-i', str(source), '-map', '0:v:0', '-map', '1:a?', '-c:v', 'qtrle',
                '-pix_fmt', 'argb', '-threads', '1', '-c:a', 'copy', str(working)],
                stdin=subprocess.PIPE, stderr=encode_errors)
            frames = 0
            try:
                while True:
                    raw = read_frame(decoder.stdout, width * height * 3)
                    if raw is None:
                        break
                    rgba = segment(Image.frombytes('RGB', (width, height), raw)).convert('RGBA')
                    if rgba.size != (width, height):
                        raise ValueError('Segmentation changed frame dimensions')
                    encoder.stdin.write(rgba.tobytes())
                    frames += 1
                    if frames == 1 or frames % 30 == 0:
                        print(f'video_cutout frames={frames}', flush=True)
                decoder.stdout.close()
                encoder.stdin.close()
                if decoder.wait() or encoder.wait():
                    decode_errors.seek(0); encode_errors.seek(0)
                    raise RuntimeError((decode_errors.read() + encode_errors.read()).decode(errors='replace'))
            finally:
                for process in (decoder, encoder):
                    if process.poll() is None:
                        process.kill()
                    process.wait()
                decoder.stdout.close()
                encoder.stdin.close()
        actual = probe(working)
        if frames != int(video['nb_read_frames']) or frames != int(actual['nb_read_frames']):
            raise ValueError('Cutout frame count differs from source')
        alpha = inspect_alpha(working, 'video')
        if not alpha['usable']:
            raise ValueError('Video segmentation produced no usable foreground/alpha')
        working.replace(target)
    return {'mode': 'framewise_subject_matting', 'model': 'isnet-general-use',
        'temporal_model': False, 'original_path': str(source), 'path': str(target),
        'width': width, 'height': height, 'frame_rate': rate, 'frames': frames,
        'alpha_validation': alpha}


def prepare_video(item, source, directory):
    if not needs_cutout(item):
        return Path(source)
    source = Path(source)
    target = Path(directory) / (source.stem + '.cutout.mov')
    report = target.with_suffix('.json')
    identity = {'path': str(source.resolve()), 'size': source.stat().st_size,
                'mtime_ns': source.stat().st_mtime_ns}
    metadata = json.loads(report.read_text()) if report.exists() else None
    if not metadata or metadata.get('source_identity') != identity or not Path(metadata['path']).exists():
        python = os.environ.get('ASSET_MATTING_PYTHON', str(
            Path(tempfile.gettempdir()) / 'filmediting-image-matting/bin/python'))
        from prproducer.creative_local_cache import cached_source
        subprocess.run([python, str(cached_source(Path(__file__).resolve())), str(source), str(target)],
                       check=True, timeout=7200)
        metadata = json.loads(report.read_text())
    path = Path(metadata['path'])
    if not inspect_alpha(path, 'video')['usable']:
        raise ValueError('Prepared foreground video has no usable alpha')
    item.setdefault('_fulfillment', {})['video_postprocessing'] = metadata
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    metadata = cutout_file(args.source, args.target)
    metadata['source_identity'] = {'path': str(args.source.resolve()),
        'size': args.source.stat().st_size, 'mtime_ns': args.source.stat().st_mtime_ns}
    args.target.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)

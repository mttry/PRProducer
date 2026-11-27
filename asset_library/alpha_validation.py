"""Pixel-level matte validation; container/codec labels are not sufficient.

A mask does not need alpha to work: Premiere's Track Matte reads either the matte
layer's alpha or its luminance (``compositeUsing`` matte_alpha / matte_luma), and the
annotated training data uses both. Roughly a third of the mask library carries no
alpha at all and is instead high-contrast black-and-white footage, so a mask is
accepted when EITHER signal is usable.
"""
import json
from pathlib import Path
import re
import subprocess
import tempfile

from PIL import Image


# A luminance matte needs real black-to-white separation, not a mid-grey wash. Stated
# as a fraction of the full range because signalstats reports values in the source's
# own bit depth: a 10-bit matte peaks near 1023, not 255. The black-and-white mask
# sources measure far above this; it only rejects flat footage.
MIN_LUMA_RANGE_RATIO = 0.59
# A luma matte is black-and-white footage: mid-grey is the signal, not a colour.
# Live-action carriers measure SATAVG well above this (observed 2.3 and 10.9) while
# every black-and-white matte measures 0.00, so colour is what tells them apart —
# contrast alone does not, since ordinary footage also spans near-black to near-white.
MAX_LUMA_SATURATION = 1.5


def luma_depth(path):
    """Bit depth of the luma plane, so a 10/12-bit matte is not judged on an 8-bit scale."""
    probe = subprocess.run([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=pix_fmt,bits_per_raw_sample', '-of', 'json', str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120)
    try:
        stream = (json.loads(probe.stdout or b'{}').get('streams') or [{}])[0]
    except ValueError:
        stream = {}
    declared = stream.get('bits_per_raw_sample')
    if declared and str(declared).isdigit() and 8 <= int(declared) <= 16:
        return int(declared)
    found = re.search(r'p(\d{1,2})(?:le|be)?$', str(stream.get('pix_fmt') or ''))
    return int(found[1]) if found and 8 <= int(found[1]) <= 16 else 8


def inspect_luma(path, kind):
    """Luminance range of a matte source, for masks with no usable alpha."""
    path = Path(path)
    if kind == 'image':
        with Image.open(path) as image:
            low, high = image.convert('L').getextrema()
        lows, highs, averages, depth = [low], [high], [], 8
    elif kind == 'video':
        with tempfile.TemporaryFile() as errors:
            process = subprocess.run([
                'ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:v:0',
                '-vf', 'scale=640:-2,signalstats,metadata=print:file=-', '-threads', '1',
                '-f', 'null', '-'], stdout=subprocess.PIPE, stderr=errors, timeout=900)
            if process.returncode:
                errors.seek(0)
                return {'usable': False, 'reason': 'Luminance measurement failed',
                        'decoder_error': errors.read(2048).decode(errors='replace')}
        report = process.stdout.decode(errors='replace')
        saturation = [float(v) for v in re.findall(r'signalstats\.SATAVG=([\d.]+)', report)]
        lows = [int(v) for v in re.findall(r'signalstats\.YMIN=(\d+)', report)]
        highs = [int(v) for v in re.findall(r'signalstats\.YMAX=(\d+)', report)]
        averages = [float(v) for v in re.findall(r'signalstats\.YAVG=([\d.]+)', report)]
        if not lows or not highs:
            return {'usable': False, 'reason': 'No luminance statistics in source'}
        depth = luma_depth(path)
    else:
        raise ValueError('Matte validation supports only image/video')
    low, high = min(lows), max(highs)
    full = float(2 ** depth - 1)
    ratio = (high - low) / full
    mean_saturation = round(sum(saturation) / len(saturation), 3) if saturation else None
    contrast = ratio >= MIN_LUMA_RANGE_RATIO
    grey = mean_saturation is None or mean_saturation <= MAX_LUMA_SATURATION
    usable = contrast and grey
    if not contrast:
        reason = (f'Luminance range {ratio:.0%} of {depth}-bit scale is below '
                  f'{MIN_LUMA_RANGE_RATIO:.0%}')
    elif not grey:
        reason = (f'Coloured source (mean saturation {mean_saturation}); a luma matte '
                  'must be black-and-white')
    else:
        reason = (f'High-contrast black-and-white luminance usable as a matte '
                  f'({ratio:.0%} of range)')
    value = {'usable': usable, 'luma_min': low, 'luma_max': high,
             'luma_range': high - low, 'luma_range_ratio': round(ratio, 4),
             'mean_saturation': mean_saturation, 'max_saturation': MAX_LUMA_SATURATION,
             'bit_depth': depth, 'minimum_range_ratio': MIN_LUMA_RANGE_RATIO,
             'frames_measured': len(lows), 'reason': reason}
    if averages:
        # Recorded for the reviewer to judge the reveal; not part of acceptance.
        value.update(mean_luma_first=round(averages[0], 2), mean_luma_last=round(averages[-1], 2),
                     mean_luma_spread=round(max(averages) - min(averages), 2))
    return value


def inspect_alpha(path, kind, *, mask=False):
    """Alpha evidence; for a mask, also the luma fallback and how the matte moves."""
    report = _inspect_alpha_only(path, kind)
    if not mask:
        return report
    if not report.get('usable'):
        try:
            report['luma'] = inspect_luma(path, kind)
        except Exception as exc:
            report['luma'] = {'usable': False, 'reason': f'{type(exc).__name__}: {exc}'}
    channel = 'alpha' if report.get('usable') else (
        'luma' if (report.get('luma') or {}).get('usable') else None)
    if channel:
        try:
            profile = signal_profile(path, kind, channel)
            residual = None
            if kind == 'video' and max(v for _, v in profile) - min(v for _, v in profile) >= STATIC_SIGNAL_SPREAD:
                residual = residual_profile(path, channel, profile[0][1] >= 0.5, [t for t, _ in profile])
            report['matte_motion'] = matte_motion(profile, residual)
        except Exception as exc:
            report['matte_motion'] = {'error': f'{type(exc).__name__}: {exc}'}
    return report


# A matte whose mean signal moves less than this is a fixed shape, not a reveal.
STATIC_SIGNAL_SPREAD = 0.25
# The consumer counts as fully revealed, and seamless once the matte ends, past this.
CLEAN_SIGNAL_END = 0.10
# Reveal completeness is judged per pixel, not on the mean: a matte that leaves a thin
# edge sliver (0.7% of the frame in one library matte) still pops when its track ends.
FULL_REVEAL_RESIDUAL = 0.005
# Before this residual nothing is revealed yet: a leading blank stretch to trim.
REVEAL_START_RESIDUAL = 0.99
REVEAL_START_SIGNAL_DELTA = 0.02


def residual_profile(path, channel, reverse, times=None, size=(160, 90)):
    """Per frame, the fraction of pixels where the consumer is still not visible."""
    import numpy
    width, height = size
    chain = ('alphaextract,' if channel == 'alpha' else '') + f'scale={width}:{height},format=gray'
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:v:0', '-vf', chain,
                          '-threads', '1', '-vsync', '0', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, timeout=900, check=True).stdout
    frames = numpy.frombuffer(raw, numpy.uint8).reshape(-1, height, width) / 255.0
    visibility = 1.0 - frames if reverse else frames
    residual = (visibility < 0.9).mean(axis=(1, 2))
    if not times or len(times) != len(residual):
        duration = float(subprocess.check_output([
            'ffprobe', '-v', 'error', '-show_entries', 'format=duration',
            '-of', 'default=nw=1:nk=1', str(path)], timeout=60))
        times = [duration * i / max(1, len(residual)) for i in range(len(residual))]
    return [(round(t, 4), float(r)) for t, r in zip(times, residual)]


def signal_profile(path, kind, channel):
    """(seconds, mean matte signal in 0..1) per frame, for alpha or luminance."""
    if kind == 'image':
        with Image.open(path) as image:
            plane = (image.convert('RGBA').getchannel('A') if channel == 'alpha'
                     else image.convert('L'))
            values = list(plane.getdata())
        return [(0.0, sum(values) / (255.0 * len(values)))]
    depth = luma_depth(path)
    chain = (['alphaextract'] if channel == 'alpha' else []) + [
        'scale=640:-2', 'signalstats', 'metadata=print:file=-']
    output = subprocess.run([
        'ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:v:0', '-vf', ','.join(chain),
        '-threads', '1', '-f', 'null', '-'], stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, timeout=900, check=True).stdout.decode(errors='replace')
    full, profile, moment = float(2 ** depth - 1), [], None
    for line in output.splitlines():
        found = re.search(r'pts_time:([\d.]+)', line)
        if found:
            moment = float(found[1])
            continue
        found = re.search(r'signalstats\.YAVG=([\d.]+)', line)
        if found and moment is not None:
            profile.append((moment, min(1.0, float(found[1]) / full)))
    if not profile:
        raise ValueError('No matte signal statistics')
    start = profile[0][0]
    return [(round(t - start, 4), v) for t, v in profile]


def matte_motion(profile, residual=None):
    """Inversion and reveal timing, measured rather than left to the Editor.

    Premiere and our renderer both read an EMPTY matte track as zero signal, so a
    non-inverted consumer disappears once its matte ends and an inverted one stays.
    In the training GT the matte's first frame decides the flag without exception:
    a bright start is inverted, a dark start is not (7/7 ink and liquid mattes).
    Reveal start and end come from the per-pixel residual (pixels still hiding the
    consumer); without it, the mean signal stands in for a uniform matte.
    """
    values = [v for _, v in profile]
    low, high = min(values), max(values)
    base = {'signal_start': round(values[0], 4), 'signal_min': round(low, 4),
            'signal_max': round(high, 4), 'frames': len(values),
            'duration_seconds': profile[-1][0]}
    if high - low < STATIC_SIGNAL_SPREAD:
        return {**base, 'static': True, 'reverse': None, 'reveal_start_seconds': None,
                'reveal_end_seconds': None, 'persists_after_end': False, 'normalizable': False,
                'summary': 'Fixed matte shape: it constrains the consumer, it does not reveal it.'}
    reverse = values[0] >= 0.5
    if residual is None:
        residual = [(t, 1.0 - ((1.0 - v) if reverse else v)) for t, v in profile]
    start = next((t for t, r in residual if r < REVEAL_START_RESIDUAL), residual[0][0])
    # A soft-edged matte (e.g. a feathered iris) brightens as a whole before any pixel crosses
    # the residual threshold; the reveal starts when the mean signal leaves its first value.
    moving = next((t for t, v in profile if abs(v - values[0]) > REVEAL_START_SIGNAL_DELTA), start)
    start = min(start, moving)
    end = next((t for t, r in residual if r <= FULL_REVEAL_RESIDUAL), None)
    least = min(r for _, r in residual)
    complete = end is not None
    persists = reverse and complete
    normalizable = (not reverse) and complete
    if not complete:
        summary = (f'Incomplete reveal: {least:.1%} of the frame never shows the consumer, so it '
                   'would pop into view when the matte ends.')
    else:
        summary = (f"{'Inverted' if reverse else 'Non-inverted'} matte; reveal runs "
                   f"{start:.2f}s-{end:.2f}s. " + ('The consumer stays fully visible after the matte ends.'
                   if persists else 'The consumer disappears once the matte ends unless the matte '
                   'is negated during preparation.'))
    return {**base, 'static': False, 'reverse': reverse,
            'reveal_start_seconds': start, 'reveal_end_seconds': end,
            'min_unrevealed_fraction': round(least, 4),
            'persists_after_end': persists,
            # A dark-to-light matte reveals fully but leaves an empty (zero) track behind.
            # Negated into a light-to-dark luma matte it reveals identically and persists.
            'normalizable': normalizable,
            'summary': summary}


def _inspect_alpha_only(path, kind):
    path = Path(path)
    low, high, samples = 255, 0, 0
    if kind == 'image':
        with Image.open(path) as image:
            if 'A' not in image.getbands() and 'transparency' not in image.info:
                return {'usable': False, 'reason': 'No source alpha channel'}
            alpha = image.convert('RGBA').getchannel('A')
            low, high = alpha.getextrema()
            samples = image.width * image.height
    elif kind == 'video':
        # Decode every frame, without scaling: even a tiny effect must retain alpha.
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen([
                'ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:v:0',
                '-vf', 'alphaextract', '-pix_fmt', 'gray', '-vsync', '0', '-f', 'rawvideo',
                '-threads', '1', 'pipe:1'], stdout=subprocess.PIPE, stderr=errors)
            try:
                while True:
                    chunk = process.stdout.read(1024 * 1024)
                    if not chunk:
                        break
                    samples += len(chunk)
                    low, high = min(low, min(chunk)), max(high, max(chunk))
                code = process.wait()
            finally:
                process.stdout.close()
                if process.poll() is None:
                    process.kill()
                    process.wait()
            if code:
                errors.seek(0)
                return {'usable': False, 'reason': 'Source alpha extraction failed',
                        'decoder_error': errors.read(2048).decode(errors='replace')}
    else:
        raise ValueError('Alpha validation supports only image/video')
    usable = samples > 0 and low < 255 and high > 0
    return {'usable': usable, 'alpha_min': low, 'alpha_max': high,
            'pixel_samples': samples, 'coverage': 'all_pixels_all_frames',
            'reason': 'Contains transparent and visible pixels' if usable else
                      'Entirely opaque, entirely transparent, or empty'}


def require_effect_alpha(path, kind, directory):
    report = {'source': str(path), **inspect_alpha(path, kind)}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'effect_alpha_validation.json').write_text(json.dumps(report, indent=2))
    if not report['usable']:
        raise ValueError('Effect requires existing usable alpha: ' + report['reason'])
    return report


def validate_effect_compositing(alpha, decision, *, mask=False):
    """Opaque overlays require an explicit, evidence-grounded reviewer decision."""
    motion = alpha.get('matte_motion') or {}
    measured = {f'matte_{k}': motion[k] for k in
                ('static', 'reverse', 'reveal_start_seconds', 'reveal_end_seconds',
                 'persists_after_end', 'normalizable', 'summary')
                if k in motion}
    if alpha.get('usable'):
        return {'blend_mode': 'normal', 'reason': 'Verified source alpha',
                **({'matte_channel': 'alpha', **measured} if mask else {})}
    luma = alpha.get('luma') or {}
    if mask and luma.get('usable'):
        # Drives Track Matte in matte_luma mode; the mask is never a visible layer.
        return {'blend_mode': 'normal', 'matte_channel': 'luma',
                'reason': luma.get('reason', 'Usable luminance matte signal'),
                'luma_range': luma.get('luma_range'), **measured}
    if mask:
        raise ValueError('Mask requires usable source alpha or high-contrast luminance: '
                         + str(luma.get('reason') or alpha.get('reason')))
    mode = str((decision or {}).get('blend_mode', '')).strip().lower()
    reason = (decision or {}).get('compositing_reason')
    if ((decision or {}).get('overlay_suitable') is True
            and mode in ('screen', 'multiply', 'overlay')
            and isinstance(reason, str) and reason.strip()):
        return {'blend_mode': mode, 'reason': reason}
    raise ValueError('Opaque effect requires reviewer-confirmed overlay suitability, '
                     'a supported non-Normal blend mode and visible-evidence reason')


def require_effect_compositing(path, kind, directory, decision, *, mask=False):
    report = {'source': str(path), **inspect_alpha(path, kind, mask=mask)}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'effect_alpha_validation.json').write_text(json.dumps(report, indent=2))
    report['compositing'] = validate_effect_compositing(report, decision, mask=mask)
    (directory / 'effect_compositing_validation.json').write_text(json.dumps(report, indent=2))
    return report

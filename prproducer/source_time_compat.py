"""Intersect creative insert source intervals with actual finite media duration."""
from __future__ import annotations

import copy
import json
import math
import subprocess
from pathlib import Path


def verify_static_image(path):
    """Verify the selected still file; filenames do not establish import mode."""
    from PIL import Image
    path = Path(path)
    with Image.open(path) as image:
        if getattr(image, 'n_frames', 1) != 1:
            raise ValueError(f'Animated source must use timed-media handling: {path}')


def normalize_insert_source_times(calls, source_kind, source_path=None):
    """Static images prefer timeline duration; timed media prefer valid source out.

    Preserve source in, timeline start, keyframes, and original calls. The caller
    must still intersect timed media with its finite duration after this step.
    """
    if not any(call.get('tool') == 'create_clip_from_project_item' for call in calls):
        return copy.deepcopy(calls), []
    if source_kind in {'image_sequence', 'frame_sequence'}:
        raise ValueError('Image sequence must be prepared as a timed video source')
    if source_kind not in {'image', 'video', 'audio', 'sequence'}:
        return copy.deepcopy(calls), []
    if source_kind == 'image':
        if source_path is None:
            raise ValueError('Static-image classification requires the actual source')
        verify_static_image(source_path)
    result, changes = copy.deepcopy(calls), []
    def finite(value):
        try:
            value = float(value)
            return value if math.isfinite(value) else None
        except (TypeError, ValueError):
            return None
    for index, call in enumerate(result):
        if call.get('tool') != 'create_clip_from_project_item':
            continue
        args = call['args']
        before = copy.deepcopy(args)
        start = finite(args.get('startTimeSeconds', 0))
        source_in = finite(args.get('sourceInSeconds', 0))
        if start is None or source_in is None:
            raise ValueError('Invalid timeline start or source in')
        end = finite(args.get('endTimeSeconds'))
        duration = finite(args.get('durationSeconds'))
        if end is None and duration is not None:
            end = start + duration
        source_out = finite(args.get('sourceOutSeconds'))
        if 'sourceOutSeconds' not in args and duration is not None:
            source_out = source_in + duration
        timeline_valid = end is not None and end > start
        source_valid = source_out is not None and source_out > source_in
        if source_kind == 'image' and timeline_valid:
            source_out = source_in + (end - start)
            rule = 'static_image_prefers_timeline_duration'
        elif source_valid:
            end = start + (source_out - source_in)
            rule = 'valid_source_interval_preferred'
        elif timeline_valid:
            source_out = source_in + (end - start)
            rule = 'invalid_source_out_fallback_to_timeline_duration'
        else:
            raise ValueError('Neither timeline nor source interval has positive finite duration')
        args['sourceOutSeconds'] = source_out
        args['endTimeSeconds'] = end
        if 'durationSeconds' in args:
            args['durationSeconds'] = source_out - source_in
        if args != before:
            changes.append({'call_index': index, 'source_kind': source_kind,
                            'rule': rule, 'before': before, 'after': copy.deepcopy(args)})
    return result, changes


def media_duration(path):
    result = subprocess.run(
        ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
         '-of', 'json', str(path)], check=True, capture_output=True, text=True)
    duration = float(json.loads(result.stdout)['format']['duration'])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Source media has no positive finite duration')
    return duration


def intersect_insert_source_times(calls, duration):
    """Return copies and an audit; leave non-insert calls/keyframes untouched.

    Call only for timed video/audio sources, never still images or text.
    Empty intersections fail explicitly rather than creating a zero-length clip.
    """
    duration = float(duration)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Source media has no positive finite duration')
    result = copy.deepcopy(calls)
    changes = []
    for index, call in enumerate(result):
        if call.get('tool') != 'create_clip_from_project_item':
            continue
        args = call['args']
        source_in = float(args.get('sourceInSeconds', 0))
        source_out = (source_in + float(args['durationSeconds'])
                      if args.get('durationSeconds') is not None
                      else float(args.get('sourceOutSeconds', source_in)))
        if not all(math.isfinite(x) for x in (source_in, source_out)):
            raise ValueError('Non-finite model source interval')
        actual_in, actual_out = max(0.0, source_in), min(duration, source_out)
        if actual_out <= actual_in:
            raise ValueError(f'Empty source time intersection: [{source_in}, {source_out}] '
                             f'with [0, {duration}]')
        if actual_in == source_in and actual_out == source_out:
            continue
        before = copy.deepcopy(args)
        args['sourceInSeconds'] = actual_in
        args['sourceOutSeconds'] = actual_out
        if args.get('durationSeconds') is not None:
            args['durationSeconds'] = actual_out - actual_in
        # The execution state computes clip duration from the source interval.
        # Keep an explicitly emitted timeline end consistent with that state.
        if args.get('endTimeSeconds') is not None:
            args['endTimeSeconds'] = float(args.get('startTimeSeconds', 0)) + actual_out - actual_in
        changes.append({'call_index': index, 'source_duration_seconds': duration,
                        'before': before, 'after': copy.deepcopy(args)})
    return result, changes

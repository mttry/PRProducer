"""Format validation for PREditor keyframe columns, plus the title-region anchors.

Nothing here writes or rewrites animation: predicted tool calls are executed as predicted.
"""
from __future__ import annotations


def is_kf(value):
    return (isinstance(value, dict) and isinstance(value.get('timeSeconds'), list)
            and isinstance(value.get('values'), list))


REGION_ANCHOR = {   # where a title of each region sits: left edge / centre / right edge, and centre y
    'upper-left': ('left', 0.07, 0.17), 'upper-right': ('right', 0.93, 0.17), 'center': ('center', 0.5, 0.5),
    'lower-left': ('left', 0.07, 0.80), 'lower-center': ('center', 0.5, 0.80), 'lower-right': ('right', 0.93, 0.80),
}


def column_errors(calls):
    """Keyframe columns that would not execute without the old lenient truncation."""
    errors = []
    for call in calls:
        for key, value in call['args'].items():
            if not is_kf(value):
                continue
            n = len(value['timeSeconds'])
            if n != len(value['values']) or n < 1:
                errors.append(f"{call['tool']}.{key}: {n} times vs {len(value['values'])} values")
                continue
            for name in ('inVelocity', 'outVelocity', 'inInfluence', 'outInfluence', 'interpolation',
                         'spatialInterpolation'):
                column_value = value.get(name)
                if isinstance(column_value, list) and len(column_value) != n:
                    errors.append(f"{call['tool']}.{key}.{name}: {len(column_value)} entries for {n} keyframes")
    return errors


OPACITY_KEYS = ('opacity',)


def opacity_value_errors(calls, *, hold_visible=False):
    """Opacity animations that cannot be what the step intends (still validation only, no rewrite).

    Values must stay within 0-100, the curve may change direction at most once (a fade in and an
    optional fade out, never a flicker), and an element that must hold to the end of its sequence
    (finale brand elements) has to finish visible.
    """
    errors = []
    for call in calls:
        for key, value in call['args'].items():
            if key not in OPACITY_KEYS or not is_kf(value) or not value['values']:
                continue
            values = [v for v in value['values'] if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if len(values) != len(value['values']):
                errors.append(f"{call['tool']}.{key}: opacity keyframe values must be numbers")
                continue
            if min(values) < 0 or max(values) > 100:
                errors.append(f"{call['tool']}.{key}: opacity keyframe values must stay within 0-100, "
                              f"got {min(values):g}..{max(values):g}")
            steps = [b - a for a, b in zip(values, values[1:]) if abs(b - a) > 1e-6]
            turns = sum(1 for a, b in zip(steps, steps[1:]) if (a > 0) != (b > 0))
            if turns > 1:
                errors.append(f"{call['tool']}.{key}: opacity flickers ({turns} direction changes); "
                              'use a single fade in (and at most one fade out)')
            if hold_visible and values[-1] < 95:
                errors.append(f"{call['tool']}.{key}: this element must end fully visible, "
                              f'but its last opacity keyframe is {values[-1]:g}')
    return errors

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

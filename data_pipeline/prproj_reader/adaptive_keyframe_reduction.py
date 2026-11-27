"""Conservative, format-preserving simplification of dense linear keyframes."""
from __future__ import annotations

import copy
import math
from typing import Any

KEYFRAME_REDUCTION_VERSION = 'linear-range-1pct-8-16-32-v1'
BUDGETS = (8, 16, 32)
MAX_RANGE_ERROR = 0.01
_CURVE_FIELDS = {
    'interpolation', 'spatial_interpolation', 'spatialInterpolation',
    'in_velocity', 'out_velocity', 'in_influence', 'out_influence',
    'inVelocity', 'outVelocity', 'inInfluence', 'outInfluence',
}


def _vector(value):
    values = value if isinstance(value, (list, tuple)) else [value]
    if not values or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError('non_numeric_values')
    return [float(v) for v in values]


def _is_rows(value):
    return isinstance(value, list) and bool(value) and all(
        isinstance(r, dict) and 'value' in r and ('timeSeconds' in r or 'time' in r) for r in value)


def _is_columns(value):
    return isinstance(value, dict) and isinstance(value.get('timeSeconds'), list) and isinstance(value.get('values'), list)


def _rows(value):
    if _is_rows(value):
        return value
    n = len(value['timeSeconds'])
    if len(value['values']) != n:
        raise ValueError('column_length_mismatch')
    rows = []
    for i in range(n):
        row = {'timeSeconds': value['timeSeconds'][i], 'value': value['values'][i]}
        for key, col in value.items():
            if key in ('timeSeconds', 'values'):
                continue
            if isinstance(col, list):
                if len(col) != n:
                    raise ValueError('column_length_mismatch')
                row[key] = col[i]
            elif key == 'curve' and isinstance(col, dict):
                curve = {}
                for name, v in col.items():
                    if isinstance(v, list):
                        if len(v) != n:
                            raise ValueError('curve_column_length_mismatch')
                        v = v[i]
                    curve[name] = v
                row[key] = curve
            else:
                row[key] = col
        rows.append(row)
    return rows


def _validate(rows):
    times, vectors = [], []
    for row in rows:
        time = row.get('timeSeconds', row.get('time'))
        if isinstance(time, dict):
            time = time.get('seconds')
        times.append(_vector(time)[0])
        vectors.append(_vector(row['value']))
        if any(k in row for k in ('bakedCurve', 'bakedKeyframes', 'sampledFromCurve')):
            raise ValueError('baked_curve')
        curve = row.get('curve') or {}
        if not isinstance(curve, dict):
            raise ValueError('unknown_curve')
        if set(curve) - _CURVE_FIELDS:
            raise ValueError('unknown_curve_fields')
        temporal = curve.get('interpolation', row.get('interpolation', 0))
        spatial = curve.get('spatial_interpolation', curve.get('spatialInterpolation', row.get('spatialInterpolation', row.get('spatial_interpolation', 0))))
        if str(temporal) not in ('0', 'linear') or str(spatial) not in ('0', 'linear'):
            raise ValueError('nonlinear_or_spatial_curve')
    if any(b <= a for a, b in zip(times, times[1:])) or any(len(v) != len(vectors[0]) for v in vectors):
        raise ValueError('invalid_times_or_dimensions')
    return times, vectors


def _fit(times, vectors):
    n, dimensions = len(times), len(vectors[0])
    ranges = [max(v[j] for v in vectors) - min(v[j] for v in vectors) for j in range(dimensions)]
    ranges = [v if v >= 1e-12 else 1.0 for v in ranges]
    mandatory = {0, n - 1}
    for j in range(dimensions):
        previous_sign, previous_edge = 0, 0
        for i in range(n - 1):
            delta = vectors[i + 1][j] - vectors[i][j]
            sign = (delta > 0) - (delta < 0)
            if sign and previous_sign and sign != previous_sign:
                mandatory.update((previous_edge + 1, i))
            if sign:
                previous_sign, previous_edge = sign, i
    for budget in BUDGETS:
        if len(mandatory) > budget:
            continue
        keep = set(mandatory)
        while True:
            ids = sorted(keep)
            worst, worst_index = 0.0, None
            for left, right in zip(ids, ids[1:]):
                for i in range(left + 1, right):
                    u = (times[i] - times[left]) / (times[right] - times[left])
                    error = max(abs(vectors[left][j] + u * (vectors[right][j] - vectors[left][j]) - vectors[i][j]) / ranges[j] for j in range(dimensions))
                    if error > worst:
                        worst, worst_index = error, i
            if worst < 1e-12 or len(keep) >= budget:
                break
            keep.add(worst_index)
        if worst <= MAX_RANGE_ERROR:
            return ids
    raise ValueError('error_or_reversals_exceed_budget')


def _selected(value, rows, ids):
    if _is_columns(value):
        result = {}
        for key, col in value.items():
            if key == 'curve' or key in _CURVE_FIELDS:
                continue
            result[key] = [copy.deepcopy(col[i]) for i in ids] if isinstance(col, list) else copy.deepcopy(col)
        if 'curve' in value:
            result['curve'] = {'interpolation': 0, 'spatial_interpolation': 0}
        else:
            result['interpolation'] = 'linear' if value.get('interpolation') == 'linear' else 0
        return result
    selected = []
    for i in ids:
        row = copy.deepcopy(rows[i])
        for key in _CURVE_FIELDS:
            row.pop(key, None)
        if 'curve' in row:
            row['curve'] = {'interpolation': 0, 'spatial_interpolation': 0}
        else:
            row['interpolation'] = 'linear' if rows[i].get('interpolation') == 'linear' else 0
        selected.append(row)
    return selected


def _corner_pin(node):
    identity = str(node.get('match_name', node.get('matchName', node.get('tool', node.get('component', '')))))
    return identity in ('AE.ADBE Corner Pin', 'apply_corner_pin_effect', 'corner_pin')


def reduce_dense_linear_keyframes(payload: Any, feature_counts=None) -> Any:
    """Copy and simplify supported curves; keep unsupported groups untouched.

    Linear differences attain their maxima at original knots, so checking every
    knot bounds the entire exported piecewise-linear curve, not just samples.
    Corner Pin properties are fitted jointly and must have matching time grids.
    """
    def record(name, amount=1):
        if feature_counts is not None:
            feature_counts[name] += amount

    def reduce_group(values):
        try:
            rows = [_rows(v) for v in values]
            if not any(len(r) > 32 for r in rows):
                return values
            decoded = [_validate(r) for r in rows]
            times = decoded[0][0]
            if any(t != times for t, _ in decoded):
                raise ValueError('joint_times_mismatch')
            vectors = [sum((v[i] for _, v in decoded), []) for i in range(len(times))]
            ids = _fit(times, vectors)
            record('adaptiveLinearReducedProperties', len(values))
            record('adaptiveLinearRemovedKeyframes', sum(len(r) - len(ids) for r in rows))
            return [_selected(v, r, ids) for v, r in zip(values, rows)]
        except (ValueError, TypeError, KeyError, IndexError):
            record('adaptiveLinearSkippedGroups')
            return values

    def visit(node):
        if _is_rows(node) or _is_columns(node):
            return copy.deepcopy(reduce_group([node])[0])
        if isinstance(node, dict):
            if _corner_pin(node):
                refs = []
                def collect(x):
                    if _is_rows(x) or _is_columns(x):
                        refs.append(x)
                    elif isinstance(x, dict):
                        for v in x.values(): collect(v)
                    elif isinstance(x, list):
                        for v in x: collect(v)
                collect(node)
                replacements = {id(v): r for v, r in zip(refs, reduce_group(refs))} if refs else {}
                def replace(x):
                    if id(x) in replacements: return copy.deepcopy(replacements[id(x)])
                    if isinstance(x, dict): return {k: replace(v) for k, v in x.items()}
                    if isinstance(x, list): return [replace(v) for v in x]
                    return copy.deepcopy(x)
                return replace(node)
            return {k: visit(v) for k, v in node.items()}
        if isinstance(node, list):
            return [visit(v) for v in node]
        return copy.deepcopy(node)
    return visit(payload)

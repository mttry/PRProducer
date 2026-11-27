"""Verify model layout calls without synthesizing any geometry or entrance curve."""
import copy
import hashlib
import json

LAYOUT_FIELDS = {'position', 'size', 'anchorPoint', 'rotation', 'skew', 'skewAxis', 'layouts'}
CLOCK_FIELDS = {'timeSeconds', 'startTimeSeconds', 'endTimeSeconds', 'sourceInSeconds',
                'sourceOutSeconds', 'durationSeconds', 'startSeconds', 'endSeconds'}


def without_clock(value):
    if isinstance(value, dict):
        return {k: without_clock(v) for k, v in value.items() if k not in CLOCK_FIELDS}
    if isinstance(value, list):
        return [without_clock(v) for v in value]
    return value


def layout_signature(calls):
    result = []
    for call in calls:
        args = call.get('args', {})
        fields = {k: without_clock(v) for k, v in args.items() if k in LAYOUT_FIELDS}
        # Preserve all model animation values, while allowing clock translation.
        for key, value in args.items():
            if isinstance(value, dict) and 'timeSeconds' in value and 'values' in value:
                fields[key] = without_clock(value)
        if fields:
            result.append({'tool': call['tool'], 'fields': fields})
    return result


def validate_model_layout(calls, model_calls, column_checker):
    before = json.dumps(calls, ensure_ascii=False, sort_keys=True)
    problems = list(column_checker(calls))
    if layout_signature(calls) != layout_signature(model_calls):
        problems.append('Task bindings changed model geometry or animation values')
    constructors = [c for c in calls if c.get('tool') in {
        'create_clip_from_project_item', 'insert_graphic_clip', 'insert_text_clip'}]
    visual = any(c.get('args', {}).get('trackType', 'video') != 'audio' for c in constructors)
    glyphs = [c for c in calls if c.get('tool') == 'add_graphic_text_layer']
    if visual:
        if glyphs:
            if any(not {'position', 'size'} <= set(c.get('args', {})) for c in glyphs):
                problems.append('Text geometry must contain model-predicted position and size')
        elif not any(c.get('tool') == 'set_clip_motion' and
                     {'position', 'size'} <= set(c.get('args', {})) for c in calls):
            problems.append('Visual clip requires model-predicted set_clip_motion position and size')
    after = json.dumps(calls, ensure_ascii=False, sort_keys=True)
    if before != after:
        raise RuntimeError('Model layout validator unexpectedly modified predictions')
    receipt = {'policy': 'model-layout-only-v1', 'validated': not problems,
               'deterministic_entrance_or_layout_applied': False,
               'model_layout_preserved_through_task_bindings': layout_signature(calls) == layout_signature(model_calls),
               'calls_sha256': hashlib.sha256(before.encode()).hexdigest(),
               'retained_task_contracts': ['identity binding', 'source clock conversion',
                                           'fixed mask tracks', 'assembly timing'],
               'problems': problems}
    return receipt, problems

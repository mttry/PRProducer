"""BMK v10 (2026-11-05): scene hand-offs written into the plan; the Editor predicts the keyframes; rules only
validate and fall back (per property), and every verdict is recorded.

Same mechanisms as v9 (creative_transitions_v9.py), but:
- the semantic plan of each affected clip states the animation in training-corpus wording ("slides in from the
  right", "slides out to the left", "slowly pushes in", "scales down ... from a very large extent");
- the orchestrator keeps the Editor's own keyframes for those properties when they pass validation;
- a failing property is replaced by the v9 rule value (fallback) and counted;
- the finale logo's END placement is snapped to the lockup slot (layout rule, as in v8) while the model's start,
  timing and easing are kept; the wordmark entrance (v8 rule) and its delay (v9 rule) stay rules.

Verdicts per element are in step_*/entrance_rule.json -> handoff, and summarised by summarize().
"""
from __future__ import annotations

import copy

from prproducer import creative_transitions_v9 as v9
from prproducer.creative_entrance_keyframes import clip_clock, column, find, is_kf, pairs

PLAN_MODE = 'model'
TIME_SLACK = 0.45            # transition must complete within overlap + slack


# ------------------------------------------------------------------ plan text --

def scene_sentences(mechanism, role):
    """(field, sentence) pairs for a main-sequence scene clip."""
    if mechanism == 'push':
        if role == 'incoming':
            return [('spatial_layout', 'Over the first portion of the clip, it slides in from the right, moving '
                                       'leftward from just outside the right edge of the frame to the center of the '
                                       'frame, then holds at full-frame size.')]
        return [('spatial_layout', 'Over the final portion of the clip, it slides out to the left, moving leftward '
                                   'from the center until it has fully exited past the left edge of the frame.')]
    if mechanism == 'zoom_dissolve':
        if role == 'incoming':
            return [('spatial_layout', 'Over the first portion of the clip, it scales down from a slightly enlarged '
                                       'extent to exact full-frame size, then holds.'),
                    ('effect_behavior', 'Fades in from zero opacity to full opacity over the first portion of the '
                                        'clip, then holds fully opaque.')]
        return [('spatial_layout', 'Over the final portion of the clip, the camera slowly pushes in: it scales up '
                                   'from full-frame size to a slightly larger extent.')]
    if mechanism == 'logo_handoff' and role == 'outgoing':
        return [('spatial_layout', 'Over the final portion of the clip, the camera slowly pushes in: it scales up '
                                   'gently from full-frame size to a slightly larger extent.')]
    return []


FINALE_SENTENCES = {
    'background': [('effect_behavior', 'Fades in from zero opacity to full opacity over the first portion of the '
                                       'clip, revealing the end card over the outgoing scene, then holds fully opaque '
                                       'through its end.')],
    'decoration': [('effect_behavior', 'Fades in from zero opacity to full opacity over the first portion of the '
                                       'clip, then holds fully opaque through its end; composite using its alpha with '
                                       'a Normal blend.')],
    'logo': [('temporal_placement', 'Starts at the very beginning of this sequence and remains visible through its '
                                    'end.'),
             ('spatial_layout', 'At the start of the clip the logo is very large, centered on the frame and filling '
                                'most of the frame height; over the first portion of the clip it scales down from '
                                'this very large extent and moves upward to its final position, centered '
                                'horizontally above the vertical center with a moderate extent, then holds.'),
             ('effect_behavior', 'Fades in quickly at its very start, then holds fully opaque with no exit fade.')],
}


def _join(base, sentence, field):
    base = (base or '').strip()
    if field == 'spatial_layout':
        base = base.replace('with no spatial animation, rotation, or scaling', 'with no rotation').strip()
        base = base.replace(', with no rotation.', '.').replace('with no rotation.', '.')
    if field == 'effect_behavior' or not base:
        return sentence
    return (base.rstrip('.') + '. ' + sentence).strip()


def write_plan_intent(plan):
    """Write the hand-off animation of every affected clip into its five-field plan (in place)."""
    handoffs = plan.get('_handoffs') or {}
    main = next(s for s in plan['sequences'] if s['sequence_id'] == plan['final_sequence_id'])
    scenes = {a['source_sequence_id']: a for a in main['assets'] if a['type'] == 'sequence'}
    written = []
    for cut, h in handoffs.items():
        for role, sid in (('incoming', h['to']), ('outgoing', h['from'])):
            for field, sentence in scene_sentences(h['mechanism'], role):
                item = scenes[sid]
                item[field] = _join(item.get(field), sentence, field)
                written.append((sid, field))
        if h['mechanism'] == 'logo_handoff':
            finale = next(s for s in plan['sequences'] if s['sequence_id'] == h['to'])
            for a in finale['assets']:
                key = ('background' if a.get('composition_role') == 'background' else
                       'decoration' if (a.get('_fulfillment') or {}).get('mode') == 'preset_decoration' else
                       'logo' if a.get('composition_role') == 'foreground' and not a.get('_art_text') else None)
                for field, sentence in FINALE_SENTENCES.get(key, []):
                    a[field] = sentence if field != 'spatial_layout' else sentence
                    written.append((f"{h['to']}:{a['asset_order']}", field))
    plan['_handoff_mode'] = PLAN_MODE
    return written


# ----------------------------------------------------------------- validation --

def value_at(points, t):
    if not points:
        return None
    if t <= points[0][0]:
        return points[0][1]
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        if t0 <= t <= t1:
            u = 0 if t1 == t0 else (t - t0) / (t1 - t0)
            return [a + (b - a) * u for a, b in zip(v0, v1)] if isinstance(v0, list) else v0 + (v1 - v0) * u
    return points[-1][1]


def _scalar(v, axis=0):
    return float(v[axis]) if isinstance(v, list) else float(v)


def _pts(value):
    return pairs(value) if is_kf(value) else ([(0.0, value)] if value is not None else [])


def check_push_in(points, t0, o):
    if len(points) < 2:
        return 'no position animation'
    x0, xe = _scalar(value_at(points, t0)), _scalar(value_at(points, t0 + o + TIME_SLACK))
    if x0 < 1.2:
        return f'starts at x={x0:.2f}, not outside the right edge'
    if abs(xe - 0.5) > 0.05:
        return f'not centred by the end of the overlap (x={xe:.2f})'
    if any(abs(_scalar(v, 1) - 0.5) > 0.06 for _, v in points):
        return 'vertical drift'
    return None


def check_push_out(points, end, o):
    if len(points) < 2:
        return 'no position animation'
    xm, xe = _scalar(value_at(points, end - o - TIME_SLACK)), _scalar(value_at(points, end))
    if abs(xm - 0.5) > 0.05:
        return f'leaves too early (x={xm:.2f} before the overlap)'
    if xe > -0.2:
        return f'does not exit past the left edge (x={xe:.2f})'
    return None


def check_scale(points, start, stop, *, grow, minimum=1.04):
    if len(points) < 2:
        return 'no size animation'
    a, b = _scalar(value_at(points, start)), _scalar(value_at(points, stop))
    if grow and not (abs(a - 1.0) <= 0.03 and b >= minimum):
        return f'push-in {a:.3f}->{b:.3f}'
    if not grow and not (a >= minimum and abs(b - 1.0) <= 0.03):
        return f'settle {a:.3f}->{b:.3f}'
    return None


def check_fade_in(points, t0, o):
    if not points:
        return 'no opacity'
    if len(points) < 2:
        return 'static opacity (no fade)'
    a, b = float(value_at(points, t0)), float(value_at(points, t0 + o + TIME_SLACK))
    if a > 10 or b < 99 or float(points[-1][1]) < 99:
        return f'fade {a:.0f}->{b:.0f} (end {float(points[-1][1]):.0f})'
    return None


def check_logo(model, insert, t0, o):
    size, pos = _pts(model.get('size')), _pts(model.get('position'))
    if len(size) < 2:
        return 'no size animation'
    h = [_scalar(v, 1) for _, v in size]
    if h[0] < 1.6 * h[-1]:
        return f'does not start large (start/end height {h[0]:.2f}/{h[-1]:.2f})'
    if any(b > a * 1.02 for a, b in zip(h, h[1:])):
        return 'size not monotone decreasing'
    settle = size[-1][0] - t0
    if not 0.3 <= settle <= o + 2.0:
        return f'settles after {settle:.2f}s'
    if pos:
        x, y = value_at(pos, t0)
        if abs(x - 0.5) > 0.12 or abs(y - 0.5) > 0.15:
            return f'does not start at the frame centre ({x:.2f},{y:.2f})'
    if float(insert['args'].get('startTimeSeconds') or 0) > 0.5 * o:
        return f"logo starts late ({insert['args'].get('startTimeSeconds')}s)"
    return None


def snap_logo(size_value, pos_value, rule_size_end, rule_pos_end):
    """Keep the model's curve shape and timing; move its END onto the lockup slot."""
    size = pairs(size_value)
    ratio = _scalar(rule_size_end, 1) / max(_scalar(size[-1][1], 1), 1e-4)
    new_size = [(t, [round(v * ratio, 4) for v in s]) for t, s in size]
    pos = _pts(pos_value)
    if len(pos) < 2:
        pos = [(size[0][0], pos[0][1] if pos else [0.5, 0.5]), (size[-1][0], pos[0][1] if pos else [0.5, 0.5])]
    t_a, t_b = pos[0][0], pos[-1][0]
    shift = [r - m for r, m in zip(rule_pos_end, pos[-1][1])]
    new_pos = [(t, [round(p + d * ((t - t_a) / max(t_b - t_a, 1e-6)), 4) for p, d in zip(v, shift)])
               for t, v in pos]
    return column(new_size), column(new_pos), {'size_ratio': round(ratio, 3), 'end_shift': [round(s, 4) for s in shift]}


# ------------------------------------------------------------------ arbitrate --

def _last(value):
    return pairs(value)[-1][1] if is_kf(value) else value


def arbitrate(model_calls, ruled_calls, plan, step, prepared=None):
    """Return (calls, receipt). Start from the v9 rule result and put back every hand-off property the
    Editor predicted correctly."""
    handoffs = plan.get('_handoffs') or {}
    rule_calls, rule_note = v9.rewrite(ruled_calls, plan, step, prepared)
    receipt = {'mode': 'model+validate', 'rule_note': rule_note, 'elements': []}
    seq = step['sequence_id']
    source = step['source']
    clock = clip_clock(model_calls)
    if clock is None or not handoffs:
        return rule_calls, receipt
    t0, dur = clock['source_in'], clock['duration']
    calls = copy.deepcopy(rule_calls)
    m_motion = (find(model_calls, 'set_clip_motion') or {'args': {}})['args']
    m_opacity = (find(model_calls, 'set_clip_opacity') or {'args': {}})['args']
    r_motion = find(calls, 'set_clip_motion')
    r_opacity = find(calls, 'set_clip_opacity')

    def verdict(element, problem, use_model):
        receipt['elements'].append({'element': element, 'model_ok': problem is None,
                                    'problem': problem, 'used': 'model' if problem is None else 'rule'})
        if problem is None:
            use_model()

    if seq == plan['final_sequence_id'] and source['type'] == 'sequence':
        sid = source.get('source_sequence_id')
        matte = sum(c['tool'] == 'apply_track_matte_component' for c in model_calls)
        for cut, h in sorted(handoffs.items()):
            o, mech = h['overlap'], h['mechanism']
            if h['to'] == sid:
                receipt['elements'].append({'element': f'cut{cut} {mech} incoming: no matte',
                                            'model_ok': matte == 0, 'problem': f'{matte} matte call(s)' if matte else None,
                                            'used': 'model' if not matte else 'rule'})
                if mech == 'push':
                    pts = _pts(m_motion.get('position'))
                    verdict(f'cut{cut} push incoming position', check_push_in(pts, t0, o),
                            lambda: r_motion['args'].__setitem__('position', copy.deepcopy(m_motion['position'])))
                if mech == 'zoom_dissolve':
                    pts = _pts(m_motion.get('size'))
                    verdict(f'cut{cut} zoom incoming size', check_scale(pts, t0, t0 + o + TIME_SLACK, grow=False),
                            lambda: r_motion['args'].__setitem__('size', copy.deepcopy(m_motion['size'])))
                    pts = _pts(m_opacity.get('opacity'))
                    verdict(f'cut{cut} zoom incoming opacity', check_fade_in(pts, t0, o),
                            lambda: r_opacity['args'].__setitem__('opacity', copy.deepcopy(m_opacity['opacity'])))
            if h['from'] == sid:
                end = t0 + dur
                if mech == 'push':
                    pts = _pts(m_motion.get('position'))
                    problem = check_push_out(pts, end, o)
                    # A clip that also slides in keeps one position curve: take the model's only if both pass.
                    def use(pts=pts):
                        r_motion['args']['position'] = copy.deepcopy(m_motion['position'])
                    verdict(f'cut{cut} push outgoing position', problem, use)
                else:
                    pts = _pts(m_motion.get('size'))
                    verdict(f'cut{cut} {mech} outgoing push-in', check_scale(pts, end - o - TIME_SLACK, end, grow=True,
                                                                           minimum=1.03),
                            lambda: r_motion['args'].__setitem__('size', copy.deepcopy(m_motion['size'])))
        # one property curve may carry both an entrance and an exit: if either verdict on it failed, rule wins
        for prop in ('position', 'size'):
            related = [e for e in receipt['elements'] if prop in e['element'] or
                       (prop == 'size' and ('push-in' in e['element'] or 'zoom incoming size' in e['element']))]
            if any(not e['model_ok'] for e in related) and any(e['model_ok'] for e in related):
                rule_value = (find(rule_calls, 'set_clip_motion') or {'args': {}})['args'].get(prop)
                r_motion['args'][prop] = copy.deepcopy(rule_value)
                for e in related:
                    if e['model_ok']:
                        e['used'] = 'rule (shared curve with a failing element)'
        return calls, receipt

    finale = next((h for h in handoffs.values() if h['mechanism'] == 'logo_handoff' and h['to'] == seq), None)
    if not finale:
        return calls, receipt
    o = finale['overlap']
    role = source.get('composition_role')
    if role == 'background' or (source.get('_fulfillment') or {}).get('mode') == 'preset_decoration':
        pts = _pts(m_opacity.get('opacity'))
        verdict(f'finale {role} fade-in', check_fade_in(pts, t0, o),
                lambda: r_opacity['args'].__setitem__('opacity', copy.deepcopy(m_opacity['opacity'])))
    elif role == 'foreground' and not source.get('_art_text'):
        insert = next(c for c in model_calls if c['tool'] in ('insert_graphic_clip', 'create_clip_from_project_item'))
        problem = check_logo(m_motion, insert, t0, o)
        def use():
            rule_end_size = _last((find(ruled_calls, 'set_clip_motion') or {'args': {}})['args'].get('size'))
            rule_end_pos = _last((find(ruled_calls, 'set_clip_motion') or {'args': {}})['args'].get('position'))
            size, pos, snap = snap_logo(m_motion['size'], m_motion.get('position'), rule_end_size, rule_end_pos)
            r_motion['args']['size'], r_motion['args']['position'] = size, pos
            # keep the model's own clip timing (validated) instead of the rule's start shift
            r_insert = next(c for c in calls if c['tool'] in ('insert_graphic_clip', 'create_clip_from_project_item'))
            r_insert['args'].update({k: insert['args'][k] for k in ('startTimeSeconds', 'endTimeSeconds',
                                                                     'sourceInSeconds', 'sourceOutSeconds')
                                     if k in insert['args']})
            receipt['logo_end_snap'] = snap
        verdict('finale logo zoom-out', problem, use)
        pts = _pts(m_opacity.get('opacity'))
        op_problem = None if (len(pts) == 1 and float(pts[0][1]) >= 99) else (
            None if pts and float(pts[-1][1]) >= 99 and float(value_at(pts, t0 + 0.6)) >= 99 else 'logo opacity')
        verdict('finale logo opacity', op_problem,
                lambda: r_opacity['args'].__setitem__('opacity', copy.deepcopy(m_opacity['opacity'])))
    else:
        receipt['elements'].append({'element': 'wordmark', 'model_ok': None, 'problem': None,
                                    'used': 'rule (v8 lockup entrance + v9 delay, not a transition property)'})
    return calls, receipt

"""Scene hand-off mechanisms beyond Track Matte for the composite films (2026-11-05, BMK v9).

Basis
- Wan3.0 / MiniMax-H3 end their films with a LOGO-LED HAND-OFF: the brand mark appears huge over (or sweeping
  across) the last content scene and shrinks into its end-card lockup while the end-card backdrop takes over
  (comp_04 11-05: Wan3 giant "N" scaling down; MiniMax diagonal "N" stroke wiping the scene, then shrinking).
- Training data (entrance_audit_20261102/steps, 253,282 nested-scene inserts, <training-data>/
  bmk_transition_survey_20261105.json): animated scene hand-offs are position (push/slide) 48,169,
  Track Matte 23,289, opacity fade-in 11,105, scale up 10,449 / down 6,855, rotation 4,745, blur ~5,300;
  logo inserts: Track Matte 1,531, scale up 957, scale down 512, opacity 688.

Mechanisms (plan['_handoffs'] = {cut: {...}}, cut 1 = scene1->scene2, cut 2 = last scene->finale):
- logo_handoff (cut 2, finale with a logo): no matte; the finale clip sits above the outgoing scene with a Normal
  blend. Inside the finale the backdrop and decoration fade in over the overlap, the logo starts at the frame
  centre at ~k x its lockup size (visible height ~0.62 of the frame) and eases into its lockup slot, and the
  wordmark entrance waits until the logo has landed. The outgoing scene gets a slight push-in.
- push (cut 1): outgoing scene slides out to the left while the incoming scene slides in from the right.
- zoom_dissolve (cut 1): outgoing scene pushes in; incoming scene dissolves in while landing from 112 %.
- mask_reveal: unchanged (Track Matte through a retrieved matte).
All keyframes are written by rule from clip clocks (recorded in entrance_rule.json under 'handoff').
"""
from __future__ import annotations

import copy

from prproducer.creative_entrance_keyframes import (CROP_SIDES, alpha_box, clip_clock, column, ease_out, find,
                                                       is_kf, pairs)

LOGO_START_VISIBLE_H = 0.62
LOGO_EXTRA = 0.75          # logo keeps settling this long after the overlap ends
WORDMARK_GAP = 0.3         # wordmark starts this long after the overlap ends
PUSH_IN = 1.06
ZOOM_IN = 1.12
BLUR_START = 42.0          # incoming scene resolves from this blur radius
RULE_MECHANISMS = ('push', 'zoom_dissolve', 'zoom_through', 'blur_dissolve', 'crossfade', 'logo_handoff')

CUT1_BY_THEME = {
    'push': ('sports_fitness', 'music_festival', 'tech_product', 'automotive', 'gaming_fantasy'),
    'zoom_dissolve': ('travel_outdoor', 'photo_design_art', 'real_estate_interior', 'nature_eco', 'food_drink',
                      'fashion_luxury', 'finance_corporate', 'health_wellness', 'kids_education', 'pets_animals'),
    # wedding / beauty / holiday keep the soft organic Track Matte reveals.
}


def ease_in_out(u):
    return 4 * u ** 3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2


def curve(t0, window, v0, v1, ease=ease_out, samples=8):
    def lerp(a, b, u):
        if isinstance(a, list):
            return [round(x + (y - x) * u, 4) for x, y in zip(a, b)]
        return round(a + (b - a) * u, 4)
    return [(t0 + window * i / (samples - 1), lerp(v0, v1, ease(i / (samples - 1)))) for i in range(samples)]


def cut1_mechanism(theme):
    for mechanism, themes in CUT1_BY_THEME.items():
        if theme in themes:
            return mechanism
    return 'mask_reveal'


# ------------------------------------------------------------------ plan rewrite --

def apply_to_plan(plan, choices, by_id, timing):
    """choices: {1: mechanism, 2: mechanism}. Removes the matte items of non-matte cuts, rewrites the
    relation sentences of affected clips, records plan['_handoffs']. Returns the removed items."""
    main = next(s for s in plan['sequences'] if s['sequence_id'] == plan['final_sequence_id'])
    scenes = [a for a in main['assets'] if a['type'] == 'sequence']
    overlaps = timing.get('overlaps') or [0.6] * (len(scenes) - 1)
    names = {s['sequence_id']: s['sequence_name'] for s in plan['sequences']}
    removed, handoffs = [], {}
    for cut, mechanism in choices.items():
        if mechanism == 'mask_reveal':
            continue
        outgoing, incoming = scenes[cut - 1], scenes[cut]
        for item in list(main['assets']):
            if str(item.get('_cut')) == str(cut):
                main['assets'].remove(item)
                by_id.pop(id(item), None)
                removed.append(item)
        handoffs[str(cut)] = {'mechanism': mechanism, 'overlap': float(overlaps[cut - 1]),
                              'from': outgoing['source_sequence_id'], 'to': incoming['source_sequence_id']}
        a, b = names[outgoing['source_sequence_id']], names[incoming['source_sequence_id']]
        if mechanism == 'logo_handoff':
            incoming['clip_relations'] = (f'Layered above the {a} scene during their overlap with a Normal blend and '
                                          f'no matte; its own backdrop fades in over that overlap, so the brand '
                                          f'emblem appears over the outgoing scene before the end card settles.')
        elif mechanism == 'blur_dissolve':
            incoming['clip_relations'] = (f'Layered above the {a} scene during their overlap with a Normal blend and '
                                          f'no matte; it resolves from a soft blur while fading in as the {a} '
                                          f'scene stays steady.')
        elif mechanism == 'crossfade':
            incoming['clip_relations'] = (f'Layered above the {a} scene during their overlap with a Normal blend and '
                                          f'no matte; it simply dissolves in as the {a} scene holds.')
        elif mechanism == 'push':
            incoming['clip_relations'] = (f'Layered above the {a} scene during their overlap with a Normal blend and '
                                          f'no matte; it slides in from the right edge while the {a} scene slides '
                                          f'out to the left, as one continuous push.')
        else:
            incoming['clip_relations'] = (f'Layered above the {a} scene during their overlap with a Normal blend and '
                                          f'no matte; it dissolves in while settling from a slightly enlarged '
                                          f'scale as the {a} scene pushes in.')
        incoming['effect_behavior'] = None
    plan['_handoffs'] = handoffs
    return removed


# --------------------------------------------------------------- step rewrite --

def _drop_matte(calls):
    kept = [c for c in calls if c['tool'] != 'apply_track_matte_component']
    return kept, len(calls) - len(kept)


def _set_motion(calls, alias):
    motion = find(calls, 'set_clip_motion', alias) or find(calls, 'set_clip_motion')
    if motion is None:
        motion = {'tool': 'set_clip_motion', 'args': {'position': [0.5, 0.5], 'anchorPoint': [0.5, 0.5],
                                                      'size': [1.0, 1.0], 'rotation': 0, 'clipAlias': alias}}
        calls.append(motion)
    return motion


def _set_opacity(calls, alias):
    op = find(calls, 'set_clip_opacity', alias) or find(calls, 'set_clip_opacity')
    if op is None:
        op = {'tool': 'set_clip_opacity', 'args': {'opacity': 100, 'blendMode': 'normal', 'clipAlias': alias}}
        calls.append(op)
    return op


def _main_scene(calls, plan, step, handoffs):
    """Scene clips in the main sequence: exits (as outgoing) and entrances (as incoming)."""
    clock = clip_clock(calls)
    if clock is None:
        return calls, None
    sid = step['source'].get('source_sequence_id')
    t0, dur, alias = clock['source_in'], clock['duration'], clock['alias']
    notes = []
    motion = None
    size_points, pos_points, op_points, blur_points = [], [], [], []
    for cut, h in sorted(handoffs.items()):
        o = h['overlap']
        if h['to'] == sid:
            calls, n = _drop_matte(calls)
            notes.append(f"cut {cut} incoming ({h['mechanism']}): removed {n} matte call(s)")
            if h['mechanism'] == 'push':
                pos_points += curve(t0, o, [1.5, 0.5], [0.5, 0.5], ease_in_out)
            elif h['mechanism'] in ('zoom_dissolve', 'zoom_through'):
                size_points += curve(t0, o, [ZOOM_IN, ZOOM_IN], [1.0, 1.0])
                op_points += curve(t0, o, 0, 100, ease_in_out)
            elif h['mechanism'] == 'crossfade':
                op_points += curve(t0, o, 0, 100, ease_in_out)
            elif h['mechanism'] == 'blur_dissolve':
                op_points += curve(t0, o, 0, 100, ease_in_out)
                blur_points += curve(t0, o + 0.2, BLUR_START, 0.0)
        if h['from'] == sid:
            end = t0 + dur
            if h['mechanism'] == 'push':
                pos_points += curve(end - o, o, [0.5, 0.5], [-0.5, 0.5], ease_in_out)
            elif h['mechanism'] == 'crossfade':
                pass
            elif h['mechanism'] in ('zoom_dissolve', 'zoom_through', 'blur_dissolve', 'logo_handoff'):
                size_points += curve(end - o - 0.2, o + 0.2, [1.0, 1.0],
                                     [PUSH_IN if h['mechanism'] in ('logo_handoff', 'blur_dissolve')
                                      else ZOOM_IN] * 2, ease_in_out)
            notes.append(f"cut {cut} outgoing ({h['mechanism']})")
    if not notes:
        return calls, None
    motion = _set_motion(calls, alias)
    motion['args'].update(anchorPoint=[0.5, 0.5], rotation=0)
    motion['args']['position'] = column(pos_points) if pos_points else [0.5, 0.5]
    motion['args']['size'] = column(size_points) if size_points else [1.0, 1.0]
    op = _set_opacity(calls, alias)
    op['args']['opacity'] = column(op_points) if op_points else 100
    op['args']['blendMode'] = 'normal'
    if blur_points:
        blur = find(calls, 'apply_gaussian_blur_effect', alias) or find(calls, 'apply_gaussian_blur_effect')
        if blur is None:
            blur = {'tool': 'apply_gaussian_blur_effect', 'args': {'blurDimensions': 0, 'clipAlias': alias}}
            calls.append(blur)
        blur['args']['blurriness'] = column(blur_points)
    return calls, notes


def _finale(calls, plan, step, h, prepared):
    """Inside the finale: backdrop/decoration fade in over the overlap; logo zooms out of the frame centre;
    the wordmark waits for the logo."""
    clock = clip_clock(calls)
    if clock is None:
        return calls, None
    source = step['source']
    role = source.get('composition_role')
    t0, alias = clock['source_in'], clock['alias']
    o = h['overlap']
    insert = next(c for c in calls if c['tool'] in ('insert_graphic_clip', 'create_clip_from_project_item'))
    if role in ('background', 'effect') and (role == 'background' or
                                             (source.get('_fulfillment') or {}).get('mode') == 'preset_decoration'):
        op = _set_opacity(calls, alias)
        start = float(insert['args'].get('startTimeSeconds') or 0)
        fade = max(0.25, o + 0.1 - start)
        op['args']['opacity'] = column(curve(t0, fade, 0, 100, ease_in_out))
        return calls, f'{role} fades in over {fade:.2f}s'
    if role == 'foreground' and not source.get('_art_text'):
        a = insert['args']
        start = float(a.get('startTimeSeconds') or 0)
        if start > 0:
            # The logo leads the hand-off, so it must be on screen from the first frame of the finale.
            a['sourceInSeconds'] = float(a.get('sourceInSeconds') or 0) - start
            a['startTimeSeconds'] = 0
            t0 = a['sourceInSeconds']
            if a.get('durationSeconds') is not None and a.get('endTimeSeconds') is not None:
                a['durationSeconds'] = float(a['endTimeSeconds'])
        motion = _set_motion(calls, alias)
        final_pos = pairs(motion['args']['position'])[-1][1] if is_kf(motion['args'].get('position')) \
            else motion['args'].get('position') or [0.5, 0.5]
        final_size = pairs(motion['args']['size'])[-1][1] if is_kf(motion['args'].get('size')) \
            else motion['args'].get('size') or [0.3, 0.3]
        box = alpha_box((prepared or {}).get('path')) or (0, 0, 1, 1)
        visible_h = final_size[1] * (box[3] - box[1])
        k = max(2.0, min(4.0, LOGO_START_VISIBLE_H / max(visible_h, 1e-3)))
        window = o + LOGO_EXTRA
        # centre the visible box (not the clip) on the frame at the start
        start_pos = [round(0.5 - final_size[0] * k * ((box[0] + box[2]) / 2 - 0.5), 4),
                     round(0.5 - final_size[1] * k * ((box[1] + box[3]) / 2 - 0.5), 4)]
        motion['args']['position'] = column(curve(t0, window, start_pos, final_pos, ease_in_out))
        motion['args']['size'] = column(curve(t0, window, [round(v * k, 4) for v in final_size], final_size,
                                              ease_in_out))
        op = _set_opacity(calls, alias)
        op['args']['opacity'] = column(curve(t0, 0.18, 0, 100))
        op['args']['blendMode'] = 'normal'
        return calls, f'logo zoom-out x{k:.2f} over {window:.2f}s'
    if source.get('_art_text') or source.get('type') == 'text':
        delay = o + WORDMARK_GAP
        for call in calls:
            for key, value in list(call['args'].items()):
                if is_kf(value):
                    value['timeSeconds'] = [round(float(t) + delay, 4) for t in value['timeSeconds']]
        return calls, f'wordmark entrance delayed {delay:.2f}s'
    return calls, None


def rewrite(calls, plan, step, prepared=None):
    handoffs = plan.get('_handoffs') or {}
    if not handoffs:
        return calls, None
    calls = copy.deepcopy(calls)
    seq = step['sequence_id']
    if seq == plan['final_sequence_id']:
        if step['source']['type'] == 'sequence':
            return _main_scene(calls, plan, step, handoffs)
        return calls, None
    finale_cut = next((h for h in handoffs.values() if h['mechanism'] == 'logo_handoff' and h['to'] == seq), None)
    if finale_cut:
        return _finale(calls, plan, step, finale_cut, prepared)
    return calls, None

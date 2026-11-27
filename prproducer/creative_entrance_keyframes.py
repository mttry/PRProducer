"""Rule-written entrance keyframes, layout guards and value sanity for the composite Editor (2026-11-03).

Why: with entrance sentences (creative_entrances.py) the 9B Editor often emits per-frame keyframe curves for
crop / scale / opacity. Some are mirrored (comp_23 11-03: STARFALL's right crop went 100 -> 0 -> 96 within
0.87 s, so the brand vanished 1 s into the end card), some leave the legal range (comp_02: crop -25.9,
opacity 136.9), and some have mismatched column lengths that CREATIVE_LENIENT_KEYFRAMES used to hide.
Training crop / scale entrances normally have two keyframes, so the model's dense curves are not what it
learned either.

Division of labour (stated in the paper as such): the planner picks the recipe, the Editor places the clip
(timing, position, size, colour, track, effects); this module writes the entrance animation of the recipe's
own properties from the Editor's settled values, keeps a model-predicted exit only where an exit is allowed
(content titles, second half of the clip, monotone), and records every change in entrance_rule.json.

Also applied per step (recorded, deterministic):
- opacity / crop keyframe values are clamped to [0, 100];
- finale elements must end visible (opacity 100, crop 0) - the end card holds to the last frame;
- the finale logo's visible (alpha) box must stay above the brand zone (comp_039 11-03: glow touched the
  brand name) and within a moderate width;
- text whose fill has too little contrast with the already-rendered pixels behind it (comp_039 "Bright
  Living", grey-green on a grey-green wall) gets the film palette colour (or white / near-black) with the
  best contrast.

Enable with CREATIVE_ENTRANCE_KEYFRAMES=rule. Keyframe times follow the clip's source clock (sourceIn based),
as the Editor's own keyframes do.
"""
from __future__ import annotations

import copy
import os
import subprocess

WINDOW = {'crop_wipe_right': 0.8, 'crop_reveal_up': 0.8, 'rise_fade': 0.7, 'blur_resolve': 0.8,
          'land_from_larger': 0.7, 'grow_from_compact': 0.7}
SAMPLES = 6            # eased curve as linear segments: renderer-exact, no bezier approximation
RISE = 0.035           # normalized frame height
LOGO_START = {'land_from_larger': 1.15, 'grow_from_compact': 0.7}
LOGO_VISIBLE_BOTTOM_MAX = 0.475   # brand zone ("slightly below the vertical center") starts near 0.49
LOGO_VISIBLE_WIDTH_MAX = 0.42
MIN_CONTRAST = 3.0     # WCAG large-text threshold
SAFE_MARGIN = 0.05     # title-safe area: text boxes stay 5 % inside every frame edge (comp_23 11-03)
CROP_SIDES = ('left', 'top', 'right', 'bottom')


def enabled():
    return (os.environ.get('CREATIVE_ENTRANCE_KEYFRAMES') == 'rule'
            and os.environ.get('CREATIVE_MODEL_PREDICTIONS_ONLY') != '1')


# ------------------------------------------------------------------ keyframe helpers --

def is_kf(value):
    return isinstance(value, dict) and isinstance(value.get('timeSeconds'), list) and isinstance(value.get('values'), list)


def pairs(value):
    if not is_kf(value):
        return []
    n = min(len(value['timeSeconds']), len(value['values']))
    return [(float(value['timeSeconds'][i]), value['values'][i]) for i in range(n)]


def lerp(a, b, u):
    if isinstance(a, list):
        return [round(x + (y - x) * u, 4) for x, y in zip(a, b)]
    return round(a + (b - a) * u, 4)


def ease_out(u):
    return 1 - (1 - u) ** 3


def column(points):
    points = sorted(points, key=lambda p: p[0])
    merged = []
    for t, v in points:
        if merged and abs(merged[-1][0] - t) < 1e-3:
            merged[-1] = (t, v)
        else:
            merged.append((t, v))
    return {'timeSeconds': [round(t, 4) for t, _ in merged], 'values': [v for _, v in merged],
            'interpolation': 'linear'}


def column_or_value(points):
    return column(points) if len(points) > 1 else (points[0][1] if points else 100)


def eased(t0, window, v0, v1):
    return [(t0 + window * i / (SAMPLES - 1), lerp(v0, v1, ease_out(i / (SAMPLES - 1)))) for i in range(SAMPLES)]


def settled(value, t0, duration):
    """The Editor's resting value: last keyframe in the first half of the clip (static values as is)."""
    if not is_kf(value):
        return copy.deepcopy(value)
    points = pairs(value)
    early = [v for t, v in points if t <= t0 + 0.5 * duration + 1e-6]
    return copy.deepcopy(early[-1] if early else points[0][1])


def exit_tail(value, after, *, rising):
    """A model-predicted exit kept as is: monotone, starts after `after`, ends hidden. [] when absent."""
    points = [(t, max(0.0, min(100.0, float(v)))) for t, v in pairs(value)]
    if len(points) < 2:
        return []
    shown = (lambda v: v <= 5) if rising else (lambda v: v >= 95)
    hidden = (lambda v: v >= 95) if rising else (lambda v: v <= 5)
    if not hidden(points[-1][1]):
        return []
    start = max((i for i, (_, v) in enumerate(points) if shown(v)), default=None)
    if start is None or start == len(points) - 1 or points[start][0] < after:
        return []
    tail = points[start:]
    values = [v for _, v in tail]
    monotone = all(b >= a for a, b in zip(values, values[1:])) if rising else \
        all(b <= a for a, b in zip(values, values[1:]))
    return tail if monotone else []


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


# ---------------------------------------------------------------------- call helpers --

def find(calls, tool, alias=None):
    for call in calls:
        if call['tool'] == tool and (alias is None or call['args'].get('clipAlias') == alias):
            return call
    return None


def clip_clock(calls):
    insert = next((c for c in calls if c['tool'] in ('insert_graphic_clip', 'create_clip_from_project_item')), None)
    if insert is None:
        return None
    a = insert['args']
    start = float(a.get('startTimeSeconds') or 0.0)
    end = a.get('endTimeSeconds')
    duration = float(end) - start if end is not None else float(a.get('durationSeconds') or 0.0)
    return {'alias': a.get('clipAlias'), 'source_in': float(a.get('sourceInSeconds') or 0.0),
            'start': start, 'duration': max(duration, 0.1)}


def clamp_values(calls):
    """Opacity and crop are percentages; out-of-range keyframes (opacity 136.9, crop -25.9) are clamped."""
    changes = []

    def fix(call, key):
        value = call['args'].get(key)
        if is_kf(value):
            new = [max(0.0, min(100.0, float(v))) for v in value['values']]
            if new != [float(v) for v in value['values']]:
                changes.append({'tool': call['tool'], 'clipAlias': call['args'].get('clipAlias'), 'property': key,
                                'before': [min(value['values']), max(value['values'])]})
                value['values'] = new
        elif isinstance(value, (int, float)) and not 0 <= value <= 100:
            changes.append({'tool': call['tool'], 'property': key, 'before': value})
            call['args'][key] = max(0.0, min(100.0, float(value)))
    for call in calls:
        if call['tool'] == 'set_clip_opacity':
            fix(call, 'opacity')
        elif call['tool'] == 'apply_crop_effect':
            for side in CROP_SIDES:
                fix(call, side)
    return changes


# ------------------------------------------------------------------- layout guards --

def alpha_box(path):
    """(left, top, right, bottom) of the opaque pixels as fractions of the image, or None."""
    try:
        from PIL import Image
        with Image.open(path) as image:
            if 'A' not in image.getbands():
                return None
            box = image.getchannel('A').point(lambda a: 255 if a > 24 else 0).getbbox()
            if not box:
                return None
            w, h = image.size
            return box[0] / w, box[1] / h, box[2] / w, box[3] / h
    except Exception:  # noqa: BLE001 - a guard, never a failure
        return None


LOGO_VISIBLE_TOP_MIN = 0.10


def fit_logo(position, size, box):
    """Keep the logo's visible (alpha) box above the brand zone: first move the logo up (keeping its size,
    the Editor's choice), shrink only what still does not fit, and cap the visible width.
    Returns (position, factor)."""
    if box is None or not isinstance(size, list) or not isinstance(position, list):
        return position, 1.0
    left, top, right, bottom = box
    x, y = position
    factor = 1.0
    width = size[0] * (right - left)
    if width > LOGO_VISIBLE_WIDTH_MAX:
        factor = LOGO_VISIBLE_WIDTH_MAX / width
    h = size[1] * factor
    below, above = h * (bottom - 0.5), h * (0.5 - top)
    if y + below > LOGO_VISIBLE_BOTTOM_MAX:
        y = max(LOGO_VISIBLE_BOTTOM_MAX - below, LOGO_VISIBLE_TOP_MIN + above)
        if y + below > LOGO_VISIBLE_BOTTOM_MAX:
            # Does not fit even when moved up: shrink about the visible box to fill the allowed band.
            span = (LOGO_VISIBLE_BOTTOM_MAX - LOGO_VISIBLE_TOP_MIN) / (h * (bottom - top))
            factor *= max(0.4, span)
            h = size[1] * factor
            y = LOGO_VISIBLE_TOP_MIN + h * (0.5 - top)
    return [x, round(y, 4)], factor


def _luminance(rgb):
    def channel(c):
        c = c / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = rgb
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def hex_rgb(value):
    value = value.lstrip('#')
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def contrast(l1, l2):
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def region_luminance(video, times, box, width=320, height=180):
    """Mean relative luminance of a normalized box over sampled frames of an already rendered video."""
    x, y, w, h = box
    x0, x1 = max(0, int((x - w / 2) * width)), min(width, int((x + w / 2) * width) + 1)
    y0, y1 = max(0, int((y - h / 2) * height)), min(height, int((y + h / 2) * height) + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    values = []
    for t in times:
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{max(t, 0):.3f}', '-i', str(video), '-frames:v', '1',
                              '-vf', f'scale={width}:{height}', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                             capture_output=True, timeout=60).stdout
        if len(raw) != width * height * 3:
            continue
        for row in range(y0, y1):
            base = row * width * 3
            for col in range(x0, x1):
                i = base + col * 3
                values.append(_luminance((raw[i], raw[i + 1], raw[i + 2])))
    return sum(values) / len(values) if values else None


def safe_area(position, size):
    """Move a text box inside the title-safe area; shrink nothing (the Editor chose the size)."""
    if not (isinstance(position, list) and isinstance(size, list)):
        return position, None
    x, y = position
    w, h = min(size[0], 1 - 2 * SAFE_MARGIN), min(size[1], 1 - 2 * SAFE_MARGIN)
    nx = min(max(x, SAFE_MARGIN + w / 2), 1 - SAFE_MARGIN - w / 2)
    ny = min(max(y, SAFE_MARGIN + h / 2), 1 - SAFE_MARGIN - h / 2)
    if abs(nx - x) < 1e-4 and abs(ny - y) < 1e-4:
        return position, None
    return [round(nx, 4), round(ny, 4)], {'from': position, 'to': [round(nx, 4), round(ny, 4)]}


REGION_ANCHOR = {   # where a title of each region sits: left edge / centre / right edge, and centre y
    'upper-left': ('left', 0.07, 0.17), 'upper-right': ('right', 0.93, 0.17), 'center': ('center', 0.5, 0.5),
    'lower-left': ('left', 0.07, 0.80), 'lower-center': ('center', 0.5, 0.80), 'lower-right': ('right', 0.93, 0.80),
}


def unify_typography(layer, guidance):
    doc = layer['args'].get('textDocument')
    if not isinstance(doc, dict):
        return {'applied': False, 'note': 'no textDocument'}
    model = {k: doc.get(k) for k in ('fontName', 'fontSize', 'fillColor', 'alignment')}
    want = {'fontName': guidance['font'], 'fontSize': guidance['font_size'], 'fillColor': guidance['color'],
            'alignment': guidance['align']}
    same = {k: (str(model[k]).upper() == str(want[k]).upper() if k == 'fillColor' else model[k] == want[k])
            for k in want}
    doc.update(want)
    return {'model': model, 'film': want, 'editor_already_matched': same}


def avoid_subjects(layer, guidance, t0, duration, max_cover=0.2):
    """Keep the Editor's title position unless it leaves the planned region or covers a primary subject."""
    pos = settled(layer['args'].get('position'), t0, duration)
    size = settled(layer['args'].get('size'), t0, duration)
    if not (isinstance(pos, list) and isinstance(size, list)):
        return {'kept_model': False, 'note': 'no settled box'}
    w = min(max(guidance.get('measured_width') or size[0], 0.05), 0.95)
    h = size[1]
    box = (pos[0] - w / 2, pos[1] - h / 2, pos[0] + w / 2, pos[1] + h / 2)
    rx0, ry0, rx1, ry1 = guidance['region_box']
    inside = rx0 - 0.03 <= (box[0] + box[2]) / 2 <= rx1 + 0.03 and ry0 - 0.03 <= pos[1] <= ry1 + 0.03

    def cover(b):
        ox = max(0.0, min(b[2], box[2]) - max(b[0], box[0]))
        oy = max(0.0, min(b[3], box[3]) - max(b[1], box[1]))
        return ox * oy / max(1e-6, w * h)
    worst = max((cover(s['box']) for s in guidance.get('subjects', [])), default=0.0)
    if inside and worst <= max_cover:
        return {'kept_model': True, 'model': pos, 'subject_cover': round(worst, 3)}
    side, ax, ay = REGION_ANCHOR[guidance['region']]
    # The text box is the layer box; align its edge, not the glyph run, to the anchor.
    x = ax + size[0] / 2 if side == 'left' else ax - size[0] / 2 if side == 'right' else ax
    layer['args']['position'] = [round(x, 4), round(ay, 4)]
    return {'kept_model': False, 'model': pos, 'moved_to': layer['args']['position'],
            'reason': 'outside planned region' if not inside else f'covers a primary subject ({worst:.0%})'}


def fix_text_contrast(calls, clock, video, palette, recolour=True):
    layer = find(calls, 'add_graphic_text_layer')
    if layer is None or video is None:
        return None
    args = layer['args']
    document = args.get('textDocument') or {}
    fill = document.get('fillColor')
    if not isinstance(fill, str) or not fill.startswith('#') or len(fill) != 7:
        return None
    position = settled(args.get('position'), clock['source_in'], clock['duration'])
    size = settled(args.get('size'), clock['source_in'], clock['duration'])
    if not (isinstance(position, list) and isinstance(size, list)):
        return None
    times = [clock['start'] + clock['duration'] * f for f in (0.4, 0.65, 0.9)]
    background = region_luminance(video, times, (position[0], position[1], size[0], size[1]))
    if background is None:
        return None
    current = contrast(_luminance(hex_rgb(fill)), background)
    record = {'fill': fill, 'background_luminance': round(background, 4), 'contrast': round(current, 2)}
    if current >= MIN_CONTRAST:
        return dict(record, action='kept')
    if not recolour:
        return dict(record, action='below floor, not recoloured (film-level colour)')
    candidates = [c for c in (palette or []) if isinstance(c, str) and len(c) == 7] + ['#FFFFFF', '#141414']
    scored = [(contrast(_luminance(hex_rgb(c)), background), c) for c in candidates]
    # Prefer a film palette colour (readable at 4.5, else at least 3.0); neutral white / near-black last.
    palette_scored = scored[:-2]
    good = [s for s in palette_scored if s[0] >= 4.5] or [s for s in palette_scored if s[0] >= MIN_CONTRAST]
    ratio, color = max(good) if good else max(scored)
    document['fillColor'] = color
    args['textDocument'] = document
    return dict(record, action='recoloured', new_fill=color, new_contrast=round(ratio, 2))


# --------------------------------------------------------------------- the rewrite --

def recipe_for(plan, step, case_id):
    from prproducer import creative_entrances
    scene = next((s for s in plan['sequences'] if s['sequence_id'] == step['sequence_id']), None)
    if scene is None or scene.get('scene_role') not in ('content', 'finale'):
        return None, scene
    rows = creative_entrances.scene_entrances(scene, case_id)
    row = next((r for r in rows if str(r['asset_order']) == str(step['asset_order'])), None)
    return row, scene


_LOCKUPS = {}


# 11-08: the art director decides the finale composition. The rule lockup (one centred logo-over-wordmark
# column) is now applied ONLY for the archetypes it actually describes; for the others the Editor's own
# placement from the director's sentence is kept and only the value/visibility guards run.
ARCHETYPE_LOCKUP = ('centered_stack', 'emblem_focus')


def near(place, target, move=0.04, scale=0.25):
    """Editor placement close enough to the template box: centre within `move`, size within +-`scale`."""
    try:
        (x, y), (w, h) = place['position'][:2], place['size'][:2]
        (tx, ty), (tw, th) = target['position'][:2], target['size'][:2]
    except (TypeError, ValueError, KeyError):
        return False
    return abs(x - tx) <= move and abs(y - ty) <= move and abs(w / tw - 1) <= scale and abs(h / th - 1) <= scale


def snap_full_canvas(calls, alias, t0, duration):
    m = find(calls, 'set_clip_motion', alias) or find(calls, 'set_clip_motion')
    want = {'position': [0.5, 0.5], 'size': [1.0, 1.0]}
    if m is None:
        calls.append({'tool': 'set_clip_motion', 'args': dict(want, anchorPoint=[0.5, 0.5], rotation=0,
                                                              clipAlias=alias)})
        return {'element': 'layout graphic', 'model': None, 'kept_model': False}
    model = {'position': settled(m['args'].get('position'), t0, duration),
             'size': settled(m['args'].get('size'), t0, duration)}
    keep = near(model, want, move=0.01, scale=0.02)
    if not keep:
        m['args'].update(want, anchorPoint=[0.5, 0.5], rotation=0)
    return {'element': 'layout graphic', 'model': model, 'kept_model': keep}


def snap_title(layer, anchor, t0, duration, move=0.045):
    pos = settled(layer['args'].get('position'), t0, duration)
    size = settled(layer['args'].get('size'), t0, duration)
    if not (isinstance(pos, list) and isinstance(size, list)):
        return {'element': 'title', 'model': None, 'kept_model': False, 'note': 'no settled box'}
    x = anchor['x_left'] + size[0] / 2 if 'x_left' in anchor else anchor['cx']
    want = [round(x, 4), round(anchor['cy'], 4)]
    keep = abs(pos[0] - want[0]) <= move and abs(pos[1] - want[1]) <= move
    if not keep:
        layer['args']['position'] = want
    if anchor.get('align') and isinstance(layer['args'].get('textDocument'), dict):
        layer['args']['textDocument']['alignment'] = anchor['align']
    return {'element': 'title', 'model': {'position': pos, 'size': size}, 'target': want, 'kept_model': keep}


def finale_lockup(plan, step, all_steps, all_prepared):
    """Logo-over-art-wordmark layout for the finale (creative_art_finale.lockup), or None."""
    if plan.get('_layout'):
        return None   # 11-09: the layout template's own target boxes apply (rewrite_step, layout_snap)
    scheme = plan.get('_style_scheme') or {}
    archetype = ((scheme.get('finale') or {}).get('archetype'))
    if archetype and archetype not in ARCHETYPE_LOCKUP:
        return None
    if not all_steps or not all_prepared:
        return None
    key = (plan.get('case_id'), step['sequence_id'])
    if key in _LOCKUPS:
        return _LOCKUPS[key]
    scene = next(s for s in plan['sequences'] if s['sequence_id'] == step['sequence_id'])
    index = {(s['sequence_id'], str(s['asset_order'])): i for i, s in enumerate(all_steps)}
    def path(asset):
        entry = all_prepared.get(index[(scene['sequence_id'], str(asset['asset_order']))]) or {}
        return entry.get('path')
    art = next((a for a in scene['assets'] if a.get('_art_text')), None)
    if art is None:
        _LOCKUPS[key] = None
        return None
    logo = next((a for a in scene['assets'] if a.get('composition_role') == 'foreground'
                 and not a.get('_art_text') and not a.get('_support')), None)
    from prproducer.creative_art_finale import lockup
    value = lockup(path(logo) if logo else None, path(art))
    value['logo_order'] = logo['asset_order'] if logo else None
    value['art_order'] = art['asset_order']
    _LOCKUPS[key] = value
    return value


PLANNED_BLEND = __import__('re').compile(r'\b(Screen|Add|Lighten|Multiply|Overlay|Linear Dodge)\b blend', __import__('re').I)


def enforce_planned_blend(calls, step):
    """Validate the executed blend mode against the semantic plan (11-06, comp_05: plan 'Screen', Editor 'normal',
    a black-ground grain clip covered the portrait for 3.4 s). Keep the model's choice when it matches; otherwise
    set the planned mode and give an opaque full-opacity overlay a quiet opacity envelope. Recorded."""
    plan_text = (step.get('semantic_plan') or [{}])[0].get('effect_behavior') or ''
    match = PLANNED_BLEND.search(plan_text)
    if not match:
        return None
    want = match.group(1).lower().replace(' ', '_')
    op = find(calls, 'set_clip_opacity')
    if op is None:
        return {'planned': want, 'model': None, 'action': 'no opacity call'}
    got = str(op['args'].get('blendMode') or 'normal').lower()
    if got == want:
        return {'planned': want, 'model': got, 'action': 'model kept'}
    op['args']['blendMode'] = want
    action = 'blend mode set to plan'
    value = op['args'].get('opacity')
    if not is_kf(value) and (value is None or float(value) >= 99):
        clock = clip_clock(calls)
        if clock:
            t0, d = clock['source_in'], clock['duration']
            w = min(0.6, 0.25 * d)
            op['args']['opacity'] = column([(t0, 0), (t0 + w, 60), (t0 + d - w, 60), (t0 + d, 0)])
            action += ' + quiet opacity envelope (0-60-0)'
    return {'planned': want, 'model': got, 'action': action}


def rewrite_step(calls, *, plan, step, case_id, prepared=None, observation=None, all_steps=None, all_prepared=None):
    """Return (calls, receipt). Calls are rewritten copies; the model's originals stay on disk."""
    calls = copy.deepcopy(calls)
    receipt = {'rule': 'entrance-keyframes-v1', 'clamped': clamp_values(calls)}
    blend = enforce_planned_blend(calls, step)
    if blend:
        receipt['blend'] = blend
    clock = clip_clock(calls)
    row, scene = recipe_for(plan, step, case_id)
    finale = bool(scene and scene.get('scene_role') == 'finale')
    if clock is None:
        return calls, receipt
    t0, duration, alias = clock['source_in'], clock['duration'], clock['alias']
    source = step.get('source') or {}

    if source.get('_layout_graphic'):
        # LAYOUT_PLAYBOOK (11-09): a template graphic is drawn on a full canvas, the way the corpus lays out
        # frames / rules / cards; it must sit at the canvas centre at full size.
        receipt['layout_snap'] = snap_full_canvas(calls, alias, t0, duration)

    if source.get('type') == 'text':
        layer0 = find(calls, 'add_graphic_text_layer')
        if layer0 is not None and source.get('_title_anchor'):
            receipt['layout_snap'] = snap_title(layer0, source['_title_anchor'], t0, duration)
        guidance = source.get('_title_guidance')
        scene_color = source.get('_title_contrast') or {}
        if scene_color.get('version') != 'scene-title-contrast-v1':
            scene_color = {}
        if guidance and scene_color:
            guidance = dict(guidance, color=scene_color['fill_color'])
        if layer0 is not None and guidance:
            # GLOBAL_GUIDANCE (11-09): the film-level pass fixed one font / size / colour for every content title
            # and each scene's region from the subject layout; realise it and record what the Editor already had.
            receipt['typography'] = unify_typography(layer0, guidance)
            if guidance.get('initial_ink_footprint'):
                from prproducer.creative_initial_title_footprint import bind
                receipt['initial_ink_footprint'] = bind(layer0, guidance['initial_ink_footprint'])
            else:
                receipt['subject_avoid'] = avoid_subjects(layer0, guidance, t0, duration)
        if layer0 is not None:
            moved_pos, moved = safe_area(settled(layer0['args'].get('position'), t0, duration),
                                         settled(layer0['args'].get('size'), t0, duration))
            if moved:
                layer0['args']['position'] = moved_pos
                receipt['safe_area'] = moved
        if guidance or scene_color:
            # The film colour was checked against every scene's measured luminance; measure only, never recolour
            # one scene on its own (that is what split the art200 titles into different colours).
            receipt['contrast'] = fix_text_contrast(calls, clock, observation, None, recolour=False)
            if scene_color:
                receipt['title_color_policy'] = dict(scene_color)
                if receipt['contrast']:
                    receipt['contrast']['reason'] = 'Preserve the scene-specific planned color and contrast shadow; average background luminance is diagnostic only.'
        else:
            receipt['contrast'] = fix_text_contrast(calls, clock, observation,
                                                    (plan.get('film_style') or {}).get('palette'))

    if row is None:
        if finale and source.get('composition_role') != 'effect':
            receipt['finale_hold'] = hold_visible(calls, alias, t0)
        return calls, receipt

    recipe = row['recipe']
    window = max(0.3, min(WINDOW[recipe], 0.3 * duration))
    receipt.update(recipe=recipe, element=row['element'], window_seconds=round(window, 3), finale=finale)
    exit_after = t0 + max(window + 0.2, 0.5 * duration)

    opacity_call = find(calls, 'set_clip_opacity', alias) or find(calls, 'set_clip_opacity')
    if opacity_call is None:
        opacity_call = {'tool': 'set_clip_opacity', 'args': {'opacity': 100, 'blendMode': 'normal', 'clipAlias': alias}}
        calls.append(opacity_call)
    model_opacity = opacity_call['args'].get('opacity')
    opacity_tail = [] if finale else exit_tail(model_opacity, exit_after, rising=False)

    def set_opacity(points):
        points = points + opacity_tail
        opacity_call['args']['opacity'] = column(points) if len(points) > 1 else 100
    if recipe in ('rise_fade', 'blur_resolve'):
        set_opacity(eased(t0, window, 0, 100))
    elif recipe in LOGO_START:
        set_opacity(eased(t0, 0.5 * window, 0, 100))
    else:
        set_opacity([(t0, 100)] if opacity_tail else [])

    lock = finale_lockup(plan, step, all_steps, all_prepared) if finale else None
    art = bool(source.get('_art_text'))
    # MODEL_PLACEMENT (11-08): with a director-chosen archetype or a layout template there is no rule lockup, so
    # the element keeps the placement the Editor predicted from that sentence and only its entrance is
    # rule-written. Without this, an art wordmark (an image standing in for text) fell through to the text
    # branch and the Editor's unclosed crop survived (comp_04 11-08: crop bottom 60 -> 36).
    # 11-09: gated on there actually being a directed placement. In the mainline, a film whose wordmark fell
    # back to native text has no lockup, and this branch used to adopt the Editor's logo size unchecked -
    # bypassing fit_logo's width cap and shipping a full-canvas logo (v13 comp_11: box [-0.04,-0.62,1.04,1.31]).
    directed = bool(source.get('_target') or plan.get('_style_scheme'))
    if lock is None and finale and directed and (art or row['element'] == 'logo'):
        m = find(calls, 'set_clip_motion', alias) or find(calls, 'set_clip_motion')
        place = None
        if m is not None:
            place = {'position': settled(m['args'].get('position'), t0, duration),
                     'size': settled(m['args'].get('size'), t0, duration)}
            if not (isinstance(place['position'], list) and isinstance(place['size'], list)):
                place = None
        target = source.get('_target')
        if target:
            # LAYOUT_PLAYBOOK (11-09): the Editor's placement is kept when it lands on the template box.
            keep = place is not None and near(place, target)
            receipt['layout_snap'] = {'element': 'art wordmark' if art else 'logo', 'model': place,
                                      'target': target, 'kept_model': keep}
            place = place if keep else {'position': list(target['position']), 'size': list(target['size'])}
            lock = {'mark': place, 'logo': place, 'model_placement': keep}
        elif place is not None:
            lock = {'mark': place, 'logo': place, 'model_placement': True}
    if lock and (row['element'] == 'logo' and lock.get('logo') or art):
        place = lock['mark' if art else 'logo']
        motion = find(calls, 'set_clip_motion', alias) or find(calls, 'set_clip_motion')
        if motion is None:
            motion = {'tool': 'set_clip_motion', 'args': {'clipAlias': alias}}
            calls.append(motion)
        model = {k: motion['args'].get(k) for k in ('position', 'size')}
        motion['args'].update(anchorPoint=[0.5, 0.5], rotation=0)
        position, size = place['position'], place['size']
        if not art:
            start = LOGO_START[recipe]
            motion['args']['position'] = position
            motion['args']['size'] = column(eased(t0, window, [round(v * start, 4) for v in size], size))
        else:
            motion['args']['size'] = size
            rise = RISE if recipe == 'rise_fade' else 0.6 * RISE if recipe == 'crop_reveal_up' else 0
            motion['args']['position'] = (column(eased(t0, window, [position[0], round(position[1] + rise, 4)],
                                                       position)) if rise else position)
            crops = [c for c in calls if c['tool'] == 'apply_crop_effect']
            if recipe in ('crop_wipe_right', 'crop_reveal_up'):
                side = 'right' if recipe == 'crop_wipe_right' else 'bottom'
                crop = crops[0] if crops else None
                if crop is None:
                    crop = {'tool': 'apply_crop_effect', 'args': {'clipAlias': alias}}
                    calls.append(crop)
                for other in CROP_SIDES:
                    crop['args'][other] = 0
                crop['args'][side] = column(eased(t0, window, 100, 0))
                crop['args']['edgeFeather'] = 0
                fade = 0.4 * window
            else:
                for c in crops:
                    calls.remove(c)
                fade = window
            opacity_call['args']['opacity'] = column(eased(t0, fade, 0, 100))
            opacity_call['args']['blendMode'] = 'normal'
        receipt['lockup'] = {'element': 'art wordmark' if art else 'logo', 'model': model, 'placement': place,
                             'source': 'model placement + rule entrance' if lock.get('model_placement')
                             else 'rule lockup'}
        receipt['finale_hold'] = hold_visible(calls, alias, t0)
        return calls, receipt

    if row['element'] == 'logo':
        motion = find(calls, 'set_clip_motion', alias) or find(calls, 'set_clip_motion')
        if motion is None:
            receipt['error'] = 'logo step has no set_clip_motion'
            return calls, receipt
        position = settled(motion['args'].get('position'), t0, duration)
        size = settled(motion['args'].get('size'), t0, duration)
        if isinstance(size, list) and min(size) < 0.02 and is_kf(motion['args'].get('size')):
            size = max((v for _, v in pairs(motion['args']['size'])), key=lambda v: v[0])
        box = alpha_box(prepared.get('path')) if prepared else None
        model_position = position
        position, factor = fit_logo(position, size, box)
        final = [round(v * factor, 4) for v in size]
        start_scale = LOGO_START[recipe]
        if start_scale > 1 and box is not None:
            # The landing logo may overhang the brand zone only slightly while the brand is still entering.
            reach = final[1] * (box[3] - 0.5)
            room = LOGO_VISIBLE_BOTTOM_MAX + 0.03 - position[1]
            if reach > 0:
                start_scale = max(1.06, min(start_scale, room / reach))
        motion['args']['position'] = position
        motion['args']['size'] = column(eased(t0, window, [round(v * start_scale, 4) for v in final], final))
        receipt['logo'] = {'model_position': model_position, 'position': position, 'model_size': size,
                           'cap_factor': round(factor, 4), 'final_size': final,
                           'start_scale': round(start_scale, 3), 'alpha_box': box}
        return calls, receipt

    layer = find(calls, 'add_graphic_text_layer')
    if layer is None:
        receipt['error'] = 'text step has no add_graphic_text_layer'
        return calls, receipt
    position = settled(layer['args'].get('position'), t0, duration)
    layer['args']['position'] = position
    for key in ('size', 'rotation'):
        if is_kf(layer['args'].get(key)):
            layer['args'][key] = settled(layer['args'][key], t0, duration)
    if recipe in ('rise_fade', 'crop_reveal_up') and isinstance(position, list):
        rise = RISE if recipe == 'rise_fade' else 0.6 * RISE
        layer['args']['position'] = column(eased(t0, window, [position[0], round(position[1] + rise, 4)], position))

    if recipe in ('crop_wipe_right', 'crop_reveal_up'):
        side = 'right' if recipe == 'crop_wipe_right' else 'bottom'
        crop = find(calls, 'apply_crop_effect', alias) or find(calls, 'apply_crop_effect')
        if crop is None:
            crop = {'tool': 'apply_crop_effect', 'args': {'left': 0, 'top': 0, 'right': 0, 'bottom': 0,
                                                          'edgeFeather': 0, 'clipAlias': alias}}
            calls.append(crop)
        tail = [] if finale else exit_tail(crop['args'].get(side), exit_after, rising=True)
        for other in CROP_SIDES:
            if other != side:
                crop['args'][other] = 0
        crop['args'][side] = column(eased(t0, window, 100, 0) + tail)
        if not isinstance(crop['args'].get('edgeFeather'), (int, float)):
            crop['args']['edgeFeather'] = 0
        receipt['crop_exit_kept'] = bool(tail)
    else:
        for call in [c for c in calls if c['tool'] == 'apply_crop_effect']:
            # A stray crop on a non-crop recipe: keep only a static, visible crop.
            for side in CROP_SIDES:
                value = call['args'].get(side)
                call['args'][side] = 0 if is_kf(value) else value

    if recipe == 'blur_resolve':
        blur = find(calls, 'apply_gaussian_blur_effect', alias) or find(calls, 'apply_gaussian_blur_effect')
        start = 50
        if blur is None:
            blur = {'tool': 'apply_gaussian_blur_effect', 'args': {'blurDimensions': 0, 'clipAlias': alias}}
            calls.append(blur)
        else:
            points = pairs(blur['args'].get('blurriness'))
            if points and 10 <= float(points[0][1]) <= 150:
                start = float(points[0][1])
        blur['args']['blurriness'] = column(eased(t0, window, start, 0))

    receipt['opacity_exit_kept'] = bool(opacity_tail)
    if finale:
        receipt['finale_hold'] = hold_visible(calls, alias, t0)
    return calls, receipt


def hold_visible(calls, alias, t0):
    """End-card contract: every finale element ends fully visible (no opacity fade-out, no crop-out)."""
    changes = []
    for call in calls:
        if call['args'].get('clipAlias') not in (None, alias):
            continue
        if call['tool'] == 'set_clip_opacity' and is_kf(call['args'].get('opacity')):
            points = pairs(call['args']['opacity'])
            if float(points[-1][1]) < 99:
                peak = max(range(len(points)), key=lambda i: (float(points[i][1]), -i))
                kept = points[:peak + 1] if float(points[peak][1]) >= 99 else points[:peak + 1] + [(points[peak][0] + 0.3, 100)]
                call['args']['opacity'] = column_or_value(kept)
                changes.append('opacity exit removed')
        if call['tool'] == 'apply_crop_effect':
            for side in CROP_SIDES:
                points = pairs(call['args'].get(side))
                if points and float(points[-1][1]) > 1:
                    low = min(range(len(points)), key=lambda i: (float(points[i][1]), i))
                    call['args'][side] = column_or_value(points[:low + 1]) if float(points[low][1]) <= 1 else 0
                    changes.append(f'crop {side} exit removed')
    return changes

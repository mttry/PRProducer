"""Film-level guidance pass (2026-11-09), run once after every scene has been planned.

Why: scenes are planned one at a time (creative_composite.collect step 8), each seeing only itself, and the
plan names typography only by category ("Set in a bold sans-serif typeface"). The Editor then picks a concrete
font per step - art200 shipped NexaLight / DejaVuSans, Montserrat-Light / DejaVuSans, BebasNeueBold /
BebasNeue-Regular in the two scenes of one film, title sizes 100 vs 150, and the per-scene contrast rule
recoloured titles scene by scene. Title regions were chosen from the film style without knowing where the
subject is.

What: one planning call sees ALL scenes together - every title, every scene's subject layout
(creative_subject_layout, frames of the clip actually used) and measured region luminance - and decides one
film typography (exact font, one size, one colour) and each scene's title region. The validator checks the
decision against measurements: the font must render exactly (no fontconfig substitution), every title must fit
its region at the chosen size (measured glyph width), the colour must contrast with every chosen region
(measured luminance), and no region may cover a primary subject or a face. Rows are then rewritten
deterministically and re-validated with the scene validator.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from prproducer import creative_subject_layout as sl

ROOT = Path(__file__).resolve().parents[1]
FONT_TABLE = json.loads((ROOT / 'asset_library/prompts/text_font_style_table.json').read_text())['fonts']
EXTRA_REGIONS = {'lower-right': 'in the lower-right region', 'upper-right': 'in the upper-right region'}
ALIGN = {'upper-left': 'left', 'lower-left': 'left', 'upper-right': 'right', 'lower-right': 'right',
         'center': 'center', 'lower-center': 'center'}
REGION_WIDTH = {r: b[2] - b[0] for r, b in sl.REGIONS.items()}
FIT = 0.92            # a title may use at most 92 % of its region's width
MIN_CONTRAST = 3.0
MAX_SUBJECT_OVERLAP = 0.25
MAX_FACE_OVERLAP = 0.05
NEUTRALS = ('#FFFFFF', '#141414')

PROMPT = '''You are the FILM-LEVEL GUIDANCE reviewer of a video-editing agent. Every scene of this film has
already been planned on its own. You now see all of them together and make the decisions that must hold for
the whole film, so that the scenes read as one piece.

You are given: the film style, every content scene with its title text, the scene plate's subject layout
(where the people / faces / products / key action are, as boxes in canvas fractions, from frames of the exact
clip used) and, for each of six title regions, the model rating, the measured overlap with primary subjects
and faces, the measured luminance (0 = black, 1 = white) and texture; and the font candidates that render
exactly, with the measured width of every title at 100 pt in each font.

Decide:
1. typography for ALL content titles together: ONE font (from font_candidates, matching the film's title style
   category), ONE font_size in points, ONE color. Same font, size and colour in every scene. Size: the widest
   title must fit inside its region (width at size S = width_at_100pt * S / 100; each region's usable width is
   given). Prefer a confident headline size; do not shrink below what the film needs to read clearly.
   Colour: the "color" field MUST be copied exactly from colour_candidates in the payload (nothing else is
   accepted). Pick the one that contrasts with the measured luminance of EVERY chosen region (contrast ratio
   >= 3.0; the ratio for each candidate colour and region is given). If no palette colour clears 3.0 in all of
   them, take the neutral that does, or choose regions for which a palette colour does clear it.
2. title_region for each scene, from the six regions: keep the title off primary subjects and faces and off
   busy areas. Use the SAME region in every scene when it is good in every scene; change it only for a scene
   whose footage needs it, and say why.
3. notes: up to three short cross-scene observations (e.g. the two titles' lengths differ a lot).

Return only JSON:
{"typography": {"font": str, "font_size": int, "color": "#RRGGBB", "reason": str},
 "scenes": [{"sequence_id": str, "title_region": str, "reason": str}],
 "notes": [str]}
Reasons under 25 words.'''


# ------------------------------------------------------------------ fonts --

def _resolver():
    import sys
    sys.path.insert(0, str(ROOT))
    from render_premiere_state_with_ffmpeg import FontResolver
    return FontResolver(None)


def category_of(style):
    s = style.lower()
    for cat in ('sans-serif', 'serif', 'script', 'handwritten', 'monospace', 'display', 'slab'):
        if cat in s:
            return cat
    return s.split()[-1]


def font_candidates(style, titles, limit=14):
    """Fonts of the title style's category that resolve to an exact face, with measured title widths."""
    from PIL import ImageFont
    cat = category_of(style)
    weight = style.lower().replace(cat, '').strip()
    resolver = _resolver()
    out = []
    for name, info in FONT_TABLE.items():
        if info.get('category') != cat:
            continue
        try:
            face = resolver.resolve(name)
        except Exception:
            face = None
        if not face:
            continue
        try:
            font = ImageFont.truetype(face['path'], 100)
        except OSError:
            continue
        widths = {t: round(font.getlength(t) / 1920, 4) for t in titles}
        out.append({'font': name, 'weight': info.get('weight'), 'width': info.get('width'),
                    'matches_style_weight': (info.get('weight') or '') in weight or weight in (info.get('weight') or ''),
                    'title_width_at_100pt': widths, 'path': face['path']})
    # The table is ordered by how often the corpus uses each font; keep that order within the weight match.
    out.sort(key=lambda f: not f['matches_style_weight'])
    return out[:limit]


# ------------------------------------------------------------------ colour --

def _lin(c):
    c = c / 255
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def rel_lum(hexv):
    h = hexv.lstrip('#')
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def ratio(l1, l2):
    a, b = sorted((l1, l2), reverse=True)
    return (a + 0.05) / (b + 0.05)


# ------------------------------------------------------------------ payload / validation --

def content_scenes(plan):
    return [s for s in plan['sequences'] if s.get('scene_role') == 'content']


def title_of(scene):
    return next((a for a in scene['assets'] if a['type'] == 'text'), None)


def payload(plan, layouts, fonts):
    style = plan['film_style']
    colours = [c.upper() for c in style['palette']] + list(NEUTRALS)
    scenes = []
    for s in content_scenes(plan):
        t = title_of(s)
        lay = layouts[s['sequence_id']]
        table = sl.region_table(lay)
        for r, row in table.items():
            row['usable_width'] = round(REGION_WIDTH[r] * FIT, 3)
            row['contrast'] = {c: round(ratio(rel_lum(c), row['luminance']), 2) for c in colours}
        scenes.append({'sequence_id': s['sequence_id'], 'title': t.get('text_content') if t else None,
                       'subjects': lay['subjects'], 'empty_area': lay.get('empty_area'), 'regions': table})
    return {'film_style': {k: style[k] for k in ('look', 'palette', 'title_style', 'title_color', 'title_region')},
            'content_scenes': scenes,
            'font_candidates': [{k: v for k, v in f.items() if k != 'path'} for f in fonts],
            'colour_candidates': colours}


def check(value, plan, layouts, fonts):
    e = []
    typ = value.get('typography') if isinstance(value, dict) else None
    if not isinstance(typ, dict):
        return ['typography object missing']
    by_font = {f['font']: f for f in fonts}
    font = by_font.get(typ.get('font'))
    if font is None:
        e.append(f'typography.font must be one of {list(by_font)}')
    size = typ.get('font_size')
    if not isinstance(size, int) or not 40 <= size <= 260:
        e.append('typography.font_size must be an integer between 40 and 260')
        size = None
    colours = [c.upper() for c in plan['film_style']['palette']] + list(NEUTRALS)
    colour = str(typ.get('color', '')).upper()
    if colour not in colours:
        e.append(f'typography.color must be copied exactly from colour_candidates: {colours} '
                 f'(got {typ.get("color")!r})')
        colour = None
    scenes = value.get('scenes')
    ids = [s['sequence_id'] for s in content_scenes(plan)]
    if not isinstance(scenes, list) or [x.get('sequence_id') for x in scenes] != ids:
        return e + [f'scenes must list exactly {ids} in order']
    titles = {s['sequence_id']: (title_of(s) or {}).get('text_content') for s in content_scenes(plan)}
    for x in scenes:
        sid, region = x['sequence_id'], x.get('title_region')
        if region not in sl.REGIONS:
            e.append(f'{sid}: title_region must be one of {list(sl.REGIONS)}')
            continue
        table = sl.region_table(layouts[sid])
        row = table[region]
        if plan.get('_initial_title_footprint') and font and size:
            from prproducer.creative_initial_title_footprint import validated_table
            try:
                row = validated_table(plan['_initial_title_footprint'], sid, titles[sid], typ,
                                      region, layouts[sid], font, row)
            except (KeyError, ValueError, OSError) as exc:
                e.append(f'{sid}: initial ink proof invalid: {exc}')
        if row['face_overlap'] > MAX_FACE_OVERLAP or row['primary_subject_overlap'] > MAX_SUBJECT_OVERLAP:
            fine = [r for r, v in table.items() if v['face_overlap'] <= MAX_FACE_OVERLAP
                    and v['primary_subject_overlap'] <= MAX_SUBJECT_OVERLAP]
            if fine or plan.get('_initial_title_footprint'):
                e.append(f'{sid}: {region} covers a primary subject ({row["primary_subject_overlap"]:.0%}) or a '
                         f'face ({row["face_overlap"]:.0%}); regions clear of them: {fine}')
        if row['model_rating'] == 'bad' and any(v['model_rating'] != 'bad' for v in table.values()):
            e.append(f'{sid}: {region} is rated bad ({row["model_reason"]})')
        effective = str(x.get('color', colour)).upper() if plan.get('_adaptive_title_color') else colour
        if x.get('color') and not plan.get('_adaptive_title_color') and str(x['color']).upper()!=colour:
            e.append(f'{sid}: per-scene colour requires a verified infeasibility exception')
        if effective not in colours:
            e.append(f'{sid}: colour must be from the existing palette or approved neutrals')
        if effective in colours:
            c = ratio(rel_lum(effective), row['luminance'])
            if c < MIN_CONTRAST:
                e.append(f'{sid}: colour {colour} has contrast {c:.2f} against {region} (luminance '
                         f'{row["luminance"]}); needs >= {MIN_CONTRAST}')
        if font and size and titles.get(sid):
            w = font['title_width_at_100pt'][titles[sid]] * size / 100
            usable = REGION_WIDTH[region] * FIT
            if w > usable:
                fits = int(100 * usable / font['title_width_at_100pt'][titles[sid]])
                e.append(f'{sid}: "{titles[sid]}" is {w:.2f} wide at {size} pt in {font["font"]} but {region} '
                         f'allows {usable:.2f}; at most {fits} pt fits')
    return e



def stage_fields():
    from prproducer import creative_two_stage as stage
    return stage.FIELDS


# ------------------------------------------------------------------ apply --

def apply(plan, value, layouts, fonts, *, old_region_phrase):
    """Rewrite the content-title rows and attach the film-level decisions; returns the receipt."""
    from prproducer import creative_composite as comp
    from semantic_case_annotation.add_text_font_color_to_plan import sentence
    comp.TITLE_REGIONS.update(EXTRA_REGIONS)
    style = plan['film_style']
    typ = value['typography']
    font = next(f for f in fonts if f['font'] == typ['font'])
    old_sentence = sentence(style['title_style'], style['title_color'])
    receipt = {'typography': {k: typ[k] for k in ('font', 'font_size', 'color', 'reason')}, 'scenes': []}
    for s, x in zip(content_scenes(plan), value['scenes']):
        scene_colour = x.get('color', typ['color']) if plan.get('_adaptive_title_color') else typ['color']
        new_sentence = sentence(style['title_style'], scene_colour)
        t = title_of(s)
        if t is None:
            continue
        region = x['title_region']
        phrase = comp.TITLE_REGIONS[region]
        before = {k: t[k] for k in ('function', 'spatial_layout')}
        prior_colour = (t.get('_title_guidance') or {}).get('color', style['title_color'])
        prior_sentence = sentence(style['title_style'], prior_colour)
        if t['function'].rstrip().endswith(prior_sentence):
            t['function'] = t['function'].rstrip()[:-len(prior_sentence)] + new_sentence
        elif t['function'].rstrip().endswith(old_sentence):
            t['function'] = t['function'].rstrip()[:-len(old_sentence)] + new_sentence
        layout = t['spatial_layout']
        if old_region_phrase in layout:
            layout = layout.replace(old_region_phrase, phrase)
        elif phrase not in layout:
            layout = f'Positioned {phrase}. ' + layout
        align = ALIGN[region]
        if align != 'center' and f'{align}-aligned' not in layout:
            layout = layout.rstrip() + f' The text is {align}-aligned.'
        t['spatial_layout'] = layout
        width = font['title_width_at_100pt'][t['text_content']] * typ['font_size'] / 100
        ink = (plan.get('_initial_title_footprint') or {}).get('scenes', {}).get(s['sequence_id'])
        if ink:
            t['spatial_layout'] = t['spatial_layout'].rstrip() + (
                ' Initial measured title ink occupies canvas box ' + json.dumps(ink['box']) +
                ', with canvas center ' + json.dumps(ink['position']) +
                ' and ink extent ' + json.dumps(ink['size']) +
                '. Realize the selected font and size without additional tracking or geometric scaling; '
                'the post-render native acceptance checks this exact ink footprint.')
        t['_title_guidance'] = {'region': region, 'region_box': list(sl.REGIONS[region]), 'align': align,
                                'font': typ['font'], 'font_size': typ['font_size'], 'color': scene_colour,
                                'measured_width': round(width, 4),
                                'subjects': [s_ for s_ in layouts[s['sequence_id']]['subjects']
                                             if s_['importance'] == 'primary']}
        if ink:
            t['_title_guidance']['initial_ink_footprint'] = copy.deepcopy(ink)
            t['_title_guidance']['measured_width'] = ink['size'][0]
        receipt['scenes'].append({'sequence_id': s['sequence_id'], 'region': region, 'reason': x['reason'],
                                  'changed': {k: before[k] != t[k] for k in before}})
        # Re-run the scene's own validator with the film-level decisions in force.
        check_style = dict(style, title_region=region, title_color=scene_colour)
        plate = next(a for a in s['assets'] if a.get('composition_role') == 'background')
        rows = [{k: a[k] for k in ('asset_order', *stage_fields())} for a in s['assets']]
        errs = [er for er in comp.scene_validator(s, {'entrance': [], 'exit': []}, check_style,
                                                  plate['asset_order'])(rows)
                if 'title' in er.lower()]
        if errs:
            raise ValueError(f"{s['sequence_id']}: guidance rewrite breaks the scene contract: {errs[:2]}")
    plan['_typography'] = {'font': typ['font'], 'font_size': typ['font_size'], 'color': typ['color'],
                           'font_file': font['path'], 'version': '20261109'}
    if plan.get('_adaptive_title_color'):
        plan['_typography']['scene_colors'] = {x['sequence_id']: x.get('color', typ['color']) for x in value['scenes']}
        receipt['scene_colors'] = plan['_typography']['scene_colors']
    receipt['notes'] = value.get('notes', [])
    return receipt





def run(plan, prepared_by_item, out):
    """Annotate subjects, make the film-level decision, rewrite rows. Cached at out/global_guidance.json."""
    from prproducer import creative_composite as comp
    from prproducer import creative_two_stage as stage
    out = Path(out)
    layouts = {}
    for s in content_scenes(plan):
        plate = next(a for a in s['assets'] if a.get('composition_role') == 'background')
        entry = prepared_by_item[id(plate)]
        layouts[s['sequence_id']] = sl.annotate(entry['path'], plate['type'], out / 'subjects' / s['sequence_id'],
                                                entry.get('caption') or '')
    titles = [title_of(s)['text_content'] for s in content_scenes(plan) if title_of(s)]
    fonts = font_candidates(plan['film_style']['title_style'], titles)
    if not fonts:
        raise ValueError(f"no exact-rendering font for title style {plan['film_style']['title_style']!r}")
    body = payload(plan, layouts, fonts)
    (out / 'guidance_payload.json').write_text(json.dumps(body, ensure_ascii=False, indent=2))
    cached = out / 'global_guidance.json'
    value = json.loads(cached.read_text()) if cached.is_file() else None
    if value is None or check(value, plan, layouts, fonts):
        value = stage.structured_call(PROMPT, body, out / 'guidance_calls',
                                      lambda v: check(v, plan, layouts, fonts))
        cached.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    old_phrase = comp.TITLE_REGIONS[plan['film_style']['title_region']]
    receipt = apply(plan, value, layouts, fonts, old_region_phrase=old_phrase)
    (out / 'global_guidance_applied.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
    return receipt

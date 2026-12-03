"""Composite bmk: two content scenes + a finale, nested in a thin main sequence.

query -> film style + content inventory -> retrieval/review/generation (style-aware) ->
preparation/captions -> arrangement (order/reuse/drop) -> transition stage (one mechanism per cut)
-> transition-material acquisition (mattes, light flashes) -> fixed timing with per-cut overlaps ->
fixed-length source selection and crops -> per-scene five-field plans -> main-sequence plan with
transitions and fixed timings -> Editor-ready plan.

Design: COMPOSITE_BMK_V2_PLAN_20261027.md (timing, style, overlapping hand-offs) and
COMPOSITE_BMK_V3_PLAN_20261027.md (decoration scope, transition stage, finale focal group).
Training basis: training/transition_recipe_audit_20261026/ (cuts, wording, finale_layout/, text_size/).
Earlier versions: prproducer/backups_20261023/creative_composite.*.py.
The existing intro/transition/slideshow paths are untouched.
"""
from __future__ import annotations

import copy
import json
import re
import subprocess
from pathlib import Path

from prproducer import creative_two_stage as stage
from prproducer.creative_plan_adapter import adapt

ROOT = Path(__file__).resolve().parents[1]
RECIPES = json.loads((ROOT / 'asset_library/prompts/composite_handoff_recipes.json').read_text())
STYLE_CATALOG = json.loads((ROOT / 'asset_library/prompts/text_style_catalog.json').read_text())['styles']
TITLE_REGIONS = {'lower-center': 'centered horizontally in the lower region',
                 'lower-left': 'in the lower-left region',
                 'upper-left': 'in the upper-left region',
                 'center': 'centered on the canvas'}

# Finale (user, 10-28): a logo/intro end card - one centred brand group over either the last content
# scene's footage (softened in preprocessing) or its own generated backdrop, revealed by a matte.
# Sizes follow the training wording -> text ink size (38,177 text layers):
# "moderate horizontal and short vertical" = median 7.5 % tall (caption text);
# "broad horizontal and short vertical" = median 10 % tall, 77 % wide (headline).
# Content titles: the planner words the position and the extent itself; the check only asks that the
# position names the chosen region and that the extent is a headline, not caption-sized text.
REGION_WORDS = {'lower-center': (r'\b(?:lower|bottom)', r'\bcent(?:er|re|ered|red)\b|\bmiddle\b'),
                'lower-left': (r'\b(?:lower|bottom)', r'\bleft\b'),
                'upper-left': (r'\b(?:upper|top)', r'\bleft\b'),
                'lower-right': (r'\b(?:lower|bottom)', r'\bright\b'),
                'upper-right': (r'\b(?:upper|top)', r'\bright\b'),
                'center': (r'\bcent(?:er|re|ered|red)\b|\bmiddle\b',)}
CAPTION_EXTENT = re.compile(r'\b(?:narrow|small|compact|slim)\s+horizontal|'
                            r'\bmoderate\s+horizontal\s+and\s+short\s+vertical', re.I)
FINALE_BELOW = re.compile(r'\b(?:below|beneath|under(?:neath)?)\s+(?!(?:the\s+)?(?:vertical\s+|horizontal\s+)?'
                          r'(?:cent(?:er|re)|middle|midline|frame|canvas)\b)', re.I)
EXTENT_WORDS = re.compile(r'(?:narrow|moderate|broad|compact|small|large|wide|medium|slim)\s+horizontal', re.I)
FINALE_BACKGROUNDS = ('continue_last', 'brand_backdrop')
# Softening baked into a continued plate: the Editor rarely applies a strong enough blur itself.
SOFTEN_FILTER = 'gblur=sigma=18,eq=brightness=-0.05:saturation=0.9'

# Decoration scope (user, 10-27: decoration must never upstage footage, titles or brand).
DECORATION_ALLOWED = re.compile(r'light leak|lens flare|flare|sun ?rays?|bokeh|dust|particles?|sparkles?|'
                                r'film grain|grain|texture|haze|glow|smoke|steam|mist', re.I)
# Word-bounded where a family word overlaps ("texture" vs text); "full frame" stays allowed.
DECORATION_FORBIDDEN = re.compile(r'warp|hyperspace|tunnel|geometric|\bblocks?\b|\bgrids?\b|\bborders?\b|'
                                  r'photo frame|framing|\bshapes?\b|split[- ]screen|layout|\bwipes?\b|transition|'
                                  r'\bmattes?\b|glitch|explosion|\bbursts?\b|\bletters?\b|\blogos?\b|\bicons?\b|'
                                  r'\btext\b|typography', re.I)
DECORATION_POLICY = (
    'Decorative effects (composition_role effect) must be quiet ambient light or texture: soft light '
    'leaks, lens flares, sun rays, floating bokeh, dust particles, soft sparkles, film grain, light haze, '
    'soft glow, gentle smoke or steam. They will sit below the titles and brand at reduced opacity. '
    'Reject candidates that are warp/hyperspace streaks, speed tunnels, geometric blocks, grids, frames, '
    'borders, shape or layout animations, wipes, transition mattes, glitches, frame-filling bursts or '
    'explosions, or anything with letters, logos or icons; reject candidates that would dominate or '
    'cover the subject, or whose look contradicts a realistic live-action subject (e.g. sci-fi streaks '
    'over sports footage). Prefer sparse, soft, edge-weighted light over dense full-frame motion.')
SUBJECT_POLICY = (
    'Background plates: prefer footage with one clear subject and open, uncluttered space in the title '
    'region given by film_style.title_region; reject footage that is mostly black, flickering or '
    'intermittent. Finale backdrop images: rich but calm, with a clear, low-contrast centre for the brand '
    'group and no text or logo. Logo images: one clean, complete emblem on a plain background, no text.')
DECORATION_BELOW = re.compile(r'\b(?:below|beneath|under)\b[^.]*\b(?:title|text|logo|emblem|object|brand|'
                              r'wordmark|foreground|subject)', re.I)
DECORATION_REDUCED = re.compile(r'(?:reduced|partial(?:ly)?|semi[- ]?transparent|low|lower|subtle|faint)'
                                r'[^.]*opacity|opacity[^.]*(?:reduced|partial|semi|low)', re.I)
# "fades in", "fading it in", "fade-in" ... (10-27: "fading it in" was rejected three times).
DECORATION_FADES = (re.compile(r'\bfad(?:e|es|ed|ing)\s+(?:it\s+|up\s+)?in\b|fade-in', re.I),
                    re.compile(r'\bfad(?:e|es|ed|ing)\s+(?:it\s+|down\s+)?out\b|fade-out', re.I))

# Transition mechanisms per cut. entrance/exit are scene-internal recipes (composite_handoff_recipes.json);
# asset: what the transition stage must acquire or generate for the main sequence.
MECHANISMS = {
    'crossfade': {'exit': [], 'entrance': ['fade_in'], 'asset': None},
    'push': {'exit': ['slide_out_{dir}'], 'entrance': ['slide_in_from_{opposite}'], 'asset': None},
    'zoom_through': {'exit': ['zoom_out_past_frame'], 'entrance': ['land_from_enlarged', 'fade_in'], 'asset': None},
    'blur_dissolve': {'exit': [], 'entrance': ['blur_in', 'fade_in'], 'asset': None},
    'light_flash': {'exit': [], 'entrance': ['fade_in'], 'asset': 'flash'},
    'mask_reveal': {'exit': [], 'entrance': [], 'asset': 'mask'},
    'whip': {'exit': [], 'entrance': ['fade_in'], 'asset': 'adjustment:offset_whip'},
    'mirror_flash': {'exit': [], 'entrance': ['fade_in'], 'asset': 'adjustment:mirror_replicate'},
}
# User, 10-28: every scene hand-off is a Track Matte reveal through a retrieved dynamic matte. The other
# Other mechanisms remain for historical replay; new films require dynamic mattes.
# 11-11: remove the art director and restore mask-only scene hand-offs.
CUT_MECHANISMS = ('mask_reveal',)
FLASH_WORDS = re.compile(r'light leak|lens flare|flare|flash|burst of light|light burst', re.I)
MASK_WORDS = re.compile(r'matte|wipe|reveal', re.I)
BANNED_IN_TRANSITION = re.compile(r'\btext\b|letters?|logo|typography', re.I)
# "no text, no shapes, no logos" is what the prompt asks for; only un-negated mentions are banned.
NEGATED = re.compile(r'\b(?:no|without|free of)\s+(?:any\s+)?(?:text|letters?|logos?|typography|shapes?)\b', re.I)

# Timing budget (user, 10-27): about 11-12 s in total, each scene 3-4 s on screen.
SCENE_SECONDS = 4.0
HANDOFF_SECONDS = 0.5
FLASH_SECONDS = (0.6, 1.0)
from prproducer.creative_mask_timing import OVERLAP_SECONDS as MASK_OVERLAP_SECONDS
TARGET_FILM_SECONDS = 11.0
MAX_FILM_SECONDS = 12.0
MIN_HANDOFF_SECONDS = 0.4
MIN_TEXT_SECONDS = 1.5
save = stage.save


def module():
    return stage.task_module('composite')


def font_sentence(style, color):
    from semantic_case_annotation.add_text_font_color_to_plan import sentence
    return sentence(style, color)


def acquisition_prompt():
    native = stage.planner_module().system_prompt('five-fields')
    appendix = native[native.index('## Required composition classification'):]
    appendix = appendix.replace('Put that reviewed requirement in effect_behavior;',
                                'Store that decision during acquisition;')
    appendix = appendix.replace('in any semantic-plan field:', 'during editing:')
    image_rules = (ROOT / 'asset_library/prompts/sequence_plan_five_fields.md').read_text()
    image_rules = image_rules[image_rules.index('## Keep generated images and text independent'):]
    head = module()['acquisition'].replace(
        '{style_catalog}', '\n'.join(f'- {s}' for s in STYLE_CATALOG))
    return (head + '\n' + appendix + '\n' + image_rules + '''

## Acquisition-only phase (final override)
Output only the film_style and the composite inventory described at the top: scene sequences
plus the main sequence, routing metadata and acquisition query/prompt, or exact text_content for
editable text. composition_role MUST be included. Do not output function, temporal_placement,
spatial_layout, clip_relations, effect_behavior, timing, layout, track indices or keyframes.
Plan the hand-off masks in the main sequence only. Add no keys beyond the item schema above, plus matte_target on masks; sequences
carry sequence_id, sequence_name, scene_role and assets.
''')


def scenes_of(plan):
    """Scene sequences in playback order (the order the main sequence places them)."""
    by_id = {s['sequence_id']: s for s in plan['sequences']}
    main = by_id[plan['final_sequence_id']]
    return [by_id[a['source_sequence_id']] for a in main['assets'] if a.get('type') == 'sequence']


def main_of(plan):
    return next(s for s in plan['sequences'] if s['sequence_id'] == plan['final_sequence_id'])


def sub_plan(plan, sequence):
    return {'case_id': plan.get('case_id'), 'sequences': [sequence],
            'final_sequence_id': sequence['sequence_id']}


HEX = re.compile(r'^#[0-9A-Fa-f]{6}$')
STYLE_KEYS = {'look', 'palette', 'title_style', 'title_color', 'brand_style', 'brand_color',
              'title_region', 'effect_family', 'finale_background'}


def validate_film_style(style):
    if not isinstance(style, dict) or set(style) != STYLE_KEYS:
        return [f'film_style must have exactly the keys {sorted(STYLE_KEYS)}']
    errors = []
    palette = style['palette']
    if not isinstance(palette, list) or not 3 <= len(palette) <= 5 or any(
            not isinstance(c, str) or not HEX.match(c) for c in palette):
        errors.append('film_style.palette must be 3-5 #RRGGBB colours')
        palette = []
    upper = {c.upper() for c in palette}
    for key in ('title_style', 'brand_style'):
        if style[key] not in STYLE_CATALOG:
            errors.append(f'film_style.{key} must be one of the listed typography styles')
    for key in ('title_color', 'brand_color'):
        if not isinstance(style[key], str) or style[key].upper() not in upper:
            errors.append(f'film_style.{key} must be one of the palette colours')
    if style['title_region'] not in TITLE_REGIONS:
        errors.append(f'film_style.title_region must be one of {sorted(TITLE_REGIONS)}')
    for key in ('look', 'effect_family'):
        if not isinstance(style[key], str) or len(style[key].split()) < 3:
            errors.append(f'film_style.{key} must be a short descriptive phrase')
    family = style['effect_family'] if isinstance(style['effect_family'], str) else ''
    if not DECORATION_ALLOWED.search(family) or DECORATION_FORBIDDEN.search(family):
        errors.append('film_style.effect_family must be an allowed decoration family (see Decoration scope)')
    if style['finale_background'] not in FINALE_BACKGROUNDS:
        errors.append(f'film_style.finale_background must be one of {FINALE_BACKGROUNDS}')
    return errors


def validate_composite_acquisition(plan, request):
    errors = []
    if plan.get('case_id') != request['case_id']:
        errors.append('Acquisition case_id differs from request')
    errors += validate_film_style(plan.get('film_style'))
    seqs = plan.get('sequences')
    if not isinstance(seqs, list) or not seqs:
        return errors + ['sequences must be a non-empty list']
    roles = [s.get('scene_role') for s in seqs]
    if roles.count('main') != 1 or roles.count('finale') != 1 or roles.count('content') != 2:
        return errors + [f'Expected exactly two content scenes, one finale and one main sequence; got {roles}']
    ids = [s.get('sequence_id') for s in seqs]
    if len(set(ids)) != len(ids):
        return errors + ['sequence_id values must be unique']
    main = next(s for s in seqs if s['scene_role'] == 'main')
    if plan.get('final_sequence_id') != main['sequence_id']:
        errors.append('final_sequence_id must be the main sequence')
    for s in seqs:
        assets = s.get('assets') or []
        orders = [a.get('asset_order') for a in assets]
        if orders != list(range(1, len(assets) + 1)):
            errors.append(f"{s['sequence_id']}: asset_order must be contiguous 1..N, got {orders}")
        for a in assets:
            expected = (stage.ASSET_KEYS | {stage.MATTE_TARGET}
                        if s.get('scene_role') == 'main' and a.get('asset_class') == 'mask' else stage.ASSET_KEYS)
            if set(a) != expected:
                errors.append(f"{s['sequence_id']} item {a.get('asset_order')}: keys must be exactly "
                              f'{sorted(expected)}; differs by {sorted(set(a) ^ expected)}')
    if errors:
        return errors
    scenes_with = [s for s in seqs if s['scene_role'] != 'main']
    given = [s for s in scenes_with if 'target_seconds' in s]
    if given and len(given) != len(scenes_with):
        errors.append('Give target_seconds for every scene sequence or for none')
    for s in given:
        v = s['target_seconds']
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
            errors.append(f"{s['sequence_id']}: target_seconds must be a positive number of seconds")
    scene_ids = {s['sequence_id']: s['scene_role'] for s in seqs if s['scene_role'] != 'main'}
    refs = [a.get('source_sequence_id') for a in main['assets'] if a.get('type') == 'sequence']
    if sorted(refs) != sorted(scene_ids):
        errors.append(f'Main must place every scene exactly once; places {refs}, scenes {sorted(scene_ids)}')
    elif scene_ids[refs[-1]] != 'finale':
        errors.append('The finale must be the last scene placed in the main sequence')
    for a in main['assets']:
        if a.get('type') == 'sequence':
            if any(a.get(k) is not None for k in ('composition_role', 'asset_class', 'query', 'prompt',
                                                  'text_content', 'effect_role', 'source_asset_id')):
                errors.append(f"Main sequence item {a['asset_order']} must leave routing keys null")
        elif a.get('type') == 'audio':
            if a.get('asset_class') != 'semantic' or not a.get('query') or a.get('usage_scope') != 'global':
                errors.append('Main music must be retrieved (query), asset_class semantic, usage_scope global')
        elif a.get('asset_class') == 'mask':
            query = a.get('query') or ''
            if a.get('type') != 'video' or a.get('composition_role') != 'effect' or not query:
                errors.append(f"Main mask {a.get('asset_order')} must be type video, composition_role effect, "
                              'retrieved with a query')
            elif BANNED_IN_TRANSITION.search(NEGATED.sub(' ', query)) or not MASK_WORDS.search(query):
                errors.append(f"Main mask {a.get('asset_order')} query must describe a full-frame transition "
                              f'matte or wipe without text or logos: {query!r}')
        else:
            errors.append(f"Main may hold only scene sequences, hand-off masks and one music item; got {a.get('type')}")
    if sum(a.get('type') == 'audio' for a in main['assets']) != 1:
        errors.append('Plan exactly one music item, in the main sequence')
    sequence_orders = [a['asset_order'] for a in main['assets'] if a.get('type') == 'sequence']
    main_masks = [a for a in main['assets'] if a.get('asset_class') == 'mask']
    mask_targets = sorted(a.get(stage.MATTE_TARGET) for a in main_masks
                          if isinstance(a.get(stage.MATTE_TARGET), int) and not isinstance(a.get(stage.MATTE_TARGET), bool))
    if len(main_masks) != len(sequence_orders) - 1 or mask_targets != sorted(sequence_orders[1:]):
        errors.append(f'Plan exactly one hand-off mask per cut: matte_target must be the asset_order of each '
                      f'scene after the first (scenes {sequence_orders}, mask targets {mask_targets})')
    mode = plan['film_style']['finale_background']
    last_plate_query = None
    if len(refs) == len(scene_ids) and len(refs) >= 2:
        last = next(s for s in seqs if s['sequence_id'] == refs[-2])
        last_plate_query = next((a.get('query') for a in last.get('assets') or []
                                 if a.get('composition_role') == 'background'), None)
    for s in seqs:
        if s['scene_role'] == 'main':
            continue
        sid, assets = s['sequence_id'], s['assets']
        errors += [f'{sid}: {e}' for e in stage.validate_acquisition(sub_plan(plan, s), request, 'composite')]
        kinds = lambda **kw: [a for a in assets if all(a.get(k) == v for k, v in kw.items())]
        backgrounds = kinds(composition_role='background', asset_class='semantic')
        texts = kinds(type='text')
        effects = kinds(asset_class='effect')
        foregrounds = kinds(composition_role='foreground')
        if len(backgrounds) != 1:
            errors.append(f'{sid}: plan exactly one full-frame background plate; got {len(backgrounds)}')
        if len(effects) > 1:
            errors.append(f'{sid}: at most one decorative effect; got {len(effects)}')
        if any(a.get('effect_role') != 'atmosphere' for a in effects):
            errors.append(f'{sid}: decorative effects use effect_role atmosphere')
        for a in effects:
            q = a.get('query') or ''
            if not DECORATION_ALLOWED.search(q) or DECORATION_FORBIDDEN.search(q):
                errors.append(f"{sid}: effect {a['asset_order']} query must name an allowed decoration family "
                              f'and none of the excluded kinds (see Decoration scope): {q!r}')
        if kinds(asset_class='mask') or kinds(type='audio') or kinds(type='sequence'):
            errors.append(f'{sid}: scenes hold no masks, music or nested sequences')
        if s['scene_role'] == 'content':
            if len(texts) != 1:
                errors.append(f'{sid}: a content scene has exactly one title text; got {len(texts)}')
            if foregrounds:
                errors.append(f'{sid}: a content scene is one plate with a title and decoration; no foregrounds')
        else:
            bg = backgrounds[0] if backgrounds else {}
            if mode == 'continue_last' and (bg.get('type') != 'video' or bg.get('query') != last_plate_query):
                errors.append(f'{sid}: a continue_last finale background is type video with the query copied '
                              f'exactly from the last content scene plate: {last_plate_query!r}')
            if mode == 'brand_backdrop' and (bg.get('type') != 'image' or not bg.get('prompt')):
                errors.append(f'{sid}: a brand_backdrop finale background is a generated image (type image, prompt)')
            generated = [a for a in foregrounds if a.get('type') == 'image' and a.get('prompt')]
            if len(foregrounds) != 1 or len(generated) != 1:
                errors.append(f'{sid}: the finale has exactly one generated image foreground, the logo; '
                              f'got {len(foregrounds)}')
            if not 1 <= len(texts) <= 2:
                errors.append(f'{sid}: the finale has the brand text and an optional tagline; got {len(texts)}')
    return errors


# ------------------------------------------------------------- arrangement --

def ref_key(ref):
    return (ref.get('sequence_id'), ref.get('asset_order')) if isinstance(ref, dict) else None


def validate_arrangement(value, plan):
    keys = {'film_target', 'content_order', 'replace', 'add', 'drop', 'scene_summaries', 'reason'}
    if not isinstance(value, dict) or set(value) != keys:
        return [f'Expected exactly the keys {sorted(keys)}']
    errors = []
    scenes = scenes_of(plan)
    content = [s['sequence_id'] for s in scenes if s['scene_role'] == 'content']
    finale_ids = {s['sequence_id'] for s in scenes if s['scene_role'] == 'finale'}
    items = {(s['sequence_id'], a['asset_order']): a for s in scenes for a in s['assets']}
    if not isinstance(value['film_target'], str) or len(value['film_target'].split()) < 40:
        errors.append('film_target must be a detailed caption of the complete film')
    if not isinstance(value['content_order'], list) or sorted(value['content_order']) != sorted(content):
        errors.append(f'content_order must be a permutation of {content}')
    for name in ('replace', 'add', 'drop'):
        if not isinstance(value[name], list):
            errors.append(f'{name} must be a list')
    if errors:
        return errors
    for op in value['replace']:
        target, source = items.get(ref_key(op.get('target'))), items.get(ref_key(op.get('source')))
        if target is None or source is None or target is source:
            errors.append(f'replace refers to unknown or identical items: {op}')
        elif target.get('composition_role') != source.get('composition_role') or \
                target.get('composition_role') not in ('background', 'effect'):
            errors.append(f'replace must swap two backgrounds or two effects: {op}')
        elif op['target'].get('sequence_id') in finale_ids and target.get('composition_role') == 'background':
            errors.append(f'the finale background is fixed by film_style.finale_background; do not replace it: {op}')
        elif (op['source'].get('sequence_id') in finale_ids
              and source.get('composition_role') == 'background'
              and plan.get('film_style', {}).get('finale_background') == 'continue_last'):
            errors.append('replace source is a deferred continue_last finale background, not a prepared '
                          f'material; choose an already-prepared content-scene source instead: {op}')
    for op in value['add']:
        source = items.get(ref_key(op.get('source')))
        if op.get('sequence_id') not in {s['sequence_id'] for s in scenes} or source is None \
                or source.get('composition_role') != 'effect':
            errors.append(f'add copies a decorative effect into a scene: {op}')
    for ref in value['drop']:
        item = items.get(ref_key(ref))
        if item is None or item.get('composition_role') != 'effect':
            errors.append(f'drop removes only decorative effects: {ref}')
    summaries = value['scene_summaries']
    if not isinstance(summaries, list) or sorted(s.get('sequence_id', '') for s in summaries if isinstance(s, dict)) \
            != sorted(s['sequence_id'] for s in scenes) \
            or any(not str(s.get('summary', '')).strip() for s in summaries):
        errors.append('Give one nonempty summary per scene sequence')
    return errors


def apply_arrangement(plan, arrangement, prepared_by_item):
    """Reorder content scenes, reuse/add/drop materials; prepared media follows its item."""
    by_id = {s['sequence_id']: s for s in plan['sequences']}
    main = main_of(plan)
    scene_items = [a for a in main['assets'] if a['type'] == 'sequence']
    finale = next(a for a in scene_items if by_id[a['source_sequence_id']]['scene_role'] == 'finale')
    order = arrangement['content_order'] + [finale['source_sequence_id']]
    ref_item = {a['source_sequence_id']: a for a in scene_items}
    main['assets'] = [ref_item[sid] for sid in order] + [a for a in main['assets'] if a['type'] != 'sequence']
    for i, item in enumerate(main['assets'], 1):
        item['asset_order'] = i
    # Scenes may have been reordered: bind the k-th hand-off mask to the (k+1)-th scene placed.
    placed = [a for a in main['assets'] if a['type'] == 'sequence']
    masks = [a for a in main['assets'] if a.get('asset_class') == 'mask']
    for k, mask in enumerate(masks):
        mask[stage.MATTE_TARGET] = placed[k + 1]['asset_order']
    lookup = lambda ref: next(a for a in by_id[ref['sequence_id']]['assets'] if a['asset_order'] == ref['asset_order'])
    sources = {id(op): lookup(op['source']) for op in arrangement['replace'] + arrangement['add']}
    for op in arrangement['replace']:
        target, source = lookup(op['target']), sources[id(op)]
        if (target.get('_fulfillment') or {}).get('mode') == 'c2v':
            # 11-03: the query asked for this decoration (comp_23 stardust); C2V fulfils it and the
            # arrangement's reuse must not swap it back for a retrieved clip. Recorded on the item.
            target.setdefault('_c2v_kept_over_reuse', []).append(dict(op['source']))
            continue
        for key in ('type', 'query', 'prompt', 'source_asset_id', 'effect_role', 'asset_class'):
            target[key] = source[key]
        target['_fulfillment'] = copy.deepcopy(source.get('_fulfillment'))
        target['_reused_from'] = dict(op['source'])
        prepared_by_item[id(target)] = copy.deepcopy(prepared_by_item[id(source)])
    for op in arrangement['add']:
        source, scene = sources[id(op)], by_id[op['sequence_id']]
        copy_item = copy.deepcopy(source)
        copy_item['_reused_from'] = dict(op['source'])
        scene['assets'].append(copy_item)
        prepared_by_item[id(copy_item)] = copy.deepcopy(prepared_by_item[id(source)])
    dropped = {ref_key(r) for r in arrangement['drop']}
    c2v_items = {(s['sequence_id'], a['asset_order']) for s in plan['sequences'] for a in s['assets']
                 if (a.get('_fulfillment') or {}).get('mode') == 'c2v'}
    dropped -= c2v_items
    rank = {'background': 0, 'effect': 1, 'foreground': 2, 'text': 3}
    for scene in plan['sequences']:
        if scene['scene_role'] == 'main':
            continue
        kept = [a for a in scene['assets'] if (scene['sequence_id'], a['asset_order']) not in dropped]
        # Insertion order is layer order: plate, then decoration, then subjects and text above it,
        # so decoration can never cover the brand (stable within each role).
        scene['assets'] = sorted(kept, key=lambda a: rank.get(a.get('composition_role'), 3))
        for i, item in enumerate(scene['assets'], 1):
            item['asset_order'] = i


# -------------------------------------------------------------- transitions --

def resolve_required_masks(transitions, fallbacks):
    """Keep the planned matte; missing material must not become a dissolve."""
    if fallbacks:
        raise ValueError(f'Dynamic mask required; transition material unavailable: {fallbacks}')
    return copy.deepcopy(transitions)


def media_seconds(path):
    return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                                          '-of', 'default=nw=1:nk=1', str(path)], timeout=90))


def retime_matte(source, seconds, directory, *, reveal_start=None, reveal_end=None):
    """Retain every source frame and uniformly accelerate the complete matte."""
    from fractions import Fraction
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    source_end=reveal_end if reveal_end is not None else media_seconds(source)
    speed=max(1.0,source_end/seconds)
    target=directory/(Path(source).stem+f'.full_uniform_{speed:.8f}x.mov')
    if not target.exists():
        fps=Fraction(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','stream=avg_frame_rate','-of','csv=p=0',str(source)],text=True).strip())
        rate=fps*Fraction(str(speed));tmp=target.with_suffix('.partial.mov')
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-threads','2','-i',str(source),
            '-map','0:v:0','-map_metadata','-1','-write_tmcd','0','-an',
            '-vf',f'setpts=(PTS-STARTPTS)/{speed:.12f}','-r',f'{rate.numerator}/{rate.denominator}',
            '-vsync','0','-enc_time_base','1/90000','-c:v','qtrle','-pix_fmt','argb','-threads','2',str(tmp)],check=True,timeout=900)
        tmp.replace(target)
    return target



MAX_PLATE_SLOWDOWN = 1.35


def stretch_plate(prepared_item, seconds, directory):
    """Slow a plate a little shorter than its scene so it fills the scene (stock clips are often 3-4 s)."""
    have = prepared_item.get('duration_seconds') or media_seconds(prepared_item['path'])
    if have >= seconds - .01:
        return prepared_item
    if seconds / have > MAX_PLATE_SLOWDOWN:
        raise ValueError(f'plate is {have:.2f}s, too short for a {seconds:.2f}s scene; re-review this plate')
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (Path(prepared_item['path']).stem + f'.stretched{seconds:g}.mp4')
    if not target.exists():
        factor = (seconds + .05) / have
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(prepared_item['path']), '-an', '-vf',
                        f'setpts={factor:.6f}*PTS', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p',
                        str(target)], check=True, timeout=900)
    return dict(prepared_item, path=str(target), duration_seconds=media_seconds(target),
                stretched_from_seconds=have)


def acquire_transition_items(plan, items, request, out, db, context, width, height):
    """Retrieve, review and prepare each matte/flash; return prepared media and failures.
    The mask-only caller rejects failures rather than substituting another transition.
    Complete-source moving reveals are verified by finish_handoff_mask.
    """
    from prproducer.creative_visual_selection import select_visual_assets
    from prproducer.creative_server_orchestrator import prepare_assets
    prepared, fallbacks = {}, {}
    main = main_of(plan)
    planner = stage.planner_module()
    note = ('This clip is a scene-to-scene transition. A matte must be full-frame black and white footage '
            'whose shape grows to fill the frame and ends fully open, with a clear, characterful shape; a flash '
            'must be a short bright light leak or lens flare on black, no text or shapes.')
    for item in [i for i in items if i['type'] == 'video']:
        cut = item['_cut']
        work = out / 'transition_assets' / f'cut{cut}'
        (work / 'assets').mkdir(parents=True, exist_ok=True)
        item['asset_order'] = 1
        shell = {'case_id': plan['case_id'], 'final_sequence_id': main['sequence_id'],
                 'sequences': [{'sequence_id': main['sequence_id'], 'sequence_name': f'Transition {cut}',
                                'assets': [item]}]}
        try:
            if not item.get('_fulfillment'):
                planner.fulfill(shell, db=str(db), do_generate=False, gen_dir=str(work / 'assets'),
                                **({'top_k': 8} if item['asset_class'] == 'mask' else {}))
            select_visual_assets(shell, work / 'assets', db, do_generate=False, acquisition_only=True,
                                 resume=(work / 'asset_selection.json').exists(),
                                 context={**context, 'transition_note': note,
                                          **({'mask_timing_policy': True} if item['asset_class'] == 'mask' else {})})
            if not (item.get('_fulfillment') or {}).get('result'):
                fallbacks[cut] = 'no reviewed candidate'
                continue
            step = {'sequence_id': main['sequence_id'], 'asset_order': 1, 'source': item}
            (work / 'prep').mkdir(exist_ok=True)
            result, _ = prepare_assets([step], work / 'prep', work / 'assets', resume=True,
                                       output_size=(width, height))
            value = result[0]
            value['duration_seconds'] = media_seconds(value['path'])
            if item['asset_class'] == 'mask':
                history = json.loads((work / 'asset_selection.json').read_text())
                report = next(e['decision']['mask_timing'] for e in reversed(history)
                              if e['decision'].get('mask_timing'))
                save(work / 'mask_timing.json', report)
                value = finish_handoff_mask(item, value, work, report)
            prepared[id(item)] = value
        except Exception as exc:  # record failure; the caller enforces the transition policy
            fallbacks[cut] = f'{type(exc).__name__}: {exc}'[:500]
            if item.get('asset_class') == 'mask':
                path = work / 'mask_timing.json'
                report = json.loads(path.read_text()) if path.exists() else {}
                history_path = work / 'asset_selection.json'
                if not report and history_path.exists():
                    report = next((e['decision']['mask_timing'] for e in reversed(
                        json.loads(history_path.read_text())) if e['decision'].get('mask_timing')), {})
                save(path, {**report, 'H': MASK_OVERLAP_SECONDS, 'R4_pass': False,
                            'fallback': fallbacks[cut]})
    return prepared, fallbacks


def finish_handoff_mask(item, value, work, report, overlap=None):
    """Prepare a complete-source uniformly accelerated matte and verify every frame."""
    from prproducer.creative_full_mask import prepare
    return prepare(item,value,work,report,overlap=overlap or MASK_OVERLAP_SECONDS)



# ------------------------------------------------------------------ timing --

def cut_overlap(cut, prepared_item=None):
    asset = MECHANISMS[cut['mechanism']]['asset']
    if asset == 'mask':
        return MASK_OVERLAP_SECONDS
    if asset == 'flash':
        return FLASH_SECONDS[0]
    return HANDOFF_SECONDS


def film_timing(scene_ids, overlaps=None, explicit_seconds=None, scene_seconds=None):
    """Scene lengths come from the plan (scene_seconds, one per scene, written by AssetCollector).

    Without them the film falls back to equal scenes (TARGET_FILM_SECONDS, or the requested
    duration). This function only checks legality: positive scene lengths, every overlap shorter
    than the scenes it joins, and a film no longer than MAX_FILM_SECONDS.
    """
    n = len(scene_ids)
    overlaps = list(overlaps) if overlaps is not None else [HANDOFF_SECONDS] * (n - 1)
    if scene_seconds is not None:
        if len(scene_seconds) != n:
            raise ValueError(f'Plan gives {len(scene_seconds)} scene durations for {n} scenes')
        lengths = [round(float(x), 3) for x in scene_seconds]
    elif explicit_seconds is None:
        lengths = [round((TARGET_FILM_SECONDS + sum(overlaps)) / n, 3)] * n
    else:
        if not 0 < explicit_seconds <= MAX_FILM_SECONDS:
            raise ValueError(f'Requested duration {explicit_seconds}s exceeds {MAX_FILM_SECONDS}s')
        lengths = [round((explicit_seconds + sum(overlaps)) / n, 3)] * n
    for value in lengths:
        if not value > 0:
            raise ValueError(f'Scene length {value}s is not positive')
    for index, overlap in enumerate(overlaps):
        if overlap >= min(lengths[index], lengths[index + 1]):
            raise ValueError(f'Overlap {overlap}s at cut {index + 1} is not shorter than its scenes')
    scenes, start = [], 0.0
    for index, sid in enumerate(scene_ids):
        length = lengths[index]
        scenes.append({'sequence_id': sid, 'duration_seconds': length,
                       'main_start_seconds': round(start, 3), 'main_end_seconds': round(start + length, 3),
                       'entrance_seconds': overlaps[index - 1] if index else HANDOFF_SECONDS,
                       'exit_seconds': overlaps[index] if index < n - 1 else 0.0})
        if index < n - 1:
            start += length - overlaps[index]
    total = round(scenes[-1]['main_end_seconds'], 3)
    if total > MAX_FILM_SECONDS + 1e-6:
        raise ValueError(f'Film of {total}s exceeds {MAX_FILM_SECONDS}s')
    return {'film_seconds': total, 'handoff_seconds': HANDOFF_SECONDS, 'overlaps': overlaps, 'scenes': scenes}


def scene_durations(scene, timing):
    """{asset_order: {min, max}} insertion lengths for one scene: legality bounds only.

    How long a title or logo stays is decided by EditPlanner's guidance and predicted by PREditor.
    The bounds only reject clearly unusable values: nothing shorter than MIN_TEXT_SECONDS, nothing
    outside the scene's hand-off-free window, and a background must span the whole scene.
    """
    length = timing['duration_seconds']
    window = round(length - timing['entrance_seconds'] - timing['exit_seconds'] - 0.2, 3)
    bounds = {}
    for item in scene['assets']:
        if item.get('composition_role') == 'background':
            bounds[item['asset_order']] = {'min': length, 'max': length}
        elif item['type'] == 'text' or item.get('composition_role') == 'foreground':
            if MIN_TEXT_SECONDS > window:
                raise ValueError(f"{scene['sequence_id']} item {item['asset_order']}: the scene leaves only "
                                 f'{window}s between its hand-offs')
            bounds[item['asset_order']] = {'min': MIN_TEXT_SECONDS, 'max': window}
        else:
            bounds[item['asset_order']] = {'min': 1.0, 'max': length}
    return bounds


def dark_fraction(path):
    """Share of frames that are near-black (mean luma < 12/255): rejects blank or strobing plates."""
    import numpy as np
    still = Path(path).suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp')  # fps= drops a still's only frame
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-vf',
                          ('' if still else 'fps=6,') + 'scale=64:36,format=gray',
                          '-f', 'rawvideo', '-'], capture_output=True, timeout=300).stdout
    luma = np.frombuffer(raw, np.uint8).reshape(-1, 36 * 64).mean(1)
    return float((luma < 12).mean()) if len(luma) else 1.0


# ---------------------------------------------------------------- hand-offs --

def scene_handoffs(transitions, index, n_scenes):
    """Entrance/exit recipe specs for scene `index` (1-based) under each cut's mechanism."""
    cuts = {c['after_scene']: c for c in transitions['cuts']}

    def names(cut, side):
        mech = MECHANISMS[cut['mechanism']]
        direction = cut.get('push_direction')
        return [n.format(dir=direction, opposite=RECIPES['push_opposite'].get(direction)) for n in mech[side]]
    if index == 1:
        opening = transitions['opening_entrance']
        entrance = [] if opening == 'none' else [opening]
    else:
        entrance = names(cuts[index - 1], 'entrance')
    exit_ = names(cuts[index], 'exit') if index < n_scenes else []
    spec = lambda kind, name: {'recipe': name, **RECIPES[kind][name]}
    return {'entrance': [spec('entrance', n) for n in entrance], 'exit': [spec('exit', n) for n in exit_]}


EXTERNAL = re.compile(r'(?<!-)\b(?:previous|next|following|preceding|other|first|second|third)\s+scene\b|'
                      r'\bmain sequence\b', re.I)  # (?<!-): "four-second scene" is a duration


def scene_title_region(scenes, scene, style):
    return style['title_region']


def scene_validator(scene, handoffs, style, plate_order, zones=None, title_contrast=None):
    """Plate carries the hand-offs; text carries the film typography and region; decoration stays
    quiet and below; the finale keeps an early, held brand group; wording stays local."""
    planner_external = stage.planner_module().EXTERNAL_SEQUENCE_REFERENCE
    title = font_sentence(style['title_style'], style['title_color'])
    brand = font_sentence(style['brand_style'], style['brand_color'])
    texts = [a for a in scene['assets'] if a['type'] == 'text']
    foregrounds = [a for a in scene['assets'] if a.get('composition_role') == 'foreground']

    def validate(rows):
        errors = []
        by_order = {r['asset_order']: r for r in rows}
        plate = by_order.get(plate_order)
        for kind in ('entrance', 'exit'):
            for spec in handoffs[kind]:
                if plate and not re.search(spec['check'], plate[spec['field']], re.I):
                    errors.append(f"Asset {plate_order} (full-frame plate): its {spec['field']} must contain the "
                                  f"{kind} '{spec['recipe']}' sentence: {spec['sentence']}")
        for r in rows:
            for field in stage.FIELDS:
                if planner_external.search(r[field]) or EXTERNAL.search(r[field]):
                    errors.append(f"Asset {r['asset_order']} {field} refers outside this scene")
        for item in scene['assets']:
            if item.get('composition_role') != 'effect':
                continue
            row = by_order[item['asset_order']]
            label = f"Asset {item['asset_order']} (decoration)"
            if not DECORATION_BELOW.search(row['clip_relations']):
                errors.append(f'{label}: clip_relations must place it below the titles/logo/subject/text')
            if not DECORATION_REDUCED.search(row['effect_behavior']):
                errors.append(f'{label}: effect_behavior must hold a reduced, partially transparent opacity')
            if not all(p.search(row['effect_behavior']) for p in DECORATION_FADES):
                errors.append(f'{label}: effect_behavior must fade in and fade out')
        if scene['scene_role'] == 'content':
            phrase = TITLE_REGIONS[style['title_region']]
            for t in texts:
                row = by_order[t['asset_order']]
                from prproducer.creative_title_contrast import typography_error
                problem = typography_error(row['function'], style['title_style'])
                if problem:
                    errors.append(f"Asset {t['asset_order']} (title): {problem}")
                if title_contrast and title_contrast.get('mixed_luminance') and not re.search(
                        r'\b(shadow|outline|stroke)\b', row['effect_behavior'], re.I):
                    errors.append(f"Asset {t['asset_order']} (title): mixed bright/dark background requires a subtle contrasting shadow or outline")
                layout = row['spatial_layout']
                if not all(re.search(w, layout, re.I) for w in REGION_WORDS[style['title_region']]):
                    errors.append(f"Asset {t['asset_order']} (title): spatial_layout must place it {phrase}")
                if not EXTENT_WORDS.search(layout) or CAPTION_EXTENT.search(layout):
                    errors.append(f"Asset {t['asset_order']} (title): spatial_layout must state the title's "
                                  'extent as a headline (horizontal and vertical extent words), not caption text')
        else:
            from prproducer.creative_scene_locality import validate_finale_timing
            errors.extend(validate_finale_timing(scene['assets'], rows))
            # The tagline keeps the title typography but takes the brand colour: the end card is a designed
            # backdrop, and the nominal title colour can match it (cream lettering on a cream end card).
            tagline = font_sentence(style['title_style'], style['brand_color'])
            wanted = ([(texts[0], 'brand', brand)] + [(t, 'tagline', tagline) for t in texts[1:]]) if texts else []
            for t, zone, sentence in wanted:
                row = by_order[t['asset_order']]
                if not row['function'].rstrip().endswith(sentence):
                    errors.append(f"Asset {t['asset_order']} (finale {zone}): function must end with exactly: {sentence}")
            # The group is stacked: every element below the first states where it sits relative to the
            # element above it. A position relative to the canvas alone ("slightly above centre",
            # "centred") lets the logo, the name and the tagline land on top of one another.
            stack = foregrounds[:1] + texts
            for upper, lower in zip(stack, stack[1:]):
                layout = by_order[lower['asset_order']]['spatial_layout']
                if not FINALE_BELOW.search(layout):
                    errors.append(f"Asset {lower['asset_order']} (finale): spatial_layout must place it below "
                                  f"asset {upper['asset_order']} (say what it sits below and that a clear gap "
                                  'separates them), not only relative to the canvas')
            for item in foregrounds[:1] + texts:
                layout = by_order[item['asset_order']]['spatial_layout']
                if not EXTENT_WORDS.search(layout):
                    errors.append(f"Asset {item['asset_order']} (finale): spatial_layout must give its position and "
                                  'its extent in the training wording (narrow/moderate/broad horizontal, '
                                  'short/moderate/tall vertical)')
        return errors
    return validate


# ------------------------------------------------------------ main sequence --

SPAN = re.compile(r'starts at\s+(-?\d+(?:\.\d+)?)\s*s(?:econds)?\s+and ends at\s+(-?\d+(?:\.\d+)?)\s*s', re.I)


def main_plan_payload(plan, scene_seconds, summaries, items, prepared_by_item, film_target, original_request):
    """Facts EditPlanner needs to place the main-sequence inputs: scene lengths, native mask timing, music."""
    main = main_of(plan)
    summary = {sid: re.sub(r'^(?:the|a|an)\s+', '', s.strip().rstrip('.'), flags=re.I) for sid, s in summaries.items()}
    scenes = [a for a in main['assets'] if a['type'] == 'sequence']
    music = [a for a in main['assets'] if a['type'] == 'audio']
    if any(i.get('asset_class') != 'mask' for i in items):
        raise ValueError('Main-sequence transitions are hand-off masks only')
    main['assets'] = scenes + items + music
    for order, item in enumerate(main['assets'], 1):
        item['asset_order'] = order
    rows = []
    for index, item in enumerate(scenes, 1):
        sid = item['source_sequence_id']
        rows.append({'asset_order': item['asset_order'], 'kind': 'scene', 'scene_index': index,
                     'summary': summary[sid], 'duration_seconds': scene_seconds[sid]})
    for item in items:
        value = prepared_by_item[id(item)]
        speed = float(value.get('retime_speed_factor') or 1.0)
        decision = ((item.get('_fulfillment') or {}).get('result') or {}).get('compositing_decision') or {}
        incoming = scenes[item['_cut']]
        rows.append({'asset_order': item['asset_order'], 'kind': 'hand-off mask',
                     'reveals_scene_index': item['_cut'] + 1, 'reveals_asset_order': incoming['asset_order'],
                     'caption': (value.get('caption') or '')[:300],
                     'native_duration_seconds': round(float(value.get('retimed_from_seconds') or value['duration_seconds']), 3),
                     'native_reveal_complete_seconds': round(float(value['reveal_end_rel']) * speed, 3),
                     'matte_channel': 'luma' if decision.get('matte_channel') == 'luma' else 'alpha',
                     'matte_inverted': bool(decision.get('matte_reverse'))})
    for item in music:
        value = prepared_by_item.get(id(item)) or {}
        rows.append({'asset_order': item['asset_order'], 'kind': 'music',
                     'duration_seconds': round(float(value.get('duration_seconds') or MAX_FILM_SECONDS), 3)})
    return {'original_request': original_request, 'film_target': film_target,
            'max_film_seconds': MAX_FILM_SECONDS, 'min_handoff_seconds': MIN_HANDOFF_SECONDS, 'assets': rows}


def mask_retime(row, overlap):
    """Uniform speed-up that makes a mask finish its reveal within the hand-off (never slowed down)."""
    speed = max(1.0, row['native_reveal_complete_seconds'] / overlap)
    return speed, row['native_duration_seconds'] / speed, row['native_reveal_complete_seconds'] / speed


def validate_main_rows(value, payload, main):
    """Legality of EditPlanner's main-sequence plan; the placement itself is the planner's choice."""
    if not isinstance(value, dict) or not isinstance(value.get('assets'), list) \
            or not isinstance(value.get('sequence_target'), str) or not value['sequence_target'].strip():
        return ['Return {"sequence_target": string, "assets": [one row per asset]}']
    facts = {r['asset_order']: r for r in payload['assets']}
    rows = {r.get('asset_order'): r for r in value['assets'] if isinstance(r, dict)}
    if sorted(rows) != sorted(facts):
        return [f'Give exactly one row per asset_order {sorted(facts)}']
    errors, span = [], {}
    for order, row in rows.items():
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in stage.FIELDS):
            errors.append(f'Asset {order}: every field must be a non-empty string')
            continue
        m = SPAN.search(row['temporal_placement'])
        if not m:
            errors.append(f'Asset {order}: temporal_placement must state "It starts at X s and ends at Y s on the sequence timeline."')
            continue
        span[order] = (float(m.group(1)), float(m.group(2)))
        if not 0 <= span[order][0] < span[order][1]:
            errors.append(f'Asset {order}: start must be >= 0 and before its end')
    if errors:
        return errors
    scenes = sorted((r for r in payload['assets'] if r['kind'] == 'scene'), key=lambda r: r['scene_index'])
    for r in scenes:
        start, end = span[r['asset_order']]
        if abs((end - start) - r['duration_seconds']) > 0.05:
            errors.append(f"Scene asset {r['asset_order']} lasts {r['duration_seconds']} s; its clip must be that long")
    if scenes and abs(span[scenes[0]['asset_order']][0]) > 0.05:
        errors.append('The first scene starts at 0 s')
    for a, b in zip(scenes, scenes[1:]):
        (s0, e0), (s1, _) = span[a['asset_order']], span[b['asset_order']]
        if not s0 < s1 <= e0:
            errors.append(f"Scene asset {b['asset_order']} must start during scene asset {a['asset_order']} "
                          'so the two overlap (no gap, no reordering)')
    for r in payload['assets']:
        if r['kind'] != 'hand-off mask':
            continue
        start, end = span[r['asset_order']]
        s_in = span[r['reveals_asset_order']][0]
        outgoing = next(x for x in scenes if x['scene_index'] == r['reveals_scene_index'] - 1)
        overlap = span[outgoing['asset_order']][1] - s_in
        if abs(start - s_in) > 0.05:
            errors.append(f"Mask {r['asset_order']} starts together with the scene it reveals (asset {r['reveals_asset_order']})")
        if overlap < payload['min_handoff_seconds'] - 1e-6:
            errors.append(f"The hand-off before scene asset {r['reveals_asset_order']} overlaps only {overlap:.2f} s; "
                          f"a mask reveal needs at least {payload['min_handoff_seconds']} s")
            continue
        _, length, reveal = mask_retime(r, overlap)
        if end - start > length + 0.05:
            errors.append(f"Mask {r['asset_order']}: with a {overlap:.2f} s hand-off it plays {length:.2f} s at most")
        if end - start < reveal - 0.05:
            errors.append(f"Mask {r['asset_order']}: it must last until its reveal completes ({reveal:.2f} s after it starts)")
    film_end = max(e for _, e in span.values())
    if film_end > payload['max_film_seconds'] + 1e-6:
        errors.append(f"The film must end by {payload['max_film_seconds']} s")
    for r in payload['assets']:
        if r['kind'] == 'music':
            start, end = span[r['asset_order']]
            if abs(start) > 0.05 or end > r['duration_seconds'] + 0.05:
                errors.append(f"Music asset {r['asset_order']} starts at 0 s and cannot exceed its {r['duration_seconds']} s source")
    errors += stage.validate_matte_stacking(main['assets'], [{k: rows[a['asset_order']][k] for k in ('asset_order', *stage.FIELDS)}
                                                               for a in main['assets']])
    return errors


def apply_main_rows(main, value):
    rows = {r['asset_order']: r for r in value['assets']}
    for item in main['assets']:
        row = rows[item['asset_order']]
        item.update({k: row[k].strip() for k in stage.FIELDS})
        start, end = (float(x) for x in SPAN.search(row['temporal_placement']).groups())
        if item['type'] != 'audio':
            item['_fixed_timing'] = {'start_seconds': start, 'end_seconds': end,
                                     'source_in_seconds': 0.0, 'source_out_seconds': round(end - start, 3)}
    main['sequence_target'] = value['sequence_target'].strip()
    main['target_duration_seconds'] = max(float(SPAN.search(r['temporal_placement']).group(2)) for r in rows.values())


def plan_main_sequence(plan, scene_seconds, summaries, items, prepared_by_item, film_target, user_query, out):
    """EditPlanner places the scenes, hand-off masks and music on the main timeline.

    Returns the planner's rows and, per cut, the overlap it chose (used to time the scenes and masks).
    """
    main = main_of(plan)
    payload = main_plan_payload(plan, scene_seconds, summaries, items, prepared_by_item, film_target, user_query)
    value = stage.structured_call(module()['main'], payload, Path(out) / 'stage3_main_calls',
                                  lambda v: validate_main_rows(v, payload, main))
    rows = {r['asset_order']: r for r in value['assets']}
    span = lambda order: tuple(float(x) for x in SPAN.search(rows[order]['temporal_placement']).groups())
    scenes = [a for a in main['assets'] if a['type'] == 'sequence']
    overlaps = [round(span(a['asset_order'])[1] - span(b['asset_order'])[0], 3) for a, b in zip(scenes, scenes[1:])]
    save(Path(out) / 'main_plan.json', {'payload': payload, 'plan': value, 'overlaps': overlaps})
    return value, overlaps


# A rejected stock plate is re-queried, never generated (user, 10-27: relax the scene wording and widen the
# pool). Each rewrite keeps who/what and the setting type but may drop time of day, lighting colour and
# camera details; its pool (local top 8 + 12 per stock provider) is reviewed in batches of 8 so every
# candidate keeps full frame coverage under the reviewer's 50-image cap.
PLATE_REWRITES = 2
PLATE_BATCH = 8
PLATE_POOL_LOCAL, PLATE_POOL_STOCK = 8, 12
# Per plate: local results plus up to PLATE_POOL_STOCK from each of the three
# video providers, reviewed in batches. The rewrite limit is enforced per plate.
PLATE_REQUERY_ATTEMPTS = PLATE_REWRITES * (
    (PLATE_POOL_LOCAL + 3 * PLATE_POOL_STOCK + PLATE_BATCH - 1) // PLATE_BATCH)
REQUERY_SYSTEM = '''You are AssetCollector. The visual reviewer rejected the retrieved stock videos for one
full-frame scene plate. Rewrite ONLY that plate's retrieval query so ordinary stock footage can satisfy it.
Keep who or what the scene shows and the kind of setting. You may drop the time of day, lighting colours,
weather, camera moves, framing and any other specific detail the rejection names: the film look comes
from the rest of the film, so the plate only needs the right subject in the right kind of place. Each
rewrite must be broader than the previous queries (previous_queries). Use plain stock-search words,
about 4-10 English words, no style adjectives. Return ONLY {"query": string}.'''


RELAXED_REVIEW_NOTE = (
    'This plate was re-queried after earlier rejections. Judge it only on whether it shows the scene\'s '
    'subject (who or what) in the right kind of setting, as clean usable footage. Time of day, lighting '
    'colour, weather, camera move and framing may differ from film_style.look; do not reject for those.')


def plate_pool(query, db):
    R = stage.planner_module().R
    local = R.search_local(str(db), query, aclass='semantic', media_type='video', top_k=PLATE_POOL_LOCAL)
    try:
        stock = R.search_stock(query, media='video', per_page=PLATE_POOL_STOCK)
    except Exception as exc:   # a provider outage must not end the case
        print(f'  ! stock search failed: {type(exc).__name__}: {exc}', flush=True)
        stock = []
    return [('local', c) for c in local] + [('stock', c) for c in stock]


def rejected_plate_sequence(out, asset_order):
    """The saved review identifies the scene even when asset_order repeats."""
    history = json.loads((Path(out) / 'asset_selection.json').read_text())
    if not history:
        raise ValueError('Rejected plate has no saved review history')
    entry = history[-1]
    if (entry.get('asset_order') != asset_order or entry.get('type') != 'video'
            or entry.get('decision', {}).get('selected_index') is not None
            or not isinstance(entry.get('sequence'), str)):
        raise ValueError('Last visual review does not identify this rejected video plate')
    return entry['sequence']


def requery_plate(plan, asset_order, reason, request, out, db, attempt, *, sequence_id=None):
    """Re-query the actual rejected scene, including a stale fulfilled selection."""
    matches = [(a, s) for s in plan['sequences'] for a in s['assets']
               if a['asset_order'] == asset_order and a.get('composition_role') == 'background'
               and a['type'] == 'video'
               and (s['sequence_id'] == sequence_id if sequence_id is not None
                    else not (a.get('_fulfillment') or {}).get('result'))]
    if len(matches) != 1:
        raise ValueError(f'Rejected plate must identify one scene/item: scene={sequence_id!r}, '
                         f'asset_order={asset_order}, matches={len(matches)}')
    item, scene = matches[0]
    history = item.setdefault('_requeries', [])
    pool = item.get('_requery_pool') or []
    if not pool:
        if sum(1 for h in history if h.get('rewrite')) >= PLATE_REWRITES:
            raise ValueError(f'Plate {scene["sequence_id"]} rejected after {PLATE_REWRITES} rewrites: {reason}')
        previous = list(dict.fromkeys([item['query']] + [h['query'] for h in history if h.get('query')]))
        payload = {'original_request': request.get('user_query'), 'film_style': plan.get('film_style'),
                   'scene': scene.get('sequence_name'), 'previous_queries': previous, 'rejection_reason': reason}
        value = stage.structured_call(REQUERY_SYSTEM, payload,
                                      out / f'plate_requery_{scene["sequence_id"]}_{attempt}',
                                      lambda v: [] if isinstance(v, dict) and set(v) == {'query'}
                                      and isinstance(v['query'], str) and 3 <= len(v['query'].split()) <= 14
                                      else ['Return {"query": string} of 3-14 words'])
        item['query'] = value['query']
        pool = plate_pool(value['query'], db)
        history.append({'rewrite': True, 'query': value['query'], 'reason': reason, 'pool_size': len(pool)})
    # Stock downloads and review frames are cached by candidate index; archive the previous batch's.
    key = f"{scene['sequence_id']}_{asset_order}"
    for cached in (out / 'assets' / 'stock' / key, out / 'assets' / 'reviews' / key):
        if cached.exists():
            archive = cached.with_name(f'{key}.batch{len(history)}')
            if archive.exists():
                import uuid
                archive = archive.with_name(archive.name + '.retry_' + uuid.uuid4().hex)
            cached.rename(archive)
    batch, item['_requery_pool'] = pool[:PLATE_BATCH], pool[PLATE_BATCH:]
    if not batch:
        raise ValueError(f'Plate {scene["sequence_id"]}: the rewritten query "{item["query"]}" found no footage')
    history.append({'rewrite': False, 'query': item['query'], 'batch_size': len(batch)})
    item['_fulfillment'] = {'mode': 'retrieve', 'query': item['query'], 'asset_class': 'semantic',
                            'local': [c for k, c in batch if k == 'local'],
                            'stock': [c for k, c in batch if k == 'stock']}
    save(out / 'selected_creative_plan.json', plan)


def finale_background_item(plan):
    finale = next(s for s in plan['sequences'] if s['scene_role'] == 'finale')
    return next(a for a in finale['assets'] if a.get('composition_role') == 'background')


def soften_plate(source, directory):
    """A softened copy of a content plate for the finale backdrop (blur and slight darkening baked in)."""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (Path(source).stem + '.softened.mp4')
    if not target.exists():
        temporary = target.with_suffix('.tmp.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(source), '-an', '-vf', SOFTEN_FILTER,
                        '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', str(temporary)],
                       check=True, timeout=900)
        temporary.replace(target)
    return target


def continue_last_plate(plan, prepared_by_item, out):
    """continue_last: the finale background is the last content scene's plate, softened."""
    item = finale_background_item(plan)
    last = [s for s in scenes_of(plan) if s['scene_role'] == 'content'][-1]
    plate = next(a for a in last['assets'] if a.get('composition_role') == 'background')
    item.update(type=plate['type'], query=plate['query'], prompt=None)
    item['_fulfillment'] = copy.deepcopy(plate.get('_fulfillment'))
    item['_reused_from'] = {'sequence_id': last['sequence_id'], 'asset_order': plate['asset_order']}
    source = copy.deepcopy(prepared_by_item[id(plate)])
    soft = soften_plate(source['path'], out / 'finale_backdrop')
    source.update(path=str(soft), caption=(source.get('caption') or '') + ' Softened for the finale: a strong '
                  'uniform blur and slight darkening are baked into this copy, so it reads as a calm backdrop.')
    prepared_by_item[id(item)] = source


# ------------------------------------------------------------------ collect --

def scene_payload(scene, prepared_by_item):
    rows = []
    for item in scene['assets']:
        saved = prepared_by_item.get(id(item), {})
        rows.append({'asset_order': item['asset_order'], 'type': item['type'],
                     'composition_role': item.get('composition_role'), 'text_content': item.get('text_content'),
                     'query_or_prompt': item.get('query') or item.get('prompt'),
                     'caption': (saved.get('caption') or '')[:1200],
                     'duration_seconds': saved.get('duration_seconds')})
    return {'sequence_id': scene['sequence_id'], 'scene_role': scene['scene_role'],
            'sequence_name': scene['sequence_name'], 'assets': rows}


def planned_transitions(plan, arrangement):
    """Hand-off masks planned by AssetCollector in the main sequence -> (transitions, items).

    The k-th mask reveals the (k+1)-th scene. Masks are retrieved here, after arrangement, with the
    mask timing review; no separate transition planning stage and no fixed mask suite is involved.
    """
    main = main_of(plan)
    masks = [a for a in main['assets'] if a.get('asset_class') == 'mask']
    n_scenes = len([a for a in main['assets'] if a['type'] == 'sequence'])
    if len(masks) != n_scenes - 1:
        raise ValueError(f'{n_scenes} scenes need {n_scenes - 1} planned hand-off masks; got {len(masks)}')
    cuts = []
    for k, item in enumerate(masks, 1):
        item.pop('_fulfillment', None)   # clear the deferral marker so the transition stage retrieves it
        item.update(usage_scope='group', _cut=k, _handoff=True)
        cuts.append({'after_scene': k, 'mechanism': 'mask_reveal', 'push_direction': None,
                     'asset_query': item.get('query'), 'reason': 'planned by AssetCollector'})
    transitions = {'film_target': arrangement['film_target'], 'opening_entrance': 'none', 'cuts': cuts}
    return transitions, masks


def collect(query, case_id, output_dir, db, *, width=1920, height=1080, fps=24, prepare_only=False,
            prepared_checkpoint=None):
    """Acquire, prepare and plan one composite case; stop at Editor-ready files."""
    from prproducer.creative_visual_selection import select_visual_assets
    from prproducer.creative_server_orchestrator import prepare_assets
    from prproducer.creative_temporal_sources import prepare_temporal_sources, probe_duration
    out = Path(output_dir)
    (out / 'assets').mkdir(parents=True, exist_ok=True)
    planner = stage.planner_module()

    # 1. Film style and content inventory.
    if (out / 'acquisition_plan.json').exists():
        plan = json.loads((out / 'acquisition_plan.json').read_text())
        request = json.loads((out / 'planner_request.json').read_text())
    else:
        request = planner.build_request(query, case_id=case_id, resolution=f'{width}x{height}')
        save(out / 'planner_request.json', request)
        plan = stage.structured_call(acquisition_prompt(), request, out / 'stage1_calls',
                                     lambda v: validate_composite_acquisition(v, request))
        save(out / 'acquisition_plan.json', plan)
    errors = validate_composite_acquisition(plan, request)
    if errors:
        raise ValueError(str(errors))
    style = plan['film_style']
    review_context = {'original_query': query, 'project_request': request,
                      'film_style': {**style, 'note': 'Every scene shares this look; prefer candidates that '
                                     'match it and each other.'},
                      'decoration_policy': DECORATION_POLICY, 'subject_policy': SUBJECT_POLICY,
                      'output': {'width': width, 'height': height, 'fps': fps}}

    # 2. Retrieval, style-aware review, logo and backdrop generation.
    if (out / 'selected_acquisition_plan.json').exists():
        plan = json.loads((out / 'selected_acquisition_plan.json').read_text())
    else:
        partial = out / 'selected_creative_plan.json'   # per-asset review checkpoint
        if partial.exists():
            plan = json.loads(partial.read_text())
        elif (out / 'retrieved_acquisition_plan.json').exists():
            plan = json.loads((out / 'retrieved_acquisition_plan.json').read_text())
        else:
            # Hand-off masks planned in the main sequence are retrieved later by the transition
            # stage (with the mask timing review), not by this pass.
            skips = [a for a in main_of(plan)['assets'] if a.get('asset_class') == 'mask']
            for a in skips:
                a['_fulfillment'] = {'mode': 'deferred_mask'}
            if style['finale_background'] == 'continue_last':
                # The finale reuses the last content plate (copied after arrangement); acquire nothing for it.
                skip = finale_background_item(plan)
                skip['_fulfillment'] = {'mode': 'continue_last'}
                skips.append(skip)
            acquire = {**plan, 'sequences': [{**s, 'assets': [a for a in s['assets']
                                                              if not any(a is k for k in skips)]}
                                             for s in plan['sequences']]}
            planner.fulfill(acquire, db=str(db), do_generate=False, gen_dir=str(out / 'assets'),
                            image_model='gemini-2.5-flash-image-preview')
            save(out / 'retrieved_acquisition_plan.json', plan)
        plate_count = sum(1 for sequence in plan['sequences'] for asset in sequence['assets']
                          if asset['type'] == 'video' and asset.get('composition_role') == 'background'
                          and asset.get('_fulfillment', {}).get('mode') != 'continue_last')
        review_budget = PLATE_REQUERY_ATTEMPTS * max(1, plate_count)
        for attempt in range(review_budget + 1):
            relaxed = {f"{s['sequence_id']} asset {a['asset_order']}": RELAXED_REVIEW_NOTE
                       for s in plan['sequences'] for a in s['assets'] if a.get('_requeries')}
            context = {**review_context, **({'relaxed_plate_review': relaxed} if relaxed else {})}
            try:
                select_visual_assets(plan, out / 'assets', db, do_generate=True, acquisition_only=True,
                                     resume=partial.exists() or attempt > 0, context=context)
                break
            except ValueError as exc:
                rejected = re.match(r'No acceptable video for asset (\d+); video generation disabled: (.*)',
                                    str(exc), re.S)
                if not rejected or attempt == review_budget:
                    raise
                requery_plate(plan, int(rejected.group(1)), rejected.group(2), request, out, db, attempt + 1,
                              sequence_id=rejected_plate_sequence(out, int(rejected.group(1))))
        save(out / 'selected_acquisition_plan.json', plan)

    # 3. Preparation and captions.
    if prepared_checkpoint is not None:
        from prproducer.creative_prepared_checkpoint import load_checkpoint
        plan, prepared, audio = load_checkpoint(prepared_checkpoint, query)
    steps = [s for s in adapt(plan)
             if (s['source'].get('_fulfillment') or {}).get('mode') not in ('continue_last', 'deferred_mask')]
    if prepared_checkpoint is None:
        prepared, audio = prepare_assets(steps, out, out / 'assets', resume=True, output_size=(width, height))
    else:
        expected = {i for i, s in enumerate(steps) if s['source']['type'] not in ('sequence', 'generated')}
        if set(prepared) != expected:
            raise ValueError('Prepared acquisition indices differ from the frozen plan')
    prepared_by_item = {id(step['source']): prepared[i] for i, step in enumerate(steps) if i in prepared}
    for step in steps:
        saved = prepared_by_item.get(id(step['source']))
        if saved and step['source']['type'] in ('video', 'audio'):
            saved['duration_seconds'] = probe_duration(saved['path'])

    # 3b. Semantic decoration the query asks for (petals, confetti, stardust ...) as C2V overlays
    #     (creative_c2v.py, 11-02). Runs on the frozen materials too; the receipt records replacements.
    import os
    if not prepare_only and os.environ.get('CREATIVE_C2V', '1') != '0':
        from prproducer.creative_c2v import inject_semantic_decorations
        inject_semantic_decorations(plan, prepared_by_item, query, out, width=width, height=height, fps=fps,
                                    scenes=scenes_of(plan))

    if prepare_only:
        save(out / 'caption_prepared_acquisition_plan.json', plan)
        save(out / 'acquisition_prepared_assets.json',
             {'prepared': {str(i): value for i, value in prepared.items()}, 'audio': audio})
        save(out / 'assets_ready.json', {'case_id': case_id, 'phase': 'assets_prepared',
             'prepared_count': len(prepared),
             'plan': str(out / 'caption_prepared_acquisition_plan.json'),
             'prepared_assets': str(out / 'acquisition_prepared_assets.json')})
        return plan

    # 4. Arrangement: order, reuse, drop.
    music = next(a for a in main_of(plan)['assets'] if a['type'] == 'audio')
    path = out / 'arrangement.json'
    if path.exists():
        arrangement = json.loads(path.read_text())
    else:
        payload = {'original_request': request, 'film_style': style,
                   'scenes': [scene_payload(s, prepared_by_item) for s in scenes_of(plan)],
                   'music_caption': (prepared_by_item[id(music)].get('caption') or '')[:1200]}
        if style['finale_background'] == 'continue_last':
            payload['arrangement_source_policy'] = (
                'The finale background is deferred: it is derived from the last content scene only '
                'after arrangement. It is not an available source for replace/add. Use only prepared '
                'content-scene backgrounds as replacement sources, or leave the content background unchanged.')
        arrangement = stage.structured_call(module()['arrangement'], payload, out / 'stage2a_calls',
                                            lambda v: validate_arrangement(v, plan))
        save(path, arrangement)
    errors = validate_arrangement(arrangement, plan)
    if errors:
        raise ValueError(str(errors))
    apply_arrangement(plan, arrangement, prepared_by_item)
    if style['finale_background'] == 'continue_last':
        continue_last_plate(plan, prepared_by_item, out)
    scenes = scenes_of(plan)
    summaries = {s['sequence_id']: s['summary'] for s in arrangement['scene_summaries']}

    # 11-11: use acquisition style and native planning without a separate art director.
    # Cached metadata must not reactivate directed typography/layout downstream.
    plan.pop('_style_scheme', None)

    # 5. Hand-off masks were planned by AssetCollector in the main sequence; read them from the plan.
    transitions, items = planned_transitions(plan, arrangement)
    save(out / 'transitions.json', transitions)

    # 6. Required dynamic mattes: fail instead of silently changing the cut.
    from prproducer.creative_transition_resume import (run_completed_transition_stage,
                                                          transition_policy)
    transition_prepared, fallbacks = run_completed_transition_stage(
        plan, items, request, out, db, review_context, width, height,
        acquire=acquire_transition_items, policy=transition_policy(ROOT))
    resolved = resolve_required_masks(transitions, fallbacks)
    prepared_by_item.update(transition_prepared)
    save(out / 'transitions_resolved.json', resolved)

    # 6b. EditPlanner places scenes, hand-off masks and music on the main timeline (it chooses the overlaps).
    main = main_of(plan)
    main['assets'] = [a for a in main['assets'] if a['type'] == 'sequence'] + [music]
    explicit = (request.get('project') or {}).get('target_duration_sec')
    planned = [s.get('target_seconds') for s in scenes]
    if all(x is not None for x in planned):
        lengths = {s['sequence_id']: float(s['target_seconds']) for s in scenes}
    else:
        default = film_timing([s['sequence_id'] for s in scenes], None, explicit)
        lengths = {t['sequence_id']: t['duration_seconds'] for t in default['scenes']}
    main_value, overlaps = plan_main_sequence(plan, lengths, summaries, items, prepared_by_item,
                                              arrangement['film_target'], query, out)
    for item in items:
        overlap = overlaps[item['_cut'] - 1]
        if abs(overlap - MASK_OVERLAP_SECONDS) > 1e-3:
            work = out / 'transition_assets' / f"cut{item['_cut']}"
            report = json.loads((work / 'mask_timing.json').read_text())
            prepared_by_item[id(item)] = finish_handoff_mask(item, prepared_by_item[id(item)], work, report,
                                                             overlap=overlap)

    # 7. Scene timing from the planner's overlaps, then fixed-length source selection and crops.
    timing = film_timing([s['sequence_id'] for s in scenes], overlaps, None,
                         [lengths[s['sequence_id']] for s in scenes])
    save(out / 'timing.json', timing)
    scene_timing = {t['sequence_id']: t for t in timing['scenes']}
    scene_requests = {}
    for scene in scenes:
        t = scene_timing[scene['sequence_id']]
        sub = sub_plan(plan, scene)
        sub_steps = adapt(sub)
        sub_request = copy.deepcopy(request)
        sub_request.setdefault('project', {})['target_duration_sec'] = t['duration_seconds']
        plate = next(a for a in scene['assets'] if a.get('composition_role') == 'background')
        if plate['type'] == 'video':
            prepared_by_item[id(plate)] = stretch_plate(prepared_by_item[id(plate)], t['duration_seconds'],
                                                        out / 'temporal' / scene['sequence_id'] / 'stretched')
        sub_prepared = {i: prepared_by_item[id(s['source'])] for i, s in enumerate(sub_steps)}
        updated, sub_prepared, audio = prepare_temporal_sources(
            sub, sub_request, sub_prepared, audio, out / 'temporal' / scene['sequence_id'],
            durations=scene_durations(scene, t))
        for i, s in enumerate(sub_steps):
            prepared_by_item[id(s['source'])] = sub_prepared[i]
        dark = dark_fraction(prepared_by_item[id(plate)]['path'])
        if dark > 0.25:
            raise ValueError(f"{scene['sequence_id']}: selected plate is {dark:.0%} near-black (blank or strobing "
                             'footage); re-review this plate')
        scene['target_duration_seconds'] = t['duration_seconds']
        scene_requests[scene['sequence_id']] = updated
    main = main_of(plan)
    flashes = [i for i in items if i.get('asset_class') == 'effect']
    selection_plan = {'case_id': plan['case_id'], 'final_sequence_id': main['sequence_id'],
                      'sequences': [{**main, 'assets': [music] + flashes}]}
    for order, item in enumerate([music] + flashes, 1):
        item['asset_order'] = order
    music_request = copy.deepcopy(request)
    music_request.setdefault('project', {})['target_duration_sec'] = timing['film_seconds']
    bounds = {1: {'min': timing['film_seconds'], 'max': timing['film_seconds']}}
    bounds.update({k: {'min': FLASH_SECONDS[0], 'max': FLASH_SECONDS[1]} for k in range(2, len(flashes) + 2)})
    film_request, selected, audio = prepare_temporal_sources(
        selection_plan, music_request, {i: prepared_by_item[id(x)] for i, x in enumerate([music] + flashes)},
        audio, out / 'temporal' / 'main', durations=bounds)
    for i, item in enumerate([music] + flashes):
        prepared_by_item[id(item)] = selected[i]

    # 8. Each scene's five fields: film typography/region, fixed timing, hand-off sentences, finale design guidance.
    title_sentence = font_sentence(style['title_style'], style['title_color'])
    brand_sentence = font_sentence(style['brand_style'], style['brand_color'])
    for index, scene in enumerate(scenes, 1):
        handoffs = scene_handoffs(resolved, index, len(scenes))
        plate = next(a for a in scene['assets'] if a.get('composition_role') == 'background')
        sub = sub_plan(plan, scene)
        sub_prepared = {i: prepared_by_item[id(s['source'])] for i, s in enumerate(adapt(sub))}
        context = {'film_target': resolved['film_target'], 'scene_role': scene['scene_role'],
                   'film_style': {'look': style['look'], 'palette': style['palette'],
                                  'title_typography_sentence': title_sentence,
                                  'brand_typography_sentence': brand_sentence,
                                  'tagline_typography_sentence': font_sentence(
                                      style['title_style'], style['brand_color']),
                                  'title_region_phrase': TITLE_REGIONS[scene_title_region(
                                      scenes, scene, style)],
                                  'effect_family': style['effect_family']},
                   'scene_timing': dict(scene_timing[scene['sequence_id']]),
                   'scene_handoffs': {k: [{'recipe': s['recipe'], 'field': s['field'], 'sentence': s['sentence']}
                                          for s in v] for k, v in handoffs.items()}}
        if scene['scene_role'] == 'content':
            from prproducer.creative_title_contrast import GUIDANCE, background_evidence
            context['title_color_guidance'] = GUIDANCE
            context['title_background_evidence'] = background_evidence(
                prepared_by_item[id(plate)]['path'], style['title_region'],
                out/'scenes'/scene['sequence_id'])
        if scene['scene_role'] == 'finale':
            foregrounds = [a for a in scene['assets'] if a.get('composition_role') == 'foreground']
            texts = [a for a in scene['assets'] if a['type'] == 'text']
            context['finale_background'] = style['finale_background']
            context['finale_elements'] = ([{'asset_order': a['asset_order'], 'element': 'logo'} for a in foregrounds[:1]]
                                          + [{'asset_order': a['asset_order'], 'element': z}
                                             for a, z in zip(texts, ('brand name', 'tagline'))])
        scene_dir = out / 'scenes' / scene['sequence_id']
        base_check = scene_validator(scene, handoffs, style, plate['asset_order'],
                                     title_contrast=context.get('title_background_evidence'))
        check = base_check
        cached = scene_dir / 'semantic_plan.json'
        if cached.exists():
            # Re-runs reuse a scene plan that still passes this scene's checks.
            saved = json.loads(cached.read_text())
            rows = saved.get('assets') or []
            from prproducer.creative_scene_locality import validate_finale_timing
            target_errors = (validate_finale_timing(scene['assets'], rows, saved.get('sequence_target', ''))
                             if scene['scene_role'] == 'finale' else [])
            if sorted(r['asset_order'] for r in rows) == sorted(a['asset_order'] for a in scene['assets']) \
                    and not check(rows) and not target_errors:
                by_order = {r['asset_order']: r for r in rows}
                for a in scene['assets']:
                    a.update({k: by_order[a['asset_order']][k] for k in stage.FIELDS})
                scene['sequence_target'] = saved['sequence_target'].strip()
                continue
        stage.plan_selected(sub, scene_requests[scene['sequence_id']], sub_prepared, scene_dir, 'composite',
                            context=context, extra_validator=check)

    # 9. Main sequence with transitions, and Editor-ready files.
    for order, item in enumerate(main['assets'], 1):
        item['asset_order'] = order
    apply_main_rows(main, main_value)
    from prproducer.creative_title_contrast import tag_plan_titles
    tag_plan_titles(plan)
    steps = adapt(plan)
    frozen = {}
    for i, step in enumerate(steps):
        item = step['source']
        value = copy.deepcopy(prepared_by_item.get(id(item), {'kind': item['type']}))
        value.update(asset_order=step['asset_order'], sequence_id=step['sequence_id'])
        frozen[str(i)] = value
    # The original request stays in planner_request.json (re-runs read it); this one adds the film length.
    save(out / 'film_planning_request.json', film_request)
    save(out / 'creative_plan.json', plan)
    save(out / 'adapted_steps.json', steps)
    save(out / 'prepared_assets.json', {'prepared': frozen, 'audio': audio})
    save(out / 'ready.json', {'case_id': case_id, 'scenes': [s['sequence_id'] for s in scenes],
                              'timing': timing, 'transitions': resolved['cuts'],
                              'opening_entrance': resolved['opening_entrance'],
                              'arrangement_ops': {k: arrangement[k] for k in ('content_order', 'replace', 'add', 'drop')},
                              'film_style': style, 'steps': len(steps)})
    from prproducer.creative_title_contrast import VERSION as title_contrast_version
    save(out / 'title_contrast_ready.json', {'version': title_contrast_version, 'case_id': case_id,
        'source': 'native_scene_phase_two', 'changes': [
            {'sequence_id': s['sequence_id'], 'titles': [
                {'asset_order': a['asset_order'], 'function': a['function'], 'effect_behavior': a['effect_behavior']}
                for a in s['assets'] if a['type'] == 'text']} for s in scenes if s['scene_role'] == 'content']})
    return plan

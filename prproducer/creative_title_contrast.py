"""Per-scene editable-title color and subtle shadow; keep other planning fields unchanged."""
import copy
import hashlib
import json
from pathlib import Path
import re

VERSION = 'scene-title-contrast-v1'
GUIDANCE = (
    'Keep the shared title typography STYLE, but choose the fill color separately for this scene. '
    'The film-wide title_color is a nominal palette reference, not a mandatory color. '
    'Use the palette when it remains readable; neutral black or white may be used for contrast. '
    'Use the actual prepared background, its caption and the supplied sampled title-region brightness '
    'and colors. Prioritize readable letter bodies over matching the background palette: light letters '
    'over dark footage and dark letters over light footage. Check the whole title span, not only its center. '
    'When that span contains BOTH dark and bright footage, color alone is insufficient: describe a '
    'subtle contrasting Drop Shadow in effect_behavior, with a small offset and restrained softness; '
    'keep the original text visible, not shadow-only. Use a dark shadow for light text or a light '
    'separation shadow for dark text. Preserve the original entrance, hold, exit, position and size. '
    'End function with the existing training-style font sentence, using the chosen color name and hex. '
    'Keep sequence_target consistent with the actual title color and shadow.'
)


def typography_error(function, style):
    from semantic_case_annotation.add_text_font_color_to_plan import SENTENCE_ANY_CASE, valid_hex, sentence
    match = SENTENCE_ANY_CASE.search(function or '')
    if not match or match.group('style').strip().lower() != style or not valid_hex(match.group('hex')):
        return f'function must end with the shared {style} typography style and a scene-specific #RRGGBB color'
    expected = sentence(style, match.group('hex'))
    if not function.rstrip().endswith(expected): return f'function must end with canonical training typography: {expected}'
    return None


def background_evidence(path, region, directory):
    import numpy as np
    from prproducer.creative_art_finale import media_frame
    from prproducer.creative_two_stage import save
    path, directory = Path(path), Path(directory)
    stat = path.stat()
    fingerprint = {'path': str(path), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                   'region': region, 'version': VERSION}
    target = directory / 'title_background_evidence.json'
    if target.exists():
        old = json.loads(target.read_text())
        if old.get('fingerprint') == fingerprint: return old
    boxes = {'upper-left': (0, 0, .85, .55), 'lower-left': (0, .45, .85, 1),
             'lower-center': (.1, .45, .9, 1), 'center': (.05, .2, .95, .8)}
    box = boxes[region]
    samples, values = [], []
    for fraction in (.2, .5, .8):
        rgb = np.asarray(media_frame(path, fraction=fraction), dtype=np.float32) / 255
        h, w = rgb.shape[:2]; x0, y0, x1, y1 = box
        crop = rgb[int(y0*h):int(y1*h), int(x0*w):int(x1*w)]
        luminance = crop @ np.array([.2126, .7152, .0722], dtype=np.float32)
        q = np.quantile(luminance, [.1, .5, .9]); values.append(luminance.ravel())
        samples.append({'source_fraction': fraction, 'brightness_p10_p50_p90': [round(float(v), 3) for v in q],
                        'mean_rgb': [round(float(v)*255) for v in crop.mean(axis=(0, 1))]})
    q = np.quantile(np.concatenate(values), [.1, .5, .9])
    value = {'version': VERSION, 'fingerprint': fingerprint, 'sampled_region': list(box),
             'samples': samples, 'brightness_p10_p50_p90': [round(float(v), 3) for v in q],
             'mixed_luminance': bool(q[0] < .25 and q[2] > .65),
             'note': 'Low-resolution background evidence for planning, not a score or an acceptance threshold.'}
    directory.mkdir(parents=True, exist_ok=True); save(target, value)
    return value


def validate_choice(value, scene, evidence):
    """Legality only: the model writes each title's function and effect_behavior itself."""
    from semantic_case_annotation.add_text_font_color_to_plan import SENTENCE_ANY_CASE, valid_hex
    if not isinstance(value, dict): return ['Return a JSON object']
    rows = value.get('titles') or []
    texts = {a['asset_order']: a for a in scene['assets'] if a['type'] == 'text'}
    if sorted(r.get('asset_order', -1) for r in rows) != sorted(texts): return ['Each existing title exactly once']
    errors = []
    if not isinstance(value.get('sequence_target'), str) or not value['sequence_target'].strip(): errors.append('sequence_target is required')
    for r in rows:
        order = r['asset_order']
        if not valid_hex(r.get('fill_color')): errors.append(f'Asset {order}: fill_color must be #RRGGBB'); continue
        if r.get('protection') not in ('none', 'dark_shadow', 'light_shadow'): errors.append(f'Asset {order}: invalid protection')
        elif evidence.get('mixed_luminance') and r['protection'] == 'none':
            errors.append(f'Asset {order}: mixed dark/bright title region requires a subtle contrasting shadow')
        function, effect = r.get('function'), r.get('effect_behavior')
        if not isinstance(function, str) or not isinstance(effect, str) or not effect.strip():
            errors.append(f'Asset {order}: return the revised function and effect_behavior strings'); continue
        old = SENTENCE_ANY_CASE.search(texts[order].get('function', ''))
        style = old.group('style').strip().lower() if old else ''
        problem = typography_error(function, style)
        if problem: errors.append(f'Asset {order}: {problem}')
        else:
            new = SENTENCE_ANY_CASE.search(function)
            if new.group('hex').upper() != r['fill_color'].upper():
                errors.append(f"Asset {order}: function must name the chosen fill_color {r['fill_color']}")
        has_shadow = bool(re.search(r'\b(shadow|outline|stroke)\b', effect, re.I))
        if r.get('protection') in ('dark_shadow', 'light_shadow') and not has_shadow:
            errors.append(f'Asset {order}: effect_behavior must describe the chosen shadow')
        if r.get('protection') == 'none' and has_shadow:
            errors.append(f'Asset {order}: protection none, but effect_behavior describes a shadow')
    return errors


def apply_choice(scene, value):
    choices = {r['asset_order']: r for r in value['titles']}
    for asset in scene['assets']:
        if asset['type'] != 'text': continue
        choice = choices[asset['asset_order']]
        asset['function'] = choice['function'].strip()
        asset['effect_behavior'] = choice['effect_behavior'].strip()
        tag_title_asset(asset)
    scene['sequence_target'] = value['sequence_target'].strip()


def tag_title_asset(asset):
    from semantic_case_annotation.add_text_font_color_to_plan import SENTENCE_ANY_CASE
    match = SENTENCE_ANY_CASE.search(asset.get('function', ''))
    if not match or not match.group('hex'): raise ValueError('Title has no planned fill color')
    tag = {'version': VERSION, 'fill_color': match.group('hex').upper(),
           'has_shadow': bool(re.search(r'\b(shadow|outline|stroke)\b', asset['effect_behavior'], re.I))}
    changed = asset.get('_title_contrast') != tag
    asset['_title_contrast'] = tag
    return changed


def tag_plan_titles(plan, sequence_ids=None):
    changed = False
    for scene in plan['sequences']:
        if scene.get('scene_role') != 'content': continue
        if sequence_ids is not None and scene['sequence_id'] not in sequence_ids: continue
        for a in scene['assets']:
            if a['type'] == 'text': changed = tag_title_asset(a) or changed
    return changed


def revise_scene(scene, plan, prepared, directory):
    from prproducer import creative_two_stage as stage
    from prproducer.creative_plan_adapter import adapt
    sub = {'case_id': plan['case_id'], 'final_sequence_id': scene['sequence_id'], 'sequences': [scene]}
    plate = next(a for a in scene['assets'] if a.get('composition_role') == 'background')
    style = plan['film_style']
    evidence = background_evidence(prepared[id(plate)]['path'], style['title_region'], directory)
    system = ('You revise ONLY editable-title colors and subtle readability shadows in an already frozen scene. '
        + GUIDANCE + ' Return ONLY JSON {"sequence_target": string, "titles": [{"asset_order": integer, '
        '"fill_color": "#RRGGBB", "protection": "none|dark_shadow|light_shadow", '
        '"function": string, "effect_behavior": string}]}. '
        'function and effect_behavior are the title\'s full revised fields: keep their wording except '
        'for the colour in the closing font sentence and, when you add protection, a description of '
        'the shadow in effect_behavior. '
        'Rewrite the supplied sequence_target only to reflect these title color/shadow decisions. '
        'Preserve every other visual fact, subject, wording, placement, scale, timing and effect. '
        'Do not change the exact on-screen text or select/reject/acquire any sources.')
    payload = {'scene': {'sequence_id': scene['sequence_id'], 'sequence_target': scene['sequence_target'],
               'assets': [{k: a.get(k) for k in ('asset_order', 'type', 'text_content', 'function',
                   'temporal_placement', 'spatial_layout', 'clip_relations', 'effect_behavior')}
                          for a in scene['assets']]}, 'film_style': style,
               'background_evidence': evidence,
               'prepared_captions': [{'asset_order': s['asset_order'],
                   'caption': prepared[id(s['source'])].get('caption')} for s in adapt(sub)]}
    value = stage.structured_call(system, payload, Path(directory)/'color_calls',
        lambda value: validate_choice(value, scene, evidence))
    apply_choice(scene, value)
    stage.save(Path(directory)/'title_color_decision.json', value)
    return {'sequence_id': scene['sequence_id'], 'evidence': evidence, 'decision': value}


def prepare_ready(case, directory, *, sequence_ids=None):
    from prproducer import creative_two_stage as stage
    from prproducer.creative_plan_adapter import adapt
    directory = Path(directory); marker = directory/'title_contrast_ready.json'
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved.get('version') == VERSION and saved.get('sequence_ids') == sequence_ids:
            current = json.loads((directory/'creative_plan.json').read_text())
            if tag_plan_titles(current, sequence_ids):
                stage.save(directory/'creative_plan.json',current)
                stage.save(directory/'adapted_steps.json',adapt(current))
            return saved
    snapshot = directory/'title_contrast_native_bundle.json'
    if not snapshot.exists():
        stage.save(snapshot, {n: json.loads((directory/n).read_text())
                             for n in ('creative_plan.json', 'prepared_assets.json', 'ready.json')})
    bundle = json.loads(snapshot.read_text()); plan = bundle['creative_plan.json']
    frozen = bundle['prepared_assets.json']
    prepared = {id(s['source']): frozen['prepared'][str(i)] for i, s in enumerate(adapt(plan))}
    receipt = {'version': VERSION, 'case_id': case['id'], 'sequence_ids': sequence_ids, 'changes': []}
    for scene in plan['sequences']:
        if scene.get('scene_role') != 'content' or not any(a['type'] == 'text' for a in scene['assets']): continue
        if sequence_ids is not None and scene['sequence_id'] not in sequence_ids: continue
        receipt['changes'].append(revise_scene(scene, plan, prepared, directory/'title_contrast'/scene['sequence_id']))
    stage.save(directory/'creative_plan.json', plan)
    stage.save(directory/'adapted_steps.json', adapt(plan))
    stage.save(marker, receipt)
    return receipt

"""Art-direction stage (2026-11-08): the planning model chooses ONE coordinated visual style per film.

Why: the composite workflow had the aesthetic decisions written into code — FINALE_ZONES fixed one centred
logo-over-wordmark stack for every film, CUT_MECHANISMS forced mask_reveal on every cut, creative_entrances
had four fixed entrance packages, creative_art_finale mapped theme->lettering material through a keyword
table, and creative_transitions_v9 mapped theme->cut mechanism through another table. Films therefore looked
alike regardless of subject.

This stage replaces those tables with one model call per film. Given the user request, the film caption, the
acquisition film_style, every acquired material's actual caption, the finale's existing elements and the
measured logo aspect, the model returns a style_scheme: finale archetype + per-element placement sentences
(+ optional supporting graphic), per-cut transition mechanism, typography style/colour/extent/entrance per
text role, per-scene title region, and the decoration family/intensity/placement.

What stays a rule: only validation and safety — the scheme must name known mechanisms/styles/regions/palette
colours; downstream, the existing guards still apply (title-safe area, contrast floor, finale holds to the
last frame, value ranges, lockup non-overlap). Rules no longer choose the look.

The scheme is saved to plans/<case>/style_scheme.json and consumed by creative_composite (finale zones,
title regions, transitions), creative_entrances (per-role entrance), creative_art_finale (lettering material,
decoration) and creative_entrance_keyframes (lockup archetype).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT = (ROOT / 'asset_library/prompts/style_director_20261108.md').read_text()

ARCHETYPES = ('centered_stack', 'left_block', 'baseline_band', 'corner_mark', 'split_panel', 'emblem_focus')
FOCUS = ('logo_led', 'type_led')
MECHANISMS = ('mask_reveal', 'push', 'zoom_through', 'blur_dissolve', 'light_flash', 'mirror_flash', 'crossfade')
NEEDS_QUERY = ('mask_reveal', 'light_flash')
DIRECTIONS = ('left', 'right', 'up', 'down')
OPENINGS = ('fade_in', 'land_from_enlarged', 'blur_in', 'none')
ENTRANCES = ('rise_fade', 'crop_reveal_up', 'crop_wipe_right', 'blur_resolve', 'scale_settle', 'none')
REGIONS = ('lower-center', 'lower-left', 'upper-left', 'center')
INTENSITY = ('minimal', 'moderate', 'rich')
ROLES = ('logo', 'brand', 'tagline', 'support')
EXTENT_WORDS = re.compile(r'(narrow|moderate|broad)\s+horizontal|(short|moderate|tall)\s+vertical', re.I)
BANNED_SUPPORT = re.compile(r'\btext\b|\bword|letter|caption|slogan|headline|logo|emblem|wordmark', re.I)


def validate(value, *, n_cuts, n_scenes, roles, palette, styles):
    """Structural validation only: known vocabulary, required roles, no contradictions."""
    e = []
    if not isinstance(value, dict):
        return ['style scheme must be an object']
    need = {'style_id', 'style_name', 'rationale', 'finale', 'transitions', 'typography', 'decoration'}
    if set(value) != need:
        return [f'style scheme must have exactly the keys {sorted(need)}']
    upper = {c.upper() for c in palette}

    fin = value['finale']
    if not isinstance(fin, dict) or set(fin) != {'archetype', 'finale_focus', 'elements'}:
        e.append('finale must have archetype, finale_focus, elements')
    else:
        if fin['archetype'] not in ARCHETYPES:
            e.append(f'finale.archetype must be one of {ARCHETYPES}')
        if fin['finale_focus'] not in FOCUS:
            e.append(f'finale.finale_focus must be one of {FOCUS}')
        got = [x.get('role') for x in fin['elements']] if isinstance(fin['elements'], list) else []
        if any(r not in ROLES for r in got):
            e.append(f'finale element roles must be within {ROLES}')
        for r in roles:
            if got.count(r) != 1:
                e.append(f'finale must place the existing element {r!r} exactly once')
        for r in set(got) - set(roles) - {'support'}:
            e.append(f'finale places {r!r}, which this film does not have')
        if got.count('support') > 2:
            e.append('at most two supporting elements')
        for x in fin.get('elements', []):
            if not isinstance(x, dict) or not isinstance(x.get('placement_sentence'), str) or \
                    len(x['placement_sentence'].split()) < 8:
                e.append('every finale element needs a descriptive placement_sentence')
                continue
            if x.get('role') != 'support' and not EXTENT_WORDS.search(x['placement_sentence']):
                e.append(f"placement_sentence for {x.get('role')} must state an extent "
                         f"(narrow/moderate/broad horizontal, short/moderate/tall vertical)")
            # Only what the support element IS matters; its sentence may refer to the type it sits under.
            if x.get('role') == 'support' and BANNED_SUPPORT.search(str(x.get('what', ''))):
                e.append("a supporting element may not itself be words, a logo or a wordmark "
                         "(describe a rule, band, divider or hairline in 'what')")
        orders = sorted(x.get('order') for x in fin.get('elements', []) if isinstance(x.get('order'), int))
        if orders != list(range(1, len(fin.get('elements', [])) + 1)):
            e.append('finale element order must be 1..n without gaps')

    tr = value['transitions']
    if not isinstance(tr, dict) or set(tr) != {'opening_entrance', 'cuts'}:
        e.append('transitions must have opening_entrance and cuts')
    else:
        if tr['opening_entrance'] not in OPENINGS:
            e.append(f'transitions.opening_entrance must be one of {OPENINGS}')
        cuts = tr['cuts'] if isinstance(tr['cuts'], list) else []
        if len(cuts) != n_cuts or sorted(c.get('after_scene') for c in cuts) != list(range(1, n_cuts + 1)):
            e.append(f'transitions.cuts must cover after_scene 1..{n_cuts} exactly once')
        for c in cuts:
            m = c.get('mechanism')
            if m not in MECHANISMS:
                e.append(f'cut mechanism must be one of {MECHANISMS}'); continue
            if m in NEEDS_QUERY and not (isinstance(c.get('asset_query'), str) and len(c['asset_query'].split()) >= 4):
                e.append(f'{m} needs a descriptive asset_query')
            if m == 'mask_reveal' and re.search(r'colou?r|text|letter|logo', str(c.get('asset_query')), re.I):
                e.append('a matte query may not mention colour, text or logos')
            if m == 'push' and c.get('push_direction') not in DIRECTIONS:
                e.append(f'push needs push_direction in {DIRECTIONS}')
            if m != 'push' and c.get('push_direction') not in (None, ''):
                e.append('push_direction only applies to push')
            if not isinstance(c.get('reason'), str) or len(c['reason'].split()) < 4:
                e.append('every cut needs a reason')

    ty = value['typography']
    if not isinstance(ty, dict) or set(ty) != {'title', 'brand', 'tagline', 'title_region_per_scene', 'region_reason'}:
        e.append('typography must have title, brand, tagline, title_region_per_scene, region_reason')
    else:
        for key in ('title', 'brand'):
            spec = ty.get(key)
            if not isinstance(spec, dict) or set(spec) != {'style', 'color', 'extent', 'entrance'}:
                e.append(f'typography.{key} must have style, color, extent, entrance'); continue
            if spec['style'] not in styles:
                e.append(f'typography.{key}.style must be a listed typography style')
            if str(spec['color']).upper() not in upper:
                e.append(f'typography.{key}.color must be a palette colour')
            if spec['entrance'] not in ENTRANCES:
                e.append(f'typography.{key}.entrance must be one of {ENTRANCES}')
            if spec['entrance'] == 'blur_resolve' and key == 'brand':
                e.append('blur_resolve is content-title only')
            if not EXTENT_WORDS.search(str(spec['extent'])):
                e.append(f'typography.{key}.extent must use the extent vocabulary')
        if ('tagline' in roles) != bool(ty.get('tagline')):
            e.append('typography.tagline must be present exactly when the film has a tagline')
        regions = ty.get('title_region_per_scene')
        if not isinstance(regions, list) or len(regions) != n_scenes or any(r not in REGIONS for r in regions):
            e.append(f'title_region_per_scene must be {n_scenes} values from {REGIONS}')

    dec = value['decoration']
    if not isinstance(dec, dict) or set(dec) != {'family', 'intensity', 'where'}:
        e.append('decoration must have family, intensity, where')
    elif dec['intensity'] not in INTENSITY:
        e.append(f'decoration.intensity must be one of {INTENSITY}')
    if not isinstance(value.get('rationale'), str) or len(value['rationale'].split()) < 12:
        e.append('rationale must explain the choice in 2-3 sentences')
    return e


def payload(plan, request, prepared_by_item, scenes, timing, finale_roles, logo_aspect, film_caption):
    from prproducer.creative_composite import STYLE_CATALOG
    def materials(scene):
        rows = []
        for a in scene['assets']:
            entry = prepared_by_item.get(id(a)) or {}
            rows.append({'role': a.get('composition_role') or a['type'], 'type': a['type'],
                         'text': a.get('text_content'),
                         'caption': (entry.get('caption') or a.get('query') or a.get('prompt') or '')[:400]})
        return rows
    return {'user_request': request.get('user_query') or request.get('query'),
            'film_caption': film_caption,
            'acquisition_film_style': {k: plan['film_style'][k] for k in ('look', 'palette')},
            'typography_styles': list(STYLE_CATALOG),
            'number_of_scenes': len(scenes), 'number_of_cuts': max(0, len(scenes) - 1),
            'scenes': [{'sequence_id': s['sequence_id'], 'scene_role': s['scene_role'],
                        'duration_seconds': (timing or {}).get(s['sequence_id']),
                        'materials': materials(s)} for s in scenes],
            'finale_existing_elements': finale_roles,
            'logo_artwork_aspect_ratio': logo_aspect}


def direct(plan, request, prepared_by_item, scenes, timing, out):
    """Returns the validated style scheme; cached at out/style_scheme.json."""
    from prproducer import creative_two_stage as stage
    from prproducer.creative_composite import STYLE_CATALOG
    out = Path(out)
    cached = out / 'style_scheme.json'
    finale = next((s for s in scenes if s.get('scene_role') == 'finale'), None)
    roles = []
    logo_aspect = None
    if finale is not None:
        # The art-finale stage may already have turned the brand text into a wordmark image (_art_text).
        art = [a for a in finale['assets'] if a.get('_art_text')]
        texts = [a for a in finale['assets'] if a['type'] == 'text']
        logos = [a for a in finale['assets'] if a.get('composition_role') == 'foreground'
                 and not a.get('_art_text')]
        if logos:
            roles.append('logo')
            entry = prepared_by_item.get(id(logos[0])) or {}
            meta = entry.get('source_metadata') or {}
            if meta.get('width') and meta.get('height'):
                logo_aspect = round(meta['width'] / meta['height'], 3)
        if art or texts:
            roles.append('brand')
        if len(texts) > 1:
            roles.append('tagline')
    n_scenes = len([s for s in scenes if s.get('scene_role') == 'content'])
    if cached.is_file():
        value = json.loads(cached.read_text())
        if not validate(value, n_cuts=max(0, len(scenes) - 1), n_scenes=n_scenes, roles=roles,
                        palette=plan['film_style']['palette'], styles=STYLE_CATALOG):
            return value
    caption = (plan.get('film_target') or request.get('user_query') or '')[:800]
    body = payload(plan, request, prepared_by_item, scenes, timing, roles, logo_aspect, caption)
    value = stage.structured_call(PROMPT, body, out / 'style_calls',
                                  lambda v: validate(v, n_cuts=max(0, len(scenes) - 1), n_scenes=n_scenes,
                                                     roles=roles, palette=plan['film_style']['palette'],
                                                     styles=STYLE_CATALOG))
    value['_existing_roles'] = roles
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    return value


# ------------------------------------------------------------ downstream adapters --

def finale_zones(scheme):
    """{role: placement_sentence} for creative_composite.finale_zones, from the model's own sentences."""
    return {x['role']: x['placement_sentence'] for x in scheme['finale']['elements'] if x['role'] != 'support'}


def support_elements(scheme):
    return [x for x in scheme['finale']['elements'] if x['role'] == 'support']


def title_regions(scheme):
    return list(scheme['typography']['title_region_per_scene'])


def cut_specs(scheme):
    return {int(c['after_scene']): c for c in scheme['transitions']['cuts']}


def entrance_for(scheme, role):
    spec = scheme['typography'].get('brand' if role in ('brand', 'brand text') else
                                    'tagline' if role == 'tagline' else 'title')
    return (spec or {}).get('entrance', 'none')

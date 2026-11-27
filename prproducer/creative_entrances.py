"""Text / logo entrance recipes for the composite workflow (2026-11-02).

Training basis: entrance_audit_20261102/ (full scan of 480k training steps). Explicit text entrances
in the corpus are dominated by position (12-20 %), track matte (6-10 %), scale (5-9 %) and crop masks
(up to 3 % in transition packs); plain opacity fades are only 1.5-6 %, while our composite plans used
a fade for every title and logo. Sentences reuse the corpus' semantic-plan wording
(entrance_audit_20261102/pick_plans.json) so the Editor maps them to set_clip_motion keyframes,
apply_crop_effect keyframes or apply_gaussian_blur_effect keyframes.

Each recipe names the field it lives in and a regex the scene validator checks. Content titles and
the finale brand take spatial recipes in spatial_layout (the finale's effect_behavior is a fixed
fade-in contract); blur_resolve is content-title only because it lives in effect_behavior.
"""
from __future__ import annotations

import hashlib
import os
import re

TEXT = {
    'rise_fade': {
        'field': 'spatial_layout',
        'check': r'first portion[^.]*moves upward[^.]*settles',
        'sentence': 'Over the first portion of the clip, the text moves upward from slightly below its final '
                    'position and settles there, then holds.'},
    'crop_reveal_up': {
        'field': 'spatial_layout',
        'check': r'bottom crop mask[^.]*first portion[^.]*expands toward the bottom',
        'sentence': 'An animated bottom crop mask initially conceals the text; over the first portion of the '
                    'clip the visible area expands toward the bottom to reveal the full text while the text '
                    'moves slightly upward, then holds.'},
    'crop_wipe_right': {
        'field': 'spatial_layout',
        'check': r'right-edge crop mask[^.]*first portion[^.]*toward the right',
        'sentence': 'An animated right-edge crop mask initially conceals the text; over the first portion of '
                    'the clip the visible area expands from the left toward the right to reveal the full '
                    'text, then holds.'},
    'blur_resolve': {
        'field': 'effect_behavior',
        'check': r'gaussian blur[^.]*high blur amount to zero[^.]*first portion',
        'sentence': 'Fades in from zero opacity to full opacity while a Gaussian blur effect animates from a '
                    'high blur amount to zero over the first portion of the clip, resolving the text from a '
                    'soft state to sharp.'},
}
LOGO = {
    'land_from_larger': {
        'field': 'spatial_layout',
        'check': r'first portion[^.]*scales down from a larger extent',
        'sentence': 'Over the first portion of the clip, the logo scales down from a larger extent to its '
                    'final moderate extent, then holds; its center position remains unchanged.'},
    'grow_from_compact': {
        'field': 'spatial_layout',
        'check': r'first portion[^.]*expands from a compact scale',
        'sentence': 'Over the first portion of the clip, the logo expands from a compact scale to its final '
                    'moderate extent, then holds; its center position remains unchanged.'},
    'crop_reveal_up': {
        'field': 'spatial_layout',
        'check': r'bottom crop mask[^.]*first portion[^.]*expands toward the bottom',
        'sentence': 'An animated bottom crop mask initially conceals the logo; over the first portion of the '
                    'clip the visible area expands toward the bottom to reveal the full logo while the logo '
                    'moves slightly upward, then holds.'},
}
# One coherent package per film: (content title, finale logo, finale brand/tagline).
# Logo entrances are scale-only: a logo crop+rise recipe (comp_039, 11-02) made the 9B Editor emit
# one position keyframe per frame until truncation, dropping the logo's motion entirely.
PACKAGES = {
    'A': ('crop_reveal_up', 'land_from_larger', 'crop_wipe_right'),
    'B': ('crop_wipe_right', 'grow_from_compact', 'crop_reveal_up'),
    'C': ('blur_resolve', 'land_from_larger', 'rise_fade'),
    'D': ('rise_fade', 'grow_from_compact', 'crop_wipe_right'),
}


def package_for(case_id):
    """CREATIVE_ENTRANCE_PACKAGE (e.g. 'A' or 'comp_07=B,comp_02=A') overrides the hashed choice."""
    override = os.environ.get('CREATIVE_ENTRANCE_PACKAGE', '').strip()
    if override:
        if '=' not in override:
            return override
        mapping = dict(part.split('=', 1) for part in override.split(',') if '=' in part)
        if case_id in mapping:
            return mapping[case_id]
    keys = sorted(PACKAGES)
    return keys[int(hashlib.sha256(str(case_id).encode()).hexdigest(), 16) % len(keys)]


def enabled():
    return os.environ.get('CREATIVE_ENTRANCES', '1') != '0'


SCHEME_MAP = {'rise_fade': 'rise_fade', 'crop_reveal_up': 'crop_reveal_up',
              'crop_wipe_right': 'crop_wipe_right', 'blur_resolve': 'blur_resolve',
              'scale_settle': 'land_from_larger', 'none': None}


def scheme_recipe(scheme, role):
    """11-08: the art director's per-role entrance; None means no scripted entrance."""
    if not scheme:
        return 'scheme-absent'
    from prproducer.creative_style_director import entrance_for
    name = SCHEME_MAP.get(entrance_for(scheme, role), 'scheme-absent')
    if role == 'logo':
        # Logos take a scale recipe: the Editor degenerates on crop/position curves for cut-out logos.
        return {'rise_fade': 'grow_from_compact', 'land_from_larger': 'land_from_larger',
                'crop_reveal_up': 'land_from_larger', 'crop_wipe_right': 'grow_from_compact',
                None: None}.get(name, 'land_from_larger')
    return name


def scene_entrances(scene, case_id, scheme=None):
    """[{asset_order, element, recipe, field, sentence, check}] for one scene's titles/logo/brand."""
    title, logo, brand = PACKAGES[package_for(case_id)]
    if scheme:
        directed_title = scheme_recipe(scheme, 'title')
        directed_brand = scheme_recipe(scheme, 'brand')
        directed_logo = scheme_recipe(scheme, 'logo')
        title = title if directed_title == 'scheme-absent' else directed_title
        brand = brand if directed_brand == 'scheme-absent' else directed_brand
        logo = logo if directed_logo == 'scheme-absent' else directed_logo
    # 11-05: an AIGC art wordmark (image, _art_text) takes the brand text's entrance, not the logo's.
    texts = [a for a in scene['assets'] if a['type'] == 'text' or a.get('_art_text')]
    rows = []
    if scene['scene_role'] == 'content':
        for t in ([] if title is None else texts):
            rows.append({'asset_order': t['asset_order'], 'element': 'title', 'recipe': title, **TEXT[title]})
    else:
        foregrounds = [a for a in scene['assets'] if a.get('composition_role') == 'foreground'
                       and not a.get('_art_text') and not a.get('_support')]
        logo_off = {c.strip() for c in os.environ.get('CREATIVE_ENTRANCE_LOGO_OFF', '').split(',') if c.strip()}
        for f in ([] if case_id in logo_off or logo is None else foregrounds[:1]):
            rows.append({'asset_order': f['asset_order'], 'element': 'logo', 'recipe': logo, **LOGO[logo]})
        for t in ([] if brand is None else texts):
            # The finale's effect_behavior is fixed; only spatial recipes apply there.
            recipe = brand if TEXT[brand]['field'] == 'spatial_layout' else 'rise_fade'
            rows.append({'asset_order': t['asset_order'], 'element': 'brand text', 'recipe': recipe, **TEXT[recipe]})
    return rows


def validate_entrances(entrances, rows):
    by_order = {r['asset_order']: r for r in rows}
    errors = []
    for e in entrances:
        value = by_order.get(e['asset_order'], {}).get(e['field'], '')
        if not re.search(e['check'], value, re.I):
            errors.append(f"Asset {e['asset_order']} ({e['element']} entrance '{e['recipe']}'): its {e['field']} "
                          f"must contain this entrance sentence verbatim: {e['sentence']}")
        if e['field'] == 'spatial_layout' and re.search(r'no spatial animation|remains static|static in its placement',
                                                       value, re.I):
            errors.append(f"Asset {e['asset_order']}: spatial_layout must not call the element static; it has an entrance")
    return errors

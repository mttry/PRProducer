"""AIGC art wordmark + preset finale decoration + rule lockup for the composite finale (2026-11-05).

Why (11-05 comparison of the v7 Ours films against Wan3.0 / MiniMax-H3 on the same 10 queries):
- T2V end cards show one designed brand lockup (metallic / neon / foil lettering, logo above a large
  wordmark with a small letter-spaced sub-word). Ours used a plain system font, and the Editor's logo and
  text boxes overlapped (comp_03 bolt over "PULSE", comp_11 house over "RESIDENCES") or the brand was missing.
- T2V end cards carry theme decoration (sparkles, lightning arcs, glow); ours had a bare backdrop.

What this module adds (all recorded in plans/<case>/art_finale.json):
1. make_wordmark(): the finale brand text becomes AIGC lettering. Gemini image generation on a flat key
   colour -> key colour sampled from the border -> soft chroma key with colour unmixing -> trimmed RGBA PNG.
   The spelling is verified by OCR (gemini-2.5-flash) and must equal the requested text (case-insensitive,
   whitespace-insensitive, no extra words); up to 3 attempts, then the native text layer is kept.
2. render_decoration(): numpy-rendered RGBA overlays (no browser): glints, gold_dust, light_rays,
   energy_arcs, neon_rings. Particles avoid the lockup area; a soft contrast pool sits behind the lockup
   (dark behind bright lettering, light behind dark lettering).
3. lockup(): deterministic logo + wordmark layout from their alpha boxes (centered group, logo above,
   fixed gap, no overlap). Applied at execution time by creative_entrance_keyframes.

The Editor still inserts, times and orders every clip; layout and entrance curves of the lockup are rules.
"""
from __future__ import annotations

import base64
import shutil
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'art-finale-v1.1'
OCR_MODEL = 'gemini-2.5-flash'
IMAGE_MODEL = 'gemini-2.5-flash-image-preview'

# ------------------------------------------------------------------- themes --

THEMES = [
    # (name, query regex, lettering material, decoration); first match wins
    ('sports', r'sport|gym|fitness|run|basketball|boxing|lift|athlet|energy|power|intense|fast-paced',
     'heavy italic condensed athletic lettering in polished chrome with a thin {accent} neon edge glow', 'energy_arcs'),
    ('tech', r'tech|headphone|audio|launch|device|digital|precision',
     'clean geometric sans-serif lettering in brushed titanium with a crisp {accent} light edge', 'light_rays'),
    ('property', r'real estate|property|residence|home|living|architecture|interior',
     'refined widely spaced serif lettering in brushed champagne-gold metal', 'light_rays'),
    ('festive', r'new year|festive|celebrat|firework|spring festival|lunar|holiday|christmas',
     'elegant high-contrast serif lettering in polished 3D gold metal with a subtle bevel and warm glints', 'gold_dust'),
    ('music', r'music festival|festival|concert|band|stage|beat|dj',
     'bold rounded display lettering made of glowing {accent} neon tubes with a soft bloom', 'neon_rings'),
    ('wedding', r'wedding|bride|couple|forever|love|anniversary',
     'graceful refined serif lettering in rose-gold foil with fine hairline strokes', 'glints'),
    ('beauty', r'skincare|beauty|cosmetic|spa|petal|serum|glow',
     'airy thin luxury serif lettering in soft champagne-gold foil', 'glints'),
    ('travel', r'travel|explor|journey|adventure|mountain|coast|wander',
     'bold vintage expedition lettering in embossed warm brass with a subtle worn texture', 'light_rays'),
    ('photo', r'photo|studio|portfolio|camera|frame|design',
     'precise modern sans-serif lettering in matte silver with a fine light edge', 'glints'),
]
DEFAULT_THEME = ('brand', '', 'premium modern display lettering in polished metal with a fine {accent} edge light', 'glints')


DECORATION_BY_FAMILY = (
    (r'spark|glint|star|twinkl', 'glints'),
    (r'gold|confetti|dust|particle', 'gold_dust'),
    (r'ray|leak|flare|sun|haze|glow|beam', 'light_rays'),
    (r'arc|electric|lightning|energy|spark burst', 'energy_arcs'),
    (r'ring|wave|pulse|neon|sound', 'neon_rings'),
)
INTENSITY_SCALE = {'minimal': 0.55, 'moderate': 1.0, 'rich': 1.45}


def scheme_material(scheme, style):
    """11-08: lettering material from the art director's brand typography and the film look, instead of the
    THEMES keyword table. Returns None when no scheme is available."""
    if not scheme:
        return None
    brand = (scheme.get('typography') or {}).get('brand') or {}
    look = (style or {}).get('look', '')
    accent = color_name(hex_rgb(accent_color(style)))
    bits = [b for b in (brand.get('style'), scheme.get('style_name'), look) if b]
    return (f"lettering in the style of {brand.get('style', 'display')} type, finished to suit "
            f"{scheme.get('style_name', 'the film style')} ({look[:90]}), with a refined {accent} "
            f"accent treatment appropriate to that finish")


def scheme_decoration(scheme):
    """Decoration template + intensity from the director's decoration family."""
    if not scheme:
        return None, 1.0
    dec = scheme.get('decoration') or {}
    family = str(dec.get('family', '')).lower()
    kind = 'glints'
    for pattern, name in DECORATION_BY_FAMILY:
        if __import__('re').search(pattern, family):
            kind = name
            break
    return kind, INTENSITY_SCALE.get(dec.get('intensity'), 1.0)


def theme_for(query, style):
    text = f"{query} {(style or {}).get('look', '')}".lower()
    for name, pattern, material, decoration in THEMES:
        if re.search(pattern, text):
            return name, material, decoration
    return DEFAULT_THEME[0], DEFAULT_THEME[2], DEFAULT_THEME[3]


def hex_rgb(value):
    value = value.lstrip('#')
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def color_name(rgb):
    r, g, b = rgb
    names = {'gold': (212, 175, 55), 'red': (220, 40, 40), 'cyan': (0, 220, 255), 'teal': (0, 170, 170),
             'blue': (40, 90, 230), 'purple': (150, 70, 220), 'magenta': (230, 40, 200), 'pink': (240, 140, 180),
             'green': (60, 180, 90), 'orange': (250, 140, 30), 'white': (245, 245, 245), 'silver': (190, 195, 200)}
    return min(names, key=lambda n: sum((a - b) ** 2 for a, b in zip(names[n], rgb)))


def accent_color(style):
    palette = [c for c in (style or {}).get('palette', []) if isinstance(c, str) and len(c) == 7]
    brand = (style or {}).get('brand_color')
    candidates = ([brand] if isinstance(brand, str) and len(brand) == 7 else []) + palette
    # the most saturated candidate reads as the accent
    def sat(c):
        r, g, b = [x / 255 for x in hex_rgb(c)]
        return max(r, g, b) - min(r, g, b)
    return max(candidates, key=sat) if candidates else '#D4AF37'


KEYS = {'magenta': (255, 0, 255), 'green': (0, 255, 0), 'blue': (0, 0, 255)}


MATERIAL_TONES = {'gold': (212, 175, 55), 'brass': (181, 140, 70), 'rose': (200, 120, 110),
                  'champagne': (220, 200, 160), 'chrome': (200, 205, 210), 'titanium': (170, 175, 180),
                  'silver': (190, 195, 200)}


def key_for(style, material=''):
    palette = [hex_rgb(c) for c in (style or {}).get('palette', []) if isinstance(c, str) and len(c) == 7]
    palette.append(hex_rgb(accent_color(style)))
    palette += [tone for word, tone in MATERIAL_TONES.items() if word in material]
    ranked = sorted(KEYS, key=lambda k: -min(sum((a - b) ** 2 for a, b in zip(KEYS[k], p)) for p in palette))
    return ranked[0] if not ranked_all else ranked


ranked_all = False


def keys_for(style, material=''):
    global ranked_all
    ranked_all = True
    try:
        return key_for(style, material)
    finally:
        ranked_all = False


def split_brand(text):
    """'PULSE SPORTS' -> ('PULSE', 'SPORTS'): first word primary, remainder secondary sub-word."""
    words = text.split()
    if len(words) >= 2 and len(words[0]) >= 3:
        return words[0], ' '.join(words[1:])
    return text, ''


BACKDROP_CONTRAST_GUIDANCE = (
    'Color and legibility priority (takes precedence over the material and theme palette): '
    'the attached background reference is the FINAL compositing backdrop, for color/contrast context only. '
    'Do not reproduce its scenery or background in the output. Judge the central lower part where the '
    'wordmark will sit. Choose a main letter-body fill with a clearly different lightness from that region: '
    'dark ink on a light backdrop and light lettering on a dark backdrop. Keep both the letter bodies and '
    'their contours readable, including the smaller words. Avoid gold, champagne or pale brass lettering '
    'against sand/beige/cream, silver against light gray, and dark blue against a dark blue backdrop. '
    'When a theme color blends into the backdrop, use it only as a restrained accent; choose a contrasting '
    'body color instead (for example deep navy, charcoal or deep teal against warm pale sand). '
    'A thin contrasting outline is allowed; do not rely on metallic highlights or a large glow to provide '
    'legibility. Preserve the exact requested text and the flat solid key-color output background.'
)


def wordmark_prompt(text, style, material, key, secondary_text=None, contrast_guidance=None):
    primary, secondary = (text, secondary_text) if secondary_text else split_brand(text)
    text = f'{primary} {secondary}'.strip()
    accent = color_name(hex_rgb(accent_color(style)))
    material = material.format(accent=accent)
    layout = (f'The word "{primary}" is large and dominant; the words "{secondary}" are much smaller, widely '
              f'letter-spaced, centered directly below it.' if secondary else
              f'The text "{primary}" is set on one line.')
    return (f'Typographic logotype artwork that reads exactly "{text}" and nothing else. {layout} '
            f'Lettering style: {material}. Spell every letter exactly as given, keep the original letter case. '
            f'Centered, the lettering alone, filling about 70% of the image width, on a perfectly flat solid '
            f'pure {key} background with no gradient, no texture, no vignette, no cast shadow on the background, '
            f'no glow or light spill onto the background, no banner, ribbon, plate or box behind any words, '
            f'no additional words, no logo, no icon, no frame, no border.'
            + (' ' + contrast_guidance if contrast_guidance else ''))


# ------------------------------------------------------------- chroma key --

def _box_blur(a, r):
    """Separable box blur via cumulative sums (edge-normalised)."""
    def one(x, axis):
        c = np.cumsum(np.pad(x, [(r + 1, r) if i == axis else (0, 0) for i in range(x.ndim)], mode='edge'),
                      axis=axis)
        n = x.shape[axis]
        hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
        lo = np.take(c, np.arange(0, n), axis=axis)
        return (hi - lo) / (2 * r + 1)
    return one(one(a, 0), 1)


def _hue(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    return h, (mx - mn) / np.maximum(mx, 1e-6)


def chroma_key(source, target, pad=0.04):
    """Key a generated lettering image against a smooth (possibly non-flat) background field."""
    from PIL import Image
    image = np.asarray(Image.open(source).convert('RGB')).astype(np.float32)
    h, w, _ = image.shape
    border = np.concatenate([image[:8].reshape(-1, 3), image[-8:].reshape(-1, 3),
                             image[:, :8].reshape(-1, 3), image[:, -8:].reshape(-1, 3)])
    bg0 = np.median(border, axis=0)
    spread = float(np.percentile(np.linalg.norm(border - bg0, axis=1), 98))
    lo, hi = max(18.0, spread * 1.6), max(70.0, spread * 1.6 + 60)
    # Smooth background field: masked box blur of pixels that look like background (2 passes).
    field = np.broadcast_to(bg0, image.shape).copy()
    for _ in range(2 if spread >= 8 else 0):     # flat border -> constant key (keeps thin strokes)
        letters = (np.linalg.norm(image - field, axis=2) >= lo).astype(np.float32)
        letters = (_box_blur(letters, 6) > 0.01)            # dilate: keep strokes out of the field
        mask = (~letters).astype(np.float32)
        r = max(16, int(0.05 * max(w, h)))
        weight = _box_blur(mask, r)
        est = np.stack([_box_blur(image[..., k] * mask, r) for k in range(3)], -1) / np.maximum(weight[..., None], 1e-3)
        field = np.where(weight[..., None] > 0.05, est, field)
    distance = np.linalg.norm(image - field, axis=2)
    alpha = np.clip((distance - lo) / (hi - lo), 0, 1)
    a = alpha[..., None]
    rgb = np.clip(np.where(a > 0.02, (image - (1 - a) * field) / np.maximum(a, 0.02), 0), 0, 255)
    # Spill suppression: metal lettering reflects the key colour; desaturate key-hued pixels.
    bg_hue, bg_sat = _hue(bg0[None, None] / 255)
    hue, sat = _hue(rgb / 255)
    dh = np.abs((hue - bg_hue[0, 0] + 180) % 360 - 180)
    spill = (dh < 25) & (sat > 0.25) & (alpha > 0.05) if bg_sat[0, 0] > 0.3 else np.zeros_like(alpha, bool)
    keylike_raw = float((spill & (alpha > 0.5)).sum() / max((alpha > 0.5).sum(), 1))
    lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])[..., None]
    rgb = np.where(spill[..., None], lum + (rgb - lum) * 0.12, rgb)
    # Edge colour extension: anti-aliased edge pixels take the colour of nearby solid lettering, so no
    # key-coloured fringe survives on thin strokes (comp_14 11-05).
    solid = (alpha > 0.9).astype(np.float32)
    weight = _box_blur(solid, 3)
    bleed = np.stack([_box_blur(rgb[..., k] * solid, 3) for k in range(3)], -1) / np.maximum(weight[..., None], 1e-3)
    edge = (alpha <= 0.9) & (weight > 0.02)
    rgb = np.where(edge[..., None], bleed, rgb)
    ys, xs = np.nonzero(alpha > 0.5)
    if len(xs) == 0:
        raise ValueError('chroma key left no lettering')
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    touches = x0 <= 2 or y0 <= 2 or x1 >= w - 2 or y1 >= h - 2
    p = int(pad * max(x1 - x0, y1 - y0))
    x0, y0, x1, y1 = max(0, x0 - p), max(0, y0 - p), min(w, x1 + p), min(h, y1 + p)
    out = np.dstack([rgb, alpha * 255])[y0:y1, x0:x1].astype(np.uint8)
    Image.fromarray(out, 'RGBA').save(target)
    coverage = float((alpha > 0.5).mean())
    residue = float(((alpha > 0.05) & (alpha < 0.95)).mean())
    # Key-hued share of the lettering before spill suppression: large = an un-keyed blob (comp_09 11-05).
    keylike = keylike_raw
    return {'background_rgb': [round(float(v)) for v in bg0], 'border_spread': round(spread, 2),
            'field_range': round(float(np.ptp(field.reshape(-1, 3), axis=0).max()), 1),
            'coverage': round(coverage, 4), 'edge_fraction': round(residue, 4), 'keylike_fraction': round(keylike, 4),
            'touches_border': bool(touches), 'trimmed_size': [int(x1 - x0), int(y1 - y0)]}


# -------------------------------------------------------------------- OCR --

def normalize_text(value):
    return re.sub(r'[^0-9A-Z&]+', '', str(value).upper())


def ocr(path):
    sys.path.insert(0, str(ROOT / 'asset_library'))
    import generate
    from PIL import Image
    import io
    image = Image.open(path).convert('RGBA')
    flat = Image.new('RGB', image.size, (128, 128, 128))
    flat.paste(image, mask=image.getchannel('A'))
    buffer = io.BytesIO()
    flat.save(buffer, 'PNG')
    body = {"contents": [{"role": "user", "parts": [
        {"text": "This is lettering artwork cut out and placed on a plain mid-gray background. "
                 "1) Transcribe every piece of text visible exactly, preserving letter case. "
                 "2) Does any letter look malformed or misspelled? "
                 "3) Is the lettering cleanly isolated, with NO leftover colored background patch, blotch, smear, "
                 "box, rectangular plate, ribbon, banner, panel, halo or strong colored fringe around or behind any part "
                 "of it? Every word must stand directly on the gray. (Glow that belongs to the lettering style "
                 "itself is fine.) "
                 "Reply with JSON {\"text\": string, \"malformed\": boolean, \"clean\": boolean, \"issue\": string}."},
        {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(buffer.getvalue()).decode()}}]}],
        "generationConfig": {"responseMimeType": "application/json"}}
    url = generate.BASE.removesuffix('/v1') + f'/gemini/v1beta/models/{OCR_MODEL}:generateContent'
    for wait in (0, 10, 30, 60, 90, 120):
        time.sleep(wait)
        response = generate._session().post(url, headers={'Authorization': f'Bearer {generate._key()}'},
                                            json=body, timeout=120)
        if response.status_code not in (429, 500, 502, 503, 504):
            break
    response.raise_for_status()
    text = response.json()['candidates'][0]['content']['parts'][0]['text']
    return json.loads(text)


def make_wordmark(text, style, query, out_dir, attempts=5, secondary=None, backdrop_luminance=None,
                  scheme=None, backdrop_reference=None):
    """Returns (prepared_dict or None, receipt). `secondary` (e.g. a tagline) becomes the small second line."""
    sys.path.insert(0, str(ROOT / 'asset_library'))
    import generate
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    theme, material, _ = theme_for(query, style)
    directed = scheme_material(scheme, style)
    if directed:
        theme, material = (scheme.get('style_id') or theme), directed
    if backdrop_luminance is not None and backdrop_luminance >= 0.7:
        # Light lettering on a cream / white end card washes out (comp_01, comp_14 11-05).
        material += (', rendered in a deep, rich, darker tone with a thin dark outline so it reads clearly '
                     'on a very light, cream-coloured background')
        out_dir = Path(out_dir).with_name(Path(out_dir).name + '_deep')
        out_dir.mkdir(parents=True, exist_ok=True)
    key = key_for(style, material)
    guidance = BACKDROP_CONTRAST_GUIDANCE if backdrop_reference is not None else None
    prompt = wordmark_prompt(text, style, material, key, secondary, contrast_guidance=guidance)
    full = f'{text} {secondary}'.strip() if secondary else text
    receipt = {'version': VERSION, 'text': text, 'theme': theme, 'key': key, 'prompt': prompt, 'attempts': [],
               'backdrop_luminance': backdrop_luminance}
    if backdrop_reference is not None:
        backdrop_reference = Path(backdrop_reference)
        receipt.update(color_prompt_version='background-contrast-v1', background_reference={
            'path': str(backdrop_reference), 'sha256': hashlib.sha256(backdrop_reference.read_bytes()).hexdigest()})
    ranked = keys_for(style, material)
    for attempt in range(1, attempts + 1):
        if attempt == 4 and len(ranked) > 1:
            # Same key colour failed three times: switch to the second-best key (comp_14 11-05 pink fringe).
            key = ranked[1]
            receipt['key_switched_to'] = key
            prompt = wordmark_prompt(text, style, material, key, secondary, contrast_guidance=guidance)
        raw = out_dir / f'wordmark_raw_{attempt}.png'
        cut = out_dir / f'wordmark_{attempt}.png'
        record = {'attempt': attempt}
        try:
            if not raw.is_file() or json.loads((out_dir / 'raw_keys.json').read_text() if (out_dir / 'raw_keys.json').is_file() else '{}').get(raw.name) != key:
                generate.generate_image(prompt, model=IMAGE_MODEL, out_path=str(raw), aspect_ratio='16:9',
                    reference_images=[str(backdrop_reference)] if backdrop_reference is not None else None)
                keys = json.loads((out_dir / 'raw_keys.json').read_text()) if (out_dir / 'raw_keys.json').is_file() else {}
                keys[raw.name] = key
                (out_dir / 'raw_keys.json').write_text(json.dumps(keys))
            record['key'] = chroma_key(raw, cut)
            read = ocr(cut)
            record['ocr'] = read
            ok_text = normalize_text(read.get('text')) == normalize_text(full)
            k = record['key']
            ok_shape = (not k['touches_border'] and 0.01 <= k['coverage'] <= 0.45
                        and k['edge_fraction'] <= 0.10 and k['keylike_fraction'] <= 0.30)
            clean = read.get('clean') is not False
            record['accepted'] = bool(ok_text and ok_shape and clean and not read.get('malformed'))
            if not record['accepted']:
                record['reason'] = ('spelling' if not ok_text else 'malformed' if read.get('malformed') else
                                    'not clean: ' + str(read.get('issue'))[:120] if not clean else 'shape')
        except Exception as error:  # noqa: BLE001 - recorded, next attempt
            record.update(accepted=False, reason=f'{type(error).__name__}: {str(error)[:300]}')
        receipt['attempts'].append(record)
        if record['accepted']:
            from PIL import Image
            # A name ending in digits next to sibling attempts is read as an image SEQUENCE by the renderer
            # (11-05: wordmark_1.png + wordmark_2..4.png played 4 frames, then the wordmark vanished).
            final = out_dir / 'brand_wordmark_final.png'
            shutil.copy2(cut, final)
            cut = final
            with Image.open(cut) as image:
                w, h = image.size
                alpha = np.asarray(image.getchannel('A'))
            transparent = float((alpha == 0).mean())
            prepared = {
                'path': str(cut),
                'caption': (f'A stylized typographic wordmark artwork reading exactly "{full}" '
                            f'({material.format(accent=color_name(hex_rgb(accent_color(style))))}), '
                            f'centered on a transparent background. Measured alpha evidence: this RGBA source '
                            f'contains transparent pixels ({transparent:.1%} of the canvas) and opaque lettering '
                            f'pixels. Composite using its alpha; RGB colors in fully transparent pixels are not a '
                            f'visible background.'),
                'source_metadata': {'width': w, 'height': h, 'alpha': {
                    'alpha_min': int(alpha.min()), 'alpha_max': int(alpha.max()),
                    'transparent_fraction': transparent, 'visible_fraction': float((alpha > 127).mean())},
                    'art_wordmark': {'version': VERSION, 'text': full, 'theme': theme}}}
            receipt['accepted_attempt'] = attempt
            return prepared, receipt
        prompt = wordmark_prompt(text, style, material, key, secondary, contrast_guidance=guidance) + (
            f' Previous attempt was rejected ({record.get("reason")}); make the letters exactly "{full}" '
            f'on a perfectly flat background.')
    return None, receipt


def lettering_luminance(path):
    from PIL import Image
    image = np.asarray(Image.open(path).convert('RGBA')).astype(np.float32) / 255
    mask = image[..., 3] > 0.6
    if not mask.any():
        return 0.5
    rgb = image[..., :3][mask]
    return float((0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]).mean())


# ------------------------------------------------------------- decoration --

DESCRIPTIONS = {
    'glints': 'softly twinkling four-point star glints around the frame edges with a faint central glow',
    'gold_dust': 'fine warm gold dust particles drifting upward with soft bokeh and a few twinkling glints',
    'light_rays': 'soft volumetric light rays falling from the top of the frame with slowly drifting motes',
    'energy_arcs': 'flickering electric energy arcs and sparks along the left and right sides of the frame',
    'neon_rings': 'soft neon soundwave rings slowly expanding from the center of the frame',
}
LOCKUP_BOX = (0.27, 0.22, 0.73, 0.74)  # x0, y0, x1, y1 kept clear of particles


def _sprite_star(size):
    r = np.linspace(-1, 1, size)
    x, y = np.meshgrid(r, r)
    core = np.exp(-(x ** 2 + y ** 2) / 0.004)
    cross = np.exp(-(y ** 2) / 0.0015) * np.exp(-(x ** 2) / 0.35) + np.exp(-(x ** 2) / 0.0015) * np.exp(-(y ** 2) / 0.35)
    halo = 0.35 * np.exp(-(x ** 2 + y ** 2) / 0.05)
    return np.clip(core + 0.8 * cross + halo, 0, 1)


def _sprite_disc(size, softness=0.25):
    r = np.linspace(-1, 1, size)
    x, y = np.meshgrid(r, r)
    d = np.sqrt(x ** 2 + y ** 2)
    return np.clip((1 - d) / softness, 0, 1) ** 1.5


def _sprite_soft(size, sigma):
    r = np.linspace(-1, 1, size)
    x, y = np.meshgrid(r, r)
    return np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2)) * (x ** 2 + y ** 2 <= 1)


def _stamp(layer, sprite, cx, cy, gain):
    h, w = layer.shape
    s = sprite.shape[0]
    x0, y0 = int(cx - s / 2), int(cy - s / 2)
    xs, ys = max(0, x0), max(0, y0)
    xe, ye = min(w, x0 + s), min(h, y0 + s)
    if xe <= xs or ye <= ys:
        return
    layer[ys:ye, xs:xe] += gain * sprite[ys - y0:ye - y0, xs - x0:xe - x0]


def _outside_lockup(rng, n, margin=0.0):
    points = []
    while len(points) < n:
        x, y = rng.random(), rng.random()
        x0, y0, x1, y1 = LOCKUP_BOX
        if x0 - margin < x < x1 + margin and y0 - margin < y < y1 + margin:
            continue
        points.append((x, y))
    return np.array(points)


def _bolt(rng, start, end, depth=5, jitter=0.18):
    points = [np.array(start, float), np.array(end, float)]
    for _ in range(depth):
        new = [points[0]]
        for a, b in zip(points, points[1:]):
            mid = (a + b) / 2
            normal = np.array([-(b - a)[1], (b - a)[0]])
            mid = mid + normal * rng.normal(0, jitter)
            new += [mid, b]
        points = new
        jitter *= 0.55
    return points


def render_decoration(kind, out_path, *, seconds, fps=24, palette=None, pool='dark', pool_strength=1.0, seed=7,
                      width=1920, height=1080):
    from PIL import Image, ImageDraw, ImageFilter
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    palette = palette or ['#FFFFFF', '#FFD27A']
    key = hashlib.sha256(json.dumps([VERSION, kind, seconds, fps, palette, pool, pool_strength, seed]).encode()).hexdigest()[:16]
    receipt = out_path.with_suffix('.deco.json')
    if out_path.is_file() and receipt.is_file() and json.loads(receipt.read_text()).get('key') == key:
        return json.loads(receipt.read_text())['prepared']
    W, H = width // 2, height // 2
    rng = np.random.default_rng(seed)
    colors = [np.array(hex_rgb(c), np.float32) / 255 for c in palette]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = 0.5 * W, 0.48 * H
    pool_mask = np.exp(-(((xx - cx) / (0.30 * W)) ** 2 + ((yy - cy) / (0.30 * H)) ** 2))
    pool_alpha = (0.42 if pool == 'dark' else 0.22) * pool_strength * pool_mask
    pool_rgb = np.zeros(3, np.float32) if pool == 'dark' else np.array([1.0, 0.97, 0.92], np.float32)
    frames = int(round(seconds * fps))
    star = _sprite_star(31)
    disc = _sprite_soft(13, 0.45)      # dust / bokeh dot
    mote = _sprite_soft(7, 0.5)        # tiny mote
    big = _sprite_soft(61, 0.55)
    n_glints = {'glints': 46, 'gold_dust': 18, 'light_rays': 10, 'energy_arcs': 14, 'neon_rings': 22}[kind]
    gp = _outside_lockup(rng, n_glints, 0.02)
    gphase, gfreq = rng.random(n_glints), 0.35 + 0.5 * rng.random(n_glints)
    gsize = 0.5 + rng.random(n_glints)
    if kind == 'gold_dust':
        dust = rng.random((260, 2))
        dspeed, dsize = 0.03 + 0.05 * rng.random(260), rng.random(260)
        bokeh = _outside_lockup(rng, 14, 0.0)
    if kind == 'light_rays':
        motes = rng.random((90, 2))
        angles = rng.uniform(-0.55, 0.55, 9)
        widths = rng.uniform(0.02, 0.06, 9)
    if kind == 'energy_arcs':
        events = []
        t = 0.15
        while t < seconds:
            side = rng.integers(0, 2)
            x = 0.05 + 0.14 * rng.random() if side == 0 else 0.81 + 0.14 * rng.random()
            events.append((t, 0.14 + 0.08 * rng.random(), (x, 0.05 + 0.3 * rng.random()),
                           (x + rng.normal(0, 0.05), 0.6 + 0.35 * rng.random()), int(rng.integers(0, 10 ** 6))))
            t += 0.22 + 0.35 * rng.random()
    proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgba',
                             '-s', f'{W}x{H}', '-r', str(fps), '-i', '-', '-vf', f'scale={width}:{height}:flags=bicubic',
                             '-c:v', 'prores_ks', '-profile:v', '4444', '-pix_fmt', 'yuva444p10le',
                             '-alpha_bits', '16', str(out_path)], stdin=subprocess.PIPE)
    transparent_mid = None
    for i in range(frames):
        t = i / fps
        fade = min(1.0, t / 0.6, (seconds - t) / 0.3 if seconds - t < 0.3 else 1.0)
        light = np.zeros((H, W), np.float32)
        tint = np.zeros((H, W, 3), np.float32)

        def add(layer, color):
            nonlocal light, tint
            light += layer
            tint += layer[..., None] * color

        glow = np.zeros((H, W), np.float32)
        for k, (px, py) in enumerate(gp):
            v = max(0.0, math.sin(2 * math.pi * (gfreq[k] * t + gphase[k]))) ** 4
            if v > 0.01:
                _stamp(glow, star, px * W, py * H + (-6 * t), 0.9 * v * gsize[k])
        add(glow, colors[0])
        if kind == 'gold_dust':
            layer = np.zeros((H, W), np.float32)
            for k in range(len(dust)):
                x = (dust[k, 0] + 0.01 * math.sin(2 * t + k)) * W
                y = ((dust[k, 1] - dspeed[k] * t) % 1.0) * H
                if LOCKUP_BOX[0] * W < x < LOCKUP_BOX[2] * W and LOCKUP_BOX[1] * H < y < LOCKUP_BOX[3] * H:
                    continue
                _stamp(layer, disc if dsize[k] > 0.8 else mote, x, y, 0.35 + 0.4 * dsize[k])
            for k, (px, py) in enumerate(bokeh):
                _stamp(layer, big, px * W, (py - 0.01 * t) * H, 0.10)
            add(layer, colors[min(1, len(colors) - 1)])
        if kind == 'light_rays':
            ray = np.zeros((H, W), np.float32)
            ox, oy = 0.5 * W, -0.25 * H
            theta = np.arctan2(xx - ox, yy - oy)
            for k in range(len(angles)):
                a = angles[k] + 0.04 * math.sin(0.5 * t + k)
                ray += np.exp(-((theta - a) / widths[k]) ** 2) * (0.5 + 0.5 * math.sin(0.8 * t + 2 * k))
            ray *= np.clip(1 - yy / (0.95 * H), 0, 1) ** 1.5 * 0.22
            layer = ray
            mote_layer = np.zeros((H, W), np.float32)
            for k in range(len(motes)):
                x = (motes[k, 0] + 0.008 * t) % 1.0 * W
                y = (motes[k, 1] + 0.012 * math.sin(t + k)) * H
                _stamp(mote_layer, mote, x, y, 0.3)
            add(layer + mote_layer, colors[min(1, len(colors) - 1)])
        if kind == 'energy_arcs':
            canvas = Image.new('L', (W, H), 0)
            draw = ImageDraw.Draw(canvas)
            for start, life, a, b, s in events:
                if start <= t < start + life:
                    v = 1 - (t - start) / life
                    pts = _bolt(np.random.default_rng(s + int((t - start) * 30)), a, b)
                    draw.line([(p[0] * W, p[1] * H) for p in pts], fill=int(255 * v), width=2)
            arc = np.asarray(canvas, np.float32) / 255
            soft = np.asarray(canvas.filter(ImageFilter.GaussianBlur(6)), np.float32) / 255
            add(np.clip(arc + 2.5 * soft, 0, 1), colors[min(1, len(colors) - 1)])
        if kind == 'neon_rings':
            d = np.sqrt(((xx - cx) / W) ** 2 + ((yy - cy) / W) ** 2)
            rings = np.zeros((H, W), np.float32)
            for k in range(4):
                r = ((t / 1.8 + k / 4) % 1.0)
                radius = 0.22 + 0.5 * r
                rings += np.exp(-((d - radius) / 0.006) ** 2) * (1 - r) ** 1.5
            rings *= np.clip((d - 0.2) / 0.05, 0, 1) * 0.32
            add(rings, colors[min(1, len(colors) - 1)])
        a_l = np.clip(light, 0, 1) * fade
        color = np.where(light[..., None] > 1e-4, tint / np.maximum(light[..., None], 1e-4), 0)
        a_d = pool_alpha * fade
        a = a_l + a_d * (1 - a_l)
        rgb = (color * a_l[..., None] + pool_rgb * (a_d * (1 - a_l))[..., None]) / np.maximum(a[..., None], 1e-4)
        frame = np.dstack([np.clip(rgb, 0, 1) * 255, np.clip(a, 0, 1) * 255]).astype(np.uint8)
        if i == frames // 2:
            transparent_mid = float((frame[..., 3] == 0).mean())
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError('decoration encode failed')
    caption = (f'A {seconds:g}-second, {width}x{height} transparent overlay of {DESCRIPTIONS[kind]}, keeping the '
               f'center of the frame clear. Measured alpha evidence: this RGBA source contains transparent and '
               f'semi-transparent pixels ({transparent_mid:.1%} fully transparent). Composite using its alpha with '
               f'a Normal blend; RGB colors in fully transparent pixels are not a visible background.')
    prepared = {'path': str(out_path), 'caption': caption, 'duration_seconds': float(seconds),
                'source_metadata': {'width': width, 'height': height,
                                    'decoration': {'template': kind, 'version': VERSION, 'palette': palette,
                                                   'pool': pool, 'pool_strength': pool_strength, 'seed': seed}}}
    receipt.write_text(json.dumps({'key': key, 'prepared': prepared}, indent=1))
    return prepared


def media_frame(path, fraction=.5, size=(192,108)):
    """Read an image or an actual video frame for luminance/visibility measurement."""
    from PIL import Image, UnidentifiedImageError
    try:
        return Image.open(path).convert('RGB').resize(size)
    except (UnidentifiedImageError,OSError):
        duration=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration',
            '-of','csv=p=0',str(path)],timeout=60))
        seconds=max(0.,min(duration-.01,duration*fraction))
        raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-threads','1','-ss',str(seconds),
            '-i',str(path),'-frames:v','1','-vf',f'scale={size[0]}:{size[1]}','-pix_fmt','rgb24',
            '-threads','1','-f','rawvideo','-'],timeout=90)
        if len(raw)!=size[0]*size[1]*3:raise ValueError('Video background frame could not be decoded')
        return Image.frombytes('RGB',size,raw)


def image_luminance(path, box=None):
    image=media_frame(path)
    rgb=np.asarray(image,np.float32)/255
    if box:
        x0,y0,x1,y1=box
        rgb=rgb[int(y0*108):int(y1*108),int(x0*192):int(x1*192)]
    return float((.2126*rgb[...,0]+.7152*rgb[...,1]+.0722*rgb[...,2]).mean())



def contrast_pool(mark_path, backdrop_path):
    """Pool direction/strength from lettering vs backdrop-centre luminance (WCAG-style ratio)."""
    letter = lettering_luminance(mark_path)
    back = image_luminance(backdrop_path, (0.3, 0.3, 0.7, 0.75)) if backdrop_path else 0.2
    ratio = (max(letter, back) + 0.05) / (min(letter, back) + 0.05)
    pool = 'dark' if letter >= 0.45 else 'light'     # always oppose the lettering's own tone
    strength = 0.0 if ratio >= 4.0 else 0.5 if ratio >= 2.5 else 1.0
    if back >= 0.55:
        # A dark pool on a bright backdrop reads as a grey smudge (comp_14 11-05); use the lettering's own
        # separation shadow instead.
        strength = 0.0
    return pool, strength, {'lettering_luminance': round(letter, 3), 'backdrop_luminance': round(back, 3),
                            'ratio': round(ratio, 2)}


def add_separation(path, mode, target):
    """Soft drop shadow ('dark') or outer glow ('glow') under the lettering, for low-contrast backdrops
    (comp_01 11-05: rose-gold lettering on a cream backdrop, ratio 1.14)."""
    from PIL import Image, ImageFilter
    image = Image.open(path).convert('RGBA')
    w, h = image.size
    pad = int(0.08 * max(w, h))
    canvas = Image.new('RGBA', (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    alpha = image.getchannel('A')
    shade = Image.new('L', canvas.size, 0)
    offset = (pad, pad + int(0.012 * h)) if mode == 'dark' else (pad, pad)
    shade.paste(alpha, offset)
    shade = shade.filter(ImageFilter.GaussianBlur(max(4, int(0.018 * max(w, h)))))
    strength = 0.62 if mode == 'dark' else 0.55
    shade = shade.point(lambda v: int(v * strength))
    color = (28, 18, 22) if mode == 'dark' else (255, 250, 240)
    layer = Image.new('RGBA', canvas.size, color + (0,))
    layer.putalpha(shade)
    canvas.alpha_composite(layer)
    canvas.alpha_composite(image, (pad, pad))
    canvas.save(target)
    return {'mode': mode, 'strength': strength, 'size': list(canvas.size)}


SUPPORT_KINDS = (
    (r'band|panel|block|field', 'band'),
    (r'hairline|rule|line|divider|underline|stroke', 'rule'),
    (r'frame|border|bracket', 'frame'),
)


def render_support(what, palette, out_path, width=1920, height=1080):
    """Flat RGBA artwork for a director-chosen supporting graphic. The model decides whether to add one and
    where it goes; this only draws the plain object it named (rule / band / frame). 11-08."""
    from PIL import Image, ImageDraw
    import re as _re
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kind = 'rule'
    for pattern, name in SUPPORT_KINDS:
        if _re.search(pattern, str(what), _re.I):
            kind = name
            break
    colours = [c for c in (palette or []) if isinstance(c, str) and len(c) == 7] or ['#FFFFFF']
    named = next((c for c in colours if color_name(hex_rgb(c)) in str(what).lower()), None)
    colour = hex_rgb(named or colours[-1])
    # PAD_CANVAS: the renderer rejects media with |aspect| >= 200, and a tight hairline crop is 240:1.
    # Draw on a padded canvas so the artwork keeps a sane aspect and the Editor gets a usable box.
    if kind == 'rule':
        cw, ch = width, max(96, int(height * 0.09))
        image = Image.new('RGBA', (cw, ch), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        t = max(2, int(height * 0.004))
        draw.rectangle([0, ch // 2 - t // 2, cw, ch // 2 + t // 2], fill=colour + (235,))
    elif kind == 'band':
        cw, ch = width, max(160, int(height * 0.18))
        image = Image.new('RGBA', (cw, ch), (0, 0, 0, 0))
        ImageDraw.Draw(image).rectangle([0, 0, cw, ch], fill=colour + (190,))
    else:
        cw, ch = width, height
        image = Image.new('RGBA', (cw, ch), (0, 0, 0, 0))
        t = max(2, int(height * 0.004))
        ImageDraw.Draw(image).rectangle([t, t, cw - t, ch - t], outline=colour + (225,), width=t)
    image.save(out_path)
    with Image.open(out_path) as done:
        w, h = done.size
        alpha = np.asarray(done.convert('RGBA').getchannel('A'))
    transparent = float((alpha == 0).mean())
    return {'path': str(out_path),
            'caption': (f'A plain {kind} graphic ({what}) in a single flat colour on a transparent '
                        f'background, with no text, letters or icons. Measured alpha evidence: this RGBA '
                        f'source contains transparent pixels ({transparent:.1%} of the canvas) and opaque '
                        f'graphic pixels. Composite using its alpha with a Normal blend.'),
            'source_metadata': {'width': w, 'height': h, 'support': {'kind': kind, 'what': what,
                                                                      'colour': named or colours[-1]}}}


def decoration_palette(kind, style):
    accent = accent_color(style)
    if kind in ('gold_dust',):
        return ['#FFF4D6', '#F2C35B']
    if kind == 'glints':
        return ['#FFFFFF', '#FFE9C2']
    if kind == 'light_rays':
        return ['#FFFFFF', '#FFF1D8']
    return ['#FFFFFF', accent]


# ---------------------------------------------------------------- lockup --

LOGO_VISIBLE_H, LOGO_VISIBLE_W = 0.28, 0.32
MARK_VISIBLE_W, MARK_VISIBLE_H = 0.52, 0.25
GAP, GROUP_CY = 0.035, 0.48


def alpha_box_px(path):
    from PIL import Image
    with Image.open(path) as image:
        w, h = image.size
        if 'A' not in image.getbands():
            return (0, 0, 1, 1), (w, h)
        box = image.getchannel('A').point(lambda a: 255 if a > 24 else 0).getbbox()
    if not box:
        return (0, 0, 1, 1), (w, h)
    return (box[0] / w, box[1] / h, box[2] / w, box[3] / h), (w, h)


def placement(path, visible_w, visible_h, top):
    """Clip size/position so the alpha box is visible_w x visible_h (canvas fractions, aspect kept), top at `top`."""
    (l, t, r, b), (w, h) = alpha_box_px(path)
    aspect = (w / h) * (1080 / 1920)          # canvas-fraction width per unit canvas-fraction height
    box_aspect = (r - l) / (b - t) * aspect   # visible box width / height in canvas fractions
    vis_h = min(visible_h, visible_w / box_aspect)
    size_h = vis_h / (b - t)
    size_w = size_h * aspect
    vis_w = size_w * (r - l)
    cx = 0.5 - size_w * ((l + r) / 2 - 0.5)
    cy_vis = top + vis_h / 2
    cy = cy_vis - size_h * ((t + b) / 2 - 0.5)
    return {'position': [round(cx, 4), round(cy, 4)], 'size': [round(size_w, 4), round(size_h, 4)],
            'visible': [round(vis_w, 4), round(vis_h, 4)], 'top': round(top, 4)}


MIN_LOGO_VISIBLE_W, MAX_LOGO_VISIBLE_EXTENT = 0.05, 0.85

def lockup(logo_path, mark_path):
    """{'logo': placement|None, 'mark': placement} for a centered logo-over-wordmark group."""
    mark_probe = placement(mark_path, MARK_VISIBLE_W, MARK_VISIBLE_H, 0)
    if logo_path is None:
        return {'logo': None, 'mark': placement(mark_path, MARK_VISIBLE_W, MARK_VISIBLE_H,
                                                GROUP_CY - mark_probe['visible'][1] / 2)}
    logo_h = LOGO_VISIBLE_H
    logo_probe = placement(logo_path, LOGO_VISIBLE_W, logo_h, 0)
    narrow = logo_probe['visible'][0] < MIN_LOGO_VISIBLE_W
    if narrow:
        # A tall, slender symbol can satisfy the usual height cap while becoming
        # illegibly narrow. Preserve its alpha aspect and meet the SAME minimum
        # width that film acceptance requires; do not stretch or replace artwork.
        (l, t, r, b), (w, h) = alpha_box_px(logo_path)
        visible_aspect = ((r - l) * w) / ((b - t) * h) * (1080 / 1920)
        # placement emits four decimals: one unit prevents rounding below the gate.
        logo_h = (MIN_LOGO_VISIBLE_W + 1e-4) / visible_aspect
        logo_probe = placement(logo_path, LOGO_VISIBLE_W, logo_h, 0)
        total = logo_probe['visible'][1] + GAP + mark_probe['visible'][1]
        if (logo_probe['visible'][1] > MAX_LOGO_VISIBLE_EXTENT or
                logo_probe['visible'][0] < MIN_LOGO_VISIBLE_W or
                total > 2 * min(GROUP_CY, 1 - GROUP_CY)):
            raise ValueError('Narrow logo cannot meet visible-width and stacked-group bounds; replan the initial finale')
    total = logo_probe['visible'][1] + GAP + mark_probe['visible'][1]
    top = GROUP_CY - total / 2
    result = {'logo': placement(logo_path, LOGO_VISIBLE_W, logo_h, top),
              'mark': placement(mark_path, MARK_VISIBLE_W, MARK_VISIBLE_H, top + logo_probe['visible'][1] + GAP)}
    if narrow:
        result['logo_sizing'] = {'reason': 'Meet existing minimum visible width while preserving alpha aspect',
                                 'minimum_visible_width': MIN_LOGO_VISIBLE_W,
                                 'logo_height_limit': logo_h, 'group_bounds': [top, top + total]}
    return result

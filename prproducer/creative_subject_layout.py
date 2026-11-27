"""Fine-grained subject layout of a scene plate (2026-11-09).

The material captions say WHAT a plate shows ("a couple walking on a beach at sunset") but not WHERE things
are, so title placement was decided blind and titles landed on faces, products and the key action. This
annotates, per prepared plate, from frames of the exact clip the film uses:
- subjects: every person / face / product / key action with a box over the clip (union of where it goes),
  importance (primary | secondary) and whether it moves;
- per-region suitability for a headline among the title regions, with the reason;
- measured (not model-judged) luminance and texture of each region, so colour can be checked numerically.
The planning model looks at the frames; boxes are checked against the frame bounds; luminance and texture are
computed from pixels.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

REGIONS = {   # box of the area a headline would occupy in that region (canvas fractions)
    'upper-left': (0.05, 0.08, 0.55, 0.30),
    'upper-right': (0.45, 0.08, 0.95, 0.30),
    'center': (0.20, 0.38, 0.80, 0.62),
    'lower-left': (0.05, 0.68, 0.55, 0.92),
    'lower-center': (0.20, 0.68, 0.80, 0.92),
    'lower-right': (0.45, 0.68, 0.95, 0.92),
}
FRAMES = (0.15, 0.4, 0.65, 0.9)
MODEL = 'gpt-6.1-sol-coding'   # the PTU deployment returned 402 (no quota) on 11-09
PROMPT = '''You annotate the spatial layout of one video clip for a title designer. You see frames sampled at
15 %, 40 %, 65 % and 90 % of the clip, in order. Coordinates are canvas fractions: x from 0 (left) to 1
(right), y from 0 (top) to 1 (bottom).

1. subjects: every person, face, animal, product, logo-like object or key action a viewer looks at.
   For each give label (short), importance ("primary" = what the shot is about, "secondary" = also notable),
   moves (true if it changes position across the frames), and box [x0, y0, x1, y1] = the union of where it is
   across ALL frames (a moving subject gets the whole area it sweeps). Faces: give a separate subject
   "face of <who>" with a tight box, importance primary. Be precise; do not return the whole frame unless the
   subject really fills it. At most 6 subjects.
2. regions: for each of the six title regions below, rate whether a one-line headline placed there would
   cover a subject or sit on a busy / high-motion area. rating: "good" (clear, calm area), "ok" (minor
   overlap with secondary content or some texture), "bad" (covers a primary subject or a face, or very busy).
   Give a reason of at most 15 words.
   Regions (headline area): upper-left [0.05,0.08,0.55,0.30], upper-right [0.45,0.08,0.95,0.30],
   center [0.20,0.38,0.80,0.62], lower-left [0.05,0.68,0.55,0.92], lower-center [0.20,0.68,0.80,0.92],
   lower-right [0.45,0.68,0.95,0.92].
3. empty_area: one short sentence naming where the clip's calm, empty area is.

Return only JSON:
{"subjects": [{"label": str, "importance": "primary"|"secondary", "moves": bool, "box": [x0,y0,x1,y1]}],
 "regions": {"upper-left": {"rating": str, "reason": str}, ... all six ...},
 "empty_area": str}'''


def frames(path, directory, kind):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if kind == 'image' or str(path).lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
        out = directory / 'f0.jpg'
        Image.open(path).convert('RGB').resize((640, 360)).save(out, quality=88)
        return [out]
    d = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of',
                                       'csv=p=0', str(path)], timeout=60))
    outs = []
    for i, f in enumerate(FRAMES):
        out = directory / f'f{i}.jpg'
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-ss', f'{max(0.0, d * f):.3f}', '-i', str(path),
                        '-frames:v', '1', '-vf', 'scale=640:360', '-q:v', '3', str(out)],
                       capture_output=True, timeout=60)
        if out.is_file() and out.stat().st_size > 1000:
            outs.append(out)
    if not outs:
        raise ValueError(f'no frames decoded from {path}')
    return outs


def lum(rgb):
    c = rgb / 255.0
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def measure(paths):
    """Per region: median relative luminance (0..1) across frames, 90th percentile, and edge texture."""
    stats = {r: {'lum': [], 'lum_p90': [], 'texture': []} for r in REGIONS}
    for p in paths:
        a = np.asarray(Image.open(p).convert('RGB'), dtype=float)
        h, w = a.shape[:2]
        L = lum(a)
        g = np.abs(np.diff(L, axis=1))[:-1, :] + np.abs(np.diff(L, axis=0))[:, :-1]
        for r, (x0, y0, x1, y1) in REGIONS.items():
            sl = (slice(int(y0 * h), int(y1 * h)), slice(int(x0 * w), int(x1 * w)))
            stats[r]['lum'].append(float(np.median(L[sl])))
            stats[r]['lum_p90'].append(float(np.percentile(L[sl], 90)))
            stats[r]['texture'].append(float(g[sl].mean()))
    return {r: {'luminance': round(float(np.median(v['lum'])), 4),
                'luminance_p90': round(float(max(v['lum_p90'])), 4),
                'texture': round(float(np.mean(v['texture'])), 4)} for r, v in stats.items()}


def validate(v):
    e = []
    if not isinstance(v, dict) or not isinstance(v.get('subjects'), list) or not isinstance(v.get('regions'), dict):
        return ['need subjects list and regions object']
    for s in v['subjects']:
        b = s.get('box')
        if not (isinstance(b, list) and len(b) == 4 and all(isinstance(x, (int, float)) for x in b)
                and 0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1):
            e.append(f'subject {s.get("label")}: box must be [x0,y0,x1,y1] within 0..1 with x0<x1, y0<y1')
        if s.get('importance') not in ('primary', 'secondary'):
            e.append(f'subject {s.get("label")}: importance must be primary or secondary')
    for r in REGIONS:
        if (v['regions'].get(r) or {}).get('rating') not in ('good', 'ok', 'bad'):
            e.append(f'region {r}: rating must be good, ok or bad')
    return e


def annotate(path, kind, directory, caption=''):
    """Cached at directory/subject_layout.json."""
    from prproducer.creative_asset_grounding import ask
    from prproducer.creative_visual_selection import image_url
    import os
    directory = Path(directory)
    cached = directory / 'subject_layout.json'
    if cached.is_file():
        value = json.loads(cached.read_text())
        if not validate(value) and value.get('source') == str(path):
            return value
    shots = frames(path, directory / 'frames', kind)
    media = [{'type': 'image_url', 'image_url': {'url': image_url(p, 640, 85)}} for p in shots]
    payload = {'material_caption': caption[:600], 'frame_count': len(shots)}
    previous = os.environ.get('CREATIVE_REVIEW_MODEL')
    os.environ['CREATIVE_REVIEW_MODEL'] = MODEL
    last = None
    try:
        for attempt in range(3):
            try:
                value = ask(PROMPT, payload if last is None else {**payload, 'previous_error': last}, media=media,
                            diagnostic_dir=directory / f'attempt_{attempt + 1}')
            except Exception as exc:
                last = f'{type(exc).__name__}: {str(exc)[:200]}'
                continue
            errors = validate(value)
            if not errors:
                break
            last = '; '.join(errors)
        else:
            raise ValueError(f'subject layout annotation failed: {last}')
    finally:
        if previous is None:
            os.environ.pop('CREATIVE_REVIEW_MODEL', None)
        else:
            os.environ['CREATIVE_REVIEW_MODEL'] = previous
    value['measured'] = measure(shots)
    value['source'] = str(path)
    value['model'] = MODEL
    cached.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    return value


def overlap(box, region):
    """Fraction of the region box covered by `box`."""
    x0, y0, x1, y1 = REGIONS[region]
    ox = max(0.0, min(x1, box[2]) - max(x0, box[0]))
    oy = max(0.0, min(y1, box[3]) - max(y0, box[1]))
    return ox * oy / ((x1 - x0) * (y1 - y0))


def region_table(layout):
    """Merged model rating + measured overlap with primary subjects / faces, per region."""
    primary = [s for s in layout['subjects'] if s['importance'] == 'primary']
    out = {}
    for r in REGIONS:
        cover = max((overlap(s['box'], r) for s in primary), default=0.0)
        face = max((overlap(s['box'], r) for s in primary if 'face' in s['label'].lower()), default=0.0)
        out[r] = {'model_rating': layout['regions'][r]['rating'], 'model_reason': layout['regions'][r]['reason'],
                  'primary_subject_overlap': round(cover, 3), 'face_overlap': round(face, 3),
                  **layout['measured'][r]}
    return out

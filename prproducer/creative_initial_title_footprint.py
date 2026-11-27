"""Initial guidance: measure the actual ink, then bind and verify executed geometry.

The default whole-region validation remains unchanged. This opt-in path is only
created before a first accepted guidance pass, from an existing model decision.
"""
import copy
import hashlib
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def overlap(subject, box):
    area = (box[2]-box[0])*(box[3]-box[1])
    return (max(0, min(subject[2], box[2])-max(subject[0], box[0])) *
            max(0, min(subject[3], box[3])-max(subject[1], box[1])) / area)


def measure(text, font, size, region):
    from geometric_tool_call_converter_v2 import TextMeasurer
    from prproducer.creative_entrance_keyframes import REGION_ANCHOR
    doc = {'text': text, 'fontName': font['font'], 'fontSize': size,
           'tracking': 0, 'alignment': 'left', 'textMode': 'point_text'}
    metrics = TextMeasurer(font_map={font['font']: font['path']}).measure(doc)
    width, height = metrics['widthPixels']/1920, metrics['heightPixels']/1080
    side, ax, ay = REGION_ANCHOR[region]
    left = ax if side == 'left' else ax-width if side == 'right' else ax-width/2
    box = [left, ay-height/2, left+width, ay+height/2]
    return {'box': box, 'position': [(box[0]+box[2])/2, ay], 'size': [width, height],
            'anchor': [side, ax, ay], 'metrics': metrics, 'tracking': 0,
            'alignment': 'left', 'text_mode': 'point_text'}



@lru_cache(maxsize=128)
def _blur_envelope(box, maximum=50):
    """Positive-kernel upper bound: opaque ink rectangle through native gblur.

    Any glyph alpha is pointwise <= this rectangle. Native fade opacity and
    the four-level animated blur blend cannot enlarge its nonzero-alpha hull.
    Full opacity is used even at maximum blur, where the actual entrance is
    transparent, so this deliberately overestimates the visible footprint.
    """
    from PIL import Image, ImageDraw
    image = Image.new('RGBA', (1920, 1080), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((math.floor(box[0]*1920)-1, math.floor(box[1]*1080)-1,
                                    math.ceil(box[2]*1920)+1, math.ceil(box[3]*1080)+1),
                                   fill=(255, 255, 255, 255))
    hull = [1920, 1080, 0, 0]
    for amount in (0, maximum/3, 2*maximum/3, maximum):
        if not amount:
            result = image
        else:
            sigma = amount*.30  # native renderer: proxy_scale/base_scale == 1
            raw = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba',
                '-s', '1920x1080', '-i', '-', '-frames:v', '1', '-vf',
                f'gblur=sigma={sigma}:sigmaV={sigma}:steps=2:planes=15',
                '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'], input=image.tobytes(),
                capture_output=True, check=True, timeout=30).stdout
            result = Image.frombytes('RGBA', (1920, 1080), raw)
        bounds = result.getchannel('A').getbbox()  # every nonzero alpha pixel
        hull = [min(hull[0], bounds[0]), min(hull[1], bounds[1]),
                max(hull[2], bounds[2]), max(hull[3], bounds[3])]
    return [hull[0]/1920, hull[1]/1080, hull[2]/1920, hull[3]/1080]


def blur_envelope(box):
    import render_premiere_state_with_ffmpeg as renderer
    return {'renderer_sha256': file_digest(renderer.__file__), 'visible_box': _blur_envelope(tuple(box)), 'maximum_blurriness': 50,
            'amount_to_sigma': .30, 'pixel_ratio': 1, 'steps': 2, 'planes': 15,
            'alpha_threshold': 0, 'execution_geometry_tolerance_pixels': 1, 'basis': 'Native four-level gblur of fully opaque ink-box upper bound'}


def luminance(frames, box):
    import numpy as np
    from PIL import Image
    from prproducer.creative_subject_layout import lum
    values = []
    for entry in frames:
        path = Path(entry['path'])
        if file_digest(path) != entry['sha256']:
            raise ValueError('Initial ink measurement frame changed')
        a = np.asarray(Image.open(path).convert('RGB'), dtype=float)
        h, w = a.shape[:2]
        roi = lum(a)[max(0, int(box[1]*h)):min(h, int(box[3]*h)+1),
                     max(0, int(box[0]*w)):min(w, int(box[2]*w)+1)]
        if not roi.size:
            raise ValueError('Initial ink box has no measurable pixels')
        values.append(float(np.median(roi)))
    if not values:
        raise ValueError('Initial ink measurement requires source frames')
    return float(np.median(values))


def create(plan, value, layouts, fonts, *, source_root, guidance_path, plan_snapshot):
    """Create proof only for an unpublished initial model guidance decision."""
    root = Path(source_root)
    if (plan.get('_typography') or (root/'global_guidance_applied.json').exists() or
            (root/'guidance/global_guidance_applied.json').exists()):
        raise ValueError('Ink-footprint planning is initial-only; existing guidance is protected')
    if digest(json.loads(Path(plan_snapshot).read_text())) != digest(plan):
        raise ValueError('Initial source plan snapshot does not match')
    if digest(json.loads(Path(guidance_path).read_text())) != digest(value):
        raise ValueError('Initial footprint must preserve the existing model decision')
    by_font = {f['font']: f for f in fonts}
    typ = value['typography']
    font = by_font[typ['font']]
    scenes = {}
    for scene, choice in zip([s for s in plan['sequences'] if s.get('scene_role') == 'content'], value['scenes']):
        sid = scene['sequence_id']
        if choice['sequence_id'] != sid:
            raise ValueError('Initial scene order changed')
        title = next(a for a in scene['assets'] if a['type'] == 'text')
        if title.get('_title_guidance'):
            raise ValueError('Initial footprint cannot modify previously guided titles')
        layout = layouts[sid]
        source = Path(layout['source'])
        frames = sorted((root/'guidance/subjects'/sid/'frames').glob('*.jpg'))
        measured = measure(title['text_content'], font, typ['font_size'], choice['title_region'])
        frame_proof = [{'path': str(p), 'sha256': file_digest(p)} for p in frames]
        effect_envelope = blur_envelope(measured['box'])
        scenes[sid] = {'text': title['text_content'], 'font': typ['font'], 'font_size': typ['font_size'],
                       'font_file': font['path'], 'font_sha256': file_digest(font['path']),
                       'color': choice.get('color', typ['color']),
                       'region': choice['title_region'], 'layout_sha256': digest(layout),
                       'source': str(source), 'source_sha256': file_digest(source),
                       'frames': frame_proof, 'effect_envelope': effect_envelope,
                       'luminance': luminance(frame_proof, effect_envelope['visible_box']),
                       **measured}
    return {'version': 'initial-ink-footprint-v1', 'source_plan_root': str(root),
            'source_plan_snapshot': str(plan_snapshot), 'source_plan_sha256': file_digest(plan_snapshot),
            'model_guidance_path': str(guidance_path), 'model_guidance_sha256': file_digest(guidance_path),
            'postrender_execution_validation_required': True, 'scenes': scenes}


def validated_table(proof, scene_id, title, typ, region, layout, font, region_row):
    """Recompute native ink geometry; malformed or stale proof fails closed."""
    if proof.get('version') != 'initial-ink-footprint-v1' or proof.get('postrender_execution_validation_required') is not True:
        raise ValueError('Initial ink proof schema or execution requirement missing')
    for path_key, sha_key in [('source_plan_snapshot', 'source_plan_sha256'),
                              ('model_guidance_path', 'model_guidance_sha256')]:
        if file_digest(proof[path_key]) != proof[sha_key]:
            raise ValueError('Initial ink source provenance changed')
    row = proof['scenes'][scene_id]
    if (row['text'] != title or row['font'] != typ['font'] or row['font_size'] != typ['font_size'] or
            row['region'] != region or row['color'] != typ['color'] or row['layout_sha256'] != digest(layout) or
            row['font_file'] != font['path'] or row['font_sha256'] != file_digest(font['path']) or
            row['source'] != layout['source'] or row['source_sha256'] != file_digest(layout['source'])):
        raise ValueError('Initial ink typography, region, layout, font or footage differs from proof')
    actual = measure(title, font, typ['font_size'], region)
    if actual != {k: row[k] for k in actual}:
        raise ValueError('Initial ink geometry differs from native font measurement')
    from prproducer.creative_subject_layout import REGIONS
    from prproducer.creative_global_guidance import FIT
    rx0, ry0, rx1, ry1 = REGIONS[region]
    ink_box = actual['box']
    if (actual['size'][0] > (rx1-rx0)*FIT or ink_box[0] < rx0 or ink_box[2] > rx1 or
            ink_box[1] < ry0 or ink_box[3] > ry1):
        raise ValueError('Initial measured ink does not fit within its original model-selected region')
    envelope = blur_envelope(actual['box'])
    if row.get('effect_envelope') != envelope:
        raise ValueError('Initial ink blur envelope differs from native measurement')
    box = envelope['visible_box']
    if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError('Initial ink leaves the frame')
    subjects = [s for s in layout['subjects'] if s['importance'] == 'primary']
    result = copy.deepcopy(region_row)
    result['primary_subject_overlap'] = max((overlap(s['box'], box) for s in subjects), default=0)
    result['face_overlap'] = max((overlap(s['box'], box) for s in subjects if 'face' in s['label'].lower()), default=0)
    result['luminance'] = luminance(row['frames'], box)
    return result


def bind(layer, row):
    """Realize initial model region/font as the exact proven ink box after typography unification."""
    args = layer['args']
    doc = args.get('textDocument') or {}
    if (doc.get('text') != row['text'] or doc.get('fontName') != row['font'] or
            doc.get('fontSize') != row['font_size'] or
            str(doc.get('fillColor', '')).upper() != row['color'].upper()):
        raise ValueError('Initial ink execution text or typography differs from model guidance')
    if (doc.get('textMode') not in (None, 'point_text') or doc.get('bounds') or
            doc.get('tracking', 0) not in (None, 0) or args.get('layouts')):
        raise ValueError('Initial ink execution has unmeasured wrapping, tracking or layout stages')
    doc.update(tracking=0, alignment='left', textMode='point_text')
    for name in ['fauxBold', 'fauxItalic', 'capsOption', 'styleRuns', 'strokeWidth', 'strokeVisible']:
        if doc.get(name):
            raise ValueError('Initial ink execution contains unmeasured text styling: '+name)
    args.update(position=[round(v, 6) for v in row['position']],
                size=[round(v, 6) for v in row['size']], anchorPoint=[.5, .5], rotation=0,
                skew=0, skewAxis=0)
    return {'native_model_guidance_realized': True, 'box': row['box'],
            'postrender_execution_validation_required': True}


def execution_errors(calls, row, subjects, *, max_subject=.25, max_face=.05):
    """Check post-conversion executed ink boxes, after the render has completed."""
    errors = []
    layers = [c for c in calls if c['tool'] == 'add_graphic_text_layer']
    if len(layers) != 1:
        return ['initial ink execution requires exactly one measured title layer']
    args = layers[0]['args']
    doc = args.get('textDocument') or {}
    if (doc.get('text') != row['text'] or doc.get('fontName') != row['font'] or
            doc.get('fontSize') != row['font_size'] or doc.get('tracking', 0) != 0 or
            doc.get('alignment') != 'left' or doc.get('textMode') != 'point_text' or doc.get('bounds') or
            str(doc.get('fillColor', '')).upper() != row['color'].upper()):
        errors.append('initial ink executed text/font/size/tracking differs from proof')
    if args.get('layouts'):
        errors.append('initial ink execution has unverified nested layout stages')
    if args.get('anchorPoint') != [.5, .5] or args.get('rotation', 0) != 0 or args.get('skew', 0) != 0:
        errors.append('initial ink executed transform is not the measured axis-aligned box')
    allowed = {'insert_graphic_clip', 'add_graphic_text_layer', 'set_clip_opacity',
               'apply_gaussian_blur_effect', 'apply_crop_effect'}
    if any(c['tool'] not in allowed for c in calls):
        errors.append('initial ink execution has an unverified tool/effect or parent transform')
    blurs = [c for c in calls if c['tool'] == 'apply_gaussian_blur_effect']
    if len(blurs) > 1:
        errors.append('initial ink execution composes multiple unmeasured blurs')
    def finite_values(value):
        if isinstance(value, dict):
            values, times = value.get('values'), value.get('timeSeconds')
            if (not isinstance(values, list) or not isinstance(times, list) or len(values) != len(times)
                    or not values or value.get('interpolation') not in (None, 'linear') or
                    not set(value) <= {'values', 'timeSeconds', 'interpolation'} or
                    not all(type(t) in (int, float) and math.isfinite(t) for t in times) or
                    any(b <= a for a, b in zip(times, times[1:]))):
                return None
        else:
            values = [value]
        return values if all(type(v) in (int, float) and math.isfinite(v) for v in values) else None
    limit = row.get('effect_envelope', {}).get('maximum_blurriness', 0)
    for call in calls:
        a = call['args']
        if call['tool'] == 'apply_gaussian_blur_effect':
            amounts = finite_values(a.get('blurriness', 0))
            if amounts is None or min(amounts) < 0 or max(amounts) > limit or a.get('blurDimensions', 0) not in (0, 1, 2):
                errors.append('initial ink blur exceeds the natively measured envelope')
        elif call['tool'] == 'set_clip_opacity':
            values = finite_values(a.get('opacity', 100))
            if values is None or min(values) < 0 or max(values) > 100 or a.get('blendMode', 'normal') not in ('normal', 18):
                errors.append('initial ink opacity/blend is outside the measured envelope')
        elif call['tool'] == 'apply_crop_effect':
            for side in ('left', 'right', 'top', 'bottom'):
                values = finite_values(a.get(side, 0))
                if values is None or min(values) < 0 or max(values) > 100:
                    errors.append('initial ink crop is outside the nonexpanding native contract')
    position, size = args.get('position'), args.get('size')
    if not isinstance(position, list) or not isinstance(size, list) or len(position) != 2 or len(size) != 2:
        return errors + ['initial ink execution geometry is missing or animated']
    if not all(type(v) in (int, float) and math.isfinite(v) for v in position+size) or min(size) <= 0:
        return errors + ['initial ink execution geometry has invalid dimensions']
    box = [position[0]-size[0]/2, position[1]-size[1]/2,
           position[0]+size[0]/2, position[1]+size[1]/2]
    # Six-place execution coordinates should match within one output pixel.
    if any(abs(a-b) > 1/1920 for a, b in zip(box, row['box'])):
        errors.append('initial ink executed box differs from the natively proven box')
    visible_box = row.get('effect_envelope', {}).get('visible_box', box)
    if max((overlap(s['box'], visible_box) for s in subjects), default=0) > max_subject:
        errors.append('initial ink executed box exceeds native subject overlap')
    if max((overlap(s['box'], visible_box) for s in subjects if 'face' in s['label'].lower()), default=0) > max_face:
        errors.append('initial ink executed box exceeds native face overlap')
    return errors

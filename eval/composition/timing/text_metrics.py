"""Approved 70/30 Text metric, common seven-field PR/CSS representation."""
import math
import re
import unicodedata
from difflib import SequenceMatcher

FIELDS = ('font', 'font_size', 'color', 'bold', 'italic', 'tracking', 'alignment')


def norm(text):
    return ' '.join(unicodedata.normalize('NFC', str(text or '')).casefold().split())


def family(name):
    if not isinstance(name, str) or not name.strip():
        return None
    # Separate a named face's weight/slant, which have their own fields.
    name = re.sub(r'(?i)[- ,]+(?:extra|ultra|semi|demi)?(?:bold|light|black|heavy|thin|medium|regular|roman|book|italic|oblique)(?:italic|oblique)?(?:mt)?$', '', name.strip())
    return re.sub(r'[\s_-]+', '', name.casefold())


def scalar(value):
    if isinstance(value, dict):
        runs = value.get('runs') or []
        vals = [r.get('value') for r in runs]
        if vals and any(v != vals[0] for v in vals):
            return None
        return value.get('value', vals[0] if vals else None)
    return value


def rgb(value):
    value = scalar(value)
    if isinstance(value, str):
        h = value.lstrip('#')
        if re.fullmatch('[0-9a-fA-F]{6}(?:[0-9a-fA-F]{2})?', h):
            return [int(h[i:i+2], 16) / 255 for i in (0, 2, 4)]
    if isinstance(value, int) and not isinstance(value, bool):
        return [((value >> i) & 255) / 255 for i in (16, 8, 0)]
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        v = [float(x) for x in value[:3]]
        return [x / 255 for x in v] if max(v) > 1 else v
    return None


def align(value):
    value = norm(value)
    return {'start': 'left', 'left_align': 'left', 'end': 'right', 'right_align': 'right',
            'center_align': 'center'}.get(value, value) if value else None


def native_style(source, height, resolved=None):
    style = source.get('style') or {}
    def get(key, default=None):
        if key in source:
            return scalar(source[key])
        if key in style:
            return scalar(style[key])
        return default
    name = get('font_name')
    size = get('font_size', 50.)
    color = get('fill_color', 0xFFFFFF)
    tracking = get('tracking', 0.)
    face = name
    if resolved and isinstance(name, str):
        entry = resolved.get(name)
        if entry:
            face = entry.get('postscript_name') or entry.get('family') or (name if entry.get('exact_face') else None)
    name_key = family(face)
    lowered = norm(face)
    bold = bool(re.search(r'(?i)(?:bold|black|heavy)', str(face))) if face else None
    italic = bool(re.search(r'(?i)(?:italic|oblique)', str(face))) if face else None
    # Explicit native faux controls are real PR style parameters, not wrappers.
    b = get('faux_bold', False); i = get('faux_italic', False)
    if b is None: bold = None
    elif b: bold = True
    if i is None: italic = None
    elif i: italic = True
    return dict(font=name_key,
                font_size=float(size) / height if isinstance(size, (float, int)) and size > 0 else None,
                color=rgb(color), bold=bold, italic=italic,
                tracking=float(tracking) / 1000 if isinstance(tracking, (float, int)) else None,
                alignment=align(source.get('alignment') or 'left'))


def css_style(text, height):
    fonts = text.get('actual_fonts')
    names = {x.get('postScriptName') or x.get('familyName') for x in fonts or [] if x.get('glyphCount', 1) > 0}
    names.discard(None)
    name = next(iter(names)) if len(names) == 1 else None
    size = text.get('font_size')
    try:
        weight = float(text.get('font_weight'))
    except (ValueError, TypeError):
        weight = {'normal': 400., 'bold': 700.}.get(text.get('font_weight'))
    spacing = text.get('letter_spacing')
    if spacing == 'normal':
        spacing = 0.
    elif isinstance(spacing, str) and re.fullmatch(r'-?[\d.]+px', spacing):
        spacing = float(spacing[:-2])
    if isinstance(spacing, (float, int)) and isinstance(size, (float, int)) and size > 0:
        spacing = float(spacing) / size
    else:
        spacing = None
    alignment = align(text.get('text_align'))
    # start/end cannot be resolved without direction for RTL text.
    if text.get('text_align') in ('start', 'end') and any(unicodedata.bidirectional(c) in ('R', 'AL') for c in text.get('content', '')):
        alignment = None
    return dict(font=family(name),
                font_size=float(size) / height if isinstance(size, (float, int)) and size > 0 else None,
                color=rgb(text.get('color')), bold=weight >= 600 if weight is not None else None,
                italic=text.get('font_style') in ('italic', 'oblique') if text.get('font_style') is not None else None,
                tracking=spacing, alignment=alignment)


def pair_score(a, b):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core_sequence_state_reward import normalized_value_distance
    if a.get('content') is None or b.get('content') is None:
        return {'score': None, 'content': None, 'style': None, 'fields': {}}
    content = SequenceMatcher(None, norm(a['content']), norm(b['content'])).ratio()
    fields = {}
    for key in FIELDS:
        x, y = (a.get('style') or {}).get(key), (b.get('style') or {}).get(key)
        if key == 'color' and x is not None and y is not None:
            # Existing helper dispatches RGB dictionaries/hex to its color
            # distance. A bare list would take the generic vector branch.
            x = dict(zip(('r','g','b'),x)); y = dict(zip(('r','g','b'),y))
        fields[key] = math.exp(-min(normalized_value_distance(key, x, y), 20.)) if x is not None and y is not None else None
    style = math.fsum(fields.values()) / len(FIELDS) if all(v is not None for v in fields.values()) else None
    return {'score': .7 * content + .3 * style if style is not None else None,
            'content': content, 'style': style, 'fields': fields}


def interval(a, b):
    x = [a.get('start'), a.get('end'), b.get('start'), b.get('end')]
    if not all(isinstance(v, (float, int)) for v in x): return 0.
    s, e, p, q = x
    n = max(0., min(e, q) - max(s, p))
    return n / (e - s + q - p - n) if e > s and q > p else 0.


def compare(reference, prediction):
    candidates = []
    for i, a in enumerate(reference):
        for j, b in enumerate(prediction):
            same_source = bool(a.get('source') and a.get('source') == b.get('source'))
            same_layer = a.get('layer', 0) == b.get('layer', 0)
            similarity = SequenceMatcher(None, norm(a.get('content')), norm(b.get('content'))).ratio() if a.get('content') is not None and b.get('content') is not None else 0.
            if same_source and same_layer or similarity >= .45:
                candidates.append((-int(same_source and same_layer), -similarity, -interval(a, b), i, j))
    used_a = set(); used_b = set(); pairs = []; vals = []; contents = []; styles = []
    field_values = {k: [] for k in FIELDS}
    unknown = 0
    for _, _, _, i, j in sorted(candidates):
        if i in used_a or j in used_b: continue
        used_a.add(i); used_b.add(j)
        score = pair_score(reference[i], prediction[j]); pairs.append(dict(reference=i, prediction=j, **score))
        if score['score'] is None: unknown += 1
        else: vals.append(score['score'])
        if score['content'] is not None: contents.append(score['content'])
        if score['style'] is not None: styles.append(score['style'])
        for k, v in score['fields'].items():
            if v is not None: field_values[k].append(v)
    unknown_a = any(x.get('content') is None for x in reference)
    unknown_b = any(x.get('content') is None for x in prediction)
    missing = []; extra = []; unresolved = []
    for side, objects, used, ambiguous in [('reference', reference, used_a, unknown_b), ('prediction', prediction, used_b, unknown_a)]:
        for i, a in enumerate(objects):
            if i in used: continue
            if a.get('content') is None or ambiguous:
                unknown += 1; unresolved.append([side, i])
            else:
                (missing if side == 'reference' else extra).append(i)
                vals.append(0.); contents.append(0.)
    mean = lambda x: math.fsum(x) / len(x) if x else None
    return dict(score=mean(vals), content=mean(contents), style=mean(styles), fields={k: mean(v) for k, v in field_values.items()},
                measured_objects=len(vals), unknown_objects=unknown, content_objects=len(contents), style_objects=len(styles),
                not_applicable=not reference and not prediction, pairs=pairs, missing=missing, extra=extra, unresolved=unresolved,
                reference=reference, prediction=prediction)

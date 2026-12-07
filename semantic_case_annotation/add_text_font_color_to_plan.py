"""Add the target text's typography style and fill color to text-step plans.

Training plans never stated the font (0% of text steps) or the fill color (~1%), so
the Editor learned to pick both unconditionally in its CoT. This appends one
templated sentence to the plan's `function`, built from the step's own target
ToolCalls through a shared font -> style table, so that plan style/color ->
fontName/fillColor becomes a supervised mapping:

    "... Set in a bold condensed sans-serif typeface, white (#FFFFFF)."

The style phrase comes from STYLE_TABLE (built by build_font_style_table.py); the
font name never appears in the plan. Only `function` of text steps changes. Steps
whose target font is missing or not in the table are left untouched; a missing
fillColor omits the color clause. Targets, CoT, metadata and other fields are
unchanged and verified per row. Inference uses the same table and sentence().
"""
import argparse
import copy
import functools
import json
import re
import sys
from collections import Counter
from pathlib import Path

def color_name(hex_value):
    """Plain color name from hue, saturation and lightness; the hex stays exact.

    Low-saturation colors are named by lightness (black ... white); others by hue,
    with a dark/light prefix, plus a few common warm names (gold, cream, beige,
    brown, navy) that CoT descriptions use.
    """
    import colorsys
    h = hex_value.lstrip('#')
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    hue, light, sat = colorsys.rgb_to_hls(r, g, b)
    hue *= 360
    if sat < 0.15 or light < 0.08 or light > 0.95:
        if light < 0.12:
            return 'black'
        if light > 0.95:
            return 'white'
        return 'light gray' if light > 0.7 else 'dark gray' if light < 0.3 else 'gray'
    if 20 <= hue < 50:
        if light > 0.85:
            return 'cream'
        if light > 0.7 and sat < 0.6:
            return 'beige'
        if light < 0.35:
            return 'brown'
    if 40 <= hue < 55 and 0.35 <= light <= 0.7 and 0.4 <= sat < 0.85:
        return 'gold'
    if 210 <= hue < 250 and light < 0.3:
        return 'navy'
    for limit, name in ((15, 'red'), (40, 'orange'), (65, 'yellow'), (160, 'green'), (195, 'teal'),
                        (215, 'cyan'), (255, 'blue'), (300, 'purple'), (330, 'magenta'), (355, 'pink'), (361, 'red')):
        if hue < limit:
            break
    if name == 'cyan' and light < 0.4:
        name = 'teal'
    if name == 'red' and light > 0.75:
        return 'pink'
    return ('dark ' + name if light < 0.3 else 'light ' + name if light > 0.75 else name)


def valid_hex(value):
    if not isinstance(value, str):
        return False
    h = value.lstrip('#')
    return value.startswith('#') and len(h) == 6 and all(ch in '0123456789abcdefABCDEF' for ch in h)


STYLE_TABLE = Path(__file__).resolve().parents[1] / 'asset_library/prompts/text_font_style_table.json'
WEIGHTS = ('thin', 'light', 'regular', 'medium', 'bold', 'black')
WIDTHS = ('condensed', 'normal', 'extended')
CATEGORIES = ('sans-serif', 'serif', 'slab serif', 'script', 'handwritten', 'display', 'monospace')
# A plain colour name can carry a hyphen ("near-black", "off-white"), which is more precise
# than the canonical name and used to fail the parse outright. The name is a gloss: the hex is
# what gets applied, and normalize_function rebuilds the canonical sentence from it afterwards.
SENTENCE = re.compile(r'\s*Set in an? (?P<style>[a-z -]+?) typeface(?:, (?P<name>[a-z][a-z -]*?) \((?P<hex>#[0-9A-Fa-f]{6})\))?\.\s*$')


SENTENCE_ANY_CASE = re.compile(SENTENCE.pattern, re.I)


@functools.lru_cache(maxsize=1)
def font_styles():
    """fontName -> style phrase, from the shared table."""
    return {font: style_phrase(entry) for font, entry in json.loads(STYLE_TABLE.read_text())['fonts'].items()}


def style_phrase(entry):
    width = '' if entry['width'] == 'normal' else entry['width'] + ' '
    return f"{entry['weight']} {width}{entry['category']}"


def parse_style(phrase):
    words = phrase.split()
    if not words or words[0] not in WEIGHTS:
        return None
    rest = ' '.join(words[1:])
    width = 'normal'
    for candidate in WIDTHS:
        if rest.startswith(candidate + ' '):
            width, rest = candidate, rest[len(candidate) + 1:]
    if rest not in CATEGORIES:
        return None
    return style_phrase({'weight': words[0], 'width': width, 'category': rest})


def normalize_function(function, styles):
    """Inference side: parse the planner's closing sentence and rebuild it with
    sentence(), so the wording matches training exactly. Returns (function, error)."""
    match = SENTENCE_ANY_CASE.search(function or '')
    if not match:
        return function, "text function must end with 'Set in a <style> typeface, <color name> (<#RRGGBB>).'"
    style = parse_style(match.group('style').strip().lower())
    if style is None or style not in styles:
        return function, f"style {match.group('style')!r} is not one of the listed typography styles"
    if not match.group('hex'):
        return function, 'text function must give the fill color as (<#RRGGBB>)'
    body = function[:match.start()].rstrip()
    body = body if body.endswith('.') else body + '.'
    return body + ' ' + sentence(style, match.group('hex')), None


def assistant(row):
    return next(m['content'] for m in row['messages'] if m['role'] == 'assistant')


def targets(row):
    body = assistant(row).split('</think>')[-1]
    return json.loads(body[body.index('{'):body.rindex('}') + 1])['ToolCalls']


def plan_block(row):
    users = [m for m in row['messages'] if m['role'] == 'user' and 'Semantic plan:\n' in m['content']]
    if len(users) != 1:
        raise ValueError('expected one Semantic plan block')
    tail = users[0]['content'].split('Semantic plan:\n', 1)[1]
    offset = len(tail) - len(tail.lstrip())
    plans, end = json.JSONDecoder().raw_decode(tail[offset:])
    return users[0], plans, offset, end


def sentence(style, color):
    clause = f'Set in a {style} typeface'
    if color is not None:
        clause += f', {color_name(color)} ({color.upper()})'
    return clause + '.'


def revise(row, stats):
    docs = [(c.get('args') or {}).get('textDocument') or {} for c in targets(row)
            if c.get('tool') == 'add_graphic_text_layer']
    if not docs:
        return row
    stats['text steps'] += 1
    fonts = {d.get('fontName') for d in docs}
    colors = {d.get('fillColor') for d in docs}
    if len(fonts) != 1 or not next(iter(fonts)):
        stats['skipped: no single fontName'] += 1
        return row
    font = next(iter(fonts))
    style = font_styles().get(font)
    if style is None:
        stats['skipped: font not in style table'] += 1
        return row
    stats['style ' + style] += 1
    color = next(iter(colors)) if len(colors) == 1 and valid_hex(next(iter(colors))) else None
    stats['with color' if color else 'font only'] += 1
    result = copy.deepcopy(row)
    message, plans, offset, end = plan_block(result)
    if not isinstance(plans, list) or len(plans) != 1 or not isinstance(plans[0].get('function'), str):
        stats['skipped: unexpected plan shape'] += 1
        return row
    before = copy.deepcopy(plans[0])
    function = plans[0]['function'].rstrip()
    plans[0]['function'] = (function if function.endswith('.') else function + '.') + ' ' + sentence(style, color)
    prefix, tail = message['content'].split('Semantic plan:\n', 1)
    message['content'] = prefix + 'Semantic plan:\n' + tail[:offset] + json.dumps(plans, ensure_ascii=False) + tail[offset + end:]
    # Only the plan's function changed.
    _, after, _, _ = plan_block(result)
    assert {k: v for k, v in after[0].items() if k != 'function'} == {k: v for k, v in before.items() if k != 'function'}
    assert assistant(result) == assistant(row) and result.get('metadata') == row.get('metadata')
    assert targets(result) == targets(row)
    stats['revised'] += 1
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int)
    args = p.parse_args()
    if args.output.exists():
        sys.exit(f'refusing to overwrite {args.output}')
    stats = Counter()
    with args.input.open() as source, args.output.open('x') as sink:
        for index, line in enumerate(source):
            if args.limit and index >= args.limit:
                break
            stats['rows'] += 1
            sink.write(json.dumps(revise(json.loads(line), stats), ensure_ascii=False) + '\n')
    report = dict(stats)
    args.output.with_suffix('.report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()

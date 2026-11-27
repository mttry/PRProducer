"""Extract declared editing clocks, never opacity/visible-frame boundaries."""
from collections import defaultdict
from html.parser import HTMLParser
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import unicodedata
from urllib.parse import urlsplit, unquote

from intervals import finite

TRAIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TRAIN))


def seconds(value):
    if isinstance(value, dict):
        value = value.get('seconds')
    if finite(value):
        return float(value)
    if isinstance(value, str):
        try:
            result = float(value)
            return result if math.isfinite(result) else None
        except ValueError:
            pass
    return None


def text_key(value):
    return ' '.join(unicodedata.normalize('NFC', value).split())


def clip_text(clip):
    from core_sequence_state_reward import sequence_clips
    seq = {'video_tracks': [{'clips': [clip]}]}
    clips = sequence_clips(seq)
    return text_key(clips[0].text) if clips else ''


def make_catalog(mapping, sequence, payload):
    static = {'image', 'text_graphic', 'color_matte', 'text', 'graphic', 'still_image'}
    items = {}; aliases = defaultdict(set); identities = {}
    for row in mapping['sources']:
        kind = 'static' if row['kind'] in static else 'dynamic'
        identity = row['identity'] if not row['identity'].startswith(('unresolved', 'opaque:')) else None
        value = dict(identity=identity, kind=kind, asset_id=row.get('asset_id'), source_kind=row['kind'])
        if row['project_item'] in items and items[row['project_item']] != value:
            raise ValueError('Conflicting original source correspondence')
        items[row['project_item']] = value
        if identity:
            identities[identity] = value
    for track in sequence.get('video_tracks', []):
        for clip in track.get('clips', []):
            text = clip_text(clip)
            if not text:
                continue
            value = items.get((clip.get('project_item') or {}).get('node_id'))
            identity = value['identity'] if value and value['identity'] else 'text:' + text
            aliases[text].add(identity)
            identities.setdefault(identity, dict(identity=identity, kind='static'))
    # Only explicit supplied text, never names/captions, can identify a raster title.
    by_asset = {v.get('asset_id'): v for v in items.values()}
    for asset in payload.get('assets', []):
        text = asset.get('source', {}).get('textContent')
        if isinstance(text, list):
            text = ' '.join(x for x in text if isinstance(x, str))
        value = by_asset.get(asset.get('asset_id'))
        if text and isinstance(text, str) and value:
            if value['identity'] is None:
                value['identity'] = 'text:' + text_key(text)
                identities[value['identity']] = value
            aliases[text_key(text)].add(value['identity'])
    return dict(items=items, identities=identities,
                text_aliases={k: next(iter(v)) for k, v in aliases.items() if len(v) == 1})


def native_objects(sequence, catalog):
    result = []
    for track_kind in ['video', 'audio']:
        for track in sequence.get(track_kind + '_tracks', []):
            for clip in track.get('clips', []):
                if clip.get('disabled') is True:
                    continue
                item = clip.get('project_item') or {}
                source = catalog['items'].get(item.get('node_id'))
                text = clip_text(clip)
                identity = source['identity'] if source else catalog['text_aliases'].get(text)
                if not identity and text:
                    identity = catalog['text_aliases'].get(text, 'text:' + text)
                kind = source['kind'] if source else 'static' if text else 'unknown'
                result.append(dict(id=f"{track_kind}:{track.get('index')}:{clip.get('node_id', clip.get('index'))}",
                    identity=identity, kind=kind, start=seconds(clip.get('start')), end=seconds(clip.get('end')),
                    source_in=seconds(clip.get('in_point')), source_out=seconds(clip.get('out_point')),
                    evidence=dict(native_clip=clip.get('node_id'), project_item=item.get('node_id'), text=text),
                    unknown_reasons=[] if identity else ['No exact supplied source or text identity']))
    return result


class HtmlTiming(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []; self.nodes = []; self.by_id = defaultdict(list)

    def handle_starttag(self, tag, attrs):
        node = dict(tag=tag, attrs=dict(attrs), parent=self.stack[-1] if self.stack else None, text='')
        self.nodes.append(node)
        if node['attrs'].get('id'):
            self.by_id[node['attrs']['id']].append(node)
        if tag not in {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr'}:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if self.stack and self.stack[-1]['tag'] == tag:
            self.stack.pop()

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i]['tag'] == tag:
                del self.stack[i:]; break

    def handle_data(self, text):
        if self.stack:
            self.stack[-1]['text'] += text


def html_interval(node):
    chain = []; seen = set(); current = node
    while current:
        if id(current) in seen:
            return None, None
        seen.add(id(current)); chain.append(current); current = current.get('parent')
    base = 0.; start = 0.; end = None
    for current in reversed(chain):
        attrs = current['attrs']; local_start = seconds(attrs.get('data-start')); duration = seconds(attrs.get('data-duration'))
        if local_start is not None or duration is not None:
            start = base + (local_start or 0.)
            end = start + duration if duration is not None else end
        if attrs.get('data-composition-id'):
            base = start
    return start, end


def source_interval(node, timeline):
    attrs = node['attrs']
    if 'loop' in attrs or 'rate' in (attrs.get('data-automation') or ''):
        return None, None
    start, end = timeline
    if start is None or end is None:
        return None, None
    source_in = seconds(attrs.get('data-media-start', 0))
    rate = seconds(attrs.get('data-playback-rate', 1))
    return (source_in, source_in + (end - start) * rate) if source_in is not None and rate is not None else (None, None)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_html(receipt, entry=None):
    """Read only HTML whose bytes are tied to the delivered render receipt."""
    parsers = {}; reasons = []
    for path, expected in receipt.get('source_before', {}).items():
        if not path.endswith('.html'):
            continue
        p = Path(path)
        if not p.is_file() or digest(p) != expected:
            reasons.append('Source HTML unavailable or changed: ' + path); continue
        text = p.read_text(); parser = HtmlTiming(); parser.feed(text)
        # Attribute-changing JavaScript needs runtime evidence, not static guesses.
        if re.search(r'(?:dataset\.(?:start|duration|mediaStart|playbackRate)\s*=|setAttribute\s*\(\s*[\x27\"]data-(?:start|duration|media-start|playback-rate))', text):
            reasons.append('Runtime-mutated declared timing: ' + path); continue
        for n in parser.nodes:
            n['file'] = str(p)
            n['runtime_media_clock'] = bool(re.search(r'\.(?:currentTime|playbackRate)\s*=', text))
        parsers[str(p)] = parser
    if entry is not None:
        reachable = set(); pending = [str(Path(entry).resolve())]
        while pending:
            path = pending.pop()
            if path in reachable:
                continue
            parser = parsers.get(path)
            if parser is None:
                reasons.append('Active source HTML unavailable: ' + path); continue
            reachable.add(path)
            for n in parser.nodes:
                src = n['attrs'].get('data-composition-src')
                if src:
                    pending.append(str((Path(path).parent / src).resolve()))
        parsers = {k: v for k, v in parsers.items() if k in reachable}
    # Link a unique external sub-composition to its actual parent host.
    hosts = defaultdict(list)
    for parser in parsers.values():
        for n in parser.nodes:
            src = n['attrs'].get('data-composition-src')
            if src:
                hosts[str((Path(n['file']).parent / src).resolve())].append(n)
    for path, parser in parsers.items():
        roots = [n for n in parser.nodes if n['attrs'].get('data-composition-id')]
        if path in hosts and len(hosts[path]) == 1 and roots:
            # Internal root duplicates the host's composition identity: host
            # supplies the slot offset; internal root starts locally at zero.
            root = roots[0]; root['parent'] = hosts[path][0]; root['attrs'] = {**root['attrs'], 'data-start': '0'}
        elif path in hosts:
            reasons.append('Multiple instances of external composition: ' + path)
            parser.nodes = []
    return [n for p in parsers.values() for n in p.nodes], reasons


def select_html(raw, nodes):
    if raw.get('dom_id'):
        found = [n for n in nodes if n['attrs'].get('id') == raw['dom_id']]
        if len(found) == 1:
            return found[0]
    source = raw.get('source')
    if source:
        urlpath = unquote(urlsplit(source).path)
        found = [n for n in nodes if n['tag'] == raw['tag'] and n['attrs'].get('src') and
                 urlpath.endswith('/' + n['attrs']['src'].lstrip('./'))]
        if len(found) == 1:
            return found[0]
    text = text_key((raw.get('text') or {}).get('content', ''))
    if text:
        found = [n for n in nodes if text_key(n['text']) == text and n['tag'] == raw['tag']]
        if len(found) == 1:
            return found[0]
    return None


def combine_title_nodes(frame, catalog, html_nodes):
    groups = defaultdict(list)
    for raw in frame['nodes']:
        text = text_key((raw.get('text') or {}).get('content', ''))
        ancestry = raw.get('ancestry') or []
        if text and len(ancestry) > 1 and ancestry[1].get('selector'):
            groups[ancestry[1]['selector']].append(raw)
    replacements = {}; removed = set()
    for parent, members in groups.items():
        texts = [text_key(m['text']['content']) for m in members]
        joined = ' '.join(texts)
        if len(members) < 2 or joined not in catalog['text_aliases'] or any(t in catalog['text_aliases'] for t in texts):
            continue
        clocks = [html_interval(n) if (n := select_html(m, html_nodes)) else (None, None) for m in members]
        attrs = {}
        if all(a is not None and b is not None for a, b in clocks) and all(abs(a - clocks[0][0]) <= 1e-6 and abs(b - clocks[0][1]) <= 1e-6 for a, b in clocks):
            start, end = clocks[0]
            attrs = {'data-start': str(start), 'data-duration': str(end - start)}
        merged = {**members[0], 'id': 'whole-title:' + parent, 'dom_id': None, 'text': {'content': joined}, 'authored_timing': {},
                  '_bound_html': dict(attrs=attrs, parent=None, unknown_timing=not bool(attrs)),
                  '_word_evidence': [dict(id=m['id'], text=t, interval=c) for m, t, c in zip(members, texts, clocks)]}
        replacements[members[0]['id']] = merged
        removed.update(m['id'] for m in members[1:])
    return {**frame, 'nodes': [replacements.get(n['id'], n) for n in frame['nodes'] if n['id'] not in removed]}


def skill_objects(records, catalog, html_nodes, bind_source):
    """Stream captures for identity/evidence, using declared windows only."""
    objects = {}; cached_bindings = {}
    for frame in records:
        frame = combine_title_nodes(frame, catalog, html_nodes)
        t = seconds(frame.get('time'))
        for raw in frame['nodes']:
            if raw.get('outer_composition_root'):
                continue
            text = text_key((raw.get('text') or {}).get('content', ''))
            if not raw.get('source') and not text:
                continue
            ident = raw['id']
            if ident not in objects:
                reasons = []; bound = {}; identity = None
                if raw.get('source'):
                    source = raw['source']
                    if source not in cached_bindings:
                        cached_bindings[source] = bind_source(source)
                    bound = cached_bindings[source]
                    if bound.get('verified'):
                        identity = bound.get('identity')
                    else:
                        reasons.append('Source identity unverified')
                if identity is None and text:
                    identity = catalog['text_aliases'].get(text, 'text:' + text)
                spec = catalog.get('identities', {}).get(identity, {})
                kind = spec.get('kind', 'static' if text or raw['tag'] == 'img' else 'dynamic')
                node = raw.get('_bound_html') or select_html(raw, html_nodes)
                start = end = si = so = None
                if node:
                    node = {**node, 'attrs': dict(node['attrs'])}
                    attrs = raw.get('authored_timing') or {}
                    for field, attr in [('start', 'data-start'), ('duration', 'data-duration'), ('media_start', 'data-media-start')]:
                        # Injected video frames lack the logical video's attrs.
                        if attrs.get(field) is not None:
                            node['attrs'][attr] = attrs[field]
                    start, end = (None, None) if node.get('unknown_timing') else html_interval(node)
                    if kind == 'dynamic' and raw['tag'] in ['video', 'audio']:
                        si, so = source_interval(node, (start, end))
                else:
                    reasons.append('No unique hash-bound authored HTML timing')
                injected = raw.get('injected_frame') or {}
                if start is None and finite(injected.get('timeline_start')):
                    start = float(injected['timeline_start'])
                if kind == 'dynamic' and si is None and finite(injected.get('media_start')):
                    si = float(injected['media_start'])
                lineage = bound.get('lineage') or {}
                local_si, local_so = si, so
                if kind == 'dynamic':
                    if lineage.get('source_time_transform_unknown'):
                        si = so = None; reasons.append('Preprocessing source clock unknown')
                    elif lineage.get('frozen_frame'):
                        si = so = seconds(lineage.get('source_time_offset'))
                    else:
                        offset = lineage.get('source_time_offset', 0) or 0
                        scale = lineage.get('source_time_scale', 1)
                        si = offset + scale * si if si is not None else None
                        so = offset + scale * so if so is not None else None
                    if si is None or so is None:
                        reasons.append('No single declared source interval (missing/loop/rate automation)')
                objects[ident] = dict(id=ident, identity=identity, kind=kind, start=start, end=end, source_in=si, source_out=so,
                    text=text, parent=(raw.get('ancestry') or [{}, {}])[1].get('selector') if len(raw.get('ancestry') or []) > 1 else None,
                    evidence=dict(selector=raw.get('selector'), dom_id=raw.get('dom_id'), binding=bound,
                                  html_file=node.get('file') if node else None, authored_attrs=node['attrs'] if node else None,
                                  word_evidence=raw.get('_word_evidence'),
                                  renderer_clock_samples=0, renderer_clock_max_declared_error_seconds=None),
                    unknown_reasons=reasons, _local_source=[local_si, local_so], _authored_signatures=set(), _identity_signatures=set(),
                    _clock_samples=[], _runtime_rates=set(), _runtime_loop=False, _runtime_clock_required=bool(node and node.get('runtime_media_clock')),
                    _lineage=lineage, _known_initial_source=finite(injected.get('media_start')) or bool(node and not node.get('runtime_media_clock') and local_si is not None))
            item = objects[ident]
            signature = tuple((raw.get('authored_timing') or {}).get(k) for k in ['start', 'duration', 'media_start'])
            item['_authored_signatures'].add(signature)
            item['_identity_signatures'].add((raw.get('source'), text))
            if finite(raw.get('playback_rate')):
                item['_runtime_rates'].add(raw['playback_rate'])
            item['_runtime_loop'] = item['_runtime_loop'] or raw.get('loop') is True
            # Diagnostic only: declared parameters are not silently replaced by
            # opacity gates or by renderer clamping/decoding quantization.
            st = seconds(raw.get('source_time')); a, b = item['_local_source']
            if st is not None and t is not None and item['start'] is not None and item['end'] is not None and item['end'] > item['start'] and item['start'] <= t < item['end'] and a is not None and b is not None:
                expected = a + (b - a) * (t - item['start']) / (item['end'] - item['start'])
                item['evidence']['renderer_clock_samples'] += 1
                item['evidence']['renderer_clock_max_declared_error_seconds'] = max(
                    item['evidence']['renderer_clock_max_declared_error_seconds'] or 0., abs(st - expected))
            if st is not None and t is not None and item['start'] is not None and item['end'] is not None and item['start'] <= t < item['end']:
                item['_clock_samples'].append((t, st))
    result = list(objects.values())
    for item in result:
        samples = item.pop('_clock_samples'); rates = item.pop('_runtime_rates'); loop = item.pop('_runtime_loop')
        required = item.pop('_runtime_clock_required'); lineage = item.pop('_lineage'); local_a, local_b = item['_local_source']
        known_initial = item.pop('_known_initial_source')
        if item['kind'] == 'dynamic':
            declared_rate = ((local_b - local_a) / (item['end'] - item['start'])) if local_a is not None and local_b is not None and item['end'] > item['start'] else None
            required = required or any(declared_rate is None or abs(r - declared_rate) > 1e-6 for r in rates)
            invalid_clock = loop or lineage.get('source_time_transform_unknown')
            if len(samples) >= 2 and samples[-1][0] > samples[0][0] and not invalid_clock and not lineage.get('frozen_frame'):
                t0, s0 = samples[0]; t1, s1 = samples[-1]; rate = (s1 - s0) / (t1 - t0)
                residual = max(abs(s - (s0 + rate * (t - t0))) for t, s in samples)
                item['evidence']['renderer_clock_affine_max_residual_seconds'] = residual
                if residual > 1/30 + 1e-6 or rate <= 0:
                    invalid_clock = True
                elif required or (item['evidence']['renderer_clock_max_declared_error_seconds'] or 0) > 1/30 + 1e-6:
                    a = s0 + rate * (item['start'] - t0); b = s0 + rate * (item['end'] - t0)
                    offset = lineage.get('source_time_offset', 0) or 0; scale = lineage.get('source_time_scale', 1)
                    item['source_in'], item['source_out'] = offset + scale * a, offset + scale * b
                    item['evidence']['source_interval_origin'] = 'capture-verified constant renderer clock, mapped to original source'
            elif required and not lineage.get('frozen_frame'):
                invalid_clock = True
            if invalid_clock:
                item['source_out'] = None
                if not known_initial or lineage.get('source_time_transform_unknown'):
                    item['source_in'] = None
                item['unknown_reasons'].append('Loop, unsupported source mapping, or non-affine/unverified runtime source clock')
        if len(item.pop('_identity_signatures')) > 1:
            item['identity'] = None
            item['unknown_reasons'].append('One runtime node changes source/text identity during delivery')
        if len(item.pop('_authored_signatures')) > 1:
            item['start'] = item['end'] = item['source_in'] = item['source_out'] = None
            item['unknown_reasons'].append('Authored timing attributes change during delivered capture')
        item.pop('_local_source')
    return result

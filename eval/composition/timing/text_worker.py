"""CPU-only evaluation of saved Text objects; original states/media untouched."""
import copy
import csv
import hashlib
import json
import math
import os

EVAL_REQUIRE_HOST = os.environ.get('PRPRODUCER_EVAL_REQUIRE_HOST', '')
EVAL_CPUS = {int(x) for x in os.environ.get('PRPRODUCER_EVAL_CPUS', '').split(',') if x.strip()}
import re
import socket
import sys
from collections import defaultdict, Counter
from pathlib import Path

P = Path(__file__).resolve().parent
TRAIN = P.parent
SKILL = TRAIN / 'composition_skill_full841_isolated_20261107'
OUT = P / 'text_results'
sys.path[:0] = [str(TRAIN), str(SKILL)]
from core_sequence_state_reward import find_sequence, sequence_clips, _properties, _component_name, _seconds
from text_metrics import FIELDS, native_style, css_style, compare
from stream_array import array_items


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.writing')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def title_assets(reference, catalog):
    aliases = defaultdict(dict)
    for r in reference:
        source = r.get('source') or ''
        if not source.startswith('project-item:') or not r.get('content'): continue
        item = catalog['items'].get(source.split(':',1)[1], {})
        if item.get('identity'):
            aliases[item['identity']][(r['content'],r.get('layer',0))] = r
    return aliases


def native_objects(sequence, resolved=None, fallback_metadata=None, catalog=None, reference_titles=()):
    result = []; evidence = []
    height = float((sequence.get('frame_size') or {}).get('height') or 1080)
    fallback = {}
    if fallback_metadata:
        for track in fallback_metadata.get('video_tracks') or []:
            for clip in track.get('clips') or []:
                fallback[clip.get('node_id')] = clip
    for track in sequence.get('video_tracks') or []:
        if track.get('muted') is True: continue
        for clip in track.get('clips') or []:
            if clip.get('disabled') is True: continue
            item = clip.get('project_item') or {}
            components = list(clip.get('components') or [])
            if not any(_component_name(c) in ('AE.ADBE Text', 'AE.ADBE Shape') for c in components):
                components += item.get('generated_components') or []
            texts = []
            for c in components:
                if _component_name(c) != 'AE.ADBE Text': continue
                for prop in _properties(c):
                    v = prop.get('value')
                    if isinstance(v, dict) and isinstance(v.get('text'), str) and v['text'].strip():
                        texts.append(v); break
                    if 'source text' in str(prop.get('display_name', '')).casefold() and isinstance(v, str) and v.strip():
                        texts.append({'text': v, '_style_unknown': True}); break
            origin = 'Explicit active Source Text; all native text layers retained'
            if not texts:
                texts_payload = item.get('text_content')
                fallback_clip = fallback.get(clip.get('node_id'))
                if not texts_payload and fallback_clip:
                    fitem = fallback_clip.get('project_item') or {}
                    if fitem.get('node_id') == item.get('node_id'):
                        texts_payload = fitem.get('text_content')
                        origin = 'Existing native PR identity recovery, exact sequence/clip/source ID; style not substituted'
                if isinstance(texts_payload, list):
                    texts = [{'text': t, '_style_unknown': True} for t in texts_payload if isinstance(t, str) and t.strip()]
                    if origin.startswith('Explicit'): origin = 'Explicit project-item text_content; native style unavailable'
            # A supplied raster/video title is identifiable only from explicit
            # supplied text, never its name/caption or an OCR guess.
            if not texts and catalog:
                v = catalog['items'].get(item.get('node_id'), {})
                exact = [r for r in reference_titles if r.get('source') == 'project-item:'+str(item.get('node_id'))]
                linked = [key for key, val in catalog['items'].items() if v.get('identity') and val.get('identity') == v['identity']]
                ambiguous = len(linked)>1
                if exact and ambiguous:
                    texts = [{'text': None, '_style_unknown': True, '_unknown_reason': 'Shared source/placeholder hash cannot prove which native graphic glyphs are actually present'}]
                    origin = 'Exact native source slot retained, but shared placeholder has unverified text representation'
                names = list(dict.fromkeys(r['content'] for r in exact)) if not ambiguous else []
                if not names and not ambiguous:
                    names = [k for k, identity in catalog.get('text_aliases', {}).items() if v.get('identity') and identity == v['identity']]
                if names:
                    texts = [{'text': name, '_style_unknown': True} for name in names]
                    origin = 'Exact frozen supplied-text/source correspondence; raster title style unknown'
            for layer, source in enumerate(texts):
                style = {k: None for k in FIELDS} if source.get('_style_unknown') else native_style(source, height, resolved)
                result.append(dict(id=f"video:{track.get('index')}:{clip.get('node_id')}:text:{layer}",
                                   content=source['text'], style=style, layer=layer,
                                   source=('project-item:' + str(item['node_id'])) if item.get('node_id') else None,
                                   start=_seconds(clip.get('start')), end=_seconds(clip.get('end')),
                                   evidence={'origin': origin, 'source_text': source,
                                             'font_basis': 'decoded native face; saved rendering substitution used when available'}))
    return result


def prepare_references(ids, source_hashes):
    groups = defaultdict(list)
    frozen = {}
    for ident in ids:
        ref = load(P / 'references' / (ident + '.json')); frozen[ident] = ref
        groups[ref['evidence']['original_gt']].append(ident)
    refs = {}
    for path, selected in sorted(groups.items()):
        data = Path(path).read_bytes(); digest = hashlib.sha256(data).hexdigest()
        assert all(frozen[i]['evidence']['original_gt_sha256'] == digest for i in selected), 'Frozen original GT changed'
        source_hashes[path] = digest
        gt = json.loads(data)
        for ident in selected:
            seq_id = ident.rsplit('_', 1)[1]
            seq = find_sequence(gt, 'sequence:' + seq_id)
            meta_path = SKILL / 'results/pr_metadata' / ident / 'sequence.json'
            metadata = load(meta_path) if meta_path.exists() else None
            if metadata:
                assert (metadata.get('project_item') or {}).get('node_id') == seq_id
                source_hashes[str(meta_path)] = sha(meta_path)
            objects = native_objects(seq, fallback_metadata=metadata, catalog=frozen[ident]['catalog'])
            refs[ident] = objects
            save(OUT / 'references' / (ident + '.json'), {'objects': objects, 'original_gt': path,
                 'original_gt_sha256': digest, 'identity_recovery': str(meta_path) if metadata else None,
                 'note': 'Recovered text strings only; no PR font/style or geometry replaces frozen supplied data.'})
        print('REFERENCES', len(refs), '/', len(ids), flush=True)
    return refs, frozen


def render_fonts(folder):
    paths = sorted(Path(folder).glob('step_*/render/manifest.json'))
    if not paths: return {}, None
    p = paths[-1]
    try:
        data = load(p)
        return data.get('font_resolutions', {}), str(p)
    except (ValueError, OSError):
        return {}, None


def read_header(path):
    return {'canvas': list(array_items(path, 'canvas')), 'nodes': list(array_items(path, 'nodes'))}


def raw_text_prediction(row, reference, source_hashes):
    """Fallback to the exact delivered capture, without starting a browser."""
    from structural_v5.materials import group_reference_titles
    nodes = {}; samples = {}; variants = defaultdict(lambda: {k:set() for k in FIELDS}); contents = defaultdict(set)
    digest = hashlib.sha256(); height = None
    with Path(row['capture']).open('rb') as f:
        for line in f:
            digest.update(line)
            frame = json.loads(line)
            height = height or float(frame['viewport'][1])
            for raw in frame.get('nodes') or []:
                text = copy.deepcopy(raw.get('text'))
                if not text or not isinstance(text.get('content'),str) or not text['content'].strip():continue
                ident = raw['id']
                if 'color' not in text:
                    rgba = re.fullmatch(r'rgba?\(\s*([\d.]+)[, ]+([\d.]+)[, ]+([\d.]+)(?:\s*[,/]\s*([\d.]+))?\s*\)',text.get('color_css',''))
                    if rgba:text['color']=[float(rgba[i])/255 for i in (1,2,3)]+[float(rgba[4]) if rgba[4] else 1.]
                style = css_style(text,height)
                for k,v in style.items():variants[ident][k].add(json.dumps(v,sort_keys=True))
                contents[ident].add(text['content'])
                ancestors=[a['selector'] for a in raw.get('ancestry',[]) if a.get('selector')]
                nodes.setdefault(ident,dict(id=ident,kind='video',text_content=text['content'],dom_selector=raw.get('selector'),
                     dom_ancestors=ancestors,dom_order=raw.get('paint_order'),text_group_parent=ancestors[1] if len(ancestors)>1 else None))
                samples.setdefault(ident,dict(id=ident,text=text,text_members=[],alpha=raw.get('alpha',0) or 0,
                     visible=raw.get('displayed',True),active=True,quad=raw.get('quad'),paint_order=raw.get('paint_order',0)))
    assert digest.hexdigest()==row['capture_sha256'],'Frozen delivered capture changed'
    source_hashes[row['capture']]=row['capture_sha256']
    mini={'nodes':list(nodes.values()),'frames':[dict(index=0,time=0,nodes=list(samples.values()))],'unsupported':[]}
    mini=group_reference_titles({'nodes':[{'text_content':r['content']} for r in reference if r.get('content')]},mini)
    framed={n['id']:n for n in mini['frames'][0]['nodes']};out=[]
    for n in mini['nodes']:
        sample=framed.get(n['id'],{}); members=n.get('material_members') or [n['id']]
        texts=[m.get('text') for m in sample.get('text_members',[]) if m.get('text')] or [sample.get('text',{})]
        styles=[css_style(t,height) for t in texts]
        style={k:styles[0][k] if all(s[k]==styles[0][k] for s in styles) and all(len(variants[m][k])<=1 for m in members) else None for k in FIELDS}
        dynamic=any(len(contents[m])>1 for m in members)
        out.append(dict(id=n['id'],content=None if dynamic else n['text_content'],style=style,layer=0,source=None,
            evidence={'origin':'Exact hash-bound delivered raw browser capture','capture':row['capture'],
                      'capture_sha256':row['capture_sha256'],'word_members':sample.get('text_members'),
                      'actual_text':sample.get('text'),'group_evidence':n.get('title_group_evidence'),'dynamic_content':dynamic}))
    return out


def append_bound_titles(objects,row,reference,frozen,source_hashes):
    aliases=title_assets(reference,frozen['catalog'])
    path=P/'cases/skill_ds'/(row['id']+'.json')
    prior=load(path)
    source_hashes[str(path)]=sha(path)
    for node in prior['prediction']:
        if node.get('text') or not (node.get('evidence',{}).get('binding') or {}).get('verified'):continue
        titles=list(aliases.get(node.get('identity'),{}).values())
        if not titles:continue
        linked=[key for key,val in frozen['catalog']['items'].items() if val.get('identity')==node.get('identity')]
        if len(linked)>1:
            objects.append(dict(id=node['id']+':unknown-text',content=None,style={k:None for k in FIELDS},source=None,layer=0,
                 start=node.get('start'),end=node.get('end'),evidence={'origin':'Shared placeholder/source hash; text presence or semantic graphic slot not identifiable',
                 'candidate_titles':[t['content'] for t in titles], 'binding':node['evidence']['binding'],'interval_identity_report':str(path)}))
            continue
        for title in titles:
            objects.append(dict(id=node['id']+':text:'+str(title.get('layer',0)),content=title['content'],
                 style={k:None for k in FIELDS},source=title.get('source'),layer=title.get('layer',0),
                 start=node.get('start'),end=node.get('end'),evidence={'origin':'Exact provided source identity and retained recovered title string; style unknown',
                 'binding':node['evidence']['binding'],'interval_identity_report':str(path)}))
    return objects


def skill_prediction(row, reference, frozen, source_hashes):
    from structural_v5.materials import group_reference_titles
    report_path = SKILL / 'composition_eval_release_20261109/cases' / row['id'] / 'comparison.json'
    if report_path.exists():
        published = load(report_path).get('publication', {})
        path = published.get('prediction_observations')
        expected = published.get('prediction_observations_sha256')
    else:
        path = expected = None
    if not path:
        return append_bound_titles(raw_text_prediction(row,reference,source_hashes),row,reference,frozen,source_hashes)
    header = read_header(path)
    text_nodes = [n for n in header['nodes'] if n.get('text_content')]
    source_hashes[str(report_path)] = sha(report_path)
    source_hashes[path] = expected
    # Source hash belongs to the existing independent publication verification;
    # hash it afresh while streaming candidate observations below.
    if not text_nodes:
        # No DOM text is present. A supplied baked title may still be retained.
        objects = []
    else:
        samples = {}; variants = defaultdict(lambda: {k: set() for k in FIELDS}); contents = defaultdict(set)
        height = float(header['canvas'][1])
        wanted = {n['id'] for n in text_nodes}
        for frame in array_items(path, 'frames'):
                for node in frame.get('nodes') or []:
                    if node['id'] not in wanted or not node.get('text'): continue
                    # Grouped words retain actual individual text samples.
                    texts = [p.get('text') for p in node.get('text_members', []) if p.get('text')] or [node['text']]
                    styles = [css_style(t, height) for t in texts]
                    combined = {k: styles[0][k] if all(s[k] == styles[0][k] for s in styles) else None for k in FIELDS}
                    for k, v in combined.items(): variants[node['id']][k].add(json.dumps(v, sort_keys=True))
                    contents[node['id']].add(node['text'].get('content'))
                    samples.setdefault(node['id'], copy.deepcopy(node))
        assert sha(path) == expected, 'Published text observation changed'
        mini = {'nodes': text_nodes, 'frames': [{'index': 0, 'time': 0, 'nodes': list(samples.values())}], 'unsupported': []}
        mini = group_reference_titles({'nodes': [{'text_content': r['content']} for r in reference if r.get('content')]}, mini)
        frame_nodes = {n['id']: n for n in mini['frames'][0]['nodes']}
        objects = []
        for n in mini['nodes']:
            sample = frame_nodes.get(n['id'], {})
            members = n.get('material_members') or [n['id']]
            texts = [p.get('text') for p in sample.get('text_members', []) if p.get('text')] or ([sample['text']] if sample.get('text') else [])
            styles = [css_style(t, height) for t in texts]
            style = {}
            for k in FIELDS:
                v = styles[0][k] if styles and all(s[k] == styles[0][k] for s in styles) else None
                if any(len(variants[m][k]) > 1 for m in members): v = None
                style[k] = v
            dynamic_content = any(len(contents[m]) > 1 for m in members)
            objects.append(dict(id=n['id'], content=None if dynamic_content else n.get('text_content'), style=style,
                                source=None, layer=0, evidence={'observations': path, 'observations_sha256': expected,
                                 'word_members': sample.get('text_members'), 'actual_text': sample.get('text'),
                                 'group_evidence': n.get('title_group_evidence'), 'dynamic_content': dynamic_content}))
    # Preserve explicitly supplied raster/video titles as objects, but do not
    # invent their native font/style from a filename or a reference template.
    return append_bound_titles(objects,row,reference,frozen,source_hashes)


def main(pilot=None):
    global OUT
    assert not EVAL_REQUIRE_HOST or socket.gethostname() == EVAL_REQUIRE_HOST
    assert set(os.sched_getaffinity(0)) <= {152, 153}
    inventory = load(P / 'inventory.json')
    if pilot:
        OUT = P / 'text_pilot'
        inventory['cases'] = [r for r in inventory['cases'] if r['id'] in pilot]
    source_hashes = {'inventory.json': sha(P / 'inventory.json'), 'text_metrics.py': sha(P / 'text_metrics.py'), 'text_worker.py': sha(__file__),
                     'stream_array.py': sha(P / 'stream_array.py')}
    refs, frozen = prepare_references(sorted({r['id'] for r in inventory['cases']}), source_hashes)
    save(OUT / 'REFERENCE_INDEX.json', {'ids': list(refs), 'source_hashes': source_hashes})
    rows = []; errors = []
    for i, row in enumerate(inventory['cases']):
        result = dict(method=row['method'], id=row['id'], split=row['split'], status=row['status'],
                      text=None, text_content=None, text_style=None, measured_objects=0, unknown_objects=0)
        if row['status'] == 'ready':
            try:
                if row['kind'] == 'native':
                    assert sha(row['state']) == row['state_sha256'], 'Frozen terminal state changed'
                    state = load(row['state']); seq = find_sequence(state, row['sequence'])
                    fonts, font_path = render_fonts(row.get('folder', Path(row['state']).parent))
                    pred = native_objects(seq, resolved=fonts, catalog=frozen[row['id']]['catalog'], reference_titles=refs[row['id']])
                    for n in pred: n['evidence']['saved_font_manifest'] = font_path
                    source_hashes[row['state']] = row['state_sha256']
                else:
                    pred = skill_prediction(row, refs[row['id']], frozen[row['id']], source_hashes)
                report = compare(refs[row['id']], pred)
                path = OUT / 'cases' / row['method'] / (row['id'] + '.json')
                save(path, report)
                result.update(status='not_applicable' if report['not_applicable'] else 'evaluated', text=report['score'],
                              text_content=report['content'], text_style=report['style'],
                              measured_objects=report['measured_objects'], unknown_objects=report['unknown_objects'],
                              content_objects=report['content_objects'], style_objects=report['style_objects'],
                              report=str(path), missing_text=len(report['missing']), extra_text=len(report['extra']))
            except Exception as e:
                result.update(status='extraction_unknown', error=f'{type(e).__name__}: {e}')
                errors.append(result)
        rows.append(result)
        if (i + 1) % 100 == 0:
            save(OUT / 'PROGRESS.json', {'processed': i+1, 'total': len(inventory['cases']), 'errors': len(errors)})
            print('TEXT', i+1, '/', len(inventory['cases']), 'errors', len(errors), flush=True)
    aggregate = {}
    for method in sorted({r['method'] for r in rows}):
        for split in ['old', 'new', 'all']:
            selected = [r for r in rows if r['method'] == method and (split == 'all' or r['split'] == split)]
            if not selected: continue
            scores = {}
            for field in ['text', 'text_content', 'text_style']:
                vals = [r[field] for r in selected if r[field] is not None]
                scores[field] = {'mean': math.fsum(vals) / len(vals) if vals else None, 'n': len(vals)}
            aggregate[method + ':' + split] = dict(metrics=scores, statuses=dict(Counter(r['status'] for r in selected)),
                  measured_objects=sum(r['measured_objects'] for r in selected), unknown_objects=sum(r['unknown_objects'] for r in selected))
    final = {'status': 'finished', 'processed': len(rows), 'total': len(inventory['cases']), 'aggregate': aggregate,
             'source_hashes': source_hashes, 'cases': rows, 'errors': errors,
             'rule': 'Content .7 + style .3; seven common scalar styles; object then sequence equal. Missing/extra zero; no text N/A; any required unknown style keeps matched full Text unknown. Content is separately reported.'}
    save(OUT / 'RESULTS.json', final)
    with (OUT / 'RESULTS.csv').open('w') as f:
        fields = sorted(set().union(*(set(r) for r in rows)))
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)
    save(OUT / 'PROGRESS.json', {'status': 'finished', 'processed': len(rows), 'total': len(rows), 'errors': len(errors)})
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', nargs='+')
    main(parser.parse_args().pilot)

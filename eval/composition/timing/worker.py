"""CPU-only restatistics of frozen saved states and capture-bound HTML."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import socket
import os

EVAL_REQUIRE_HOST = os.environ.get('PRPRODUCER_EVAL_REQUIRE_HOST', '')
EVAL_CPUS = {int(x) for x in os.environ.get('PRPRODUCER_EVAL_CPUS', '').split(',') if x.strip()}
import sys
import time
import traceback

from adapters import TRAIN, digest, make_catalog, native_objects, load_html, skill_objects
from intervals import compare, METRICS
from inventory import OUT, FROZEN, SKILL, save

PR = TRAIN / 'composition_skill_full841_20261107/results/pr'


def guard():
    host = socket.gethostname()
    if EVAL_REQUIRE_HOST and (host != EVAL_REQUIRE_HOST or (hasattr(os, 'sched_getaffinity') and set(os.sched_getaffinity(0)) != EVAL_CPUS)):
        raise RuntimeError(f'Expected host {EVAL_REQUIRE_HOST} on dedicated CPUs '
                           f'{sorted(EVAL_CPUS)}, got {host}')
    print('EXECUTION_HOST', host, flush=True)


def hashes():
    names = ['intervals.py', 'adapters.py', 'worker.py', 'inventory.py', 'test_intervals.py', 'test_adapters.py']
    names += ['../core_sequence_state_reward.py',
              '../composition_skill_full841_isolated_20261107/structural_v5/materials.py',
              '../composition_skill_full841_isolated_20261107/normalize_capture.py',
              '../composition_skill_full841_isolated_20261107/effect_replay_args.py',
              '../composition_skill_full841_isolated_20261107/render_cli_argument_spec.json']
    return {name: digest(OUT / name) for name in names}


def prepare_references(groups):
    from core_sequence_state_reward import find_sequence
    by_gt = defaultdict(list)
    for g in groups:
        by_gt[g['state_json']].append(g)
    refs = {}; manifest = []
    for path, items in by_gt.items():
        try:
            blob = Path(path).read_bytes(); source_sha = hashlib.sha256(blob).hexdigest()
            state = json.loads(blob); del blob
            for g in items:
                try:
                    mapping_path = PR / g['id'] / 'source_correspondence.json'
                    mapping = json.load(mapping_path.open())
                    if mapping['gt_sha256'] != source_sha or mapping['sequence'] != g['sequence_alias'].split(':')[-1]:
                        raise ValueError('Original GT/source correspondence mismatch')
                    sequence = find_sequence(state, g['sequence_alias'])
                    payload_path = SKILL / 'results/cases' / g['id'] / 'composition_input.json'
                    payload = json.load(payload_path.open())
                    catalog = make_catalog(mapping, sequence, payload)
                    objects = native_objects(sequence, catalog)
                    ref = dict(id=g['id'], objects=objects, catalog=catalog,
                               evidence=dict(original_gt=path, original_gt_sha256=source_sha,
                                             source_correspondence=str(mapping_path), source_correspondence_sha256=digest(mapping_path),
                                             supplied_input=str(payload_path), supplied_input_sha256=digest(payload_path)))
                    save(OUT / 'references' / (g['id'] + '.json'), ref); refs[g['id']] = ref
                    manifest.append(dict(id=g['id'], status='ready', objects=len(objects)))
                except Exception as error:
                    manifest.append(dict(id=g['id'], status='unavailable', error=type(error).__name__ + ': ' + str(error)))
            del state
        except Exception as error:
            manifest.extend(dict(id=g['id'], status='unavailable', error=type(error).__name__ + ': ' + str(error)) for g in items)
        save(OUT / 'REFERENCE_PROGRESS.json', dict(processed=len(manifest), total=len(groups), cases=manifest))
        print('REFERENCES', len(manifest), '/', len(groups), flush=True)
    return refs


def extract_skill(row, catalog):
    sys.path.insert(0, str(SKILL))
    from structural_v5.materials import bind, prepare_paint
    from effect_replay_args import project_root
    receipt = json.load(open(row['receipt']))
    if digest(row['receipt']) != row['receipt_sha256']:
        raise ValueError('Frozen capture receipt changed')
    root = project_root(receipt['argv'], receipt['cwd'])
    lineage_path = Path(row['folder']) / 'timeline/analyses/fullv1/media_lineage.json'
    lineage = json.load(lineage_path.open())['nodes']
    evidence = dict(capture=row['capture'], capture_sha256=row['capture_sha256'],
                    lineage=str(lineage_path), lineage_sha256=digest(lineage_path), receipt=row['receipt'])
    for name in ['wordmark_lineage.json', 'crop_alpha_lineage.json']:
        path = SKILL / 'structural_v5' / name
        if path.exists():
            extra = json.load(path.open())['nodes']
            for p, value in extra.items():
                proof = value['pixel_proof']
                if digest(p) != proof['output_sha256'] or digest(proof['source']) != proof['source_sha256']:
                    raise ValueError('Supplemental source lineage changed')
                lineage[p] = value
            evidence[name] = dict(path=str(path), sha256=digest(path))
    allowed = set(catalog['identities'])

    def binding(url):
        value = bind(url, root, allowed, lineage)
        value['lineage'] = lineage.get(value.get('path'), {})
        return value

    nodes, html_reasons = load_html(receipt, entry=str(root / 'index.html'))
    stream_hash = hashlib.sha256(); observed = 0

    def records():
        nonlocal observed
        with open(row['capture'], 'rb') as handle:
            for line in handle:
                stream_hash.update(line)
                if line.strip():
                    observed += 1
                    frame = json.loads(line)
                    yield prepare_paint([frame])[0][0]

    objects = skill_objects(records(), catalog, nodes, binding)
    if stream_hash.hexdigest() != row['capture_sha256']:
        raise ValueError('Original delivered capture changed')
    # The receipt binds this capture to the exact supplied final movie. The
    # movie hash is independently rechecked once per row, without decoding it.
    if digest(row['movie']) != row['movie_sha256']:
        raise ValueError('Original delivered movie changed')
    evidence.update(html_unknown_reasons=html_reasons, capture_records=observed,
                    movie=row['movie'], movie_sha256=row['movie_sha256'], source_html=receipt.get('source_before'))
    return objects, evidence


def summarize(rows):
    output = {}
    for method in sorted({r['method'] for r in rows}):
        for split in ['old', 'new', 'all']:
            selected = [r for r in rows if r['method'] == method and (split == 'all' or r['split'] == split)]
            if not selected:
                continue
            metrics = {}
            for k in METRICS:
                values = [r['metrics'][k] for r in selected if r['status'] == 'evaluated' and r['metrics'][k] is not None]
                metrics[k] = dict(mean=sum(values)/len(values) if values else None, measured_sequences=len(values), total_sequences=len(selected))
            output[method + ':' + split] = dict(statuses=dict(Counter(r['status'] for r in selected)), metrics=metrics)
    return output


def emit(rows, total, status, code_hashes):
    result = dict(status=status, total=total, processed=len(rows), source_hashes=code_hashes,
                  inventory_sha256=digest(OUT / 'inventory.json'), aggregate=summarize(rows), cases=rows,
                  updated_at=time.time(), scope='Declared timeline/source clocks only; no opacity, visibility, rendering, model calls, or combined Timing score')
    save(OUT / 'RESULTS.json', result)
    import csv
    with (OUT / 'RESULTS.csv').open('w', newline='') as f:
        fields = ['method', 'split', 'id', 'status', *METRICS, 'matched', 'missing', 'extra', 'unknown_reference', 'unknown_prediction',
                  'invalid_reference_timeline', 'invalid_prediction_timeline', 'invalid_reference_source', 'invalid_prediction_source', 'report', 'error']
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); writer.writeheader()
        for r in rows:
            writer.writerow({**r, **r.get('metrics', {}), **r.get('counts', {})})


def main():
    guard(); parser = argparse.ArgumentParser(); parser.add_argument('--pilot', action='store_true'); a = parser.parse_args()
    code_hashes = hashes()
    inventory = json.load(open(OUT / 'inventory.json')); groups = json.load(open(FROZEN / 'manifest.json'))['sequences']
    chosen = {'old_63134_000f42a8', 'old_34176_000f4269', 'new_258515_000f42d6'} if a.pilot else None
    selected = [r for r in inventory['cases'] if chosen is None or r['id'] in chosen]
    targets = [g for g in groups if chosen is None or g['id'] in chosen]
    refs = prepare_references(targets)
    rows = []
    for item in selected:
        row = {k: item[k] for k in ['id', 'method', 'split']}
        if item['status'] != 'ready':
            row.update(status='unavailable', error=item.get('reason'), original_status=item.get('original_status'))
        elif item['id'] not in refs:
            row.update(status='unavailable', error='Reference clocks/source correspondence unavailable')
        else:
            try:
                ref = refs[item['id']]
                if item['kind'] == 'native':
                    from core_sequence_state_reward import find_sequence
                    if digest(item['state']) != item['state_sha256']:
                        raise ValueError('Frozen terminal state changed')
                    state = json.load(open(item['state']))
                    pred = native_objects(find_sequence(state, item['sequence']), ref['catalog'])
                    evidence = dict(state=item['state'], state_sha256=item['state_sha256'])
                else:
                    pred, evidence = extract_skill(item, ref['catalog'])
                report = compare(ref['objects'], pred)
                report.update(id=item['id'], method=item['method'], evidence=evidence, reference_evidence=ref['evidence'])
                path = OUT / ('pilot_cases' if a.pilot else 'cases') / item['method'] / (item['id'] + '.json')
                save(path, report)
                row.update(status='evaluated', metrics=report['metrics'], counts=report['counts'], report=str(path), report_sha256=digest(path))
            except Exception as error:
                row.update(status='unavailable', error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
        rows.append(row)
        if len(rows) % 20 == 0 or a.pilot:
            print('STATISTICS', len(rows), '/', len(selected), row['method'], row['id'], row['status'], flush=True)
            emit(rows, len(selected), 'pilot' if a.pilot else 'running', code_hashes)
    if hashes() != code_hashes:
        raise ValueError('Evaluator changed during restatistics')
    emit(rows, len(selected), 'pilot_finished' if a.pilot else 'finished', code_hashes)
    print('FINISHED', len(rows), '/', len(selected), flush=True)


if __name__ == '__main__':
    main()

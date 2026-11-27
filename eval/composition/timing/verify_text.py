"""Independent Text arithmetic and full ledger/CSV/aggregate reconciliation."""
import csv
import hashlib
import json
import math
import socket
from difflib import SequenceMatcher
from pathlib import Path

P = Path(__file__).resolve().parent
OUT = P / 'text_results'
FIELDS = ('font', 'font_size', 'color', 'bold', 'italic', 'tracking', 'alignment')


def mean(values):
    return math.fsum(values) / len(values) if values else None


def norm(v):
    import unicodedata
    return ' '.join(unicodedata.normalize('NFC', str(v or '')).casefold().split())


def closeness(key, x, y):
    if x is None or y is None: return None
    if key == 'color':
        d = math.sqrt(sum((a-b)**2 for a,b in zip(x,y))) / .02
    elif isinstance(x, bool) or isinstance(y, bool):
        d = 0. if bool(x) == bool(y) else 10.
    elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
        tolerance = max(.02 * abs(x), .01 if abs(x) <= 1. else .5)
        d = abs(x-y) / tolerance
    else:
        d = 0. if ' '.join(str(x).strip().casefold().split()) == ' '.join(str(y).strip().casefold().split()) else 10.
    return math.exp(-min(d,20.))


def equal(expected, actual):
    assert expected is None and actual is None or expected is not None and actual is not None and math.isclose(expected, actual, abs_tol=1e-12), (expected, actual)


def check_report(r):
    vals = []; contents = []; styles = []; used_a = set(); used_b = set(); unknown = 0
    fields = {k: [] for k in FIELDS}
    for p in r['pairs']:
        i, j = p['reference'], p['prediction']
        assert i not in used_a and j not in used_b
        used_a.add(i); used_b.add(j)
        a, b = r['reference'][i], r['prediction'][j]
        if a.get('content') is None or b.get('content') is None:
            c = s = score = None; expected_fields = {}
        else:
            c = SequenceMatcher(None, norm(a['content']), norm(b['content'])).ratio()
            expected_fields = {k: closeness(k, (a.get('style') or {}).get(k), (b.get('style') or {}).get(k)) for k in FIELDS}
            s = mean(list(expected_fields.values())) if all(v is not None for v in expected_fields.values()) else None
            score = .7*c + .3*s if s is not None else None
        for key, v in expected_fields.items():
            equal(v, p['fields'][key])
            if v is not None: fields[key].append(v)
        equal(c, p['content']); equal(s, p['style']); equal(score, p['score'])
        if score is None: unknown += 1
        else: vals.append(score)
        if c is not None: contents.append(c)
        if s is not None: styles.append(s)
    for side, index in r['unresolved']:
        assert index not in (used_a if side == 'reference' else used_b)
        unknown += 1
    for side, indices in [('reference', r['missing']), ('prediction', r['extra'])]:
        for i in indices:
            assert i not in (used_a if side == 'reference' else used_b)
            assert r[side][i].get('content') is not None
            vals.append(0.); contents.append(0.)
    equal(mean(vals), r['score']); equal(mean(contents), r['content']); equal(mean(styles), r['style'])
    for k, vs in fields.items(): equal(mean(vs), r['fields'][k])
    assert len(vals) == r['measured_objects'] and unknown == r['unknown_objects']
    population = len(r['pairs']) + len(r['reference']) - len(used_a) + len(r['prediction']) - len(used_b)
    assert len(vals) + unknown == population
    assert r['not_applicable'] == (not r['reference'] and not r['prediction'])


def main():
    assert not EVAL_REQUIRE_HOST or socket.gethostname() == EVAL_REQUIRE_HOST
    data = json.loads((OUT / 'RESULTS.json').read_text())
    assert data['status'] == 'finished' and data['processed'] == data['total'] == 4605
    with (OUT / 'RESULTS.csv').open() as f: csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == len(data['cases'])
    original = json.loads((P / 'inventory.json').read_text())
    assert {(r['method'],r['id']) for r in original['cases']} == {(r['method'],r['id']) for r in data['cases']}
    checked = 0; reports_hashes = {}
    for row, cr in zip(data['cases'], csv_rows):
        assert (row['method'],row['id'],row['status']) == (cr['method'],cr['id'],cr['status'])
        for k in ['text','text_content','text_style']:
            equal(row[k], float(cr[k]) if cr[k] else None)
        if not row.get('report'): continue
        raw = Path(row['report']).read_bytes(); report = json.loads(raw)
        check_report(report)
        equal(report['score'], row['text']); equal(report['content'], row['text_content']); equal(report['style'], row['text_style'])
        assert report['measured_objects'] == row['measured_objects'] and report['unknown_objects'] == row['unknown_objects']
        reports_hashes[row['report']] = hashlib.sha256(raw).hexdigest(); checked += 1
    for key, aggregate in data['aggregate'].items():
        method, split = key.split(':')
        subset = [r for r in data['cases'] if r['method'] == method and (split == 'all' or r['split'] == split)]
        for metric, stat in aggregate['metrics'].items():
            values = [r[metric] for r in subset if r[metric] is not None]
            equal(mean(values),stat['mean']); assert len(values) == stat['n']
    for name in ['text_metrics.py','text_worker.py','stream_array.py','inventory.json']:
        assert hashlib.sha256((P/name).read_bytes()).hexdigest() == data['source_hashes'][name], 'Producer input/code changed: '+name
    proof = dict(status='verified', ledger_rows=len(data['cases']), independently_recomputed_reports=checked,
                 extraction_unknown=len(data['errors']), csv_aggregate_object_coverage_reconciled=True,
                 results_sha256=hashlib.sha256((OUT/'RESULTS.json').read_bytes()).hexdigest(), report_hashes=reports_hashes)
    (OUT/'VERIFICATION.json').write_text(json.dumps(proof,indent=2))
    print(json.dumps({k:v for k,v in proof.items() if k!='report_hashes'}),flush=True)


if __name__ == '__main__': main()

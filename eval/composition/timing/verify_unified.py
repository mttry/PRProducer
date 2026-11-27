"""Independent saved-object arithmetic and CSV aggregate verification."""
import csv
import json
import math
import socket
from pathlib import Path
from unified_timing import sequence_timing

P = Path(__file__).resolve().parent


def main():
    assert not EVAL_REQUIRE_HOST or socket.gethostname() == EVAL_REQUIRE_HOST
    result = json.loads((P / 'UNIFIED_RESULTS.json').read_text())
    rows = list(csv.DictReader((P / 'UNIFIED_RESULTS.csv').open()))
    assert len(rows) == len(result['cases']) == 4605
    checked = 0
    for row, saved in zip(rows, result['cases']):
        assert (row['method'], row['id']) == (saved['method'], saved['id'])
        if saved['status'] != 'evaluated':
            continue
        report = json.loads(Path(saved['timing_evidence']).read_text())
        values = []
        for pair in report['pairs']:
            kind = report['reference'][pair['reference']]['kind']
            t = pair['scores']['timeline_iou']; s = pair['scores']['source_iou']
            if kind == 'static' and t is not None:
                values.append(t)
            elif kind == 'dynamic' and t is not None and s is not None:
                values.append(t / 2 + s / 2)
        values += [0.] * (len(report['missing']) + len(report['extra']))
        expected = sum(values) / len(values) if values else None
        actual = saved['timing']
        assert expected is None and actual is None or expected is not None and actual is not None and math.isclose(expected, actual, abs_tol=1e-12)
        assert len(values) == saved['measured_objects']
        assert (row['timing'] == '') if actual is None else math.isclose(float(row['timing']), actual, abs_tol=1e-12)
        checked += 1
    for key, group in result['groups'].items():
        method, split = key.split(':')
        subset = [r for r in rows if r['method'] == method and (split == 'all' or r['split'] == split)]
        assert len(subset) == group['planned']
        for name, stat in group['metrics'].items():
            vals = [float(r[name]) for r in subset if r[name] != '']
            assert len(vals) == stat['n']
            assert not vals and stat['mean'] is None or vals and math.isclose(sum(vals) / len(vals), stat['mean'], abs_tol=1e-12)
    # Regression: average per object, not average two population means.
    synthetic = {'pairs': [dict(reference=0, prediction=0, scores={'timeline_iou': 1., 'source_iou': 0.}), dict(reference=1, prediction=1, scores={'timeline_iou': 1., 'source_iou': None})],
                 'reference': [{'kind': 'dynamic'}, {'kind': 'static'}], 'prediction': [{}, {}], 'missing': [], 'extra': []}
    assert sequence_timing(synthetic)['score'] == .75
    synthetic['pairs'][0]['scores']['source_iou'] = None
    assert sequence_timing(synthetic) == dict(score=1., measured_objects=1, unknown_objects=1)
    proof = {'status': 'verified', 'evaluated_objects_reports_checked': checked, 'ledger_rows': len(rows), 'csv_and_group_means_reconciled': True}
    (P / 'UNIFIED_VERIFICATION.json').write_text(json.dumps(proof, indent=2))
    print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    main()

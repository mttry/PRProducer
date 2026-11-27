"""Inventory saved per-match Text values without changing their formula."""
import json
import math
import socket
from collections import Counter, defaultdict
from pathlib import Path

P = Path(__file__).resolve().parent


def main():
    assert not EVAL_REQUIRE_HOST or socket.gethostname() == EVAL_REQUIRE_HOST
    rows = json.loads((P / 'inventory.json').read_text())['cases']
    groups = defaultdict(Counter); cases = []; samples = []
    for row in rows:
        if row['kind'] != 'native' or row['status'] != 'ready' or row['method'] == 'ds_editor_legacy':
            continue
        path = Path(row['folder']) / 'metrics.json'
        metric = json.loads(path.read_text())
        key = row['method'] + ':' + row['split']; c = groups[key]
        c['sequences'] += 1
        pair_values = []
        for m in metric['matches']:
            if m.get('textScore') is None:
                continue
            pair_values.append(m['textScore']); c['scored_text_pairs'] += 1
            for side in ['gt', 'pred']:
                if m[side].get('text_style'):
                    c[side + '_style_present'] += 1
                if any(isinstance(v, dict) for v in m[side].get('text_style', {}).values()):
                    c[side + '_structured_style'] += 1
            if len(samples) < 3:
                samples.append({'id': row['id'], 'source': str(path), 'gt': m['gt'], 'pred': m['pred'], 'existing_textScore': m['textScore']})
        missing = sum(bool(x.get('text')) for x in metric.get('missing', []))
        extra = sum(bool(x.get('text')) for x in metric.get('extra', []))
        c['known_missing_text'] += missing; c['known_extra_text'] += extra
        values = pair_values + [0.] * (missing + extra)
        c['sequences_with_measured_text'] += bool(values)
        cases.append({'method': row['method'], 'id': row['id'], 'split': row['split'], 'existing_pair_values': pair_values,
                      'known_missing_text': missing, 'known_extra_text': extra,
                      'existing_text_mean': math.fsum(values) / len(values) if values else None, 'source': str(path)})
    out = {'status': 'finished', 'scope': 'Inventory of saved native first-text-per-clip scoring. Not a substitute for the pending cross-framework text adapter.',
           'groups': dict(groups), 'samples': samples, 'cases': cases}
    (P / 'TEXT_EXISTING_PAIR_AUDIT.json').write_text(json.dumps(out, indent=2))
    print(json.dumps({'status': out['status'], 'groups': out['groups']}, indent=2), flush=True)


if __name__ == '__main__':
    main()

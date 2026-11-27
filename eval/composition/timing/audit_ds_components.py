"""Read-only decomposition of existing scores; no rescoring or GT changes."""
import json
import socket
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    assert not EVAL_REQUIRE_HOST or socket.gethostname() == EVAL_REQUIRE_HOST
    inventory = json.loads((HERE / 'inventory.json').read_text())
    totals = defaultdict(Counter)
    for row in inventory['cases']:
        if row['split'] != 'new' or row['status'] != 'ready' or row['method'] not in ['sft6830', 'ds_editor_original', 'ds_editor_shared_track']:
            continue
        data = json.loads((Path(row['folder']) / 'metrics.json').read_text())
        c = totals[row['method']]
        c['sequences'] += 1
        for k, v in data.get('counts', {}).items():
            if isinstance(v, (float, int)):
                c[k] += v
        for match in data.get('matches', []):
            c['matches'] += 1
            g = match['gt'].get('components', [])
            p = match['pred'].get('components', [])
            for name, component in [('motion', 'AE.ADBE Motion'), ('opacity', 'AE.ADBE Opacity')]:
                if component in g:
                    c['gt_' + name] += 1
                    if component not in p:
                        c['pred_missing_' + name] += 1
            category = match.get('effect', {}).get('categories', {}).get('layout', {})
            if category.get('applicable'):
                c['layout_applicable_matches'] += 1
                if category.get('score') == 0:
                    c['layout_zero_matches'] += 1
                    if category.get('missingSubjects', 0) > 0 and category.get('matchedSubjects') == 0:
                        c['layout_zero_no_matched_subject'] += 1
    out = {'status': 'read_only_audit_finished', 'groups': dict(totals),
           'limitation': 'Counts identify absent components and scoring zero mechanism; no claim that omitted GT transforms were all default or visually correct.'}
    (HERE / 'DS_COMPONENT_AUDIT.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
    main()

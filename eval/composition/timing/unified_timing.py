"""User-approved object-level 1:1 Timing; preserves all prior evaluations."""
import csv
import hashlib
import json
import math
import socket
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get('PRPRODUCER_EVAL_ROOT', Path(__file__).resolve().parents[2]))
HERE = ROOT / 'timing_interval_eval_20261110'


def combine(kind, timeline, source):
    if timeline is None:
        return None
    if kind == 'static':
        return timeline
    if kind == 'dynamic' and source is not None:
        return (timeline + source) / 2
    return None


def sequence_timing(report):
    values = []
    unknown = 0
    paired_a = set(); paired_b = set()
    for p in report['pairs']:
        paired_a.add(p['reference']); paired_b.add(p['prediction'])
        value = combine(report['reference'][p['reference']]['kind'],
                        p['scores']['timeline_iou'], p['scores']['source_iou'])
        if value is None:
            unknown += 1
        else:
            values.append(value)
    # Known missing/extra objects score zero, including missing source fields.
    for side in ['missing', 'extra']:
        values.extend([0.] * len(report[side]))
    unknown += len(report['reference']) - len(paired_a) - len(report['missing'])
    unknown += len(report['prediction']) - len(paired_b) - len(report['extra'])
    population = len(report['pairs']) + len(report['reference']) - len(paired_a) + len(report['prediction']) - len(paired_b)
    assert len(values) + unknown == population
    return {'score': math.fsum(values) / len(values) if values else None,
            'measured_objects': len(values), 'unknown_objects': unknown}


def read(path):
    return json.loads(Path(path).read_text())


def main():
    assert not EVAL_REQUIRE_HOST or socket.gethostname() == EVAL_REQUIRE_HOST
    assert combine('static', .8, None) == .8
    assert combine('dynamic', .8, .4) == .6000000000000001
    assert combine('dynamic', .8, None) is None
    assert combine('unknown', .8, .4) is None
    source = read(HERE / 'RESULTS.json')
    assert hashlib.sha256((HERE / 'RESULTS.json').read_bytes()).hexdigest() == read(HERE / 'VERIFICATION.json')['result_sha256']
    inventory = {(r['method'], r['id']): r for r in read(HERE / 'inventory.json')['cases']}
    skill_path = ROOT / 'composition_skill_full841_isolated_20261107/composition_eval_release_20261109/FULL_RESULTS.csv'
    skill = {r['id']: r for r in csv.DictReader(skill_path.open())}
    legacy_path = ROOT / 'composition_experiments_20261102/deepseek_validation60/multi/terminal_state_metrics.json'
    legacy = {r['models']['deepseek']['terminalState']: r['models']['deepseek']['metrics'] for r in read(legacy_path)['trajectories']}
    rows = []
    for row in source['cases']:
        item = dict(method=row['method'], id=row['id'], split=row['split'], status=row['status'],
                    layout=None, timing=None, relation=None, effect=None, text=None,
                    measured_objects=0, unknown_objects=0)
        if row['status'] == 'evaluated':
            report = read(row['report'])
            timing = sequence_timing(report)
            item.update(timing=timing['score'], measured_objects=timing['measured_objects'], unknown_objects=timing['unknown_objects'])
            item['timing_evidence'] = row['report']
            original = inventory[row['method'], row['id']]
            if row['method'] == 'skill_ds':
                prior = skill.get(row['id'], {})
                if prior.get('status') == 'evaluated':
                    item.update(layout=float(prior['layout']) if prior.get('layout') else None,
                                relation=float(prior['relation_visual']) if prior.get('relation_visual') else None)
                    item['structural_evidence'] = prior['report']
            else:
                if row['method'] == 'ds_editor_legacy':
                    scores = legacy[original['state']]
                    item['structural_evidence'] = str(legacy_path)
                else:
                    path = Path(original['folder']) / 'metrics.json'
                    data = read(path)
                    scores = data['scores']
                    item['structural_evidence'] = str(path)
                for key in ['layout', 'relation', 'effect']:
                    item[key] = scores.get(key)
        rows.append(item)
    groups = {}
    for method in sorted({r['method'] for r in rows}):
        for split in ['old', 'new', 'all']:
            rs = [r for r in rows if r['method'] == method and (split == 'all' or r['split'] == split)]
            if not rs:
                continue
            metrics = {}
            for k in ['layout', 'timing', 'relation', 'effect', 'text']:
                vals = [r[k] for r in rs if r[k] is not None]
                metrics[k] = {'mean': math.fsum(vals) / len(vals) if vals else None, 'n': len(vals)}
            groups[f'{method}:{split}'] = {'planned': len(rs), 'evaluated': sum(r['status'] == 'evaluated' for r in rs), 'metrics': metrics}
    common = {}
    for split in ['old', 'new', 'all']:
        methods = ['sft6830', 'rl4000', 'skill_ds']
        sets = {m: {r['id']: r for r in rows if r['method'] == m and r['timing'] is not None and (split == 'all' or r['split'] == split)} for m in methods}
        ids = sorted(set.intersection(*(set(s) for s in sets.values())))
        common[split] = {'ids': ids, 'n': len(ids), 'means': {m: math.fsum(sets[m][i]['timing'] for i in ids) / len(ids) for m in methods}}
    result = {'rule': 'Per object: static=TimelineIoU; dynamic=0.5*TimelineIoU+0.5*SourceIoU, unknown if either missing; known missing/extra=0. Object then sequence equal mean.',
              'source_results_sha256': hashlib.sha256((HERE / 'RESULTS.json').read_bytes()).hexdigest(),
              'limitations': ['Text not independently implemented: pending for all methods.', 'Skill Effect pending.', 'Other metrics retain historical definitions; native parameter-based Effect and skill visual Effect are not interchangeable.', 'Native Relation retains original layer-order metric; skill uses approved visual equivalence.', 'Conditional measured means, not failure-imputed scores.'],
              'groups': groups, 'common_timing': common, 'cases': rows}
    (HERE / 'UNIFIED_RESULTS.json').write_text(json.dumps(result, indent=2))
    with (HERE / 'UNIFIED_RESULTS.csv').open('w') as f:
        fields = sorted(set().union(*(set(r) for r in rows)))
        writer = csv.DictWriter(f, fields); writer.writeheader(); writer.writerows(rows)
    lines = ['# Composition 完整分数（统一 Timing）', '', result['rule'], '',
             '分数范围 0–1，括号为可测 sequence 数。old=原 Validation60 的441个 core sequence；new=新版60case的400个 core sequence。', '',
             '| 方法／集合 | 已评估／计划 | Layout | Timing（新） | Relation | Effect（历史） | Text |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for key, group in groups.items():
        cells = ['待定' if v['mean'] is None else f"{v['mean']:.4f} ({v['n']})" for v in group['metrics'].values()]
        lines.append(f"| {key} | {group['evaluated']}/{group['planned']} | " + ' | '.join(cells) + ' |')
    lines += ['', '## 共同可测集合的统一 Timing', '', '| 集合 | 数量 | SFT6830 | RL4000 | Qwen skill+DS |', '|---|---:|---:|---:|---:|']
    for split, d in common.items():
        lines.append(f"| {split} | {d['n']} | " + ' | '.join(f'{v:.4f}' for v in d['means'].values()) + ' |')
    lines += ['', '## 限制', '', *['- ' + s for s in result['limitations']], '', '历史输入条件并不完全一致；未重生成视频、未改其他指标。未知项不填零，逐对象覆盖见 CSV/JSON。']
    (HERE / 'UNIFIED_REPORT.md').write_text('\n'.join(lines) + '\n')
    assert len(rows) == 4605 and sum(r['status'] == 'evaluated' for r in rows) == 4431
    print(json.dumps({'status': 'finished', 'groups': groups, 'common_timing': {k: {a:b for a,b in v.items() if a != 'ids'} for k,v in common.items()}}, indent=2), flush=True)


if __name__ == '__main__':
    main()

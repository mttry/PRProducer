"""Independent arithmetic audit and human-readable interval results."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import time

from inventory import OUT, save
from intervals import METRICS
from adapters import digest


def independently_check(report):
    samples = defaultdict(list)
    ref = report['reference']; pred = report['prediction']
    used_a = set(); used_b = set()

    def numeric(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

    def positive(a, b):
        return numeric(a) and numeric(b) and b > a

    def overlap(a, b, c, d):
        if not positive(a, b) or not numeric(c) or not numeric(d):
            return None
        if d <= c:
            return 0.
        n = max(0., min(b, d) - max(a, c))
        return n / (max(0., b - a) + max(0., d - c) - n)

    for pair in report['pairs']:
        i, j = pair['reference'], pair['prediction']
        assert i not in used_a and j not in used_b
        used_a.add(i); used_b.add(j)
        a, b = ref[i], pred[j]
        assert a['identity'] and a['identity'] == b['identity']
        expected = {k: None for k in METRICS}
        expected['timeline_iou'] = overlap(a.get('start'), a.get('end'), b.get('start'), b.get('end'))
        if positive(a.get('start'), a.get('end')):
            for k in ['start', 'end']:
                if numeric(b.get(k)):
                    expected[k + '_mae_seconds'] = abs(b[k] - a[k])
        if a['kind'] == 'dynamic':
            expected['source_iou'] = overlap(a.get('source_in'), a.get('source_out'), b.get('source_in'), b.get('source_out'))
            if positive(a.get('source_in'), a.get('source_out')):
                for k in ['source_in', 'source_out']:
                    if numeric(b.get(k)):
                        expected[k + '_mae_seconds'] = abs(b[k] - a[k])
        for key, value in expected.items():
            actual = pair['scores'][key]
            assert value is None and actual is None or value is not None and actual is not None and math.isclose(value, actual, abs_tol=1e-12), 'Per-object endpoint arithmetic mismatch: ' + key
        for k, v in expected.items():
            if v is not None:
                samples[k].append(v)
    for side, objects, indices in [('reference', ref, report['missing']), ('prediction', pred, report['extra'])]:
        for i in indices:
            a = objects[i]
            if positive(a.get('start'), a.get('end')) or side == 'prediction' and numeric(a.get('start')) and numeric(a.get('end')):
                samples['timeline_iou'].append(0.)
            if a['kind'] == 'dynamic' and (positive(a.get('source_in'), a.get('source_out')) or side == 'prediction' and numeric(a.get('source_in')) and numeric(a.get('source_out'))):
                samples['source_iou'].append(0.)
    for k in METRICS:
        expected = math.fsum(samples[k]) / len(samples[k]) if samples[k] else None
        actual = report['metrics'][k]
        assert expected is None and actual is None or expected is not None and actual is not None and math.isclose(expected, actual, abs_tol=1e-12), k
        assert len(samples[k]) == report['coverage'][k]['measured']
        population = len(report['pairs']) + len(ref) - len(used_a) + len(pred) - len(used_b)
        assert sum(report['coverage'][k].values()) == population, 'Coverage population mismatch'
    assert len(used_a) == report['counts']['matched']
    assert report['counts']['missing'] == len(report['missing'])
    assert report['counts']['extra'] == len(report['extra'])


def main():
    import socket
    if EVAL_REQUIRE_HOST and socket.gethostname() != EVAL_REQUIRE_HOST:
        raise RuntimeError('Worker5 required')
    data = json.load(open(OUT / 'RESULTS.json')); inventory = json.load(open(OUT / 'inventory.json'))
    assert data['status'] == 'finished' and data['processed'] == data['total'] == len(inventory['cases'])
    assert data['inventory_sha256'] == digest(OUT / 'inventory.json')
    assert all(digest(OUT / name) == sha for name, sha in data['source_hashes'].items())
    assert {(r['method'], r['id']) for r in data['cases']} == {(r['method'], r['id']) for r in inventory['cases']}
    with (OUT / 'RESULTS.csv').open() as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == data['total']
    by_inventory = {(r['method'], r['id']): r for r in inventory['cases']}
    samples = defaultdict(lambda: defaultdict(list)); statuses = defaultdict(Counter); audited = 0
    for row, csv_row in zip(data['cases'], csv_rows):
        assert (row['method'], row['id'], row['status']) == (csv_row['method'], csv_row['id'], csv_row['status'])
        original = by_inventory[row['method'], row['id']]
        for split in [row['split'], 'all']:
            statuses[row['method'] + ':' + split][row['status']] += 1
        if row['status'] != 'evaluated':
            continue
        assert digest(row['report']) == row['report_sha256']
        report = json.load(open(row['report'])); independently_check(report)
        assert report['metrics'] == row['metrics'] and report['counts'] == row['counts']
        if original['kind'] == 'native':
            assert digest(original['state']) == original['state_sha256']
        else:
            assert report['evidence']['capture_sha256'] == original['capture_sha256']
            assert report['evidence']['movie_sha256'] == original['movie_sha256']
        for k, v in row['metrics'].items():
            assert csv_row[k] == '' if v is None else float(csv_row[k]) == v
            if v is not None:
                assert math.isfinite(v) and v >= 0
                if k.endswith('iou'):
                    assert v <= 1
                for split in [row['split'], 'all']:
                    samples[row['method'] + ':' + split][k].append(v)
        audited += 1
        if audited % 100 == 0:
            print('VERIFIED_CASES', audited, flush=True)
    for group, stat in data['aggregate'].items():
        assert stat['statuses'] == dict(statuses[group])
        for k in METRICS:
            values = samples[group][k]; value = stat['metrics'][k]
            assert value['measured_sequences'] == len(values)
            assert value['total_sequences'] == sum(statuses[group].values())
            mean = math.fsum(values) / len(values) if values else None
            assert mean is None and value['mean'] is None or mean is not None and math.isclose(mean, value['mean'], abs_tol=1e-12)
    # Per-metric common-ID subsets, never choose cases by their score values.
    common = {}; main = ['sft6830', 'rl4000', 'skill_ds']
    for split in ['old', 'new', 'all']:
        for metric in METRICS:
            mapping = {m: {r['id']: r['metrics'][metric] for r in data['cases'] if r['method'] == m and r['status'] == 'evaluated' and
                           (split == 'all' or r['split'] == split) and r['metrics'][metric] is not None} for m in main}
            ids = sorted(set.intersection(*(set(d) for d in mapping.values())))
            common[split + ':' + metric] = dict(ids=ids, count=len(ids), methods={m: math.fsum(mapping[m][i] for i in ids) / len(ids) if ids else None for m in main})
    save(OUT / 'COMMON_SFT_RL_SKILL.json', common)
    verification = dict(status='verified', planned_outcomes=data['total'], evaluated_outcomes=audited,
                        all_cases_csv_json_and_macro_aggregates_reconciled=True, endpoints_independently_recomputed=True,
                        result_sha256=digest(OUT / 'RESULTS.json'), inventory_sha256=data['inventory_sha256'],
                        verifier_sha256=digest(__file__), finished_at=time.time())
    save(OUT / 'VERIFICATION.json', verification)
    lines = ['# 统一时间字段重统计', '', '忽略淡入淡出、透明度、遮罩和画内可见性；直接比较声明的时间线区间和原素材区间。没有合成新的 Timing 总分；旧指标及原视频均保留。', '',
             '| 方法／集合 | 已评估／计划 | Timeline IoU ↑ | Source IoU ↑ | start MAE ↓ | end MAE ↓ | source in MAE ↓ | source out MAE ↓ |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, stat in data['aggregate'].items():
        if key.endswith(':all'):
            continue
        cells = []
        for metric in METRICS:
            m = stat['metrics'][metric]
            cells.append('NA' if m['mean'] is None else f"{m['mean']:.4f} (n={m['measured_sequences']})")
        lines.append('| ' + key + f" | {stat['statuses'].get('evaluated', 0)}/{sum(stat['statuses'].values())} | " + ' | '.join(cells) + ' |')
    lines += ['', 'IoU 范围为 0–1；四个端点误差单位均为秒。括号为该分项可测 sequence 数。先对 sequence 内对象取均值，再对 sequence 等权平均。', '',
              '- 视频／音频（包含提供的 sequence render）评两个区间；图片、文字和 color matte 只评时间线，虚拟 3600 秒 source 入点不计分。',
              '- 缺失／多余的已知对象按区间 IoU=0 计入；端点误差没有合法对应值，不伪造无穷大或零误差。缺失字段、身份或时钟无法可靠恢复时保留未知和覆盖数。',
              '- 同一素材相邻片段仅在 source 连续且速率相同时合并；静态对象只要求时间线连续。重叠的多个实例不会合并，间隙也不会被填平。',
              '- HTML 只读取与交付记录哈希匹配且被实际入口引用的文件，不从淡入淡出或 GSAP opacity 动画猜测 clip 边界。预处理 source 时钟映射到原素材。',
              '- 端点 MAE 是已匹配且该端点可测对象的条件误差，必须结合 IoU、缺失／多余数及未知数解读。',
              '- 原始／shared-track／legacy DeepSeek Editor 是不同历史实验条件，分别列出，不拼成一个版本。w/o video 是已保存的独立消融结果；未续跑原来的暂停任务。', '',
              '## SFT／RL／skill 的共同可测 sequence 对照', '',
              '| 集合／指标 | 共同数量 | SFT6830 | RL4000 | Skill+DS |', '|---|---:|---:|---:|---:|']
    for key, row in common.items():
        values = ['NA' if row['methods'][m] is None else f"{row['methods'][m]:.4f}" for m in main]
        lines.append('| ' + key + f" | {row['count']} | " + ' | '.join(values) + ' |')
    lines += ['', '共同集合按“是否有可测值”确定，不按分数挑选；同一 sequence 内各方法的对象级未知覆盖仍可能不同，逐例报告中保留。', '',
              '[逐项 CSV](RESULTS.csv) · [完整 JSON／覆盖与证据入口](RESULTS.json) · [原始产物清单](inventory.json) · [独立算术验收](VERIFICATION.json)', '']
    (OUT / 'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(verification), flush=True)


if __name__ == '__main__':
    main()

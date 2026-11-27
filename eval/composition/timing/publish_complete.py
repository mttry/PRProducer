"""Join existing structural/Effect results with approved Timing and Text."""
import csv
import hashlib
import json
import math
import socket
from collections import Counter
from pathlib import Path

P = Path(__file__).resolve().parent
SKILL = P.parent / 'composition_skill_full841_isolated_20261107'
METRICS = ('timing', 'layout', 'text', 'effect', 'relation')


def read(path): return json.loads(Path(path).read_text())
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def average(values): return math.fsum(values) / len(values) if values else None


def main():
    assert not EVAL_REQUIRE_HOST or socket.gethostname() == EVAL_REQUIRE_HOST
    base_path = P / 'UNIFIED_RESULTS.json'; base = read(base_path)
    text_path = P / 'text_results/RESULTS.json'; text = read(text_path)
    verification = read(P / 'text_results/VERIFICATION.json')
    assert verification['status'] == 'verified' and verification['results_sha256'] == digest(text_path)
    effect_path = SKILL / 'results/EFFECT_PRIMARY_SEQUENCE_EQUAL_PROGRESS.json'
    effect = read(effect_path)
    ev = read(SKILL / 'results/EFFECT_PRIMARY_INDEPENDENT_AGGREGATION_VERIFICATION.json')
    assert ev['all_checks_pass'] and ev['report_sha256'] == digest(effect_path)
    assert effect['final_scores'] and effect['cohort_complete']
    effects = {}
    for split, d in effect['splits'].items():
        vals = [v for v in d['case_scores'].values() if v is not None]
        assert len(vals) == d['measured_sequences'] and math.isclose(average(vals),d['final_score'],abs_tol=1e-12)
        effects.update(d['case_scores'])
    text_by = {(r['method'],r['id']): r for r in text['cases']}
    assert set(text_by) == {(r['method'],r['id']) for r in base['cases']}
    rows = []
    for prior in base['cases']:
        r = dict(prior); t = text_by[r['method'],r['id']]
        r.update(text=t['text'], text_content=t['text_content'], text_style=t['text_style'], text_status=t['status'],
                 text_measured_objects=t['measured_objects'], text_unknown_objects=t['unknown_objects'],
                 text_report=t.get('report'), text_unknown_reason=t.get('error'))
        if r['method'] == 'skill_ds':
            r['effect'] = effects[r['id']]
            r['effect_evidence'] = str(effect_path)
        rows.append(r)
    groups = {}
    for method in sorted({r['method'] for r in rows}):
        for split in ['old','new','all']:
            rs = [r for r in rows if r['method'] == method and (split == 'all' or r['split'] == split)]
            if not rs: continue
            stats = {}
            for k in [*METRICS,'text_content','text_style']:
                vals = [r[k] for r in rs if r[k] is not None]
                stats[k] = {'mean':average(vals),'n':len(vals),'total':len(rs)}
            groups[method+':'+split] = {'metrics':stats,'text_statuses':dict(Counter(r['text_status'] for r in rs)),
                'text_unknown_objects':sum(r['text_unknown_objects'] for r in rs),
                'text_measured_objects':sum(r['text_measured_objects'] for r in rs)}
    common = {}
    for split in ['old','new','all']:
        for metric in METRICS:
            methods = ['sft6830','rl4000','skill_ds']
            by = {m:{r['id']:r[metric] for r in rows if r['method']==m and (split=='all' or r['split']==split) and r[metric] is not None} for m in methods}
            ids = sorted(set.intersection(*(set(d) for d in by.values())))
            common[split+':'+metric] = {'ids':ids,'n':len(ids),'means':{m:average([by[m][i] for i in ids]) for m in methods}}
    out = dict(status='finished',cases=rows,aggregate=groups,common=common,
               inputs={'unified':{'path':str(base_path),'sha256':digest(base_path)},
                       'text':{'path':str(text_path),'sha256':digest(text_path)},
                       'skill_effect':{'path':str(effect_path),'sha256':digest(effect_path)}},
               limitations=['Only existing outputs, no inference/generation/rendering.',
                 'No-guidance and no-metadata native ablations have no saved run in the frozen inventory.',
                 'Text covers explicit text layers and exact supplied/recovered strings; no OCR guesses inside images/nested videos.',
                 'Native Layout retains parameter/transform agreement; Skill Layout is measured quad IoU. These historical Layout definitions are not identical.',
                 'Native Effect retains historical parameter metric; Skill Effect is measured operator-response metric, not directly interchangeable.',
                 'Native Relation retains existing relation score; Skill Relation uses approved visual-equivalent order agreement.',
                 'All reported means are conditional on measured objects/sequences, with missing/extra penalties and unknown coverage explicit.'])
    (P/'COMPLETE_RESULTS.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
    with (P/'COMPLETE_RESULTS.csv').open('w') as f:
        names=sorted(set().union(*(set(r) for r in rows))); w=csv.DictWriter(f,names);w.writeheader();w.writerows(rows)
    def cell(key,k):
        s=groups.get(key,{}).get('metrics',{}).get(k)
        return f"{s['mean']:.4f} ({s['n']})" if s and s['mean'] is not None else '无可测值' if s else '未运行'
    labels={'rl4000':'Ours · RL-4000','sft6830':'Ours w/o RL · SFT-6830','sft_no_video':'SFT w/o video（附加对照）',
            'skill_ds':'Qwen-MM-Edit + DS','ds_editor_original':'DS Editor · 原始独占轨道',
            'ds_editor_shared_track':'Ours + DS Editor · shared-track','ds_editor_legacy':'DS Editor · legacy历史对照'}
    lines=['# Composition 完整结果', '', '所有分数0–1，越高越好；括号是该项可测 sequence 数。旧集441、新集400。Text与Timing使用本次确认的统一口径。', '',
       'Text = 0.7 × 内容相似度 + 0.3 × 七项样式均值；先对象等权，再sequence等权。缺失/多余文字记0；无文字为不适用；无法可靠读取的必要样式不填0，不将剩余字段重新归一化。', '',
       '七项：字体、相对画布高度的字号、RGB颜色、粗体、斜体、以em表示的字间距、对齐。PR读取解码值并使用已有字体替换记录；CSS读取实际浏览器字体及computed样式。混合字体/样式保留原始词级证据，不能还原为单样式的字段保持未知。', '',
       '## 主表：方法对比', '', '| 集合 | Method | Timing | Layout | Text | Effect† | Relation‡ |', '|---|---|---:|---:|---:|---:|---:|']
    for split in ['old','new']:
        for method in ['rl4000','ds_editor_shared_track','skill_ds']:
            key=method+':'+split
            lines.append('| '+('旧' if split=='old' else '新')+' | '+labels[method]+' | '+' | '.join(cell(key,k) for k in METRICS)+' |')
    lines += ['', '## 实验表：消融', '', '| 集合 | Method | Timing | Layout | Text | Effect† | Relation‡ |', '|---|---|---:|---:|---:|---:|---:|']
    for split in ['old','new']:
        for method,label in [('rl4000','Ours'),('no_guidance','Ours w/o guidance'),('sft6830','Ours w/o RL'),('no_metadata','Ours w/o M')]:
            lines.append('| '+('旧' if split=='old' else '新')+' | '+label+' | '+' | '.join(cell(method+':'+split,k) for k in METRICS)+' |')
    lines += ['', '## 其他已保存条件', '', '| 集合 | Method | Timing | Layout | Text | Effect† | Relation‡ |', '|---|---|---:|---:|---:|---:|---:|']
    for method,split in [('ds_editor_legacy','old'),('ds_editor_original','new'),('sft_no_video','old'),('sft_no_video','new')]:
        lines.append('| '+('旧' if split=='old' else '新')+' | '+labels[method]+' | '+' | '.join(cell(method+':'+split,k) for k in METRICS)+' |')
    lines += ['', '## Text 内容/样式与覆盖', '', '| 条件 | Text | 仅内容 | 仅样式 | 未知对象 | 状态 |','|---|---:|---:|---:|---:|---|']
    for key,g in groups.items():
        if key.endswith(':all'):continue
        lines.append('| '+key+' | '+cell(key,'text')+' | '+cell(key,'text_content')+' | '+cell(key,'text_style')+' | '+str(g['text_unknown_objects'])+' | '+str(g['text_statuses'])+' |')
    lines += ['', '## 共同可测 sequence 对照（SFT / RL / Skill）', '', '| 集合/指标 | n | SFT | RL | Skill |','|---|---:|---:|---:|---:|']
    for key,d in common.items():
        lines.append('| '+key+' | '+str(d['n'])+' | '+' | '.join(f'{v:.4f}' if v is not None else '无共同可测值' for v in d['means'].values())+' |')
    lines += ['', '## 限制', '',
       '- 当前仅Timing和Text统一了本次统计口径。原生Layout为既有参数/变换一致性，Skill Layout为实际四边形IoU，不能把这一列当作已统一指标的严格排名。',
       '- † 原生 Effect 与 Skill Effect 沿用各自已完成的评测定义，不能当作同一标准的严格高低比较。Skill Effect旧45/441、新59/400可测，其余保留未知/不适用/不可用处置，不补0。',
       '- ‡ 原生 Relation 与 Skill视觉等价层序分仍存在口径差别。本次没有擅自改变其他指标。',
       '- 旧集DS只有legacy输入/schema历史结果，当前协议主表记未运行；并非将历史数字删除。',
       '- w/o guidance、w/o M没有本轮已保存输出，不能由已有结果重统计得到；w/o video不能替代w/o M。',
       '- 已有文字恢复只补可绑定的文字身份，不替换本轮给定素材或用其他版本PR字体修补GT；不能确定的样式仍未知。',
       '', '[逐项CSV](COMPLETE_RESULTS.csv) · [完整JSON](COMPLETE_RESULTS.json) · [Text独立验收](text_results/VERIFICATION.json)']
    (P/'COMPLETE_REPORT.md').write_text('\n'.join(lines)+'\n')
    # Independent row/CSV reconciliation for the final join.
    check=read(P/'COMPLETE_RESULTS.json')
    with (P/'COMPLETE_RESULTS.csv').open() as f: cs=list(csv.DictReader(f))
    assert len(cs)==len(rows)==4605
    for row,cr in zip(rows,cs):
        assert (row['method'],row['id'])==(cr['method'],cr['id'])
        for k in METRICS:
            assert cr[k]=='' if row[k] is None else math.isclose(float(cr[k]),row[k],abs_tol=1e-12)
    proof=dict(status='verified',ledger_rows=len(rows),text_verification=str(P/'text_results/VERIFICATION.json'),
               inputs=out['inputs'], complete_results_sha256=digest(P/'COMPLETE_RESULTS.json'))
    (P/'COMPLETE_VERIFICATION.json').write_text(json.dumps(proof,indent=2))
    print(json.dumps({'status':'finished','groups':groups},indent=2),flush=True)


if __name__=='__main__':main()

"""Fill located completed ablations in the current no-Text tables."""
import json
import math
import socket
from pathlib import Path
from adapters import digest

P=Path(__file__).resolve().parent


def main():
    assert not EVAL_REQUIRE_HOST or socket.gethostname() == EVAL_REQUIRE_HOST
    extra=json.loads((P/'additional_ablations/RESULTS.json').read_text())
    proof=json.loads((P/'additional_ablations/VERIFICATION.json').read_text())
    assert proof['status']=='verified' and proof['result_sha256']==digest(P/'additional_ablations/RESULTS.json')
    path=P/'MERGED_NO_TEXT.json';base=json.loads(path.read_text())
    if not (P/'MERGED_NO_TEXT_before_added_ablations.json').exists():
        (P/'MERGED_NO_TEXT_before_added_ablations.json').write_text(path.read_text())
    keys=['timing','layout','effect','relation']
    for name,method in [('Ours w/o guidance','no_guidance'),('Ours w/o M','no_metadata')]:
        g=extra['groups'][method+':all'];base['groups'][name]={k:g['metrics'][k] for k in keys}
        base['groups'][name]['source']=extra['sources'][method]
        base['groups'][name]['outcomes']=g['outcomes']
    base['additional_ablations_verification']=str(P/'additional_ablations/VERIFICATION.json')
    base['notes']=[n for n in base.get('notes',[]) if n!='No-guidance and no-metadata have no saved outputs.']
    base['notes'].append('No-guidance/no-metadata are independently trained checkpoint-6830 SFT models, matched train/inference removals; no new inference in this statistics task.')
    for name,g in base['groups'].items():g['average']=math.fsum(g[k]['mean'] for k in keys)/4
    path.write_text(json.dumps(base,indent=2))
    header=['| Method | Timing | Layout | Effect | Relation | Avg. |','|---|---:|---:|---:|---:|---:|']
    def row(name):
        g=base['groups'][name]
        return '| '+name+' | '+' | '.join(format(g[k]['mean'],'.4f') for k in keys)+' | '+format(g['average'],'.4f')+' |'
    lines=['# 合并旧441＋新400：不统计Text','','各分项在可测sequence上等权平均；Avg.为四项列均值的等权平均，不是原生训练reward。','','## 主表','',*header]
    lines += [row(n) for n in ['Ours','Ours + DS Editor','Qwen-MM-Edit + DS']]
    lines += ['','## 实验表','',*header]
    lines += [row(n) for n in ['Ours','Ours w/o guidance','Ours w/o RL (SFT-6830)','Ours w/o M','SFT w/o video']]
    lines += ['','## 两组补充结果位置','']
    for name,method in [('Ours w/o guidance','no_guidance'),('Ours w/o M','no_metadata')]:
        source=extra['sources'][method]
        lines += ['- '+name+'：`'+source['root']+'`；checkpoint：`'+source['checkpoint']+'`。']
    lines += ['','## 旧/新分组与覆盖数','','| 条件 | Timing | Layout | Effect | Relation | Avg. | 成功/失败 |','|---|---:|---:|---:|---:|---:|---|']
    for k,g in extra['groups'].items():
        m=g['metrics'];numbers=['{:.4f} ({})'.format(m[field]['mean'],m[field]['n']) for field in keys]
        lines += ['| '+k+' | '+' | '.join(numbers)+' | '+format(m['average'],'.4f')+' | '+str(g['outcomes'])+' |']
    lines += ['','## 注意','',
       '- 两个消融分别是训练/推理都去掉逐步guidance、都去掉接收序列state JSON；后者保留guidance、源素材JSON与视频，不等于w/o video。',
       '- 两者均独立从clean 9B训练至各自SFT checkpoint-6830，并非给同一RL checkpoint临时删输入；表中保留既有实验标签。',
       '- 旧目录的time和reward是原来的公式；这里Timing已按统一区间公式重新统计。Layout/Effect/Relation与各自原summary逐项核对一致。',
       '- 失败结果不填0，覆盖数量保留；DS合并旧legacy与新shared-track，跨方法Layout/Effect/Relation仍有历史定义差异。',
       '- Skill Effect仅104个sequence可测，其余为未知/不适用/不可用。',
       '', '[补充逐项CSV](additional_ablations/RESULTS.csv) · [补充全量结果与来源](additional_ablations/RESULTS.json) · [独立验收](additional_ablations/VERIFICATION.json)']
    (P/'MERGED_NO_TEXT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({n:g for n,g in base['groups'].items() if n in ['Ours','Ours w/o guidance','Ours w/o RL (SFT-6830)','Ours w/o M']},indent=2))


if __name__=='__main__':main()

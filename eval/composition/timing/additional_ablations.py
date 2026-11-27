"""Restatistics of located no-guidance/no-state saved composition outputs."""
import csv
import hashlib
import json
import math
import os

EVAL_REQUIRE_HOST = os.environ.get('PRPRODUCER_EVAL_REQUIRE_HOST', '')
EVAL_CPUS = {int(x) for x in os.environ.get('PRPRODUCER_EVAL_CPUS', '').split(',') if x.strip()}
import socket
from collections import Counter
from pathlib import Path

from adapters import native_objects, digest
from intervals import compare
from unified_timing import sequence_timing
from publish import independently_check

P=Path(__file__).resolve().parent
TRAIN=P.parent
OUT=P/'additional_ablations'
CONFIG={
    'no_guidance':TRAIN/'insert_no_guidance_20261108/core_eval_20261108',
    'no_metadata':TRAIN/'insert_no_metadata_20261109/core_eval_20261110',
}


def read(path):return json.loads(Path(path).read_text())
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2))
def mean(xs):return math.fsum(xs)/len(xs) if xs else None


def main():
    assert not EVAL_REQUIRE_HOST or socket.gethostname() == EVAL_REQUIRE_HOST
    assert set(os.sched_getaffinity(0))<={152,153}
    from core_sequence_state_reward import find_sequence
    rows=[];groups={};sources={};checks=0
    modules=['additional_ablations.py','adapters.py','intervals.py','unified_timing.py']
    code_hashes={n:digest(P/n) for n in modules}
    for name,root in CONFIG.items():
        cohort=read(root/'cohort.json')['sequences'];summary=read(root/'summary.json')
        assert len(cohort)==841 and len({g['id']for g in cohort})==841
        sources[name]={'root':str(root),'summary':str(root/'summary.json'),'summary_sha256':digest(root/'summary.json'),
                       'checkpoint':summary['checkpoint'],'cohort_sha256':digest(root/'cohort.json')}
        for index,g in enumerate(cohort):
            folder=root/'runs'/g['id'];status_path=folder/'status.json';status=read(status_path)
            row=dict(method=name,id=g['id'],split=g['split'],status=status['status'],timing=None,layout=None,effect=None,relation=None,
                     old_time=None,old_reward=None,status_path=str(status_path),status_sha256=digest(status_path))
            assert row['status'] in ['complete','failed','accepted_preparation_failure','accepted_failure'], row
            if row['status']=='complete':
                assert status['completed_steps']==status['total_steps']==g['steps']
                metrics_path=folder/'metrics.json';metric=read(metrics_path)
                assert metric['rewardVersion']=='core-sequence-state-json-v9-arithmetic-relation20'
                for key in ['layout','effect','relation']:
                    row[key]=metric['scores'].get(key)
                    assert row[key]==status['scores'].get(key)
                row.update(old_time=metric['scores']['time'],old_reward=metric['reward'])
                assert row['old_reward']==status['reward']
                reference_path=P/'references'/(g['id']+'.json');reference=read(reference_path)
                assert reference['evidence']['original_gt']==g['state_json']
                state_path=folder/'pred_state.json';state_sha=digest(state_path)
                predicted=find_sequence(read(state_path),g['sequence_alias'])
                report=compare(reference['objects'],native_objects(predicted,reference['catalog']))
                independently_check(report)
                timing=sequence_timing(report)
                # Independently reconstruct the combined per-object mean.
                values=[]
                for pair in report['pairs']:
                    kind=report['reference'][pair['reference']]['kind']
                    t,s=pair['scores']['timeline_iou'],pair['scores']['source_iou']
                    if kind=='static' and t is not None:values.append(t)
                    elif kind=='dynamic' and t is not None and s is not None:values.append(t/2+s/2)
                values += [0.]*(len(report['missing'])+len(report['extra']))
                expected=mean(values)
                assert expected is None and timing['score'] is None or expected is not None and math.isclose(expected,timing['score'],abs_tol=1e-12)
                row.update(timing=timing['score'],timing_measured_objects=timing['measured_objects'],timing_unknown_objects=timing['unknown_objects'],
                    state=str(state_path),state_sha256=state_sha,metrics=str(metrics_path),metrics_sha256=digest(metrics_path),reference_sha256=digest(reference_path))
                report_path=OUT/'cases'/name/(g['id']+'.json');save(report_path,report);row['interval_report']=str(report_path)
                checks+=1
            rows.append(row)
            if (index+1)%100==0:print(name,index+1,'/',len(cohort),flush=True)
        for split in ['old','new','all']:
            selected=[r for r in rows if r['method']==name and (split=='all' or r['split']==split)]
            stat={}
            for field in ['timing','layout','effect','relation','old_time','old_reward']:
                vals=[r[field]for r in selected if r[field] is not None];stat[field]={'mean':mean(vals),'n':len(vals)}
            if split!='all':
                assert sum(r['status']=='complete' for r in selected)==summary['counts'][split]['complete']
                for key in ['layout','effect','relation']:
                    assert stat[key]['n']==summary['metrics'][split][key]['n']
                    assert math.isclose(stat[key]['mean'],summary['metrics'][split][key]['mean'],abs_tol=1e-12)
            stat['average']=mean([stat[k]['mean']for k in ['timing','layout','effect','relation']])
            groups[name+':'+split]={'metrics':stat,'outcomes':dict(Counter(r['status']for r in selected))}
    assert all(digest(P/n)==h for n,h in code_hashes.items())
    data=dict(status='verified',total=1682,processed=len(rows),independently_checked_terminal_states=checks,
              groups=groups,sources=sources,source_code_hashes=code_hashes,cases=rows,
              scope='Existing complete terminal states only; shared pure interval Timing and four-column average. No model, render or training calls.')
    save(OUT/'RESULTS.json',data)
    with (OUT/'RESULTS.csv').open('w') as f:
        fields=sorted(set().union(*(set(r)for r in rows)));w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
    with (OUT/'RESULTS.csv').open() as f:csv_rows=list(csv.DictReader(f))
    assert len(csv_rows)==len(rows)==1682
    for r,c in zip(rows,csv_rows):
        assert (r['method'],r['id'],r['status'])==(c['method'],c['id'],c['status'])
        for key in ['timing','layout','effect','relation']:
            assert c[key]=='' if r[key] is None else math.isclose(float(c[key]),r[key],abs_tol=1e-12)
    save(OUT/'VERIFICATION.json',dict(status='verified',ledger_rows=1682,checked_terminal_states=checks,
         interval_and_unified_timing_arithmetic_recomputed=True,legacy_other_columns_match_original_summaries=True,
         result_sha256=digest(OUT/'RESULTS.json')))
    print(json.dumps({'groups':groups,'checked_terminal_states':checks,'sources':sources},indent=2),flush=True)


if __name__=='__main__':main()

"""Recompute only Text arithmetic from immutable extracted object snapshots."""
import copy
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
from text_metrics import compare

P=Path(__file__).resolve().parent
OLD=P/'text_results_before_color_adapter'
OUT=P/'text_results'


def digest(data):return hashlib.sha256(data).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False))


def main():
    assert not EVAL_REQUIRE_HOST or socket.gethostname() == EVAL_REQUIRE_HOST
    assert set(os.sched_getaffinity(0))<={152,153}
    raw=(OLD/'RESULTS.json').read_bytes();data=load(OLD/'RESULTS.json')
    assert data['processed']==data['total']==4605 and not data['errors']
    proofs={};checked=0
    for row in data['cases']:
        if not row.get('report'):continue
        path=OLD/Path(row['report']).relative_to(OUT)
        old=load(path);r=compare(old['reference'],old['prediction'])
        canonical=lambda x:json.dumps({'reference':x['reference'],'prediction':x['prediction']},sort_keys=True,ensure_ascii=True).encode()
        assert canonical(old)==canonical(r),'Extracted objects changed'
        assert [(p['reference'],p['prediction']) for p in old['pairs']]==[(p['reference'],p['prediction']) for p in r['pairs']]
        assert (old['missing'],old['extra'],old['unresolved'])==(r['missing'],r['extra'],r['unresolved'])
        save(Path(row['report']),r)
        row.update(text=r['score'],text_content=r['content'],text_style=r['style'])
        proofs[str(path)]=dict(source_report_sha256=digest(path.read_bytes()),canonical_objects_sha256=digest(canonical(old)))
        checked+=1
        if checked%300==0:print('RESCORED',checked,flush=True)
    for key,group in data['aggregate'].items():
        method,split=key.split(':')
        rs=[r for r in data['cases'] if r['method']==method and (split=='all' or r['split']==split)]
        for field in ['text','text_content','text_style']:
            vals=[r[field] for r in rs if r[field] is not None]
            group['metrics'][field]=dict(mean=math.fsum(vals)/len(vals) if vals else None,n=len(vals))
    data['source_hashes']['text_metrics.py']=digest((P/'text_metrics.py').read_bytes())
    data['source_hashes']['rescore_text.py']=digest(Path(__file__).read_bytes())
    data['canonical_extraction_snapshot']=dict(path=str(OLD/'RESULTS.json'),sha256=digest(raw),object_tables_unchanged=True,
         matching_unchanged=True,scope='RGB uses the existing helper color branch, not its generic vector branch; no extraction/input/model/render changes.')
    save(OUT/'RESULTS.json',data)
    with (OUT/'RESULTS.csv').open('w') as f:
        fields=sorted(set().union(*(set(r) for r in data['cases'])))
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(data['cases'])
    save(OUT/'CANONICAL_EXTRACTION_VERIFICATION.json',dict(status='verified',objects_and_matching_unchanged=True,recomputed_reports=checked,proofs=proofs))
    save(OUT/'PROGRESS.json',dict(status='finished',processed=4605,total=4605,errors=0))
    print('FINISHED',checked,flush=True)


if __name__=='__main__':main()

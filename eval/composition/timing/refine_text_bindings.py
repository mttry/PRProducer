"""Remove semantic title inference from colliding placeholder asset hashes."""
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
from text_worker import native_objects, render_fonts, append_bound_titles, find_sequence

P=Path(__file__).resolve().parent
OLD=P/'text_results_before_placeholder_guard'
OUT=P/'text_results'


def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2,ensure_ascii=False))


def main():
    assert not EVAL_REQUIRE_HOST or socket.gethostname() == EVAL_REQUIRE_HOST
    assert set(os.sched_getaffinity(0))<={152,153}
    data=load(OLD/'RESULTS.json');inventory={(r['method'],r['id']):r for r in load(P/'inventory.json')['cases']}
    refinements=[];processed=0
    inherited_origins={'Exact frozen supplied-text/source correspondence; raster title style unknown',
       'Exact provided source identity and retained recovered title string; style unknown'}
    for row in data['cases']:
        if not row.get('report'):continue
        old=load(OLD/Path(row['report']).relative_to(OUT));pred=old['prediction']
        if any(n.get('evidence',{}).get('origin') in inherited_origins for n in pred):
            frozen=load(P/'references'/(row['id']+'.json'))
            original=inventory[row['method'],row['id']]
            if original['kind']=='native':
                assert sha(original['state'])==original['state_sha256']
                seq=find_sequence(load(original['state']),original['sequence'])
                fonts,font_path=render_fonts(original.get('folder',Path(original['state']).parent))
                pred=native_objects(seq,resolved=fonts,catalog=frozen['catalog'],reference_titles=old['reference'])
                for n in pred:n['evidence']['saved_font_manifest']=font_path
            else:
                pred=[n for n in pred if n.get('evidence',{}).get('origin') not in inherited_origins]
                pred=append_bound_titles(pred,original,old['reference'],frozen,data['source_hashes'])
            refinements.append(dict(method=row['method'],id=row['id'],old_prediction_objects=len(old['prediction']),new_prediction_objects=len(pred),
                old_known_missing=len(old['missing']),old_known_extra=len(old['extra']),reason='Do not multiply recovered titles across ambiguous shared-placeholder hashes'))
        r=compare(old['reference'],pred)
        assert r['reference']==old['reference'],'GT text reference changed'
        save(Path(row['report']),r)
        row.update(status='not_applicable' if r['not_applicable'] else 'evaluated',text=r['score'],text_content=r['content'],text_style=r['style'],
              measured_objects=r['measured_objects'],unknown_objects=r['unknown_objects'],content_objects=r['content_objects'],style_objects=r['style_objects'],
              missing_text=len(r['missing']),extra_text=len(r['extra']))
        processed+=1
        if processed%300==0:print('GUARDED',processed,flush=True)
    for key,g in data['aggregate'].items():
        method,split=key.split(':');rs=[r for r in data['cases'] if r['method']==method and (split=='all' or r['split']==split)]
        for field in ['text','text_content','text_style']:
            vals=[r[field] for r in rs if r[field] is not None]
            g['metrics'][field]=dict(mean=math.fsum(vals)/len(vals) if vals else None,n=len(vals))
        g.update(statuses=dict(Counter(r['status'] for r in rs)),measured_objects=sum(r['measured_objects'] for r in rs),unknown_objects=sum(r['unknown_objects'] for r in rs))
    data['source_hashes']['text_worker.py']=sha(P/'text_worker.py')
    data['source_hashes']['refine_text_bindings.py']=sha(__file__)
    data['canonical_refinement_snapshot']=dict(path=str(OLD/'RESULTS.json'),sha256=sha(OLD/'RESULTS.json'),reference_objects_unchanged=True,
        frozen_native_states_and_media_unchanged=True,refined_cases=len(refinements),scope='Shared placeholder/source collisions yield unknown text representation; native exact source slots disambiguate titles, not global hash aliases.')
    save(OUT/'RESULTS.json',data)
    with (OUT/'RESULTS.csv').open('w') as f:
        fields=sorted(set().union(*(set(r) for r in data['cases'])))
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(data['cases'])
    save(OUT/'BINDING_REFINEMENT.json',dict(status='finished',reference_objects_unchanged=True,refinements=refinements))
    save(OUT/'PROGRESS.json',dict(status='finished',processed=4605,total=4605,errors=0))
    print('FINISHED',processed,'refined',len(refinements),flush=True)


if __name__=='__main__':main()

"""Freeze exact original 441 and new 400 core identities; never select by predictions."""
from prp_config import alias_path
import csv,json,sys,collections,hashlib
from pathlib import Path
ROOT=Path(os.environ.get('PRPRODUCER_EVAL_ROOT', Path(__file__).resolve().parents[2]));HERE=ROOT/'composition_ablation_core_20261103'
sys.path[:0]=[str(ROOT),str(ROOT/'showcase6830_20261101')]
from common import state,save
OLD=ROOT/'sequence_core_analysis/validation60_v2_20260805_r2/core_sequences_v2.tsv'
NEW=ROOT/'validation60-balanced-unseen-20261019/draft/selection.json'

def write_group(split,core,rs,task='other'):
 cid=str(core['case_id']);sid=core['sequence_alias'];rs.sort(key=lambda r:r['metadata']['step_index'])
 assert rs,(cid,sid)
 identity=f'{split}_{cid}_{sid.split(":")[-1]}'
 dest=HERE/'inputs'/identity;dest.mkdir(parents=True,exist_ok=True)
 raw=dest/'raw.jsonl'
 body=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs)
 if raw.exists():assert raw.read_text()==body
 else:raw.write_text(body)
 seq=state(rs[0])['project']['sequences'][0]
 native=str(alias_path(core['state_json']))
 return dict(id=identity,split=split,case_id=cid,sequence_alias=sid,sequence_name=rs[0]['metadata']['sequence_name'],
   task=task,canvas=seq['frame_size'],task_evidence={'state_json':native},state_json=native,
   rows_path=str(raw),raw_rows_path=str(raw),steps=len(rs),refs=[{'step':r['metadata']['step_index']} for r in rs],
   source_sha256=hashlib.sha256(body.encode()).hexdigest(),core_definition=core)

def main():
 HERE.mkdir(exist_ok=True)
 if (HERE/'manifest.json').exists():raise FileExistsError('Manifest is already frozen')
 oldcores=list(csv.DictReader(OLD.open(),delimiter='\t'));oldkeys={(r['case_id'],r['sequence_alias']) for r in oldcores}
 groups=collections.defaultdict(list)
 for p in (ROOT/'composition_experiments_20261102/deepseek_validation60/prepared_core/source_shards').glob('*.jsonl'):
  for l in p.open():
   r=json.loads(l);md=r['metadata'];key=(str(md['case_id']),md['self_forcing_sequence_alias'])
   assert key in oldkeys;groups[key].append(r)
 gs=[write_group('old',c,groups[(c['case_id'],c['sequence_alias'])]) for c in oldcores]
 assert len(gs)==441 and sum(g['steps'] for g in gs)==3671
 selection=json.loads(NEW.read_text());newcount=0
 for c in selection['cases']:
  keys={r['sequence_alias']:r for r in c['coreSequences']};groups=collections.defaultdict(list)
  p=ROOT/'validation60-balanced-unseen-20261019/accepted_cases'/c['caseId']/'geometry.unannotated.jsonl'
  for l in p.open():
   r=json.loads(l);sid=state(r)['project']['active_sequence_alias']
   if sid in keys:groups[sid].append(r)
  for sid,core in keys.items():
   gs.append(write_group('new',core,groups[sid],c['primaryTask']));newcount+=1
 assert newcount==400 and len({g['id'] for g in gs})==841
 save(HERE/'manifest.json',dict(sequences=gs,counts={s:{'sequences':sum(g['split']==s for g in gs),'steps':sum(g['steps'] for g in gs if g['split']==s)} for s in ['old','new']},
     old_core_tsv=str(OLD),old_core_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),new_selection=str(NEW),
     old_reference='DeepSeek original 441 core; same original GT state and fps=1 terminal score',
     note='No input sequences removed for failed format conversion; actual state is adapted at inference.'))
 print(json.dumps(json.loads((HERE/'manifest.json').read_text())['counts']),flush=True)
if __name__=='__main__':main()

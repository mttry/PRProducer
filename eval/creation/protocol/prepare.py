"""Freeze the complete active264 inputs; never select cases using scores."""
import json,hashlib,time,shutil,socket
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
T=Path(os.environ.get('PRPRODUCER_EVAL_ROOT', Path(__file__).resolve().parents[2])); B=T/'asset_library/outputs'; R=B/'bmk_website9_full264_20261115'; OLD=B/'bmk_website9_20261114/original30'
def read(p):return json.loads(p.read_text())
def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()
def main():
 assert 'worker' in socket.gethostname()
 R.mkdir(exist_ok=True)
 assert not (R/'manifest.json').exists(),'Already frozen; do not overwrite'
 old=read(OLD/'manifest.json'); catalog=read(B/'bmk_v9_allmethods_20261109/frontend_review_cache/catalog.json'); cohort=read(B/'bmk_v10_mask264_20261112/cohort.json'); td=read(B/'bmk_t2v_265_20261112/verified_final_manifest.json')
 cases={c['id']:c for c in catalog['cases'] if c.get('active_bmk')}; ids=sorted(cases)
 assert len(ids)==264 and set(ids)=={c['id'] for c in cohort['cases']}
 cm={c['id']:c for c in cohort['cases']}
 assert all(cases[c]['query']==cm[c]['prompt'] for c in ids),'Query differs between frozen cohort and catalog'
 tm={(v['case_id'],v['method']):v for v in td['videos'] if v.get('decode_exit_code')==0}
 methods=old['methods'];jobs=[];missing=[]
 for cid in ids:
  for m in methods:
   v=tm.get((cid,m),{}) if m in ['wan3','minimax_h3'] else cases[cid]['results'].get(m,{})
   source=v.get('source') or v.get('path');p=Path(source) if source else None
   if not p or not p.is_file() or (m not in ['wan3','minimax_h3'] and not v.get('video_url')):
    missing.append({'case_id':cid,'method':m,'state':'input_video_missing','source':source,'catalog_status':v.get('status'),'detail':v.get('detail')});continue
   jobs.append({'case_id':cid,'method':m,'method_label':m,'video':str(p),'query':cases[cid]['query'],'query_sha256':hashlib.sha256(cases[cid]['query'].encode()).hexdigest(),'expected_sha256':v.get('sha256') or v.get('video_sha256'),'source_manifest':'bmk_t2v_265_20261112/verified_final_manifest.json' if m in ['wan3','minimax_h3'] else 'bmk_v9_allmethods_20261109/frontend_review_cache/catalog.json'})
 def freeze(j):
  j['sha256']=sha(Path(j['video']));assert not j['expected_sha256'] or j['expected_sha256']==j['sha256'],(j['case_id'],j['method'],'source hash changed');return j
 with ThreadPoolExecutor(4) as pool:jobs=list(pool.map(freeze,jobs))
 for name,src in [('catalog_snapshot.json',catalog),('cohort_snapshot.json',cohort),('t2v_snapshot.json',td)]:save(R/name,src)
 for name,src in [('scoring_prompt.txt',OLD/'scoring_prompt.txt'),('schema.json',OLD/'schema.json'),('website_rubric.json',OLD.parent/'website_rubric.json')]:shutil.copyfile(src,R/name)
 assert sha(R/'scoring_prompt.txt')==old['prompt_sha256']=='551e416cc324be47375c686122fef1c303c8cfcb2ccd0eadbfa42173f9ff63cc'
 try:(R/'private').symlink_to(OLD/'private',target_is_directory=True)
 except FileExistsError:pass
 man={k:old[k] for k in ['methods','reviewers','metrics','repeats','prompt_sha256','website_schema','score_scale','rubric_sha256']}
 man.update(ids=ids,jobs=jobs,missing_videos=missing,target=len(jobs)*6,planned_target=264*8*6,created_at=time.time(),schema_sha256=sha(R/'schema.json'),sampling='Unchanged native v5 36 frames:24 uniform+8 transition+4 detail;480p/720p',selection='ALL264 active cases; all8 batchV4.1/native methods. Missing videos remain explicit. No selected/refined substitution.',generation={'qwen27b':{'temperature':0,'max_tokens':8192,'enable_thinking':False},'gemini31pro':{'temperature':0,'maxOutputTokens':16384,'thinking':'provider default; unchanged','responseMimeType':'application/json'}})
 save(R/'manifest.json',man);save(R/'missing_videos.json',missing)
 # Reuse exact original30 identities only. Old Gemini8192 and human selected/refined are ineligible.
 reused=[];refusals=[];oj={(j['case_id'],j['method']):j for j in old['jobs']}
 for j in jobs:
  prev=oj.get((j['case_id'],j['method']))
  if not prev or any(j[k]!=prev[k] for k in ['sha256','query_sha256','query']):continue
  for rv in man['reviewers']:
   srcroot=OLD if rv=='qwen27b' else OLD/'profiles/gemini16384'
   for rep in [1,2,3]:
    src=srcroot/'scores'/rv/f'rep{rep}'/j['case_id']/j['method'];p=src/'score.json'
    if not p.exists():continue
    d=read(p)
    assert d['video_sha256']==j['sha256'] and d['query_sha256']==j['query_sha256'] and d['prompt_sha256']==man['prompt_sha256']
    assert d['actual_model']==man['reviewers'][rv]['model'] and d['repeat']==rep
    if rv=='gemini31pro':assert d['generation_config_sha256']=='914e598255045ce113a759442e3c2bca66a9b732651349c149f2840ed3ad4f37'
    import sys
    sys.path.insert(0,str(R));from site_validator import validate
    validate(d,{})
    dest=R/'scores'/rv/f'rep{rep}'/j['case_id']/j['method'];dest.mkdir(parents=True,exist_ok=True)
    for name in ['score.json','request_metadata.json']:
     if (src/name).exists():shutil.copyfile(src/name,dest/name)
    save(dest/'reuse_receipt.json',{'source':str(src),'source_score_sha256':sha(p),'same_video_query_prompt_schema_sampler_model_generation_repeat':True,'at':time.time()})
    reused.append({'reviewer':rv,'case_id':j['case_id'],'method':j['method'],'repeat':rep})
   key=f"{rv}_{j['sha256']}_{j['query_sha256']}_{man['prompt_sha256']}.json";p=OLD/'provider_refusals'/key
   if p.exists():
    dst=R/'provider_refusals'/key;dst.parent.mkdir(exist_ok=True);shutil.copyfile(p,dst);refusals.append(key)
 save(R/'reuse_receipts.json',{'valid_cells':reused,'refusal_input_keys':refusals})
 counts={m:sum(j['method']==m for j in jobs) for m in methods};print(json.dumps({'cases':len(ids),'available_videos':len(jobs),'missing_videos':len(missing),'scorable_cells':man['target'],'planned_cells':man['planned_target'],'by_method':counts,'reused_valid':len(reused),'known_refusal_inputs':len(refusals)},indent=2),flush=True)
if __name__=='__main__':main()

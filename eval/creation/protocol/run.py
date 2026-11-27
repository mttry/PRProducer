"""Full cohort runner. Same accepted protocol; no score/ranking-dependent changes."""
import argparse,fcntl,hashlib,importlib.util,json,socket,sys,threading,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
T=Path(os.environ.get('PRPRODUCER_EVAL_ROOT', Path(__file__).resolve().parents[2]));B=T/'asset_library/outputs';R=B/'bmk_website9_full264_20261115';C=B/'bmk_scoring_calibration_20261114'
spec=importlib.util.spec_from_file_location('base30',B/'bmk_common30_5metric_20261113/run.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
sys.path[:0]=[str(R),str(C)]
from site_validator import validate
from provider_feedback import install

def main():
 assert 'worker' in socket.gethostname()
 ap=argparse.ArgumentParser();ap.add_argument('--reviewer',choices=['qwen27b','gemini31pro'],required=True);ap.add_argument('--workers',type=int,default=3);args=ap.parse_args();rv=args.reviewer
 assert 1<=args.workers<=9
 man=r.read(R/'manifest.json');prompt=(R/'scoring_prompt.txt').read_text();schema=r.read(R/'schema.json')
 assert hashlib.sha256(prompt.encode()).hexdigest()==man['prompt_sha256']
 assert r.sha(R/'schema.json')==man['schema_sha256']
 r.R=R;r.PS=man['prompt_sha256'];r.METRICS=man['metrics'];r.s.PROMPT=prompt;r.s.SCHEMA=schema;r.s.METRICS=man['metrics'];r.s.validate=validate;r.s.OUT=R/'scores'
 r.s.REVIEWERS=man['reviewers'];r.s.v4.MAX_OUTPUT=8192 if rv=='qwen27b' else 16384
 for d in ['locks','sample_locks','run_states']:(R/d).mkdir(exist_ok=True)
 lock=(R/(rv+'.runner.lock')).open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 # Dedicated cache; import only byte-verified original30 sampling manifests when present.
 r.s.v5.CACHE=R/'frames';install(r,R)
 def sample(job):
  with (R/'sample_locks'/(job['sha256']+'.lock')).open('w') as f:
   fcntl.flock(f,fcntl.LOCK_EX)
   value=r.sample(job)
   assert value['source_sha256']==job['sha256'] and len(value['frames'])==36
   return value
 r.s.v5.sample=sample
 parent_one=r.one;parent_opener=r.s.prior.opener;tls=threading.local()
 gen=man['generation'][rv];gsha=hashlib.sha256(json.dumps(gen,sort_keys=True).encode()).hexdigest()
 if rv=='gemini31pro':assert gsha=='914e598255045ce113a759442e3c2bca66a9b732651349c149f2840ed3ad4f37'
 class Response:
  def __init__(self,response):self.response=response
  def __enter__(self):self.response.__enter__();return self
  def __exit__(self,*a):return self.response.__exit__(*a)
  def read(self,*a,**kw):
   raw=self.response.read(*a,**kw)
   try:
    d=json.loads(raw);j,rep=tls.context
    receipt={'case_id':j['case_id'],'method':j['method'],'reviewer':rv,'repeat':rep,'generation_config_sha256':gsha,'elapsed_seconds':time.time()-tls.request_at,'at':time.time()}
    if rv=='gemini31pro':receipt.update(actual_model=d.get('modelVersion'),usageMetadata=d.get('usageMetadata'),finishReason=(d.get('candidates') or [{}])[0].get('finishReason'))
    else:receipt.update(actual_model=d.get('model'),usage=d.get('usage'),finishReason=(d.get('choices') or [{}])[0].get('finish_reason'))
    r.save(R/'receipts'/f"{rv}_{j['case_id']}_{j['method']}_{rep}_{time.time_ns()}.json",receipt)
   except (ValueError,TypeError):pass
   return raw
 class Opener:
  def __init__(self):self.parent=parent_opener()
  def open(self,req,*a,**kw):
   body=json.loads(req.data);assert req.full_url==man['reviewers'][rv]['endpoint']
   if rv=='gemini31pro':
    cfg=body['generationConfig'];assert cfg['maxOutputTokens']==16384 and cfg['temperature']==0 and 'thinkingConfig' not in cfg
    assert cfg['responseMimeType']=='application/json' and cfg['responseSchema']==r.s.v4.native_schema(schema)
   else:
    assert body['max_tokens']==8192 and body['temperature']==0 and body['chat_template_kwargs']=={'enable_thinking':False}
    assert body['model']==man['reviewers'][rv]['model'] and body['response_format']['json_schema']['schema']==schema
   tls.request_at=time.time();return Response(self.parent.open(req,*a,**kw))
 r.s.prior.opener=Opener
 def one(j,rep):
  tls.context=(j,rep)
  try:
   dest=r.s.OUT/rv/f'rep{rep}'/j['case_id']/j['method'];p=dest/'score.json'
   # Validate cache identity before the native runner's existing-file fast path.
   if p.exists():
    d=r.read(p);assert d['query_sha256']==j['query_sha256'] and d['actual_model']==man['reviewers'][rv]['model'] and d['repeat']==rep
    assert d['case_id']==j['case_id'] and d['method']==j['method']
    if rv=='gemini31pro':assert d.get('generation_config_sha256')==gsha
   parent_one(j,rv,rep)
   if p.exists():
    d=r.read(p);validate(d,{})
    assert d['video_sha256']==j['sha256'] and d['prompt_sha256']==r.PS and d['query_sha256']==j['query_sha256']
    assert d['actual_model']==man['reviewers'][rv]['model'] and d['repeat']==rep
    d['generation_config_sha256']=gsha;r.save(p,d)
    meta=r.read(dest/'request_metadata.json');meta.update(generation_config=gen,generation_config_sha256=gsha);r.save(dest/'request_metadata.json',meta)
   return bool(p.exists())
  finally:tls.context=None
 total=len(man['jobs'])*3;done=0;last=0
 def progress(state):r.save(R/'run_states'/f'{rv}.json',{'reviewer':rv,'pid':__import__('os').getpid(),'state':state,'scheduled_cells':total,'handled_cells':done,'at':time.time()})
 progress('running')
 with ThreadPoolExecutor(args.workers) as pool:
  fs=[pool.submit(one,j,rep) for rep in [1,2,3] for j in man['jobs']]
  for f in as_completed(fs):
   f.result();done+=1
   if time.monotonic()-last>30:progress('running');last=time.monotonic()
 progress('credential_blocked' if r.stop.is_set() else 'pass_finished');print('FULL264 PASS FINISHED',rv,done,flush=True)
if __name__=='__main__':main()

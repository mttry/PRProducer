"""Run fixed core tasks exactly once across workers; no stale-claim guessing."""
import argparse,concurrent.futures,json,os,socket,subprocess,sys,time,urllib.request
from pathlib import Path
HERE=Path(os.environ.get('PRPRODUCER_EVAL_ROOT', Path(__file__).resolve().parents[2])) / 'eval/composition'
sys.path.insert(0,str(HERE));from common import save

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',choices=['main','no_visual','deepseek'],required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--url',default='http://127.0.0.1:8052');a=p.parse_args()
 gs=json.loads((HERE/'manifest.json').read_text())['sequences'];gs=[g for g in gs if a.model!='deepseek' or g['split']=='new'];gs.sort(key=lambda g:(g['steps'],g['id']))
 host=socket.gethostname();receipt=HERE/'dispatchers'/f'{a.model}-{host}.json';receipt.parent.mkdir(exist_ok=True)
 if receipt.exists():raise FileExistsError(receipt)
 owner={'model':a.model,'host':host,'pid':os.getpid(),'workers':a.workers,'url':a.url,'started':time.time()};save(receipt,owner)
 claims=HERE/'claims'/a.model;claims.mkdir(parents=True,exist_ok=True)
 def work(g,claim):
  d=HERE/'runs'/a.model/g['id'];d.mkdir(parents=True,exist_ok=True)
  with (d/'worker.log').open('w') as log:
   proc=subprocess.Popen([sys.executable,str(HERE/'run_core.py'),'--model',a.model,'--url',a.url,'--id',g['id']],stdout=log,stderr=subprocess.STDOUT)
   save(claim/'owner.json',dict(owner,child_pid=proc.pid,id=g['id'],started=time.time()))
   rc=proc.wait()
  s=d/'status.json'
  result=json.loads(s.read_text()) if s.exists() else {'id':g['id'],'status':'infrastructure_failure','exit_code':rc}
  save(claim/'finished.json',dict(id=g['id'],exit_code=rc,status=result.get('status'),ended=time.time()))
  return result
 active={}
 with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
  while True:
   for f in list(active):
    if f.done():
     try:f.result()
     except Exception as e:save(active[f]/'dispatch_error.json',{'error':str(e)})
     del active[f]
   index=HERE/'readiness.json'
   ready=set(json.loads(index.read_text()).get('ready',[])) if index.exists() else set()
   healthy=True
   if a.model!='deepseek':
    try:
     with urllib.request.urlopen(a.url+'/v1/models',timeout=5) as f:d=json.load(f)
     expected='main-6830' if a.model=='main' else 'no-visual-6830'
     healthy=any(expected in m.get('root','') for m in d.get('data',[]))
    except Exception:healthy=False
   # Every official dispatch waits for its own full closed-loop smoke result.
   gate=HERE/('smoke_v2' if a.model=='deepseek' else 'smoke')/a.model/('new_258515_000f42d6' if a.model=='deepseek' else 'old_102976_000f4260')/'status.json'
   passed=gate.exists() and json.loads(gate.read_text()).get('status')=='complete'
   if healthy and passed:
    for g in gs:
     if len(active)>=a.workers:break
     if g['id'] not in ready:continue
     claim=claims/g['id']
     try:claim.mkdir()
     except FileExistsError:continue
     save(claim/'owner.json',dict(owner,id=g['id'],started=time.time()))
     active[pool.submit(work,g,claim)]=claim
   finished=sum((claims/g['id']/'finished.json').exists() for g in gs)
   save(receipt,dict(owner,phase='running' if passed else 'waiting_for_smoke',healthy=healthy,active=len(active),finished=finished,total=len(gs),updated=time.time()))
   if finished==len(gs) and not active:break
   time.sleep(15)
 save(receipt,dict(owner,phase='finished',total=len(gs),ended=time.time()))
if __name__=='__main__':main()

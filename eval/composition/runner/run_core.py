"""Exact core-cohort, real-state autoregressive evaluation with original native GT."""
from prp_config import API_KEY_FILE, alias_path
import argparse,copy,importlib.util,json,os,sys,time,traceback,hashlib
from pathlib import Path
ROOT=Path(os.environ.get('PRPRODUCER_EVAL_ROOT', Path(__file__).resolve().parents[2]));HERE=ROOT/'composition_ablation_core_20261103'
sys.path[:0]=[str(HERE),str(ROOT),str(ROOT/'qwen35_runtime'),str(ROOT/'no_visual_ablation_20261102/eval_20261103')]
os.environ.setdefault('MEDIA_PROBE_DISABLE_PERSISTENT_CACHE','1');os.environ.setdefault('QWEN35_ENABLE_THINKING','0');os.environ['CREATIVE_EDITOR_THINKING']='disabled'
from common import *
from repair_text_source_intervals import sync_text_source_intervals,CONTRACT
from qwen35_runtime.clip_track_state import NEW_GUIDE,OLD_INSTR,NEW_INSTR
from self_forcing_dataset_utils import parse_assistant_tool_calls
from core_sequence_state_reward import find_sequence,sequence_clips,score_core_sequence_states
from v2_geometry_scoring import resolve_state_for_scoring
spec=importlib.util.spec_from_file_location('reference_rollout',ROOT/'showcase6830_20261101/run_sequence.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)

def seconds(x):
 return float(x.get('seconds',0) if isinstance(x,dict) else x or 0)

def template(row,g):
 r=copy.deepcopy(row);m=next(m for m in r['messages'] if m['role']=='user');t=m['content']
 t=t.replace(OLD_INSTR,NEW_INSTR)
 oldguide=("- In project_state_json below, the project tree includes only already-created sequences, already-used assets, and their folder ancestry.\n"
  "- In project_state_json below, only the active sequence listed in active_sequence_alias has detailed timeline state under project.sequences.")
 t=t.replace(oldguide,NEW_GUIDE)
 t=t.replace('Return reasoning in <think>...</think>, followed by JSON.','Return a JSON object containing only ToolCalls.')
 t=t.replace('Return JSON only.','Return a JSON object containing only ToolCalls.')
 t=t.replace('After the reasoning, return the exact JSON tool calls for this step.','Return the exact JSON tool calls for this step.')
 t=t.replace('Use the semantic plan to explain the intended edit and its concrete parameters inside <think>...</think>. Then return a JSON object containing only ToolCalls.','Use the semantic plan to determine the edit and its concrete parameters. Return a JSON object containing only ToolCalls.')
 line='sequence_name: '+str(r['metadata']['sequence_name'])
 if 'sequence_duration_seconds:' not in t:t=t.replace(line,line+'\nsequence_duration_seconds: '+str(g['duration']),1)
 # Audio payload is already represented by its frozen real-source caption.
 if '<audio>' in t:
  cap=block(t,'Source asset caption');t=t.replace('<audio>','Audio caption (timestamps in source-media seconds):\n'+json.dumps(cap,ensure_ascii=False));r['audios']=[]
 m['content']=t
 for key in ['images','videos','audios']:r[key]=[str(alias_path(x)) for x in r.get(key,[])]
 r['metadata'].update(toolContract='v3',timebase='v3-absolute-20261026',state_format='clip-track-v2-audio-20261029',sequenceDurationSeconds=g['duration'])
 return r

def run(g,model,url,out):
 started=time.time();out.mkdir(parents=True,exist_ok=True)
 status=dict(id=g['id'],split=g['split'],model=model,status='running',completed_steps=0,total_steps=g['steps'],
   protocol='empty-state autoregressive; frozen sources and plans; actual generated state/render only',
   gt_state_json=g['state_json'],scoring_fps=1,source_sha256=g['source_sha256'],invalid_steps=0,text_source_interval_contract=CONTRACT)
 save(out/'status.json',status)
 engine=None
 try:
  ready=json.loads((HERE/'annotation'/g['id']/'INPUT_READY.json').read_text());p=Path(ready['rows_path']);assert sha(p)==ready['rows_sha256']
  rs=[json.loads(l) for l in p.open()];assert len(rs)==g['steps']
  gt=json.loads(Path(g['state_json']).read_text());gtseq=find_sequence(gt,g['sequence_alias']);clips=sequence_clips(gtseq)
  # Sequence duration is target context, not the content of any GT intermediate state.
  g=dict(g,duration=max([c.end for c in clips]+[0]))
  if not g['duration']:
   seq=find_sequence(gt,g['sequence_alias'])
   g['duration']=max([seconds(c.get('end',c.get('endTimeSeconds',0))) for k in ['video_tracks','audio_tracks'] for t in seq.get(k,[]) for c in t.get('clips',[])]+[0])
  if g['duration']<=0:raise ValueError('Missing positive actual GT sequence duration')
  engine,prompt,kinds,sizes=base.initialize(g,rs)
  for source_row in rs:
   frozen_media=source_row['metadata'].get('sourceResolvedMedia') or source_row['metadata'].get('sourceFrozenRender')
   if frozen_media:
    alias=(source(source_row) or {}).get('projectItemAlias');item=engine.project_items_by_alias.get(alias)
    if item is not None:item['media_path']=frozen_media
  for index,r in enumerate(rs):
   binds=r['metadata'].get('implicitCreateBindings',[]);aliases=[b['clipAlias'] for b in binds if b.get('clipAlias')]
   if len(aliases)==1:r['_eval_clip_alias']=aliases[0]
  if model=='deepseek':
   from prproducer.creative_api_editor_client import ApiEditorClient
   client=ApiEditorClient(os.environ.get('PRPRODUCER_EVAL_EDITOR_MODEL', 'deepseek-v4.1-flash'), str(API_KEY_FILE))
  else:
   from qwen35_runtime.qwen35_vllm_eval_client import Qwen35VllmEvalClient
   client=Qwen35VllmEvalClient(url,'qwen3.5-9b',15104)
  obs=None
  for i,raw in enumerate(rs,1):
   d=out/f'step_{i:04d}';d.mkdir(exist_ok=True)
   r=template(raw,g)
   repaired=sync_text_source_intervals(prompt,engine.state)
   save(d/'text_source_interval_repair.json',{'contract':CONTRACT,'repairs':repaired})
   inp=base.make_input(r,engine,prompt,kinds,sizes,obs)
   if model=='no_visual':
    from no_visual_input import build_no_visual_input
    from state_caption_sampling import caption_actual_state
    inp=build_no_visual_input(inp,obs,d/'pre_state_caption',captioner=caption_actual_state)
   save(d/'input.json',inp)
   content,finish,tokens=client.infer_row(inp,4096)
   save(d/'prediction.json',dict(content=content,finish_reason=finish,tokens=tokens,reasoning=getattr(client,'last_reasoning','')))
   calls,error=parse_assistant_tool_calls(content)
   calls=decode(inp,calls or []);save(d/'model_calls.v3.json',calls)
   executed=[];warnings=[]
   if not error:
    before_state=copy.deepcopy(engine.state);before_prompt=copy.deepcopy(prompt)
    try:executed,warnings=base.execute(engine,prompt,calls,raw,g,i)
    except (ValueError,KeyError,TypeError,NotImplementedError) as exc:
     # Match the original core evaluator's invalid-step no-op policy, for ALL models.
     # Roll back partial effects so malformed calls cannot leak partial execution.
     engine=base.RenderablePremiereState(before_state,empty=False);prompt=before_prompt
     error=f'{type(exc).__name__}: {exc}'
   if error:
    status['invalid_steps']+=1;save(d/'invalid_noop.json',{'error':str(error),'policy':'invalid prediction is a no-op; continue autoregressive evaluation'})
   save(d/'executed_calls.json',executed);save(d/'clock_warnings.json',warnings)
   save(out/'pred_state.json',engine.state);save(d/'state.json',engine.state)
   # Observation is always rendered from this model's actual state. Never GT fallback.
   if i<len(rs):
    has_visual=any(t.get('clips') for seq in engine.state['project']['sequences'] for t in seq.get('video_tracks',[]))
    obs=base.render(engine,g,d) if has_visual else None
   status.update(completed_steps=i,elapsed_seconds=time.time()-started,observation_video=str(obs) if obs else None);save(out/'status.json',status)
  resolved,audit=resolve_state_for_scoring(engine.state,Path(os.environ['PRPRODUCER_CREATIVEPR_DATA'])/g['case_id'])
  score=score_core_sequence_states(resolved,gt,g['sequence_alias'],fps=1)
  save(out/'metrics.json',score);save(out/'geometry_scoring_audit.json',audit)
  status.update(status='complete',scores=score['scores'],reward=score['reward'])
 except Exception as e:
  status.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
  if engine is not None:save(out/'pred_state.json',engine.state)
 status['elapsed_seconds']=time.time()-started;save(out/'status.json',status);print(json.dumps(status,ensure_ascii=False),flush=True);return status

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--id',required=True);p.add_argument('--model',choices=['main','no_visual','deepseek'],required=True);p.add_argument('--url',default='http://127.0.0.1:8052');p.add_argument('--run',default='runs');a=p.parse_args()
 g=next(g for g in selection() if g['id']==a.id);out=HERE/a.run/a.model/g['id']
 if (out/'status.json').exists():raise FileExistsError(out)
 run(g,a.model,a.url,out)

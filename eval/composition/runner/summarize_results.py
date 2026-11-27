"""Summarize audited outcomes without inventing absent metrics or hiding coverage."""
import argparse,collections,json,pathlib,subprocess,sys,time
H=pathlib.Path(os.environ.get('PRPRODUCER_EVAL_ROOT', Path(__file__).resolve().parents[2])) / 'eval/composition'
p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');a=p.parse_args()
cmd=[sys.executable,str(H/'audit_final_outcomes.py')]
if a.require_complete:cmd.append('--require-complete')
subprocess.run(cmd,check=True)
d=json.loads((H/'final_outcome_audit.json').read_text());by=collections.defaultdict(list)
for r in d['outcomes']:by[r['model']+'_'+('old' if r['id'].startswith('old_') else 'new')].append(r)
lines=['# Composition core autoregressive evaluation','',f"Audit timestamp (Unix): {d['at']}",f"Final verified: {d['complete']}",'','Scores are 0–1. Each value is the arithmetic mean over applicable audited complete trajectories. Counts accompany each metric; failed/pending trajectories are not assigned fabricated terminal scores.','', '| Group | Complete / planned | Layout | Timing | Relation | Effect | Reward |','|---|---:|---:|---:|---:|---:|---:|']
summary={}
for group,planned in [('main_old',441),('main_new',400),('deepseek_new',400),('no_visual_old',441),('no_visual_new',400)]:
 rows=by[group];metrics={}
 for metric in ['layout','time','relation','effect','opacity','other_effect','reward']:
  vals=[r['reward'] if metric=='reward' else r['scores'].get(metric) for r in rows];vals=[v for v in vals if isinstance(v,(int,float))]
  metrics[metric]={'count':len(vals),'mean':sum(vals)/len(vals) if vals else None}
 def fmt(m):
  v=metrics[m];return f"{v['mean']:.4f} (n={v['count']})" if v['count'] else 'N/A'
 lines.append('| '+group+' | '+f'{len(rows)} / {planned}'+' | '+' | '.join(fmt(m) for m in ['layout','time','relation','effect','reward'])+' |')
 summary[group]={'planned':planned,'counts':d['groups'].get(group,{}),'metrics':metrics}
lines+=['','## Protocol and limits','','- Old cohort: all 441 original Validation60 core sequences (3,671 steps); new cohort: all 400 balanced-unseen60 core sequences (4,418 steps).','- Empty-state autoregressive rollout, actual generated state/observation only, original native GT, state metric v9 arithmetic-relation20 at 1 fps. Frozen source assets, semantic plans, source captions and overall targets are shared between methods.','- Main and w/o video each use 32 NPUs (two 16-device DP pools). DeepSeek uses the API with thinking disabled. Output budget remains 4,096 for all Editors.','- W/o video receives no visual/audio payload; actual on-policy intermediate observations are captioned. User-approved fixed 129-trajectory/405-step PTS replay replaces original attempts, which remain preserved.','- new_33381_000f4282 failed audio input preparation in all three new-test methods. User explicitly retained Gemini maxOutputTokens=2,048 and requested recording failure.','- Text is not an independently implemented metric in this scorer. Do not fill a Text table cell with opacity/effect/reward.',
'- Pending decision: no_visual/new_2318805_000f428b exceeded context by one token (11009 input +4096 reserved output >15104). No service context change has been authorized or applied.',
'- Pending input fidelity issue: full native-source interval audit found insert_graphic_clip text in/out omitted from later prompt state, although native render state and training examples contain the interval. No input repair or additional mechanism-based replay has been authorized yet. Do not describe the full input-source audit as passing.','- Historical old-Validation60 DeepSeek results used legacy schema/input, so they are not an identical-v3-input ablation. They are outside this newly requested DeepSeek run.','','## Coverage and failures','', '```json',json.dumps(d['groups'],ensure_ascii=False,indent=2),'```','']
(H/'RESULTS.md').write_text('\n'.join(lines));(H/'summary_metrics.json').write_text(json.dumps({'at':time.time(),'complete':d['complete'],'groups':summary},ensure_ascii=False,indent=2));print('Wrote RESULTS.md and summary_metrics.json; final_verified=',d['complete'])

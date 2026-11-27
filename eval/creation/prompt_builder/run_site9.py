"""Frozen live website criteria, five dimensions, native1–9; all methods use identical protocol."""
import importlib.util,sys,json,os,hashlib,fcntl,argparse,socket,time,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
T=Path(os.environ.get('PRPRODUCER_EVAL_ROOT', Path(__file__).resolve().parents[2]));B=T/'asset_library/outputs';ROOT=B/'bmk_website9_20261114';C=B/'bmk_scoring_calibration_20261114'
spec=importlib.util.spec_from_file_location('base30',B/'bmk_common30_5metric_20261113/run.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(C))
from site_validator import METRICS,validate
from provider_feedback import install

def main():
    assert 'worker' in socket.gethostname()
    ap=argparse.ArgumentParser();ap.add_argument('--group',choices=['original30','human20'],required=True);ap.add_argument('--reviewer',choices=['qwen27b','gemini31pro']);ap.add_argument('--prepare',action='store_true');ap.add_argument('--workers',type=int,choices=[3,6],default=3);args=ap.parse_args()
    out=ROOT/args.group;out.mkdir(exist_ok=True);(out/'locks').mkdir(exist_ok=True)
    try:(out/'private').symlink_to(B/'bmk_common30_5metric_20261113/private',target_is_directory=True)
    except FileExistsError:pass
    rubric=json.loads((ROOT/'website_rubric.json').read_text());assert set(rubric['metrics'])==set(METRICS) and rubric['score_scale']=={'minimum':1,'maximum':9,'step':1}
    criteria=json.dumps({'metric_definitions':rubric['metric_definitions'],'score_scale':rubric['score_scale']},ensure_ascii=False,indent=2)
    facts=r.s.v4.FACT_PROMPT.replace('1-32','1-36').replace('frames 1-32','frames 1-36')
    facts=facts.replace('five 1-100 integer scores using the unchanged dimension criteria and bands above','five 1-9 integer scores using ONLY the website criteria and bands above')
    facts=facts.replace('query_relevance references the requirement/scene observations;','visual_richness references visible elements/layouts/scenes;')
    prompt='''你是独立视频审看员。以下是当前在线评分网站的原文定义与1–9分区间，这是本轮唯一评分标准。
所有视频采用相同标准；不提供方法名，不预设排名，不要求任何方法更高。逐维使用原文的判断点和分段，
在对应分段内选择整数并用可见证据解释。不要额外加入旧专业评分中的创意门槛或对特定转场名称的奖励。
Query仅用于网站原文需要的时长、对应场景和元素上下文，不另设需求相关性或风格一致性分数。
先观察事实，再评分。转场应记录交接前、中间、交接后的可见状态与元素交接；不能仅凭名称推断丝滑或生硬。
丰富度按网站定义，明确观察Logo和品牌是否完整、是否有适量装饰、Logo是否有可观察的动画；不要从文件或流程猜测。
缺采样记为不确定，不把未看见的中间状态编造为无缺陷，也不要凭缺采样编造故障。图像不能证明音频或连续动作质量。
保留所有可见优点、问题与不确定性。只输出指定JSON事实与分数，不输出预设排名。

网站标准原文：
'''+criteria+'\n'+facts
    ps=hashlib.sha256(prompt.encode()).hexdigest();repeats=3 if args.group=='original30' else 1
    src=json.loads(((B/'bmk_common30_5metric_20261113/manifest.json') if args.group=='original30' else C/'human_manifest.json').read_text())
    jobs=src['jobs'];ids=src['ids'];methods=src['methods'];target=len(jobs)*2*repeats
    config={'ids':ids,'jobs':jobs,'methods':methods,'reviewers':r.s.REVIEWERS,'metrics':list(METRICS),'repeats':repeats,'target':target,
            'prompt_sha256':ps,'website_schema':rubric['metric_schema_version'],'score_scale':rubric['score_scale'],
            'rubric_sha256':hashlib.sha256((ROOT/'website_rubric.json').read_bytes()).hexdigest(),
            'selection':'Unchanged original30 batch cohort' if args.group=='original30' else 'Frozen website human20 selected/refined video cohort; separate from batch30',
            'stopping_rule':'One website-contract correction fixed before outputs; no desired method rank. Report refusals/missing explicitly.'}
    manifest=out/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==config,'Protocol changed after freeze'
    else:r.save(manifest,config)
    (out/'scoring_prompt.txt').write_text(prompt)
    r.R=out;r.PS=ps;r.s.PROMPT=prompt;r.s.METRICS=list(METRICS);r.s.OUT=out/'scores';r.s.validate=validate
    r.s.SCHEMA['properties']['scores']['properties']={k:v for k,v in r.s.SCHEMA['properties']['scores']['properties'].items() if k in METRICS}
    r.s.SCHEMA['properties']['scores']['required']=list(METRICS)
    for node in r.s.SCHEMA['properties']['scores']['properties'].values():node['properties']['score']['maximum']=9
    r.save(out/'schema.json',r.s.SCHEMA);r.save(out/'protocol.json',config)
    if args.prepare:print('SITE9 PREPARED',args.group,len(ids),len(jobs),'target',target,'prompt',ps,flush=True);return
    assert args.reviewer
    install(r,out)
    r.s.v5.CACHE=(B/'bmk_common30_5metric_20261113/frames') if args.group=='original30' else C/'frames'
    shared=C/'sample_locks' if args.group=='human20' else out/'sample_locks';shared.mkdir(exist_ok=True)
    def sample(job):
        with (shared/(job['sha256']+'.lock')).open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);return r.sample(job)
    r.s.v5.sample=sample
    lock=(out/(args.reviewer+'.runner.lock')).open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.group=='human20':
        split=json.loads((C/'split.json').read_text());jobs=sorted(jobs,key=lambda j:(j['case_id'] not in split['calibration_ids'],j['case_id'],j['method']))
    def progress():
        counts={rv:len(list((out/'scores'/rv).glob('rep*/*/*/score.json'))) for rv in r.s.REVIEWERS}
        r.save(out/'progress.json',{'target':target,'completed':sum(counts.values()),'by_reviewer':counts,'updated_at':time.time(),'score_scale':'1-9','website_schema':rubric['metric_schema_version']})
    with ThreadPoolExecutor(args.workers) as pool:
        tasks=[pool.submit(r.one,j,args.reviewer,rep) for rep in range(1,repeats+1) for j in jobs]
        for f in as_completed(tasks):f.result();progress()
    progress();print('SITE9 RUN TERMINAL',args.group,args.reviewer,flush=True)
if __name__=='__main__':main()

"""Score the same frozen videos from 32 explicit timestamped frames."""
from prp_config import CAPTION_BASE_URL
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os

EVAL_REQUIRE_HOST = os.environ.get('PRPRODUCER_EVAL_REQUIRE_HOST', '')
EVAL_CPUS = {int(x) for x in os.environ.get('PRPRODUCER_EVAL_CPUS', '').split(',') if x.strip()}
from pathlib import Path
import socket
import subprocess
import bisect
import time
import urllib.request
import urllib.error

TRAIN = Path(os.environ.get('PRPRODUCER_EVAL_ROOT', Path(__file__).resolve().parents[2]))
OUT = TRAIN / 'asset_library/outputs/frontend_qwen27b_frames32_five_100_review_20261106'
FRAME_CACHE = Path(os.environ.get('PRPRODUCER_EVAL_CACHE', '.cache'))
PREVIOUS = TRAIN / 'asset_library/outputs/frontend_qwen27b_frames32_detailed_v2_review_20261106'
MODEL = 'qwen38-27b-xp'
ENDPOINT = CAPTION_BASE_URL.rstrip('/') + '/chat/completions'
METRICS = ['timing', 'layout', 'transition', 'query_relevance', 'visual_realism']
PROMPT_PATH = Path(__file__).with_name('prompts') / 'qwen_video_review_detailed_v3_five_100point_20261106.txt'
PROMPT = PROMPT_PATH.read_text()

def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)); tmp.replace(path)

def read(path):
    return json.loads(Path(path).read_text())

def opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))

def freeze():
    path = OUT / 'input_manifest.json'
    if path.exists(): return read(path)
    old = read(PREVIOUS / 'input_manifest.json')
    manifest = {**old, 'frozen_at':time.time(), 'hostname':socket.gethostname(),
                'metrics':METRICS, 'score_scale':{'minimum':1,'maximum':100}, 'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),
                'rule_source':'User-confirmed five dimensions, 1-100 points: timing, layout, transition, query relevance and video realism; innovation removed.',
                'visual_realism_definition':'Physical-rule/anatomy/geometry distortion, temporal consistency and fake-looking appearance within intended style.',
                'video_sampling':'32 client-selected chronological frames; uniform time targets over first-to-last frame; nearest actual PTS; height <=480 pixels, aspect preserved.',
                'frame_input_reference':'training/test_temporal_video_caption.py, text timestamp followed by image_url',
                'parent_input_manifest':str(PREVIOUS / 'input_manifest.json')}
    save(OUT / 'frontend_snapshot.json', read(PREVIOUS / 'frontend_snapshot.json'))
    (OUT / 'scoring_prompt.txt').write_text(PROMPT)
    save(path, manifest)
    return manifest


def validate(data):
    if set(data['scores']) != set(METRICS): raise ValueError('Wrong metrics')
    for key in METRICS:
        entry = data['scores'][key]
        if type(entry['score']) is not int or not 1 <= entry['score'] <= 100: raise ValueError('Invalid score')
        if not isinstance(entry['reason'], str) or not entry['reason'].strip(): raise ValueError('Missing reason')
    if not isinstance(data['summary'], str): raise ValueError('Missing summary')
    return data

def sample_frames(job):
    directory = FRAME_CACHE / job['sha256']
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / 'manifest.json'
    if manifest_path.exists():
        manifest = read(manifest_path)
        if len(manifest['frames']) == 32 and all(Path(r['path']).is_file() for r in manifest['frames']):
            return manifest
    probe = json.loads(subprocess.check_output([
        'ffprobe','-v','error','-threads','1','-select_streams','v:0','-show_frames',
        '-show_entries','frame=best_effort_timestamp_time:stream=width,height:format=duration',
        '-of','json',job['video']],timeout=120))
    frames = probe['frames']
    pts = [float(r['best_effort_timestamp_time']) for r in frames]
    if len(pts)<32 or any(b<=a for a,b in zip(pts,pts[1:])):
        raise ValueError('Need >=32 frames with strictly increasing PTS')
    targets = [pts[0]+(pts[-1]-pts[0])*i/31 for i in range(32)]
    indices=[]
    for target in targets:
        right = bisect.bisect_left(pts,target)
        candidates = [i for i in (right-1,right) if 0<=i<len(pts)]
        indices.append(min(candidates,key=lambda i:abs(pts[i]-target)))
    if len(set(indices))!=32: raise ValueError('Sampling would repeat decoded frames')
    expression = '+'.join(f'eq(n\\,{index})' for index in indices)
    subprocess.run(['ffmpeg','-v','error','-nostdin','-threads','1','-filter_threads','1',
        '-i',job['video'],'-an','-vf',f"select='{expression}',scale=-2:min(480\\,ih)",
        '-vsync','0','-frames:v','32','-q:v','3','-y',str(directory/'frame_%02d.jpg')],
        check=True,capture_output=True,timeout=180)
    paths=sorted(directory.glob('frame_*.jpg'))
    if len(paths)!=32: raise ValueError(f'Expected 32 extracted frames, got {len(paths)}')
    image_info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
        'stream=width,height','-of','json',str(paths[0])],timeout=20))['streams'][0]
    manifest={'source':job['video'],'source_sha256':job['sha256'],'frame_count':32,
              'duration_seconds':float(probe['format']['duration']),
              'width':image_info['width'],'height':image_info['height'],
              'sampling':'uniform time targets, nearest decoded PTS, first and last included',
              'frames':[{'ordinal':n+1,'frame_index':index,'time_seconds':pts[index]-pts[0],
                         'source_pts_seconds':pts[index],'target_time_seconds':target-pts[0],
                         'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
                        for n,(index,target,path) in enumerate(zip(indices,targets,paths))]}
    assert manifest['height']<=480
    save(manifest_path,manifest)
    return manifest


def response_format():
    metric = {'type':'object', 'properties':{'score':{'type':'integer','minimum':1,'maximum':100},
              'reason':{'type':'string'}}, 'required':['score','reason'], 'additionalProperties':False}
    schema = {'type':'object', 'properties':{
        'scores':{'type':'object','properties':{m:metric for m in METRICS},
                  'required':METRICS,'additionalProperties':False},
        'summary':{'type':'string'}}, 'required':['scores','summary'],'additionalProperties':False}
    return {'type':'json_schema','json_schema':{'name':'video_review_six_metrics','strict':True,'schema':schema}}


def one(job):
    dest = OUT/'results'/job['case_id']/job['method']; dest.mkdir(parents=True, exist_ok=True)
    result_path = dest/'score.json'
    if result_path.exists():
        old = read(result_path)
        if old.get('video_sha256') != job['sha256']: raise ValueError('Cached score video mismatch')
        return old
    source = Path(job['video']); video = source.read_bytes()
    if hashlib.sha256(video).hexdigest() != job['sha256']: raise ValueError('Frozen video changed')
    prompt = PROMPT + '\n\nUser-provided design intention:\n' + job['query']
    sample = sample_frames(job)
    save(dest/'sampling_manifest.json', sample)
    content = [{'type':'text','text':prompt}, {'type':'text','text':
        f"The following 32 images are chronological observations from ONE finished video, with timestamps in seconds. Video duration: {sample['duration_seconds']:.6f} seconds. Each timestamp directly precedes its frame. Judge only visible evidence; sparse observations do not establish exact events between frames."}]
    for row in sample['frames']:
        content.append({'type':'text','text':f"Frame {row['ordinal']:02d} at {row['time_seconds']:.3f} seconds:"})
        content.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+
            base64.b64encode(Path(row['path']).read_bytes()).decode()}})
    assert sum(c['type']=='image_url' for c in content)==32
    body = {'model':MODEL, 'messages':[{'role':'user', 'content':content}],
        'temperature':0, 'max_tokens':2048, 'chat_template_kwargs':{'enable_thinking':False},
        'response_format':response_format()}
    if (dest/'request_metadata.json').exists() and not (dest/'request_metadata_unstructured.json').exists():
        save(dest/'request_metadata_unstructured.json', read(dest/'request_metadata.json'))
    save(dest/'request_metadata.json', {'model':MODEL, 'endpoint':ENDPOINT, 'prompt':prompt,
        'video_sha256':job['sha256'], 'video_bytes':len(video), 'input_representation':'32 timestamped image_url parts',
        'frame_count':32,'frame_times_seconds':[r['time_seconds'] for r in sample['frames']],
        'frame_width':sample['width'],'frame_height':sample['height'], 'temperature':0, 'max_tokens':2048,
        'chat_template_kwargs':body['chat_template_kwargs'], 'method_identity_in_request':False, 'response_format':body['response_format']})
    payload = json.dumps(body).encode()
    for attempt in range(1,4):
        started = time.time()
        save(dest/'status.json', {'status':'running','attempt':attempt,'started_at':started})
        try:
            request = urllib.request.Request(ENDPOINT, data=payload, headers={'Content-Type':'application/json'})
            with opener().open(request, timeout=240) as response:
                raw = response.read().decode(); status = response.status
            save(dest/f'attempt_frames32_{attempt:02d}.json', {'http_status':status,'elapsed_seconds':time.time()-started,'response':raw})
            response = json.loads(raw)
            if response.get('model') != MODEL: raise ValueError('Unexpected response model')
            choice = response['choices'][0]
            if choice.get('finish_reason') != 'stop': raise ValueError('finish_reason='+str(choice.get('finish_reason')))
            content = choice['message']['content'].strip()
            if content.startswith('```') and content.endswith('```'):
                content = content.split('\n',1)[1].rsplit('```',1)[0].strip()
            data = validate(json.loads(content))
            data.update(case_id=job['case_id'], method=job['method'], model=MODEL,
                        video_sha256=job['sha256'], usage=response.get('usage'),
                        average_score=sum(data['scores'][m]['score'] for m in METRICS)/len(METRICS),
                        finished_at=time.time(), structured_output=True)
            save(result_path,data);save(dest/'status.json',{'status':'complete','attempt':attempt,'finished_at':time.time()})
            print(job['case_id'],job['method'],data['average_score'],flush=True)
            return data
        except Exception as exc:
            error = type(exc).__name__+': '+str(exc)
            if isinstance(exc,urllib.error.HTTPError):
                save(dest/f'attempt_frames32_{attempt:02d}.json',{'http_status':exc.code,'response':exc.read().decode(errors='replace'),'elapsed_seconds':time.time()-started})
            save(dest/'status.json',{'status':'failed','attempt':attempt,'error':error,'finished_at':time.time()})
            if attempt == 3: raise

def summarize(manifest):
    rows=[];failed=[]
    for job in manifest['jobs']:
        dest=OUT/'results'/job['case_id']/job['method']
        if (dest/'score.json').exists(): rows.append(read(dest/'score.json'))
        elif (dest/'status.json').exists() and read(dest/'status.json')['status']=='failed':
            failed.append({'case_id':job['case_id'],'method':job['method'],**read(dest/'status.json')})
    averages=[]
    for method in manifest['methods']:
        group=[r for r in rows if r['method']==method['id']]
        if not group: continue
        averages.append({'method':method['id'],'label':method['label'],'count':len(group),
            **{m:sum(r['scores'][m]['score'] for r in group)/len(group) for m in METRICS},
            'mean':sum(r['average_score'] for r in group)/len(group)})
    summary={'model':MODEL,'completed':len(rows),'expected':len(manifest['jobs']),'failed':failed,'by_method':averages,'results':rows}
    save(OUT/'scores.json',summary)
    for filename,columns,records in [
        ('method_averages.csv',['method','label','count',*METRICS,'mean'],averages),
        ('scores.csv',['case_id','method',*METRICS,'mean'],[
            {'case_id':r['case_id'],'method':r['method'],**{m:r['scores'][m]['score'] for m in METRICS},'mean':r['average_score']} for r in rows])]:
        with (OUT/filename).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(records)
    return summary

def main():
    if EVAL_REQUIRE_HOST and socket.gethostname() != EVAL_REQUIRE_HOST:
        raise RuntimeError('Run on verified worker only')
    parser=argparse.ArgumentParser();parser.add_argument('--one',nargs=2);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=freeze()
    if manifest['prompt_sha256']!=hashlib.sha256(PROMPT.encode()).hexdigest(): raise ValueError('Frozen prompt mismatch')
    jobs=manifest['jobs']
    if args.one: jobs=[j for j in jobs if [j['case_id'],j['method']]==args.one]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(one,j):(j['case_id'],j['method']) for j in jobs}
        for future in as_completed(futures):
            try: future.result()
            except Exception as exc: print('FAILED',futures[future],type(exc).__name__,str(exc),flush=True)
            summarize(manifest)
    summary=summarize(manifest)
    print('COMPLETED',summary['completed'],'/',summary['expected'],flush=True)
    if summary['completed']!=summary['expected'] and not args.one: raise SystemExit(1)

if __name__=='__main__': main()

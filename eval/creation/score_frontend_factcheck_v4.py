"""Two-reviewer fact-first comparison on the same frozen 79 videos and 32 frames."""
from prp_config import CAPTION_BASE_URL, GEMINI_BASE_URL, api_key
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import csv
import hashlib
import json
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path
import score_frontend_qwen_five_100 as prior

TRAIN=prior.TRAIN
ROOT=TRAIN/'asset_library/outputs/frontend_factcheck_qwen_gemini_v4_20261106'
PREVIOUS=prior.OUT
METRICS=prior.METRICS
REVIEWERS={'qwen27b':{'model':'qwen38-27b-xp','endpoint':CAPTION_BASE_URL.rstrip('/') + '/chat/completions'},
           'gemini31pro':{'model':'gemini-3.1-pro-preview','endpoint':GEMINI_BASE_URL.rstrip('/') + '/models/gemini-3.1-pro-preview:generateContent'}}
MAX_OUTPUT=8192
save,read=prior.save,prior.read
BASE_PROMPT=prior.PROMPT.split('\nOUTPUT\n')[0]
FACT_PROMPT='''
FACT-FIRST OUTPUT CONTRACT
Complete the facts object BEFORE assigning any score. Observe the frames first, then base each score on the corresponding facts. Return the ordered top-level fields facts, scores, summary. Method/model identity is not supplied.

Frame references are one-based integers 1-32 matching the labels immediately preceding the images. Scene descriptions must report observed content rather than copy the query. Assign globally unique IDs: S1... scenes, E1... elements, L1... layouts, T1... transitions, R1... realism checks.
1. scenes: reconstruct every observed scene in chronological order, with first_frame, last_frame, description and supporting evidence_frames. These bounds describe observed frames, not the exact unobserved cut time.
2. elements: make a separate row for EVERY required subject/action, decoration, title, graphic logo and brand wordmark. State the requirement, expected/observed scene IDs, literal observed text or visual content, status, readability, visible_frames, and uncertainty. Status is verified, partial, contradicted, not_observed or uncertain. Only mark verified when frames directly support the exact requirement. Use an empty visible_frames list when no supporting frame exists; do not turn an unverified requirement into invented visual content. List the frames where the element is actually observed. The caller derives first/last observed times and their difference from these frame IDs. An observed span is not proof of continuous visibility between samples.
3. layouts: for every observed scene describe actual subject, text/logo and decoration position/scale/spacing, plus any observed issue and supporting evidence_frames. Do not substitute general praise for these relationships.
4. transitions: for each scene hand-off identify from_scene_id, to_scene_id, the last before_frame and first after_frame bracketing the change, observed_type, continuity_observation, element_handoff, issue and uncertainty. Say unknown when these frames cannot establish the transition type or its smoothness. Do not equate missing observations with a clean transition. Do not invent a between-frame fade or action match.
5. realism: inspect anatomy_geometry, physical_interaction, lighting_material, temporal_consistency and fake_appearance, with at least one row for each category. Each row states finding (observed_defect, no_observed_defect, uncertain or not_applicable), concrete observation, evidence_frames and uncertainty. Beautiful texture is not evidence that physical interactions or motion are correct. A lighting/material observation cannot replace the anatomy/contact/temporal checks. Do not label all checks passed merely because you noticed no artifact; distinguish uncertainty and lack of applicable visible subjects.

Then assign the five 1-100 integer scores using the unchanged dimension criteria and bands above. Each score includes evidence_ids referencing existing fact IDs and a Chinese reason explaining the strengths, defects/uncertainties, score band and basis for any deductions. Timing references scenes/elements; layout references layouts; transition references transitions (or observed scenes if no hand-off exists); query_relevance references the requirement/scene observations; visual_realism references realism checks. Scores and reasons must agree with the table. Do not claim a title held for more than three seconds when its cited observed span is shorter, or give opposite timing judgments to comparable holds without explaining the difference. Do not infer that a required item exists just because the query mentions it. Do not invent a defect or enforce a method ranking.
All fact observations, issue/uncertainty descriptions, score reasons and summary should be in Chinese; IDs, field names and enum values follow the JSON schema. Return ONLY the requested JSON object. No chain-of-thought is requested; provide observed facts and concise score justifications.
'''
PROMPT=BASE_PROMPT+FACT_PROMPT

def obj(properties):
    return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}
def arr(items):return {'type':'array','items':items}
def enum(*values):return {'type':'string','enum':list(values)}
STR={'type':'string'}
FRAME={'type':'integer','minimum':1,'maximum':32}
FRAMES=arr(FRAME)
SCHEMA=obj({'facts':obj({
 'scenes':arr(obj({'id':STR,'first_frame':FRAME,'last_frame':FRAME,'description':STR,'evidence_frames':FRAMES})),
 'elements':arr(obj({'id':STR,'kind':enum('subject','decoration','title','graphic_logo','brand_wordmark'),
     'requirement':STR,'expected_scene_id':STR,'observed_scene_id':STR,'observed_content':STR,
     'status':enum('verified','partial','contradicted','not_observed','uncertain'),
     'readability':enum('clear','partial','unreadable','not_applicable','uncertain'),
     'visible_frames':FRAMES,'uncertainty':STR})),
 'layouts':arr(obj({'id':STR,'scene_id':STR,'observation':STR,'issue':STR,'evidence_frames':FRAMES})),
 'transitions':arr(obj({'id':STR,'from_scene_id':STR,'to_scene_id':STR,'before_frame':FRAME,'after_frame':FRAME,
     'observed_type':STR,'continuity_observation':STR,'element_handoff':STR,'issue':STR,'uncertainty':STR})),
 'realism':arr(obj({'id':STR,'check_type':enum('anatomy_geometry','physical_interaction','lighting_material','temporal_consistency','fake_appearance'),
     'finding':enum('observed_defect','no_observed_defect','uncertain','not_applicable'),
     'observation':STR,'evidence_frames':FRAMES,'uncertainty':STR}))}),
 'scores':obj({key:obj({'score':{'type':'integer','minimum':1,'maximum':100},'evidence_ids':arr(STR),'reason':STR}) for key in METRICS}),
 'summary':STR})

SCHEMA['properties']['facts']['properties']['realism'].update(minItems=5,maxItems=5)

def native_schema(value):
    if isinstance(value,list):return [native_schema(v) for v in value]
    if not isinstance(value,dict):return value
    return {k:(v.upper() if k=='type' else native_schema(v)) for k,v in value.items() if k!='additionalProperties'}

def freeze(out,reviewer):
    path=out/'input_manifest.json'
    if path.exists():return read(path)
    old=read(PREVIOUS/'input_manifest.json')
    m={**old,'model':REVIEWERS[reviewer]['model'],'endpoint':REVIEWERS[reviewer]['endpoint'],
       'reviewer':reviewer,'frozen_at':time.time(),'hostname':socket.gethostname(),
       'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),'output_schema_sha256':hashlib.sha256(json.dumps(SCHEMA,sort_keys=True).encode()).hexdigest(),
       'parent_input_manifest':str(PREVIOUS/'input_manifest.json'),
       'rule_source':'Same five detailed 1-100 criteria; observed fact table emitted before evidence-linked scores; user-approved 8192 output tokens.',
       'max_output_tokens':MAX_OUTPUT,'thinking':'disabled' if reviewer=='qwen27b' else 'provider default; not overridden'}
    save(path,m);(out/'scoring_prompt.txt').write_text(PROMPT);save(out/'output_schema.json',SCHEMA)
    return m

def validate(data,sample):
    prior.validate(data)
    facts=data['facts'];groups=['scenes','elements','layouts','transitions','realism']
    if set(facts)!=set(groups):raise ValueError('Wrong fact groups')
    ids={};by_group={}
    def frames_check(values):
        if any(type(v)is not int or not 1<=v<=32 for v in values):raise ValueError('Invalid frame reference')
    for group in groups:
        by_group[group]=set()
        for row in facts[group]:
            ident=row['id']
            if not ident or ident in ids:raise ValueError('Duplicate/empty fact ID')
            ids[ident]=row;by_group[group].add(ident)
            frames_check(row.get('evidence_frames',row.get('visible_frames',[])))
    if not facts['scenes'] or not facts['elements'] or not facts['layouts']:raise ValueError('Incomplete fact table')
    for row in facts['scenes']:
        frames_check([row['first_frame'],row['last_frame']])
        if row['first_frame']>row['last_frame']:raise ValueError('Reversed scene bounds')
    for row in facts['transitions']:
        frames_check([row['before_frame'],row['after_frame']])
        if row['before_frame']>=row['after_frame']:raise ValueError('Reversed transition bracket')
    if {r['check_type'] for r in facts['realism']}!={'anatomy_geometry','physical_interaction','lighting_material','temporal_consistency','fake_appearance'}:
        raise ValueError('Missing realism check category')
    allowed={'timing':by_group['scenes']|by_group['elements'],'layout':by_group['layouts'],
       'transition':by_group['transitions'] or by_group['scenes'],
       'query_relevance':by_group['elements']|by_group['scenes'],'visual_realism':by_group['realism']}
    for key in METRICS:
        cited=data['scores'][key]['evidence_ids']
        if not cited or any(ident not in ids for ident in cited):raise ValueError('Unknown score evidence: '+key)
        if not any(ident in allowed[key] for ident in cited):raise ValueError('Missing primary score evidence: '+key)
    ts={r['ordinal']:r['time_seconds'] for r in sample['frames']}
    derived={'element_observed_spans':[],'scene_observed_spans':[],'transition_brackets':[]}
    for row in facts['elements']:
        f=row['visible_frames'];lo=ts[min(f)] if f else None;hi=ts[max(f)] if f else None
        derived['element_observed_spans'].append({'id':row['id'],'observed_content':row['observed_content'],
            'first_observed_seconds':lo,'last_observed_seconds':hi,'observed_span_seconds':hi-lo if f else None,
            'continuous_visibility_between_samples_not_verified':True})
    for row in facts['scenes']:
        derived['scene_observed_spans'].append({'id':row['id'],'first_observed_seconds':ts[row['first_frame']],
            'last_observed_seconds':ts[row['last_frame']],'observed_span_seconds':ts[row['last_frame']]-ts[row['first_frame']]})
    for row in facts['transitions']:
        derived['transition_brackets'].append({'id':row['id'],'before_seconds':ts[row['before_frame']],'after_seconds':ts[row['after_frame']]})
    return derived

def one(job,reviewer,out):
    dest=out/'results'/job['case_id']/job['method'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'score.json').exists():return read(dest/'score.json')
    if hashlib.sha256(Path(job['video']).read_bytes()).hexdigest()!=job['sha256']:raise ValueError('Frozen video changed')
    sample=read(PREVIOUS/'results'/job['case_id']/job['method']/'sampling_manifest.json')
    if len(sample['frames'])!=32:raise ValueError('Need exactly 32 cached frames')
    prompt=PROMPT+'\n\nUser-provided design intention:\n'+job['query']
    note=f"The following 32 images are chronological observations from ONE finished video. Actual duration: {sample['duration_seconds']:.6f} seconds. Each label directly precedes its frame; frame indices are 1-32."
    blocks=[{'text':prompt},{'text':note}]
    for frame in sample['frames']:
        p=Path(frame['path']);image=p.read_bytes()
        if hashlib.sha256(image).hexdigest()!=frame['sha256']:raise ValueError('Cached frame changed')
        blocks.append({'text':f"Frame {frame['ordinal']:02d} at {frame['time_seconds']:.3f} seconds:"})
        blocks.append({'image':base64.b64encode(image).decode()})
    config=REVIEWERS[reviewer]
    if reviewer=='qwen27b':
        content=[{'type':'text','text':b['text']} if 'text'in b else {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+b['image']}} for b in blocks]
        body={'model':config['model'],'messages':[{'role':'user','content':content}],
          'temperature':0,'max_tokens':MAX_OUTPUT,'chat_template_kwargs':{'enable_thinking':False},
          'response_format':{'type':'json_schema','json_schema':{'name':'fact_first_video_review','strict':True,'schema':SCHEMA}}}
        headers={'Content-Type':'application/json'}
    else:
        parts=[{'text':b['text']} if 'text'in b else {'inlineData':{'mimeType':'image/jpeg','data':b['image']}} for b in blocks]
        body={'contents':[{'role':'user','parts':parts}],
          'generationConfig':{'temperature':0,'maxOutputTokens':MAX_OUTPUT,'responseMimeType':'application/json','responseSchema':native_schema(SCHEMA)}}
        key=api_key()
        headers={'Content-Type':'application/json','Authorization':'Bearer '+key}
    save(dest/'sampling_manifest.json',sample)
    save(dest/'request_metadata.json',{'model':config['model'],'endpoint':config['endpoint'],'prompt':prompt,'input_note':note,
      'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),'video_sha256':job['sha256'],
      'frame_count':32,'frame_times_seconds':[f['time_seconds'] for f in sample['frames']],
      'frame_sha256':[f['sha256'] for f in sample['frames']],'temperature':0,'max_output_tokens':MAX_OUTPUT,
      'method_identity_in_request':False,'thinking':'disabled' if reviewer=='qwen27b' else 'provider default; not overridden'})
    payload=json.dumps(body).encode()
    for attempt in range(1,4):
        started=time.time();save(dest/'status.json',{'status':'running','attempt':attempt,'started_at':started})
        try:
            req=urllib.request.Request(config['endpoint'],data=payload,headers=headers)
            with prior.opener().open(req,timeout=240) as response:raw=response.read().decode();status=response.status
            save(dest/f'attempt_{attempt:02d}.json',{'http_status':status,'elapsed_seconds':time.time()-started,'response':raw})
            response=json.loads(raw)
            if reviewer=='qwen27b':
                actual=response.get('model');choice=response['choices'][0]
                if choice.get('finish_reason')!='stop':raise ValueError('finish_reason='+str(choice.get('finish_reason')))
                text=choice['message']['content'];usage=response.get('usage')
            else:
                actual=response.get('modelVersion');choice=response['candidates'][0]
                if choice.get('finishReason')!='STOP':raise ValueError('finishReason='+str(choice.get('finishReason')))
                text=''.join(p.get('text','') for p in choice['content']['parts'] if not p.get('thought'));usage=response.get('usageMetadata')
            if actual!=config['model']:raise ValueError('Unexpected actual model: '+str(actual))
            text=text.strip()
            if text.startswith('```') and text.endswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
            data=json.loads(text);derived=validate(data,sample)
            data.update(case_id=job['case_id'],method=job['method'],model=config['model'],actual_model=actual,
               video_sha256=job['sha256'],usage=usage,average_score=sum(data['scores'][k]['score'] for k in METRICS)/5,
               finished_at=time.time())
            save(dest/'fact_validation.json',{'structural_checks_passed':True,'facts_not_human_verified':True,**derived})
            save(dest/'score.json',data);save(dest/'status.json',{'status':'complete','attempt':attempt,'finished_at':time.time()})
            print(reviewer,job['case_id'],job['method'],data['average_score'],flush=True);return data
        except Exception as exc:
            if isinstance(exc,urllib.error.HTTPError):save(dest/f'attempt_{attempt:02d}.json',{'http_status':exc.code,'response':exc.read().decode(errors='replace')})
            save(dest/'status.json',{'status':'failed','attempt':attempt,'error':type(exc).__name__+': '+str(exc),'finished_at':time.time()})
            if attempt==3:raise

def summarize(manifest,out):
    rows=[];failed=[]
    for job in manifest['jobs']:
        d=out/'results'/job['case_id']/job['method']
        if (d/'score.json').exists():rows.append(read(d/'score.json'))
        elif (d/'status.json').exists() and read(d/'status.json')['status']=='failed':failed.append({'case_id':job['case_id'],'method':job['method'],**read(d/'status.json')})
    groups=[]
    for method in manifest['methods']:
        group=[r for r in rows if r['method']==method['id']]
        if group:groups.append({'method':method['id'],'label':method['label'],'count':len(group),
            **{k:sum(r['scores'][k]['score'] for r in group)/len(group) for k in METRICS},'mean':sum(r['average_score'] for r in group)/len(group)})
    doc={'model':manifest['model'],'completed':len(rows),'expected':len(manifest['jobs']),'failed':failed,'by_method':groups,'results':rows}
    save(out/'scores.json',doc)
    for name,cols,records in [('method_averages.csv',['method','label','count',*METRICS,'mean'],groups),
       ('scores.csv',['case_id','method',*METRICS,'mean'],[{'case_id':r['case_id'],'method':r['method'],**{k:r['scores'][k]['score'] for k in METRICS},'mean':r['average_score']} for r in rows])]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(records)
    return doc

def main():
    if EVAL_REQUIRE_HOST and socket.gethostname() != EVAL_REQUIRE_HOST:raise RuntimeError('Worker only')
    parser=argparse.ArgumentParser();parser.add_argument('--reviewer',choices=REVIEWERS,required=True);parser.add_argument('--one',nargs=2);args=parser.parse_args()
    out=ROOT/args.reviewer;out.mkdir(parents=True,exist_ok=True);manifest=freeze(out,args.reviewer)
    if manifest['prompt_sha256']!=hashlib.sha256(PROMPT.encode()).hexdigest():raise ValueError('Frozen prompt mismatch')
    jobs=manifest['jobs']
    if args.one:jobs=[j for j in jobs if [j['case_id'],j['method']]==args.one]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(one,j,args.reviewer,out):(j['case_id'],j['method']) for j in jobs}
        for future in as_completed(futures):
            try:future.result()
            except Exception as exc:print('FAILED',args.reviewer,futures[future],type(exc).__name__,str(exc),flush=True)
            summarize(manifest,out)
    d=summarize(manifest,out);print('COMPLETED',args.reviewer,d['completed'],'/',d['expected'],flush=True)
    if not args.one and d['completed']!=d['expected']:raise SystemExit(1)

if __name__=='__main__':main()

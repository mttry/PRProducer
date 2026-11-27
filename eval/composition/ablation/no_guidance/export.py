"""Paired ablation of the current Insert release; no row/target/media changes."""
import copy,hashlib,json,os,shutil,time
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
SOURCE=ROOT/'clip_track_20261029/release_v2_audio_verified'
PLAN_INSTRUCTION='Use the semantic plan to determine the edit and its concrete parameters. Return a JSON object containing only ToolCalls.\nSemantic plan:\n'
GOAL_EXPLANATION='Use this as the intended overall appearance and temporal progression of the complete active sequence. The current state describes what already exists; the per-clip semantic plan specifies the edit to perform in this step.'
GOAL_WITHOUT_PLAN='Use this as the intended overall appearance and temporal progression of the complete active sequence. The current state describes what already exists.'
NO_PLAN_INSTRUCTION='Use the overall sequence target, current state and current source asset to determine the next edit and its concrete parameters. Return a JSON object containing only ToolCalls.'

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False));tmp.replace(path)

def remove_guidance(row):
    result=copy.deepcopy(row)
    users=[m for m in result['messages'] if m['role']=='user']
    if len(users)!=1:raise ValueError('expected one user message')
    old=users[0]['content']
    if old.count(PLAN_INSTRUCTION)!=1 or old.count(GOAL_EXPLANATION)!=1:raise ValueError('unexpected guidance prompt')
    before,encoded_plan=old.split(PLAN_INSTRUCTION)
    plan,consumed=json.JSONDecoder().raw_decode(encoded_plan)
    if not isinstance(plan,list) or not plan or encoded_plan[consumed:].strip():raise ValueError('unexpected plan or suffix')
    users[0]['content']=before.replace(GOAL_EXPLANATION,GOAL_WITHOUT_PLAN)+NO_PLAN_INSTRUCTION+'\n'
    if 'Semantic plan:\n' in users[0]['content']:raise ValueError('guidance section remained')
    return result

def main():
    assert 'worker' in os.uname().nodename,'worker only'
    source=SOURCE/'train.ms_swift.jsonl';parent=json.loads((SOURCE/'version_metadata.json').read_text())
    out=HERE/'release';out.mkdir(exist_ok=True)
    sha_in=hashlib.sha256();sha_out=hashlib.sha256();target_in=hashlib.sha256();target_out=hashlib.sha256();cases=set();rows=0;examples=[]
    held=json.loads((ROOT/'qwen35_runtime/validation60_holdout_case_ids.json').read_text());excluded=set(held['caseIds'])
    with source.open('rb') as src,(out/'train.ms_swift.partial.jsonl').open('wb') as dest:
        for raw in src:
            sha_in.update(raw);row=json.loads(raw);new=remove_guidance(row)
            for old_message,new_message in zip(row['messages'],new['messages']):
                if old_message['role']!='user':assert old_message==new_message
                else:
                    # All state, source, captions and overall-goal bytes precede
                    # this explanatory sentence and must remain byte-identical.
                    old_prefix=old_message['content'].split(GOAL_EXPLANATION)[0]
                    assert new_message['content'].startswith(old_prefix)
            for key in row:
                if key!='messages':assert row[key]==new[key]
            targets=[m['content'] for m in row['messages'] if m['role']=='assistant']
            new_targets=[m['content'] for m in new['messages'] if m['role']=='assistant']
            for a,b in zip(targets,new_targets):
                target_in.update((a+'\n').encode());target_out.update((b+'\n').encode())
            assert str(row['metadata']['case_id']) not in excluded
            cases.add(str(row['metadata']['case_id']))
            flags=new['metadata'].get('sourceCaptionVariant',{})
            flags['variant']='source-caption-overall-only';flags['stepSemanticPlanPresent']=False
            new['metadata']['sourceCaptionVariant']=flags
            data=(json.dumps(new,ensure_ascii=False,separators=(',',':'))+'\n').encode();dest.write(data);sha_out.update(data);rows+=1
            if len(examples)<3:examples.append({'case_id':row['metadata']['case_id'],'step_index':row['metadata']['step_index'],'before_user':row['messages'][1]['content'],'after_user':new['messages'][1]['content'],'target':targets})
            if rows%10000==0:print(json.dumps({'rows':rows,'time':time.time()}),flush=True)
    assert sha_in.hexdigest()==parent['sha256'] and rows==parent['rows']==437169
    assert target_in.hexdigest()==target_out.hexdigest() and len(cases)==parent['cases']
    (out/'train.ms_swift.partial.jsonl').replace(out/'train.ms_swift.jsonl')
    metadata=copy.deepcopy(parent);metadata.update(datasetProfile='qwen35-source-caption-overall-only-20261019',stepSemanticPlanPresent=False,parentDataset=str(SOURCE),parentDatasetSha256=sha_in.hexdigest(),sha256=sha_out.hexdigest(),bytes=(out/'train.ms_swift.jsonl').stat().st_size)
    save(out/'version_metadata.json',metadata)
    for name in ['qwen35_compact_v2_tokenizer_manifest.json','missing_media_manifest.json','text_font_style_table.json','text_style_catalog.json']:
        shutil.copyfile(SOURCE/name,out/name)
    shutil.copyfile(SOURCE/'train.media-cache.jsonl',out/'train.media-cache.jsonl')
    report={'ok':True,'totalHardFailures':0,'rows':rows,'cases':len(cases),'source_sha256':sha_in.hexdigest(),'output_sha256':sha_out.hexdigest(),'assistant_targets_sha256':target_out.hexdigest(),'checks':['full_1_to_1_same_order','all_non_user_messages_identical','all_media_identical','all_state_and_source_and_caption_and_overall_goal_prefix_bytes_identical','all_case_step_local_ids_identical','only_per_clip_plan_and_prompt_references_removed','no_heldout_cases','no_filtering_or_resampling'],'metadataChanges':['sourceCaptionVariant.variant','sourceCaptionVariant.stepSemanticPlanPresent']}
    save(out/'check_ms_swift_training_data.json',report);save(out/'paired_audit.json',report);save(out/'examples.json',examples)
    save(out/'VALIDATION60_ISOLATED_READY',{'schema':'validation60-isolated-training-v1','holdoutSha256':held['evaluationDatasetSha256'],'holdoutCaseCount':60,'datasetSha256':metadata['sha256'],'rows':rows,'cases':len(cases),'overlapCaseCount':0})
    save(out/'EXPORT_READY',report);print(json.dumps(report),flush=True)

if __name__=='__main__':main()

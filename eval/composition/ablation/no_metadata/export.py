"""Paired no-state-JSON ablation of the original guidance Insert release."""
import copy
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'clip_track_20261029/release_v2_audio_verified'
MARKER = '\n\nproject_state_json:\n'
RETURN = '\n\nReturn the exact JSON tool calls for this step.'
REFERENCE = '- project_state_json below lists the clips already in the active sequence. '
CLAUSE = 'the current sequence state JSON, '

def remove_state(row):
    result = copy.deepcopy(row)
    users = [m for m in result['messages'] if m['role'] == 'user']
    if len(users) != 1:
        raise ValueError('expected one user message')
    text = users[0]['content']
    if text.count(MARKER) != 1 or text.count(REFERENCE) != 1 or text.count(CLAUSE) != 1:
        raise ValueError('unexpected state prompt')
    before, encoded = text.split(MARKER)
    state, end = json.JSONDecoder().raw_decode(encoded)
    if not isinstance(state, dict) or not encoded[end:].lstrip('\n').startswith(RETURN.lstrip('\n')):
        raise ValueError('unexpected state JSON or suffix')
    if 'project_state_json:\n' in encoded[end:]:
        raise ValueError('duplicate state')
    users[0]['content'] = before.replace(CLAUSE, '').replace(REFERENCE, '- ') + encoded[end:]
    return result

def save(path, value):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    tmp.replace(path)

def main():
    assert 'worker' in os.uname().nodename
    out = HERE / 'release'
    out.mkdir(exist_ok=True)
    assert not (out / 'EXPORT_READY').exists(), 'refusing to overwrite ready release'
    parent = json.loads((SOURCE / 'version_metadata.json').read_text())
    held = json.loads((HERE.parent / 'qwen35_runtime/validation60_holdout_case_ids.json').read_text())
    excluded = set(held['caseIds'])
    source_hash = hashlib.sha256(); output_hash = hashlib.sha256(); target_hash = hashlib.sha256()
    cases = set(); rows = 0; examples = []
    with (SOURCE / 'train.ms_swift.jsonl').open('rb') as src, (out / 'train.ms_swift.partial.jsonl').open('wb') as dest:
        for raw in src:
            source_hash.update(raw)
            old = json.loads(raw); new = remove_state(old)
            assert {k:v for k,v in old.items() if k != 'messages'} == {k:v for k,v in new.items() if k != 'messages'}
            for a,b in zip(old['messages'],new['messages']):
                if a['role'] != 'user':
                    assert a == b
                    if a['role'] == 'assistant': target_hash.update((a['content']+'\n').encode())
                else:
                    prefix, encoded = a['content'].split(MARKER)
                    _, end = json.JSONDecoder().raw_decode(encoded)
                    suffix = encoded[end:]
                    assert b['content'] == prefix.replace(CLAUSE,'').replace(REFERENCE,'- ') + suffix
                    assert a['content'].split('Semantic plan:\n',1)[1] == b['content'].split('Semantic plan:\n',1)[1]
                    assert b['content'].count(MARKER) == 0
            case = str(old['metadata']['case_id']); assert case not in excluded
            cases.add(case)
            data = (json.dumps(new,ensure_ascii=False,separators=(',',':'))+'\n').encode()
            dest.write(data); output_hash.update(data); rows += 1
            if len(examples) < 3:
                examples.append({'before_user':old['messages'][1]['content'],'after_user':new['messages'][1]['content'],'target':[m for m in new['messages'] if m['role']=='assistant']})
            if rows % 10000 == 0: print(json.dumps({'rows':rows,'time':time.time()}),flush=True)
    assert source_hash.hexdigest() == parent['sha256'] == '142e4c71aaeb9ffe1ba4eda31c03234384c8140c3bd0f8a34d858e619e0f3939'
    assert rows == parent['rows'] == 437169 and len(cases) == parent['cases']
    (out / 'train.ms_swift.partial.jsonl').replace(out / 'train.ms_swift.jsonl')
    version = copy.deepcopy(parent)
    version.update(datasetProfile='qwen35-guidance-video-no-state-json-20261109',stateJsonPresent=False,parentDataset=str(SOURCE),parentDatasetSha256=source_hash.hexdigest(),sha256=output_hash.hexdigest(),bytes=(out/'train.ms_swift.jsonl').stat().st_size)
    save(out/'version_metadata.json',version)
    for name in ['qwen35_compact_v2_tokenizer_manifest.json','missing_media_manifest.json','text_font_style_table.json','text_style_catalog.json','train.media-cache.jsonl']:
        shutil.copyfile(SOURCE/name,out/name)
    report={'ok':True,'totalHardFailures':0,'rows':rows,'cases':len(cases),'source_sha256':source_hash.hexdigest(),'output_sha256':output_hash.hexdigest(),'assistant_targets_sha256':target_hash.hexdigest(),'checks':['full paired same order audit','all non-user messages and all non-message fields identical','guidance and overall target preserved byte-for-byte','source asset JSON and captions preserved','all media and local ID maps identical','only project_state_json and its two direct prompt references removed','no heldout cases','no filtering or resampling']}
    save(out/'paired_audit.json',report); save(out/'check_ms_swift_training_data.json',report); save(out/'examples.json',examples)
    save(out/'VALIDATION60_ISOLATED_READY',{'schema':'validation60-isolated-training-v1','holdoutSha256':held['evaluationDatasetSha256'],'holdoutCaseCount':60,'datasetSha256':version['sha256'],'rows':rows,'cases':len(cases),'overlapCaseCount':0})
    save(out/'EXPORT_READY',report);print(json.dumps(report),flush=True)

if __name__ == '__main__': main()

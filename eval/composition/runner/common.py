from prp_config import alias_path
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(os.environ.get('PRPRODUCER_EVAL_ROOT', Path(__file__).resolve().parents[2]))
OUT=Path(__file__).resolve().parent
RUN='run_v3'
sys.path[:0]=[str(ROOT),str(ROOT/'qwen35_runtime')]
from compact_v2_codec import decode_local_ids, encode_local_ids
from qwen35_runtime.clip_track_state import unpack_state

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));temp.replace(path)

def block(text,name):
    return json.JSONDecoder().raw_decode(text.split(name+':\n',1)[1].lstrip())[0]

def replace_block(text,name,value):
    marker=name+':\n';start=text.index(marker)+len(marker)
    while text[start].isspace(): start+=1
    _,end=json.JSONDecoder().raw_decode(text,start)
    return text[:start]+json.dumps(value,ensure_ascii=False,separators=(',',':'))+text[end:]

def decode(row,value):
    return json.loads(decode_local_ids(json.dumps(value,ensure_ascii=False),row['metadata']['localIdMap']))

def user(row): return next(m['content'] for m in row['messages'] if m['role']=='user')
def source(row): return decode(row,block(user(row),'source_asset_json'))
def state(row):
    s=decode(row,block(user(row),'project_state_json'))
    return unpack_state(s) if 'sequence' in s else s
def target(row):
    return decode(row,json.loads(next(m['content'] for m in row['messages'] if m['role']=='assistant').split('</think>')[-1])['ToolCalls'])
def media(row):
    vids=list(row.get('videos') or [])
    if 'Current state video:' in user(row) and vids: vids.pop(0)
    return [(alias_path(p),k)
            for k,paths in [('image',row.get('images',[])),('video',vids),('audio',row.get('audios',[]))] for p in paths]
def rows(g):
    with Path(g['rows_path']).open() as f:return [json.loads(l) for l in f]
def selection(): return json.loads((OUT/'manifest.json').read_text())['sequences']

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

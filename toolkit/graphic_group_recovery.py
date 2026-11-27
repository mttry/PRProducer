"""Recover omitted Graphic Group authoring using the original case archive."""
from prp_config import CREATIVEPR_ROOT
import copy
import json
import re
import sys
from pathlib import Path
from collections import Counter
from functools import lru_cache
from decimal import Decimal
from atomic_tool_call_converter import convert_tool_call_to_atomic_v1
from export_ms_swift_qwen_omni_dataset import compact_model_payload, compact_numeric_precision


def native_numbers(value):
    if isinstance(value,Decimal):return float(value)
    if isinstance(value,dict):return {k:native_numbers(v) for k,v in value.items()}
    if isinstance(value,list):return [native_numbers(v) for v in value]
    return value


@lru_cache(maxsize=2)
def forward_step_records(path):
    """Stream large manifests; retain only authoring needed for recovery."""
    try:
        import ijson
    except ImportError:
        vendor=Path(__file__).with_name('geometry_export_dependencies')
        if str(vendor) not in sys.path:sys.path.insert(0,str(vendor))
        import ijson
    records={}
    with Path(path).open('rb') as stream:
        for step in ijson.items(stream,'steps.item'):
            index=step['index']
            if index in records:raise ValueError('duplicate forward-step index')
            records[index]=native_numbers({k:step[k] for k in
                ('index','sequenceAlias','sequenceName','gtToolCalls')})
    return records


def target(row):
    value=next(m['content'] for m in row['messages'] if m['role']=='assistant')
    return json.loads(value.split('</think>')[-1])


@lru_cache(maxsize=8)
def case_export_records(case_id):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',case_id):
        raise ValueError('invalid case ID')
    base=CREATIVEPR_ROOT/(case_id+'_training_dataset/pipeline/reverse')
    candidates=list(base.glob('*.training_clean.forward_steps.json'))
    if len(candidates)!=1:
        raise ValueError('unique original forward-step manifest unavailable')
    forward=forward_step_records(str(candidates[0]))
    steps={s['index']:{'sequenceAlias':s['sequenceAlias'],'sequenceName':s['sequenceName'],
           'clipAlias':next((c.get('args',{}).get('clipAlias') for c in s.get('gtToolCalls',[])
               if c.get('tool') in ('create_graphic_clip','create_clip_from_project_item','insert_graphic_clip')),None)}
           for s in forward.values()}
    return base,steps,None


@lru_cache(maxsize=8)
def original_project(path):
    return json.loads(Path(path).read_text())


def recover_missing_graphic_group(row):
    """Recover omitted instance authoring from its actual project and step.

    No case/step whitelist and no hand-authored keyframes. Existing group
    calls are never replaced. Archived input rows remain untouched.
    """
    md = row.get('metadata', {})
    envelope=target(row)
    if not any(c['tool']=='insert_graphic_clip' for c in envelope['ToolCalls']):
        return row,None
    if any(c['tool']=='set_graphic_group_transform' for c in envelope['ToolCalls']):
        return row, None
    reader = Path(__file__).resolve().parents[1] / 'data_pipeline/prproj_reader'
    if str(reader) not in sys.path:
        sys.path.insert(0, str(reader))
    from json_to_tool_calls import build_project_item_graphic_spec
    base, steps, _ = case_export_records(str(md['case_id']))
    manifest=next(base.glob('*.training_clean.forward_steps.json'))
    source=base/(manifest.name.removesuffix('.training_clean.forward_steps.json')+'.json')
    raw = original_project(str(source))
    step=steps[md['step_index']]
    if step['sequenceName']!=md['sequence_name']:
        raise ValueError('graphic recovery sequence does not match the training row')
    clip_id = step['clipAlias'].removeprefix('clip:')
    clip = next(c for s in raw['project']['sequences']
                if s['project_item']['node_id']==step['sequenceAlias'].removeprefix('sequence:')
                for t in s.get('video_tracks', [])
                for c in t.get('clips', []) if c.get('node_id') == clip_id)
    if not any(c.get('match_name')=='AE.ADBE Graphic Group' for c in clip.get('components',[])):
        return row,None
    spec = build_project_item_graphic_spec(clip['project_item'], Counter(), clip, curve_encoding='raw')
    calls = convert_tool_call_to_atomic_v1({'tool':'create_graphic_clip',
        'args':{'clipAlias':step['clipAlias'], 'graphicSpec':spec}})
    group = copy.deepcopy(next(c for c in calls if c['tool']=='set_graphic_group_transform'))
    for binding in ('clipAlias', 'componentAlias'):
        group['args'].pop(binding, None)
    group.pop('step', None)
    group = compact_numeric_precision(compact_model_payload(group, omit_clip_duration=True))
    repaired = copy.deepcopy(row)
    assistant = next(m for m in repaired['messages'] if m['role']=='assistant')
    insert = next((i for i,c in enumerate(envelope['ToolCalls'])
                   if c['tool'] in ('add_graphic_text_layer','add_graphic_shape_layer')),None)
    if insert is None:
        raise ValueError('graphic Group recovery has no text/shape layer destination')
    envelope['ToolCalls'].insert(insert, group)
    prefix = assistant['content'].rsplit('</think>', 1)[0] + '</think>\n' if '</think>' in assistant['content'] else ''
    assistant['content'] = prefix + json.dumps(envelope, ensure_ascii=False)
    if 'solution' in repaired:
        repaired['solution']=assistant['content']
    # The old reasoning is retained as historical evidence, not regenerated.
    return repaired, {'source':str(source), 'clipId':clip_id,
        'groupCall':group, 'repairedLegacyTools':envelope,
        'notice':'新版从原项目补回遗漏的 Graphic Group，再经正式 converter 合入文字层和更新后 state。旧版仍展示原训练标签；历史 CoT 未重写，视频仍为历史 GT，不是修复后重新渲染。'}


def recover_text_layout_metadata(row):
    """Restore only missing text layout fields from the archived authoring spec."""
    from recover_shared_prproj_text import recover_shared_text
    row,shared_fix=recover_shared_text(row)
    envelope=target(row)
    layers=[c for c in envelope['ToolCalls'] if c['tool']=='add_graphic_text_layer']
    layers=[c for c in layers if isinstance(c['args']['textDocument'].get('text'),str)
            and c['args']['textDocument']['text'].strip()]
    needed=any((c['args']['textDocument'].get('textMode')=='box_text' and not c['args']['textDocument'].get('bounds'))
               or (('\n' in c['args']['textDocument'].get('text','') or '\r' in c['args']['textDocument'].get('text',''))
                   and c['args']['textDocument'].get('leading') is None) for c in layers)
    if not needed:return row,shared_fix
    md=row['metadata'];base,_,_=case_export_records(str(md['case_id']))
    path=next(base.glob('*.training_clean.forward_steps.json'))
    forward=forward_step_records(str(path))
    step=forward[md['step_index']]
    if step['sequenceName']!=md['sequence_name']:raise ValueError('text metadata recovery sequence mismatch')
    spec=next(c['args']['graphicSpec'] for c in step['gtToolCalls']
              if c['tool']=='create_graphic_clip' and c['args'].get('graphicSpec'))
    authoring=[s for s in spec.get('textLayers',[]) if
               str(s.get('text') or s.get('sourceText',{}).get('text') or '').strip()]
    if len(authoring)!=len(layers):raise ValueError('ambiguous text-layer correspondence during layout recovery')
    changes=[]
    for index,(call,source) in enumerate(zip(layers,authoring)):
        doc=call['args']['textDocument'];raw=source.get('sourceText',{})
        expected=source.get('text') or raw.get('text')
        if doc['text'].replace('\r','\n')!=str(expected).replace('\r','\n'):
            raise ValueError('text content mismatch during layout metadata recovery')
        fields={}
        if doc.get('textMode')=='box_text' and not doc.get('bounds'):
            bounds=source.get('bounds') or raw.get('bounds')
            if not bounds:raise ValueError('original paragraph-frame bounds unavailable')
            fields['bounds']=copy.deepcopy(bounds)
        if doc.get('leading') is None:
            leading=source.get('leading',raw.get('leading'))
            if isinstance(leading,(int,float)) and leading>0:fields['leading']=leading
        doc.update(fields)
        if fields:changes.append({'layerIndex':index,'fields':fields})
    if not changes:return row,shared_fix
    result=copy.deepcopy(row)
    assistant=next(m for m in result['messages'] if m['role']=='assistant')
    prefix=assistant['content'].rsplit('</think>',1)[0]+'</think>\n' if '</think>' in assistant['content'] else ''
    assistant['content']=prefix+json.dumps(envelope,ensure_ascii=False)
    if 'solution' in result:result['solution']=assistant['content']
    return result,{'source':str(path),'changes':changes,'sharedTextRecovery':shared_fix}

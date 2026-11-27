"""Restore missing Source Text from the original, unambiguously matched clip."""
from prp_config import CREATIVEPR_ROOT, CREATIVEPR_SOURCE_ROOT
import copy
import json
from functools import lru_cache
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data_pipeline/prproj_reader'))
from prproj_to_json import PrprojParser, read_project_xml
from json_to_tool_calls import build_text_layer_spec
from atomic_tool_call_converter import build_text_document_from_text_layer
from export_ms_swift_qwen_omni_dataset import compact_model_payload,compact_gt_tool_call_payload,compact_numeric_precision


@lru_cache(maxsize=2)
def project_sources(case):
    reverse=CREATIVEPR_ROOT/(case+'_training_dataset/pipeline/reverse')
    manifests=list(reverse.glob('*.training_clean.forward_steps.json'))
    if len(manifests)!=1:raise ValueError('original state identity ambiguous')
    state=reverse/(manifests[0].name.removesuffix('.training_clean.forward_steps.json')+'.json')
    projects=[p for p in (CREATIVEPR_SOURCE_ROOT/case).rglob('*.prproj')
              if not p.name.startswith('._')]
    exact=[p for p in projects if p.stem==state.stem]
    if len(exact)==1:projects=exact
    if len(projects)!=1:raise ValueError('original prproj missing or ambiguous')
    return json.loads(state.read_text()),PrprojParser(projects[0],read_project_xml(projects[0]))


def recover_shared_text(row):
    assistant=next(m['content'] for m in row['messages'] if m['role']=='assistant')
    envelope=json.loads(assistant.split('</think>')[-1]);calls=envelope['ToolCalls']
    layers=[c for c in calls if c['tool']=='add_graphic_text_layer']
    empty=[i for i,c in enumerate(layers) if not str(c['args']['textDocument'].get('text') or '').strip()]
    if not empty:return row,None
    md=row['metadata'];creates=[c['args'] for c in calls if c['tool'] in ('insert_graphic_clip','create_graphic_clip')]
    if len(creates)!=1:return row,None
    try:state,parser=project_sources(str(md['case_id']))
    except (ValueError,OSError):return row,None
    seqs=[s for s in state['project']['sequences'] if s['name']==md['sequence_name']]
    if len(seqs)!=1:return row,None
    seq=seqs[0];create=creates[0];ti=create.get('trackIndex',0)
    tracks=[t for t in seq['video_tracks'] if t['index']==ti]
    if len(tracks)!=1:return row,None
    clips=[c for c in tracks[0]['clips'] if abs(c['start']['seconds']-create['startTimeSeconds'])<.00015
           and ('durationSeconds' not in create or abs(c['duration']['seconds']-create['durationSeconds'])<.001)]
    if len(clips)!=1:return row,None
    clip=clips[0];xmlseq=parser.resolve_uid(seq['sequence_id'])
    if xmlseq is None:return row,None
    def ref(e):
        if e is None:return None
        return parser.resolve_id(e.get('ObjectRef')) if e.get('ObjectRef') else parser.resolve_uid(e.get('ObjectURef'))
    groups=[ref(g.find('Second')) for g in xmlseq.findall('./TrackGroups/TrackGroup')]
    group=next(g for g in groups if g is not None and g.tag=='VideoTrackGroup')
    tref=next(t for t in group.findall('./TrackGroup/Tracks/Track') if int(t.get('Index'))==ti)
    track=ref(tref)
    cref=next(t for t in track.findall('./ClipTrack/ClipItems/TrackItems/TrackItem') if int(t.get('Index'))==clip['index'])
    xmlclip=ref(cref)
    # Verify the original XML timeline, not only the archive's clip index.
    for key in ('Start','End'):
        if abs(int(xmlclip.findtext('./ClipTrackItem/TrackItem/'+key))/254016000000-clip[key.lower()]['seconds'])>.00015:
            return row,None
    chain=ref(xmlclip.find('./ClipTrackItem/ComponentOwner/Components'))
    components=[ref(e) for e in chain.findall('./ComponentChain/Components/Component')]
    texts=[e for e in components if e is not None and e.findtext('MatchName')=='AE.ADBE Text']
    if len(texts)!=len(layers):return row,None
    changes=[]
    for i in empty:
        params=[ref(e) for e in texts[i].findall('./Component/Params/Param')]
        param=next((e for e in params if e is not None and e.tag=='ArbVideoComponentParam' and e.findtext('Name') in ('Source Text','源文本')),None)
        if param is None:continue
        value=param.find('StartKeyframeValue')
        if value is None or (value.text or '').strip():continue
        decoded=parser.get_property_value(param,component_match_name='AE.ADBE Text')
        if not isinstance(decoded,dict) or not str(decoded.get('text') or '').strip():continue
        component={'properties':[{'display_name':'Source Text','value':decoded}]}
        doc=compact_numeric_precision(compact_model_payload(compact_gt_tool_call_payload(
            build_text_document_from_text_layer(build_text_layer_spec(component,{}))),omit_clip_duration=True))
        layers[i]['args']['textDocument']=doc
        changes.append({'layerIndex':i,'binaryHash':value.get('BinaryHash'),'textDocument':doc})
    if not changes:return row,None
    result=copy.deepcopy(row)
    prefix=assistant.rsplit('</think>',1)[0]+'</think>\n' if '</think>' in assistant else ''
    content=prefix+json.dumps(envelope,ensure_ascii=False)
    next(m for m in result['messages'] if m['role']=='assistant')['content']=content
    if 'solution' in result:result['solution']=content
    return result,{'project':str(parser.input_path),'clipNodeId':clip['node_id'],'changes':changes}

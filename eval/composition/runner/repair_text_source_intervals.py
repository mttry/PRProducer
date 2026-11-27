"""Task-scoped repair: missing native-text source intervals in online prompt state.

Copy only missing point fields from the same actual runtime clip. The existing
v3 conversion remains responsible for static 3600-origin normalization and
keyframe clock conversion. Never read a GT state or alter the rendering state.
"""
import copy
CONTRACT='native-text-source-intervals-v1'

def sync_text_source_intervals(prompt,native):
 actual={str(c['node_id']):c for s in native['project']['sequences'] for tk in ['video_tracks','audio_tracks'] for t in s.get(tk,[]) for c in t.get('clips',[])}
 repairs=[]
 for seq in prompt.sequence_by_alias.values():
  for tk in ['video_tracks','audio_tracks']:
   for track in seq.get(tk,[]):
    for clip in track.get('clips',[]):
     cid=str(clip.get('node_id'));runtime=actual.get(cid)
     if not runtime or runtime.get('project_item',{}).get('generated_type')!='graphic_generated_item':continue
     fields=[]
     for field in ['in_point','out_point']:
      if field not in clip:
       clip[field]=copy.deepcopy(runtime[field]);fields.append(field)
     if fields:repairs.append({'clip_id':cid,'fields':fields,'values':{f:copy.deepcopy(clip[f]) for f in fields}})
 return repairs

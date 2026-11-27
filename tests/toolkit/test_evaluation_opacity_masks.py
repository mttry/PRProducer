import copy
import json
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data_pipeline/prproj_reader'))
from prproj_to_json import PrprojParser
from export_ms_swift_qwen_omni_dataset import compact_state_for_prompt
from slim_state_for_prompt_l1 import slim_state_for_prompt_l1
from prproducer.clip_track_state import pack_state,unpack_state


MASK={'match_name':'AE.ADBE AEMask2','properties':[{'index':9,'value':{'raw_base64':'AQID'}}],
      'internal_properties':[{'index':20,'value':100}]}


class SharedMaskTests(unittest.TestCase):
    def test_reference_replay_matches_clip_identity_and_keeps_other_parameters(self):
        from recover_shared_prproj_masks import preserve_reference_masks
        clip={'name':'Photo','start':{'seconds':1},'end':{'seconds':3},
              'project_item':{'node_id':'asset'},'components':[{'match_name':'AE.ADBE Opacity',
              'properties':[{'index':0,'value':42}]}]}
        seq={'name':'S','project_item':{'node_id':'s'},'video_tracks':[{'index':2,'clips':[clip]}]}
        reference={'project':{'sequences':[copy.deepcopy(seq)]}}
        reference['project']['sequences'][0]['video_tracks'][0]['clips'][0]['components'][0]['subcomponents']=[MASK]
        state={'project':{'sequences':[copy.deepcopy(seq)]}}
        repaired,records=preserve_reference_masks(state,reference)
        comp=repaired['project']['sequences'][0]['video_tracks'][0]['clips'][0]['components'][0]
        self.assertEqual(comp['properties'],[{'index':0,'value':42}])
        self.assertEqual(comp['subcomponents'],[MASK])
        self.assertEqual(len(records),1)
        self.assertNotIn('subcomponents',state['project']['sequences'][0]['video_tracks'][0]['clips'][0]['components'][0])
        state['project']['sequences'][0]['video_tracks'][0]['clips'][0]['project_item']['node_id']='different'
        _,records=preserve_reference_masks(state,reference)
        self.assertEqual(records,[])

    def test_shared_mask_payload_resolves_and_conflicts_fail(self):
        parser=object.__new__(PrprojParser)
        p=ET.fromstring('<ArbVideoComponentParam><Name>Mask Path</Name><StartKeyframeValue Encoding="base64" BinaryHash="h"/></ArbVideoComponentParam>')
        parser.binary_payloads_by_hash={'h':{'AQID'}}
        value=parser.get_property_value(p,component_match_name='AE.ADBE AEMask2')
        self.assertIsInstance(value,dict)
        self.assertEqual(value.get('raw_base64'),'AQID')
        parser.binary_payloads_by_hash={'h':{'AQID','BAUG'}}
        with self.assertRaises(ValueError):parser.get_property_value(p,component_match_name='AE.ADBE AEMask2')

    def test_prompt_boundary_retains_masks_without_supplying_missing_masks(self):
        from evaluation_opacity_masks import retain_existing_opacity_masks
        original={'project':{'active_sequence_alias':'sequence:s','sequences':[
            {'name':'S','project_item':{'node_id':'s'},'frame_size':{'width':160,'height':100},
             'video_tracks':[{'index':0,'id':1,'clips':[{'node_id':'c','name':'C','start':{'seconds':0},
             'end':{'seconds':1},'project_item':{'node_id':'p'},'components':[{'match_name':'AE.ADBE Opacity',
             'properties':[{'index':0,'value':100},{'index':1,'value':18}], 'subcomponents':[copy.deepcopy(MASK)]}]}]}],
             'audio_tracks':[]}]}}
        from ffmpeg_online_rl_env import RenderablePremiereState
        engine=RenderablePremiereState(original,empty=False)
        engine.apply_calls([{'tool':'set_clip_opacity','args':{'clipAlias':'clip:c','opacity':50}}],
                           default_sequence='sequence:s')
        self.assertEqual(engine.clips_by_alias['clip:c']['components'][0]['subcomponents'],[MASK])
        before=copy.deepcopy(original)
        compact=compact_state_for_prompt(original)
        kept=retain_existing_opacity_masks(compact,original)
        slim=slim_state_for_prompt_l1(kept,item_kinds={},source_sizes={},sequence_duration_seconds=1)
        restored=unpack_state(pack_state(slim))
        comps=restored['project']['sequences'][0]['video_tracks'][0]['clips'][0]['components']
        self.assertEqual(comps[0]['subcomponents'],[MASK])
        self.assertEqual(original,before)
        # An empty predicted mask state never receives a mask from a reference.
        empty=copy.deepcopy(original)
        empty['project']['sequences'][0]['video_tracks'][0]['clips'][0]['components'][0].pop('subcomponents')
        pred=retain_existing_opacity_masks(compact_state_for_prompt(empty),empty)
        self.assertNotIn('subcomponents',pred['project']['sequences'][0]['video_tracks'][0]['clips'][0]['components'][0])


if __name__=='__main__':unittest.main()

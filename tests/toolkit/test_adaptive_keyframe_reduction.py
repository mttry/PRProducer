import copy
import json
import unittest
from collections import Counter
from unittest.mock import patch

from atomic_tool_call_converter import convert_tool_call_to_atomic_v1
from adaptive_keyframe_reduction import reduce_dense_linear_keyframes
from export_ms_swift_qwen_omni_dataset import build_target_json, build_user_text, decode_keyframe_columns
from json_to_tool_calls import normalized_component_snapshot


def frames(n=128, interpolation=0):
    return [{'timeSeconds':i/10, 'value':[i/127, (i/127)**2],
             'curve':{'interpolation':interpolation,'spatial_interpolation':0,
                      'in_velocity':i/100, 'out_influence':.1667}} for i in range(n)]


class AdaptiveReductionTest(unittest.TestCase):
    def test_endpoints_error_and_idempotence(self):
        original=frames(); result=reduce_dense_linear_keyframes(original)
        self.assertLessEqual(len(result),32)
        self.assertEqual(result[0]['value'],original[0]['value'])
        self.assertEqual(result[-1]['timeSeconds'],original[-1]['timeSeconds'])
        for a,b in zip(result,result[1:]):
            for row in original:
                t=row['timeSeconds']
                if a['timeSeconds']<=t<=b['timeSeconds']:
                    u=(t-a['timeSeconds'])/(b['timeSeconds']-a['timeSeconds'])
                    self.assertLessEqual(max(abs(a['value'][j]+u*(b['value'][j]-a['value'][j])-row['value'][j]) for j in range(2)),.01000000001)
        self.assertEqual(result,reduce_dense_linear_keyframes(result))
        self.assertEqual(len(original),128)

    def test_small_hold_bezier_unknown_and_jitter_unchanged(self):
        examples=[frames(8),frames(interpolation=4),frames(interpolation=5),frames(interpolation=17)]
        jitter=frames()
        for i,row in enumerate(jitter):row['value']=i%2
        examples.append(jitter)
        spatial=frames();spatial[0]['curve']['spatial_interpolation']=5;examples.append(spatial)
        for data in examples:
            self.assertEqual(data,reduce_dense_linear_keyframes(data))

    def test_invalid_columns_unchanged(self):
        data={'timeSeconds':list(range(40)),'values':[1,2]}
        self.assertEqual(data,reduce_dense_linear_keyframes(data))

    def test_corner_pin_joint_and_mismatched_grid(self):
        comp={'match_name':'AE.ADBE Corner Pin','properties':[
            {'display_name':name,'keyframes':frames()} for name in ('Upper Left','Upper Right','Lower Left','Lower Right')]}
        out=reduce_dense_linear_keyframes(comp)
        grids=[[r['timeSeconds'] for r in p['keyframes']] for p in out['properties']]
        self.assertTrue(all(t==grids[0] for t in grids));self.assertLessEqual(len(grids[0]),32)
        comp['properties'][1]['keyframes'][1]['timeSeconds']=.11
        self.assertEqual(comp,reduce_dense_linear_keyframes(comp))

    def test_converter_raw_component(self):
        raw=frames()
        raw=[{'time':{'seconds':r['timeSeconds']},'value':r['value'],'curve':r['curve']} for r in raw]
        comp={'match_name':'AE.ADBE Motion','properties':[{'index':0,'display_name':'Position','value':[0,0],'keyframes':raw}]}
        counts=Counter();out=normalized_component_snapshot(comp,counts,curve_encoding='raw')
        self.assertLessEqual(len(out['properties'][0]['keyframes']),32)
        self.assertGreater(counts['adaptiveLinearRemovedKeyframes'],0)

    def test_atomic_and_target_export(self):
        call={'tool':'set_clip_motion','args':{'clipAlias':'clip:x','position':[0,0], 'keyframesByProperty':{'position':frames()}}}
        out=convert_tool_call_to_atomic_v1(call)[0]
        self.assertLessEqual(len(out['args']['keyframesByProperty']['position']),32)
        encoded,_=build_target_json({'output':{'gt_tool_calls':[call]}},1000000)
        target=json.loads(encoded)['gtToolCalls'][0]['args']['position']
        self.assertLessEqual(len(target['timeSeconds']),32)
        self.assertEqual(target['timeSeconds'],[r['timeSeconds'] for r in out['args']['keyframesByProperty']['position']])

    def test_user_export_uses_same_reducer(self):
        import export_ms_swift_qwen_omni_dataset as export
        state={'project':{'root_item':None,'sequences':[], 'animation':{'keyframes':frames()}}}
        sample={'case_id':'x','step_index':1,'sequence_name':'Main','input':{'source_asset':{}}}
        with patch.object(export,'build_prompt_state_view',return_value=state), \
             patch.object(export,'compact_source_asset_for_prompt',return_value={}), \
             patch.object(export,'validate_compact_root_item',return_value=[]):
            text,_=build_user_text(sample,1000000)
        decoded,_=json.JSONDecoder().raw_decode(text.split('project_state_json:\n',1)[1])
        rows=decode_keyframe_columns(decoded['project']['animation']['keyframes'])
        expected=reduce_dense_linear_keyframes(frames())
        self.assertEqual([r['timeSeconds'] for r in rows],[r['timeSeconds'] for r in expected])


if __name__=='__main__':unittest.main()

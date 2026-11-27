import copy
import unittest
from unittest.mock import Mock

from affine_tool_fold import matrix,multiply
from geometric_tool_call_converter_v2 import (
    convert_tool_calls,restore_tool_calls,convert_project_state,
    apply_tool_properties_to_state,unpack_size,ConversionError,
)


class UnifiedLayoutTests(unittest.TestCase):
    def motion(self,**kw):
        return {'tool':'set_clip_motion','args':{'position':[.5,.5],**kw}}

    def effect(self,**kw):
        return {'tool':'apply_transform_effect','args':{'position':[.5,.5],**kw}}

    def convert(self,calls,source=(1920,1080),**kw):
        return convert_tool_calls(calls,canvas_size=[1920,1080],source_size=list(source),**kw)

    def test_one_effective_static_stage_is_flat(self):
        calls=[self.motion(),self.effect(rotation=25,skew=10,skewAxis=90)]
        new,receipts=self.convert(calls)
        self.assertEqual([c['tool'] for c in new],['set_clip_motion'])
        self.assertNotIn('layouts',new[0]['args'])
        self.assertEqual(new[0]['args']['rotation'],25)
        self.assertEqual(new[0]['args']['skew'],10)
        self.assertEqual(restore_tool_calls(new,receipts),calls)

    def test_transform_missing_linkage_preserves_independent_axes(self):
        new,_=self.convert([self.motion(),self.effect(scaleWidth=150,scaleHeight=75)])
        self.assertEqual(new[0]['args']['size'],[1.5,.75])

    def test_transform_animated_independent_axes_keep_curve(self):
        curve={'timeSeconds':[0,1],'values':[0,150],'interpolation':'linear'}
        new,_=self.convert([self.motion(),self.effect(scaleWidth=curve,scaleHeight=75)])
        w,h=unpack_size(new[0]['args']['size'])
        self.assertEqual(w['values'],[0,1.5]);self.assertEqual(h['values'],[.75,.75])

    def test_transform_explicit_linkage_still_uses_height(self):
        new,_=self.convert([self.motion(),self.effect(scaleWidth=150,scaleHeight=75,uniformScale=True)])
        self.assertEqual(new[0]['args']['size'],[.75,.75])

    def test_motion_linkage_ignores_inactive_width_animation(self):
        curve={'timeSeconds':[0,1],'values':[0,110],'interpolation':'linear'}
        new,_=self.convert([self.motion(scale=100,scaleWidth=curve,uniformScale=True)])
        self.assertEqual(new[0]['args']['size'],[1,1])

    def test_static_composition_matches_original_matrix(self):
        calls=[self.motion(position=[.45,.6],rotation=25),self.effect(rotation=15),self.effect(rotation=-5)]
        new,_=self.convert(calls)
        self.assertEqual(len(new),1)
        a=copy.deepcopy(new[0]['args']);w,h=unpack_size(a.pop('size'))
        a.update(scale=h*100,scaleWidth=w*100,uniformScale=False)
        expected=multiply(matrix('set_clip_motion',calls[0]['args'],[1920,1080],[1920,1080]),
            multiply(matrix('apply_transform_effect',calls[2]['args'],[1920,1080],[1920,1080]),
                     matrix('apply_transform_effect',calls[1]['args'],[1920,1080],[1920,1080])))
        actual=matrix('set_clip_motion',a,[1920,1080],[1920,1080])
        self.assertLess(max(abs(actual[i][j]-expected[i][j]) for i in range(3) for j in range(3)),1e-7)

    def test_blur_and_outer_animation_keep_order_not_old_tools(self):
        curve={'timeSeconds':[0,1],'values':[0,360],'interpolation':'bezier','outInfluence':[.2,.3]}
        calls=[self.motion(position={'timeSeconds':[0,1],'values':[[.5,.5],[.8,.5]]}),
               self.effect(rotation=curve,shutterAngle=250)]
        new,receipts=self.convert(calls)
        self.assertEqual([c['tool'] for c in new],['set_clip_motion'])
        layouts=new[0]['args']['layouts'];self.assertEqual(len(layouts),2)
        self.assertEqual(layouts[0]['rotation'],curve)
        self.assertEqual(layouts[0]['shutterAngle'],250)
        self.assertEqual(layouts[1]['position'],calls[0]['args']['position'])
        self.assertNotIn('shutterAngle',layouts[1])
        self.assertEqual(restore_tool_calls(new,receipts),calls)
        new[0]['args']['layouts'][0]['shutterAngle']=0
        with self.assertRaises(ConversionError):restore_tool_calls(new,receipts)

    def test_adjacent_static_stages_minimized_before_blur(self):
        calls=[self.motion(position=[.4,.5]),self.effect(rotation=10),self.effect(rotation=20),
               self.effect(rotation={'timeSeconds':[0,1],'values':[0,360]},shutterAngle=250)]
        new,_=self.convert(calls)
        layouts=new[0]['args']['layouts'];self.assertEqual(len(layouts),3)
        self.assertAlmostEqual(layouts[0]['rotation'],30)
        self.assertEqual(layouts[1]['shutterAngle'],250)
        self.assertEqual(layouts[2]['position'],[.4,.5])

    def test_single_animated_effect_is_flat_not_one_element_stack(self):
        curve={'timeSeconds':[0,1],'values':[0,360],'interpolation':'bezier'}
        new,_=self.convert([self.motion(),self.effect(rotation=curve,shutterAngle=180)])
        self.assertNotIn('layouts',new[0]['args'])
        self.assertEqual(new[0]['args']['rotation'],curve)
        self.assertEqual(new[0]['args']['shutterAngle'],180)

    def test_static_outer_effect_and_motion_merge_after_blur(self):
        calls=[self.motion(rotation=10),
               self.effect(rotation={'timeSeconds':[0,1],'values':[0,360]},shutterAngle=180),
               self.effect(rotation=20)]
        new,_=self.convert(calls)
        layouts=new[0]['args']['layouts']
        self.assertEqual(len(layouts),2)
        self.assertEqual(layouts[0]['shutterAngle'],180)
        self.assertAlmostEqual(layouts[1]['rotation'],30)

    def test_group_and_motion_go_inside_each_text_layer(self):
        curve={'timeSeconds':[0,1],'values':[0,360]}
        calls=[self.motion(),{'tool':'set_graphic_group_transform','args':{'position':[.4,.5]}},
               self.effect(rotation=curve,shutterAngle=100),
               {'tool':'add_graphic_text_layer','args':{'position':[.2,.3],
                  'scale':200,'textDocument':{'text':'A'}}},
               {'tool':'set_clip_opacity','args':{'opacity':60}}]
        measurer=Mock();measurer.measure.return_value={'widthPixels':200,'heightPixels':100,'inkBoundsFromBaseline':[0,0,200,100]}
        new,receipts=self.convert(calls,text_measurer=measurer)
        self.assertEqual([c['tool'] for c in new],['add_graphic_text_layer','set_clip_opacity'])
        layouts=new[0]['args']['layouts'];self.assertEqual(len(layouts),3)
        self.assertAlmostEqual(layouts[0]['position'][0],.2+200/1920)
        self.assertAlmostEqual(layouts[0]['position'][1],.3+100/1080)
        self.assertEqual(layouts[0]['anchorPoint'],[.5,.5])
        self.assertEqual(layouts[0]['referenceSize'],[200/1920,100/1080])
        self.assertEqual(layouts[1]['position'],[.4,.5])
        self.assertEqual(layouts[2]['shutterAngle'],100)
        self.assertEqual(restore_tool_calls(new,receipts),calls)

    def test_state_and_calls_use_same_ordered_layouts(self):
        state={'project':{'active_sequence_alias':'sequence:s','sequences':[{
            'project_item':{'node_id':'s'},'frame_size':{'width':1920,'height':1080},
            'video_tracks':[{'index':0,'clips':[]}]}]}}
        insert={'tool':'create_clip_from_project_item','args':{'projectItemAlias':'project-item:a',
            'trackIndex':0,'startTimeSeconds':0,'endTimeSeconds':2,'sourceInSeconds':0,'sourceOutSeconds':2}}
        calls=[insert,self.motion(position={'timeSeconds':[0,1],'values':[[.5,.5],[.8,.5]]}),
               self.effect(rotation={'timeSeconds':[0,1],'values':[0,360]},shutterAngle=250)]
        old=apply_tool_properties_to_state(state,calls,clip_id='c',source_asset={})
        converted,_=convert_project_state(old,source_sizes={'a':[1920,1080]},text_measurer=Mock())
        new,_=self.convert(calls)
        direct=apply_tool_properties_to_state(state,new,clip_id='c',source_asset={})
        self.assertEqual(converted,direct)
        comps=direct['project']['sequences'][0]['video_tracks'][0]['clips'][0]['components']
        self.assertEqual([c['component'] for c in comps],['motion'])
        self.assertEqual(len(comps[0]['properties']['layouts']),2)

    def test_native_source_basis_remains_explicit_in_multi_layer_case(self):
        calls=[self.motion(position=[.4,.6]),self.effect(rotation=20,shutterAngle=250)]
        new,_=self.convert(calls,source=(630,105))
        layouts=new[0]['args']['layouts']
        self.assertEqual([x['positionSpace'] for x in layouts],['source','canvas'])
        self.assertEqual(layouts[0]['referenceSize'],[630/1920,105/1080])
        self.assertEqual(layouts[0]['size'],[.3281,.0972])

    def test_interleaved_pixel_effects_rejected_not_silently_reordered(self):
        calls=[self.motion(position=[.4,.5]),self.effect(rotation=10),
               {'tool':'apply_crop_effect','args':{'right':90}}]
        with self.assertRaises(ConversionError):self.convert(calls)

    def test_already_converted_layouts_rejected(self):
        calls=[self.motion(layouts=[{'position':[.5,.5],'size':[1,1]}])]
        with self.assertRaises(ConversionError):self.convert(calls)


if __name__=='__main__':unittest.main()

import copy
import json
import unittest
from unittest.mock import Mock
from graphic_motion_fold import fold_graphic_motion,MotionFoldError

from geometric_tool_call_converter_v2 import (
    ConversionError, TextMeasurer, convert_tool_calls, convert_training_row,
    join_position, restore_tool_calls, split_position, convert_project_state,
    apply_tool_properties_to_state, replace_section_json,
    pack_size, unpack_size,
)


class GeometryConverterTests(unittest.TestCase):
    def motion(self, **updates):
        return {'tool': 'set_clip_motion', 'args': {
            'position': [.4, .6], 'anchorPoint': [.1, .2], 'scale': 100,
            'scaleWidth': 60, 'uniformScale': False, 'rotation': 12, **updates}}

    def convert(self, calls, **kw):
        return convert_tool_calls(calls, canvas_size=[1920,1080], source_size=[960,270], **kw)

    def test_default_basis_and_legacy_fields(self):
        original = [self.motion()]
        saved = copy.deepcopy(original)
        calls, receipt = self.convert(original)
        a = calls[0]['args']
        self.assertEqual((a['position'],a['size']),([.4,.6],[.3,.25]))
        self.assertEqual(list(a)[:4],['position','anchorPoint','size','rotation'])
        self.assertNotIn('width',a)
        self.assertNotIn('height',a)
        for key in ('scale','scaleWidth','uniformScale'):
            self.assertNotIn(key,a)
        for key in ('anchorPoint','rotation'):
            self.assertEqual(a[key], original[0]['args'][key])
        self.assertEqual(original,saved)
        self.assertEqual(restore_tool_calls(calls,receipt),original)

    def test_zero_initial_scale_does_not_divide(self):
        curve={'timeSeconds':[0,1], 'values':[0,100], 'interpolation':'bezier'}
        calls,receipt=self.convert([self.motion(scale=curve)])
        width,height=unpack_size(calls[0]['args']['size'])
        self.assertEqual(width['values'],[.3,.3])
        self.assertEqual(height['values'],[0,.25])
        self.assertNotIn('scale',calls[0]['args'])
        self.assertEqual(restore_tool_calls(calls,receipt),[self.motion(scale=curve)])

    def test_relative_dimensions_four_decimals(self):
        original=[self.motion(position=[.1234567,.7654321],uniformScale=True)]
        calls,receipt=convert_tool_calls(original,canvas_size=[1920,1080],source_size=[1880,1100])
        self.assertEqual(calls[0]['args']['size'],[.9792,1.0185])
        self.assertEqual(calls[0]['args']['position'],[.1235,.7654])
        self.assertEqual(restore_tool_calls(calls,receipt),original)

    def test_dimension_curve_rounding_preserves_time_and_metadata(self):
        curve={'timeSeconds':[.1234567,1.2345678],'values':[0,33.3333333],
               'interpolation':'bezier','inVelocity':[.1234567,.7654321]}
        original=[{'tool':'add_graphic_text_layer','args':{'position':[.5,.5],
            'textDocument':{'text':'A'},'scale':curve}}]
        measurer=Mock();measurer.measure.return_value={'widthPixels':333.333333,'heightPixels':111.111111,'inkBoundsFromBaseline':[0,0,333.333333,111.111111]}
        calls,receipt=self.convert(original,text_measurer=measurer)
        layouts=calls[0]['args']['layouts']
        self.assertEqual(layouts[0]['anchorPoint'],[.5,.5])
        width,_=unpack_size(layouts[1]['size'])
        self.assertEqual(width['values'],[0,.3333])
        self.assertEqual(width['timeSeconds'],curve['timeSeconds'])
        self.assertEqual(width['inVelocity'],curve['inVelocity'])
        self.assertEqual(restore_tool_calls(calls,receipt),original)

    def test_zero_crop_defaults_omitted_without_dropping_animation(self):
        curve={'timeSeconds':[0,1],'values':[0,0]}
        original=[self.motion(cropLeft=0,cropTop=0.0,cropRight=12.5,cropBottom=curve)]
        calls,receipt=self.convert(original)
        args=calls[0]['args']
        self.assertNotIn('cropLeft',args)
        self.assertNotIn('cropTop',args)
        self.assertEqual(args['cropRight'],12.5)
        self.assertEqual(args['cropBottom'],curve)
        self.assertEqual(restore_tool_calls(calls,receipt),original)

    def test_position_curve_roundtrip_preserves_all_metadata(self):
        position={'timeSeconds':[0,1], 'values':[[.1,.2],[.3,.4]],
                  'interpolation':'bezier','inVelocity':[.5,.7],
                  'outInfluence':[.2,.8],'spatialInterpolation':'0'}
        x,y=split_position(position)
        self.assertEqual(x['values'],[.1,.3])
        self.assertEqual(y['values'],[.2,.4])
        self.assertEqual(join_position(x,y),position)
        calls,receipt=self.convert([self.motion(position=position)])
        self.assertEqual(restore_tool_calls(calls,receipt),[self.motion(position=position)])

    def test_transform_and_group_calls_become_ordered_layouts(self):
        originals=[{'tool':'apply_transform_effect','args':{'position':[.2,.3],
            'skew':12,'shutterAngle':250,'opacity':60}},
            {'tool':'set_graphic_group_transform','args':{'position':[.1,.9],'scale':200}}]
        calls,receipts=self.convert(originals)
        self.assertEqual([c['tool'] for c in calls],['set_clip_motion'])
        layouts=calls[0]['args']['layouts']
        self.assertEqual(layouts[0]['position'],[.1,.9])
        self.assertEqual(layouts[1]['shutterAngle'],250)
        self.assertEqual(layouts[1]['opacity'],60)
        self.assertEqual(restore_tool_calls(calls,receipts),originals)

    def test_multiple_transforms_preserve_order(self):
        original=[self.motion()]+[{'tool':'apply_transform_effect','args':{'rotation':r}} for r in (20,10,-30)]
        calls,receipt=self.convert(original)
        self.assertEqual(restore_tool_calls(calls,receipt),original)

    def test_missing_source_size_is_error(self):
        with self.assertRaises(ConversionError):
            convert_tool_calls([self.motion()],canvas_size=[1920,1080],source_size=None)

    def test_invalid_sizes_are_errors(self):
        for size in ([0,1080],[-1,1080],[float('nan'),1080],[True,1080]):
            with self.assertRaises(ConversionError):
                convert_tool_calls([self.motion()],canvas_size=size,source_size=[960,540])

    def test_partial_curve_is_error(self):
        with self.assertRaises(ConversionError):
            split_position({'timeSeconds':[0,1],'values':[[.1,.2]]})

    def test_already_converted_target_is_error(self):
        with self.assertRaises(ConversionError):
            self.convert([self.motion(width=.5)])
        with self.assertRaises(ConversionError):
            self.convert([self.motion(size=[.5,.3])])

    def test_shared_size_curve_keeps_vector_values_and_metadata(self):
        curve={'timeSeconds':[0,1],'values':[0,100],
               'interpolation':'bezier','inInfluence':[.2,.3]}
        original=[self.motion(scale=curve,uniformScale=True)]
        calls,receipts=self.convert(original)
        size=calls[0]['args']['size']
        self.assertEqual(size['values'],[[0,0],[.5,.25]])
        self.assertEqual(size['inInfluence'],curve['inInfluence'])
        self.assertEqual(restore_tool_calls(calls,receipts),original)

    def test_independent_size_curves_are_not_resampled(self):
        width={'timeSeconds':[0,2],'values':[20,60],'interpolation':'linear'}
        height={'timeSeconds':[0,1,3],'values':[0,50,100],'interpolation':'bezier'}
        original=[self.motion(scale=height,scaleWidth=width)]
        calls,receipts=self.convert(original)
        size=calls[0]['args']['size']
        self.assertIsInstance(size,list)
        self.assertEqual(size[0]['timeSeconds'],[0,2])
        self.assertEqual(size[1]['timeSeconds'],[0,1,3])
        self.assertEqual(size[0]['values'],[.1,.3])
        self.assertEqual(size[1]['values'],[0,.125,.25])
        self.assertEqual(restore_tool_calls(calls,receipts),original)

    def test_size_curves_with_different_interpolation_remain_independent(self):
        width={'timeSeconds':[0,1],'values':[.1,.2],'interpolation':'linear'}
        height={'timeSeconds':[0,1],'values':[.3,.4],'interpolation':'bezier'}
        self.assertEqual(pack_size(width,height),[width,height])
        self.assertEqual(unpack_size(pack_size(width,height)),(width,height))

    def test_fixed_axis_is_paired_in_every_animated_size_value(self):
        curve={'timeSeconds':[2.6667,10],'values':[1.1,1.0],
               'interpolation':'linear','inInfluence':.1667}
        for width,height,values in ((1.0,curve,[[1.0,1.1],[1.0,1.0]]),
                                    (curve,1.0,[[1.1,1.0],[1.0,1.0]])):
            packed=pack_size(width,height)
            self.assertEqual(packed['values'],values)
            self.assertEqual({k:v for k,v in packed.items() if k!='values'},
                             {k:v for k,v in curve.items() if k!='values'})
        self.assertEqual(curve['values'],[1.1,1.0])

    def test_changed_dimensions_cannot_be_silently_restored(self):
        calls,receipt=self.convert([self.motion()])
        calls[0]['args']['size'][0]=.8
        with self.assertRaises(ConversionError): restore_tool_calls(calls,receipt)

    def test_text_document_and_local_transform_preserved(self):
        doc={'text':'Happy\nNew Year','fontName':'ExactFont','fontSize':80,'tracking':20,'leading':95}
        original=[{'tool':'add_graphic_text_layer','args':{
            'textDocument':doc,'position':[.2,.3],'anchorPoint':[0,0],
            'scale':{'timeSeconds':[0,1],'values':[0,100]},'horizontalScale':90}}]
        measurer=Mock()
        measurer.measure.return_value={'widthPixels':384,'heightPixels':216,'inkBoundsFromBaseline':[0,0,384,216]}
        calls,receipt=self.convert(original,text_measurer=measurer)
        self.assertEqual(calls[0]['args']['layouts'][0]['size'],[.2,.2])
        self.assertEqual(calls[0]['args']['layouts'][1]['size']['values'],[[0,0],[1,1]])
        self.assertNotIn('scale',calls[0]['args'])
        self.assertEqual(calls[0]['args']['textDocument'],{k:v for k,v in doc.items() if k!='leading'})
        self.assertEqual(restore_tool_calls(calls,receipt),original)

    def test_training_envelope_and_inputs_unchanged(self):
        prompt='source_asset_json:\n'+json.dumps({'sourceDisplaySize':[960,270]})
        prompt+='\n\nproject_state_json:\n'+json.dumps({'project':{'active_sequence_alias':'sequence:s',
            'sequences':[{'project_item':{'node_id':'s'},'frame_size':{'width':1920,'height':1080}}]}})
        row={'messages':[{'role':'user','content':prompt},{'role':'assistant',
            'content':'<think>reasoning</think>\n'+json.dumps({'ToolCalls':[self.motion()]})}],'metadata':{'case_id':'test'}}
        result=convert_training_row(row,Mock())
        self.assertEqual(result['messages'][0],row['messages'][0])
        self.assertTrue(result['messages'][1]['content'].startswith('<think>reasoning</think>'))
        self.assertEqual(result['metadata']['geometryConverterV2']['scaleUnit'],'absorbed-into-normalized-size')

    def test_text_scale_and_default_parent_fields(self):
        args={'position':[.5,.5],'scale':200,'uniformScale':True,
              'textDocument':{'text':'A'},'parentWidth':0,'parentHeight':0,
              'parentRotation':0,'maskSides':dict(top=False,bottom=False,left=False,right=False)}
        original=[{'tool':'add_graphic_text_layer','args':args}]
        measurer=Mock();measurer.measure.return_value={'widthPixels':384,'heightPixels':216,'inkBoundsFromBaseline':[0,0,384,216]}
        calls,receipts=self.convert(original,text_measurer=measurer)
        a=calls[0]['args']
        self.assertEqual(a['size'],[.4,.4])
        for key in ('scale','parentWidth','parentHeight','parentRotation','maskSides'):
            self.assertNotIn(key,a)
        self.assertEqual(restore_tool_calls(calls,receipts),original)

    def test_text_nondefault_parent_fields_preserved(self):
        original=[{'tool':'add_graphic_text_layer','args':{'position':[.5,.5],
            'textDocument':{'text':'A'},'scale':200,'uniformScale':False,
            'horizontalScale':80,'parentWidth':20,'parentRotation':10,'maskSides':{'top':True}}}]
        measurer=Mock();measurer.measure.return_value={'widthPixels':384,'heightPixels':216,'inkBoundsFromBaseline':[0,0,384,216]}
        calls,receipts=self.convert(original,text_measurer=measurer)
        a=calls[0]['args']
        self.assertEqual(a['size'],[.16,.4])
        self.assertNotIn('horizontalScale',a)
        self.assertNotIn('uniformScale',a)
        self.assertEqual(a['maskSides'],{'top':True})
        self.assertEqual(restore_tool_calls(calls,receipts),original)

    def test_text_moves_before_opacity_with_lossless_restore(self):
        text={'tool':'add_graphic_text_layer','args':{'position':[.5,.5],'textDocument':{'text':'A'}}}
        original=[{'tool':'insert_graphic_clip','args':{}},
            {'tool':'set_clip_opacity','args':{'opacity':70}},text,copy.deepcopy(text)]
        measurer=Mock();measurer.measure.return_value={'widthPixels':384,'heightPixels':216,'inkBoundsFromBaseline':[0,0,384,216]}
        calls,receipts=self.convert(original,text_measurer=measurer)
        self.assertEqual([c['tool'] for c in calls],['insert_graphic_clip',
            'add_graphic_text_layer','add_graphic_text_layer','set_clip_opacity'])
        self.assertEqual(calls[-1]['args']['opacity'],70)
        self.assertEqual(restore_tool_calls(calls,receipts),original)

    def test_null_asset_without_motion_is_valid(self):
        prompt='source_asset_json:\nnull\n\nproject_state_json:\n'+json.dumps({'project':{
            'sequences':[{'frame_size':{'width':1920,'height':1080}}]}})
        row={'messages':[{'role':'user','content':prompt},{'role':'assistant',
            'content':json.dumps({'ToolCalls':[{'tool':'create_transition','args':{}}]})}]}
        converted=convert_training_row(row,Mock())
        self.assertEqual(json.loads(converted['messages'][1]['content'])['ToolCalls'],
                         [{'tool':'create_transition','args':{}}])


class GraphicMotionFoldTests(unittest.TestCase):
    def calls(self,motion=None,shape=False):
        layer={'position':[.6,.7],'anchorPoint':[0,0],'scale':100,'rotation':0,
               'textDocument':{'text':'A'}}
        return [{'tool':'set_clip_motion','args':motion or {}},
                {'tool':'add_graphic_shape_layer' if shape else 'add_graphic_text_layer',
                 'args':{'shapeSpec':layer} if shape else layer},
                {'tool':'set_clip_opacity','args':{'opacity':60}}]

    def test_default_motion_removed_from_multiple_layers(self):
        calls=self.calls();calls.insert(2,copy.deepcopy(calls[1]))
        new=fold_graphic_motion(calls,[1920,1080],[1920,1080])
        self.assertEqual([c['tool'] for c in new],['add_graphic_text_layer','add_graphic_text_layer','set_clip_opacity'])
        self.assertEqual(new[0],calls[1])
        self.assertEqual(new[-1]['args']['opacity'],60)

    def test_static_translation_scale_and_shape(self):
        for shape in (False,True):
            calls=self.calls({'position':[.4,.3],'scale':200},shape)
            new=fold_graphic_motion(calls,[1920,1080],[1920,1080])
            layer=new[0]['args'].get('shapeSpec',new[0]['args'])
            self.assertAlmostEqual(layer['position'][0],.6)
            self.assertAlmostEqual(layer['position'][1],.7)
            self.assertEqual(layer['scale'],200)

    def test_animated_outer_translation_preserves_curve_metadata(self):
        curve={'timeSeconds':[0,1],'values':[[.5,.5],[.7,.8]],'interpolation':'bezier','inVelocity':[0,1]}
        new=fold_graphic_motion(self.calls({'position':curve}),[1920,1080],[1920,1080])
        pos=new[0]['args']['position']
        self.assertAlmostEqual(pos['values'][1][0],.8)
        self.assertAlmostEqual(pos['values'][1][1],1)
        self.assertEqual(pos['inVelocity'],[0,1])

    def test_identity_preserves_animated_layer(self):
        calls=self.calls();curve={'timeSeconds':[0,1],'values':[0,100]};calls[1]['args']['scale']=curve
        new=fold_graphic_motion(calls,[1920,1080],[1920,1080])
        self.assertEqual(new[0]['args']['scale'],curve)

    def test_shear_and_complex_animation_rejected(self):
        calls=self.calls({'scale':100,'scaleWidth':200,'uniformScale':False});calls[1]['args']['rotation']=45
        with self.assertRaises(MotionFoldError):fold_graphic_motion(calls,[1920,1080],[1920,1080])
        with self.assertRaises(MotionFoldError):fold_graphic_motion(self.calls({'scale':{'timeSeconds':[0,1],'values':[0,100]}}),[1920,1080],[1920,1080])

    def test_media_motion_and_independent_effect_unchanged(self):
        calls=[{'tool':'set_clip_motion','args':{'scale':200}},{'tool':'apply_transform_effect','args':{'rotation':20}}]
        self.assertEqual(fold_graphic_motion(calls,[1920,1080],[1920,1080]),calls)


class StrictTextMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.measurer=TextMeasurer()
        self.doc={'text':'Happy','fontName':'DejaVuSans','fontSize':40,'tracking':0}

    def test_exact_font_gives_real_ink_dimensions(self):
        measurement=self.measurer.measure(self.doc)
        self.assertGreater(measurement['widthPixels'],0)
        self.assertGreater(measurement['heightPixels'],0)
        doubled=self.measurer.measure(dict(self.doc,fontSize=80))
        self.assertAlmostEqual(doubled['widthPixels']/measurement['widthPixels'],2,delta=.02)

    def test_tracking_changes_width(self):
        base=self.measurer.measure(self.doc)
        tracked=self.measurer.measure(dict(self.doc,tracking=100))
        self.assertAlmostEqual(tracked['widthPixels']-base['widthPixels'],16,delta=.25)

    def test_multiline_uses_explicit_leading(self):
        base=self.measurer.measure(self.doc)
        multi=self.measurer.measure(dict(self.doc,text='Happy\nHappy',leading=60))
        self.assertAlmostEqual(multi['heightPixels'],base['heightPixels']+60,delta=.02)

    def test_missing_font_uses_default_measurement(self):
        doc=dict(self.doc,fontName='DefinitelyMissingFont-12345')
        self.assertEqual(self.measurer.measure(doc),
                         self.measurer.measure(dict(doc,fontName='DejaVuSans')))
        self.assertEqual(doc['fontName'],'DefinitelyMissingFont-12345')

    def test_missing_font_size_is_error(self):
        doc=dict(self.doc); del doc['fontSize']
        with self.assertRaises(ConversionError): self.measurer.measure(doc)

    def test_unknown_multiline_leading_is_error(self):
        with self.assertRaises(ConversionError):
            self.measurer.measure(dict(self.doc,text='Happy\nYear'))

    def test_unsupported_layout_is_not_estimated(self):
        for update in ({'textMode':'box_text'},{'fauxBold':True},{'styleRuns':{'font_size':{}}},
                       {'textOrientation':'vertical'},{'text':'你好','tracking':20}, {'strokeWidth':3}):
            with self.subTest(update=update),self.assertRaises(ConversionError):
                self.measurer.measure(dict(self.doc,**update))


class StateConversionTests(unittest.TestCase):
    def state(self):
        return {'project':{'sequences':[{'project_item':{'node_id':'s'},
            'frame_size':{'width':1920,'height':1080},
            'video_tracks':[{'index':0,'clips':[]}]}]}}

    def calls(self):
        return [{'tool':'create_clip_from_project_item','args':{'projectItemAlias':'project-item:a',
            'startTimeSeconds':2,'endTimeSeconds':5,'sourceInSeconds':1,'sourceOutSeconds':4}},
            {'tool':'set_clip_motion','args':{'position':[.2,.3],'scale':0,'anchorPoint':[0,1]}},
            {'tool':'apply_transform_effect','args':{'position':[.8,.9],'skew':20}}]

    def test_property_update_and_conversion_commute(self):
        state,calls=self.state(),self.calls()
        old=apply_tool_properties_to_state(state,calls,clip_id='c',source_asset={'name':'asset'})
        converted,_=convert_project_state(old,source_sizes={'a':[960,270]},text_measurer=Mock())
        newcalls,_=convert_tool_calls(calls,canvas_size=[1920,1080],source_size=[960,270])
        direct=apply_tool_properties_to_state(state,newcalls,clip_id='c',source_asset={'name':'asset'})
        self.assertEqual(converted,direct)
        clip=converted['project']['sequences'][0]['video_tracks'][0]['clips'][0]
        self.assertEqual((clip['sourceInSeconds'],clip['sourceOutSeconds']),(1,4))
        props=clip['components'][0]['properties']
        self.assertEqual((props['position'],props['size']),([.2,.3],[0,0]))
        self.assertNotIn('scale',props)
        self.assertEqual(len(clip['components']),1)
        self.assertEqual(props['size'],[0,0])
        self.assertEqual(state,self.state())

    def test_missing_prior_size_rejected(self):
        old=apply_tool_properties_to_state(self.state(),self.calls(),clip_id='c',source_asset={})
        with self.assertRaises(ConversionError):
            convert_project_state(old,source_sizes={},text_measurer=Mock())

    def test_graphic_duration_and_font_properties(self):
        doc={'text':'Title','fontName':'Exact','fontSize':90,'tracking':12}
        calls=[{'tool':'insert_graphic_clip','args':{'sourceProjectItemAlias':'project-item:g',
            'startTimeSeconds':2,'durationSeconds':3}},
            {'tool':'add_graphic_text_layer','args':{'position':[.5,.5],'textDocument':doc}}]
        old=apply_tool_properties_to_state(self.state(),calls,clip_id='c',source_asset={})
        measurer=Mock();measurer.measure.return_value={'widthPixels':384,'heightPixels':108,'inkBoundsFromBaseline':[0,0,384,108]}
        new,_=convert_project_state(old,source_sizes={},text_measurer=measurer)
        clip=new['project']['sequences'][0]['video_tracks'][0]['clips'][0]
        self.assertEqual(clip['endTimeSeconds'],5)
        self.assertEqual(clip['project_item']['node_id'],'g')
        self.assertEqual(clip['components'][0]['properties']['textDocument'],doc)
        self.assertEqual(clip['components'][0]['properties']['size'][0],.2)

    def test_section_replacement_preserves_surrounding_prompt(self):
        self.assertEqual(replace_section_json('before\nproject_state_json:\n{}\nAFTER','project_state_json',{'a':1}),
            'before\nproject_state_json:\n{"a":1}\nAFTER')


if __name__=='__main__':
    unittest.main()

import copy
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from affine_tool_fold import matrix,multiply,point
from geometric_tool_call_converter_v2 import TextMeasurer,ConversionError,convert_tool_calls,restore_tool_calls,unpack_size,normalize_text_anchor_units,convert_project_state


def sample(value,t):
    if not isinstance(value,dict) or 'timeSeconds' not in value:return value
    ts,vs=value['timeSeconds'],value['values']
    if t<=ts[0]:return vs[0]
    if t>=ts[-1]:return vs[-1]
    for i in range(len(ts)-1):
        if ts[i]<=t<=ts[i+1]:
            f=(t-ts[i])/(ts[i+1]-ts[i]);a,b=vs[i],vs[i+1]
            return [a[j]+(b[j]-a[j])*f for j in range(2)] if isinstance(a,list) else a+(b-a)*f


def layout_matrix(layout,canvas,t=0):
    ref=[v*canvas[i] for i,v in enumerate(layout['referenceSize'])]
    w,h=unpack_size(layout['size']);a={k:sample(v,t) for k,v in layout.items() if k not in ('size','referenceSize','positionSpace')}
    a.update(scale=sample(h,t)*canvas[1]/ref[1]*100,scaleWidth=sample(w,t)*canvas[0]/ref[0]*100,uniformScale=False)
    return matrix('set_clip_motion',a,ref,canvas)


class CenteredTextTests(unittest.TestCase):
    def setUp(self):
        self.canvas=[200,100]
        self.measurer=Mock();self.measurer.measure.return_value={
            'widthPixels':20,'heightPixels':20,'inkBoundsFromBaseline':[-2,-15,18,5]}
        self.args={'textDocument':{'text':'Ag','fontName':'Exact','fontSize':20,'textMode':'point_text'},
            'position':[.4,.6],'anchorPoint':[2/200,3/100],'scale':100,'uniformScale':True,'rotation':0}

    def test_point_anchor_is_already_canvas_normalized(self):
        calls=[{'tool':'add_graphic_text_layer','args':{**self.args,
            'anchorPoint':[.4196,-.2888]}}]
        self.assertEqual(normalize_text_anchor_units(calls,[800,107]),calls)
        curve={'timeSeconds':[0,1],'values':[[.2,-.3],[.4,.1]],
               'interpolation':'bezier','inVelocity':[.1,.2]}
        calls[0]['args']['anchorPoint']=curve
        self.assertEqual(normalize_text_anchor_units(calls,[800,107]),calls)

    def test_625908_center_does_not_shift_to_upper_right(self):
        self.canvas=[800,107]
        self.measurer.measure.return_value={'widthPixels':674.734375,'heightPixels':66,
            'inkBoundsFromBaseline':[0,-64.6875,674.734375,1.3125]}
        old={**self.args,'position':[.4965,.36],'anchorPoint':[.4196,-.2888],
             'scale':108.914}
        calls,_=self.convert(old)
        self.assertEqual(calls[0]['args']['position'],[.4988,.352])
        self.assertEqual(calls[0]['args']['anchorPoint'],[.5,.5])

    def test_state_text_uses_same_normalized_anchor_as_target(self):
        state={'project':{'sequences':[{'frame_size':{'width':200,'height':100},
            'video_tracks':[{'clips':[{'node_id':'graphic1','components':[
                {'component':'graphic_text','properties':copy.deepcopy(self.args)}]}]}]}]}}
        converted,_=convert_project_state(state,source_sizes={'clip:graphic1':self.canvas},
                                         text_measurer=self.measurer)
        properties=converted['project']['sequences'][0]['video_tracks'][0]['clips'][0]['components'][0]['properties']
        calls,_=self.convert(self.args)
        self.assertEqual(properties,calls[0]['args'])
        self.assertEqual(properties['position'],[.43,.52])

    def convert(self,args):
        return convert_tool_calls([{'tool':'add_graphic_text_layer','args':args}],
            canvas_size=self.canvas,source_size=self.canvas,text_measurer=self.measurer)

    def test_static_center_keeps_corners_with_scale_rotation_and_skew(self):
        old={**self.args,'scale':200,'horizontalScale':100,'uniformScale':False,'rotation':25,'skew':10,'skewAxis':90}
        new,receipts=self.convert(old);a=new[0]['args'];self.assertEqual(a['anchorPoint'],[.5,.5])
        before=copy.deepcopy(old);before['anchorPoint']=[2/200,3/100]
        m0=matrix('add_graphic_text_layer',before,self.canvas,self.canvas)
        w,h=unpack_size(a['size']);after={**a,'scale':h*100/20*100,'scaleWidth':w*200/20*100,'uniformScale':False}
        m1=matrix('set_clip_motion',after,[20,20],self.canvas)
        for p in ((-2,-15),(18,-15),(18,5),(-2,5)):
            q0=point(m0,p);q1=point(m1,[p[0]+2,p[1]+15])
            # Public layout coordinates use the existing four-decimal contract.
            for x,y in zip(q0,q1):self.assertAlmostEqual(x,y,delta=.02)
        self.assertEqual(restore_tool_calls(new,receipts),[{'tool':'add_graphic_text_layer','args':old}])

    def test_position_curve_shift_preserves_its_metadata(self):
        curve={'timeSeconds':[0,1],'values':[[.4,.6],[.7,.8]],'interpolation':'bezier','inInfluence':[.3,.4]}
        new,_=self.convert({**self.args,'position':curve})
        actual=new[0]['args']['position'];self.assertEqual(actual['timeSeconds'],[0,1])
        self.assertEqual(actual['inInfluence'],curve['inInfluence'])
        self.assertAlmostEqual(actual['values'][0][0],.4+(8-2)/200)
        self.assertAlmostEqual(actual['values'][0][1],.6+(-5-3)/100)

    def test_animated_rotation_and_scale_keep_exact_ordered_reframe(self):
        old={**self.args,'rotation':{'timeSeconds':[0,1],'values':[0,180],'interpolation':'linear'},
             'scale':{'timeSeconds':[0,1],'values':[0,150],'interpolation':'linear'}}
        new,receipts=self.convert(old);layouts=new[0]['args']['layouts'];self.assertEqual(len(layouts),2)
        self.assertEqual(layouts[0]['anchorPoint'],[.5,.5])
        for t in (0,.2,.5,.8,1):
            before={k:sample(v,t) for k,v in old.items()};before['anchorPoint']=[2/200,3/100]
            m0=matrix('add_graphic_text_layer',before,self.canvas,self.canvas)
            m1=multiply(layout_matrix(layouts[1],self.canvas,t),layout_matrix(layouts[0],self.canvas,t))
            for p in ((-2,-15),(18,5)):
                for x,y in zip(point(m0,p),point(m1,[p[0]+2,p[1]+15])):self.assertAlmostEqual(x,y,places=7)
        self.assertEqual(restore_tool_calls(new,receipts),[{'tool':'add_graphic_text_layer','args':old}])

    def test_paragraph_frame_not_ink_bounds_and_box_anchor_units(self):
        doc={'text':'First\nSecond','fontName':'DejaVuSans','fontSize':20,'textMode':'box_text','bounds':{'width':200,'height':100}}
        measurer=TextMeasurer();measurement=measurer.measure(doc)
        self.assertEqual(measurement['dimensionBasis'],'paragraph-frame')
        self.assertEqual(measurement['layoutBoundsFromOrigin'],[0,0,200,100])
        calls,_=convert_tool_calls([{'tool':'add_graphic_text_layer','args':{'textDocument':doc,
            'position':[.4,.6],'anchorPoint':[.2,.8]}}],canvas_size=[400,200],source_size=[400,200],text_measurer=measurer)
        a=calls[0]['args'];self.assertEqual(a['anchorPoint'],[.5,.5]);self.assertEqual(a['size'],[.5,.5])
        self.assertAlmostEqual(a['position'][0],.55);self.assertAlmostEqual(a['position'][1],.45)
        self.assertEqual(a['textDocument'],{k:v for k,v in doc.items() if k!='bounds'})

    def test_multiline_point_uses_complete_ink_extent(self):
        measurer=TextMeasurer();doc={'text':'Ag\nTypography','fontName':'DejaVuSans','fontSize':20,'leading':28,'textMode':'point_text'}
        multi=measurer.measure(doc);single=measurer.measure({**doc,'text':'Ag'})
        self.assertGreater(multi['heightPixels'],single['heightPixels'])
        calls,_=convert_tool_calls([{'tool':'add_graphic_text_layer','args':{'textDocument':doc,'position':[.5,.5]}}],
            canvas_size=[400,200],source_size=[400,200],text_measurer=measurer)
        a=calls[0]['args'];b=multi['inkBoundsFromBaseline'];self.assertEqual(a['anchorPoint'],[.5,.5])
        self.assertAlmostEqual(a['position'][0],.5+(b[0]+b[2])/2/400,places=4)
        self.assertAlmostEqual(a['position'][1],.5+(b[1]+b[3])/2/200,places=4)

    def test_empty_text_has_zero_size_without_font_or_box_bounds(self):
        for doc in ({},{'text':''},{'text':None,'textMode':'box_text'},{'text':'  '}):
            calls,_=convert_tool_calls([{'tool':'add_graphic_text_layer','args':{
                'textDocument':doc,'position':[.5,.5]}}],canvas_size=[400,200],
                source_size=[400,200],text_measurer=TextMeasurer())
            a=calls[0]['args']
            self.assertEqual(a['textDocument']['text'],'')
            self.assertEqual(a['size'],[0,0])

    def test_unknown_alignment_uses_left_in_measurement_and_output(self):
        doc={'text':'Ag','fontName':'DejaVuSans','fontSize':20,'alignment':'unknown_0'}
        measurer=TextMeasurer()
        self.assertEqual(measurer.measure(doc),measurer.measure({**doc,'alignment':'left'}))
        calls,_=convert_tool_calls([{'tool':'add_graphic_text_layer','args':{
            'textDocument':doc,'position':[.5,.5]}}],canvas_size=[400,200],
            source_size=[400,200],text_measurer=measurer)
        self.assertEqual(calls[0]['args']['textDocument']['alignment'],'left')

    def test_font_fallback_changes_output_name_and_size_together(self):
        measurer=TextMeasurer()
        def convert(doc):
            return convert_tool_calls([{'tool':'add_graphic_text_layer','args':{
                'textDocument':doc,'position':[.5,.5]}}],canvas_size=[400,200],
                source_size=[400,200],text_measurer=measurer)
        for name in ('DefinitelyMissingFont-12345',None):
            doc={'text':'Ag','fontName':name,'fontSize':20}
            calls,receipts=convert(doc)
            selected=measurer.prepare_document(doc)['fontName']
            default,_=convert({**doc,'fontName':selected})
            self.assertEqual(calls,default)
            self.assertEqual(calls[0]['args']['textDocument']['fontName'],selected)
            self.assertEqual(restore_tool_calls(calls,receipts)[0]['args']['textDocument'],doc)

    def test_available_font_is_not_replaced(self):
        measurer=TextMeasurer()
        doc={'text':'Ag','fontName':'DejaVuSans','fontSize':20}
        self.assertEqual(measurer.prepare_document(doc),doc)

    def test_fontconfig_keeps_bold_style_and_caches(self):
        measurer=TextMeasurer()
        doc={'text':'Ag','fontName':'DefinitelyMissingFont-Bold','fontSize':20}
        selected=measurer.prepare_document(doc)['fontName']
        self.assertIn('bold',selected.lower())
        self.assertEqual(measurer.prepare_document(doc)['fontName'],selected)
        self.assertEqual(measurer.font_substitutions[doc['fontName']],selected)

    def test_fontconfig_keeps_extra_bold_style(self):
        measurer=TextMeasurer()
        selected=measurer.prepare_document({
            'text':'Ag','fontName':'DefinitelyMissingFont-ExtraBold','fontSize':20})
        self.assertIn('bold',selected['fontName'].lower())

    def test_fontconfig_can_match_project_bundle_without_exact_resolver(self):
        measurer=TextMeasurer()
        with patch.object(measurer.resolver,'resolve',side_effect=AssertionError('exact resolver used')):
            selected=measurer.matched_font('Montserrat-ExtraBold')
        self.assertEqual(selected,'Montserrat-ExtraBold')
        bundle=Path(__file__).resolve().parent/'pr_gt_font_bundle'/'fonts'
        self.assertTrue(Path(measurer.font_path(selected)).is_relative_to(bundle))

    def test_fontconfig_failure_is_explicit(self):
        measurer=TextMeasurer()
        with patch.object(measurer,'font_path',side_effect=ConversionError('missing')):
            with patch('geometric_tool_call_converter_v2.subprocess.check_output',
                       side_effect=OSError('fc-match unavailable')):
                with self.assertRaisesRegex(ConversionError,'fontconfig matching failed'):
                    measurer.prepare_document({'text':'Ag','fontName':'MissingFont','fontSize':20})

    def test_missing_paragraph_bounds_or_multiline_leading_is_error(self):
        measurer=TextMeasurer();doc={'text':'Ag\nNext','fontName':'DejaVuSans','fontSize':20}
        for update in ({'textMode':'box_text'},{'textMode':'point_text'}):
            with self.assertRaises(ConversionError):measurer.measure({**doc,**update})

    def test_atomic_export_retains_original_paragraph_frame(self):
        from atomic_tool_call_converter import build_text_document_from_text_layer
        layer={'text':'Two\nlines','textMode':'box_text','bounds':{'width':685,'height':80}}
        doc=build_text_document_from_text_layer(layer)
        self.assertEqual(doc['bounds'],layer['bounds'])
        doc['bounds']['width']=1
        self.assertEqual(layer['bounds']['width'],685)


if __name__=='__main__':unittest.main()

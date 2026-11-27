"""Regression checks for Essential Graphics titles clipped above the canvas."""
import shutil, subprocess, unittest
from types import SimpleNamespace
from render_premiere_state_with_ffmpeg import PremiereRenderer, generated_text_y_expression

class TextVerticalOriginTest(unittest.TestCase):
    def test_anchor_scales_and_uses_property_id(self):
        group = {'properties': [{'index': 7, 'value': 100}, {'index': 8, 'value': [0, .1]}]}
        self.assertEqual(generated_text_y_expression({'text_mode':'box_text'},group,.5,200),'0.3*h')

    def test_vector_point_text_uses_baseline_but_box_text_keeps_top(self):
        self.assertEqual(generated_text_y_expression(
            {'text_mode': 'point_text'}, {}, .55, 100, baseline_origin=True),
            '0.55*h-ascent')
        self.assertEqual(generated_text_y_expression(
            {'text_mode': 'box_text'}, {}, .55, 100, baseline_origin=True),
            '0.55*h')

    def test_legacy_untyped_snapshot_keeps_old_position(self):
        self.assertEqual(generated_text_y_expression({}, {}, .5,100),'0.5*h-text_h/2')

    def test_generated_text_uses_frame_evaluated_transform_keyframes(self):
        renderer=object.__new__(PremiereRenderer)
        renderer.args=SimpleNamespace(fps=25)
        renderer.warnings=[];renderer._warning_keys=set()
        clip={'frame_size':{'width':640,'height':360},'components':[{
            'match_name':'AE.ADBE Text','properties':[
                {'index':0,'value':{'text':'MOVE','font_size':40,'fill_color':'#FFFFFF'}},
                {'index':1,'kind':'group','properties':[
                    {'index':2,'value':[.2,.5],'keyframes':[
                        {'time':{'seconds':0},'value':[.2,.5]},
                        {'time':{'seconds':2},'value':[.8,.5]},
                    ]},
                    {'index':4,'value':100,'keyframes':[
                        {'time':{'seconds':0},'value':100},
                        {'time':{'seconds':2},'value':150},
                    ]},
                    {'index':7,'value':100,'keyframes':[
                        {'time':{'seconds':0},'value':0},
                        {'time':{'seconds':2},'value':100},
                    ]},
                ]},
            ]}]}
        filters=[]

        renderer.generated_graphic(clip,640,360,2,'test',filters,'test')

        graph=';'.join(filters)
        self.assertIn('fontsize=', graph)
        self.assertIn('alpha=', graph)
        self.assertIn('t-', graph)
        self.assertIn('0.2', graph)
        self.assertIn('0.8', graph)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('fc-match'), 'FFmpeg/fontconfig required')
    def test_multiline_and_box_text_glyphs_are_not_clipped(self):
        for text,mode,width,height,size,py,ay in [
            ('MEDIA\rOPENER','point_text',1480,540,225,.17757589370012,0),
            ('QUICK','box_text',1600,400,458,.02696228027344,.010009765625),
        ]:
            with self.subTest(text=text):
                renderer=object.__new__(PremiereRenderer)
                renderer.args=SimpleNamespace(fps=25)
                renderer.warnings=[];renderer._warning_keys=set()
                clip={'frame_size':{'width':width,'height':height},'components':[{
                    'match_name':'AE.ADBE Text','properties':[
                        {'index':0,'value':{'text':text,'text_mode':mode,'font_size':size,'alignment':'left','fill_color':'#000000'}},
                        {'index':1,'kind':'group','properties':[{'index':2,'value':[.05,py]},{'index':4,'value':100},{'index':7,'value':100},{'index':8,'value':[0,ay]}]},
                    ]}]}
                filters=[]
                out,_,_=renderer.generated_graphic(clip,width,height,.04,'test',filters,'test')
                # A reference with extra vertical room contains the same glyphs,
                # with no canvas-edge clipping. Point size is unchanged.
                graph=';'.join(filters)+f';[{out}]alphaextract[alpha]'
                def pixels(g,h):
                    proc=subprocess.run(['ffmpeg','-v','error','-threads','1','-filter_complex_threads','1','-filter_complex',g,'-map','[alpha]','-frames:v','1','-pix_fmt','gray','-f','rawvideo','-'],capture_output=True,check=True,timeout=20)
                    self.assertEqual(len(proc.stdout),width*h)
                    return proc.stdout
                actual=pixels(graph,height)
                reference=pixels(graph.replace(f's={width}x{height}:',f's={width}x{height*2}:'),height*2)
                # Coverage must be preserved; allow subpixel rasterization at
                # the shifted origin but not loss of a line or half a glyph.
                coverage=sum(x>0 for x in actual);full=sum(x>0 for x in reference)
                self.assertGreater(coverage,1000)
                self.assertLess(abs(coverage-full)/full,.01)
                self.assertFalse(any(actual[:width]))
                if mode == "point_text":
                    self.assertFalse(any(actual[-width:]))
                # QUICK uses a substituted font; its descender may reach the
                # lower edge. This change must not shrink the requested font.

if __name__=='__main__':unittest.main()

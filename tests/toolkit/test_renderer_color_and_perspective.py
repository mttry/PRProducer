import copy
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from render_premiere_state_with_ffmpeg import PremiereRenderer, hue_geq_filter
from renderer_legacy_effects import normalize_legacy_effects


def renderer(fps=8):
    result = object.__new__(PremiereRenderer)
    result.args = SimpleNamespace(fps=fps)
    result.warnings = []
    result._warning_keys = set()
    result.effect_usage = []
    result._effect_usage_keys = set()
    return result


def pixels(filters, output, count=1, size=64):
    result = subprocess.run(['ffmpeg', '-v', 'error', '-filter_complex_threads', '2',
        '-filter_complex', ';'.join(filters), '-map', f'[{output}]',
        '-frames:v', str(count), '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'],
        capture_output=True, check=True, timeout=60)
    return np.frombuffer(result.stdout, np.uint8).reshape(-1, size, size, 4)


class ColorAndPerspectiveTests(unittest.TestCase):
    def test_luminosity_retains_destination_color_and_respects_transparent_source(self):
        for alpha,expected in ((255,[112,112,255,255]),(0,[0,0,255,255])):
            filters=["color=blue:s=64x64:d=0.1,format=rgba[back]",
                     f"color=white:s=64x64:d=0.1,format=rgba,geq=r='128':g='128':b='128':a='{alpha}'[source]"]
            filters.extend(hue_geq_filter('back','source','out',mode='luminosity'))
            np.testing.assert_allclose(pixels(filters,'out')[0,20,20],expected,atol=2)
        clip={'components':[{'match_name':'AE.ADBE Opacity','properties':[{'index':1,'value':'luminosity'}]}]}
        self.assertEqual(renderer().blend_mode_for_clip(clip,'test')[1],'luminosity_rgb')

    def test_generated_box_text_wraps_to_multiple_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            r=renderer();r.output_dir=Path(directory)
            r.resolve_font=lambda *args: ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','DejaVu Sans')
            source={'text':'alpha beta gamma delta','font_size':12,'alignment':'left','text_mode':'box_text','bounds':{'width':50,'height':60}}
            clip={'frame_size':{'width':64,'height':64},'components':[{'match_name':'AE.ADBE Text','properties':[
                {'index':0,'value':source},{'index':1,'properties':[{'index':2,'value':[.1,.05]},
                  {'index':3,'value':100},{'index':7,'value':100},{'index':8,'value':[0,0]}]}]}]}
            filters=[];out,_,_=r.generated_graphic(clip,64,64,.125,'box',filters,'test',0)
            frame=pixels(filters,out)[0];y,x=np.where(frame[:,:,3]>30)
            self.assertGreater(y.max()-y.min(),25)
            self.assertLessEqual(x.max()-x.min(),50)
            self.assertEqual(' '.join((r.output_dir/'box_text0.txt').read_text().split()),source['text'])

    def test_generated_right_aligned_text_accounts_for_horizontal_anchor(self):
        r=renderer()
        r.resolve_font=lambda *args: ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','DejaVu Sans')
        source={'text':'ABC','font_name':'DejaVu Sans','font_size':12,'alignment':'right','text_mode':'point_text'}
        clip={'frame_size':{'width':64,'height':64},'components':[{'match_name':'AE.ADBE Text','properties':[
            {'index':0,'value':source},{'index':1,'properties':[{'index':2,'value':[.5,.7]},
              {'index':3,'value':100},{'index':7,'value':100},{'index':8,'value':[-.5,0]}]}]}]}
        filters=[]
        out,_,_=r.generated_graphic(clip,64,64,.125,'text',filters,'test',0)
        frame=pixels(filters,out)[0]
        y,x=np.where(frame[:,:,3]>30)
        self.assertGreater(x.min(),32)
        self.assertGreaterEqual(x.max(),61)

    def test_typed_procamp_split_view_is_not_interpreted_as_contrast(self):
        comp={'match_name':'AE.ADBE ProcAmp','properties':[
            {'index':0,'display_name':'hue','value':0},
            {'index':1,'display_name':'splitPercent','value':50},
            {'index':2,'display_name':'brightness','value':0},
            {'index':3,'display_name':'contrast','value':100},
            {'index':4,'display_name':'saturation','value':100}]}
        normalize_legacy_effects(comp)
        self.assertEqual([p['index'] for p in comp['properties']],[2,5,0,1,3])
        filters=[]
        self.assertEqual(renderer().apply_procamp('src',comp,filters,'proc','test',0),'src')
        self.assertEqual(filters,[])

    def test_invert_blend_with_original_100_is_identity_and_zero_is_inverted(self):
        for blend, expected in ((100,[23,51,77,123]),(0,[232,204,178,123])):
            comp={'match_name':'AE.ADBE Invert','properties':[{'index':0,'value':8},{'index':1,'value':blend}]}
            filters=["color=white:s=64x64:d=0.1,format=rgba,geq=r='23':g='51':b='77':a='123'[src]"]
            out=renderer().apply_invert('src',comp,filters,'invert','test',0)
            np.testing.assert_allclose(pixels(filters,out)[0,20,20],expected,atol=1)
    def test_posterize_time_holds_earlier_frames_until_the_next_sample(self):
        comp = {'match_name': 'AE.ADBE Posterize Time', 'properties': [{'index': 0, 'value': 2}]}
        filters = ["color=black:s=64x64:r=8:d=1,format=rgba,geq=r='N*16':g='0':b='0':a='255'[src]"]
        output = renderer().apply_posterize_time('src', comp, filters, 'poster', 'test', 0)
        frames = pixels(filters, output, count=8)
        self.assertEqual(len(frames), 8)
        np.testing.assert_allclose(frames[:4, 32, 32, 0], [0, 0, 0, 0], atol=1)
        np.testing.assert_allclose(frames[4:, 32, 32, 0], [64, 64, 64, 64], atol=1)

    def test_levels_remaps_input_endpoints_and_keeps_alpha(self):
        comp = {'match_name': 'PR.ADBE Levels', 'properties': [
            {'index': 0, 'value': 219}, {'index': 1, 'value': 255}]}
        filters = ["color=white:s=64x64:d=0.1,format=rgba,geq=r='237':g='237':b='237':a='123'[src]"]
        output = renderer().apply_levels('src', comp, filters, 'levels', 'test', 0)
        np.testing.assert_allclose(pixels(filters, output)[0, 20, 20], [127, 127, 127, 123], atol=2)

    def test_levels_gamma_100_is_unity_and_200_is_square_root(self):
        comp = {'match_name': 'PR.ADBE Levels', 'properties': [{'index': 4, 'value': 200}]}
        filters = ["color=white:s=64x64:d=0.1,format=rgba,geq=r='64':g='64':b='64':a='255'[src]"]
        output = renderer().apply_levels('src', comp, filters, 'levels', 'test', 0)
        np.testing.assert_allclose(pixels(filters, output)[0, 20, 20], [127, 127, 127, 255], atol=2)

    def test_color_replace_native_and_typed_indexes_produce_the_target_color(self):
        comp = {'match_name': 'PR.ADBE Color Replace', 'properties': [
            {'index': 0, 'display_name': 'similarity', 'value': 10},
            {'index': 1, 'display_name': 'targetColor', 'value': '#000001'},
            {'index': 2, 'display_name': 'replaceColor', 'value': '#70D1F0'}]}
        original = copy.deepcopy(comp)
        normalize_legacy_effects(comp)
        self.assertEqual(original['properties'][1]['index'], 1)
        self.assertEqual(comp['properties'][1]['index'], 2)
        filters = ["color=white:s=64x64:d=0.1,format=rgba,geq=r='0':g='0':b='1':a='123'[src]"]
        output = renderer().apply_color_replace('src', comp, filters, 'replace', 'test', 0)
        np.testing.assert_allclose(pixels(filters, output)[0, 20, 20], [112, 209, 240, 123], atol=2)

    def test_corner_pin_inset_has_transparent_borders(self):
        comp = {'match_name': 'AE.ADBE Corner Pin', 'properties': [
            {'index': i, 'value': value} for i, value in enumerate(
                ([.25, .25], [.75, .25], [.25, .75], [.75, .75]))]}
        filters = ['color=white:s=64x64:r=8:d=0.125,format=rgba[src]']
        output = renderer().apply_corner_pin('src', comp, filters, 'pin', 'test', 0)
        frame = pixels(filters, output)[0]
        self.assertEqual(frame[4, 4, 3], 0)
        self.assertGreater(frame[32, 32, 3], 250)

    def test_typed_corner_names_override_argument_insertion_indexes(self):
        comp = {'match_name': 'AE.ADBE Corner Pin', 'properties': [
            {'index': 0, 'display_name': 'upperRight', 'value': [.75, .25]},
            {'index': 1, 'display_name': 'lowerLeft', 'value': [.25, .75]},
            {'index': 2, 'display_name': 'upperLeft', 'value': [.25, .25]},
            {'index': 3, 'display_name': 'lowerRight', 'value': [.75, .75]}]}
        normalize_legacy_effects(comp)
        self.assertEqual([p['index'] for p in comp['properties']], [1, 2, 0, 3])
        filters = ['color=white:s=64x64:r=8:d=0.125,format=rgba[src]']
        output = renderer().apply_corner_pin('src', comp, filters, 'pin', 'test', 0)
        frame = pixels(filters, output)[0]
        self.assertGreater(frame[32, 32, 3], 250)
        self.assertEqual(frame[4, 4, 3], 0)

    def test_corner_pin_uses_projective_not_bilinear_vertical_sampling(self):
        # Top edge half as wide as bottom: at destination y=32, projective
        # source v is 2/3, NOT 1/2 as in the previous bilinear approximation.
        comp = {'match_name': 'AE.ADBE Corner Pin', 'properties': [
            {'index': i, 'value': value} for i, value in enumerate(
                ([.25, 0], [.75, 0], [0, 1], [1, 1]))]}
        filters = ["color=black:s=64x64:r=8:d=0.125,format=rgba,geq=r='0':g='0':b='Y*4':a='255'[src]"]
        output = renderer().apply_corner_pin('src', comp, filters, 'pin', 'test', 0)
        frame = pixels(filters, output)[0]
        self.assertAlmostEqual(int(frame[32, 32, 2]), 171, delta=8)
        self.assertEqual(frame[2, 2, 3], 0)

    def test_corner_pin_horizontal_keyframes_use_input_frame_clock(self):
        comp = {'match_name': 'AE.ADBE Corner Pin', 'properties': []}
        for index, point in enumerate(([0, 0], [1, 0], [0, 1], [1, 1])):
            comp['properties'].append({'index': index, 'value': point, 'keyframes': [
                {'time': {'seconds': 0}, 'value': point},
                {'time': {'seconds': 1}, 'value': [point[0]+.25, point[1]]}]})
        filters = ['color=white:s=64x64:r=8:d=1.125,format=rgba[src]']
        output = renderer().apply_corner_pin('src', comp, filters, 'pin', 'test', 0)
        frames = pixels(filters, output, count=9)
        self.assertGreater(frames[0, 32, 4, 3], 250)
        self.assertEqual(frames[-1, 32, 4, 3], 0)
        self.assertGreater(frames[-1, 32, 32, 3], 250)


if __name__ == '__main__':
    unittest.main()

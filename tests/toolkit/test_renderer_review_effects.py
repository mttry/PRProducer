import base64
import subprocess
import tempfile
import unittest
import zlib
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from render_premiere_state_with_ffmpeg import (
    PremiereRenderer,
)


def renderer():
    r = object.__new__(PremiereRenderer)
    r.args = SimpleNamespace(fps=30)
    r.warnings = []; r._warning_keys = set()
    r.effect_usage = []; r._effect_usage_keys = set()
    r._decoded_internal_titles = {}
    return r


class ReviewedEffectsTest(unittest.TestCase):
    def test_codec_thread_limit_applies_to_every_input_not_only_the_first(self):
        r = renderer()
        r.args.ffmpeg_threads = 3
        argv = ['ffmpeg']
        for name in ('one.mp4', 'two.mp4'):
            start = len(argv)
            r.add_input(argv, Path(name), 1, 0, False)
            self.assertEqual(argv[start:start+2], ['-threads', '3'])
        self.assertEqual(argv.count('-threads'), 2)

    def test_ffmpeg_thread_limits_are_explicit(self):
        r = renderer()
        r.args.ffmpeg_threads = 4
        r.args.ffmpeg_filter_threads = 3
        r.args.ffmpeg_filter_complex_threads = 2
        argv = ['ffmpeg']
        r.add_thread_limits(argv)
        self.assertEqual(
            argv,
            [
                'ffmpeg', '-threads', '4', '-filter_threads', '3',
                '-filter_complex_threads', '2',
            ],
        )

    def test_persistent_nested_cache_key_tracks_dependency_closure_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            r = renderer()
            r.args.fps = 24
            r.persistent_nested_cache_dir = Path(temporary)
            child = {
                'sequence_id': 'child',
                'project_item': {'node_id': 'child'},
                'video_tracks': [],
            }
            root = {
                'sequence_id': 'root',
                'project_item': {'node_id': 'root'},
                'video_tracks': [{'clips': [
                    {'project_item': {'node_id': 'child', 'is_sequence': True}}
                ]}],
            }
            unrelated = {
                'sequence_id': 'other',
                'project_item': {'node_id': 'other'},
                'video_tracks': [],
            }
            r.by_node = {'root': root, 'child': child, 'other': unrelated}
            first = r.nested_dependency_cache_path(root, width=160, height=90, duration=1)
            unrelated['name'] = 'changed'
            second = r.nested_dependency_cache_path(root, width=160, height=90, duration=1)
            self.assertEqual(first, second)
            child['name'] = 'changed'
            third = r.nested_dependency_cache_path(root, width=160, height=90, duration=1)
            self.assertNotEqual(first, third)

    def test_ramp_with_full_blend_back_is_identity(self):
        r = renderer(); filters = []
        comp = {'match_name': 'AE.ADBE Ramp', 'properties': [
            {'index': 0, 'value': [.5, 0]},
            {'index': 1, 'value': '#000000'},
            {'index': 2, 'value': [.5, 1]},
            {'index': 3, 'value': '#FFFFFF'},
            {'index': 4, 'value': 0},
            {'index': 5, 'value': 0},
            {'index': 6, 'value': 100},
        ]}
        self.assertEqual(r.apply_ramp('src', comp, filters, 'test', 'test', 0), 'src')
        self.assertEqual(filters, [])
        self.assertTrue(r.effect_usage[0]['details']['no_op'])

    def test_zero_scatter_ramp_omits_per_pixel_hash(self):
        r = renderer(); filters = []
        comp = {'match_name': 'AE.ADBE Ramp', 'properties': [
            {'index': 0, 'value': [.5, 0]},
            {'index': 1, 'value': '#000000'},
            {'index': 2, 'value': [.5, 1]},
            {'index': 3, 'value': '#FFFFFF'},
            {'index': 4, 'value': 0},
            {'index': 5, 'value': 0},
            {'index': 6, 'value': 0},
        ]}
        r.apply_ramp('src', comp, filters, 'test', 'test', 0)
        self.assertNotIn('sin(', filters[0])
        self.assertNotIn('r(X,Y)', filters[0])

    def test_effect_order_recovers_component_alias_indices(self):
        clip = {"components": [
            {
                "match_name": "AE.ADBE AECrop",
                "component_alias": "component:clip_test:2:AE.ADBE_AECrop",
            },
            {
                "match_name": "AE.ADBE Geometry",
                "component_alias": "component:clip_test:3:AE.ADBE_Geometry",
            },
        ]}
        self.assertEqual(
            [item["match_name"] for item in PremiereRenderer._ordered_components(clip)],
            ["AE.ADBE Geometry", "AE.ADBE AECrop"],
        )

    def test_effect_order_falls_back_to_reverse_component_array(self):
        clip = {"components": [
            {"match_name": "AE.ADBE AECrop"},
            {"match_name": "AE.ADBE Geometry"},
        ]}
        self.assertEqual(
            [item["match_name"] for item in PremiereRenderer._ordered_components(clip)],
            ["AE.ADBE Geometry", "AE.ADBE AECrop"],
        )

    def test_color_balance_sliders_run_to_255_not_100(self):
        """255 is unity gain, so three layers summing to 255 rebuild the source.

        Anchored on Premiere: case 108089 "RGB Glitch" matched at SSIM 0.98 with
        this scale, and case 225690 splits one layer into three tinted copies
        whose sliders sum to 255 per channel and recomposites to the original.
        """
        r = renderer()
        comp = {'match_name': 'PR.ADBE Color Balance', 'properties': [
            {'index': 0, 'value': 255}, {'index': 1, 'value': 100}, {'index': 2, 'value': 0}]}
        filters = ['color=0x232323:s=16x16:d=0.1,format=rgba[src]']
        out = r.apply_color_balance_rgb('src', comp, filters, 'test', 'test', 0)
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-filter_complex_threads', '1',
            '-filter_complex', ';'.join(filters), '-map', '['+out+']', '-frames:v', '1',
            '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'], capture_output=True, check=True).stdout
        pixel = np.frombuffer(raw, np.uint8).reshape(-1, 4)[0]
        np.testing.assert_allclose(pixel, [35, 14, 0, 255], atol=3)

    def test_color_balance_split_layers_reconstruct_the_source(self):
        r = renderer()
        filters = ['color=0xc26deb:s=16x16:d=0.1,format=rgba[src]', '[src]split=3[a][b][c]']
        outs = []
        for label, values in (('a', (128, 204, 0)), ('b', (128, 51, 0)), ('c', (0, 0, 255))):
            comp = {'match_name': 'PR.ADBE Color Balance', 'properties': [
                {'index': i, 'value': v} for i, v in enumerate(values)]}
            outs.append(r.apply_color_balance_rgb(label, comp, filters, 'p' + label, 'loc', 0))
        filters.append('[%s][%s]blend=all_mode=addition[sum1]' % (outs[0], outs[1]))
        filters.append('[sum1][%s]blend=all_mode=addition[sum2]' % outs[2])
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-filter_complex_threads', '1',
            '-filter_complex', ';'.join(filters), '-map', '[sum2]', '-frames:v', '1',
            '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'], capture_output=True, check=True).stdout
        pixel = np.frombuffer(raw, np.uint8).reshape(-1, 4)[0]
        np.testing.assert_allclose(pixel[:3], [0xc2, 0x6d, 0xeb], atol=4)

    def test_renamed_compressed_title_is_decoded(self):
        xml = '<Adobe_Root><LayoutDimension><pXPIXELS>1920</pXPIXELS><pYLINES>1080</pYLINES></LayoutDimension><DrawPage><DrawObject><GraphicSpec><gPrimitive>1</gPrimitive></GraphicSpec><GraphicGeometry><gCrsrX>900</gCrsrX><gCrsrY>530</gCrsrY><gSizeX>100</gSizeX><gSizeY>4</gSizeY></GraphicGeometry></DrawObject></DrawPage></Adobe_Root>'
        payload = b'\0CompressedTitle\0' + zlib.compress(xml.encode('utf-16'))
        item = {'node_id': 'test', 'synthetic_spec': {'media_title': '12',
                'importer_prefs_base64': base64.b64encode(payload).decode()}}
        result = renderer().decode_internal_title(item)
        self.assertEqual(result[0]['kind'], 'rectangle')
        self.assertEqual(result[0]['rect'], [900,530,100,4])
        self.assertEqual(renderer().decode_internal_title({'synthetic_spec': {'kind':'color_matte'}}), [])

    def test_pr_replicate_dispatches_to_tiling(self):
        r = renderer(); filters = []
        clip = {'components': [{'index': 2, 'match_name': 'PR.ADBE Replicate',
                'properties': [{'index': 0, 'value': 3}]}]}
        r.apply_effect_stack('src', clip, filters, 'test', 'test', 0, 160,90,160,90,1,1)
        self.assertTrue(any('mod(X*' in f for f in filters))
        self.assertEqual(r.effect_usage[0]['details']['adapter'], 'uniform_xy_tiling')

    def test_oversized_nested_transform_keeps_off_canvas_pixels(self):
        r = renderer()
        comp = {'index':2, 'match_name':'AE.ADBE Geometry2', 'properties':[
            {'index':0,'value':[.5,.5]}, {'index':1,'keyframes':[
                {'time':{'seconds':0}, 'value':[.5,.5]},
                {'time':{'seconds':1}, 'value':[.5,1/6]}]},
            {'index':3,'value':100}, {'index':4,'value':100}]}
        filters = ['color=white:s=480x270:r=30:d=1.1,format=rgba[src]']
        out, w, h, _ = r.apply_effect_stack('src', {'components':[comp]}, filters,
                    'test', 'test', 0, 480,270,160,90,1.1,1)
        self.assertEqual((w,h), (480,270))
        filters.append(f'[{out}]crop=160:90:(iw-160)/2:(ih-90)/2,format=rgba,alphaextract[out]')
        raw = subprocess.run(['ffmpeg','-v','error','-filter_complex_threads','2',
                '-filter_complex',';'.join(filters),'-map','[out]','-frames:v','31',
                '-f','rawvideo','-pix_fmt','gray','-'],capture_output=True,check=True).stdout
        frames = np.frombuffer(raw,np.uint8).reshape(-1,90,160)
        self.assertGreater(frames[-1].mean(),250)

    def test_geometry_shutter_uses_subframe_exposure_window(self):
        r = renderer(); filters = ['color=white:s=160x90:r=30:d=1,format=rgba[src]']
        comp = {'index': 2, 'match_name': 'AE.ADBE Geometry2', 'properties': [
            {'index': 0, 'value': [.5, .5]},
            {'index': 1, 'keyframes': [
                {'time': {'seconds': 0}, 'value': [.5, .5]},
                {'time': {'seconds': 1}, 'value': [.5, .25]}]},
            {'index': 3, 'value': 100}, {'index': 4, 'value': 100},
            {'index': 10, 'value': 180},
        ]}
        out, _, _, _ = r.apply_effect_stack(
            'src', {'components': [comp]}, filters, 'test', 'test', 0,
            160, 90, 160, 90, 1, 1,
        )
        graph = ';'.join(filters)
        self.assertIn('fps=120', graph)
        self.assertIn("tmix=frames=3:weights='1 1 1':scale=0.333333333333", graph)
        self.assertIn('fps=30,format=rgba', graph)
        self.assertNotIn('geometry_shutter_low_fps_disabled', [w['code'] for w in r.warnings])
        self.assertEqual(out, 'test_fx0_geometry_motion_blur_fps')

    def test_geometry2_missing_uniform_control_scales_both_axes(self):
        r = renderer(); filters = ['color=white:s=160x90:r=30:d=1,format=rgba[src]']
        comp = {'index': 2, 'match_name': 'AE.ADBE Geometry2', 'properties': [
            {'index': 0, 'value': [.5, .5]},
            {'index': 1, 'value': [.5, .5]},
            {'index': 3, 'keyframes': [
                {'time': {'seconds': 0}, 'value': 100},
                {'time': {'seconds': 1}, 'value': 140}]},
            {'index': 4, 'value': 100},
        ]}
        r.apply_effect_stack(
            'src', {'components': [comp]}, filters, 'test', 'test', 0,
            160, 90, 160, 90, 1, 1,
        )
        graph = ';'.join(filters)
        self.assertGreaterEqual(graph.count('100+(40)'), 2)

    def test_destination_bezier_keyframe_controls_segment(self):
        r = renderer()
        prop = {'keyframes': [
            {'time': {'seconds': 0}, 'value': 0, 'curve': {
                'interpolation': 0, 'out_velocity': 1, 'out_influence': .2}},
            {'time': {'seconds': 1}, 'value': 1, 'curve': {
                'interpolation': 5, 'in_velocity': 0, 'in_influence': 1}},
        ]}
        expression = r.interpolation_expr(prop, 0, 'test')
        self.assertIn('0.0625', expression)
        self.assertIn('bezier_velocity_influence_table', [w['code'] for w in r.warnings])

    def test_adjustment_layer_position_moves_effect_region(self):
        r = renderer(); r.adjustment_layers = []
        clip = {
            'name': 'Blur_1.png',
            'start': {'seconds': 0}, 'end': {'seconds': 2},
            'in_point': {'seconds': 3600},
            'components': [
                {'match_name': 'AE.ADBE Opacity', 'properties': [
                    {'index': 0, 'value': 100}, {'index': 1, 'value': 18}]},
                {'match_name': 'AE.ADBE Motion', 'properties': [
                    {'index': 0, 'keyframes': [
                        {'time': {'seconds': 3600}, 'value': [-.25, .5]},
                        {'time': {'seconds': 3601.5}, 'value': [.25, .5]}]},
                    {'index': 1, 'value': 100}, {'index': 2, 'value': 100},
                    {'index': 3, 'value': True}, {'index': 4, 'value': 0},
                    {'index': 5, 'value': [.5, .5]},
                ]},
            ],
        }
        filters = []
        out = r.apply_adjustment_layer(
            'src', {'name': 'Scene', 'index': 0}, 6, 0, clip,
            160, 90, 2, filters,
        )
        graph = ';'.join(filters)
        self.assertIn('_motion_layer', graph)
        self.assertIn("overlay=x='", graph)
        self.assertTrue(out.endswith('_output'))

    def test_blinds_completion_alpha(self):
        for completion, expected in [(0,1), (50,.5), (100,0)]:
            r=renderer(); filters=['color=white:s=64x64:d=0.1,format=rgba[src]']
            comp={'match_name':'AE.ADBE Venetian Blinds','properties':[
                {'index':0,'value':completion},{'index':1,'value':90},{'index':2,'value':16}]}
            out=r.apply_venetian_blinds('src',comp,filters,'test','test',0,1)
            filters.append(f'[{out}]format=rgba,alphaextract[out]')
            raw=subprocess.run(['ffmpeg','-v','error','-filter_complex_threads','2',
                '-filter_complex',';'.join(filters),'-map','[out]','-frames:v','1',
                '-f','rawvideo','-pix_fmt','gray','-'],capture_output=True,check=True).stdout
            self.assertAlmostEqual(np.frombuffer(raw,np.uint8).mean()/255,expected,delta=.08)

    def test_mirror_fills_border_of_tall_nested_canvas(self):
        r=renderer();filters=['color=white:s=64x64:d=0.1,format=rgba[src]']
        comp={'index':2,'match_name':'AE.ADBE Mirror','properties':[
            {'index':0,'value':[1,0]},{'index':1,'value':-90}]}
        out,w,h,_=r.apply_effect_stack('src',{'components':[comp]},filters,'test','test',0,64,64,64,192,.1,1)
        filters.append(f'[{out}]format=rgba,alphaextract[out]')
        raw=subprocess.run(['ffmpeg','-v','error','-filter_complex_threads','2',
            '-filter_complex',';'.join(filters),'-map','[out]','-frames:v','1',
            '-f','rawvideo','-pix_fmt','gray','-'],capture_output=True,check=True).stdout
        a=np.frombuffer(raw,np.uint8).reshape(192,64)
        self.assertGreater(a[2:126].mean(),250)
        self.assertLess(a[130:].mean(),1)

    def test_directional_blur_preserves_cardinal_axis(self):
        for direction, expected in [(0,'sigma=0.01:sigmaV=3'),(90,'sigma=3:sigmaV=0.01')]:
            r=renderer();r.proxy_scale=1;filters=[]
            comp={'match_name':'AE.ADBE Motion Blur','properties':[
                {'index':0,'value':direction},{'index':1,'value':10}]}
            r.apply_motion_blur('src',comp,filters,'test','test',0)
            self.assertIn(expected,filters[0])

if __name__ == '__main__': unittest.main()

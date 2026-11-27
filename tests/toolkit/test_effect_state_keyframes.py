"""Tool -> canonical state -> FFmpeg regression tests for animated effects."""
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from ffmpeg_online_rl_env import RenderablePremiereState
from test_ffmpeg_online_rl_env import sample_state


class EffectStateKeyframesTest(unittest.TestCase):
    def setUp(self):
        self.state = RenderablePremiereState(sample_state(), empty=True)
        self.state.apply_call({'tool': 'insert_graphic_clip', 'args': {
            'clipAlias': 'clip:text', 'sequenceAlias': 'sequence:seq1',
            'trackIndex': 0, 'startTimeSeconds': 0, 'durationSeconds': 1}})

    def effect(self, tool, args):
        call = {'tool': tool, 'args': dict(args, clipAlias='clip:text', componentAlias='component:fx')}
        original = copy.deepcopy(call)
        self.assertTrue(self.state.apply_call(call))
        self.assertEqual(call, original)
        return self.state.components_by_alias['component:fx']

    def test_inline_keyframes_keep_canonical_indexes_regardless_of_order(self):
        comp = self.effect('apply_wave_warp_effect', {
            'phase': 0, 'waveWidth': 100, 'waveType': 0,
            'waveHeight': {'timeSeconds': [0, .9], 'values': [10, 0], 'interpolation': 'linear'},
            'waveSpeed': 0, 'direction': 0})
        props = {p['index']: p for p in comp['properties']}
        self.assertEqual(props[1]['display_name'], 'waveHeight')
        self.assertEqual([k['value'] for k in props[1]['keyframes']], [10, 0])
        self.assertEqual(props[1]['keyframes'][1]['time']['seconds'], .9)
        self.assertEqual(props[2]['value'], 100)
        self.assertEqual(props[6]['display_name'], 'phase')

    def test_animated_only_property_is_not_lost(self):
        comp = self.effect('apply_fast_blur_effect', {'blurDimensions': 1,
            'keyframesByProperty': {'blurriness': [
                {'timeSeconds': 0, 'value': 10}, {'timeSeconds': 1, 'value': 0}]}})
        self.assertEqual([p['index'] for p in comp['properties']], [0, 1])
        self.assertEqual(comp['properties'][0]['value'], 10)
        self.assertEqual(len(comp['properties'][0]['keyframes']), 2)

    def test_promoted_lens_properties_use_training_export_order(self):
        comp = self.effect('apply_lens_distortion_effect', {'horizontalPrismFx': 0,
            'curvature': {'timeSeconds': [0, 1], 'values': [-10, 0]}, 'fillColor': '#000000'})
        self.assertEqual([p['index'] for p in comp['properties']], [0, 4, 5])
        self.assertEqual(comp['properties'][0]['keyframes'][0]['value'], -10)

    def test_directional_alias_supports_inline_and_explicit_keyframes(self):
        for key in ('inline', 'explicit'):
            with self.subTest(key=key):
                args = {'blurDirection': 0}
                if key == 'inline':
                    args['blurriness'] = {'timeSeconds': [0, 1], 'values': [10, 0]}
                else:
                    args['keyframesByProperty'] = {'blurriness': [
                        {'timeSeconds': 0, 'value': 10}, {'timeSeconds': 1, 'value': 0}]}
                comp = self.effect('apply_directional_blur_effect', args)
                self.assertEqual(comp['match_name'], 'AE.ADBE Motion Blur')
                self.assertEqual([p['display_name'] for p in comp['properties']], ['direction', 'blurLength'])
                self.assertEqual(comp['properties'][1]['keyframes'][0]['value'], 10)

    def test_partial_static_wave_has_height_index_one(self):
        comp = self.effect('apply_wave_warp_effect', {'waveHeight': 30})
        self.assertEqual(comp['properties'][0]['index'], 1)

    def test_saved_unsupported_component_replay_replaces_in_place(self):
        from prproducer.replay_creative_effect_components import repair_state
        clip = self.state.clips_by_alias['clip:text']
        clip['components'].append({'component_alias': 'component:old',
            'match_name': 'ONLINE.UNSUPPORTED.apply_directional_blur_effect',
            'display_name': 'apply_directional_blur_effect', 'properties': []})
        original = copy.deepcopy(self.state.state)
        call = {'tool': 'apply_directional_blur_effect', 'args': {'clipAlias': 'clip:text',
            'blurriness': {'timeSeconds': [0, 1], 'values': [10, 0]}, 'blurDirection': 0}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'final_state.json').write_text(json.dumps(original))
            (root / 'step_0001').mkdir()
            (root / 'step_0001/tool_calls.json').write_text(json.dumps([call]))
            before, repaired, changes = repair_state(root)
            self.assertEqual(before, original)
            self.assertEqual(json.loads((root / 'final_state.json').read_text()), original)
        repaired_clip = repaired['project']['sequences'][0]['video_tracks'][0]['clips'][0]
        self.assertEqual(len(changes), 1)
        self.assertEqual(len(repaired_clip['components']), len(clip['components']))
        self.assertEqual(repaired_clip['components'][-1]['match_name'], 'AE.ADBE Motion Blur')
        expected = copy.deepcopy(original)
        expected['project']['sequences'][0]['video_tracks'][0]['clips'][0]['components'][-1] = changes[0]['after']
        self.assertEqual(repaired, expected)

    def test_other_animated_effects_keep_fixed_indexes(self):
        for tool, name, index in [
            ('apply_gaussian_blur_effect', 'blurriness', 0),
            ('apply_turbulent_displace_effect', 'amount', 1),
            ('apply_turbulent_displace_effect', 'evolution', 5),
            ('apply_roughen_edges_effect', 'edgeType', 0),
        ]:
            with self.subTest(tool=tool, name=name):
                comp = self.effect(tool, {name: {'timeSeconds': [0, 1], 'values': [10, 0]}})
                self.assertEqual(comp['properties'][0]['index'], index)
                self.assertEqual([f['value'] for f in comp['properties'][0]['keyframes']], [10, 0])

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg required')
    def test_directional_alias_pixels_blur_then_recover(self):
        import numpy as np
        from test_renderer_fancy_effects import RECT, render, renderer
        comp = self.effect('apply_directional_blur_effect', {'blurDirection': 0,
            'blurriness': {'timeSeconds': [0, .9], 'values': [10, 0]}})
        actual = render(renderer(), RECT, 'motion_blur', comp)
        flat = copy.deepcopy(comp)
        flat['properties'][1] = {'index': 1, 'display_name': 'blurLength', 'value': 0}
        expected = render(renderer(), RECT, 'motion_blur', flat)
        self.assertGreater(np.abs(actual[0].astype(float) - expected[0]).sum(), 0)
        np.testing.assert_array_equal(actual[-1], expected[-1])

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg required')
    def test_actual_wave_pixels_deform_then_recover(self):
        import numpy as np
        from test_renderer_fancy_effects import RECT, render, renderer
        comp = self.effect('apply_wave_warp_effect', {
            'waveType': 0, 'waveHeight': {'timeSeconds': [0, .9], 'values': [10, 0]},
            'waveWidth': 24, 'direction': 0, 'waveSpeed': 0, 'phase': 0})
        actual = render(renderer(), RECT, 'wave_warp', comp)
        flat = copy.deepcopy(comp)
        flat['properties'][1] = {'index': 1, 'display_name': 'waveHeight', 'value': 0}
        expected = render(renderer(), RECT, 'wave_warp', flat)
        self.assertGreater(np.abs(actual[0].astype(float) - expected[0]).sum(), 0)
        np.testing.assert_array_equal(actual[-1], expected[-1])


if __name__ == '__main__':
    unittest.main()

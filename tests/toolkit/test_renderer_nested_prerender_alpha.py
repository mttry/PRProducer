"""Flattened nested-sequence prerenders must composite over transparency."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
import render_premiere_state_with_ffmpeg as r


class NestedPrerenderAlphaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.prerender = root / 'sequence-000f4265.base.raw.mp4'
        self.footage = root / 'Footage_01.mp4'
        for path in (self.prerender, self.footage):
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                            'color=c=black:s=64x36:r=8:d=1', '-c:v', 'libx264',
                            '-pix_fmt', 'yuv420p', str(path)], check=True, timeout=60)
        self.alpha = root / 'sequence-000f9999.base.raw.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                        'color=c=black@0:s=64x36:r=8:d=1', '-c:v', 'qtrle',
                        '-pix_fmt', 'argb', str(self.alpha.with_suffix('.mov'))],
                       check=True, timeout=60)
        self.alpha = self.alpha.with_suffix('.mov')
        self.renderer = object.__new__(r.PremiereRenderer)
        self.renderer.args = Mock(ffmpeg='ffmpeg', ffprobe='ffprobe',
                                  empty_nested_prerender_transparent=True)
        self.renderer.warn = Mock()
        self.renderer.media_probe = {}
        self.renderer.is_adjustment_layer_clip = Mock(return_value=False)
        self.renderer.resolve_video_track_reference = Mock(return_value=None)
        self.seq = {'name': 'S', 'video_tracks': [
            {'index': 0, 'clips': [{'name': 'background'}]},
            {'index': 1, 'clips': [{'name': 'nested text'}]},
        ]}

    def tearDown(self):
        self.temp.cleanup()

    def check(self, media, track_index=1, is_still=False, intentional=False):
        return self.renderer.nested_prerender_needs_alpha(
            self.seq, track_index, {'name': 'c'}, media, is_still, 'loc', intentional)

    def test_alpha_is_restored_for_a_sequence_prerender(self):
        self.assertTrue(self.check(self.prerender))
        self.assertEqual(self.renderer.warn.call_args.args[0],
                         'flattened_nested_prerender_alpha_restored')

    def test_other_sources_are_untouched(self):
        self.assertFalse(self.check(self.footage), 'ordinary footage keeps its black')
        self.assertFalse(self.check(self.alpha), 'a source with alpha needs no rewrite')
        self.assertFalse(self.check(self.prerender, is_still=True))
        self.assertFalse(self.check(self.prerender, intentional=True))

    def test_luma_matte_providers_keep_their_black(self):
        matte = {'match_name': 'AE.ADBE Legacy Key Track Matte', 'properties': [
            {'index': 0, 'value': 1, 'value_semantics': 'zero_based_track_index'},
            {'index': 1, 'value': 1}, {'index': 2, 'value': False}]}
        self.seq['video_tracks'].append(
            {'index': 2, 'clips': [{'name': 'consumer', 'components': [matte]}]})
        self.assertFalse(self.check(self.prerender))

    def test_alpha_matte_providers_need_their_alpha_back(self):
        """An alpha matte reads only alpha, so an alpha-less source masks nothing."""
        matte = {'match_name': 'AE.ADBE Legacy Key Track Matte', 'properties': [
            {'index': 0, 'value': 1, 'value_semantics': 'zero_based_track_index'},
            {'index': 1, 'value': 0}, {'index': 2, 'value': False}]}
        self.seq['video_tracks'].append(
            {'index': 2, 'clips': [{'name': 'consumer', 'components': [matte]}]})
        self.assertTrue(self.check(self.prerender))

    def test_opt_out_flag_disables_the_rewrite(self):
        self.renderer.args.empty_nested_prerender_transparent = False
        self.assertFalse(self.check(self.prerender))


if __name__ == '__main__':
    unittest.main()

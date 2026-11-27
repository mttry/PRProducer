"""Empty alpha-less nested prerenders must not occlude lower tracks."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
import render_premiere_state_with_ffmpeg as r


def encode(path, source, seconds=1.0, fps=8):
    spec = source if '=s=' in source or ':s=' in source else f'{source}:s=64x36:r={fps}:d={seconds}'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', spec,
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(path)], check=True, timeout=60)
    return path


class UniformBlackTests(unittest.TestCase):
    def renderer(self):
        value = object.__new__(r.PremiereRenderer)
        value.args = Mock(ffmpeg='ffmpeg', ffprobe='ffprobe')
        return value

    def test_detects_empty_black_and_keeps_real_content_opaque(self):
        with tempfile.TemporaryDirectory() as root:
            black = encode(Path(root) / 'black.mp4', 'color=c=black')
            content = encode(Path(root) / 'content.mp4', 'testsrc2=s=64x36:r=8:d=1.0')
            # A clip that is black only at its start must stay opaque.
            partial = Path(root) / 'partial.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                            'color=c=black:s=64x36:r=8:d=0.5', '-f', 'lavfi', '-i',
                            'color=c=white:s=64x36:r=8:d=0.5', '-filter_complex',
                            '[0:v][1:v]concat=n=2:v=1', '-c:v', 'libx264', '-pix_fmt',
                            'yuv420p', str(partial)], check=True, timeout=60)
            renderer = self.renderer()
            self.assertTrue(renderer.video_is_uniformly_black(black, 1.0))
            self.assertFalse(renderer.video_is_uniformly_black(content, 1.0))
            self.assertFalse(renderer.video_is_uniformly_black(partial, 1.0))
            # The probe is cached per path, not recomputed per clip.
            self.assertIn(str(black), renderer._uniform_black_cache)


class MatteReferenceTests(unittest.TestCase):
    def test_matte_providers_are_reported_and_excluded_from_the_fix(self):
        renderer = object.__new__(r.PremiereRenderer)
        renderer.warn = Mock()
        renderer.resolve_video_track_reference = Mock(return_value=None)
        matte = {'match_name': 'AE.ADBE Legacy Key Track Matte', 'properties': [
            {'index': 0, 'value': 0, 'value_semantics': 'zero_based_track_index'},
            {'index': 1, 'value': 0}, {'index': 2, 'value': False}]}
        seq = {'name': 'S', 'video_tracks': [
            {'index': 0, 'clips': [{'name': 'matte source'}]},
            {'index': 1, 'clips': [{'name': 'consumer', 'components': [matte]}]},
        ]}
        self.assertEqual(renderer.matte_referenced_tracks(seq), {0})


if __name__ == '__main__':
    unittest.main()

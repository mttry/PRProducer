import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from asset_library.background_crop import prepare_background
from prproducer.creative_visual_selection import select_visual_assets
from test_creative_visual_selection import decision


class BackgroundCropTest(unittest.TestCase):
    def test_matching_video_reuses_original_bytes_audio_and_timing_without_transcoding(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'matching.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                'testsrc2=s=160x90:r=12:d=1', '-f', 'lavfi', '-i',
                'sine=frequency=440:duration=1', '-vf', 'setsar=1',
                '-c:v', 'libx264', '-threads', '1', '-c:a', 'aac', '-shortest', str(source)], check=True)
            before = source.read_bytes()
            with patch('asset_library.background_crop.subprocess.run', wraps=subprocess.run) as run:
                result = prepare_background({'path': str(source)}, 'video', 160, 90, root / 'crop')
            self.assertFalse(any(call.args[0][0] == 'ffmpeg' for call in run.call_args_list))
            self.assertEqual(Path(result['path']), source)
            self.assertEqual(Path(result['path']).read_bytes(), before)
            self.assertEqual(result['background_crop']['operation'], 'reuse_matching_background')

    def test_matching_dimensions_with_anamorphic_pixels_still_transcodes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'anamorphic.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                'testsrc2=s=160x90:r=12:d=1', '-vf', 'setsar=2',
                '-c:v', 'libx264', '-threads', '1', str(source)], check=True)
            result = prepare_background({'path': str(source)}, 'video', 160, 90, root / 'crop')
            self.assertNotEqual(Path(result['path']), source)
            metadata = json.loads(subprocess.check_output(['ffprobe', '-v', 'error',
                '-show_streams', '-of', 'json', result['path']]))
            self.assertEqual(metadata['streams'][0]['sample_aspect_ratio'], '1:1')

    def test_matching_dimensions_with_rotation_still_transcodes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base, source = root / 'base.mp4', root / 'rotated.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                'testsrc2=s=160x90:r=12:d=1', '-c:v', 'libx264', '-threads', '1', str(base)], check=True)
            subprocess.run(['ffmpeg', '-v', 'error', '-i', str(base), '-c', 'copy',
                '-metadata:s:v:0', 'rotate=90', str(source)], check=True)
            metadata = json.loads(subprocess.check_output(['ffprobe', '-v', 'error',
                '-show_streams', '-of', 'json', str(source)]))
            self.assertTrue(any(abs(float(s.get('rotation', 0))) == 90
                                for s in metadata['streams'][0].get('side_data_list', [])))
            result = prepare_background({'path': str(source)}, 'video', 160, 90, root / 'crop')
            self.assertNotEqual(Path(result['path']), source)

    def test_image_center_crop_preserves_source(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            source = root / 'square.png'
            image = Image.new('RGB', (100, 100), 'red')
            for x in range(100):
                for y in range(25, 75):
                    image.putpixel((x, y), (0, 255, 0))
            image.save(source)
            before = source.read_bytes()
            result = prepare_background({'path': str(source), 'caption': 'old'}, 'image', 100, 50, root / 'crop')
            with Image.open(result['path']) as cropped:
                self.assertEqual(cropped.size, (100, 50))
                self.assertEqual(cropped.getpixel((50, 25)), (0, 255, 0, 255))
            self.assertEqual(source.read_bytes(), before)
            self.assertNotIn('caption', result)
            self.assertEqual(result['background_crop']['original_path'], str(source))

    def test_review_and_selected_result_use_prepared_background(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            source = root / 'square.png'
            Image.new('RGB', (100, 100), 'gold').save(source)
            item = {'type': 'image', 'composition_role': 'background', 'asset_order': 1,
                    '_fulfillment': {'mode': 'retrieve', 'local': [{'path': str(source)}]}}
            def review(item, candidates, context, directory):
                with Image.open(candidates[0]['path']) as image:
                    self.assertEqual(image.size, (160, 90))
                return decision(), []
            with patch('prproducer.creative_visual_selection.review_candidates', side_effect=review), patch(
                    'prproducer.creative_visual_selection.select_assets'):
                select_visual_assets({'sequences': [{'sequence_id': 'intro', 'assets': [item]}]},
                    root / 'assets', 'db', context={'output': {'width': 160, 'height': 90}})
            self.assertIn('background_crop', item['_fulfillment']['result'])

    def test_foreground_is_not_cropped(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            source = root / 'logo.png'
            Image.new('RGB', (100, 100)).save(source)
            item = {'type': 'image', 'composition_role': 'foreground', 'asset_order': 1,
                    '_fulfillment': {'mode': 'retrieve', 'local': [{'path': str(source)}]}}
            with patch('prproducer.creative_visual_selection.review_candidates', return_value=(decision(), [])), patch(
                    'prproducer.creative_visual_selection.select_assets'), patch(
                    'asset_library.background_crop.prepare_background') as crop:
                select_visual_assets({'sequences': [{'sequence_id': 'intro', 'assets': [item]}]}, root, 'db')
                crop.assert_not_called()

    def test_video_keeps_frames_duration_and_audio(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            source = root / 'square.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                'color=red:s=100x100:r=12:d=1', '-f', 'lavfi', '-i',
                'sine=frequency=440:duration=1', '-c:v', 'libx264', '-threads', '1',
                '-c:a', 'aac', '-shortest', str(source)], check=True)
            result = prepare_background({'path': str(source)}, 'video', 160, 90, root / 'crop')
            def probe(path):
                return json.loads(subprocess.check_output(['ffprobe', '-v', 'error',
                    '-show_streams', '-show_format', '-of', 'json', str(path)]))
            before, after = probe(source), probe(result['path'])
            video = next(s for s in after['streams'] if s['codec_type'] == 'video')
            original = next(s for s in before['streams'] if s['codec_type'] == 'video')
            self.assertEqual((video['width'], video['height']), (160, 90))
            self.assertEqual(video['nb_frames'], original['nb_frames'])
            self.assertEqual(video['r_frame_rate'], original['r_frame_rate'])
            self.assertAlmostEqual(float(video['duration']), float(original['duration']), places=2)
            self.assertTrue(any(s['codec_type'] == 'audio' for s in after['streams']))


if __name__ == '__main__':
    unittest.main()

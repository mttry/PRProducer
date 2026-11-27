import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from asset_library.video_matting import cutout_file, needs_cutout, probe, read_frame
from prproducer.creative_server_orchestrator import prepare_assets


class VideoMattingTest(unittest.TestCase):
    def test_only_review_requested_foreground_video_is_segmented(self):
        item = {'type': 'video', 'composition_role': 'foreground',
                '_fulfillment': {'result': {'cutout_decision': {'needs_cutout': True}}}}
        self.assertTrue(needs_cutout(item))
        self.assertFalse(needs_cutout({**item, 'composition_role': 'background'}))
        self.assertFalse(needs_cutout({**item, 'composition_role': 'effect'}))
        self.assertFalse(needs_cutout({**item, 'type': 'image'}))
        with self.assertRaises(ValueError):
            needs_cutout({'type': 'video', 'composition_role': 'foreground'})
        with self.assertRaises(ValueError):
            needs_cutout({**item, 'asset_class': 'mask'})

    def test_read_frame_rejects_partial_frame(self):
        self.assertEqual(read_frame(io.BytesIO(b'123'), 3), b'123')
        self.assertIsNone(read_frame(io.BytesIO(b''), 3))
        with self.assertRaises(ValueError):
            read_frame(io.BytesIO(b'12'), 3)

    def test_encoder_preserves_frames_dimensions_rate_audio_and_alpha(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / 'source.mov', root / 'cutout.mov'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                'color=red:s=32x24:r=30000/1001', '-f', 'lavfi', '-i',
                'sine=frequency=440:sample_rate=48000', '-t', '0.3',
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-threads', '1',
                '-c:a', 'aac', str(source)], check=True)
            original = source.read_bytes()
            def segment(frame):
                output = frame.convert('RGBA')
                output.putalpha(Image.new('L', frame.size, 0))
                output.putpixel((16, 12), (255, 0, 0, 128))
                return output
            report = cutout_file(source, target, segment=segment)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(probe(source)['nb_read_frames'], probe(target)['nb_read_frames'])
            self.assertEqual(probe(source)['r_frame_rate'], probe(target)['r_frame_rate'])
            self.assertEqual((report['width'], report['height']), (32, 24))
            self.assertTrue(report['alpha_validation']['usable'])
            audio = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams',
                'a', '-show_entries', 'stream=codec_name', '-of', 'csv=p=0', str(target)])
            self.assertIn(b'aac', audio)
            reused = cutout_file(target, root / 'unused.mov', segment=segment)
            self.assertEqual(reused['mode'], 'existing_alpha')
            self.assertFalse((root / 'unused.mov').exists())

    def test_caption_and_editor_receive_prepared_video(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw, cutout = root / 'raw.mov', root / 'cutout.mov'
            steps = [{'source': {'type': 'video', '_fulfillment': {
                'video_postprocessing': {'alpha_validation': {'usable': True}}}}}]
            with patch('prproducer.creative_server_orchestrator.media_source', return_value=(raw, {})), \
                 patch('asset_library.video_matting.prepare_video', return_value=cutout) as matting, \
                 patch('prproducer.creative_caption_input.visual_caption', return_value='Tree') as caption:
                prepared, _ = prepare_assets(steps, root, root)
            matting.assert_called_once()
            self.assertEqual(caption.call_args.args[0], cutout)
            self.assertEqual(prepared[0]['path'], str(cutout))
            self.assertIn('Measured alpha evidence:', prepared[0]['caption'])


if __name__ == '__main__':
    unittest.main()

import tempfile
import unittest
from pathlib import Path
import subprocess

from PIL import Image

from asset_library.alpha_validation import inspect_alpha, require_effect_alpha
from asset_library.image_matting import needs_cutout
from prproducer.creative_visual_selection import validate_review
from test_creative_visual_selection import decision


class AlphaCutoutTest(unittest.TestCase):
    def test_image_pixels_not_rgba_label(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            source = root / 'effect.png'
            for alpha in (0, 255):
                Image.new('RGBA', (8, 8), (255, 0, 0, alpha)).save(source)
                self.assertFalse(inspect_alpha(source, 'image')['usable'])
                with self.assertRaises(ValueError):
                    require_effect_alpha(source, 'image', root)
            image = Image.new('RGBA', (8, 8), (255, 0, 0, 0))
            image.putpixel((4, 4), (255, 0, 0, 255))
            image.save(source)
            self.assertTrue(require_effect_alpha(source, 'image', root)['usable'])

    def test_full_video_alpha_decode(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            image = Image.new('RGBA', (8, 8), (0, 0, 0, 0))
            image.putpixel((4, 4), (255, 0, 0, 255))
            image.save(root / 'source.png')
            subprocess.run(['ffmpeg', '-v', 'error', '-loop', '1', '-i', str(root / 'source.png'),
                '-t', '0.5', '-r', '4', '-c:v', 'qtrle', '-pix_fmt', 'argb',
                '-threads', '1', str(root / 'alpha.mov')], check=True)
            self.assertTrue(inspect_alpha(root / 'alpha.mov', 'video')['usable'])
            subprocess.run(['ffmpeg', '-v', 'error', '-i', str(root / 'alpha.mov'),
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-threads', '1',
                str(root / 'opaque.mp4')], check=True)
            self.assertFalse(inspect_alpha(root / 'opaque.mp4', 'video')['usable'])

    def test_foreground_decision_controls_cutout_not_keywords(self):
        item = {'type': 'image', 'composition_role': 'foreground', 'function': 'tree',
                '_fulfillment': {'result': {'cutout_decision': {'needs_cutout': True}}}}
        self.assertTrue(needs_cutout(item))
        item['_fulfillment']['result']['cutout_decision']['needs_cutout'] = False
        self.assertFalse(needs_cutout(item))
        item['composition_role'] = 'background'
        item['function'] = 'logo isolated on background'
        self.assertFalse(needs_cutout(item))
        item['composition_role'] = 'effect'
        self.assertFalse(needs_cutout(item))

    def test_missing_foreground_decision_errors(self):
        with self.assertRaises(ValueError):
            needs_cutout({'type': 'image', 'composition_role': 'foreground'})
        value = decision()
        del value['candidates'][0]['needs_cutout']
        with self.assertRaises(ValueError):
            validate_review(value, 1, {'type': 'image', 'composition_role': 'foreground'})

    def test_alpha_gate_overrides_model_acceptance(self):
        value = decision()
        result = validate_review(value, 1, {'type': 'image', 'composition_role': 'effect'},
            [{'metadata': {'alpha_validation': {'usable': False}}}])
        self.assertIsNone(result['selected_index'])
        self.assertFalse(result['candidates'][0]['acceptable'])

    def test_video_cutout_required_is_allowed(self):
        value = decision()
        value['candidates'][0]['needs_cutout'] = True
        self.assertEqual(validate_review(value, 1,
            {'type': 'video', 'composition_role': 'foreground'})['selected_index'], 0)


if __name__ == '__main__':
    unittest.main()

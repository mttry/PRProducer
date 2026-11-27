"""A background's project ratio survives generation and review retries."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image

from prproducer.creative_visual_selection import select_visual_assets


class BackgroundGenerationRatioTest(unittest.TestCase):
    def test_background_uses_canvas_ratio_in_both_generation_rounds(self):
        with tempfile.TemporaryDirectory() as temp:
            assets = Path(temp) / 'assets'
            assets.mkdir()
            old = assets / 'visual_finale_1_gen1.png'
            Image.new('RGB', (80, 80), 'red').save(old)
            original = old.read_bytes()
            item = {'type': 'image', 'composition_role': 'background', 'asset_order': 1,
                    'prompt': 'Cream background with a whole bottle',
                    '_fulfillment': {'mode': 'generate'}}
            plan = {'sequences': [{'sequence_id': 'finale', 'assets': [item]}]}
            calls = []

            def generate(prompt, **options):
                calls.append(copy.deepcopy(options))
                path = Path(options['out_path'])
                Image.new('RGB', (160, 90), 'ivory').save(path)
                return {'path': str(path), 'model': options['model']}

            decisions = [({'selected_index': None, 'reason': 'Improve bottle',
                           'improved_generation_prompt': 'Better background'}, []),
                         ({'selected_index': 0, 'candidates': [{'candidate_index': 0}],
                           'reason': 'Whole bottle visible'}, [])]
            with patch('generate.generate_image', side_effect=generate), \
                    patch('prproducer.creative_visual_selection.review_candidates', side_effect=decisions), \
                    patch('prproducer.creative_visual_selection.select_assets'):
                select_visual_assets(plan, assets, 'unused', do_generate=True, acquisition_only=True,
                                     context={'output': {'width': 1920, 'height': 1080}})
            self.assertEqual([c.get('aspect_ratio') for c in calls], ['16:9', '16:9'])
            self.assertEqual(old.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()

import copy
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from prproducer import creative_composite as composite


class TypographyColourNameTest(unittest.TestCase):
    def test_a_hyphenated_colour_name_parses_and_normalises(self):
        """A near-black title is a black title: the name is a gloss, the hex is what applies."""
        from semantic_case_annotation.add_text_font_color_to_plan import normalize_function
        function, error = normalize_function(
            'Shows the heading. Set in a medium sans-serif typeface, near-black (#05080B).',
            ['medium sans-serif'])
        self.assertIsNone(error)
        self.assertTrue(function.endswith('Set in a medium sans-serif typeface, black (#05080B).'))

    def test_a_missing_colour_name_is_still_rejected(self):
        from semantic_case_annotation.add_text_font_color_to_plan import normalize_function
        _, error = normalize_function(
            'Shows the heading. Set in a medium sans-serif typeface, (#05080B).', ['medium sans-serif'])
        self.assertIsNotNone(error)


class TitleContrastTest(unittest.TestCase):
    def test_content_color_may_change_without_changing_shared_font_style(self):
        style = {'title_style': 'medium sans-serif', 'title_color': '#18323A',
                 'brand_style': 'black sans-serif', 'brand_color': '#18323A', 'title_region': 'upper-left'}
        scene = {'scene_role': 'content', 'assets': [
            {'asset_order': 1, 'type': 'video', 'composition_role': 'background'},
            {'asset_order': 2, 'type': 'text', 'composition_role': 'text'}]}
        rows = [{'asset_order': i, 'function': 'Displays this element.',
                 'temporal_placement': 'Holds throughout.', 'spatial_layout': 'Fills the canvas.',
                 'clip_relations': 'Above the backdrop.', 'effect_behavior': 'None'} for i in (1, 2)]
        rows[1]['function'] = "Displays the title. Set in a medium sans-serif typeface, white (#FFFFFF)."
        rows[1]['spatial_layout'] = 'In the upper-left area of the frame, with a broad horizontal and short vertical extent.'
        check = composite.scene_validator(scene, style, 1)
        self.assertEqual(check(rows), [])
        mixed_check = composite.scene_validator(scene, style, 1,
                                                title_contrast={'mixed_luminance': True})
        self.assertTrue(mixed_check(rows))
        rows[1]['effect_behavior'] = 'A subtle black Drop Shadow keeps the original lettering readable.'
        self.assertEqual(mixed_check(rows), [])
        rows[1]['function'] = 'Displays the title. Set in a script typeface, white (#FFFFFF).'
        self.assertTrue(check(rows))

    def test_recoloring_only_changes_text_color_shadow_and_overall_caption(self):
        from prproducer.creative_title_contrast import apply_choice, validate_choice
        scene = {'sequence_target': 'A teal title over water.', 'assets': [
            {'asset_order': 1, 'type': 'video', 'path': 'immutable.mp4'},
            {'asset_order': 2, 'type': 'text', 'text_content': 'Sunlit Shores',
             'function': 'Displays the title. Set in a medium sans-serif typeface, dark teal (#18323A).',
             'temporal_placement': 'Holds.', 'spatial_layout': 'Upper left.',
             'clip_relations': 'Above the footage.',
             'effect_behavior': 'None beyond the described reveal; the lettering stays fully opaque.'}]}
        original = copy.deepcopy(scene)
        response = {'sequence_target': 'A white title with a light dark shadow over water.',
                    'titles': [{'asset_order': 2, 'fill_color': '#FFFFFF', 'protection': 'dark_shadow',
                                'function': 'Displays the title. Set in a medium sans-serif typeface, white (#FFFFFF).',
                                'effect_behavior': 'The lettering stays fully opaque with a subtle black Drop Shadow.'}]}
        self.assertEqual(validate_choice(response, scene, {'mixed_luminance': True}), [])
        bad = copy.deepcopy(response); bad['titles'][0]['protection'] = 'none'
        self.assertTrue(validate_choice(bad, scene, {'mixed_luminance': True}))
        bad = copy.deepcopy(response); bad['titles'][0]['fill_color'] = '#000000'
        self.assertTrue(validate_choice(bad, scene, {'mixed_luminance': True}))
        bad = copy.deepcopy(response); bad['titles'][0]['effect_behavior'] = 'Fully opaque.'
        self.assertTrue(validate_choice(bad, scene, {'mixed_luminance': True}))
        apply_choice(scene, response)
        self.assertEqual(scene['assets'][0], original['assets'][0])
        for key in ('temporal_placement', 'spatial_layout', 'clip_relations', 'text_content'):
            self.assertEqual(scene['assets'][1][key], original['assets'][1][key])
        self.assertEqual(scene['assets'][1]['function'], response['titles'][0]['function'])
        self.assertEqual(scene['assets'][1]['effect_behavior'], response['titles'][0]['effect_behavior'])

    def test_background_samples_detect_dark_and_bright_title_span(self):
        import numpy as np
        from PIL import Image
        from prproducer.creative_title_contrast import background_evidence
        pixels = np.zeros((108, 192, 3), dtype=np.uint8); pixels[:, 80:] = 255
        with tempfile.TemporaryDirectory(prefix='title-evidence-', dir='/data') as tmp:
            root = Path(tmp); source = root/'source.mp4'; source.write_bytes(b'unchanged-source')
            with patch('prproducer.media_frame.media_frame', return_value=Image.fromarray(pixels)) as frames:
                evidence = background_evidence(source, 'upper-left', root)
                self.assertTrue(evidence['mixed_luminance'])
                self.assertEqual(frames.call_count, 3)
                self.assertEqual(background_evidence(source, 'upper-left', root), evidence)
                self.assertEqual(frames.call_count, 3)


if __name__ == '__main__': unittest.main()

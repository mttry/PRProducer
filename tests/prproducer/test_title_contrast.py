import copy
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from prproducer import creative_composite as composite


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
        rows[1]['spatial_layout'] = composite.TITLE_REGIONS['upper-left'] + '. ' + composite.TITLE_EXTENT
        check = composite.scene_validator(scene, {'entrance': [], 'exit': []}, style, 1)
        self.assertEqual(check(rows), [])
        mixed_check = composite.scene_validator(scene, {'entrance': [], 'exit': []}, style, 1,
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
                    'titles': [{'asset_order': 2, 'fill_color': '#FFFFFF', 'protection': 'dark_shadow'}]}
        self.assertEqual(validate_choice(response, scene, {'mixed_luminance': True}), [])
        bad = copy.deepcopy(response); bad['titles'][0]['protection'] = 'none'
        self.assertTrue(validate_choice(bad, scene, {'mixed_luminance': True}))
        apply_choice(scene, response)
        self.assertEqual(scene['assets'][0], original['assets'][0])
        for key in ('temporal_placement', 'spatial_layout', 'clip_relations', 'text_content'):
            self.assertEqual(scene['assets'][1][key], original['assets'][1][key])
        self.assertTrue(scene['assets'][1]['function'].endswith('white (#FFFFFF).'))
        self.assertIn('Drop Shadow', scene['assets'][1]['effect_behavior'])
        self.assertIn('fully opaque', scene['assets'][1]['effect_behavior'])
        self.assertNotIn('None beyond', scene['assets'][1]['effect_behavior'])

    def test_background_samples_detect_dark_and_bright_title_span(self):
        import numpy as np
        from PIL import Image
        from prproducer.creative_title_contrast import background_evidence
        pixels = np.zeros((108, 192, 3), dtype=np.uint8); pixels[:, 80:] = 255
        with tempfile.TemporaryDirectory(prefix='title-evidence-', dir='/data') as tmp:
            root = Path(tmp); source = root/'source.mp4'; source.write_bytes(b'unchanged-source')
            with patch('prproducer.creative_art_finale.media_frame', return_value=Image.fromarray(pixels)) as frames:
                evidence = background_evidence(source, 'upper-left', root)
                self.assertTrue(evidence['mixed_luminance'])
                self.assertEqual(frames.call_count, 3)
                self.assertEqual(background_evidence(source, 'upper-left', root), evidence)
                self.assertEqual(frames.call_count, 3)

    def test_executor_does_not_replace_scene_color_with_average_brightness_choice(self):
        from prproducer import creative_entrance_keyframes as entrance
        source = {'type':'text','effect_behavior':'A subtle black Drop Shadow.',
                  '_title_contrast':{'version':'scene-title-contrast-v1','fill_color':'#F4EFE3','has_shadow':True}}
        scene = {'sequence_id':'s','scene_role':'content','assets':[source]}
        calls = [{'tool':'insert_graphic_clip','args':{'clipAlias':'clip:c','startTimeSeconds':0,
            'endTimeSeconds':3.7,'sourceInSeconds':3600,'sourceOutSeconds':3603.7,'durationSeconds':3.7}},
            {'tool':'add_graphic_text_layer','args':{'clipAlias':'clip:c','position':[.5,.4],
                'size':[.7,.1],'textDocument':{'text':'Title','fillColor':'#F4EFE3'}}}]
        def contrast(calls,clock,video,palette,recolour=True):
            if recolour:calls[1]['args']['textDocument']['fillColor']='#18323A'
            return {'action':'kept' if not recolour else 'recoloured'}
        with patch.object(entrance,'recipe_for',return_value=(None,scene)), \
                patch.object(entrance,'fix_text_contrast',side_effect=contrast):
            actual,receipt=entrance.rewrite_step(calls,plan={'film_style':{'palette':['#18323A']}},
                step={'sequence_id':'s','source':source},case_id='comp_02',observation='frame.mp4')
        self.assertEqual(actual[1]['args']['textDocument']['fillColor'],'#F4EFE3')


if __name__ == '__main__': unittest.main()

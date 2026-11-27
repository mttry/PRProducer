import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prproducer.creative_server_orchestrator import preallocate_tracks, prepare_assets


class CreativeAssetPreparationTest(unittest.TestCase):
    def test_measured_alpha_reaches_editor_caption_without_rewriting_raw_annotation(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'cutout.png'
            image = Image.new('RGBA', (8, 8), (0, 128, 0, 0))
            image.putpixel((4, 4), (255, 215, 0, 255))
            image.save(source)
            steps = [{'source': {'type': 'image', '_fulfillment': {'result': {}}}}]
            with patch('prproducer.creative_server_orchestrator.media_source', return_value=(source, {})), \
                 patch('asset_library.image_matting.prepare_image', return_value=source), \
                 patch('prproducer.creative_caption_input.visual_caption', return_value='Gold subject on green background'):
                prepared, _ = prepare_assets(steps, root, root)
            self.assertIn('Measured alpha evidence:', prepared[0]['caption'])
            self.assertIn('not a visible background', prepared[0]['caption'])
            self.assertEqual(steps[0]['source']['_fulfillment']['result']['caption'], prepared[0]['caption'])

    def test_tracks_include_empty_slots_for_every_material(self):
        sequence = {"video_tracks": [], "audio_tracks": []}
        preallocate_tracks(sequence, [{"type": kind} for kind in
                                    ("video", "image", "text", "video", "audio")])
        self.assertEqual([track["index"] for track in sequence["video_tracks"]], list(range(4)))
        self.assertEqual(len(sequence["audio_tracks"]), 1)
        self.assertTrue(all(not track.get("clips") for key in sequence for track in sequence[key]))

    def test_captions_prepared_once_before_editing(self):
        kinds = ("video", "image", "audio", "text")
        steps = [{"source": {"type": kind, "text_content": "Hello"}} for kind in kinds]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            from PIL import Image
            Image.new('RGBA', (8, 8), (255, 0, 0, 128)).save(root / 'image.media', format='PNG')
            with patch('prproducer.creative_server_orchestrator.media_source',
                       side_effect=lambda item, directory: (root / (item['type'] + '.media'), {})), \
                 patch('asset_library.image_matting.prepare_image', side_effect=lambda item, path, directory: path), \
                 patch('prproducer.creative_caption_input.visual_caption', return_value='visual') as visual, \
                 patch('prproducer.creative_audio_caption_gemini.caption_audio',
                       return_value={'caption': {'overall_description': 'music'}}) as audio:
                prepared, audio_cache = prepare_assets(steps, root, root)
            self.assertEqual(visual.call_count, 2)
            self.assertEqual(audio.call_count, 1)
            self.assertEqual(len(prepared), 4)
            self.assertIn(str(root / 'audio.media'), audio_cache)
            self.assertEqual(prepared[3]['caption'], 'Text graphic displaying exactly: Hello')
            self.assertEqual(len(json.loads((root / 'asset_captions.json').read_text())), 4)

    def test_prompt_conversion_preserves_preallocated_tracks(self):
        from self_forcing_dataset_utils import PromptRolloutState, compact_online_state_for_prompt
        sequence = {"name": "Intro", "project_item": {"node_id": "000f91000000"},
                    "video_tracks": [], "audio_tracks": []}
        preallocate_tracks(sequence, [{"type": "video"}, {"type": "text"}, {"type": "audio"}])
        state = {"project": {"root_item": {"node_id": "000f90000000", "children": []},
                             "sequences": [sequence]}}
        converted = compact_online_state_for_prompt(PromptRolloutState().project_state_for_prompt(state))
        current = converted['project']['sequences'][0]
        self.assertEqual(len(current['video_tracks']), 2)
        self.assertEqual(len(current['audio_tracks']), 1)

    def test_visual_annotation_uses_training_caption_entrypoint(self):
        from prproducer.creative_caption_input import visual_caption
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'image.png'
            source.touch()
            with patch('prproducer.creative_caption_input.sample_visual_media',
                       return_value=([source], {'sample_times_seconds': [0]})), \
                 patch('prproducer.creative_caption_input.caption_asset',
                       return_value=({'caption': {'caption': 'actual image'}}, None)) as training:
                self.assertEqual(visual_caption(source, 'image', root), 'actual image')
            self.assertEqual(training.call_args.args[0]['media_type'], 'image')
            self.assertEqual(training.call_args.kwargs['language'], 'en')


if __name__ == '__main__':
    unittest.main()

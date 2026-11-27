import unittest
import copy
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from check_ms_swift_training_data import compact_codec_issues
from export_selected_step_cot import augment


class CurrentStateComponentTests(unittest.TestCase):
    def test_current_named_component_and_inline_keyframes(self):
        state = {'components': [{'component': 'motion', 'properties': {
            'position': [0.5, 0.5], 'scale': {'timeSeconds': [0, 1], 'values': [100, 105]}}}]}
        self.assertEqual(compact_codec_issues(state, prompt_state=True), [])

    def test_named_component_does_not_hide_broken_keyframes(self):
        state = {'component': 'motion', 'properties': {
            'scale': {'timeSeconds': [0, 1], 'values': [100]}}}
        issues = compact_codec_issues(state, prompt_state=True)
        self.assertTrue(any(i['issue'] == 'time_value_length_mismatch' for i in issues))

    def test_legacy_property_map_still_requires_index(self):
        issues = compact_codec_issues({'properties': {'scale': 100}}, prompt_state=True)
        self.assertTrue(any(i['issue'] == 'invalid_property_key' for i in issues))


class CoTExportTests(unittest.TestCase):
    def test_existing_export_conversion_preserves_payload(self):
        from convert_step_cot_to_think import convert_row
        from export_selected_step_cot import OLD_GUIDANCE
        row = {'metadata': {'localIdMap': [], 'truncation': {'target': {'truncated': False}}},
               'images': ['test.png'], 'videos': [], 'messages': [
                   {'role': 'user', 'content': 'Return JSON only.\n' + OLD_GUIDANCE + '[{}]'},
                   {'role': 'assistant', 'content': json.dumps({
                       'cot': 'I will move it.\nThen crop.',
                       'ToolCalls': [{'tool': 'set_clip_motion', 'args': {'scale': 50}}]})}]}
        original = copy.deepcopy(row)
        result = convert_row(row)
        reasoning, answer = result['messages'][-1]['content'].split('\n</think>\n\n', 1)
        self.assertEqual(reasoning, '<think>\nI will move it.\nThen crop.')
        self.assertEqual(json.loads(answer), {'ToolCalls': json.loads(row['messages'][-1]['content'])['ToolCalls']})
        self.assertEqual(result['images'], row['images'])
        self.assertNotIn('Return JSON only.', result['messages'][0]['content'])
        self.assertNotIn('with cot followed by', result['messages'][0]['content'])
        self.assertEqual(row, original)

    def sample(self):
        row = {'metadata': {'localIdMap': ['000f4240']}, 'messages': [
            {'role': 'user', 'content': 'Edit this sequence.'},
            {'role': 'assistant', 'content': json.dumps({'ToolCalls': [
                {'tool': 'create_clip_from_project_item', 'args': {'name': 'Title'}}]})}]}
        evidence = {'training_sample': copy.deepcopy(row),
                    'sequence_context': {'role': 'Final composition.', 'caption': {
                        'annotation': {'overall_description': 'Light expands, then a title appears.'}}},
                    'latest_semantic_plan': [{'clip_id': 'c0', 'function': 'Add a title.'}],
                    'gt_tool_calls_decoded': [{'tool': 'create_clip_from_project_item',
                                              'args': {'clipAlias': 'clip:000f4259'}}]}
        return row, evidence

    def test_preserve_bindings_and_encode_verified_explanation_ids(self):
        row, evidence = self.sample()
        original = copy.deepcopy(row)
        with patch('check_ms_swift_compact_v3.compact_v2_check_row'):
            result = augment(row, evidence, {'annotation': {'cot': 'I will insert clip:000f4259.'}})
        self.assertEqual(row, original)
        self.assertEqual(result['metadata']['localIdMap'], ['000f4240', '000f4259'])
        reasoning, answer = result['messages'][-1]['content'].split('\n</think>\n\n', 1)
        self.assertTrue(reasoning.startswith('<think>\n'))
        target = json.loads(answer)
        self.assertEqual(target['ToolCalls'], json.loads(row['messages'][-1]['content'])['ToolCalls'])
        self.assertIn('clip:<|L01|>', reasoning)
        self.assertEqual(list(target), ['ToolCalls'])
        self.assertIn('inside <think>...</think>', result['messages'][0]['content'])
        self.assertIn('"sequence_function": "Final composition."', result['messages'][0]['content'])
        self.assertIn('"desired_outcome": "Light expands, then a title appears."', result['messages'][0]['content'])
        self.assertLess(result['messages'][0]['content'].index('Active sequence goal:'),
                        result['messages'][0]['content'].index('Semantic plan:'))

    def test_cot_json_uses_sequence_overall_caption_as_goal(self):
        row, evidence = self.sample()
        with patch('check_ms_swift_compact_v3.compact_v2_check_row'):
            result = augment(
                row, evidence, {'annotation': {'cot': 'I will add the title.'}}, 'cot-json')
        user = result['messages'][0]['content']
        target = json.loads(result['messages'][-1]['content'])
        self.assertIn('Sequence target effect (overall caption):', user)
        self.assertIn('Light expands, then a title appears.', user)
        self.assertNotIn('sequence_function', user)
        self.assertLess(user.index('Sequence target effect (overall caption):'),
                        user.index('Semantic plan:'))
        self.assertEqual(target['cot'], 'I will add the title.')
        self.assertEqual(list(target), ['cot', 'ToolCalls'])
        self.assertEqual(result['metadata']['targetEnvelope'], 'cot-ToolCalls-v1')

    def test_unverified_id_is_rejected(self):
        row, evidence = self.sample()
        with patch('check_ms_swift_compact_v3.compact_v2_check_row'):
            with self.assertRaisesRegex(ValueError, 'ungrounded_annotation_id'):
                augment(row, evidence, {'annotation': {'cot': 'Use clip:000f9999.'}})

    def test_stale_evidence_is_rejected(self):
        row, evidence = self.sample()
        row['messages'][0]['content'] = 'Changed current state.'
        with self.assertRaisesRegex(ValueError, 'stale_cot_training_evidence'):
            augment(row, evidence, {'annotation': {'cot': 'I will add a title.'}})


class FinalRenderSamplingTests(unittest.TestCase):
    def test_missing_seek_frames_fall_back_to_no_seek_decode(self):
        from semantic_case_annotation import pipeline
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def decode(argv, timeout):
                self.assertNotIn('-ss', argv)
                target = Path(argv[-1])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b'frame')
            with patch.object(pipeline, 'sample_visual_media', return_value=([root / 'missing.jpg'], {})), \
                    patch.object(pipeline, 'run_command', side_effect=decode):
                result = pipeline.prepare_render_samples(
                    [{'sequence_alias': 'sequence:a', 'path': '/one-frame.mp4'}], root,
                    pipeline.Config(ffmpeg_timeout=60))
            self.assertEqual(result[0]['media_metadata']['sample_times_seconds'], [0.0])

    def test_existing_frames_do_not_trigger_fallback(self):
        from semantic_case_annotation import pipeline
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = root / 'frame.jpg'
            frame.write_bytes(b'frame')
            with patch.object(pipeline, 'sample_visual_media', return_value=([frame], {'sample_times_seconds': [1.0]})), \
                    patch.object(pipeline, 'run_command') as decode:
                result = pipeline.prepare_render_samples(
                    [{'sequence_alias': 'sequence:a', 'path': '/normal.mp4'}], root,
                    pipeline.Config(ffmpeg_timeout=60))
            decode.assert_not_called()
            self.assertEqual(result[0]['media_metadata']['sample_times_seconds'], [1.0])


class CaptionAlignmentTests(unittest.TestCase):
    def test_caption_resolves_migrated_path(self):
        from annotate_validation60_step_cot import Captions
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'manifest.jsonl').write_text(json.dumps({
                'id': 'image', 'source_path': '/Users/original/photo.jpg',
                'resolved_path': '/data/assets/photo.jpg'}) + '\n')
            dest = root / 'work/image'
            dest.mkdir(parents=True)
            (dest / 'annotation.json').write_text(json.dumps({'annotation': {'overall_description': 'A photo.'}}))
            captions = Captions(root)
            self.assertEqual(captions.get('/Users/original/photo.jpg'),
                             captions.get('/data/assets/photo.jpg'))

    def test_changed_caption_invalidates_semantic_cache(self):
        from run_case_temporal_semantic_annotation import semantic_annotation_valid
        from semantic_case_annotation.label_semantic_plan_v4_trial import semantic_request_digest
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request = {'sequence': {'id': 's0'}, 'clips': [{'id': 'c0', 'source_caption': 'Old caption'}]}
            result = {'annotation': {'sequence_id': 's0', 'clip_annotations': [{
                'clip_id': 'c0', 'function': 'Title', 'temporal_placement': 'Start',
                'spatial_layout': 'Center', 'clip_relations': 'Above', 'effect_behavior': 'None'}]}}
            inp, out = root / 'input.json', root / 'annotation.json'
            inp.write_text(json.dumps(request))
            out.write_text(json.dumps(result))
            self.assertTrue(semantic_annotation_valid(inp, out, request))
            result['input_sha256'] = semantic_request_digest(request)
            out.write_text(json.dumps(result))
            request['clips'][0]['source_caption'] = 'Corrected caption'
            self.assertFalse(semantic_annotation_valid(inp, out, request))
            inp.write_text(json.dumps(request))
            self.assertFalse(semantic_annotation_valid(inp, out, request))


if __name__ == '__main__':
    unittest.main()

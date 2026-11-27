import tempfile
import json
import sys
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

from prproducer.creative_asset_grounding import align_plans, select_assets, ask


class GroundingTest(unittest.TestCase):
    def test_known_spoken_preview_is_skipped_when_package_is_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            preview, clean = root/'music-PREVIEW.mp3', root/'clean.mp3'
            preview.touch(); clean.touch()
            original = {'source_path': str(preview), 'caption': json.dumps({
                'overall_description': "A male voice occasionally announces 'Preview'."})}
            other = {'source_path': str(clean),
                     'caption': 'Instrumental music without spoken Preview watermark.'}
            item = {'type': 'audio', 'asset_order': 4, 'query': 'instrumental music',
                    '_fulfillment': {'mode': 'retrieve', 'local': [original, other]}}
            with patch('prproducer.creative_visual_selection.download_stock_videos', return_value=[]), \
                 patch('prproducer.creative_asset_grounding.ask', return_value={
                     'candidate_index': 0, 'reason': 'Available instrumental fits'}) as review:
                select_assets({'sequences': [{'sequence_id': 'main', 'assets': [item]}]}, root, 'unused')
            self.assertEqual(review.call_args.args[1]['candidates'], [other])
            self.assertEqual(item['_fulfillment']['result'], other)

    def test_failed_package_annotation_skips_preview_and_keeps_other_audio(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            preview, clean = root/'music-PREVIEW.mp3', root/'clean.mp3'
            preview.touch(); clean.touch()
            original = {'source_path': str(preview), 'caption': 'Voice says preview'}
            other = {'source_path': str(clean), 'caption': 'Calm instrumental music'}
            item = {'type': 'audio', 'asset_order': 4, 'query': 'calm music',
                    '_fulfillment': {'mode': 'retrieve', 'local': [original, other]}}

            def resolve(candidate, cache_dir):
                if candidate['source_path'] == str(preview):
                    raise RuntimeError('Package caption HTTP 429')
                return candidate

            with patch('prproducer.creative_visual_selection.download_stock_videos', return_value=[]), \
                 patch('prproducer.creative_package_audio.package_audio_candidate', side_effect=resolve), \
                 patch('prproducer.creative_asset_grounding.ask', return_value={
                     'candidate_index': 0, 'reason': 'Available instrumental fits'}) as review:
                select_assets({'sequences': [{'sequence_id': 'main', 'assets': [item]}]}, root, 'unused')
            self.assertEqual(review.call_args.args[1]['candidates'], [other])
            self.assertEqual(item['_fulfillment']['result'], other)

    def test_audio_review_receives_package_caption_instead_of_preview(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); preview = root/'music-PREVIEW.mp3'; preview.touch()
            package = root/'package.mp3'; package.touch()
            original = {'source_path': str(preview), 'caption': 'Preview watermark'}
            replacement = {'source_path': str(package), 'caption': 'Actual instrumental music'}
            item = {'type': 'audio', 'asset_order': 4, 'query': 'cinematic',
                    '_fulfillment': {'mode': 'retrieve', 'local': [original]}}
            with patch('prproducer.creative_visual_selection.download_stock_videos', return_value=[]), \
                 patch('prproducer.creative_package_audio.package_audio_candidate', return_value=replacement), \
                 patch('prproducer.creative_asset_grounding.ask', return_value={
                     'candidate_index': 0, 'reason': 'Actual package music fits'}) as review:
                select_assets({'sequences': [{'sequence_id': 'main', 'assets': [item]}]}, root, 'unused')
            self.assertEqual(review.call_args.args[1]['candidates'], [replacement])
            self.assertEqual(item['_fulfillment']['result'], replacement)

    def test_audio_selection_receives_original_query_and_preserves_explicit_requirements(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'music.mp3'
            source.touch()
            item = {'type': 'audio', 'asset_order': 4, 'query': 'guzheng and strings',
                    '_fulfillment': {'mode': 'retrieve', 'local': [
                        {'source_path': str(source), 'caption': 'Calm gentle piano music'}]}}
            context = {'original_query': 'Make a fresh elegant tea brand film'}
            with patch('prproducer.creative_asset_grounding.ask', return_value={
                    'candidate_index': 0, 'reason': 'Calm mood fits; specific instruments are not user-required'}) as review, \
                    patch('prproducer.creative_visual_selection.download_stock_videos', return_value=[]):
                select_assets({'sequences': [{'sequence_id': 'main', 'assets': [item]}]}, root,
                              'unused', context=context)
            system, payload = review.call_args.args
            self.assertEqual(payload['context']['original_query'], context['original_query'])
            self.assertIn('Do not promote planner-invented instruments', system)
            self.assertIn('explicit user requirements remain mandatory', system)

    def test_creative_run_keeps_caption_preparation_but_removes_caption_revalidation(self):
        import ast
        import inspect
        from prproducer import creative_server_orchestrator
        tree = ast.parse(inspect.getsource(creative_server_orchestrator.run))
        calls = [node.func.id for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
        self.assertIn('prepare_assets', calls)
        self.assertIn('make_row', calls)
        self.assertNotIn('align_plans', calls)

    def test_bad_json_raw_response_and_finish_reason_are_saved(self):
        from unittest.mock import MagicMock
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {'choices': [{'finish_reason': 'stop',
            'message': {'content': '{"candidates":[], ""}'}}], 'usage': {'completion_tokens': 719}}
        planner = SimpleNamespace(BASE='https://example.invalid/v1',
                                  DEFAULT_MODEL='gpt-5.6-sol', _key=lambda: 'test-key')
        with tempfile.TemporaryDirectory() as t, patch.dict(sys.modules, {'plan': planner}), patch(
                'requests.Session.post', return_value=response):
            with self.assertRaises(json.JSONDecodeError):
                ask('criteria', {}, diagnostic_dir=Path(t))
            diagnostic = json.loads(next(Path(t).glob('review_response_*.json')).read_text())
        self.assertEqual(diagnostic['finish_reason'], 'stop')
        self.assertEqual(diagnostic['usage']['completion_tokens'], 719)
        self.assertIn('parse_error', diagnostic)
        self.assertEqual(diagnostic['response'], response.json.return_value)

    def test_json_retry_preserves_request_and_saves_response_diagnostic(self):
        from unittest.mock import MagicMock
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {'choices': [{'finish_reason': 'stop',
            'message': {'content': '{"selected_index":null}'}}], 'usage': {'completion_tokens': 10}}
        planner = SimpleNamespace(BASE='https://example.invalid/v1',
                                  DEFAULT_MODEL='gpt-5.6-sol', _key=lambda: 'test-key')
        correction = {'response': '{""}', 'error': 'Missing colon', 'attempt': 2}
        with tempfile.TemporaryDirectory() as t, patch.dict(sys.modules, {'plan': planner}), patch(
                'requests.Session.post', return_value=response) as post:
            result = ask('unchanged criteria', {'context': 'intro'}, diagnostic_dir=Path(t),
                         json_retry=correction)
            diagnostic = json.loads(next(Path(t).glob('review_response_*.json')).read_text())
        body = post.call_args.kwargs['json']
        self.assertEqual(result, {'selected_index': None})
        self.assertEqual(body['max_tokens'], 12000)
        self.assertEqual(body['temperature'], 0)
        self.assertEqual(body['messages'][0]['content'], 'unchanged criteria')
        self.assertEqual(body['messages'][2]['content'], correction['response'])
        self.assertIn('Missing colon', body['messages'][3]['content'])
        self.assertEqual(diagnostic['json_retry'], correction)
        self.assertEqual(diagnostic['finish_reason'], 'stop')

    def test_alignment_keeps_background_removal_out_of_editor(self):
        with tempfile.TemporaryDirectory() as temporary, patch(
                'prproducer.creative_asset_grounding.ask',
                return_value={'steps': []}) as planner:
            align_plans([], {}, Path(temporary))
        prompt = planner.call_args.args[0]
        self.assertIn('NEVER to the Editor', prompt)
        self.assertIn('Never request Ultra Key, Color Key', prompt)
        self.assertIn('Effects must be retrieved, not segmented or generated.', prompt)

    def test_retained_source_does_not_switch_to_catalog_candidate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selected, other = root / 'verified.mp3', root / 'catalog.mp3'
            selected.touch(); other.touch()
            chosen = {'source_path': str(selected), 'caption': 'Actual upbeat glockenspiel'}
            item = {'type': 'audio', 'asset_order': 9, '_fulfillment': {
                'mode': 'retrieve', 'result': chosen,
                'local': [{'source_path': str(other), 'caption': 'Catalog festive strings'}]}}
            with patch('prproducer.creative_asset_grounding.ask',
                       return_value={'candidate_index': 0, 'reason': 'Actual caption matches'}) as reviewer:
                select_assets({'sequences': [{'sequence_id': 'intro', 'assets': [item]}]},
                              root, 'db', retain_selected=True)
            self.assertEqual(reviewer.call_args.args[1]['candidates'], [chosen])
            self.assertEqual(item['_fulfillment']['result']['source_path'], str(selected))

    def test_visual_feedback_only_updates_existing_intent_fields(self):
        fields = ('function', 'temporal_placement', 'spatial_layout', 'clip_relations', 'effect_behavior')
        source = {'type': 'image', 'query': 'gold ornaments'}
        steps = [{'source': source, 'semantic_plan': [dict.fromkeys(fields, 'old')]}]
        feedback = {'issues': ['ornaments covered center instead of corners']}
        with tempfile.TemporaryDirectory() as temporary, patch(
                'prproducer.creative_asset_grounding.ask',
                return_value={'steps': [{'step': 0, 'plan': dict.fromkeys(fields, 'revised')}]} ) as planner:
            align_plans(steps, {0: {'caption': 'gold ornaments'}}, Path(temporary), visual_feedback=feedback)
        self.assertEqual(planner.call_args.args[1]['previous_render_feedback'], feedback)
        self.assertIn('retain those concrete spatial facts in spatial_layout', planner.call_args.args[0])
        self.assertEqual(source['query'], 'gold ornaments')
        self.assertEqual(set(source), set(fields) | {'type', 'query'})

    def test_caption_selects_not_first_rank(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            wrong, right = root / 'passport.png', root / 'm.png'
            wrong.touch(); right.touch()
            item = {'type': 'image', 'asset_order': 1, 'asset_class': 'semantic',
                    '_fulfillment': {'mode': 'retrieve', 'local': [
                        {'source_path': str(wrong), 'caption': 'blue passport'},
                        {'source_path': str(right), 'caption': 'gold M'}]}}
            with patch('prproducer.creative_asset_grounding.ask',
                       return_value={'candidate_index': 1, 'reason': 'M'}):
                select_assets({'sequences': [{'sequence_id': 'intro', 'assets': [item]}]}, root, 'db')
            self.assertEqual(item['_fulfillment']['result']['source_path'], str(right))

    def test_alignment_keeps_five_fields_and_source(self):
        fields = ('function', 'temporal_placement', 'spatial_layout', 'clip_relations', 'effect_behavior')
        plan = dict.fromkeys(fields, 'grounded')
        source = {'type': 'video', 'query': 'tree'}
        steps = [{'source': source, 'semantic_plan': [dict.fromkeys(fields, 'old')]}]
        with tempfile.TemporaryDirectory() as temporary, patch(
                'prproducer.creative_asset_grounding.ask',
                return_value={'steps': [{'step': 0, 'plan': plan}]}):
            align_plans(steps, {0: {'caption': 'gold tree'}}, Path(temporary))
        self.assertEqual(source['query'], 'tree')
        self.assertEqual(steps[0]['semantic_plan'], [plan])

    def test_unmatched_image_is_generated_not_relabelled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            item = {'type': 'image', 'asset_order': 3, 'asset_class': 'effect', 'query': 'gold ornaments',
                    '_fulfillment': {'mode': 'retrieve', 'local': []}}
            with patch('prproducer.creative_asset_grounding.ask', return_value={
                    'candidate_index': None, 'reason': 'blue branch is wrong',
                    'image_prompt': 'gold ornaments isolated on a plain white background'}), patch(
                        'generate.generate_image', return_value={'path': str(root / 'gold.png')}) as generate:
                select_assets({'sequences': [{'sequence_id': 'intro', 'assets': [item]}]},
                              root, 'db', do_generate=True)
            self.assertEqual(item['_fulfillment']['mode'], 'generate')
            self.assertIsNone(item['query'])
            self.assertEqual(generate.call_args.kwargs['model'], 'gemini-2.5-flash-image-preview')

    def test_actual_caption_mismatch_stops_editor(self):
        with tempfile.TemporaryDirectory() as temporary, patch(
                'prproducer.creative_asset_grounding.ask', return_value={'error': 'passport not M'}):
            with self.assertRaises(ValueError):
                align_plans([], {}, Path(temporary))

    def test_training_aligned_goal_replaces_independent_source_caption(self):
        from prproducer.creative_server_orchestrator import make_row
        payload = {'case_id': 'test', 'step_index': 1, 'sequence_name': 'Intro',
                   'input': {'source_asset': {'caption': 'Gold letter M, transparent background'}}}
        with patch('export_ms_swift_qwen_omni_dataset.build_media_prefix_and_payloads',
                   return_value=('', [], [], [], True, [])), patch(
                       'export_ms_swift_qwen_omni_dataset.build_user_text', return_value=(
                           'Return JSON only.\nReturn the exact JSON tool calls for this step.', {})), patch(
                       'demo_qwen_omni_infer_from_payload.encode_record_as_compact_v2', side_effect=lambda x: x):
            row = make_row(payload, [], 'A complete celebratory gold M intro.')
        content = row['messages'][1]['content']
        self.assertNotIn('Gold letter M, transparent background', content)
        self.assertNotIn('Source asset caption:', content)
        self.assertNotIn('Return JSON only.', content)
        self.assertIn('Return reasoning in <think>...</think>, followed by JSON.', content)
        self.assertIn('Sequence target effect (overall caption):\nA complete celebratory gold M intro.', content)
        self.assertLess(content.index('Sequence target effect'), content.index('Semantic plan:'))

    def test_missing_sequence_target_stops_inference(self):
        from prproducer.creative_server_orchestrator import make_row
        with self.assertRaisesRegex(ValueError, 'Missing sequence_target'):
            make_row({}, [], '')

    def test_caption_checkpoint_opt_in_preserves_all_other_prompt_sections(self):
        from prproducer.creative_server_orchestrator import make_row
        from prproducer.export_source_caption_variants import transform
        payload = {'case_id': 'test', 'step_index': 1, 'sequence_name': 'Intro',
                   'input': {'source_asset': {'caption': 'Gold letter M, transparent background'}}}
        body = ('Return JSON only.\nsource_asset_json:\n{"kind":"image"}\n\n'
                'project_state_json:\n{"project":{"root_item":null,"sequences":[]}}\n\n'
                'Return the exact JSON tool calls for this step.')
        guidance = [{'spatial_layout': 'Centered'}]
        with patch('export_ms_swift_qwen_omni_dataset.build_media_prefix_and_payloads',
                   return_value=('', [], [], [], True, [])), patch(
                       'export_ms_swift_qwen_omni_dataset.build_user_text', return_value=(body, {})):
            with patch.dict('os.environ', {'CREATIVE_SOURCE_ASSET_CAPTION': '0'}):
                old = make_row(payload, guidance, 'A complete gold intro.')
            with patch.dict('os.environ', {'CREATIVE_SOURCE_ASSET_CAPTION': '1'}):
                new = make_row(payload, guidance, 'A complete gold intro.')
        expected = transform(old, payload['input']['source_asset']['caption'], 'source-caption-with-plan')
        self.assertEqual(new['messages'], expected['messages'])
        self.assertEqual(new['videos'], old['videos'])
        self.assertEqual(new['metadata'], old['metadata'])

    def test_instruction_rewrite_preserves_real_compact_v2_encoding(self):
        from prproducer.creative_server_orchestrator import make_row
        payload = {'case_id': 'test', 'step_index': 1, 'sequence_name': 'Intro'}
        body = ('Return JSON only.\nproject_state_json:\n'
                '{"project":{"root_item":null,"sequences":[]}}\n\n'
                'Return the exact JSON tool calls for this step.')
        with patch('export_ms_swift_qwen_omni_dataset.build_media_prefix_and_payloads',
                   return_value=('', [], [], [], True, [])), patch(
                       'export_ms_swift_qwen_omni_dataset.build_user_text',
                       return_value=(body, {})):
            row = make_row(payload, [], 'A complete gold intro.')
        self.assertIn('localIdMap', row['metadata'])
        self.assertNotIn('Return JSON only.', row['messages'][1]['content'])
        self.assertIn('Sequence target effect', row['messages'][1]['content'])


if __name__ == '__main__':
    unittest.main()

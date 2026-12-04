import tempfile
import json
import copy
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
from PIL import Image

from prproducer.creative_visual_selection import (select_visual_assets, validate_review,
    review_candidates, download_stock_videos, REVIEW_PROMPT, REASKABLE)


def decision(acceptable=True, selected=0, prompt='An isolated gold M, no greeting text'):
    return {'candidates': [{'candidate_index': 0, 'aesthetic_quality': 8,
        'query_alignment': 9, 'overall_score': 8.5, 'acceptable': acceptable, 'reason': 'visible evidence',
        'needs_cutout': False, 'cutout_reason': 'No background removal needed'}],
        'selected_index': selected, 'reason': 'matches' if acceptable else 'wrong subject',
        'improved_generation_prompt': prompt}


class VisualSelectionTest(unittest.TestCase):
    def test_only_selected_candidates_five_field_revision_reaches_editor(self):
        from prproducer.creative_plan_adapter import adapt
        fields = ('function', 'temporal_placement', 'spatial_layout', 'clip_relations', 'effect_behavior')
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / 'assets'; root.mkdir()
            first = root / 'right.png'; second = root / 'left.png'
            first.touch(); second.touch()
            item = {'type': 'image', 'composition_role': 'foreground', 'asset_order': 1,
                    'query': 'red ornaments', **dict.fromkeys(fields, 'old'), '_fulfillment': {
                        'mode': 'retrieve', 'local': [{'path': str(first)}, {'path': str(second)}]}}
            original = copy.deepcopy(item)
            revision = dict.fromkeys(fields, 'Preserve red ornaments')
            revision['spatial_layout'] = 'Frame the right edge, leaving the center clear.'
            value = decision()
            value['candidates'][0]['plan_adjustment'] = {'reason': 'Only right-edge framing is available',
                'query_compatibility_reason': 'User requests red ornaments, not bilateral framing',
                'semantic_plan': revision}
            value['candidates'].append({**value['candidates'][0], 'candidate_index': 1,
                'aesthetic_quality': 5, 'query_alignment': 5, 'plan_adjustment': {
                    'reason': 'Alternative', 'query_compatibility_reason': 'Still red ornaments',
                    'semantic_plan': dict.fromkeys(fields, 'unselected')}})
            value = validate_review(value, 2, item)
            text = {'type': 'text', 'asset_order': 2, 'text_content': 'Celebrate Together',
                    **dict.fromkeys(fields, 'unchanged')}
            plan = {'final_sequence_id': 'intro', 'sequences': [
                {'sequence_id': 'intro', 'sequence_name': 'Intro', 'assets': [item, text]}]}
            with patch('prproducer.creative_visual_selection.review_candidates',
                       return_value=(value, [])), patch('prproducer.creative_visual_selection.select_assets'):
                history = select_visual_assets(plan, root, 'db', context={'original_query': 'Red ornaments intro'})
            self.assertEqual({k: item[k] for k in fields}, revision)
            self.assertEqual(adapt(plan)[0]['semantic_plan'], [revision])
            self.assertEqual(text['spatial_layout'], 'unchanged')
            self.assertEqual(item['query'], original['query'])
            self.assertEqual(item['type'], original['type'])
            self.assertEqual(item['composition_role'], original['composition_role'])
            self.assertEqual(history[0]['applied_plan_adjustment']['before']['spatial_layout'], 'old')
            self.assertEqual(history[0]['context']['composition'][0]['assets'][0]['spatial_layout'], 'old')
            saved = json.loads((root.parent / 'selected_creative_plan.json').read_text())
            self.assertEqual(saved['sequences'][0]['assets'][0]['spatial_layout'], revision['spatial_layout'])

    def test_plan_revision_cannot_change_schema_or_asset_role(self):
        fields = ('function', 'temporal_placement', 'spatial_layout', 'clip_relations', 'effect_behavior')
        for revised in [{**dict.fromkeys(fields, 'description'), 'type': 'image'},
                        {'spatial_layout': 'right edge'}, dict.fromkeys(fields, '')]:
            value = decision()
            value['candidates'][0]['plan_adjustment'] = {'reason': 'layout',
                'query_compatibility_reason': 'original query preserved', 'semantic_plan': revised}
            with self.assertRaisesRegex(ValueError, 'exactly five'):
                validate_review(value, 1)

    def test_revision_requires_query_compatibility_explanation(self):
        value = decision()
        value['candidates'][0]['plan_adjustment'] = {'reason': 'layout',
            'query_compatibility_reason': '', 'semantic_plan': {}}
        with self.assertRaisesRegex(ValueError, 'query-compatibility'):
            validate_review(value, 1)

    def test_rejected_image_prompt_requires_actionable_regeneration_prompt(self):
        self.assertIn('improved_generation_prompt is MANDATORY', REVIEW_PROMPT)
        self.assertIn('never null, an empty string, or an omitted field', REVIEW_PROMPT)
        self.assertIn('A rejection-only response is incomplete', REVIEW_PROMPT)
        self.assertIn('does not apply to video candidates, effect overlays or masks', REVIEW_PROMPT)

    def test_invalid_json_is_retried_without_changing_scoring(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / 'm.png'; Image.new('RGB', (8, 8), 'gold').save(path)
            malformed = '{"candidates": [], ""}'
            error = json.JSONDecodeError("Expecting ':' delimiter", malformed, 21)
            with patch('prproducer.creative_visual_selection.ask',
                       side_effect=[error, decision()]) as ask:
                result, _ = review_candidates({'type': 'image', 'query': 'gold M'},
                    [{'path': str(path)}], {'original_query': 'intro'}, Path(t) / 'review')
            self.assertEqual(result['selected_index'], 0)
            self.assertEqual(ask.call_count, 2)
            first, second = ask.call_args_list
            self.assertEqual(first.args, second.args)
            self.assertEqual(first.kwargs['media'], second.kwargs['media'])
            self.assertEqual(second.kwargs['json_retry']['response'], malformed)

    def test_invalid_json_stops_after_three_responses(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / 'm.png'; Image.new('RGB', (8, 8), 'gold').save(path)
            error = json.JSONDecodeError('Invalid JSON', '{} broken', 3)
            with patch('prproducer.creative_visual_selection.ask', side_effect=error) as ask:
                with self.assertRaises(json.JSONDecodeError):
                    review_candidates({'type': 'image'}, [{'path': str(path)}], {}, Path(t) / 'review')
            self.assertEqual(ask.call_count, 3)

    def test_network_retry_still_works_during_json_correction(self):
        import requests
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / 'm.png'; Image.new('RGB', (8, 8), 'gold').save(path)
            error = json.JSONDecodeError('Invalid JSON', '{broken}', 1)
            with patch('prproducer.creative_visual_selection.ask',
                       side_effect=[error, requests.Timeout('gateway'), decision()]) as ask, patch('time.sleep'):
                result, _ = review_candidates({'type': 'image'}, [{'path': str(path)}], {}, Path(t) / 'review')
            self.assertEqual(result['selected_index'], 0)
            self.assertEqual(ask.call_count, 3)
            self.assertEqual(ask.call_args_list[1].kwargs['json_retry'],
                             ask.call_args_list[2].kwargs['json_retry'])

    def test_valid_json_with_invalid_scores_is_not_repaired_or_accepted(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / 'm.png'; Image.new('RGB', (8, 8), 'gold').save(path)
            invalid = decision(); invalid['candidates'][0]['aesthetic_quality'] = 20
            with patch('prproducer.creative_visual_selection.ask', return_value=invalid) as ask:
                with self.assertRaises(ValueError):
                    review_candidates({'type': 'image'}, [{'path': str(path)}], {}, Path(t) / 'review')
            self.assertEqual(ask.call_count, 1)

    def test_online_video_is_materialized_and_reviewed_with_provenance(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            item = {'type': 'video', 'asset_order': 1, 'composition_role': 'foreground',
                    'asset_class': 'semantic', '_fulfillment': {'mode': 'retrieve', 'local': [],
                    'stock': [{'source': 'pixabay', 'id': 123, 'url': 'https://example.org/video.mp4',
                               'page': 'https://example.org/123', 'credit': 'Author'}]}}
            def mac_download(_url, target):
                Path(target).write_bytes(b'video')
            with patch('prproducer.stock_fetch.fetch_to_path', side_effect=mac_download), patch(
                    'prproducer.creative_visual_selection.review_candidates',
                    return_value=(decision(), [])) as review, patch(
                    'prproducer.creative_visual_selection.select_assets'):
                select_visual_assets({'sequences': [{'sequence_id': 'intro', 'assets': [item]}]},
                                     root, 'db', False)
            candidate = review.call_args.args[1][0]
            self.assertEqual(candidate['source'], 'pixabay')
            self.assertEqual(candidate['credit'], 'Author')
            self.assertEqual(Path(candidate['source_path']).read_bytes(), b'video')
            self.assertEqual(item['_fulfillment']['result']['id'], 123)

    def test_interrupted_online_download_does_not_leave_a_candidate(self):
        with tempfile.TemporaryDirectory() as t:
            fulfillment = {'stock': [{'source': 'pixabay', 'id': 1, 'url': 'https://example.org/1'}]}
            with patch('prproducer.stock_fetch.fetch_to_path', side_effect=OSError('interrupted')):
                self.assertEqual(download_stock_videos(fulfillment, Path(t)), [])
            self.assertFalse((Path(t) / 'candidate_00.mp4').exists())

    def test_stock_download_is_cached_across_cases(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            stock = [{'source': 'pexels', 'id': 7, 'width': 1920, 'url': 'https://example.org/7'}]
            def mac_download(_url, target):
                Path(target).write_bytes(b'clip')
            with patch('prproducer.creative_visual_selection.STOCK_CACHE', root / 'cache'), \
                    patch('prproducer.stock_fetch.fetch_to_path', side_effect=mac_download) as get:
                download_stock_videos({'stock': copy.deepcopy(stock)}, root / 'case_a')
                second = download_stock_videos({'stock': copy.deepcopy(stock)}, root / 'case_b')
            self.assertEqual(get.call_count, 1)
            self.assertEqual(Path(second[0]['path']).read_bytes(), b'clip')
            self.assertTrue((root / 'cache' / 'pexels' / '7_1920.mp4').is_file())

    def test_only_highest_acceptable_score_is_selected(self):
        value = decision()
        value['candidates'].append({**value['candidates'][0], 'candidate_index': 1, 'query_alignment': 10})
        with self.assertRaises(ValueError): validate_review(value, 2)
        value['selected_index'] = 1
        self.assertEqual(validate_review(value, 2)['candidates'][1]['overall_score'], 9)

    def test_a_missing_selected_index_is_re_asked_not_read_as_a_decision(self):
        """The schema requires the key; omitting it is malformed, not a choice to select nothing."""
        value = decision()
        del value['selected_index']
        with self.assertRaises(ValueError) as caught:
            validate_review(value, 1)
        self.assertTrue(any(m in str(caught.exception) for m in REASKABLE), caught.exception)

        # An explicit null alongside an acceptable candidate stays a hard, non-re-asked failure.
        explicit = decision(selected=None)
        with self.assertRaises(ValueError) as rejected:
            validate_review(explicit, 1)
        self.assertFalse(any(m in str(rejected.exception) for m in REASKABLE), rejected.exception)

        # And an explicit null is the right answer when nothing is acceptable.
        self.assertIsNotNone(validate_review(decision(acceptable=False, selected=None), 1))

    def test_actual_image_and_full_context_reach_reviewer(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / 'm.png'; Image.new('RGB', (8, 8), 'gold').save(path)
            with patch('prproducer.creative_visual_selection.ask', return_value=decision()) as ask:
                result, evidence = review_candidates({'type': 'image', 'query': 'gold M'},
                    [{'path': str(path)}], {'original_query': 'New Year intro'}, Path(t) / 'review')
            self.assertEqual(ask.call_args.args[1]['context']['original_query'], 'New Year intro')
            self.assertTrue(ask.call_args.kwargs['media'][1]['image_url']['url'].startswith('data:image/jpeg;base64,'))
            self.assertEqual(evidence[0]['metadata']['width'], 8)

    def test_unacceptable_video_errors_without_generation(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); video = root / 'grain.mp4'; video.touch()
            item = {'type': 'video', 'asset_order': 1, '_fulfillment': {
                'mode': 'retrieve', 'local': [{'path': str(video)}]}}
            with patch('prproducer.creative_visual_selection.review_candidates',
                       return_value=(decision(False, None), [])), patch('generate.generate_image') as generate:
                with self.assertRaisesRegex(ValueError, 'video generation disabled'):
                    select_visual_assets({'sequences': [{'sequence_id': 'intro', 'assets': [item]}]}, root, 'db', True)
                generate.assert_not_called()

    def test_three_generated_attempts_are_reviewed_then_fail(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            item = {'type': 'image', 'asset_order': 1, 'prompt': 'gold M', '_fulfillment': {'mode': 'generate'}}
            with patch('prproducer.creative_visual_selection.review_candidates',
                       return_value=(decision(False, None), [])) as review, patch('generate.generate_image',
                       return_value={'path': str(root / 'm.png')}) as generate:
                with self.assertRaisesRegex(ValueError, 'all 3'):
                    select_visual_assets({'sequences': [{'sequence_id': 'intro', 'assets': [item]}]}, root, 'db', True)
                self.assertEqual(generate.call_count, 3); self.assertEqual(review.call_count, 3)

    def test_retrieval_failure_generates_and_reviews_before_acceptance(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            item = {'type': 'image', 'asset_order': 1, 'query': 'gold M', '_fulfillment': {'mode': 'retrieve', 'local': []}}
            with patch('prproducer.creative_visual_selection.review_candidates',
                       side_effect=[(decision(False, None), []), (decision(), [])]), patch('generate.generate_image',
                       return_value={'path': str(root / 'm.png')}), patch('prproducer.creative_visual_selection.select_assets'):
                history = select_visual_assets({'sequences': [{'sequence_id': 'intro', 'assets': [item]}]}, root, 'db', True)
            self.assertEqual([x['phase'] for x in history], ['retrieval', 'generation'])
            self.assertEqual(item['_fulfillment']['mode'], 'generate')
            self.assertIsNone(item['query'])


if __name__ == '__main__': unittest.main()

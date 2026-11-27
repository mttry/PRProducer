import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from prproducer import creative_two_stage as stage
from prproducer.creative_visual_selection import acquisition_review_prompt, review_candidates, select_visual_assets


def inventory():
    return {'schema_version': 'asset_collector_sequence_plan.v2', 'case_id': 'smoke',
        'final_sequence_id': 'main', 'sequences': [{'sequence_id': 'main',
        'sequence_name': 'Intro', 'sequence_role': 'Complete intro', 'assets': [{
        'asset_order': 1, 'type': 'image', 'composition_role': 'foreground',
        'asset_class': 'semantic', 'effect_role': None, 'source_asset_id': None,
        'source_sequence_id': None, 'query': None, 'prompt': 'A gold A emblem on plain background',
        'text_content': None, 'usage_scope': 'group'}]}]}


def matte_inventory(target=1, mask_order=2):
    """Inventory whose mask reveals the emblem, as acquisition must now declare."""
    value = inventory()
    assets = value['sequences'][0]['assets']
    assets.append({'asset_order': mask_order, 'type': 'video', 'composition_role': 'effect',
        'asset_class': 'mask', 'effect_role': 'reveal', 'source_asset_id': None,
        'source_sequence_id': None, 'query': 'animated ink alpha matte', 'prompt': None,
        'text_content': None, 'usage_scope': 'group', 'matte_target': target})
    return value


def matte_rows(mask_order=2, consumer=1, mask_relations=None, consumer_relations=None):
    base = {'temporal_placement': 'Enters early and holds.', 'spatial_layout': 'Centered.'}
    return [{'asset_order': consumer, 'function': 'Shows the emblem.',
             'clip_relations': consumer_relations if consumer_relations is not None else
             'Sits below the ink matte clip, its visibility constrained by that alpha matte.',
             'effect_behavior': 'Holds steady.', **base},
            {'asset_order': mask_order, 'function': 'Supplies the ink matte that reveals the emblem.',
             'clip_relations': mask_relations if mask_relations is not None else
             'Layered above the emblem it mattes, acting as its alpha matte source.',
             'effect_behavior': 'None', **base}]


class TwoStageTest(unittest.TestCase):
    def test_stage1_output_contract_has_no_semantic_fields(self):
        p = stage.acquisition_prompt()
        self.assertNotIn('Final spatial_layout training-style override', p)
        example = p[p.index('## Output'):p.index('## Required composition classification')]
        for field in stage.FIELDS:
            self.assertNotIn('"' + field + '"', example)
        value = inventory()
        self.assertEqual(stage.validate_acquisition(value, {'case_id': 'smoke'}), [])
        value['sequences'][0]['assets'][0]['spatial_layout'] = 'center'
        self.assertTrue(stage.validate_acquisition(value, {'case_id': 'smoke'}))

    def test_scoring_has_no_semantic_plan_or_plan_revision(self):
        prompt = acquisition_review_prompt()
        self.assertNotIn('five-field', prompt)
        self.assertNotIn('"semantic_plan"', prompt)
        self.assertIn('overall_score\nis the equal-weight average', prompt)
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); image = root / 'candidate.png'
            Image.new('RGB', (8, 8), 'gold').save(image)
            decision = {'candidates': [{'candidate_index': 0, 'aesthetic_quality': 8,
                'query_alignment': 9, 'acceptable': True, 'reason': 'correct subject',
                'needs_cutout': True, 'cutout_reason': 'plain background', 'plan_adjustment': None}],
                'selected_index': 0}
            item = inventory()['sequences'][0]['assets'][0]
            with patch('prproducer.creative_visual_selection.ask', return_value=decision) as ask:
                result, _ = review_candidates(item, [{'path': str(image)}],
                    {'original_query': 'Gold A intro'}, root / 'review', acquisition_only=True)
            self.assertEqual(result['candidates'][0]['overall_score'], 8.5)
            payload = ask.call_args.args[1]
            self.assertFalse(set(payload['asset']) & set(stage.FIELDS))
            decision['candidates'][0]['plan_adjustment'] = {'semantic_plan': {}}
            with patch('prproducer.creative_visual_selection.ask', return_value=decision):
                with self.assertRaisesRegex(ValueError, 'cannot revise'):
                    review_candidates(item, [{'path': str(image)}], {}, root / 'again', acquisition_only=True)

    def test_phase2_only_adds_five_fields_to_selected_materials(self):
        plan = inventory(); original = copy.deepcopy(plan)
        item = plan['sequences'][0]['assets'][0]
        item['_fulfillment'] = {'mode': 'generate', 'result': {'path': '/selected/a.png'}}
        expected_source = copy.deepcopy(item['_fulfillment'])
        response = {'sequence_target': 'A gold A emblem centered in a refined intro.',
                    'assets': [{'asset_order': 1, **dict.fromkeys(stage.FIELDS, 'Preserve the emblem')} ]}
        prepared = {0: {'path': '/prepared/a.png', 'caption': 'Gold A emblem',
                        'source_metadata': {'width': 1024, 'height': 1024}}}
        with tempfile.TemporaryDirectory() as t, patch.object(stage, 'ask', return_value=response) as ask:
            stage.plan_selected(plan, {'case_id': 'smoke', 'user_query': 'Gold A intro'}, prepared, Path(t))
            self.assertEqual(item['_fulfillment'], expected_source)
            self.assertEqual({k: item[k] for k in stage.ASSET_KEYS}, original['sequences'][0]['assets'][0])
            self.assertEqual(ask.call_args.args[1]['selected_assets'][0]['prepared_source'], prepared[0])
            self.assertTrue((Path(t) / 'semantic_plan.json').exists())
            self.assertEqual(plan['sequences'][0]['sequence_target'], response['sequence_target'])
            system = ask.call_args.args[0]
            spatial_rules = (stage.ROOT / 'asset_library/prompts/sequence_plan_spatial_training_style.md').read_text()
            text_style_rules = (stage.ROOT / 'asset_library/prompts/sequence_plan_text_style.md').read_text()
            self.assertIn(text_style_rules, system)
            self.assertTrue(system.endswith(spatial_rules))
            self.assertEqual(system.count('Final spatial_layout training-style override'), 1)
            self.assertIn('sequence_target is a detailed English caption', system)
            self.assertIn('### 2. Use absolute canvas regions', system)
            self.assertIn('visible glyph extent from a paragraph box', system)
            self.assertIn('does not ban above/below relationships in clip_relations', system)
            self.assertIn('not a fixed word-to-coordinate lookup table', system)

    def test_phase2_rejects_changed_asset_identity(self):
        with tempfile.TemporaryDirectory() as t, patch.object(stage, 'ask', return_value={
                'sequence_target': 'Gold emblem intro.', 'assets': []}) as ask:
            with self.assertRaisesRegex(ValueError, 'identities/count'):
                stage.plan_selected(inventory(), {'case_id': 'smoke'}, {0: {'caption': 'A'}}, Path(t))
            self.assertEqual(ask.call_count, 3)

    def test_effect_selection_does_not_create_early_semantic_field(self):
        with tempfile.TemporaryDirectory() as t:
            assets = Path(t) / 'assets'; assets.mkdir()
            source = assets / 'snow.mov'; source.touch()
            plan = inventory(); item = plan['sequences'][0]['assets'][0]
            item.update(type='video', composition_role='effect', asset_class='effect',
                        prompt=None, query='snow', effect_role='atmosphere')
            item['_fulfillment'] = {'mode': 'retrieve', 'local': [{'path': str(source)}]}
            decision = {'selected_index': 0, 'candidates': [{'candidate_index': 0,
                'compositing': {'blend_mode': 'screen', 'reason': 'bright snow on black'},
                'overlay_suitable': True}]}
            with patch('prproducer.creative_visual_selection.review_candidates',
                       return_value=(decision, [])) as review, patch(
                       'prproducer.creative_visual_selection.select_assets'):
                select_visual_assets(plan, assets, 'db', acquisition_only=True)
            self.assertTrue(review.call_args.kwargs['acquisition_only'])
            self.assertFalse(set(item) & set(stage.FIELDS))
            self.assertEqual(item['_fulfillment']['result']['compositing_decision']['blend_mode'], 'screen')

    def test_collection_orders_scoring_and_preparation_before_semantic_planning(self):
        calls = []
        plan = inventory()
        request = {'case_id': 'smoke', 'user_query': 'Gold A intro'}
        prepared = {0: {'path': '/prepared/a.png', 'caption': 'Gold A'}}
        with tempfile.TemporaryDirectory() as t, patch.object(stage, 'plan_acquisition',
                side_effect=lambda *a, **kw: (calls.append('queries') or (plan, request))), \
                patch.object(stage.planner_module(), 'fulfill',
                side_effect=lambda *a, **kw: calls.append('retrieval')), \
                patch('prproducer.creative_visual_selection.select_visual_assets',
                side_effect=lambda *a, **kw: calls.append(('score', kw['acquisition_only']))), \
                patch('prproducer.creative_server_orchestrator.prepare_assets',
                side_effect=lambda *a, **kw: (calls.append('prepare') or (prepared, {}))), \
                patch.object(stage, 'plan_selected',
                side_effect=lambda *a, **kw: calls.append(('semantic', a[2]))):
            stage.collect('Gold A intro', 'smoke', Path(t), 'db')
        self.assertEqual(calls, ['queries', 'retrieval', ('score', True), 'prepare', ('semantic', prepared)])

    def test_resume_preserves_completed_visual_selection(self):
        with tempfile.TemporaryDirectory() as t:
            assets = Path(t) / 'assets'; assets.mkdir()
            source = assets / 'selected.png'; source.touch()
            plan = inventory(); item = plan['sequences'][0]['assets'][0]
            candidate = {'path': str(source), 'cutout_decision': {'needs_cutout': True}}
            item['_fulfillment'] = {'mode': 'generate', 'result': candidate}
            (assets.parent / 'asset_selection.json').write_text(json.dumps([{
                'sequence': 'main', 'asset_order': 1, 'candidates': [candidate],
                'decision': {'selected_index': 0}}]))
            with patch('prproducer.creative_visual_selection.review_candidates') as review, patch(
                    'prproducer.creative_visual_selection.select_assets'):
                select_visual_assets(plan, assets, 'db', acquisition_only=True, resume=True)
            review.assert_not_called()
            self.assertEqual(item['_fulfillment']['result'], candidate)


    def test_mask_acquisition_requires_a_declared_consumer(self):
        ok = matte_inventory()
        # An intro mask now reveals the full-frame background at the opening.
        ok['sequences'][0]['assets'][0]['composition_role'] = 'background'
        self.assertEqual(stage.validate_acquisition(ok, {'case_id': 'smoke'}), [])
        orphan = matte_inventory()
        del orphan['sequences'][0]['assets'][1]['matte_target']
        self.assertTrue(any('matte_target' in e for e in
                            stage.validate_acquisition(orphan, {'case_id': 'smoke'})))

    def test_intro_mask_reveals_the_full_frame_background_only(self):
        foreground = matte_inventory()
        self.assertTrue(any('full-frame background' in e for e in
                            stage.validate_acquisition(foreground, {'case_id': 'smoke'})))
        value = matte_inventory(target=3, mask_order=2)
        value['sequences'][0]['assets'].append({**value['sequences'][0]['assets'][0], 'asset_order': 3,
            'composition_role': 'background', 'prompt': 'A warm studio backdrop'})
        self.assertEqual(stage.validate_acquisition(value, {'case_id': 'smoke'}), [])
        missing = inventory()
        missing['sequences'][0]['assets'][0]['composition_role'] = 'background'
        self.assertTrue(any('exactly one mask' in e for e in
                            stage.validate_acquisition(missing, {'case_id': 'smoke'})))

    def test_mask_consumer_must_be_a_visible_asset_in_this_sequence(self):
        for target, expected in ((99, 'not an asset_order'), (2, 'cannot matte itself')):
            value = matte_inventory(target=target)
            errors = stage.validate_acquisition(value, {'case_id': 'smoke'})
            self.assertTrue(any(expected in e for e in errors), (target, errors))

    def test_matte_target_is_rejected_on_a_non_mask_asset(self):
        value = inventory()
        value['sequences'][0]['assets'][0]['matte_target'] = 1
        self.assertTrue(any('only valid on an asset_class=mask' in e for e in
                            stage.validate_acquisition(value, {'case_id': 'smoke'})))

    def test_provider_is_inserted_right_after_its_consumer(self):
        from prproducer.creative_plan_adapter import matte_insertion_order
        assets = [{'asset_order': n, 'asset_class': 'semantic'} for n in range(1, 7)]
        assets[5] = {'asset_order': 6, 'asset_class': 'mask', 'matte_target': 2}
        self.assertEqual([a['asset_order'] for a in matte_insertion_order(assets)],
                         [1, 2, 6, 3, 4, 5])

    def test_sequences_without_a_mask_keep_their_step_order(self):
        from prproducer.creative_plan_adapter import matte_insertion_order
        assets = [{'asset_order': n, 'asset_class': 'semantic'} for n in range(1, 6)]
        self.assertEqual([a['asset_order'] for a in matte_insertion_order(assets)],
                         [1, 2, 3, 4, 5])

    def test_matte_pair_must_state_stacking_on_both_sides(self):
        assets = matte_inventory()['sequences'][0]['assets']
        self.assertEqual(stage.validate_matte_stacking(assets, matte_rows()), [])
        for side in ('mask_relations', 'consumer_relations'):
            rows = matte_rows(**{side: 'Appears in the composition alongside the emblem.'})
            self.assertTrue(stage.validate_matte_stacking(assets, rows),
                            f'{side} without stacking should fail')

    def test_matte_consumer_must_name_the_channel(self):
        assets = matte_inventory()['sequences'][0]['assets']
        rows = matte_rows(consumer_relations='Sits below the ink matte clip that reveals it.')
        self.assertTrue(any('channel' in e for e in stage.validate_matte_stacking(assets, rows)))

    def test_literal_track_references_are_rejected(self):
        assets = matte_inventory()['sequences'][0]['assets']
        rows = matte_rows(mask_relations='Layered above the emblem on video track 3 as its alpha matte.')
        self.assertTrue(any('literal track' in e for e in stage.validate_matte_stacking(assets, rows)))

    def test_training_plan_wording_passes_without_adjacency_words(self):
        """The annotated GT never says "immediately"; the rule must not demand it."""
        assets = matte_inventory()['sequences'][0]['assets']
        rows = matte_rows(
            mask_relations="Layered above the logo clip. Acts as the matte source, supplying the "
                           "mask shape for the logo clip using saturation mode.",
            consumer_relations="Layered below the smoke transition clip. Acts as the matte consumer, "
                               "where its visibility is constrained by the saturation of that clip.")
        self.assertEqual(stage.validate_matte_stacking(assets, rows), [])


    def test_matte_motion_follows_the_first_frame_like_the_training_gt(self):
        from asset_library.alpha_validation import matte_motion
        fade = lambda a, b: [(i / 10, a + (b - a) * i / 10) for i in range(11)]
        bright = matte_motion(fade(1.0, 0.0))
        self.assertIs(bright['reverse'], True)
        self.assertTrue(bright['persists_after_end'])
        dark = matte_motion(fade(0.0, 1.0))
        self.assertIs(dark['reverse'], False)
        self.assertFalse(dark['persists_after_end'])
        self.assertTrue(matte_motion([(0, 0.5), (1, 0.55)])['static'])

    def test_reveal_end_is_the_first_full_reveal_not_a_later_swing_back(self):
        from asset_library.alpha_validation import matte_motion
        swing = [(0.0, 1.0), (0.5, 0.4), (1.0, 0.0), (1.5, 0.6), (2.0, 1.0)]
        self.assertEqual(matte_motion(swing)['reveal_end_seconds'], 1.0)

    def test_measured_inversion_is_enforced_in_both_directions(self):
        assets = matte_inventory()['sequences'][0]['assets']
        for reverse, relations, should_fail in (
                (True, 'Sits below the ink matte clip, constrained by that alpha matte.', True),
                (True, 'Sits below the ink matte clip, constrained by its inverted alpha matte.', False),
                (False, 'Sits below the ink matte clip, constrained by its inverted alpha matte.', True),
                (False, 'Sits below the ink matte clip, its alpha matte without inversion.', False)):
            assets[1]['_fulfillment'] = {'result': {'compositing_decision': {'matte_reverse': reverse}}}
            errors = stage.validate_matte_stacking(assets, matte_rows(consumer_relations=relations))
            self.assertEqual(bool(errors), should_fail, (reverse, relations, errors))


    def test_task_modules_replace_only_their_slots(self):
        intro = stage.acquisition_prompt('intro')
        transition = stage.acquisition_prompt('transition')
        self.assertIn('exactly one grade finish', intro)
        self.assertNotIn('exactly one grade finish', transition)
        self.assertIn('(transition task)', transition)
        for prompt in (intro, transition, stage.acquisition_prompt('slideshow')):
            self.assertIn('"matte_target"', prompt)          # the schema shows the key
            self.assertIn('## Required composition classification', prompt)  # core kept
        with self.assertRaises(ValueError):
            stage.acquisition_prompt('documentary')

    def handoff_inventory(self, scenes, targets):
        assets, order = [], 1
        for _ in range(scenes):
            assets.append({'asset_order': order, 'type': 'video', 'composition_role': 'background',
                           'asset_class': 'semantic'}); order += 1
        for target in targets:
            assets.append({'asset_order': order, 'type': 'video', 'composition_role': 'effect',
                           'asset_class': 'mask', 'matte_target': target}); order += 1
        assets.append({'asset_order': order, 'type': 'audio', 'composition_role': None,
                       'asset_class': 'semantic'})
        return assets

    def test_transition_needs_one_mask_on_the_incoming_scene(self):
        self.assertEqual(stage.validate_handoffs(self.handoff_inventory(2, [2]), 'transition'), [])
        self.assertTrue(stage.validate_handoffs(self.handoff_inventory(2, []), 'transition'))
        self.assertTrue(stage.validate_handoffs(self.handoff_inventory(2, [1]), 'transition'))
        self.assertTrue(stage.validate_handoffs(self.handoff_inventory(3, [2, 3]), 'transition'))

    def test_slideshow_needs_a_mask_for_every_entering_scene(self):
        self.assertEqual(stage.validate_handoffs(self.handoff_inventory(3, [2, 3]), 'slideshow'), [])
        self.assertTrue(stage.validate_handoffs(self.handoff_inventory(3, [2]), 'slideshow'))
        self.assertTrue(stage.validate_handoffs(self.handoff_inventory(3, [2, 2]), 'slideshow'))

    def test_intro_has_no_handoff_requirements(self):
        self.assertEqual(stage.validate_handoffs(self.handoff_inventory(1, []), 'intro'), [])


    def test_dark_to_light_matte_is_normalizable_not_rejected(self):
        from asset_library.alpha_validation import matte_motion
        fade = [(i / 10, i / 10) for i in range(11)]
        motion = matte_motion(fade)
        self.assertFalse(motion['persists_after_end'])
        self.assertTrue(motion['normalizable'])
        partial = matte_motion([(i / 10, 0.6 * i / 10) for i in range(11)])
        self.assertFalse(partial['normalizable'])



    def test_prepared_handoff_matte_is_negated_trimmed_and_persists(self):
        import subprocess
        from asset_library.alpha_validation import require_effect_compositing
        from prproducer.creative_server_orchestrator import negate_matte, trim_matte_to_reveal
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp / 'matte.mp4'
            # 1 s black hold, then a white wipe across the frame, then 1 s white hold.
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=black:s=160x90:d=3:r=10',
                            '-vf', "geq=lum='if(gt(T,1)*lt(X,W*min(1,(T-1))),255,0)':cb=128:cr=128",
                            '-pix_fmt', 'yuv420p', str(source)], check=True)
            report = require_effect_compositing(source, 'video', tmp / 'v1', None, mask=True)
            motion = report['matte_motion']
            self.assertFalse(motion['persists_after_end'])
            self.assertTrue(motion['normalizable'])
            self.assertGreater(motion['reveal_start_seconds'], 0.8)
            negated = negate_matte(source, report['compositing']['matte_channel'], tmp)
            again = require_effect_compositing(negated, 'video', tmp / 'v2', None, mask=True)
            trimmed = trim_matte_to_reveal(negated, again, tmp)
            self.assertNotEqual(trimmed, negated)
            final = require_effect_compositing(trimmed, 'video', tmp / 'v3', None, mask=True)
            self.assertTrue(final['compositing']['matte_persists_after_end'])
            self.assertTrue(final['compositing']['matte_reverse'])
            self.assertLess(final['matte_motion']['duration_seconds'], 2.0)



if __name__ == '__main__':
    unittest.main()

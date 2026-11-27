import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from asset_library.alpha_validation import validate_effect_compositing
from prproducer.creative_visual_selection import validate_review
from prproducer.creative_asset_grounding import align_plans


class EffectCompositingPolicyTests(unittest.TestCase):
    def test_alpha_allows_normal(self):
        self.assertEqual(validate_effect_compositing({'usable': True}, None)['blend_mode'], 'normal')

    def test_opaque_requires_explicit_review(self):
        good = {'overlay_suitable': True, 'blend_mode': 'Screen',
                'compositing_reason': 'Bright snow particles on black backing.'}
        self.assertEqual(validate_effect_compositing({'usable': False}, good)['blend_mode'], 'screen')
        for bad in (None, {**good, 'overlay_suitable': False},
                    {**good, 'blend_mode': 'normal'}, {**good, 'blend_mode': 'unknown'},
                    {**good, 'compositing_reason': ''}):
            with self.subTest(decision=bad), self.assertRaises(ValueError):
                validate_effect_compositing({'usable': False}, bad)
        with self.assertRaises(ValueError):
            validate_effect_compositing({'usable': False}, good, mask=True)

    def test_review_rejects_unapproved_opaque_candidate(self):
        score = {'candidate_index': 0, 'aesthetic_quality': 9, 'query_alignment': 9,
                 'acceptable': True, 'reason': 'Snow overlay', 'overlay_suitable': True,
                 'blend_mode': 'screen', 'compositing_reason': 'Bright snow on black.'}
        evidence = [{'metadata': {'alpha_validation': {'usable': False}}}]
        item = {'composition_role': 'effect', 'type': 'video'}
        good = validate_review({'candidates': [copy.deepcopy(score)], 'selected_index': 0}, 1, item, evidence)
        self.assertEqual(good['selected_index'], 0)
        score.pop('blend_mode')
        bad = validate_review({'candidates': [score], 'selected_index': 0}, 1, item, evidence)
        self.assertIsNone(bad['selected_index'])

    def test_caption_alignment_preserves_reviewed_blend(self):
        plan = {k: 'Qualitative intent' for k in
                ('function', 'temporal_placement', 'spatial_layout', 'clip_relations', 'effect_behavior')}
        decision = {'blend_mode': 'screen', 'compositing_reason': 'Bright snow on black.'}
        steps = [{'source': {'type': 'video', '_fulfillment': {'result': {'compositing_decision': decision}}},
                  'semantic_plan': [plan]}]
        with tempfile.TemporaryDirectory() as directory:
            with patch('prproducer.creative_asset_grounding.ask', return_value={
                    'steps': [{'step': 0, 'plan': copy.deepcopy(plan)}]}) as ask:
                align_plans(steps, {}, Path(directory))
                self.assertEqual(ask.call_args.args[1][0]['compositing_decision'], decision)
        self.assertIn('Use screen blending', steps[0]['semantic_plan'][0]['effect_behavior'])


if __name__ == '__main__':
    unittest.main()

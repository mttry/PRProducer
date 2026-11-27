import unittest

import plan


class EffectPlanningPromptTest(unittest.TestCase):
    def test_temporal_guidance_is_qualitative(self):
        for single in (False, True):
            prompt = plan.system_prompt('five-fields', False, single)
            self.assertIn('Do not specify\n  numeric timestamps', prompt)
            self.assertIn('Cover the entire sequence', prompt)
            self.assertNotIn('State each item\'s intended start and end in', prompt)
            self.assertNotIn('may contain explicit second-based intervals', prompt)

    def test_five_fields_includes_vocabulary_in_both_topologies(self):
        for single in (False, True):
            for library in (False, True):
                with self.subTest(single=single, library=library):
                    prompt = plan.system_prompt('five-fields', library, single)
                    self.assertIn('## Training-backed editing effect vocabulary', prompt)
                    self.assertIn('not general art direction', prompt)
                    self.assertIn('Do not turn adjectives', prompt)
                    self.assertIn('effect_behavior` is `None`', prompt)
                    for field in ('function', 'temporal_placement', 'spatial_layout',
                                  'clip_relations', 'effect_behavior'):
                        self.assertIn('"' + field + '"', prompt)

    def test_legacy_schema_is_unchanged_by_vocabulary(self):
        prompt = plan.system_prompt('v4', library_aware=False)
        with open(plan.PROMPT_SEQ_V4) as handle:
            self.assertEqual(prompt, handle.read())
        self.assertNotIn('## Training-backed editing effect vocabulary', prompt)

    def test_generated_images_keep_text_separate(self):
        for single in (False, True):
            for library in (False, True):
                with self.subTest(single=single, library=library):
                    prompt = plan.system_prompt('five-fields', library, single)
                    self.assertIn('## Keep generated images and text independent', prompt)
                    self.assertIn('no captions, greetings, slogans', prompt)
                    self.assertIn('not to add text, typography or labels', prompt)
                    self.assertIn('separate `type: text` items', prompt)
                    self.assertIn('letter-shaped logo such as M', prompt)

    def test_image_generation_prompts_omit_watermark_wording(self):
        for single in (False, True):
            for library in (False, True):
                with self.subTest(single=single, library=library):
                    prompt = plan.system_prompt('five-fields', library, single)
                    self.assertIn('omit watermark-related wording entirely', prompt)
                    self.assertIn('`no watermark`', prompt)
                    self.assertIn('`去水印`', prompt)
                    self.assertNotIn('not to add text, typography, labels or watermarks', prompt)

    def test_reviewer_replacement_prompts_omit_watermark_wording(self):
        from prproducer.creative_visual_selection import REVIEW_PROMPT
        self.assertIn('In improved_generation_prompt, omit watermark-related wording entirely',
                      REVIEW_PROMPT)
        self.assertIn('"no watermark"', REVIEW_PROMPT)
        self.assertIn('not to assessing visible defects in candidates', REVIEW_PROMPT)

    def test_effect_categories_are_not_media_types(self):
        for single in (False, True):
            for library in (False, True):
                with self.subTest(single=single, library=library):
                    prompt = plan.system_prompt('five-fields', library, single)
                    self.assertIn('NEVER valid values of `type`', prompt)
                    self.assertIn('`asset_class: effect`, `effect_role: grade_finish`', prompt)
                    self.assertIn('check every item', prompt)


if __name__ == '__main__':
    unittest.main()

import copy
import unittest

import plan


class CompositionRoleTest(unittest.TestCase):
    def item(self, kind, role, asset_class=None):
        item = dict(type=kind, composition_role=role, asset_class=asset_class,
                    asset_order=1, query='gold tree' if kind != 'text' else None,
                    text_content='Happy New Year' if kind == 'text' else None)
        item.update(dict.fromkeys(('function', 'temporal_placement', 'spatial_layout',
                                  'clip_relations', 'effect_behavior'), 'None'))
        return item

    def errors(self, item):
        return plan.validate({'sequences': [{'sequence_id': 'intro', 'assets': [item]}],
                              'final_sequence_id': 'intro'}, {}, schema='five-fields')

    def test_supported_roles_and_audio(self):
        for kind, role, library in [('image', 'foreground', 'semantic'),
                                    ('video', 'background', 'semantic'),
                                    ('video', 'effect', 'effect'),
                                    ('video', 'effect', 'mask'),
                                    ('text', 'text', None), ('audio', None, 'semantic')]:
            with self.subTest(kind=kind, role=role, library=library):
                self.assertEqual(self.errors(self.item(kind, role, library)), [])

    def test_missing_or_conflicting_role_is_rejected(self):
        item = self.item('image', 'foreground', 'semantic')
        missing = copy.deepcopy(item)
        del missing['composition_role']
        self.assertTrue(self.errors(missing))
        for role in ('semantic', 'decoration', 'text', None):
            item['composition_role'] = role
            self.assertTrue(self.errors(item))
        self.assertTrue(self.errors(self.item('image', 'foreground', 'effect')))
        self.assertTrue(self.errors(self.item('text', 'foreground')))

    def test_prompt_requires_classification_in_all_five_field_modes(self):
        for single in (True, False):
            for library in (True, False):
                prompt = plan.system_prompt('five-fields', library, single)
                self.assertIn('"composition_role":', prompt)
                self.assertIn('## Required composition classification', prompt)
                self.assertIn('Audio and nested sequence references use composition_role null', prompt)

    def test_legacy_prompt_unchanged(self):
        self.assertNotIn('composition_role', plan.system_prompt('v4', False))

    def test_fulfillment_preserves_role_and_library_route(self):
        from unittest.mock import patch
        item = self.item('image', 'background', 'semantic')
        with patch.object(plan.R, 'search_local', return_value=[]) as search:
            plan.fulfill({'sequences': [{'assets': [item]}]}, stock=False)
        self.assertEqual(item['composition_role'], 'background')
        self.assertEqual(search.call_args.kwargs['aclass'], 'semantic')


if __name__ == '__main__':
    unittest.main()

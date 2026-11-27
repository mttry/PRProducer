import copy
import unittest
from prproducer.creative_scene_locality import local_scene_payload, finale_timing_contract, validate_finale_timing


class SceneLocalityTest(unittest.TestCase):
    def test_provenance_is_separated_without_mutating_sources(self):
        assets = [{'asset_order': i, 'acquisition': {'asset_order': i, 'type': kind,
                   'composition_role': role}, 'prepared_source': {'path': 'frozen', 'caption': 'unchanged',
                   'temporal_selection': {'reason': 'in the latter part of the finale',
                       'insertion_duration_seconds': 2.8, 'source_start_seconds': 10, 'source_end_seconds': 12.8}}}
                  for i, kind, role in ((1, 'video', 'background'), (2, 'image', 'foreground'), (3, 'text', 'text'))]
        payload = {'original_request': {'user_query': 'whole film', 'asset_inventory': []},
                   'film_target': 'whole film target', 'scene_role': 'finale', 'selected_assets': assets,
                   'scene_timing': {'duration_seconds': 4.379, 'main_start_seconds': 6.622,
                                    'main_end_seconds': 11.001, 'entrance_seconds': 1.068, 'exit_seconds': 0}}
        old = copy.deepcopy(payload)
        new, audit = local_scene_payload(payload)
        self.assertEqual(payload, old)
        self.assertNotIn('film_target', new)
        self.assertNotIn('main_start_seconds', new['scene_timing'])
        self.assertEqual(new['scene_timing']['local_start_seconds'], 0)
        self.assertEqual(new['selected_assets'][0]['prepared_source']['temporal_selection']['source_start_seconds'], 10)
        self.assertNotIn('insertion_duration_seconds', new['selected_assets'][1]['prepared_source']['temporal_selection'])
        self.assertEqual(audit['temporal_selection_provenance'][1]['insertion_duration_seconds'], 2.8)
        self.assertEqual(new['selected_assets'][1]['prepared_source']['path'], 'frozen')

    def test_conflicting_late_entrance_is_rejected(self):
        assets = [{'asset_order': 1, 'type': 'image', 'composition_role': 'foreground'},
                  {'asset_order': 2, 'type': 'text', 'composition_role': 'text'}]
        spec = finale_timing_contract(assets)
        rows = [{k: v for k, v in e.items() if k != 'element'} for e in spec['elements']]
        self.assertEqual(validate_finale_timing(assets, rows, spec['sequence_target_sentence']), [])
        rows[0]['temporal_placement'] = 'Enters in the latter part of the scene.'
        self.assertTrue(validate_finale_timing(assets, rows, spec['sequence_target_sentence']))
        rows[0]['temporal_placement'] = spec['elements'][0]['temporal_placement']
        self.assertTrue(validate_finale_timing(assets, rows,
            spec['sequence_target_sentence'] + ' The logo appears after the background establishes.'))

    def test_delayed_atmosphere_is_not_a_delayed_brand(self):
        assets = [{'asset_order': 1, 'type': 'image', 'composition_role': 'foreground'},
                  {'asset_order': 2, 'type': 'text', 'composition_role': 'text'}]
        spec = finale_timing_contract(assets)
        rows = [{k: v for k, v in e.items() if k != 'element'} for e in spec['elements']]
        target = (spec['sequence_target_sentence'] +
                  ' The light-leak atmosphere enters after the backdrop establishes and fades out during the closing portion.')
        self.assertEqual(validate_finale_timing(assets, rows, target), [])
        target = (spec['sequence_target_sentence'] +
                  " The emblem, then 'OLIVA', then 'TRATTORIA' fade in rapidly early in the scene, "
                  "the bokeh joins after the entrance window, the completed group holds through the main body.")
        self.assertEqual(validate_finale_timing(assets, rows, target), [])
        for suffix in [' The logo appears after the background establishes.',
                       ' After the backdrop establishes, the wordmark fades in.',
                       ' The brand group enters in the final portion.',
                       ' The logo appears in the next scene.']:
            self.assertTrue(validate_finale_timing(assets, rows, spec['sequence_target_sentence'] + suffix), suffix)


if __name__ == '__main__':
    unittest.main()

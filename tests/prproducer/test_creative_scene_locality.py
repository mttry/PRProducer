import copy
import unittest
from prproducer.creative_scene_locality import local_scene_payload, validate_finale_timing


# Model-style finale rows: entrances timed from the sequence start, every element held to the end.
TARGET = 'The logo and brand name enter early and remain fully visible through the end.'


def ROWS():
    return [{'asset_order': 1, 'temporal_placement': 'Enters at 0.3 s and holds for the rest of the scene.',
             'effect_behavior': 'Fades in over 0.4 s, then holds fully opaque.'},
            {'asset_order': 2, 'temporal_placement': 'Enters at 0.7 s and remains visible through the end.',
             'effect_behavior': 'Fades in over 0.4 s, then holds fully opaque.'}]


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
        rows, target = ROWS(), TARGET
        self.assertEqual(validate_finale_timing(assets, rows, target), [])
        rows[0]['temporal_placement'] = 'Enters in the latter part of the scene.'
        self.assertTrue(validate_finale_timing(assets, rows, target))
        rows = ROWS()
        self.assertTrue(validate_finale_timing(assets, rows,
            target + ' The logo appears after the background establishes.'))

    def test_delayed_atmosphere_is_not_a_delayed_brand(self):
        assets = [{'asset_order': 1, 'type': 'image', 'composition_role': 'foreground'},
                  {'asset_order': 2, 'type': 'text', 'composition_role': 'text'}]
        rows = ROWS()
        target = (TARGET +
                  ' The light-leak atmosphere enters after the backdrop establishes and fades out during the closing portion.')
        self.assertEqual(validate_finale_timing(assets, rows, target), [])
        target = (TARGET +
                  " The emblem, then 'OLIVA', then 'TRATTORIA' fade in rapidly early in the scene, "
                  "the bokeh joins after the entrance window, the completed group holds through the main body.")
        self.assertEqual(validate_finale_timing(assets, rows, target), [])
        for suffix in [' The logo appears after the background establishes.',
                       ' After the backdrop establishes, the wordmark fades in.',
                       ' The brand group enters in the final portion.',
                       ' The logo appears in the next scene.']:
            self.assertTrue(validate_finale_timing(assets, rows, TARGET + suffix), suffix)


if __name__ == '__main__':
    unittest.main()

import copy
import unittest

from prproducer.creative_fixed_tracks import apply_fixed_tracks, fixed_main_tracks


def plan():
    return {'schema_version': 'asset_collector_composite_plan.v3', 'final_sequence_id': 'main',
            'sequences': [{'sequence_id': 'main', 'assets': [
                {'asset_order': 1, 'type': 'sequence'},
                {'asset_order': 2, 'type': 'sequence'},
                {'asset_order': 3, 'type': 'sequence'},
                {'asset_order': 4, 'type': 'video', 'asset_class': 'mask', 'matte_target': 2},
                {'asset_order': 5, 'type': 'video', 'asset_class': 'mask', 'matte_target': 3},
                {'asset_order': 6, 'type': 'audio'}]}]}


def insert(alias, track):
    return {'tool': 'create_clip_from_project_item', 'args': {
        'clipAlias': alias, 'trackType': 'video', 'trackIndex': track,
        'startTimeSeconds': 6.622, 'endTimeSeconds': 10.997}}


class FixedTracksTest(unittest.TestCase):
    def test_provider_self_binding_redirects_only_to_unique_planned_consumer(self):
        tracks=fixed_main_tracks(plan())
        calls=[insert('mask2',3),{'tool':'apply_track_matte_component','args':{
            'clipAlias':'mask2','matteVideoTrackIndex':3,'compositeUsing':'matte_luma','reverse':True}}]
        original=copy.deepcopy(calls)
        result,changes,_=apply_fixed_tracks(calls,tracks['main',5],{'finale':tracks['main',3]})
        self.assertEqual(calls,original)
        self.assertEqual(result[1]['args'],dict(calls[1]['args'],clipAlias='finale',matteVideoTrackIndex=4))
        self.assertTrue(changes)

    def test_provider_unknown_or_ambiguous_consumer_is_not_guessed(self):
        tracks=fixed_main_tracks(plan())
        for target,previous in [('unknown',{'finale':tracks['main',3]}),
                ('mask2',{'a':tracks['main',3],'b':tracks['main',3]})]:
            calls=[insert('mask2',3),{'tool':'apply_track_matte_component','args':{'clipAlias':target,'matteVideoTrackIndex':4}}]
            with self.assertRaises(ValueError):apply_fixed_tracks(calls,tracks['main',5],previous)

    def test_three_scenes_two_masks_and_audio(self):
        tracks = fixed_main_tracks(plan())
        self.assertEqual([tracks['main', i]['trackIndex'] for i in (1, 2, 4, 3, 5)],
                         [0, 1, 2, 3, 4])
        self.assertEqual(tracks['main', 2]['matteVideoTrackIndex'], 2)
        self.assertEqual(tracks['main', 3]['matteVideoTrackIndex'], 4)
        self.assertEqual(tracks['main', 6], {'trackType': 'audio', 'trackIndex': 0})

    def test_comp06_reuse_is_corrected_with_its_forward_matte_reference(self):
        tracks = fixed_main_tracks(plan())
        calls = [insert('finale', 2), {'tool': 'apply_track_matte_component', 'args': {
            'clipAlias': 'finale', 'matteVideoTrackIndex': 3,
            'compositeUsing': 'matte_luma', 'reverse': True}},
            {'tool': 'set_clip_opacity', 'args': {'clipAlias': 'finale', 'opacity': 100}}]
        original = copy.deepcopy(calls)
        result, changes, bound = apply_fixed_tracks(calls, tracks['main', 3])
        self.assertEqual(calls, original)
        self.assertEqual(result[0]['args']['trackIndex'], 3)
        self.assertEqual(result[0]['args']['startTimeSeconds'], 6.622)
        self.assertEqual(result[1]['args'], dict(calls[1]['args'], matteVideoTrackIndex=4))
        self.assertEqual(result[2], calls[2])
        self.assertEqual(len(changes), 2)
        self.assertEqual(apply_fixed_tracks(result, tracks['main', 3])[1], [])
        provider, _, _ = apply_fixed_tracks([insert('mask2', 3)], tracks['main', 5], bound)
        self.assertEqual(provider[0]['args']['trackIndex'], 4)

    def test_provider_step_can_update_an_existing_consumer(self):
        tracks = fixed_main_tracks(plan())
        calls = [insert('mask2', 3), {'tool': 'apply_track_matte_component', 'args': {
            'clipAlias': 'finale', 'matteVideoTrackIndex': 3, 'reverse': True}}]
        result, _, _ = apply_fixed_tracks(calls, tracks['main', 5], {'finale': tracks['main', 3]})
        self.assertEqual(result[1]['args']['matteVideoTrackIndex'], 4)

    def test_no_masks_and_non_composite(self):
        p = plan()
        p['sequences'][0]['assets'] = p['sequences'][0]['assets'][:3]
        self.assertEqual([v['trackIndex'] for v in fixed_main_tracks(p).values()], [0, 1, 2])
        p.pop('schema_version')
        self.assertEqual(fixed_main_tracks(p), {})

    def test_ambiguous_or_unplanned_bindings_fail(self):
        fixed = {'trackType': 'video', 'trackIndex': 0}
        for calls in ([], [insert('a', 0), insert('b', 0)],
                      [insert('a', 0), {'tool': 'apply_track_matte_component', 'args': {
                          'clipAlias': 'a', 'matteVideoTrackIndex': 1}}]):
            with self.assertRaises(ValueError):
                apply_fixed_tracks(calls, fixed)
        with self.assertRaises(ValueError):
            apply_fixed_tracks([insert('a', 0)], fixed, {'a': fixed})
        p = plan()
        p['sequences'][0]['assets'][4]['matte_target'] = 2
        with self.assertRaises(ValueError):
            fixed_main_tracks(p)


if __name__ == '__main__':
    unittest.main()

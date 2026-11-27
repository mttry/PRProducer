import unittest

from v3_timebase_transform import (
    convert_state, convert_target, renderer_clock_base, source_base,
)


class TimebaseTransformTest(unittest.TestCase):
    def test_uses_renderer_clock_for_all_five_baselines(self):
        self.assertEqual(renderer_clock_base(3, 12, [4]), 3)  # video
        self.assertEqual(renderer_clock_base(3600.5, 2, [3601]), 3600.5)  # still
        self.assertEqual(renderer_clock_base(0, 2, [3600.5]), 3600)  # old still
        self.assertEqual(renderer_clock_base(0, 2, [0.5]), 0)  # text
        self.assertEqual(renderer_clock_base(0, 2, [3600.5]), 3600)  # old text

    def test_source_interval_preserves_trim(self):
        self.assertEqual(source_base(3600.5), 3600)
        calls = [
            {'tool': 'create_clip_from_project_item', 'args': {
                'trackIndex': 0, 'startTimeSeconds': 2, 'endTimeSeconds': 4,
                'sourceInSeconds': 3600.5, 'sourceOutSeconds': 3602.5}},
            {'tool': 'set_clip_opacity', 'args': {'opacity': {
                'timeSeconds': [3600.5, 3601.5], 'values': [0, 100]}}},
        ]
        converted, counts = convert_target(calls, 'image', {'project': {'sequences': []}})
        self.assertEqual(converted[0]['args']['sourceInSeconds'], 0.5)
        self.assertEqual(converted[0]['args']['sourceOutSeconds'], 2.5)
        self.assertEqual(converted[1]['args']['opacity']['timeSeconds'], [2.0, 3.0])
        self.assertEqual(counts['target_keyframe_times'], 2)

    def test_text_insert_and_animation(self):
        calls = [
            {'tool': 'insert_graphic_clip', 'args': {'trackIndex': 2, 'startTimeSeconds': 4,
                                                   'durationSeconds': 3, 'name': 'Title'}},
            {'tool': 'add_graphic_text_layer', 'args': {'position': {
                'timeSeconds': [0, 1], 'values': [[0, 0], [1, 1]]}}},
        ]
        converted, _ = convert_target(calls, 'text_graphic', {'project': {'sequences': []}})
        self.assertEqual(converted[0]['tool'], 'insert_text_clip')
        self.assertEqual(converted[0]['args']['endTimeSeconds'], 7)
        self.assertEqual(converted[0]['args']['sourceInSeconds'], 0)
        self.assertEqual(converted[0]['args']['sourceOutSeconds'], 3)
        self.assertEqual(converted[1]['args']['position']['timeSeconds'], [4.0, 5.0])

    def test_empty_set_matte_optional_properties_use_executor_defaults(self):
        calls = [{'tool': 'apply_set_matte_effect', 'args': {
            'matteReference': None, 'useForMatte': None, 'ifLayerSizesDiffer': None}}]
        converted, _ = convert_target(calls, 'none', {'project': {'sequences': []}})
        self.assertEqual(converted[0]['args'], {'matteReference': None})

    def test_state_old_still_clock(self):
        state = {'project': {'sequences': [{'video_tracks': [{'clips': [{
            'project_item': {'node_id': 'asset1', 'is_sequence': False},
            'startTimeSeconds': 5, 'endTimeSeconds': 7,
            'sourceInSeconds': 0, 'sourceOutSeconds': 2,
            'components': [{'component': 'opacity', 'properties': {'opacity': {
                'timeSeconds': [3600, 3601], 'values': [0, 100]}}}]}
        ]}], 'audio_tracks': []}]}}
        converted, _ = convert_state(state, {'asset1': 'image'})
        times = converted['project']['sequences'][0]['video_tracks'][0]['clips'][0]['components'][0]['properties']['opacity']['timeSeconds']
        self.assertEqual(times, [5.0, 6.0])


if __name__ == '__main__':
    unittest.main()

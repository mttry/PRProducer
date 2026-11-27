import copy
import tempfile
import unittest
from pathlib import Path

from ffmpeg_online_rl_env import FFmpegOnlineRLConfig, FFmpegOnlineRLEnvironment, RenderablePremiereState
from test_ffmpeg_online_rl_env import sample_state


class GraphicEndTimeCompatibilityTests(unittest.TestCase):
    def test_end_time_only_graphic_has_positive_duration_and_event(self):
        state = RenderablePremiereState(sample_state(), empty=False)
        call = {'tool': 'insert_graphic_clip', 'args': {
            'clipAlias': 'clip:text', 'trackIndex': 0,
            'startTimeSeconds': 3.003, 'endTimeSeconds': 7.007,
            'name': 'Connected Ideas'}}
        before = copy.deepcopy(call)
        self.assertTrue(state.apply_call(call, default_sequence='sequence:seq1'))
        clip = state.clips_by_alias['clip:text']
        self.assertAlmostEqual(clip['duration']['seconds'], 4.004)
        self.assertAlmostEqual(clip['end']['seconds'], 7.007)
        self.assertEqual(call, before)
        self.assertEqual(state.compatibility_events[0]['code'], 'graphic_duration_from_end')

    def test_explicit_duration_retains_precedence_and_source_in(self):
        state = RenderablePremiereState(sample_state(), empty=False)
        self.assertTrue(state.apply_call({'tool': 'insert_graphic_clip', 'args': {
            'clipAlias': 'clip:text', 'startTimeSeconds': 2,
            'durationSeconds': 4, 'endTimeSeconds': 20, 'sourceInSeconds': 3600}},
            default_sequence='sequence:seq1'))
        clip = state.clips_by_alias['clip:text']
        self.assertEqual(clip['end']['seconds'], 6)
        self.assertEqual(clip['in_point']['seconds'], 3600)
        self.assertEqual(clip['out_point']['seconds'], 3604)
        self.assertEqual(state.compatibility_events, [])

    def test_environment_records_only_current_step_compatibility_events(self):
        import json
        with tempfile.TemporaryDirectory(prefix='text-compat-') as folder:
            root = Path(folder)
            template = root / 'state.json'
            template.write_text(json.dumps(sample_state()))
            env = FFmpegOnlineRLEnvironment(FFmpegOnlineRLConfig(
                state_json=template, sequence='seq1', media_root=root,
                output_dir=root / 'out', dry_run=True))
            first = env.step({'ToolCalls': [{'tool': 'insert_graphic_clip', 'args': {
                'startTimeSeconds': 2, 'endTimeSeconds': 10, 'name': 'Happy New Year'}}]},
                default_sequence_alias='sequence:seq1', compute_legacy_reward=False,
                render_observation=False)
            self.assertEqual(first['compatibilityEvents'][0]['code'], 'graphic_duration_from_end')
            second = env.step({'ToolCalls': [{'tool': 'insert_graphic_clip', 'args': {
                'startTimeSeconds': 3, 'durationSeconds': 2, 'name': 'Second'}}]},
                default_sequence_alias='sequence:seq1', compute_legacy_reward=False,
                render_observation=False)
            self.assertEqual(second['compatibilityEvents'], [])


if __name__ == '__main__':
    unittest.main()

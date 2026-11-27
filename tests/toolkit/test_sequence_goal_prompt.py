import unittest
from sequence_goal_prompt import sequence_goal_prompt


class SequenceGoalTests(unittest.TestCase):
    def test_only_role_and_overall_are_included(self):
        text = sequence_goal_prompt({'sequence_context': {
            'role': 'Final composition', 'caption': {'path': '/private/video.mp4',
            'annotation': {'overall_description': 'Light grows, then the logo appears.',
                           'temporal_segments': [{'time_range': '99-100s'}]}}},
            'post_step_video_caption': 'DO NOT LEAK', 'gt_tool_calls_decoded': 'TARGET'})
        self.assertIn('Light grows, then the logo appears.', text)
        for excluded in ('/private', '99-100s', 'DO NOT LEAK', 'TARGET'):
            self.assertNotIn(excluded, text)

    def test_missing_overall_is_explicit(self):
        with self.assertRaisesRegex(ValueError, 'missing_sequence_goal:desired_outcome'):
            sequence_goal_prompt({'sequence_context': {'role': 'Final', 'caption': {}}})


if __name__ == '__main__':
    unittest.main()

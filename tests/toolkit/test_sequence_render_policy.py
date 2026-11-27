import unittest

from sequence_render_policy import sequence_render_policy


class SequenceRenderPolicyTests(unittest.TestCase):
    def test_empty_placeholder_does_not_require_render(self):
        policy = sequence_render_policy({"video_tracks": [], "audio_tracks": []})
        self.assertEqual(policy["mode"], "empty_placeholder")
        self.assertFalse(policy["base_render_required"])
        self.assertIsNone(policy["duration_seconds"])

    def test_single_visual_clip_recovers_timeline_duration(self):
        policy = sequence_render_policy({
            "video_tracks": [{"clips": [{"end": {"seconds": 4.25}}]}],
            "audio_tracks": [],
        })
        self.assertEqual(policy["mode"], "single_visual_clip")
        self.assertFalse(policy["base_render_required"])
        self.assertEqual(policy["duration_seconds"], 4.25)

    def test_composite_visual_sequence_requires_render(self):
        policy = sequence_render_policy({
            "videoTracks": [{"clips": [
                {"endTimeSeconds": 2.0}, {"endTimeSeconds": 3.0},
            ]}],
        })
        self.assertEqual(policy["mode"], "composite_visual")
        self.assertTrue(policy["base_render_required"])
        self.assertEqual(policy["duration_seconds"], 3.0)

    def test_disabled_clip_does_not_make_sequence_composite(self):
        policy = sequence_render_policy({
            "videoTracks": [{"clips": [
                {"endTimeSeconds": 2.0},
                {"endTimeSeconds": 3.0, "disabled": True},
            ]}],
        })
        self.assertEqual(policy["mode"], "single_visual_clip")


if __name__ == "__main__":
    unittest.main()

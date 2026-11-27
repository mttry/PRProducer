import copy
import unittest
from prproducer.audio_caption_input import replace_audio_inputs, validate


class AudioInputTests(unittest.TestCase):
    def caption(self, path):
        return {"caption": {"overall_description": path, "temporal_segments": [
            {"start_seconds": 0, "end_seconds": 1, "description": "Music"}]}}

    def test_preserves_all_other_evidence_and_targets(self):
        row = {"audios": ["a.mp3", "b.mp3"], "videos": ["state.mp4"],
               "messages": [{"role": "user", "content": "State <video> Source <audio> Next <audio>"},
                            {"role": "assistant", "content": "GT target"}], "reference": "GT", "metadata": {"step": 1}}
        original = copy.deepcopy(row)
        result = replace_audio_inputs(row, self.caption)
        self.assertEqual(row, original)
        self.assertEqual(result["audios"], [])
        self.assertNotIn("<audio>", result["messages"][0]["content"])
        self.assertIn("<video>", result["messages"][0]["content"])
        self.assertEqual(result["messages"][1], original["messages"][1])
        for key in ("videos", "reference", "metadata"):
            self.assertEqual(result[key], original[key])

    def test_non_audio_unchanged(self):
        row = {"audios": [], "messages": [{"role": "user", "content": "Source <image>"}]}
        self.assertEqual(replace_audio_inputs(row, self.caption), row)

    def test_missing_placeholder_fails_before_api(self):
        with self.assertRaises(ValueError):
            replace_audio_inputs({"audios": ["a"], "messages": []}, self.caption)

    def test_bad_timestamps(self):
        for a, b in [(1, 0), (-1, 1), (0, float("nan")), (0, 10), (True, 1)]:
            with self.assertRaises(ValueError):
                validate({"overall_description": "Music", "temporal_segments": [
                    {"start_seconds": a, "end_seconds": b, "description": "Music"}]}, 1)

    def test_caption_failure_not_silently_skipped(self):
        def failure(path):
            raise RuntimeError("Service failed")
        with self.assertRaises(RuntimeError):
            replace_audio_inputs({"audios": ["a"], "messages": [{"role": "user", "content": "<audio>"}]}, failure)


if __name__ == "__main__":
    unittest.main()

import copy
import json
import unittest
from unittest.mock import Mock

from prproducer.state_audio_caption_input import enrich_state_audio_clips, expand_id
from prproducer.audio_caption_input import replace_audio_inputs


class StateAudioTests(unittest.TestCase):
    def row(self):
        state = {"project": {"sequences": [{"audio_tracks": [{"index": 1, "clips": [
            {"node_id": "c1", "name": "Music", "startTimeSeconds": 0, "sourceInSeconds": 1,
             "sourceOutSeconds": 3, "disabled": False},
            {"node_id": "c2", "name": "Music", "startTimeSeconds": 2, "sourceInSeconds": 3,
             "sourceOutSeconds": 7, "reversed": True}]}], "video_tracks": [{"clips": [{"name": "Logo"}]}]}]}}
        return {"audios": [], "videos": ["state.mp4"], "metadata": {"case_id": "test"},
                "messages": [{"role": "user", "content": "<video>\nproject_state_json:\n" + json.dumps(state) + "\n\nSemantic plan:\n[]"},
                             {"role": "assistant", "content": "GT target"}], "reference": "unchanged"}

    def state(self, row):
        text = row["messages"][0]["content"].split("project_state_json:\n")[1]
        return json.JSONDecoder().raw_decode(text)[0]

    def test_every_clip_and_preservation(self):
        row = self.row()
        original = copy.deepcopy(row)
        captioner = Mock(return_value={"caption": {"overall_description": "Music", "temporal_segments": []}, "model": "test"})
        result = enrich_state_audio_clips(row, captioner, lambda c, m: "same.mp3", lambda p: True)
        self.assertEqual(captioner.call_count, 1)
        new = self.state(result)
        for clip in new["project"]["sequences"][0]["audio_tracks"][0]["clips"]:
            self.assertEqual(clip.pop("audio_caption")["time_basis"], "source_media_seconds")
        self.assertEqual(new, self.state(original))
        self.assertEqual(row, original)
        self.assertEqual(result["messages"][1], original["messages"][1])
        self.assertEqual(result["videos"], row["videos"])
        self.assertTrue(result["messages"][0]["content"].endswith("\n\nSemantic plan:\n[]"))

    def test_no_stream_is_not_fabricated_caption(self):
        captioner = Mock()
        result = enrich_state_audio_clips(self.row(), captioner, lambda c,m: "nested.mp4", lambda p: False)
        captioner.assert_not_called()
        self.assertTrue(all(e["status"] == "no_audio_stream" for e in result["state_audio_caption_evidence"]))

    def test_unresolved_clip_does_not_hide_other_clip(self):
        def resolve(clip, metadata):
            if clip["node_id"] == "c1":
                raise FileNotFoundError("missing")
            return "music.mp3"
        result = enrich_state_audio_clips(self.row(), lambda p: {"caption": {}}, resolve, lambda p: True)
        self.assertEqual([e["status"] for e in result["state_audio_caption_evidence"]], ["unavailable", "available"])

    def test_multitoken_local_id(self):
        self.assertEqual(expand_id("<|L01|><|L02|>", {"localIdMap": list(range(100))}), "66")


if __name__ == "__main__":
    unittest.main()

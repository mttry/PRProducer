import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prproducer.creative_caption_input import prepare_audio


class CreativeCaptionTests(unittest.TestCase):
    def test_audio_source_and_local_state_id_use_same_live_caption(self):
        state = {"project": {"sequences": [{"audio_tracks": [{"index": 0,
            "clips": [{"node_id": "<|L01|>", "project_item": {"node_id": "<|L00|>"}}]}]}]}}
        row = {"metadata": {"localIdMap": ["000f1234", "000fabcd"]},
               "audios": ["/music.mp3"], "messages": [{"role": "user",
               "content": "<audio>\nproject_state_json:\n" + json.dumps(state)}]}
        record = {"model": "qwen3.5-omni-flash", "caption": {
            "overall_description": "Instrumental music", "temporal_segments": []}}
        with tempfile.TemporaryDirectory() as directory, \
             patch("prproducer.creative_caption_input.caption_audio", return_value=record) as call, \
             patch("prproducer.state_audio_caption_input.has_audio_stream", return_value=True):
            # The enrich helper's default probe was bound at function definition.
            with patch("prproducer.creative_caption_input.enrich_state_audio_clips") as enrich:
                from prproducer.state_audio_caption_input import enrich_state_audio_clips
                enrich.side_effect = lambda row, captioner, resolver: enrich_state_audio_clips(
                    row, captioner, resolver, probe=lambda path: True)
                actual, evidence = prepare_audio(row, Path(directory), {"000f1234": "/music.mp3"})
            self.assertEqual(call.call_count, 1)
            self.assertEqual(actual["audios"], [])
            self.assertNotIn("<audio>", actual["messages"][0]["content"])
            self.assertIn('"status":"available"', actual["messages"][0]["content"])
            self.assertEqual(len(evidence), 1)

    def test_missing_audio_binding_fails(self):
        row = {"messages": [{"role": "user", "content": "<audio>"}], "audios": []}
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises((ValueError, IndexError)):
                prepare_audio(row, Path(directory), {})


if __name__ == "__main__":
    unittest.main()

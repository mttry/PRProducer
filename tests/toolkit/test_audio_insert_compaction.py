import copy
import unittest

from atomic_tool_call_converter import convert_tool_call_to_atomic_v1
from implicit_tool_call_bindings import complete_implicit_create_bindings, strip_implicit_create_bindings


class AudioInsertCompactionTests(unittest.TestCase):
    def test_video_only_audio_pair_is_omitted_and_restored(self):
        for extra in ({}, {"audioTrackIndex": -1}):
            call = {"tool": "create_clip_from_project_item", "args": {
                "trackType": "video", "trackIndex": 0,
                "startTimeSeconds": 0, "endTimeSeconds": 2.5,
                "sourceInSeconds": 0, "sourceOutSeconds": 2.5,
                "suppressLinkedAudio": True, **extra,
            }}
            original = copy.deepcopy(call)
            for compact in (convert_tool_call_to_atomic_v1(call), strip_implicit_create_bindings([call])):
                self.assertNotIn("suppressLinkedAudio", compact[0]["args"])
                self.assertNotIn("audioTrackIndex", compact[0]["args"])
                restored = complete_implicit_create_bindings(compact)[0]["args"]
                self.assertIs(restored["suppressLinkedAudio"], True)
                self.assertEqual(restored["audioTrackIndex"], -1)
                self.assertEqual(restored["endTimeSeconds"], 2.5)
            self.assertEqual(call, original)

    def test_explicit_linked_audio_is_preserved(self):
        for extra in ({"suppressLinkedAudio": False}, {"audioTrackIndex": 2},
                      {"linkedInsertMode": "video_audio", "linkedAudioTrackIndex": 0},
                      {"linkedAudioClipAlias": "clip:audio1"}):
            call = {"tool": "create_clip_from_project_item", "args": {
                "trackType": "video", "trackIndex": 0, **extra}}
            for compact in (convert_tool_call_to_atomic_v1(call), strip_implicit_create_bindings([call])):
                restored = complete_implicit_create_bindings(compact)[0]["args"]
                self.assertIsNot(restored.get("suppressLinkedAudio"), True)
                for key, value in extra.items():
                    self.assertEqual(restored[key], value)

    def test_audio_only_pair_is_omitted_and_restored(self):
        call = {"tool": "create_clip_from_project_item", "args": {
            "trackType": "audio", "trackIndex": 0, "audioTrackIndex": 0,
            "startTimeSeconds": 0, "endTimeSeconds": 5,
            "sourceInSeconds": 0, "sourceOutSeconds": 5,
            "videoTrackIndex": -1, "suppressLinkedVideo": True,
        }}
        original = copy.deepcopy(call)
        for compact in (convert_tool_call_to_atomic_v1(call), strip_implicit_create_bindings([call])):
            self.assertNotIn("videoTrackIndex", compact[0]["args"])
            self.assertNotIn("suppressLinkedVideo", compact[0]["args"])
            restored = complete_implicit_create_bindings(compact)[0]["args"]
            self.assertEqual(restored["videoTrackIndex"], -1)
            self.assertIs(restored["suppressLinkedVideo"], True)
            self.assertEqual(restored["trackIndex"], 0)
        self.assertEqual(call, original)

    def test_explicit_linked_video_and_video_inserts_are_preserved(self):
        for track_type, index, suppressed in (("audio", 2, False), ("audio", -1, False),
                                              ("audio", 2, True), ("video", -1, True)):
            call = {"tool": "create_clip_from_project_item", "args": {
                "trackType": track_type, "trackIndex": 0,
                "videoTrackIndex": index, "suppressLinkedVideo": suppressed}}
            compact = strip_implicit_create_bindings([call])
            self.assertEqual(compact, [call])
            restored = complete_implicit_create_bindings(compact)[0]["args"]
            self.assertEqual(restored["videoTrackIndex"], index)
            self.assertIs(restored["suppressLinkedVideo"], suppressed)


if __name__ == "__main__":
    unittest.main()

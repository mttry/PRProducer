import unittest
from pathlib import Path

import numpy as np

from vllm_omni_client import to_openai_messages


class VllmOmniClientTest(unittest.TestCase):
    def test_to_openai_messages_converts_local_multimodal_paths(self) -> None:
        messages = to_openai_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "inspect"},
                        {"type": "video", "video": "/data/example.mp4", "fps": 1.0},
                        {"type": "audio", "audio": "https://example.test/a.wav"},
                    ],
                }
            ]
        )
        content = messages[0]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "inspect"})
        self.assertEqual(
            content[1],
            {
                "type": "video_url",
                "video_url": {"url": Path("/data/example.mp4").as_uri()},
            },
        )
        self.assertEqual(
            content[2],
            {
                "type": "audio_url",
                "audio_url": {"url": "https://example.test/a.wav"},
            },
        )

    def test_to_openai_messages_rejects_unknown_content(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported conversation item type"):
            to_openai_messages([{"role": "user", "content": [{"type": "blob"}]}])

    def test_to_openai_messages_embeds_preprocessed_video_frames(self) -> None:
        video = np.zeros((2, 3, 4, 6), dtype=np.uint8)
        messages = to_openai_messages(
            [{"role": "user", "content": [{"type": "video", "video": "/unused.mp4"}]}],
            preprocessed_videos=[video],
        )
        url = messages[0]["content"][0]["video_url"]["url"]
        self.assertTrue(url.startswith("data:video/jpeg;base64,"))
        self.assertEqual(url.count(","), 2)


if __name__ == "__main__":
    unittest.main()

import unittest
from unittest.mock import patch

import numpy as np

from qwen35_saliency_video import frame_budget, select_frame_numbers
import adaptive_video_sampler as sampler


class SamplingTest(unittest.TestCase):
    def test_caps(self):
        for duration in (0.5, 0.75, 1, 1.49, 2, 3.7, 8, 20, 1800):
            count = frame_budget(duration)
            self.assertLessEqual(count, 16)
            self.assertLessEqual(count / duration, 2)
        with self.assertRaises(ValueError):
            frame_budget(0.2)

    def test_uses_caption_algorithm_and_original_frame_indices(self):
        frames = np.zeros((80, 8, 8), dtype=np.uint8)
        frames[25:40] = 255
        frames[61:] = 120
        info = sampler.VideoInfo(10, 8, 8, 25)
        expected, _ = sampler.select_indices(sampler.change_signals(frames, 8), 10, 8, 16)
        with patch.object(sampler, 'video_info', return_value=info), \
                patch.object(sampler, 'scan_frames', return_value=frames):
            actual = select_frame_numbers('dummy.mp4', 250, 25)
        self.assertEqual(actual, sorted({min(249, round(i / 8 * 25)) for i in expected}))
        self.assertLessEqual(len(actual), 16)
        self.assertGreater(len(set(np.diff(actual))), 1)

    def test_one_frame_budget(self):
        frames = np.zeros((6, 8, 8), dtype=np.uint8)
        with patch.object(sampler, 'video_info', return_value=sampler.VideoInfo(.75, 8, 8, 24)), \
                patch.object(sampler, 'scan_frames', return_value=frames):
            self.assertEqual(len(select_frame_numbers('dummy.mp4', 18, 24)), 1)


if __name__ == '__main__':
    unittest.main()

import unittest
from pathlib import Path

from render_premiere_state_with_ffmpeg import PremiereRenderer


def opacity_clip(blend_mode):
    return {
        "components": [
            {
                "match_name": "AE.ADBE Opacity",
                "properties": [
                    {"index": 0, "value": 100},
                    {"index": 1, "value": blend_mode},
                ],
            }
        ]
    }


def renderer_stub():
    renderer = PremiereRenderer.__new__(PremiereRenderer)
    renderer.warnings = []
    renderer._warning_keys = set()
    return renderer


class NamedBlendModeTest(unittest.TestCase):
    def test_named_screen_blend_mode_is_not_treated_as_normal(self):
        self.assertEqual(
            renderer_stub().blend_mode_for_clip(opacity_clip("screen"), "test"),
            ("screen", "screen", "calibrated"),
        )

    def test_named_linear_dodge_blend_mode_is_not_treated_as_normal(self):
        self.assertEqual(
            renderer_stub().blend_mode_for_clip(
                opacity_clip("linear_dodge_add"), "test"
            ),
            ("linear_dodge_add", "addition", "calibrated"),
        )

    def test_asymmetric_blends_receive_background_before_foreground(self):
        source = Path(__file__).with_name(
            "render_premiere_state_with_ffmpeg.py"
        ).read_text()
        expected = (
            'f"[{base_blend}][{top_blend}]blend=all_mode='
            '{ffmpeg_mode}[{blended}]"'
        )
        reversed_order = (
            'f"[{top_blend}][{base_blend}]blend=all_mode='
            '{ffmpeg_mode}[{blended}]"'
        )
        self.assertEqual(source.count(expected), 2)
        self.assertNotIn(reversed_order, source)

    def test_adjustment_keyframes_are_shifted_to_the_clip_start(self):
        clip = {
            "in_point": {"seconds": 3600.0},
            "components": [
                {
                    "properties": [
                        {
                            "keyframes": [
                                {"time": {"seconds": 3600.0}, "value": 100},
                                {"time": {"seconds": 3606.0}, "value": 160},
                            ]
                        }
                    ]
                }
            ],
        }
        offset = PremiereRenderer.adjustment_keyframe_time_offset(clip, 2.5)
        self.assertEqual(offset, 3597.5)

    def test_adjustment_recovers_legacy_normalized_source_baseline(self):
        clip = {
            "in_point": {"seconds": 0.0},
            "components": [
                {
                    "properties": [
                        {
                            "keyframes": [
                                {"time": {"seconds": 3600.0}, "value": 100},
                                {"time": {"seconds": 3607.44}, "value": 110},
                            ]
                        }
                    ]
                }
            ],
        }
        offset = PremiereRenderer.adjustment_keyframe_time_offset(clip, 0.76)
        self.assertEqual(offset, 3599.24)


if __name__ == "__main__":
    unittest.main()

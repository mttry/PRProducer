#!/usr/bin/env python3
from __future__ import annotations

import unittest

from convert_atomic_tool_calls_to_legacy_v1 import build_component_snapshot_from_typed_atomic
from premiere_effect_value_normalization import (
    blend_mode_to_execution,
    blend_mode_to_semantic,
    ramp_shape_to_execution,
    ramp_shape_to_semantic,
    semantic_literals_for_tokenizer,
    track_matte_composite_to_execution,
    track_matte_composite_to_semantic,
    track_matte_index_to_execution,
    track_matte_reference_to_index,
    transform_sampling_to_execution,
    transform_sampling_to_semantic,
)


class EffectValueNormalizationTest(unittest.TestCase):
    def test_common_effect_values_round_trip(self) -> None:
        self.assertEqual(blend_mode_to_semantic(22), "screen")
        self.assertEqual(blend_mode_to_execution("screen"), 22)
        self.assertEqual(transform_sampling_to_semantic(1), "bicubic")
        self.assertEqual(transform_sampling_to_execution("bicubic"), 1)
        self.assertEqual(track_matte_composite_to_semantic(1), "matte_luma")
        self.assertEqual(track_matte_composite_to_execution("matte_luma"), 1)
        self.assertEqual(ramp_shape_to_semantic(0), "linear_ramp")
        self.assertEqual(ramp_shape_to_execution("radial_ramp"), 1)

    def test_known_legacy_execution_values_remain_compatible(self) -> None:
        self.assertEqual(blend_mode_to_execution(18), 18)
        self.assertEqual(transform_sampling_to_execution(1.0), 1)
        self.assertEqual(track_matte_composite_to_execution(0), 0)
        self.assertEqual(ramp_shape_to_execution(1), 1)
        with self.assertRaisesRegex(ValueError, "unmapped opacity_blend_mode execution value"):
            blend_mode_to_execution(999)

    def test_track_matte_uses_zero_based_model_index(self) -> None:
        tracks = [
            {"index": 0, "id": 1},
            {"index": 1, "id": 17},
            {"index": 2, "id": 29},
        ]
        self.assertEqual(track_matte_reference_to_index(29, tracks), 2)
        self.assertEqual(track_matte_index_to_execution(2), 3)
        self.assertIsNone(track_matte_reference_to_index(4_294_967_295, tracks))
        legacy_tracks = [
            {"index": 0, "id": 3},
            {"index": 1, "id": 12},
            {"index": 2, "id": 9},
            {"index": 3, "id": 6},
            {"index": 4, "id": 7},
            {"index": 5, "id": 11},
        ]
        self.assertEqual(track_matte_reference_to_index(4, legacy_tracks), 3)
        self.assertEqual(track_matte_reference_to_index(6, legacy_tracks), 3)
        self.assertIsNone(track_matte_reference_to_index(13, legacy_tracks))

    def test_atomic_semantics_convert_back_to_execution_values(self) -> None:
        opacity = build_component_snapshot_from_typed_atomic(
            {
                "tool": "set_clip_opacity",
                "args": {
                    "clipAlias": "clip:1",
                    "blendMode": "screen",
                    "keyframesByProperty": {
                        "blendMode": [
                            {"timeSeconds": 0, "value": "normal"},
                            {"timeSeconds": 1, "value": "multiply"},
                        ]
                    },
                },
            }
        )
        opacity_props = {item["displayName"]: item for item in opacity["properties"]}
        self.assertEqual(opacity_props["Blend Mode"]["value"], 22)
        self.assertEqual(
            [item["value"] for item in opacity_props["Blend Mode"]["keyframes"]],
            [18, 17],
        )

        track_matte = build_component_snapshot_from_typed_atomic(
            {
                "tool": "apply_track_matte_component",
                "args": {
                    "clipAlias": "clip:1",
                    "matteVideoTrackIndex": 2,
                    "compositeUsing": "matte_luma",
                    "reverse": False,
                },
            }
        )
        matte_props = {item["displayName"]: item["value"] for item in track_matte["properties"]}
        self.assertEqual(matte_props["Track Matte Layer"], 3)
        self.assertEqual(matte_props["Composite Using"], 1)

    def test_tokenizer_semantics_cover_every_mapping(self) -> None:
        literals = set(semantic_literals_for_tokenizer())
        self.assertIn("normal", literals)
        self.assertIn("luminosity", literals)
        self.assertIn("bicubic", literals)
        self.assertIn("matte_luma", literals)
        self.assertIn("radial_ramp", literals)
        self.assertEqual(len(literals), 33)


if __name__ == "__main__":
    unittest.main()

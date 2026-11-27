from __future__ import annotations

import copy
import unittest

from core_sequence_state_reward import score_core_sequence_states


def prop(name, value=None, keyframes=None):
    result = {"display_name": name, "value": value}
    if keyframes is not None:
        result["keyframes"] = keyframes
    return result


def motion(
    *,
    position=(0.5, 0.5),
    scale=100.0,
    rotation=0.0,
    anchor=(0.5, 0.5),
    crop=(0.0, 0.0, 0.0, 0.0),
):
    return {
        "match_name": "AE.ADBE Motion",
        "properties": [
            {"index": 0} | prop("Position", list(position)),
            {"index": 1} | prop("Scale", scale),
            {"index": 2} | prop("Scale Width", scale),
            {"index": 3} | prop("Uniform Scale", True),
            {"index": 4} | prop("Rotation", rotation),
            {"index": 5} | prop("Anchor Point", list(anchor)),
            {"index": 7} | prop("Crop Left", crop[0]),
            {"index": 8} | prop("Crop Top", crop[1]),
            {"index": 9} | prop("Crop Right", crop[2]),
            {"index": 10} | prop("Crop Bottom", crop[3]),
        ],
    }


def crop_effect(*, left=0.0, top=0.0, right=0.0, bottom=0.0):
    return {
        "match_name": "AE.ADBE AECrop",
        "properties": [
            {"index": 0} | prop("Left", left),
            {"index": 1} | prop("Top", top),
            {"index": 2} | prop("Right", right),
            {"index": 3} | prop("Bottom", bottom),
            {"index": 5} | prop("Edge Feather", 0.0),
        ],
    }


def geometry(*, position=(0.5, 0.5), scale=100.0, rotation=0.0, anchor=(0.5, 0.5), keyframes=None):
    return {
        "match_name": "AE.ADBE Geometry",
        "properties": [
            {"index": 0} | prop("Anchor Point", list(anchor)),
            {"index": 1} | prop("Position", list(position), keyframes),
            {"index": 3} | prop("Scale Height", scale),
            {"index": 4} | prop("Scale Width", scale),
            {"index": 5} | prop("Skew", 0.0),
            {"index": 6} | prop("Skew Axis", 0.0),
            {"index": 7} | prop("Rotation", rotation),
        ],
    }


def text_component(text, position):
    return {
        "match_name": "AE.ADBE Text",
        "properties": [
            {"index": 0} | prop("Source Text", {"text": text}),
            {
                "index": 1,
                "display_name": "Transform",
                "kind": "group",
                "properties": [
                    {"index": 2} | prop("Position", list(position)),
                    {"index": 3} | prop("Scale", 100.0),
                    {"index": 4} | prop("Horizontal Scale", 100.0),
                    {"index": 5} | prop("Uniform Scale", True),
                    {"index": 6} | prop("Rotation", 0.0),
                    {"index": 8} | prop("Anchor Point", [0.0, 0.0]),
                ],
            },
        ],
    }


def clip(node, start, end, *, track, components=None):
    return {
        "node_id": f"clip-{node}-{start}",
        "name": node,
        "start": {"seconds": start},
        "end": {"seconds": end},
        "project_item": {"name": node, "node_id": node, "is_sequence": False},
        "components": components or [],
        "_track": track,
    }


def state(clips):
    tracks = []
    for item in clips:
        track_index = item.pop("_track")
        while len(tracks) <= track_index:
            tracks.append({"index": len(tracks), "clips": []})
        tracks[track_index]["clips"].append(item)
    return {
        "project": {
            "sequences": [
                {
                    "name": "Core",
                    "project_item": {"name": "Core", "node_id": "core", "is_sequence": True},
                    "video_tracks": tracks,
                    "audio_tracks": [],
                }
            ]
        }
    }


class CoreSequenceStateRewardTest(unittest.TestCase):
    def test_reward_uses_top_level_layout_weighted_formula(self) -> None:
        gt = state([clip("a", 0, 2, track=0)])
        pred = state([clip("a", 0, 2, track=0)])
        result = score_core_sequence_states(pred, gt, "Core")
        self.assertEqual(set(result["scores"]), {"time", "relation", "effect"})
        self.assertEqual(
            result["weights"],
            {
                "time": 0.25,
                "layout": 0.30,
                "relation": 0.20,
                "opacity": 0.125,
                "other_effect": 0.125,
            },
        )
        self.assertAlmostEqual(sum(result["weights"].values()), 1.0)
        self.assertAlmostEqual(result["reward"], 1.0)
        self.assertNotIn("coverageExponent", result)

    def test_non_overlapping_track_compression_is_equivalent(self) -> None:
        gt = state([clip("a", 0, 1, track=0), clip("b", 1, 2, track=2)])
        pred = state([clip("a", 0, 1, track=0), clip("b", 1, 2, track=0)])
        result = score_core_sequence_states(pred, gt, "sequence:core")
        self.assertAlmostEqual(result["reward"], 1.0)
        self.assertEqual(result["relation"]["overlapOrderChecks"], 0)

    def test_overlapping_z_order_is_semantic(self) -> None:
        gt = state([clip("a", 0, 2, track=0), clip("b", 0, 2, track=1)])
        pred = state([clip("a", 0, 2, track=1), clip("b", 0, 2, track=0)])
        result = score_core_sequence_states(pred, gt, "Core")
        self.assertEqual(result["scores"]["relation"], 0.0)
        self.assertAlmostEqual(result["reward"], 0.25 / 0.45)

    def test_timing_uses_iou_and_boundary_error(self) -> None:
        gt = state([clip("a", 0, 2, track=0)])
        pred = state([clip("a", 0.5, 2.5, track=0)])
        result = score_core_sequence_states(pred, gt, "Core")
        timing = result["matches"][0]["time"]
        self.assertAlmostEqual(timing["iou"], 0.6)
        self.assertLess(timing["boundary"], 0.1)
        self.assertLess(result["scores"]["time"], 0.5)

    def test_keyframe_count_is_not_compared_when_curves_are_equal(self) -> None:
        gt_component = {
            "match_name": "AE.ADBE Motion",
            "properties": [
                prop(
                    "Position",
                    [0.0, 0.5],
                    [
                        {"time": {"seconds": 0}, "value": [0.0, 0.5]},
                        {"time": {"seconds": 2}, "value": [1.0, 0.5]},
                    ],
                )
            ],
        }
        pred_component = copy.deepcopy(gt_component)
        pred_component["properties"][0]["keyframes"].insert(
            1,
            {"time": {"seconds": 1}, "value": [0.5, 0.5]},
        )
        gt = state([clip("a", 0, 2, track=0, components=[gt_component])])
        pred = state([clip("a", 0, 2, track=0, components=[pred_component])])
        result = score_core_sequence_states(pred, gt, "Core")
        self.assertGreater(result["scores"]["effect"], 0.999)
        self.assertGreater(result["scores"]["layout"], 0.999)

    def test_effect_is_split_into_layout_opacity_and_other_effect(self) -> None:
        components = [
            {
                "match_name": "AE.ADBE Motion",
                "properties": [
                    prop("Position", [0.5, 0.5]),
                    prop("Scale", 100.0),
                    prop("Scale Width", 100.0),
                    prop("Rotation", 0.0),
                ],
            },
            {
                "match_name": "AE.ADBE Opacity",
                "properties": [prop("Opacity", 100.0), prop("Blend Mode", "Normal")],
            },
            {
                "match_name": "AE.ADBE Gaussian Blur 2",
                "properties": [prop("Blurriness", 20.0)],
            },
        ]
        gt = state([clip("a", 0, 2, track=0, components=components)])
        pred = state([clip("a", 0, 2, track=0, components=copy.deepcopy(components))])
        result = score_core_sequence_states(pred, gt, "Core")
        for name in ("layout", "opacity", "other_effect", "effect"):
            self.assertAlmostEqual(result["scores"][name], 1.0)

    def test_layout_error_does_not_change_opacity_or_other_effect(self) -> None:
        components = [
            {
                "match_name": "AE.ADBE Motion",
                "properties": [prop("Position", [0.5, 0.5])],
            },
            {
                "match_name": "AE.ADBE Opacity",
                "properties": [prop("Opacity", 100.0), prop("Blend Mode", "Normal")],
            },
            {
                "match_name": "AE.ADBE Gaussian Blur 2",
                "properties": [prop("Blurriness", 20.0)],
            },
        ]
        predicted_components = copy.deepcopy(components)
        predicted_components[0]["properties"][0]["value"] = [0.7, 0.5]
        gt = state([clip("a", 0, 2, track=0, components=components)])
        pred = state([clip("a", 0, 2, track=0, components=predicted_components)])
        result = score_core_sequence_states(pred, gt, "Core")
        self.assertLess(result["scores"]["layout"], 0.5)
        self.assertAlmostEqual(result["scores"]["opacity"], 1.0)
        self.assertAlmostEqual(result["scores"]["other_effect"], 1.0)

    def test_cross_layer_transforms_are_compared_by_equivalent_matrix(self) -> None:
        gt = state([clip("a", 0, 2, track=0, components=[motion(position=(0.6, 0.5))])])
        pred = state(
            [
                clip(
                    "a",
                    0,
                    2,
                    track=0,
                    components=[geometry(position=(0.6, 0.5)), motion()],
                )
            ]
        )
        result = score_core_sequence_states(pred, gt, "Core")
        self.assertGreater(result["scores"]["layout"], 0.999)

    def test_anchor_and_position_compensation_is_layout_equivalent(self) -> None:
        gt = state(
            [clip("a", 0, 2, track=0, components=[motion(position=(0.6, 0.5), anchor=(0.5, 0.5))])]
        )
        pred = state(
            [clip("a", 0, 2, track=0, components=[motion(position=(0.7, 0.5), anchor=(0.6, 0.5))])]
        )
        result = score_core_sequence_states(pred, gt, "Core")
        self.assertGreater(result["scores"]["layout"], 0.999)

    def test_text_and_geometry_dynamic_position_are_composed(self) -> None:
        gt_keyframes = [
            {"time": {"seconds": 1}, "value": [0.72, 0.5]},
            {"time": {"seconds": 2}, "value": [0.5, 0.5]},
            {"time": {"seconds": 4}, "value": [0.5, 0.5]},
            {"time": {"seconds": 5}, "value": [0.72, 0.5]},
        ]
        pred_keyframes = [
            {"time": {"seconds": 0}, "value": [0.62, 0.5]},
            {"time": {"seconds": 1}, "value": [0.5, 0.5]},
            {"time": {"seconds": 6}, "value": [0.5, 0.5]},
            {"time": {"seconds": 7}, "value": [0.62, 0.5]},
        ]
        gt_components = [
            text_component("TITLE", (0.13, 0.71)),
            geometry(keyframes=gt_keyframes),
            motion(),
        ]
        pred_components = [
            text_component("TITLE", (0.40, 0.51)),
            geometry(keyframes=pred_keyframes),
            motion(),
        ]
        gt = state([clip("a", 0, 7, track=0, components=gt_components)])
        pred = state([clip("a", 0, 7, track=0, components=pred_components)])
        result = score_core_sequence_states(pred, gt, "Core")
        layout = result["matches"][0]["effect"]["categories"]["layout"]
        self.assertLess(layout["score"], 0.1)
        position = layout["subjects"][0]["parameters"]["position"]
        self.assertTrue(position["applicable"])
        self.assertGreater(position["combined"], 0.3)

    def test_gt_project_item_generated_text_uses_renderer_precedence(self) -> None:
        gt_clip = clip("text-source", 0, 2, track=0, components=[geometry(), motion()])
        gt_clip["project_item"]["generated_components"] = [
            text_component("TITLE", (0.2, 0.7))
        ]
        pred_clip = clip(
            "text-source",
            0,
            2,
            track=0,
            components=[text_component("TITLE", (0.2, 0.7)), geometry(), motion()],
        )
        result = score_core_sequence_states(state([pred_clip]), state([gt_clip]), "Core")
        self.assertEqual(result["matches"][0]["gt"]["text"], "TITLE")
        self.assertGreater(result["scores"]["layout"], 0.999)

    def test_scale_and_rotation_can_move_between_transform_layers(self) -> None:
        gt = state(
            [clip("a", 0, 2, track=0, components=[motion(scale=125, rotation=30)])]
        )
        pred = state(
            [
                clip(
                    "a",
                    0,
                    2,
                    track=0,
                    components=[geometry(scale=125, rotation=30), motion()],
                )
            ]
        )
        result = score_core_sequence_states(pred, gt, "Core")
        self.assertGreater(result["scores"]["layout"], 0.999)

    def test_crop_can_move_between_motion_and_crop_effect(self) -> None:
        gt = state(
            [clip("a", 0, 2, track=0, components=[motion(crop=(0, 70, 0, 0))])]
        )
        pred = state(
            [clip("a", 0, 2, track=0, components=[motion(), crop_effect(top=70)])]
        )
        result = score_core_sequence_states(pred, gt, "Core")
        self.assertGreater(result["scores"]["layout"], 0.999)
        self.assertNotIn("other_effect", result["scores"])

    def test_crop_direction_error_is_a_layout_error(self) -> None:
        gt = state(
            [clip("a", 0, 2, track=0, components=[motion(), crop_effect(top=70)])]
        )
        pred = state(
            [clip("a", 0, 2, track=0, components=[motion(), crop_effect(bottom=50)])]
        )
        result = score_core_sequence_states(pred, gt, "Core")
        layout = result["matches"][0]["effect"]["categories"]["layout"]
        self.assertLess(layout["score"], 0.2)
        self.assertTrue(layout["subjects"][0]["parameters"]["crop"]["applicable"])
        self.assertNotIn("other_effect", result["scores"])

    def test_redundant_zero_crop_effect_is_layout_equivalent(self) -> None:
        gt = state(
            [clip("a", 0, 2, track=0, components=[motion(), crop_effect(top=70)])]
        )
        pred = state(
            [
                clip(
                    "a",
                    0,
                    2,
                    track=0,
                    components=[motion(), crop_effect(), crop_effect(top=70)],
                )
            ]
        )
        result = score_core_sequence_states(pred, gt, "Core")
        self.assertGreater(result["scores"]["layout"], 0.999)

    def test_opacity_includes_blend_mode(self) -> None:
        gt_component = {
            "match_name": "AE.ADBE Opacity",
            "properties": [prop("Opacity", 80.0), prop("Blend Mode", "Normal")],
        }
        pred_component = copy.deepcopy(gt_component)
        pred_component["properties"][1]["value"] = "Screen"
        gt = state([clip("a", 0, 2, track=0, components=[gt_component])])
        pred = state([clip("a", 0, 2, track=0, components=[pred_component])])
        result = score_core_sequence_states(pred, gt, "Core")
        self.assertLess(result["scores"]["opacity"], 0.6)
        self.assertNotIn("layout", result["scores"])
        self.assertNotIn("other_effect", result["scores"])

    def test_opacity_internal_index_two_is_not_rewarded(self) -> None:
        gt_component = {
            "match_name": "AE.ADBE Opacity",
            "properties": [
                {"index": 0, "display_name": "不透明度", "value": 100.0},
                {"index": 1, "display_name": "混合模式", "value": 18},
                {"index": 2, "display_name": "混合模式", "value": 0},
            ],
        }
        pred_component = copy.deepcopy(gt_component)
        pred_component["properties"][2]["value"] = 999
        gt = state([clip("a", 0, 2, track=0, components=[gt_component])])
        pred = state([clip("a", 0, 2, track=0, components=[pred_component])])
        result = score_core_sequence_states(pred, gt, "Core")
        self.assertAlmostEqual(result["scores"]["opacity"], 1.0)
        self.assertNotIn("other_effect", result["scores"])

    def test_missing_clip_is_zero_mass_in_time_effect_and_relation(self) -> None:
        gt = state([clip("a", 0, 2, track=0), clip("b", 0, 2, track=1)])
        pred = state([clip("a", 0, 2, track=0)])
        result = score_core_sequence_states(pred, gt, "Core")
        self.assertEqual(result["counts"]["missingClips"], 1)
        self.assertEqual(result["scores"]["relation"], 0.0)
        self.assertAlmostEqual(
            result["reward"], result["scores"]["time"] * 0.25 / 0.45
        )
        self.assertGreater(result["reward"], 0.0)
        self.assertGreater(result["processPotential"]["value"], 0.0)
        self.assertEqual(
            result["processPotential"]["aggregation"],
            "equal_arithmetic_mean",
        )


if __name__ == "__main__":
    unittest.main()

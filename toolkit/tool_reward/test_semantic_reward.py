from __future__ import annotations

import copy
import json
import unittest

from tool_reward.semantic_reward import create_clip_score, load_reward_config, score_tool_call_pair


def payload(calls):
    return {"gtToolCalls": calls}


def create_call(**overrides):
    args = {
        "clipAlias": "clip:gt1",
        "sequenceAlias": "sequence:s1",
        "projectItemAlias": "project-item:p42",
        "trackType": "video",
        "trackIndex": 2,
        "startTimeSeconds": 3.0,
        "sourceInSeconds": 1.0,
        "sourceOutSeconds": 9.0,
        "suppressLinkedAudio": True,
    }
    args.update(overrides)
    return {"tool": "create_clip_from_project_item", "args": args}


def motion_call(alias="clip:gt1", **overrides):
    args = {
        "clipAlias": alias,
        "componentAlias": f"component:{alias}:motion",
        "position": [0.5, 0.5],
        "scale": 100,
        "scaleWidth": 100,
        "uniformScale": True,
        "rotation": 0,
        "anchorPoint": [0.5, 0.5],
        "antiFlicker": 0,
        "cropLeft": 0,
        "cropTop": 0,
        "cropRight": 0,
        "cropBottom": 0,
    }
    args.update(overrides)
    return {"tool": "set_clip_motion", "args": args}


def opacity_call(alias="clip:gt1", **overrides):
    args = {
        "clipAlias": alias,
        "componentAlias": f"component:{alias}:opacity",
        "opacity": 100,
        "blendMode": 18,
    }
    args.update(overrides)
    return {"tool": "set_clip_opacity", "args": args}


class SemanticRewardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_reward_config()
        self.gt = payload([create_call(), motion_call(), opacity_call()])

    def test_gt_against_itself_is_one(self) -> None:
        result = score_tool_call_pair(self.gt, self.gt, self.config)
        self.assertEqual(result["reward"], 1.0)
        self.assertFalse(result["unmatchedGt"])
        self.assertFalse(result["extraPred"])

    def test_consistent_new_alias_is_semantically_equal(self) -> None:
        candidate = payload(
            [
                create_call(clipAlias="clip:new1"),
                motion_call("clip:new1"),
                opacity_call("clip:new1"),
            ]
        )
        result = score_tool_call_pair(self.gt, candidate, self.config)
        self.assertEqual(result["reward"], 1.0)
        self.assertEqual(result["clipAliasMap"], {"clip:new1": "clip:gt1"})

    def test_wrong_track_type_is_capped_below_wrong_asset(self) -> None:
        gt_call = create_call()
        wrong_track = create_call(trackType="audio")
        wrong_asset = create_call(projectItemAlias="project-item:wrong")
        track_score, fields = create_clip_score(gt_call, wrong_track, self.config)
        asset_score, _ = create_clip_score(gt_call, wrong_asset, self.config)
        self.assertEqual(fields["trackType"], 0.0)
        self.assertLessEqual(track_score, 0.3)
        self.assertLess(track_score, asset_score)

    def test_track_index_uses_half_life_distance(self) -> None:
        score_one, fields_one = create_clip_score(create_call(), create_call(trackIndex=3), self.config)
        score_two, fields_two = create_clip_score(create_call(), create_call(trackIndex=4), self.config)
        self.assertEqual(fields_one["trackIndex"], 0.5)
        self.assertEqual(fields_two["trackIndex"], 0.25)
        self.assertGreater(score_one, score_two)

    def test_motion_small_error_receives_partial_credit(self) -> None:
        candidate = payload(
            [
                create_call(clipAlias="clip:new1"),
                motion_call("clip:new1", position=[0.51, 0.49], scale=98, rotation=2),
                opacity_call("clip:new1"),
            ]
        )
        result = score_tool_call_pair(self.gt, candidate, self.config)
        self.assertGreater(result["familyScores"]["set_clip_motion"], 0.7)
        self.assertLess(result["familyScores"]["set_clip_motion"], 1.0)
        self.assertGreater(result["reward"], 0.9)

    def test_extra_call_lowers_soft_precision(self) -> None:
        candidate = copy.deepcopy(self.gt)
        candidate["gtToolCalls"].append(
            {"tool": "set_clip_disabled", "args": {"clipAlias": "clip:gt1", "disabled": False}}
        )
        result = score_tool_call_pair(self.gt, candidate, self.config)
        self.assertLess(result["reward"], 1.0)
        self.assertEqual(result["extraPred"], [{"index": 3, "tool": "set_clip_disabled"}])

    def test_effect_component_alias_is_mapped(self) -> None:
        gt = payload(
            [
                create_call(),
                {
                    "tool": "ensure_clip_effect",
                    "args": {
                        "clipAlias": "clip:gt1",
                        "componentAlias": "component:gt:procamp",
                        "matchName": "AE.ADBE ProcAmp",
                    },
                },
                {
                    "tool": "set_clip_effect_param",
                    "args": {
                        "clipAlias": "clip:gt1",
                        "componentAlias": "component:gt:procamp",
                        "paramName": "Brightness",
                        "value": 20,
                    },
                },
            ]
        )
        candidate = copy.deepcopy(gt)
        candidate["gtToolCalls"][0]["args"]["clipAlias"] = "clip:new1"
        candidate["gtToolCalls"][1]["args"].update(
            {"clipAlias": "clip:new1", "componentAlias": "component:new:procamp"}
        )
        candidate["gtToolCalls"][2]["args"].update(
            {"clipAlias": "clip:new1", "componentAlias": "component:new:procamp"}
        )
        result = score_tool_call_pair(gt, candidate, self.config)
        self.assertEqual(result["reward"], 1.0)
        self.assertEqual(result["componentAliasMap"], {"component:new:procamp": "component:gt:procamp"})

    def test_compact_keyframes_are_decoded_before_scoring(self) -> None:
        call = motion_call()
        call["args"]["keyframesByProperty"] = {
            "position": {
                "timeSeconds": [0, 4.6],
                "values": [[0.5, -0.1398], [0.4924, 0.5068]],
                "interpolation": "5",
            }
        }
        compact = payload([create_call(), call])
        result = score_tool_call_pair(json.dumps(compact), json.dumps(compact), self.config)
        self.assertEqual(result["reward"], 1.0)

    def test_invalid_json_has_zero_reward(self) -> None:
        result = score_tool_call_pair(self.gt, "not json", self.config)
        self.assertEqual(result["reward"], 0.0)
        self.assertEqual(result["parseError"], "no_json_object_found")


if __name__ == "__main__":
    unittest.main()

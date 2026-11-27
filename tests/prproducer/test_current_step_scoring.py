import copy
import json
import unittest

from prproducer.evaluate_qwen35_validation60 import score_prediction
from tool_reward.semantic_reward import score_tool_call_pair
from score_self_forcing_multistep import current_step_comparable_calls


class CurrentStepScoringTest(unittest.TestCase):
    def setUp(self):
        self.calls = [
            {"tool": "create_clip_from_project_item", "args": {
                "trackType": "video", "trackIndex": 2, "startTimeSeconds": 1.0,
                "sourceInSeconds": 0.0, "sourceOutSeconds": 3.0}},
            {"tool": "set_clip_motion", "args": {"position": [0.5, 0.5], "scale": 100}},
            {"tool": "set_clip_opacity", "args": {"opacity": 80, "blendMode": "normal"}},
            {"tool": "ensure_clip_effect", "args": {"matchName": "ADBE Gaussian Blur 2"}},
            {"tool": "apply_gaussian_blur_effect", "args": {"blurriness": 8}},
        ]

    def score(self, predicted):
        return score_prediction({
            "sampleIndex": 0, "metadata": {"localIdMap": []},
            "gtText": json.dumps({"ToolCalls": self.calls}),
            "predText": json.dumps({"ToolCalls": predicted}),
        })

    def test_aliases_do_not_change_current_step_score(self):
        predicted = copy.deepcopy(self.calls)
        for index, call in enumerate(predicted):
            call["args"]["clipAlias"] = f"clip:arbitrary-{index}"
            call["args"]["sequenceAlias"] = "sequence:arbitrary"
            call["args"]["componentAlias"] = f"component:arbitrary-{index}"
        predicted[0]["args"]["projectItemAlias"] = "project-item:arbitrary"
        result = self.score(predicted)
        self.assertTrue(result["fullExactMatch"])
        for family in ("createClip", "clipMotion", "clipOpacity", "ensureEffect", "applyEffect"):
            self.assertEqual(result["effectAwareRaw"][family]["matchedCount"], 1, family)

    def test_current_step_values_and_tools_still_count(self):
        predicted = copy.deepcopy(self.calls)
        predicted[1]["args"]["position"] = [0.1, 0.1]
        predicted[3]["args"]["matchName"] = "different effect"
        result = self.score(predicted)
        self.assertFalse(result["fullExactMatch"])
        self.assertGreater(result["effectAwareRaw"]["clipMotion"]["positionL2ErrorSum"], 0)
        self.assertEqual(result["effectAwareRaw"]["ensureEffect"]["matchedCount"], 0)

    def test_linked_audio_identity_is_ignored_but_presence_is_scored(self):
        self.calls[0]["args"]["linkedAudioClipAlias"] = "clip:gt-audio"
        predicted = copy.deepcopy(self.calls)
        predicted[0]["args"]["linkedAudioClipAlias"] = "clip:pred-audio"
        self.assertEqual(self.score(predicted)["effectAwareRaw"]["createClip"]["audioLinkCorrectCount"], 1)
        predicted[0]["args"].pop("linkedAudioClipAlias")
        self.assertEqual(self.score(predicted)["effectAwareRaw"]["createClip"]["audioLinkCorrectCount"], 0)

    def test_multistep_semantic_reward_uses_only_current_step_values(self):
        gt = copy.deepcopy(self.calls)
        pred = copy.deepcopy(self.calls)
        for call in gt:
            call["args"]["clipAlias"] = "clip:gt"
        for call in pred:
            call["args"]["clipAlias"] = "clip:pred"
        score = lambda: score_tool_call_pair(
            {"ToolCalls": current_step_comparable_calls(gt)},
            {"ToolCalls": current_step_comparable_calls(pred)},
        )["reward"]
        self.assertAlmostEqual(score(), 1.0)
        pred[0]["args"]["trackIndex"] = 7
        self.assertLess(score(), 1.0)


if __name__ == "__main__":
    unittest.main()

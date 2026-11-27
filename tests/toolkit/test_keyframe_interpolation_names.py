import copy
import unittest
from unittest.mock import Mock

from atomic_tool_call_converter import convert_tool_call_to_atomic_v1
from export_ms_swift_qwen_omni_dataset import compact_model_payload, expand_compact_model_payload
from tool_reward.compact_codec import expand_compact_model_payload as reward_expand
from ffmpeg_online_rl_env import keyframe_payload
from core_sequence_state_reward import _keyframe_curve
from render_premiere_state_with_ffmpeg import PremiereRenderer
from convert_atomic_tool_calls_to_legacy_v1 import convert_atomic_keyframes_to_legacy


class InterpolationNameTests(unittest.TestCase):
    def test_target_state_and_both_decoders(self):
        rows = [{"timeSeconds": i, "value": i * 100, "interpolation": code,
                 "spatialInterpolation": "0", "inVelocity": 0, "outInfluence": 0.9846}
                for i, code in enumerate(["0", "4", "5", "99"])]
        call = {"tool": "set_clip_motion", "args": {"keyframesByProperty": {"scale": rows}}}
        original = copy.deepcopy(call)
        converted = convert_tool_call_to_atomic_v1(call)[0]
        self.assertEqual([r["interpolation"] for r in converted["args"]["keyframesByProperty"]["scale"]],
                         ["linear", "hold", "bezier", "99"])
        compact = compact_model_payload(converted, omit_clip_duration=False)
        self.assertEqual(compact["args"]["scale"]["interpolation"], ["linear", "hold", "bezier", "99"])
        for decoder in (expand_compact_model_payload, reward_expand):
            self.assertEqual(decoder(compact), original)
            self.assertEqual(decoder(converted), original)
        state = compact_model_payload({"component": "motion", "properties": {"scale": {
            "timeSeconds": [0, 1], "values": [100, 400], "interpolation": "5"}}}, omit_clip_duration=False)
        self.assertEqual(state["properties"]["scale"]["interpolation"], "bezier")
        self.assertEqual(call, original)

    def test_named_and_numeric_render_and_scoring_are_identical(self):
        renderer = PremiereRenderer.__new__(PremiereRenderer)
        renderer.warn = Mock()
        for name, code in (("linear", 0), ("hold", 4), ("bezier", 5)):
            def prop(interpolation):
                return {"keyframes": [{"time": {"seconds": i}, "value": 100 + 300 * i,
                        "curve": {"interpolation": interpolation, "out_influence": 0.9846,
                                  "in_influence": 0.3333, "in_velocity": 0, "out_velocity": 0}}
                       for i in range(2)]}
            with self.subTest(name=name):
                expected = renderer.interpolation_expr(prop(code), 100, "test")
                self.assertEqual(renderer.interpolation_expr(prop(name), 100, "test"), expected)
                self.assertEqual(renderer.interpolation_expr(prop(str(code)), 100, "test"), expected)
                self.assertEqual(_keyframe_curve({"interpolation": name}), {"interpolation": code})
                self.assertEqual(keyframe_payload({"timeSeconds": 0, "value": 100,
                                                  "interpolation": name})["curve"]["interpolation"], code)
                row = {"timeSeconds": 0, "value": 100, "interpolation": name}
                legacy = convert_atomic_keyframes_to_legacy([row])
                self.assertEqual(legacy[0]["curve"]["interpolation"], str(code))


if __name__ == "__main__":
    unittest.main()

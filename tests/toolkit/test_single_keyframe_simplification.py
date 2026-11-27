import copy
import unittest

from atomic_tool_call_converter import convert_tool_call_to_atomic_v1
from export_ms_swift_qwen_omni_dataset import compact_component_for_prompt, compact_model_payload


class SingleKeyframeTests(unittest.TestCase):
    def test_converter_uses_keyframe_value_and_preserves_animation(self):
        for value in (0, False, 100, [0.25, 0.75]):
            with self.subTest(value=value):
                animated = [
                    {"timeSeconds": 0, "value": 10, "outVelocity": 12},
                    {"timeSeconds": 2, "value": 20, "inVelocity": 12},
                ]
                call = {"tool": "set_clip_motion", "args": {
                    "scale": 80,
                    "keyframesByProperty": {
                        "scale": [{"timeSeconds": 1.001, "value": value,
                                   "curve": {"out_velocity": 20, "in_influence": 0.1667}}],
                        "rotation": animated,
                    },
                }}
                original = copy.deepcopy(call)
                result = convert_tool_call_to_atomic_v1(call)[0]["args"]
                self.assertEqual(result["scale"], value)
                self.assertEqual(result["keyframesByProperty"], {"rotation": animated})
                self.assertEqual(call, original)

    def test_export_columns_and_wrapped_rows_become_static(self):
        columns = {"timeSeconds": [1.001], "values": [100],
                   "interpolation": "0", "inVelocity": 0, "outInfluence": 0.1667}
        for opacity in (columns, {"value": 80, "keyframes": columns},
                        {"value": 80, "keyframes": [{"timeSeconds": 1.001, "value": 100}]}):
            with self.subTest(opacity=opacity):
                payload = {"component": "opacity", "properties": {"opacity": opacity, "blendMode": "normal"}}
                original = copy.deepcopy(payload)
                self.assertEqual(compact_model_payload(payload, omit_clip_duration=False),
                                 {"component": "opacity", "properties": {"opacity": 100, "blendMode": "normal"}})
                self.assertEqual(payload, original)

    def test_snapshot_state_and_target_agree(self):
        component = {"match_name": "AE.ADBE Motion", "properties": [
            {"index": 1, "display_name": "缩放", "value": 80,
             "keyframes": [{"timeSeconds": 1.001, "value": 100,
                            "curve": {"interpolation": 0, "out_velocity": 10}}]},
        ]}
        snapshot = copy.deepcopy(component)
        snapshot["matchName"] = snapshot.pop("match_name")
        snapshot["properties"][0]["displayName"] = snapshot["properties"][0].pop("display_name")
        call = {"tool": "apply_clip_component_snapshot", "args": {
            "clipAlias": "clip:1", "componentSnapshot": snapshot,
        }}
        target = convert_tool_call_to_atomic_v1(call)
        self.assertEqual(target[0]["args"]["scale"], 100)
        self.assertNotIn("keyframesByProperty", target[0]["args"])
        state = compact_component_for_prompt(component, clip_alias="clip:1", video_tracks=None)
        self.assertEqual(state["properties"]["scale"], 100)


if __name__ == "__main__":
    unittest.main()

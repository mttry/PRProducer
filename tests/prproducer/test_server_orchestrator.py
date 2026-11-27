import json
import tempfile
import unittest
from pathlib import Path

from prproducer.server_orchestrator import load_steps
from implicit_tool_call_bindings import complete_implicit_create_bindings
from prproducer.creative_plan_adapter import adapt, semantic_plan
from prproducer.creative_server_orchestrator import text_source, localizable_insert_ids


class ServerOrchestratorTests(unittest.TestCase):
    def test_allocated_insert_ids_use_training_codec(self):
        from compact_v2_codec import LocalIdRowCodec
        calls = [{"tool": "insert_graphic_clip", "args": {"clipAlias": "clip:abcd"}},
                 {"tool": "set_clip_opacity", "args": {"clipAlias": "clip:abcd", "opacity": 50}},
                 {"tool": "apply_track_matte_key_effect", "args": {"sourceClipAlias": "clip:000f1234"}}]
        bound = localizable_insert_ids(calls, ["clip:000f1234"])
        text = json.dumps(bound)
        codec = LocalIdRowCodec.from_texts(text)
        self.assertIn("<|L", codec.encode(text))
        self.assertEqual(codec.decode(codec.encode(text)), text)
        self.assertEqual(bound[1]["args"]["clipAlias"], bound[0]["args"]["clipAlias"])
        self.assertEqual(bound[2]["args"]["sourceClipAlias"], "clip:000f1234")
        self.assertEqual(calls[0]["args"]["clipAlias"], "clip:abcd")

    def test_text_source_matches_training_contract(self):
        self.assertEqual(text_source({"text_content": "HELLO"}, 640, 360), {
            "kind": "text_graphic", "name": "HELLO", "projectItemAlias": None,
            "textContent": ["HELLO"], "sourceDisplaySize": [640, 360]})

    def test_plan_adapter_does_not_invent_descriptions(self):
        item = {"function": "Title", "timing": "Enter at the opening",
                "layout": "Centered"}
        self.assertEqual(semantic_plan(item), {
            "function": "Title", "temporal_placement": "Enter at the opening",
            "spatial_layout": "Centered", "clip_relations": "", "effect_behavior": ""})
        self.assertEqual(len(item), 3)

    def test_native_five_fields_are_preserved(self):
        item = {"function": "Title", "temporal_placement": "Near the end",
                "spatial_layout": "Enters from the left and holds at center",
                "clip_relations": "Above the landscape", "effect_behavior": "Fades out"}
        self.assertEqual(semantic_plan(item), item)

    def test_nested_sequences_precede_consumers(self):
        plan = {"final_sequence_id": "final", "sequences": [
            {"sequence_id": "final", "sequence_name": "Final", "assets": [
                {"asset_order": 1, "type": "sequence", "source_sequence_id": "leaf"}]},
            {"sequence_id": "leaf", "sequence_name": "Title", "assets": [
                {"asset_order": 1, "type": "text", "function": "Title"}]}]}
        self.assertEqual([s["sequence_id"] for s in adapt(plan)], ["leaf", "final"])

    def test_duration_guidance_reaches_editor_without_new_fields(self):
        guidance = ("Place the map from 0 to 2.5 seconds in the parent intro; "
                    "use child local time 0 to 2.5 seconds. Final intro ends at 8 seconds.")
        item = {"asset_order": 1, "type": "video", "function": "Opening map",
                "temporal_placement": guidance, "spatial_layout": "Full frame",
                "clip_relations": "Below the route marker", "effect_behavior": "None"}
        plan = {"final_sequence_id": "final", "sequences": [
            {"sequence_id": "final", "sequence_name": "Intro", "assets": [item]}]}
        result = adapt(plan)[0]["semantic_plan"][0]
        self.assertEqual(result["temporal_placement"], guidance)
        self.assertEqual(set(result), {"function", "temporal_placement", "spatial_layout",
                                      "clip_relations", "effect_behavior"})

    def test_targets_are_removed_without_changing_inputs(self):
        row = {"messages": [{"role": "system", "content": "existing system"},
                            {"role": "user", "content": "existing plan and state"},
                            {"role": "assistant", "content": "teacher target"}],
               "videos": ["/source.mp4"], "metadata": {"localIdMap": ["clip:old"]}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text(json.dumps(row) + "\n")
            actual = load_steps(path)[0]
        self.assertEqual(actual["messages"], row["messages"][:2])
        self.assertEqual(actual["videos"], row["videos"])
        self.assertEqual(actual["metadata"], row["metadata"])

    def test_empty_inputs_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text("")
            with self.assertRaises(ValueError):
                load_steps(path)

    def test_model_alias_cannot_overwrite_existing_clip(self):
        calls = [{"tool": "create_clip_from_project_item", "args": {
                    "clipAlias": "clip:existing", "sequenceAlias": "sequence:wrong",
                    "projectItemAlias": "project-item:wrong", "trackType": "video"}},
                 {"tool": "set_clip_opacity", "args": {
                    "clipAlias": "clip:existing", "opacity": 50}}]
        bound = complete_implicit_create_bindings(
            calls, default_sequence_alias="sequence:current",
            default_project_item_alias="project-item:current",
            existing_clip_aliases=["clip:existing"], bind_insert_to_new_clip=True)
        alias = bound[0]["args"]["clipAlias"]
        self.assertNotEqual(alias, "clip:existing")
        self.assertEqual(bound[1]["args"]["clipAlias"], alias)
        self.assertEqual(bound[0]["args"]["sequenceAlias"], "sequence:current")
        self.assertEqual(bound[0]["args"]["projectItemAlias"], "project-item:current")
        self.assertEqual(calls[0]["args"]["clipAlias"], "clip:existing")


if __name__ == "__main__":
    unittest.main()

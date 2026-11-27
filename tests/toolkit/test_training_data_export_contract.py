#!/usr/bin/env python3
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from atomic_tool_call_converter import convert_tool_call_sequence_to_atomic_v1
from check_ms_swift_training_data import (
    compact_codec_issues,
    compact_root_item_issues,
    effect_semantic_issues,
    source_asset_duration_issues,
    text_conditioning_issues,
)
from export_ms_swift_qwen_omni_dataset import (
    build_record,
    build_prompt_state_view,
    build_target_json,
    compact_source_asset_for_prompt,
    compact_model_payload,
    compact_gt_tool_call_payload,
    compact_state_for_prompt,
    decode_keyframe_columns,
    decode_property_map,
    encode_keyframe_rows,
    encode_property_array,
    expand_compact_model_payload,
    implicit_create_bindings_for_sample,
    video_display_dimensions,
)
from motion_array_dataset import materialize_clip_entry, materialize_prompt_project_state_json
from tool_calls_to_forward_training_steps import build_steps_payload


class TrainingDataExportContractTest(unittest.TestCase):
    def sample(self) -> dict:
        return {
            "input": {
                "prompt_state_json": {
                    "project": {
                        "name": "Demo",
                        "root_item": {
                            "name": "Root",
                            "node_id": "root",
                            "type": 2,
                            "is_sequence": False,
                            "children": [
                                {
                                    "name": "Heavy title",
                                    "node_id": "title",
                                    "type": 3,
                                    "is_sequence": False,
                                    "legacy_title_text": {"text": "noise"},
                                    "bakedCurve": [1, 2, 3],
                                },
                                {
                                    "name": "Folder",
                                    "node_id": "folder",
                                    "type": 2,
                                    "is_sequence": False,
                                    "children": [
                                        {
                                            "name": "Main",
                                            "node_id": "seq",
                                            "type": 3,
                                            "is_sequence": True,
                                            "legacy_title_text": {"text": "must disappear"},
                                        }
                                    ],
                                },
                            ],
                        },
                        "sequences": [{"name": "Main"}, {"name": "Must be removed"}],
                    }
                }
            },
            "output": {"gt_tool_calls": []},
        }

    def test_disabled_and_reversed_survive_state_and_target_export(self) -> None:
        clip = materialize_clip_entry(
            {
                "alias": "clip:000f4242",
                "name": "Reverse disabled clip",
                "trackType": "video",
                "disabled": True,
                "play_backwards": True,
                "startTimeSeconds": 0,
                "endTimeSeconds": 2,
                "sourceInSeconds": 0,
                "sourceOutSeconds": 2,
            },
            reference_item_by_node_id={},
        )
        state = compact_state_for_prompt({"clips": [clip]})
        compact_clip = state["clips"][0]
        self.assertTrue(compact_clip["disabled"])
        self.assertTrue(compact_clip["play_backwards"])
        self.assertEqual(compact_clip["startTimeSeconds"], 0.0)
        self.assertEqual(compact_clip["endTimeSeconds"], 2.0)
        self.assertEqual(compact_clip["sourceInSeconds"], 0.0)
        self.assertEqual(compact_clip["sourceOutSeconds"], 2.0)
        for legacy_key in ("start", "end", "in_point", "out_point"):
            self.assertNotIn(legacy_key, compact_clip)

        compact_project_item = compact_state_for_prompt({
            "project_item": {
                "name": "Nested sequence",
                "node_id": "000f4241",
                "is_sequence": True,
                "in_point": {"seconds": 0},
                "out_point": {"seconds": 5.5},
            }
        })["project_item"]
        self.assertNotIn("in_point", compact_project_item)
        self.assertNotIn("out_point", compact_project_item)

        sample = self.sample()
        sample["output"]["gt_tool_calls"] = [{
            "tool": "create_clip_from_project_item",
            "args": {
                "clipAlias": "clip:000f4242",
                "disabled": True,
                "playBackwards": True,
            },
        }]
        target_text, _ = build_target_json(sample, 100000)
        args = json.loads(target_text)["gtToolCalls"][0]["args"]
        self.assertTrue(args["disabled"])
        self.assertTrue(args["playBackwards"])

    def test_project_item_clip_create_adds_timeline_end(self) -> None:
        calls = convert_tool_call_sequence_to_atomic_v1([{
            "tool": "create_clip_from_project_item",
            "args": {
                "clipAlias": "clip:000f4242",
                "sequenceAlias": "sequence:000f4241",
                "trackType": "video",
                "trackIndex": 0,
                "startTimeSeconds": 0.5,
                "sourceInSeconds": 0.5,
                "sourceOutSeconds": 5.5,
                "disabled": False,
                "sourceType": "synthetic_color_matte",
                "videoTrackIndex": 0,
                "audioTrackIndex": -1,
                "suppressLinkedAudio": True,
            },
        }])
        self.assertEqual(calls[0]["args"]["endTimeSeconds"], 5.5)
        keys = list(calls[0]["args"])
        self.assertEqual(keys.index("endTimeSeconds"), keys.index("startTimeSeconds") + 1)
        self.assertNotIn("disabled", calls[0]["args"])
        self.assertNotIn("sourceType", calls[0]["args"])
        self.assertNotIn("videoTrackIndex", calls[0]["args"])
        self.assertNotIn("audioTrackIndex", calls[0]["args"])
        self.assertNotIn("suppressLinkedAudio", calls[0]["args"])

    def test_training_target_omits_implicit_create_bindings(self) -> None:
        sample = self.sample()
        sample["output"]["gt_tool_calls"] = [
            {
                "tool": "create_clip_from_project_item",
                "args": {
                    "clipAlias": "clip:000f4242",
                    "sequenceAlias": "sequence:000f4241",
                    "projectItemAlias": "project-item:000f4240",
                    "trackType": "video",
                    "trackIndex": 0,
                    "startTimeSeconds": 0,
                    "sourceInSeconds": 0,
                    "sourceOutSeconds": 1,
                },
            },
            {"tool": "set_clip_opacity", "args": {"clipAlias": "clip:000f4242", "opacity": 80}},
        ]
        target_text, _ = build_target_json(sample, 100000)
        calls = json.loads(target_text)["gtToolCalls"]
        for key in ("clipAlias", "sequenceAlias", "projectItemAlias"):
            self.assertNotIn(key, calls[0]["args"])
        self.assertNotIn("clipAlias", calls[1]["args"])

        self.assertEqual(implicit_create_bindings_for_sample(sample), [{
            "clipAlias": "clip:000f4242",
            "sequenceAlias": "sequence:000f4241",
            "projectItemAlias": "project-item:000f4240",
        }])

    def test_nondefault_disabled_and_anti_flicker_are_preserved(self) -> None:
        calls = convert_tool_call_sequence_to_atomic_v1([
            {
                "tool": "create_clip_from_project_item",
                "args": {
                    "clipAlias": "clip:000f4242",
                    "sequenceAlias": "sequence:000f4241",
                    "trackType": "video",
                    "startTimeSeconds": 0,
                    "durationSeconds": 1,
                    "disabled": True,
                },
            },
            {
                "tool": "set_clip_motion",
                "args": {"clipAlias": "clip:000f4242", "antiFlicker": 1},
            },
        ])
        self.assertTrue(calls[0]["args"]["disabled"])
        self.assertEqual(calls[1]["args"]["antiFlicker"], 1)

    def test_graphic_target_canonicalizes_reversed_flag(self) -> None:
        calls = convert_tool_call_sequence_to_atomic_v1([{
            "tool": "create_graphic_clip",
            "args": {
                "clipAlias": "clip:000f4242",
                "sequenceAlias": "sequence:000f4241",
                "trackIndex": 1,
                "startTimeSeconds": 0,
                "durationSeconds": 2,
                "disabled": True,
                "play_backwards": True,
                "graphicSpec": {},
            },
        }])
        insert = calls[0]
        self.assertEqual(insert["tool"], "insert_graphic_clip")
        self.assertTrue(insert["args"]["disabled"])
        self.assertTrue(insert["args"]["playBackwards"])

    def test_generic_effect_is_one_call_with_inline_properties(self) -> None:
        calls = convert_tool_call_sequence_to_atomic_v1([{
            "tool": "apply_clip_component_snapshot",
            "args": {
                "clipAlias": "clip:000f44d4",
                "componentSnapshot": {
                    "index": 2,
                    "displayName": "Alpha 发光",
                    "matchName": "AE.ADBE Alpha Glow",
                    "properties": [
                        {"index": 0, "displayName": "发光", "value": 12},
                        {"index": 1, "displayName": "亮度", "value": 90},
                        {"index": 2, "displayName": "起始颜色", "value": "#1903FF"},
                        {"index": 3, "displayName": "淡出", "value": True},
                    ],
                },
            },
        }])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["tool"], "ensure_clip_effect")
        args = calls[0]["args"]
        self.assertEqual(args["matchName"], "AE.ADBE Alpha Glow")
        self.assertEqual(args["发光"], 12)
        self.assertEqual(args["亮度"], 90)
        self.assertEqual(args["起始颜色"], "#1903FF")
        self.assertIs(args["淡出"], True)

    def test_change_to_color_uses_rgb_hex_values(self) -> None:
        calls = convert_tool_call_sequence_to_atomic_v1([{
            "tool": "apply_clip_component_snapshot",
            "args": {
                "clipAlias": "clip:1",
                "componentSnapshot": {
                    "matchName": "AE.ADBE Change To Color",
                    "displayName": "Change to Color",
                    "properties": [
                        {"index": 0, "displayName": "From", "value": 18374959162497966000},
                        {"index": 1, "displayName": "To", "value": 18374707373244721000},
                        {"index": 2, "displayName": "Change", "value": 3},
                    ],
                },
            },
        }])
        args = calls[0]["args"]
        self.assertEqual(args["From"], "#F8EB20")
        self.assertEqual(args["To"], "#13AAA7")
        self.assertEqual(args["Change"], 3)

    def test_fast_blur_target_keeps_tool_args_and_state_uses_component_properties(self) -> None:
        sample = self.sample()
        sample["output"]["gt_tool_calls"] = [
            {
                "tool": "create_clip_from_project_item",
                "args": {
                    "clipAlias": "clip:1",
                    "sequenceAlias": "sequence:1",
                    "projectItemAlias": "project-item:1",
                },
            },
            {
                "tool": "apply_fast_blur_effect",
                "args": {
                    "clipAlias": "clip:1",
                    "blurriness": 12,
                    "dimensions": 1,
                    "repeatEdgePixels": True,
                },
            },
        ]
        target_text, _ = build_target_json(sample, 100000)
        call = json.loads(target_text)["gtToolCalls"][1]
        self.assertEqual(call, {
            "tool": "apply_fast_blur_effect",
            "args": {
                "blurriness": 12,
                "dimensions": 1,
                "repeatEdgePixels": True,
            },
        })
        self.assertEqual(expand_compact_model_payload(call), {
            "tool": "apply_fast_blur_effect",
            "args": {
                "blurriness": 12,
                "dimensions": 1,
                "repeatEdgePixels": True,
            },
        })

        from export_ms_swift_qwen_omni_dataset import compact_component_for_prompt
        for component in [
            {"tool": "apply_fast_blur_effect", "properties": {"0:blurriness": 12}},
            {"match_name": "AE.ADBE Fast Blur", "properties": [
                {"index": 0, "display_name": "Blurriness", "value": 12},
            ]},
        ]:
            result = compact_model_payload(compact_component_for_prompt(
                component, clip_alias="clip:1", video_tracks=None,
            ), omit_clip_duration=True)
            self.assertEqual(result["component"], "fast_blur")
            self.assertNotIn("tool", result)
            self.assertNotIn("args", result)
            self.assertEqual(result["properties"]["blurriness"], 12)

    def test_state_component_names_do_not_rename_target_calls(self) -> None:
        from export_ms_swift_qwen_omni_dataset import state_component_payload
        cases = {
            "set_clip_motion": "motion",
            "set_clip_opacity": "opacity",
            "apply_track_matte_component": "track_matte",
            "apply_linear_wipe_effect": "linear_wipe",
            "apply_lumetri_effect": "lumetri",
            "ensure_clip_effect": "change_to_color",
        }
        for tool, expected in cases.items():
            args = {"matchName": "AE.ADBE Change To Color"} if tool == "ensure_clip_effect" else {"amount": 7}
            state = state_component_payload(tool, args)
            self.assertEqual(state, {"component": expected, "properties": args})
            target = compact_model_payload({"tool": tool, "args": args}, omit_clip_duration=False)
            self.assertEqual(target, {"tool": tool, "args": args})

    def test_prompt_components_use_atomic_names_and_columnar_curves(self) -> None:
        state = {
            "project": {
                "sequences": [{
                    "name": "Main",
                    "video_tracks": [{
                        "index": 0,
                        "clips": [{
                            "kind": "clip",
                            "node_id": "clip1",
                            "start": {"seconds": 0},
                            "end": {"seconds": 2},
                            "components": [{
                                "display_name": "运动",
                                "match_name": "AE.ADBE Motion",
                                "properties": [
                                    {"index": 0, "display_name": "位置", "value": [0.5, 0.5]},
                                    {
                                        "index": 1,
                                        "display_name": "缩放",
                                        "value": 80,
                                        "keyframes": [
                                            {
                                                "timeSeconds": 0,
                                                "value": 100,
                                                "curve": {
                                                    "interpolation": 0,
                                                    "spatial_interpolation": 0,
                                                    "in_velocity": 0,
                                                    "in_influence": 0.1667,
                                                    "out_velocity": -16.0985,
                                                    "out_influence": 0.1667,
                                                },
                                            },
                                            {
                                                "timeSeconds": 1,
                                                "value": 80,
                                                "curve": {
                                                    "interpolation": 0,
                                                    "spatial_interpolation": 0,
                                                    "in_velocity": -16.0985,
                                                    "in_influence": 0.1667,
                                                    "out_velocity": 0,
                                                    "out_influence": 0.1667,
                                                },
                                            },
                                        ],
                                    },
                                ],
                            }],
                        }],
                    }],
                }],
            }
        }
        compact = compact_model_payload(
            compact_state_for_prompt(state), omit_clip_duration=True
        )
        component = compact["project"]["sequences"][0]["video_tracks"][0]["clips"][0]["components"][0]
        self.assertEqual(component["component"], "motion")
        self.assertNotIn("display_name", json.dumps(component, ensure_ascii=False))
        self.assertNotIn("match_name", json.dumps(component, ensure_ascii=False))
        self.assertEqual(component["properties"]["position"], [0.5, 0.5])
        scale = component["properties"]["scale"]
        self.assertEqual(scale["timeSeconds"], [0, 1])
        self.assertEqual(scale["values"], [100, 80])
        self.assertEqual(scale["interpolation"], "linear")
        self.assertEqual(scale["spatialInterpolation"], "0")
        self.assertEqual(scale["outVelocity"], [-16.0985, 0])

    def test_simulated_component_stays_in_atomic_prompt_schema(self) -> None:
        state = {
            "clips": [{
                "kind": "clip",
                "node_id": "new1",
                "start": {"seconds": 0},
                "end": {"seconds": 1},
                "components": [{
                    "tool": "set_clip_motion",
                    "display_name": "Motion",
                    "match_name": "AE.ADBE Motion",
                    "properties": {
                        "0:position": [0.5, 0.5],
                        "1:scale": 80,
                        "2:keyframesByProperty": {
                            "scale": [
                                {"timeSeconds": 0, "value": 100},
                                {"timeSeconds": 1, "value": 80},
                            ]
                        },
                    },
                }],
            }]
        }
        compact = compact_model_payload(
            compact_state_for_prompt(state), omit_clip_duration=True
        )
        component = compact["clips"][0]["components"][0]
        self.assertEqual(component["component"], "motion")
        self.assertNotIn("display_name", json.dumps(component))
        self.assertEqual(component["properties"]["position"], [0.5, 0.5])
        self.assertEqual(component["properties"]["scale"]["values"], [100, 80])

    def test_keyframed_properties_replace_same_level_static_values(self) -> None:
        args = compact_model_payload(
            compact_gt_tool_call_payload(
            {
                "scale": 100,
                "scaleWidth": 100,
                "uniformScale": True,
                "keyframesByProperty": {
                    "scale": {"timeSeconds": [0, 4], "values": [100, 105]},
                    "scaleWidth": {"timeSeconds": [0, 4], "values": [100, 105]},
                },
            },
            ),
            omit_clip_duration=False,
        )
        self.assertNotIn("keyframesByProperty", args)
        self.assertEqual(args["scale"]["values"], [100, 105])
        self.assertEqual(args["scaleWidth"]["timeSeconds"], [0, 4])
        self.assertTrue(args["uniformScale"])

        expanded = expand_compact_model_payload({"tool": "set_clip_motion", "args": args})
        expanded_args = expanded["args"]
        self.assertNotIn("scale", expanded_args)
        self.assertNotIn("scaleWidth", expanded_args)
        self.assertEqual(
            expanded_args["keyframesByProperty"]["scale"],
            [
                {"timeSeconds": 0, "value": 100},
                {"timeSeconds": 4, "value": 105},
            ],
        )

    def test_precomputed_prompt_state_cannot_bypass_root_pruning(self) -> None:
        state = compact_state_for_prompt(build_prompt_state_view(self.sample()))
        root = state["project"]["root_item"]
        self.assertEqual(root["children"][0]["children"][0]["name"], "Main")
        self.assertEqual(len(state["project"]["sequences"]), 1)
        self.assertNotIn("legacy_title_text", str(root))
        self.assertNotIn("bakedCurve", str(root))
        self.assertEqual(compact_root_item_issues(state), [])

    def test_prompt_guide_describes_pruned_root(self) -> None:
        from export_ms_swift_qwen_omni_dataset import build_user_text

        sample = self.sample()
        sample.update(
            {
                "case_id": "1",
                "step_index": 0,
                "sequence_name": "Main",
            }
        )
        user_text, _ = build_user_text(sample, 1_000_000)
        self.assertIn("only already-created sequences, already-used assets", user_text)
        self.assertNotIn("the full project tree is kept", user_text)

    def test_transition_is_emitted_as_its_own_training_step(self) -> None:
        tool_plan = {
            "project": {"name": "Transition example"},
            "toolCalls": [
                {
                    "step": 1,
                    "tool": "import_media_item",
                    "args": {"projectItemAlias": "item:a", "filePath": "/tmp/a.mp4"},
                },
                {
                    "step": 2,
                    "tool": "create_sequence_asset",
                    "args": {
                        "sequenceAlias": "sequence:main",
                        "projectItemAlias": "item:sequence",
                        "name": "Main",
                    },
                },
                {
                    "step": 3,
                    "tool": "create_clip_from_project_item",
                    "args": {
                        "sequenceAlias": "sequence:main",
                        "clipAlias": "clip:a",
                        "projectItemAlias": "item:a",
                        "trackType": "video",
                        "trackIndex": 0,
                        "startTimeSeconds": 0,
                        "endTimeSeconds": 2,
                    },
                },
                {
                    "step": 4,
                    "tool": "create_clip_from_project_item",
                    "args": {
                        "sequenceAlias": "sequence:main",
                        "clipAlias": "clip:b",
                        "projectItemAlias": "item:a",
                        "trackType": "video",
                        "trackIndex": 0,
                        "startTimeSeconds": 2,
                        "endTimeSeconds": 4,
                    },
                },
                {
                    "step": 5,
                    "tool": "create_transition_from_snapshot",
                    "args": {
                        "transitionAlias": "transition:cross-dissolve",
                        "sequenceAlias": "sequence:main",
                        "trackType": "video",
                        "trackIndex": 0,
                        "nearTimeSeconds": 2,
                        "snapshot": {
                            "name": "Cross Dissolve",
                            "matchName": "AE.ADBE Cross Dissolve New",
                            "durationSeconds": 0.5,
                        },
                    },
                },
            ],
        }

        document = build_steps_payload(tool_plan, "/tmp/example.tool_calls.json")
        transition_steps = [
            step for step in document["steps"] if step["stepType"] == "transition_insert"
        ]
        self.assertEqual(len(transition_steps), 1)
        step = transition_steps[0]
        self.assertIsNone(step["sourceAsset"])
        self.assertEqual(step["gtToolCalls"][0]["tool"], "create_transition_from_snapshot")
        self.assertEqual(step["currentStateSummary"]["clipCount"], 2)
        self.assertEqual(step["currentStateSummary"]["transitionCount"], 0)
        completion = next(
            item for item in document["steps"] if item["stepType"] == "sequence_complete"
        )
        self.assertEqual(completion["currentStateSummary"]["transitionCount"], 1)
        self.assertEqual(document["stats"]["transitionInsertStepCount"], 1)

    def test_final_compaction_boundary_prunes_root_again(self) -> None:
        state = compact_state_for_prompt(self.sample()["input"]["prompt_state_json"])
        self.assertEqual(compact_root_item_issues(state), [])
        self.assertNotIn("Heavy title", str(state["project"]["root_item"]))

    def test_root_keeps_created_sequences_and_used_assets_only(self) -> None:
        reference_root = {
            "name": "Project",
            "node_id": "root",
            "type": 3,
            "is_sequence": False,
            "children": [
                {
                    "name": "Assets",
                    "node_id": "assets",
                    "type": 2,
                    "is_sequence": False,
                    "children": [
                        {"name": "Used.png", "node_id": "used", "type": 1, "is_sequence": False, "children": []},
                        {
                            "name": "Future.png",
                            "node_id": "future",
                            "type": 1,
                            "is_sequence": False,
                            "children": [],
                        },
                    ],
                },
                {
                    "name": "Sequences",
                    "node_id": "sequences",
                    "type": 2,
                    "is_sequence": False,
                    "children": [
                        {"name": "Main", "node_id": "seq", "type": 1, "is_sequence": True, "children": []}
                    ],
                },
                {
                    "name": "Empty",
                    "node_id": "empty",
                    "type": 2,
                    "is_sequence": False,
                    "children": [],
                },
            ],
        }
        reference_project = {
            "project": {
                "root_item": reference_root,
                "sequences": [
                    {
                        "index": 0,
                        "name": "Main",
                        "project_item": {"node_id": "seq", "name": "Main", "is_sequence": True},
                        "video_tracks": [{"index": 0, "id": 1, "name": "Video 1"}],
                        "audio_tracks": [],
                    }
                ],
            }
        }
        normalized = {
            "activeSequenceAlias": "sequence:seq",
            "sequences": [
                {
                    "alias": "sequence:seq",
                    "projectItemAlias": "project-item:seq",
                    "name": "Main",
                    "videoTracks": [
                        {
                            "index": 0,
                            "clips": [
                                {
                                    "alias": "clip:1",
                                    "projectItemAlias": "project-item:used",
                                    "name": "Used.png",
                                    "trackType": "video",
                                }
                            ],
                        }
                    ],
                    "audioTracks": [],
                }
            ],
            "projectItems": [
                {"alias": "project-item:used"},
                {"alias": "project-item:future"},
            ],
        }
        state = materialize_prompt_project_state_json(
            normalized,
            reference_project_json=reference_project,
            reference_item_by_node_id={
                "root": reference_root,
                "used": reference_root["children"][0]["children"][0],
                "future": reference_root["children"][0]["children"][1],
                "seq": reference_root["children"][1]["children"][0],
            },
            reference_sequence_by_node_id={"seq": reference_project["project"]["sequences"][0]},
        )
        compact = compact_state_for_prompt(build_prompt_state_view({"input": {"prompt_state_json": state}}))
        root_text = json.dumps(compact["project"]["root_item"])
        self.assertIn("Used.png", root_text)
        self.assertIn("Main", root_text)
        self.assertNotIn("Future.png", root_text)
        self.assertNotIn("Empty", root_text)
        self.assertEqual(compact_root_item_issues(compact), [])

    def test_common_effect_values_are_semantic(self) -> None:
        calls = convert_tool_call_sequence_to_atomic_v1(
            [
                {
                    "tool": "apply_clip_component_snapshot",
                    "args": {
                        "clipAlias": "clip:1",
                        "componentSnapshot": {
                            "index": 0,
                            "matchName": "AE.ADBE Opacity",
                            "properties": [
                                {"displayName": "Opacity", "value": 100},
                                {"displayName": "Blend Mode", "value": 22},
                            ],
                        },
                    },
                },
                {
                    "tool": "apply_clip_component_snapshot",
                    "args": {
                        "clipAlias": "clip:1",
                        "componentSnapshot": {
                            "index": 2,
                            "matchName": "AE.ADBE Legacy Key Track Matte",
                            "properties": [
                                {"displayName": "Matte", "value": 29},
                                {"displayName": "Composite Using", "value": 1},
                                {"displayName": "Reverse", "value": False},
                            ],
                        },
                    },
                },
                {
                    "tool": "apply_clip_component_snapshot",
                    "args": {
                        "clipAlias": "clip:1",
                        "componentSnapshot": {
                            "index": 3,
                            "matchName": "AE.ADBE Geometry2",
                            "properties": [{"displayName": "Sampling", "value": 1}],
                        },
                    },
                },
                {
                    "tool": "apply_clip_component_snapshot",
                    "args": {
                        "clipAlias": "clip:1",
                        "componentSnapshot": {
                            "index": 4,
                            "matchName": "AE.ADBE Ramp",
                            "properties": [{"displayName": "Ramp Shape", "value": 0}],
                        },
                    },
                },
            ],
            video_tracks=[
                {"index": 0, "id": 1},
                {"index": 1, "id": 17},
                {"index": 2, "id": 29},
            ],
        )
        by_tool = {call["tool"]: call["args"] for call in calls}
        self.assertEqual(by_tool["set_clip_opacity"]["blendMode"], "screen")
        self.assertEqual(by_tool["apply_track_matte_component"]["matteVideoTrackIndex"], 2)
        self.assertEqual(by_tool["apply_track_matte_component"]["compositeUsing"], "matte_luma")
        self.assertEqual(by_tool["apply_transform_effect"]["sampling"], "bicubic")
        self.assertEqual(by_tool["apply_ramp_effect"]["rampShape"], "linear_ramp")
        self.assertEqual(effect_semantic_issues({"gtToolCalls": calls}), [])

    def test_track_matte_uses_source_track_id_when_legacy_display_number_collides(self) -> None:
        video_tracks = [
            {"index": 0, "id": 1, "clips": []},
            {"index": 1, "id": 2, "clips": []},
            {"index": 2, "id": 3, "clips": []},
            {"index": 3, "id": 7, "clips": []},
            {"index": 4, "id": 10, "clips": []},
            {"index": 5, "id": 11, "clips": [{
                "node_id": "target",
                "components": [{
                    "match_name": "AE.ADBE Legacy Key Track Matte",
                    "properties": [{"index": 0, "value": 12}],
                }],
            }]},
            {"index": 6, "id": 12, "clips": []},
        ]
        calls = convert_tool_call_sequence_to_atomic_v1([{
            "tool": "apply_clip_component_snapshot",
            "args": {
                "clipAlias": "clip:target",
                "componentSnapshot": {
                    "index": 2,
                    "matchName": "AE.ADBE Legacy Key Track Matte",
                    "properties": [
                        {"displayName": "Matte", "value": 7},
                        {"displayName": "Composite Using", "value": 0},
                        {"displayName": "Reverse", "value": False},
                    ],
                },
            },
        }], video_tracks=video_tracks)
        self.assertEqual(calls[0]["args"]["matteVideoTrackIndex"], 6)

    def test_text_creation_is_conditioned_on_source_text(self) -> None:
        sample = {
            "input": {
                "source_asset": {
                    "kind": "text_graphic",
                    "name": "Graphic",
                    "textContent": ["", "YOUR SITE.COM"],
                }
            },
            "output": {
                "gt_tool_calls": [
                    {
                        "tool": "add_graphic_text_layer",
                        "args": {"textDocument": {"text": ""}},
                    },
                    {
                        "tool": "add_graphic_text_layer",
                        "args": {"textDocument": {"text": "YOUR SITE.COM"}},
                    }
                ]
            },
        }
        source = compact_source_asset_for_prompt(sample["input"]["source_asset"], sample=sample)
        target = {"gtToolCalls": sample["output"]["gt_tool_calls"]}
        self.assertEqual(source["textContent"], ["YOUR SITE.COM"])
        self.assertEqual(text_conditioning_issues(source, target), [])
        sample["input"]["source_asset"]["textContent"] = ["WRONG"]
        with self.assertRaisesRegex(ValueError, "does not match"):
            compact_source_asset_for_prompt(sample["input"]["source_asset"], sample=sample)

    def test_all_time_based_sources_require_positive_intrinsic_duration(self) -> None:
        for kind in ("audio", "video", "sequence_render"):
            sample = {
                "input": {"source_asset": {"kind": kind, "name": "Source", "durationSeconds": 1.25}},
                "output": {"gt_tool_calls": []},
            }
            source = compact_source_asset_for_prompt(sample["input"]["source_asset"], sample=sample)
            self.assertEqual(source["durationSeconds"], 1.25)
            self.assertEqual(source_asset_duration_issues(source), [])

            sample["input"]["source_asset"]["durationSeconds"] = None
            with self.assertRaisesRegex(ValueError, "finite positive intrinsic duration"):
                compact_source_asset_for_prompt(sample["input"]["source_asset"], sample=sample)
            self.assertTrue(source_asset_duration_issues(sample["input"]["source_asset"]))

    def test_recoverable_sequence_render_does_not_require_base_duration(self) -> None:
        sample = {
            "input": {"source_asset": {
                "kind": "sequence_render",
                "name": "Empty placeholder",
                "_sequenceRenderPolicy": {
                    "mode": "empty_placeholder",
                    "base_render_required": False,
                    "duration_seconds": None,
                },
            }},
            "output": {"gt_tool_calls": []},
        }
        source = compact_source_asset_for_prompt(sample["input"]["source_asset"], sample=sample)
        self.assertEqual(source, {
            "kind": "sequence_render",
            "name": "Empty placeholder",
            "projectItemAlias": None,
        })

    def test_build_record_audits_invalid_intrinsic_duration_without_hiding_other_errors(self) -> None:
        sample = self.sample()
        sample.update({"case_id": "1", "step_index": 7, "sequence_name": "Main"})
        sample["input"]["source_asset"] = {
            "kind": "sequence_render",
            "name": "Broken render",
            "durationSeconds": None,
        }

        media_result = ("", [], [], [], True, [])
        with patch(
            "export_ms_swift_qwen_omni_dataset.build_media_prefix_and_payloads",
            return_value=media_result,
        ):
            record, skip = build_record(
                sample,
                max_prompt_state_chars=1_000_000,
                max_target_chars=1_000_000,
                video_fps=1.0,
                video_num_frames=64,
                vision_min_pixels=37_632,
                vision_max_pixels=99_568,
                max_ratio=300,
                audio_max_seconds=45,
                audio_max_samples=720_000,
                skip_media_checks=True,
                skip_truncated_targets=True,
                skip_truncated_prompts=True,
            )
            self.assertIsNone(record)
            self.assertEqual(skip["reason"], "invalid_source_asset_intrinsic_duration")
            self.assertEqual(skip["sourceAssetKind"], "sequence_render")

            with patch(
                "export_ms_swift_qwen_omni_dataset.build_user_text",
                side_effect=ValueError("unrelated contract failure"),
            ):
                with self.assertRaisesRegex(ValueError, "unrelated contract failure"):
                    build_record(
                        sample,
                        max_prompt_state_chars=1_000_000,
                        max_target_chars=1_000_000,
                        video_fps=1.0,
                        video_num_frames=64,
                        vision_min_pixels=37_632,
                        vision_max_pixels=99_568,
                        max_ratio=300,
                        audio_max_seconds=45,
                        audio_max_samples=720_000,
                        skip_media_checks=True,
                        skip_truncated_targets=True,
                        skip_truncated_prompts=True,
                    )

    def test_non_time_based_source_does_not_invent_duration(self) -> None:
        sample = {
            "input": {"source_asset": {"kind": "image", "name": "Still"}},
            "output": {"gt_tool_calls": []},
        }
        source = compact_source_asset_for_prompt(sample["input"]["source_asset"], sample=sample)
        self.assertNotIn("durationSeconds", source)

    def test_source_asset_display_size_is_preserved_or_probed(self) -> None:
        sample = {"input": {}, "output": {"gt_tool_calls": []}}
        source = compact_source_asset_for_prompt(
            {"kind": "image", "name": "Still", "sourceDisplaySize": [640, 360]},
            sample=sample,
        )
        self.assertEqual(source["sourceDisplaySize"], [640, 360])

        with patch("export_ms_swift_qwen_omni_dataset.video_display_dimensions", return_value=(1920, 1080)):
            source = compact_source_asset_for_prompt(
                {"kind": "video", "name": "Clip", "durationSeconds": 2, "resolvedFilePath": "/tmp/clip.mov"},
                sample=sample,
            )
        self.assertEqual(source["sourceDisplaySize"], [1920, 1080])

    def test_generated_source_inherits_implicit_project_item_identity(self) -> None:
        source = compact_source_asset_for_prompt(
            {"kind": "generated_item", "name": "Adjustment Layer"},
            sample={
                "input": {},
                "output": {
                    "gt_tool_calls": [{
                        "tool": "create_clip_from_project_item",
                        "args": {"projectItemAlias": "project-item:adjustment1"},
                    }]
                },
            },
        )
        self.assertEqual(source["projectItemAlias"], "project-item:adjustment1")

    def test_video_display_size_applies_sample_aspect_ratio(self) -> None:
        probe = {
            "streams": [{
                "codec_type": "video",
                "width": 1440,
                "height": 1080,
                "sample_aspect_ratio": "4:3",
            }]
        }
        with patch("export_ms_swift_qwen_omni_dataset._run_ffprobe_json", return_value=probe):
            self.assertEqual(video_display_dimensions("/tmp/anamorphic.mov"), (1920, 1080))

    def test_baked_curve_target_fails_closed(self) -> None:
        sample = self.sample()
        sample["output"]["gt_tool_calls"] = [{"tool": "x", "args": {"bakedCurve": [1, 2]}}]
        with self.assertRaisesRegex(ValueError, "baked curve"):
            build_target_json(sample, 1_000_000)

    def test_property_codec_round_trips_and_preserves_control_type(self) -> None:
        properties = [
            {"index": 0, "display_name": "Hue", "parameterControlType": 3, "value": 0},
            {"index": 1, "display_name": "Label: primary", "value": "Title"},
        ]
        encoded = encode_property_array(properties)
        self.assertEqual(encoded["0:Hue"], {"value": 0, "controlType": 3})
        self.assertEqual(encoded["1:Label: primary"], "Title")
        self.assertEqual(decode_property_map(encoded), properties)

    def test_property_codec_accepts_transition_display_name_casing(self) -> None:
        encoded = encode_property_array([{"index": 0, "displayName": "Input", "value": 4294967293}])
        self.assertEqual(encoded, {"0:Input": 4294967293})

    def test_property_codec_preserves_metadata_only_groups(self) -> None:
        properties = [
            {
                "index": 1,
                "display_name": "Transform",
                "kind": "group",
                "properties": [{"index": 2, "displayName": "Position", "value": [0.5, 0.5]}],
            }
        ]
        encoded = compact_model_payload({"properties": properties}, omit_clip_duration=False)["properties"]
        self.assertEqual(encoded["1:Transform"]["kind"], "group")
        self.assertEqual(encoded["1:Transform"]["properties"], {"2:Position": [0.5, 0.5]})
        decoded = expand_compact_model_payload({"properties": encoded})["properties"]
        self.assertNotIn("value", decoded[0])
        self.assertEqual(decoded[0]["properties"][0]["display_name"], "Position")

    def test_keyframe_codec_round_trips_with_constant_columns(self) -> None:
        rows = [
            {
                "timeSeconds": 0,
                "value": [0.5, 0.25],
                "interpolation": "5",
                "inVelocity": 0,
            },
            {
                "timeSeconds": 1,
                "value": [0.75, 0.25],
                "interpolation": "5",
                "inVelocity": 0.2,
            },
        ]
        encoded = encode_keyframe_rows(rows)
        self.assertEqual(encoded["interpolation"], "bezier")
        self.assertEqual(encoded["inVelocity"], [0, 0.2])
        self.assertEqual(decode_keyframe_columns(encoded), rows)

    def test_compact_codec_promotes_style_and_omits_derived_duration(self) -> None:
        payload = {
            "kind": "clip",
            "start": {"seconds": 2},
            "end": {"seconds": 5},
            "duration": {"seconds": 3},
            "project_item": {"name": "Title"},
            "components": [
                {
                    "properties": [
                        {
                            "index": 0,
                            "display_name": "Text",
                            "value": {
                                "text": "Hello",
                                "styleRuns": {
                                    "font_name": {"value": "Aller"},
                                    "fill_color": {"value": 16777215},
                                    "fill_visible": {"value": False},
                                    "stroke_visible": {"value": True},
                                },
                            },
                            "keyframes": [
                                {"timeSeconds": 0, "value": 1, "interpolation": "5"},
                                {"timeSeconds": 1, "value": 2, "interpolation": "5"},
                            ],
                        }
                    ]
                }
            ],
        }
        compacted = compact_model_payload(payload, omit_clip_duration=True)
        self.assertNotIn("duration", compacted)
        prop = compacted["components"][0]["properties"]["0:Text"]
        self.assertEqual(prop["value"]["fontName"], "Aller")
        self.assertEqual(prop["value"]["fillColor"], "#FFFFFF")
        self.assertIs(prop["value"]["fillVisible"], False)
        self.assertIs(prop["value"]["strokeVisible"], True)
        self.assertEqual(prop["keyframes"]["interpolation"], "bezier")
        self.assertNotIn("styleRuns", json.dumps(compacted))
        self.assertEqual(compact_codec_issues(compacted, prompt_state=True), [])

    def test_target_uses_columnar_keyframes_and_drops_style_runs(self) -> None:
        sample = self.sample()
        sample["output"]["gt_tool_calls"] = [
            {
                "tool": "set_clip_motion",
                "args": {
                    "keyframesByProperty": {
                        "position": [
                            {"timeSeconds": 0, "value": [0, 0], "interpolation": "5"},
                            {"timeSeconds": 1, "value": [1, 1], "interpolation": "5"},
                        ]
                    },
                    "textDocument": {
                        "text": "Hello",
                        "styleRuns": {
                            "font_name": {"value": "Aller"},
                            "fill_visible": {"value": False},
                        },
                    },
                },
            }
        ]
        target_text, truncation = build_target_json(sample, 1_000_000)
        target = json.loads(target_text)
        self.assertFalse(truncation["truncated"])
        args = target["gtToolCalls"][0]["args"]
        self.assertNotIn("keyframesByProperty", args)
        self.assertEqual(args["position"]["interpolation"], "bezier")
        self.assertEqual(args["textDocument"]["fontName"], "Aller")
        self.assertIs(args["textDocument"]["fillVisible"], False)
        self.assertNotIn("styleRuns", target_text)
        self.assertEqual(compact_codec_issues(target, prompt_state=False), [])
        expanded = expand_compact_model_payload(target)
        position_rows = expanded["gtToolCalls"][0]["args"]["keyframesByProperty"]["position"]
        self.assertEqual(position_rows[0]["value"], [0, 0])
        self.assertEqual(position_rows[1]["interpolation"], "5")

    def test_target_compacts_nested_effect_property_value(self) -> None:
        sample = self.sample()
        source_properties = [
            {"index": 2, "displayName": "Position", "value": [0.5, 0.5]},
            {"index": 6, "displayName": "Rotation", "parameterControlType": 3, "value": 0},
        ]
        sample["output"]["gt_tool_calls"] = [
            {
                "tool": "set_clip_effect_param",
                "args": {"componentAlias": "component:clip:2:Text", "paramName": "Transform", "value": source_properties},
            }
        ]

        target_text, _truncation = build_target_json(sample, 1_000_000)
        target = json.loads(target_text)
        encoded = target["gtToolCalls"][0]["args"]["value"]
        self.assertEqual(encoded["2:Position"], [0.5, 0.5])
        self.assertEqual(encoded["6:Rotation"], {"value": 0, "controlType": 3})
        self.assertNotIn("parameterControlType", target_text)
        self.assertEqual(compact_codec_issues(target, prompt_state=False), [])

        expanded = expand_compact_model_payload(target)
        decoded = expanded["gtToolCalls"][0]["args"]["value"]
        self.assertEqual(decoded[0], {"index": 2, "display_name": "Position", "value": [0.5, 0.5]})
        self.assertEqual(
            decoded[1],
            {"index": 6, "display_name": "Rotation", "value": 0, "parameterControlType": 3},
        )

    def test_checker_does_not_treat_unrelated_indexed_lists_as_properties(self) -> None:
        payload = {
            "items": [
                {"index": 0, "display_name": "Sequence item", "node_id": "item-0"},
                {"index": 1, "display_name": "Sequence item 2", "node_id": "item-1"},
            ]
        }
        self.assertEqual(compact_codec_issues(payload, prompt_state=True), [])


if __name__ == "__main__":
    unittest.main()

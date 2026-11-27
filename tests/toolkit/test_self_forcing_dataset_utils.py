#!/usr/bin/env python3
from __future__ import annotations

import json
import unittest

from compact_v2_codec import decode_local_ids
from demo_qwen_omni_infer_from_payload import encode_record_as_compact_v2
from self_forcing_dataset_utils import (
    PromptRolloutState,
    align_prompt_media_with_ms_swift,
    build_self_forced_row,
    complete_tool_calls_for_row,
    compact_online_state_for_prompt,
    decode_compact_v2_value,
    extract_json_after_label,
    parse_assistant_tool_calls,
    replace_json_after_label,
    sft_aligned_processor_kwargs,
)


def source_row() -> dict:
    state = {
        "project": {
            "active_sequence_alias": "sequence:abc",
            "root_item": {
                "name": "Project",
                "node_id": "root",
                "is_sequence": False,
                "children": [{"node_id": "asset1", "name": "asset.mp4", "is_sequence": False}],
            },
            "sequences": [
                {
                    "name": "Main",
                    "project_item": {"node_id": "abc", "name": "Main", "is_sequence": True},
                    "video_tracks": [{"index": 0, "id": 1, "name": "Video 1", "media_type": "Video"}],
                    "audio_tracks": [{"index": 0, "id": 2, "name": "Audio 1", "media_type": "Audio"}],
                }
            ],
        }
    }
    user = (
        "Current state video: <video>\n\n"
        f"project_state_json:\n{json.dumps(state, separators=(',', ':'))}\n\n"
        "source_asset_json:\n{}\nSource: <video>"
    )
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": '{"gtToolCalls":[]}'},
        ],
        "videos": ["current.mp4", "source.mp4"],
        "metadata": {"case_id": "1", "step_index": 1, "sequence_name": "Main", "codec": "compact-v1"},
    }


class SelfForcingDatasetUtilsTest(unittest.TestCase):
    def test_insert_source_interval_survives_prompt_compaction(self) -> None:
        from export_ms_swift_qwen_omni_dataset import compact_state_for_prompt

        for extra, expected_out in [
            ({"sourceOutSeconds": 6.366667}, 6.366667),
            ({"sourceOutSeconds": 99, "durationSeconds": 3}, 5),
        ]:
            with self.subTest(extra=extra):
                state = PromptRolloutState()
                _, before = build_self_forced_row(source_row(), state, [])
                state.apply_tool_calls([
                    {"tool": "create_clip_from_project_item", "args": {
                        "name": "asset.mp4", "trackType": "video", "trackIndex": 0,
                        "startTimeSeconds": 7, "sourceInSeconds": 2, **extra,
                    }},
                ], gt_project_state=before, default_sequence_alias="sequence:abc",
                    default_project_item_alias="project-item:asset1")
                prompt = compact_state_for_prompt(state.project_state_for_prompt(before))
                clip = prompt["project"]["sequences"][0]["video_tracks"][0]["clips"][0]
                self.assertEqual(clip["sourceInSeconds"], 2)
                self.assertEqual(clip["sourceOutSeconds"], expected_out)
                self.assertEqual(clip["startTimeSeconds"], 7)
                self.assertAlmostEqual(clip["endTimeSeconds"], 7 + expected_out - 2)
                self.assertNotIn("in_point", clip)
                self.assertNotIn("out_point", clip)

    def test_online_state_matches_training_time_and_component_contract(self) -> None:
        from compact_v2_codec import compact_project_root
        from export_ms_swift_qwen_omni_dataset import (
            compact_model_payload, compact_numeric_precision, compact_state_for_prompt,
        )
        from adaptive_keyframe_reduction import reduce_dense_linear_keyframes
        state = {"project": {"root_item": {
            "name": "Project", "node_id": "000f4240", "is_sequence": False,
            "children": [{"name": "Asset", "node_id": "000f4241", "is_sequence": False}],
        }, "sequences": [{"video_tracks": [{"index": 1, "clips": [{
            "kind": "clip", "node_id": "generated-id", "name": "Existing",
            "start": {"seconds": 0}, "end": {"seconds": 4.004},
            "in_point": {"seconds": 1}, "out_point": {"seconds": 5.004},
            "duration": {"seconds": 4.004}, "caption": "Source caption",
            "components": [{"tool": "set_clip_motion", "component_alias": "runtime-only",
                "properties": {"0:scale": {"timeSeconds": [2.002, 3.003],
                    "values": [100, 110], "interpolation": "bezier"}}}],
        }]}]}]}}
        original = json.loads(json.dumps(state))
        expected = compact_project_root(compact_numeric_precision(compact_model_payload(
            compact_state_for_prompt(reduce_dense_linear_keyframes(state)),
            omit_clip_duration=True,
        )))
        compact = compact_online_state_for_prompt(compact_project_root(state))
        self.assertEqual(compact, expected)
        self.assertEqual(state, original)
        self.assertEqual(compact_online_state_for_prompt(compact), compact)
        clip = compact["project"]["sequences"][0]["video_tracks"][0]["clips"][0]
        self.assertEqual(clip["endTimeSeconds"], 4.004)
        self.assertEqual(clip["sourceInSeconds"], 1)
        self.assertEqual(clip["caption"], "Source caption")
        self.assertEqual(clip["components"][0]["component"], "motion")
        self.assertEqual(clip["components"][0]["properties"]["scale"]["timeSeconds"], [2.002, 3.003])
        self.assertNotIn("end", clip)
        self.assertNotIn("duration", clip)

    def test_fast_blur_component_schema_is_normalized_for_runtime(self) -> None:
        calls, error = parse_assistant_tool_calls(
            '{"ToolCalls":[{"component":"fast_blur","properties":{"blurriness":12}}]}'
        )
        self.assertIsNone(error)
        self.assertEqual(calls, [{
            "tool": "apply_fast_blur_effect",
            "args": {"blurriness": 12},
        }])

    def test_implicit_create_bindings_are_restored_from_row_context(self) -> None:
        row = source_row()
        row["messages"][0]["content"] = row["messages"][0]["content"].replace(
            "source_asset_json:\n{}",
            'source_asset_json:\n{"projectItemAlias":"project-item:asset1"}',
        )
        calls = complete_tool_calls_for_row(row, [
            {
                "tool": "create_clip_from_project_item",
                "args": {"trackType": "video", "trackIndex": 0},
            },
            {"tool": "set_clip_opacity", "args": {"clipAlias": "clip:new1", "opacity": 70}},
        ])
        self.assertEqual(calls[0]["args"]["clipAlias"], "clip:new1")
        self.assertEqual(calls[0]["args"]["sequenceAlias"], "sequence:abc")
        self.assertEqual(calls[0]["args"]["projectItemAlias"], "project-item:asset1")

        stripped = [
            {"tool": "create_clip_from_project_item", "args": {"trackType": "video", "trackIndex": 0}},
            {"tool": "set_clip_motion", "args": {"scale": 50}},
            {"tool": "ensure_clip_effect", "args": {"matchName": "AE.ADBE Noise", "noiseAmount": 5}},
        ]
        row["metadata"]["implicitCreateBindings"] = [{"clipAlias": "clip:new2"}]
        completed = complete_tool_calls_for_row(row, stripped)
        self.assertEqual([call["args"].get("clipAlias") for call in completed], [
            "clip:new2", "clip:new2", "clip:new2"
        ])

    def test_json_simulator_accepts_implicit_create_bindings(self) -> None:
        state = PromptRolloutState()
        _first, gt_state = build_self_forced_row(source_row(), state, [])
        state.apply_tool_calls(
            [
                {
                    "tool": "create_clip_from_project_item",
                    "args": {
                        "name": "asset.mp4",
                        "trackType": "video",
                        "trackIndex": 0,
                        "startTimeSeconds": 0,
                        "sourceInSeconds": 0,
                        "sourceOutSeconds": 1,
                    },
                },
                {"tool": "set_clip_opacity", "args": {"clipAlias": "clip:new1", "opacity": 70}},
            ],
            gt_project_state=gt_state,
            default_sequence_alias="sequence:abc",
            default_project_item_alias="project-item:asset1",
        )
        clip = state.sequence_by_alias["sequence:abc"]["video_tracks"][0]["clips"][0]
        self.assertEqual(clip["node_id"], "new1")
        self.assertEqual(clip["project_item"]["node_id"], "asset1")
        self.assertEqual(clip["components"][0]["properties"], {"0:opacity": 70})

    def test_online_state_carries_matching_source_caption(self) -> None:
        row = source_row()
        row["messages"][0]["content"] = row["messages"][0]["content"].replace(
            'source_asset_json:\n{}',
            'source_asset_json:\n{"projectItemAlias":"project-item:source-only"}',
        )
        state = PromptRolloutState()
        _first, before = build_self_forced_row(row, state, [])
        state.apply_tool_calls(
            [{"tool": "create_clip_from_project_item", "args": {
                "name": "source-only.mp4", "trackType": "video", "trackIndex": 0,
                "startTimeSeconds": 0, "durationSeconds": 2,
            }}],
            gt_project_state=before,
            default_sequence_alias="sequence:abc",
            default_project_item_alias="project-item:source-only",
        )
        next_state = json.loads(json.dumps(before))
        next_state["project"]["sequences"][0]["video_tracks"][0]["clips"] = [{
            "project_item": {"node_id": "source-only", "name": "source-only.mp4"},
            "media_type": "Video", "caption": "A blue source image.",
        }]
        forced = state.project_state_for_prompt(next_state)
        clip = forced["project"]["sequences"][0]["video_tracks"][0]["clips"][0]
        self.assertEqual(clip["project_item"]["node_id"], "source-only")
        self.assertEqual(clip["caption"], "A blue source image.")

    def test_rollout_media_preprocessing_matches_ms_swift_effective_input(self) -> None:
        conversation = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": "https://example.com/state.mp4",
                        "fps": 1.0,
                        "nframes": 64,
                        "min_pixels": 37632,
                        "max_pixels": 99568,
                    },
                    {"type": "text", "text": "prompt"},
                ],
            }
        ]
        aligned = align_prompt_media_with_ms_swift(conversation)
        self.assertEqual(
            aligned[0]["content"][0],
            {"type": "video", "video": "https://example.com/state.mp4"},
        )
        self.assertEqual(sft_aligned_processor_kwargs(), {})

    def test_sft_aligned_prompt_keeps_gt_state_video_and_target(self) -> None:
        source = source_row()
        forced, _ = build_self_forced_row(
            source,
            PromptRolloutState(),
            [{"step_index": 0, "sequence_name": "Main", "source": "model", "tool_calls": []}],
            include_rollout_history=False,
            omit_current_render=False,
        )
        self.assertEqual(forced["videos"], source["videos"])
        self.assertIn("Current state video: <video>", forced["messages"][0]["content"])
        self.assertNotIn("Self-forcing history", forced["messages"][0]["content"])
        self.assertEqual(forced["messages"][1]["content"], source["messages"][1]["content"])
        metadata = forced["metadata"]["self_forcing"]
        self.assertFalse(metadata["includeRolloutHistory"])
        self.assertFalse(metadata["gtCurrentRenderOmitted"])
        self.assertFalse(metadata["gtCurrentRenderReplaced"])

    def test_sft_aligned_prompt_omits_history_and_gt_state_video(self) -> None:
        history = [
            {
                "step_index": 147,
                "sequence_name": "Scene 10",
                "source": "model_rollout",
                "tool_calls": [
                    {"tool": "create_clip_from_project_item", "args": {}},
                    {"tool": "set_clip_motion", "args": {}},
                    {"tool": "set_clip_opacity", "args": {}},
                ],
            }
        ]
        forced, _ = build_self_forced_row(
            source_row(),
            PromptRolloutState(),
            history,
            include_rollout_history=False,
        )
        user = forced["messages"][0]["content"]
        self.assertNotIn("Self-forcing history", user)
        self.assertNotIn("previous_rollout_tool_calls_json", user)
        self.assertNotIn("Current state video: <video>", user)
        self.assertIn("Current state video omitted", user)
        self.assertEqual(forced["videos"], ["source.mp4"])
        metadata = forced["metadata"]["self_forcing"]
        self.assertFalse(metadata["includeRolloutHistory"])
        self.assertEqual(metadata["historySteps"], 0)
        self.assertTrue(metadata["gtCurrentRenderOmitted"])

    def test_online_observation_replaces_only_gt_current_render(self) -> None:
        forced, _ = build_self_forced_row(
            source_row(),
            PromptRolloutState(),
            [{"step_index": 0, "sequence_name": "Main", "source": "model", "tool_calls": []}],
            current_render_override="/tmp/online-step.mp4",
        )
        self.assertEqual(forced["videos"], ["/tmp/online-step.mp4", "source.mp4"])
        user = forced["messages"][0]["content"]
        self.assertIn("Current state video: <video>", user)
        self.assertIn("previous online simulator render", user)
        metadata = forced["metadata"]["self_forcing"]
        self.assertTrue(metadata["gtCurrentRenderReplaced"])
        self.assertFalse(metadata["gtCurrentRenderOmitted"])

    def test_recovers_only_valid_unwrapped_model_tool_objects(self) -> None:
        text = (
            '{"tool":"create_clip_from_project_item","args":{"trackIndex":2}},'
            '{"tool":"set_clip_opacity","args":{"opacity":42}}]}'
        )
        calls, error = parse_assistant_tool_calls(text)
        self.assertEqual([call["tool"] for call in calls or []], [
            "create_clip_from_project_item",
            "set_clip_opacity",
        ])
        self.assertIn("recovered_unwrapped_tool_calls", error or "")

    def test_recovers_complete_prefix_calls_from_truncated_payload(self) -> None:
        text = (
            '{"gtToolCalls":['
            '{"tool":"create_clip_from_project_item","args":{"trackIndex":2}},'
            '{"tool":"set_clip_opacity","args":{"opacity":42}},'
            '{"tool":"set_clip_motion","args":{"keyframesByProperty":{"scale":'
            '{"timeSeconds":[0,0.0333],"values":[100'
        )
        calls, error = parse_assistant_tool_calls(text)
        self.assertEqual(
            [call["tool"] for call in calls or []],
            ["create_clip_from_project_item", "set_clip_opacity"],
        )
        self.assertIn("recovered_unwrapped_tool_calls", error or "")

    def test_repairs_only_missing_structural_closers(self) -> None:
        text = (
            '{"cot":"done","ToolCalls":['
            '{"tool":"create_clip_from_project_item","args":{"trackIndex":2}]}'
        )
        # The call object lost its closing brace, but every semantic
        # tool-call token is present.
        calls, error = parse_assistant_tool_calls(text)
        self.assertIsNone(error)
        self.assertEqual(calls, [
            {"tool": "create_clip_from_project_item", "args": {"trackIndex": 2}}
        ])

    def test_does_not_repair_truncation_inside_tool_argument(self) -> None:
        text = (
            '{"ToolCalls":[{"tool":"set_clip_opacity","args":'
            '{"opacity":{"timeSeconds":[0,1],"values":[0'
        )
        calls, error = parse_assistant_tool_calls(text)
        self.assertIsNone(calls)
        self.assertIsNotNone(error)

    def test_does_not_treat_semantic_plan_array_as_tool_calls(self) -> None:
        text = (
            '{"semanticPlan":[{"clipId":"clip:x","function":"intro"}],'
            '"ToolCalls":[{"tool":"create_clip_from_project_item",'
            '"args":{"trackIndex":2}}],"broken":"'
        )
        calls, error = parse_assistant_tool_calls(text)
        self.assertEqual(
            [call["tool"] for call in calls or []],
            ["create_clip_from_project_item"],
        )
        self.assertIn("recovered_unwrapped_tool_calls", error or "")

    def test_omits_gt_render_and_propagates_predicted_track(self) -> None:
        state = PromptRolloutState()
        first, gt_state = build_self_forced_row(source_row(), state, [])
        self.assertEqual(first["videos"], ["source.mp4"])
        first_user = first["messages"][0]["content"]
        self.assertNotIn("Current state video: <video>", first_user)

        calls = [
            {
                "tool": "create_clip_from_project_item",
                "args": {
                    "clipAlias": "clip:c1",
                    "sequenceAlias": "sequence:abc",
                    "projectItemAlias": "project-item:asset1",
                    "trackType": "audio",
                    "trackIndex": 3,
                    "startTimeSeconds": 2,
                    "sourceInSeconds": 0,
                    "sourceOutSeconds": 4,
                },
            },
            {
                "tool": "set_clip_opacity",
                "args": {
                    "clipAlias": "clip:c1",
                    "componentAlias": "component:clip_c1:0:AE.ADBE_Opacity",
                    "opacity": 42,
                },
            },
        ]
        state.apply_tool_calls(calls, gt_project_state=gt_state, default_sequence_alias="sequence:abc")
        second, _ = build_self_forced_row(source_row(), state, [])
        second_user = second["messages"][0]["content"]
        forced_state, _start, _end = extract_json_after_label(second_user, "project_state_json")
        sequence = forced_state["project"]["sequences"][0]
        clip = sequence["audio_tracks"][3]["clips"][0]
        self.assertEqual(clip["node_id"], "c1")
        self.assertEqual(clip["start"], {"seconds": 2.0})
        self.assertEqual(clip["end"], {"seconds": 6.0})
        self.assertNotIn("duration", clip)
        self.assertEqual(clip["components"][0]["properties"], {"0:opacity": 42})
        self.assertFalse(sequence["video_tracks"][0].get("clips"))

    def test_linked_audio_is_added_to_simulated_state(self) -> None:
        state = PromptRolloutState()
        _first, gt_state = build_self_forced_row(source_row(), state, [])
        state.apply_tool_calls(
            [
                {
                    "tool": "create_clip_from_project_item",
                    "args": {
                        "clipAlias": "clip:v1",
                        "linkedAudioClipAlias": "clip:a1",
                        "linkedInsertMode": "video_audio",
                        "sequenceAlias": "sequence:abc",
                        "projectItemAlias": "project-item:asset1",
                        "trackType": "video",
                        "trackIndex": 0,
                        "linkedAudioTrackIndex": 0,
                        "startTimeSeconds": 2,
                        "durationSeconds": 4,
                    },
                }
            ],
            gt_project_state=gt_state,
            default_sequence_alias="sequence:abc",
        )
        sequence = state.sequence_by_alias["sequence:abc"]
        self.assertEqual(sequence["video_tracks"][0]["clips"][0]["node_id"], "v1")
        self.assertEqual(sequence["audio_tracks"][0]["clips"][0]["node_id"], "a1")
        self.assertEqual(state.clip_alias_to_track_type["clip:a1"], "audio")

    def test_refreshes_empty_track_layout_without_leaking_gt_clips(self) -> None:
        state = PromptRolloutState()
        _first, _gt_state = build_self_forced_row(source_row(), state, [])

        later = source_row()
        user = later["messages"][0]
        gt_state, _start, _end = extract_json_after_label(user["content"], "project_state_json")
        sequence = gt_state["project"]["sequences"][0]
        sequence["video_tracks"].append(
            {
                "index": 1,
                "id": 2,
                "name": "Video 2",
                "media_type": "Video",
                "clips": [{"node_id": "gt-only-clip"}],
            }
        )
        sequence["audio_tracks"].append(
            {"index": 1, "id": 3, "name": "Audio 2", "media_type": "Audio"}
        )
        user["content"] = replace_json_after_label(user["content"], "project_state_json", gt_state)

        forced, _ = build_self_forced_row(later, state, [])
        forced_state, _start, _end = extract_json_after_label(
            forced["messages"][0]["content"], "project_state_json"
        )
        forced_sequence = forced_state["project"]["sequences"][0]
        self.assertEqual(len(forced_sequence["video_tracks"]), 2)
        self.assertEqual(len(forced_sequence["audio_tracks"]), 2)
        self.assertNotIn("clips", forced_sequence["video_tracks"][1])

    def test_compact_v2_runtime_clip_ids_are_local_and_round_trip(self) -> None:
        self.test_compact_v2_rollout_uses_stable_ids_across_row_local_maps(clip_id="b4555789")

    def test_compact_v2_rollout_uses_stable_ids_across_row_local_maps(self, clip_id="000fcccc") -> None:
        first = source_row()
        first["messages"][0]["content"] = (
            first["messages"][0]["content"]
            .replace("sequence:abc", "sequence:000faaaa")
            .replace('"node_id":"abc"', '"node_id":"000faaaa"')
            .replace('"node_id":"asset1"', '"node_id":"000fbbbb"')
        )
        first["messages"][0]["content"] = (
            first["messages"][0]["content"].split("\n\nsource_asset_json:", 1)[0]
            + "\n\nReturn the exact JSON tool calls for this step."
        )
        first["messages"][1]["content"] = (
            '{"gtToolCalls":[{"tool":"create_clip_from_project_item","args":'
            '{"clipAlias":"clip:000fcccc","sequenceAlias":"sequence:000faaaa",'
            '"projectItemAlias":"project-item:000fbbbb","trackType":"video",'
            '"trackIndex":0,"startTimeSeconds":0,"durationSeconds":1}}]}'
        )
        first = encode_record_as_compact_v2(first)

        state = PromptRolloutState()
        forced_first, gt_state = build_self_forced_row(first, state, [])
        first_map = forced_first["metadata"]["localIdMap"]
        compact_calls, error = parse_assistant_tool_calls(first["messages"][1]["content"])
        self.assertIsNone(error)
        stable_calls = decode_compact_v2_value(compact_calls, first_map)
        stable_calls[0]["args"]["clipAlias"] = f"clip:{clip_id}"
        state.apply_tool_calls(
            stable_calls,
            gt_project_state=gt_state,
            default_sequence_alias="sequence:000faaaa",
        )

        second = source_row()
        second["messages"][0]["content"] = (
            "Unrelated ID: 000fdddd\n"
            + second["messages"][0]["content"]
            .replace("sequence:abc", "sequence:000faaaa")
            .replace('"node_id":"abc"', '"node_id":"000faaaa"')
            .replace('"node_id":"asset1"', '"node_id":"000fbbbb"')
        )
        second["messages"][0]["content"] = (
            second["messages"][0]["content"].split("\n\nsource_asset_json:", 1)[0]
            + "\n\nReturn the exact JSON tool calls for this step."
        )
        second = encode_record_as_compact_v2(second)
        self.assertNotEqual(first["metadata"]["localIdMap"], second["metadata"]["localIdMap"])

        forced_second, _ = build_self_forced_row(second, state, [])
        second_map = forced_second["metadata"]["localIdMap"]
        compact_state, _start, _end = extract_json_after_label(
            forced_second["messages"][0]["content"], "project_state_json"
        )
        encoded_clip = compact_state["project"]["sequences"][0]["video_tracks"][0]["clips"][0]
        self.assertRegex(encoded_clip["node_id"], r"^(?:<\|L[0-3][0-9A-F]\|>)+$")
        self.assertEqual(
            decode_compact_v2_value({"args": {"clipAlias": "clip:" + encoded_clip["node_id"]}}, second_map),
            {"args": {"clipAlias": f"clip:{clip_id}"}},
        )
        decoded_state = json.loads(
            decode_local_ids(json.dumps(compact_state, separators=(",", ":")), second_map)
        )
        clip = decoded_state["project"]["sequences"][0]["video_tracks"][0]["clips"][0]
        self.assertEqual(clip["node_id"], clip_id)
        self.assertEqual(clip["project_item"]["node_id"], "000fbbbb")
        self.assertEqual(clip["startTimeSeconds"], 0)
        self.assertEqual(clip["endTimeSeconds"], 1)
        self.assertNotIn("start", clip)
        self.assertEqual(
            state.sequence_by_alias["sequence:000faaaa"]["video_tracks"][0]["clips"][0]["end"],
            {"seconds": 1.0},
        )


if __name__ == "__main__":
    unittest.main()

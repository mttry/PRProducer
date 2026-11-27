#!/usr/bin/env python3
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from demo_qwen_omni_infer_from_payload import (
    DEFAULT_ADAPTER_DIR,
    PAYLOAD_CODEC_AUTO,
    PAYLOAD_CODEC_COMPACT_V1,
    PAYLOAD_CODEC_COMPACT_V2,
    PAYLOAD_CODEC_RAW,
    build_raw_user_text,
    decode_prediction_for_execution,
    encode_record_as_compact_v2,
    extract_json_after_label,
    normalize_raw_state_payload,
    resolve_compact_v2_tokenizer_manifest,
    resolve_payload_codec,
    validate_adapter_token_alignment,
)


class DemoCompactV1InferenceTest(unittest.TestCase):
    def test_decodes_compact_tool_calls_for_legacy_executor(self) -> None:
        compact = {
            "gtToolCalls": [
                {
                    "tool": "set_clip_effect_param",
                    "args": {
                        "value": {
                            "0:Hue": {"value": 0, "controlType": 3},
                            "1:Lightness": 0,
                        }
                    },
                },
                {
                    "tool": "set_clip_motion",
                    "args": {
                        "keyframesByProperty": {
                            "position": {
                                "timeSeconds": [0, 1],
                                "values": [[0.5, 0.5], [0.6, 0.5]],
                                "interpolation": "5",
                            }
                        }
                    },
                },
            ]
        }

        decoded, error = decode_prediction_for_execution(compact, None)

        self.assertIsNone(error)
        properties = decoded["gtToolCalls"][0]["args"]["value"]
        self.assertEqual(
            properties[0],
            {
                "index": 0,
                "display_name": "Hue",
                "value": 0,
                "parameterControlType": 3,
            },
        )
        self.assertEqual(properties[1], {"index": 1, "display_name": "Lightness", "value": 0})
        self.assertEqual(
            decoded["gtToolCalls"][1]["args"]["keyframesByProperty"]["position"],
            [
                {"timeSeconds": 0, "value": [0.5, 0.5], "interpolation": "5"},
                {"timeSeconds": 1, "value": [0.6, 0.5], "interpolation": "5"},
            ],
        )

    def test_reports_malformed_compact_output(self) -> None:
        compact = {
            "gtToolCalls": [
                {
                    "tool": "set_clip_motion",
                    "args": {
                        "keyframesByProperty": {
                            "position": {"timeSeconds": [0, 1], "values": [[0.5, 0.5]]}
                        }
                    },
                }
            ]
        }

        decoded, error = decode_prediction_for_execution(compact, None)

        self.assertIsNone(decoded)
        self.assertIn("compact_v1_decode_error", error)
        self.assertIn("length mismatch", error)

    def test_preserves_json_parse_error(self) -> None:
        decoded, error = decode_prediction_for_execution(None, "invalid json")

        self.assertIsNone(decoded)
        self.assertEqual(error, "invalid json")

    def test_raw_output_is_not_compact_decoded(self) -> None:
        raw = {
            "gtToolCalls": [
                {
                    "tool": "set_clip_effect_param",
                    "args": {
                        "value": [
                            {
                                "index": 0,
                                "display_name": "Hue",
                                "parameterControlType": 3,
                                "value": 0,
                            }
                        ]
                    },
                }
            ]
        }

        decoded, error = decode_prediction_for_execution(raw, None, PAYLOAD_CODEC_RAW)

        self.assertIsNone(error)
        self.assertIs(decoded, raw)

    def test_raw_prompt_keeps_legacy_property_and_keyframe_shape(self) -> None:
        sample = {
            "case_id": "case-1",
            "step_index": 2,
            "sequence_name": "Main",
            "input": {
                "source_asset": {"kind": "video", "name": "source.mp4", "durationSeconds": 8},
                "state_json": {
                    "project": {
                        "name": "Project",
                        "active_sequence_alias": "sequence:seq-1",
                        "root_item": {
                            "name": "Project.prproj",
                            "children": [{"name": "unused.mov", "node_id": "asset-2"}],
                        },
                        "sequences": [],
                    }
                },
                "current_sequence_state_json": {
                    "name": "Main",
                    "project_item": {"node_id": "seq-1"},
                    "video_tracks": [
                        {
                            "index": 0,
                            "clips": [
                                {
                                    "name": "clip",
                                    "start": {"seconds": 1},
                                    "end": {"seconds": 3},
                                    "duration": {"seconds": 2},
                                    "components": [
                                        {
                                            "display_name": "Motion",
                                            "properties": [
                                                {
                                                    "index": 0,
                                                    "display_name": "Position",
                                                    "value": [0.5, 0.5],
                                                    "keyframes": [
                                                        {
                                                            "time": {"seconds": 0},
                                                            "value": [0.5, 0.5],
                                                            "curve": {"interpolation": 5},
                                                        }
                                                    ],
                                                }
                                            ],
                                            "styleRuns": {"font_size": [{"start": 0, "value": 50}]},
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                },
            },
        }
        normalized = normalize_raw_state_payload(sample)

        user_text, truncation = build_raw_user_text(normalized, 100_000)
        state = extract_json_after_label(user_text, "project_state_json")

        self.assertFalse(truncation["truncated"])
        self.assertEqual(state["project"]["root_item"]["children"][0]["name"], "unused.mov")
        clip = state["project"]["sequences"][0]["video_tracks"][0]["clips"][0]
        self.assertEqual(clip["duration"], {"seconds": 2})
        self.assertIsInstance(clip["components"][0]["properties"], list)
        keyframe = clip["components"][0]["properties"][0]["keyframes"][0]
        self.assertEqual(keyframe["timeSeconds"], 0)
        self.assertNotIn("time", keyframe)
        self.assertEqual(keyframe["curve"], {"interpolation": 5})
        self.assertIn("styleRuns", clip["components"][0])

    def test_auto_detects_codec_from_dataset_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset = root / "train.ms_swift.jsonl"
            dataset.touch()
            metadata = root / "version_metadata.json"
            metadata.write_text(json.dumps({"codecVersion": "compact-v1"}), encoding="utf-8")
            training_args = {"dataset": [str(dataset)]}

            codec, source = resolve_payload_codec(PAYLOAD_CODEC_AUTO, training_args)
            self.assertEqual(codec, PAYLOAD_CODEC_COMPACT_V1)
            self.assertEqual(source, str(metadata))

            metadata.write_text(json.dumps({}), encoding="utf-8")
            codec, source = resolve_payload_codec(PAYLOAD_CODEC_AUTO, training_args)
            self.assertEqual(codec, PAYLOAD_CODEC_RAW)
            self.assertEqual(source, str(metadata))

    def test_default_adapter_is_completed_safe11k_checkpoint(self) -> None:
        self.assertEqual(
            DEFAULT_ADAPTER_DIR,
            "/repo/outputs/"
            "0728-safe11k-nonreentrant-1epoch/v2-20260803-202726/checkpoint-42419",
        )

    def test_compact_v2_matches_training_root_and_local_id_migration(self) -> None:
        user_text = (
            "source_asset_json:\n"
            '{"projectItemAlias":"project-item:000faaaa"}'
            "\n\nproject_state_json:\n"
            '{"project":{"active_sequence_alias":"sequence:000fbbbb","root_item":'
            '{"name":"Project","node_id":"000fcccc","is_sequence":false,"children":'
            '[{"name":"Main","node_id":"000fbbbb","is_sequence":true}]},"sequences":[]}}'
            "\n\nReturn the exact JSON tool calls for this step."
        )
        assistant = {
            "gtToolCalls": [
                {
                    "tool": "create_clip_from_project_item",
                    "args": {
                        "clipAlias": "clip:000fdddd",
                        "sequenceAlias": "sequence:000fbbbb",
                    },
                }
            ]
        }
        record = {
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": json.dumps(assistant, separators=(",", ":"))},
            ]
        }

        encoded = encode_record_as_compact_v2(record)

        self.assertEqual(encoded["metadata"]["codec"], PAYLOAD_CODEC_COMPACT_V2)
        self.assertEqual(
            encoded["metadata"]["localIdMap"],
            ["000faaaa", "000fbbbb", "000fcccc", "000fdddd"],
        )
        state = extract_json_after_label(encoded["messages"][1]["content"], "project_state_json")
        self.assertIsInstance(state["project"]["root_item"], list)
        self.assertEqual(state["project"]["active_sequence_alias"], "sequence:<|L01|>")
        encoded_assistant = json.loads(encoded["messages"][2]["content"])
        decoded, error = decode_prediction_for_execution(
            encoded_assistant,
            None,
            PAYLOAD_CODEC_COMPACT_V2,
            encoded["metadata"]["localIdMap"],
        )
        self.assertIsNone(error)
        self.assertEqual(decoded, assistant)

    def test_auto_detects_compact_v2_and_resolves_its_tokenizer_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset = root / "train.ms_swift.jsonl"
            dataset.touch()
            (root / "split_manifest.json").write_text(
                json.dumps({"codecVersion": PAYLOAD_CODEC_COMPACT_V2}),
                encoding="utf-8",
            )
            tokenizer_manifest = root / "compact_v2_tokenizer_manifest.json"
            tokenizer_manifest.write_text(
                json.dumps({"codecVersion": PAYLOAD_CODEC_COMPACT_V2}),
                encoding="utf-8",
            )
            training_args = {"dataset": [str(dataset)]}

            codec, _source = resolve_payload_codec(PAYLOAD_CODEC_AUTO, training_args)
            path, source = resolve_compact_v2_tokenizer_manifest(None, codec, training_args)

            self.assertEqual(codec, PAYLOAD_CODEC_COMPACT_V2)
            self.assertEqual(path, tokenizer_manifest.resolve())
            self.assertEqual(source, str(tokenizer_manifest))

    def test_adapter_trainable_token_rows_must_match_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            adapter = Path(tmp_dir)
            config = {
                "trainable_token_indices": {
                    "thinker.model.embed_tokens": [151665, 151666],
                    "thinker.lm_head": [151665, 151666],
                }
            }
            (adapter / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
            manifest = {
                "addedTokenCount": 2,
                "tokens": [{"tokenId": 151665}, {"tokenId": 151666}],
            }

            path = validate_adapter_token_alignment(str(adapter), manifest)
            self.assertEqual(path, adapter / "adapter_config.json")

            config["trainable_token_indices"]["thinker.lm_head"] = [151665]
            (adapter / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "trainable token rows"):
                validate_adapter_token_alignment(str(adapter), manifest)


if __name__ == "__main__":
    unittest.main()

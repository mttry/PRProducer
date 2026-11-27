from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from export_compact_v3_semantic import (
    INPUT_FIXED_PROMPT,
    INPUT_GUIDANCE_LABEL,
    INPUT_PROFILE,
    TARGET_FIXED_PROMPT,
    TARGET_PROFILE,
    CaseAnnotationCache,
    ExportError,
    partition_completed_cases,
    transform_row,
)


class CompactV3SemanticExportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        work = self.root / "work" / "case-1"
        work.mkdir(parents=True)
        (work / "semantic_status.json").write_text(
            json.dumps({"stage": "stage2_complete"}), encoding="utf-8"
        )
        (work / "sequence_annotations.json").write_text(
            json.dumps(
                {
                    "schema_version": "semantic-case-annotation-v1",
                    "sequences": [
                        {
                            "sequence_alias": "sequence:000f1111",
                            "clips": [
                                {
                                    "clip_id": "clip:000f3333",
                                    "function": "Introduces the main visual.",
                                    "timing": "Appears after the opening and remains through the section.",
                                    "layout": (
                                        "Sits near clip:000f2222 and below clip:000f9999 "
                                        "with internal item 000f9998 in the center."
                                    ),
                                }
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (work / "stage2_linkage_report.json").write_text(
            json.dumps(
                {
                    "linked_av_pairs": [
                        {
                            "video_clip_alias": "clip:000f3333",
                            "audio_clip_alias": "clip:000f4444",
                        }
                    ],
                    "silent_nested_audio": [
                        {"audio_clip_alias": "clip:000f5555"}
                    ],
                }
            ),
            encoding="utf-8",
        )
        self.cache = CaseAnnotationCache(self.root, 2)

    def tearDown(self) -> None:
        self.temp.cleanup()

    @staticmethod
    def row(clip_token: str = "<|L02|>") -> dict:
        return {
            "messages": [
                {"role": "system", "content": "system"},
                {
                    "role": "user",
                    "content": (
                        "source_asset_json:\n{}\n\nproject_state_json:\n{}\n\n"
                        "Return the exact JSON tool calls for this step."
                    ),
                },
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "gtToolCalls": [
                                {
                                    "tool": "set_clip_motion",
                                    "args": {
                                        "clipAlias": f"clip:{clip_token}",
                                        "componentAlias": f"component:clip_{clip_token}:1:AE.ADBE_Motion",
                                    },
                                }
                            ]
                        },
                        separators=(",", ":"),
                    ),
                },
            ],
            "images": [],
            "videos": [],
            "audios": [],
            "metadata": {
                "case_id": "case-1",
                "step_index": 7,
                "codec": "compact-v2-root-local-id",
                "localIdMap": ["000f1111", "000f2222", "000f3333", "000f4444"],
                "truncation": {"target": {"truncated": False}},
            },
        }

    def test_input_guidance_keeps_calls_and_uses_tool_calls_envelope(self) -> None:
        row, audit = transform_row(self.row(), mode="input", annotation_cache=self.cache)
        user = row["messages"][1]["content"]
        target = json.loads(row["messages"][2]["content"])
        self.assertIn(INPUT_GUIDANCE_LABEL, user)
        self.assertIn(INPUT_FIXED_PROMPT, user)
        self.assertNotIn("gtToolCalls", target)
        self.assertEqual(list(target), ["ToolCalls"])
        self.assertEqual(target["ToolCalls"][0]["tool"], "set_clip_motion")
        self.assertNotIn("componentAlias", target["ToolCalls"][0]["args"])
        guidance = json.loads(
            user.split(INPUT_GUIDANCE_LABEL + "\n", 1)[1].split("\n\n", 1)[0]
        )
        self.assertEqual(guidance[0]["clipId"], "clip:<|L02|>")
        self.assertIn("clip:<|L01|>", guidance[0]["layout"])
        self.assertIn("another clip", guidance[0]["layout"])
        self.assertIn("unavailable item", guidance[0]["layout"])
        self.assertNotIn("000f9999", guidance[0]["layout"])
        self.assertNotIn("000f9998", guidance[0]["layout"])
        self.assertEqual(row["metadata"]["datasetProfile"], INPUT_PROFILE)
        self.assertEqual(row["metadata"]["semanticAnnotationCount"], 1)
        self.assertEqual(audit["semantic_count"], 1)
        self.assertIn("clip:<|L01|>", user)

    def test_target_plan_precedes_tool_calls(self) -> None:
        row, _audit = transform_row(self.row(), mode="target", annotation_cache=self.cache)
        user = row["messages"][1]["content"]
        target = json.loads(row["messages"][2]["content"])
        self.assertIn(TARGET_FIXED_PROMPT, user)
        self.assertNotIn(INPUT_GUIDANCE_LABEL, user)
        self.assertEqual(list(target), ["semanticPlan", "ToolCalls"])
        self.assertEqual(target["semanticPlan"][0]["clipId"], "clip:<|L02|>")
        self.assertEqual(len(target["semanticPlan"]), 1)
        self.assertNotIn("componentAlias", target["ToolCalls"][0]["args"])
        self.assertEqual(row["metadata"]["datasetProfile"], TARGET_PROFILE)
        self.assertEqual(row["metadata"]["targetOmittedFields"], ["componentAlias"])

    def test_linked_audio_resolves_to_one_video_annotation(self) -> None:
        row, audit = transform_row(
            self.row("<|L03|>"), mode="input", annotation_cache=self.cache
        )
        self.assertEqual(audit["clip_aliases"], ["clip:000f3333"])
        self.assertEqual(row["metadata"]["semanticAnnotationCount"], 1)

    def test_linked_audio_output_does_not_require_a_separate_annotation(self) -> None:
        row = self.row()
        target = json.loads(row["messages"][2]["content"])
        target["gtToolCalls"][0] = {
            "tool": "create_clip_from_project_item",
            "args": {
                "clipAlias": "clip:<|L02|>",
                "linkedAudioClipAlias": "clip:<|L01|>",
            },
        }
        row["messages"][2]["content"] = json.dumps(target, separators=(",", ":"))

        transformed, audit = transform_row(
            row, mode="input", annotation_cache=self.cache
        )
        self.assertEqual(audit["clip_aliases"], ["clip:000f3333"])
        self.assertEqual(transformed["metadata"]["semanticAnnotationCount"], 1)

    def test_silent_nested_audio_receives_rule_based_semantics(self) -> None:
        row = self.row()
        row["metadata"]["localIdMap"].append("000f5555")
        target = json.loads(row["messages"][2]["content"])
        target["gtToolCalls"][0]["args"]["clipAlias"] = "clip:<|L04|>"
        row["messages"][2]["content"] = json.dumps(target, separators=(",", ":"))

        transformed, audit = transform_row(
            row, mode="input", annotation_cache=self.cache
        )
        self.assertEqual(audit["clip_aliases"], ["clip:000f5555"])
        guidance = json.loads(
            transformed["messages"][1]["content"]
            .split(INPUT_GUIDANCE_LABEL + "\n", 1)[1]
            .split("\n\n", 1)[0]
        )
        self.assertIn("without adding audible content", guidance[0]["function"])

    def test_missing_clip_annotation_is_a_hard_error(self) -> None:
        missing = self.row("<|L01|>")
        with self.assertRaisesRegex(ExportError, "no Stage2 annotation"):
            transform_row(missing, mode="input", annotation_cache=self.cache)

    def test_partition_completed_cases(self) -> None:
        incomplete = self.root / "work" / "case-2"
        incomplete.mkdir(parents=True)
        (incomplete / "semantic_status.json").write_text(
            json.dumps({"stage": "stage2_partial"}), encoding="utf-8"
        )
        completed, skipped = partition_completed_cases(
            self.root, ["case-1", "case-2", "case-3"]
        )
        self.assertEqual(completed, ["case-1"])
        self.assertEqual(skipped, ["case-2", "case-3"])


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prproj_reverse_steps_to_video as reverse_runner


class ReverseArtifactSyncTest(unittest.TestCase):
    def test_copy_artifact_skips_same_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            artifact_path = Path(temp_dir) / "reverse.latest.steps.jsonl"
            artifact_path.write_text('{"step": 1}\n', encoding="utf-8")

            copied = reverse_runner.copy_artifact_if_distinct(artifact_path, artifact_path)

            self.assertFalse(copied)
            self.assertEqual(artifact_path.read_text(encoding="utf-8"), '{"step": 1}\n')

    def test_sync_accepts_uxp_actual_paths_equal_to_requested_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            case_log_dir = Path(temp_dir)
            status_path = case_log_dir / "reverse.latest.status.json"
            step_path = case_log_dir / "reverse.latest.steps.jsonl"
            report_path = case_log_dir / "reverse.latest.report.json"
            status_path.write_text(
                json.dumps({"stage": "running"}) + "\n",
                encoding="utf-8",
            )
            step_path.write_text('{"step": 1}\n', encoding="utf-8")
            report_path.write_text(json.dumps({"success": True}) + "\n", encoding="utf-8")

            with patch.object(
                reverse_runner,
                "latest_uxp_log_path_resolution",
                side_effect=[step_path, report_path],
            ):
                reverse_runner.sync_reverse_case_log_artifacts(
                    case_log_dir=case_log_dir,
                    status_file_path=status_path,
                    step_log_path=step_path,
                    report_log_path=report_path,
                )

            self.assertEqual(step_path.read_text(encoding="utf-8"), '{"step": 1}\n')
            self.assertEqual(json.loads(status_path.read_text(encoding="utf-8"))["stage"], "completed")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

from tool_reward.semantic_reward import normalize_tool_calls as normalize_reward_tool_calls
from self_forcing_dataset_utils import normalize_tool_call_payload


class CompactV3ToolCallsCompatibilityTest(unittest.TestCase):
    def test_accepts_compact_v3_tool_calls(self) -> None:
        payload = {"ToolCalls": [{"tool": "create_clip", "args": {}}]}
        calls, error = normalize_tool_call_payload(payload)
        self.assertIsNone(error)
        self.assertEqual(calls, [{"tool": "create_clip", "args": {}}])

        reward_calls, reward_error = normalize_reward_tool_calls(payload)
        self.assertIsNone(reward_error)
        self.assertEqual(reward_calls, calls)

    def test_keeps_legacy_read_compatibility(self) -> None:
        calls, error = normalize_tool_call_payload(
            {"gtToolCalls": [{"tool": "create_clip", "args": {}}]}
        )
        self.assertIsNone(error)
        self.assertEqual(calls, [{"tool": "create_clip", "args": {}}])


if __name__ == "__main__":
    unittest.main()

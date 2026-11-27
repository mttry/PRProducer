import unittest
from unittest.mock import Mock

from prproducer.creative_server_orchestrator import apply_creative_calls


class CreativeToolCompatTest(unittest.TestCase):
    def state(self, failure):
        state = Mock()
        state.ignored_reasons = []

        def apply(call, **kwargs):
            if call['tool'] == 'unknown':
                state.ignored_reasons.append({'tool': 'unknown', 'reason': failure})
                return False
            return True

        state.apply_call.side_effect = apply
        return state

    def test_unknown_is_skipped_and_later_defined_calls_execute(self):
        calls = [{'tool': name} for name in ('create_clip', 'unknown', 'opacity')]
        state = self.state('unsupported_tool')
        executed, skipped = apply_creative_calls(state, calls, 'sequence:test')
        self.assertEqual(executed, [calls[0], calls[2]])
        self.assertEqual(skipped[0]['call'], calls[1])
        self.assertEqual(skipped[0]['call_index'], 1)
        self.assertEqual(state.apply_call.call_count, 3)

    def test_defined_tool_failure_is_not_silenced(self):
        with self.assertRaisesRegex(ValueError, 'clip_not_found'):
            apply_creative_calls(self.state('clip_not_found'), [{'tool': 'unknown'}], 'sequence:test')

    def test_previous_ignored_reasons_do_not_affect_current_batch(self):
        state = self.state('unsupported_tool')
        state.ignored_reasons.append({'tool': 'old', 'reason': 'clip_not_found'})
        executed, skipped = apply_creative_calls(state, [{'tool': 'unknown'}], 'sequence:test')
        self.assertEqual(executed, [])
        self.assertEqual(len(skipped), 1)


if __name__ == '__main__':
    unittest.main()

import unittest
from weighted_state_reward import weighted_state_reward


class RewardTest(unittest.TestCase):
    def test_zero_effect_is_not_veto(self):
        self.assertEqual(
            weighted_state_reward(
                dict(time=1, layout=1, relation=1, opacity=1, other_effect=0)
            ),
            .875,
        )

    def test_absence_is_renormalized(self):
        self.assertAlmostEqual(
            weighted_state_reward(dict(time=0, layout=1, opacity=1)), .425 / .675
        )
        self.assertAlmostEqual(
            weighted_state_reward(dict(time=0, layout=1, opacity=1, other_effect=None)),
            .425 / .675,
        )

    def test_relation_contributes_to_reward(self):
        self.assertEqual(
            weighted_state_reward(
                dict(time=1, layout=1, relation=0, opacity=1, other_effect=1)
            ),
            .8,
        )

    def test_empty_and_zero(self):
        self.assertEqual(weighted_state_reward({}), 0)
        self.assertEqual(weighted_state_reward(dict(time=0, layout=0)), 0)


if __name__ == '__main__':
    unittest.main()

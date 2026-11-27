"""Arithmetic terminal reward; absent categories do not earn free credit."""

REWARD_WEIGHTS = {
    "time": 0.25,
    "layout": 0.30,
    "relation": 0.20,
    "opacity": 0.125,
    "other_effect": 0.125,
}


def weighted_state_reward(scores):
    applicable = [(weight, float(scores[key])) for key, weight in REWARD_WEIGHTS.items()
                  if scores.get(key) is not None]
    mass = sum(weight for weight, _ in applicable)
    if not mass:
        return 0.0
    return max(0.0, min(1.0, sum(weight * value for weight, value in applicable) / mass))

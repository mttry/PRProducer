"""Shared sequence-level intent for training and single-step inference."""
import json


def sequence_goal_prompt(evidence):
    context = evidence['sequence_context']
    caption = context.get('caption', {})
    annotation = caption.get('annotation', caption)
    goal = {
        'sequence_function': context.get('role'),
        'desired_outcome': annotation.get('overall_description'),
    }
    for key, value in goal.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError('missing_sequence_goal:' + key)
    return (
        'Active sequence goal:\n' + json.dumps(goal, ensure_ascii=False) +
        '\nUse this as the overall intent and desired final appearance of the active sequence, '
        'including its progression over time. The current state describes what already exists; '
        'the per-clip semantic plan specifies the edit to perform in this step.\n\n'
    )

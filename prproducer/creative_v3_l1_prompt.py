"""Opt-in creative Editor prompt matching the exported v3/L1 SFT rows."""
from __future__ import annotations

import copy
import json

from compact_v2_codec import encode_local_ids
from slim_state_for_prompt_l1 import STATE_FORMAT, slim_state_for_prompt_l1
from v3_timebase_transform import convert_state


_DECODER = json.JSONDecoder()


def convert_row(row: dict, *, native_item_kinds: dict[str, str],
                native_source_sizes: dict[str, tuple[float, float]],
                sequence_duration_seconds: float) -> dict:
    """Convert only the model-facing prompt; leave v2 construction untouched."""
    if sequence_duration_seconds <= 0:
        raise ValueError("sequence_duration_seconds must be positive")
    result = copy.deepcopy(row)
    id_map = result["metadata"]["localIdMap"]
    kinds = {encode_local_ids(node, id_map): kind
             for node, kind in native_item_kinds.items() if node in id_map}
    sizes = {encode_local_ids(node, id_map): size
             for node, size in native_source_sizes.items() if node in id_map}
    user = next(message for message in result["messages"] if message["role"] == "user")
    prompt = user["content"]
    marker = "project_state_json:\n"
    if prompt.count(marker) != 1:
        raise ValueError("project_state_json marker is missing or repeated")
    start = prompt.index(marker) + len(marker)
    state, length = _DECODER.raw_decode(prompt[start:])
    converted, _ = convert_state(state, kinds)
    slim = slim_state_for_prompt_l1(
        converted, item_kinds=kinds, source_sizes=sizes,
        sequence_duration_seconds=sequence_duration_seconds,
    )
    prompt = (prompt[:start] + json.dumps(slim, ensure_ascii=False, separators=(",", ":"))
              + prompt[start + length:])
    old = ("In project_state_json below, the project tree includes only already-created "
           "sequences, already-used assets, and their folder ancestry.")
    new = ("In project_state_json below, only the active sequence listed in "
           "active_sequence_alias is shown; empty tracks are omitted and "
           "default-valued properties are not listed.")
    if prompt.count(old) != 1:
        raise ValueError("L1 state description is missing or repeated")
    prompt = prompt.replace(old, new, 1)
    prompt = prompt.replace(
        "Return reasoning in <think>...</think>, followed by JSON.",
        "Return a JSON object containing only ToolCalls.")
    prompt = prompt.replace(
        "After the reasoning, return the exact JSON tool calls for this step.",
        "Return the exact JSON tool calls for this step.")
    prompt = prompt.replace(
        "Use the semantic plan to explain the intended edit and its concrete parameters inside <think>...</think>. "
        "Then return a JSON object containing only ToolCalls.",
        "Use the semantic plan to determine the edit and its concrete parameters. "
        "Return a JSON object containing only ToolCalls.")
    sequence_line = "sequence_name: " + str(result["metadata"]["sequence_name"])
    if prompt.count(sequence_line) != 1:
        raise ValueError("sequence_name line is missing or repeated")
    prompt = prompt.replace(sequence_line, sequence_line + "\nsequence_duration_seconds: "
                            + str(sequence_duration_seconds), 1)
    user["content"] = prompt
    result["metadata"].update(toolContract="v3", timebase="v3-absolute-20261026",
                              state_format=STATE_FORMAT,
                              sequenceDurationSeconds=sequence_duration_seconds,
                              targetEnvelope="ToolCalls-only-v3")
    return result

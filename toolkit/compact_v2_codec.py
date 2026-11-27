#!/usr/bin/env python3
"""Compact-v2 codecs for Premiere project state and opaque local IDs."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any, Iterable


CODEC_VERSION = "compact-v2-root-local-id"
ROOT_CODEC_VERSION = "root-array-v1"
LOCAL_ID_CODEC_VERSION = "local-id-base64-v1"

# These are ordinary tokenizer additions, not special tokens. Keeping all digits
# in one fixed alphabet makes every local ID <= 64 one token and larger IDs two
# or three tokens without dedicating vocabulary rows to case-specific IDs.
LOCAL_ID_DIGIT_TOKENS = tuple(f"<|L{index:02X}|>" for index in range(64))
OPAQUE_ID_RE = re.compile(r"000f[0-9a-fA-F]+")


def omit_component_aliases(tool_calls: Any) -> Any:
    """Return tool calls without renderer-derived component identifiers."""

    result = copy.deepcopy(tool_calls)
    if not isinstance(result, list):
        raise ValueError("tool calls must be an array")
    for call in result:
        if not isinstance(call, dict):
            raise ValueError("tool calls must contain objects")
        args = call.get("args")
        if isinstance(args, dict):
            args.pop("componentAlias", None)
    return result


def encode_local_index(index: int) -> str:
    if index < 0:
        raise ValueError("local ID index must be non-negative")
    digits: list[str] = []
    while True:
        digits.append(LOCAL_ID_DIGIT_TOKENS[index % 64])
        index //= 64
        if index == 0:
            break
    return "".join(reversed(digits))


def decode_local_index(encoded: str) -> int:
    if not encoded:
        raise ValueError("local ID cannot be empty")
    token_re = re.compile(r"<\|L([0-3][0-9A-F])\|>")
    position = 0
    value = 0
    while position < len(encoded):
        match = token_re.match(encoded, position)
        if match is None:
            raise ValueError(f"invalid local ID encoding at character {position}: {encoded!r}")
        digit = int(match.group(1), 16)
        if digit >= 64:
            raise ValueError(f"invalid base-64 digit: {match.group(0)!r}")
        value = value * 64 + digit
        position = match.end()
    return value


def compact_root_item(node: Any) -> Any:
    """Encode a root-item node as [name, node_id, is_sequence, children?]."""
    if node is None:
        return None
    if not isinstance(node, dict):
        raise ValueError(f"root item must be an object, got {type(node).__name__}")
    name = node.get("name")
    node_id = node.get("node_id")
    is_sequence = node.get("is_sequence")
    if not isinstance(name, str):
        raise ValueError("root item name must be a string")
    if node_id is not None and not isinstance(node_id, str):
        raise ValueError("root item node_id must be a string or null")
    if not isinstance(is_sequence, bool):
        raise ValueError("root item is_sequence must be a boolean")
    encoded: list[Any] = [name, node_id, 1 if is_sequence else 0]
    if "children" in node:
        children = node["children"]
        if not isinstance(children, list):
            raise ValueError("root item children must be an array")
        encoded.append([compact_root_item(child) for child in children])
    unknown = set(node) - {"name", "node_id", "is_sequence", "children"}
    if unknown:
        raise ValueError(f"root item contains fields outside compact-v1 contract: {sorted(unknown)}")
    return encoded


def expand_root_item(encoded: Any) -> Any:
    if encoded is None:
        return None
    if not isinstance(encoded, list) or len(encoded) not in (3, 4):
        raise ValueError("compact root item must be a 3- or 4-element array")
    name, node_id, is_sequence = encoded[:3]
    if not isinstance(name, str):
        raise ValueError("compact root name must be a string")
    if node_id is not None and not isinstance(node_id, str):
        raise ValueError("compact root node_id must be a string or null")
    if is_sequence not in (0, 1, False, True):
        raise ValueError("compact root is_sequence must be 0 or 1")
    node: dict[str, Any] = {
        "name": name,
        "node_id": node_id,
        "is_sequence": bool(is_sequence),
    }
    if len(encoded) == 4:
        children = encoded[3]
        if not isinstance(children, list):
            raise ValueError("compact root children must be an array")
        node["children"] = [expand_root_item(child) for child in children]
    return node


def compact_project_root(state: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(state)
    project = result.get("project")
    if not isinstance(project, dict):
        raise ValueError("project_state_json.project must be an object")
    if "root_item" not in project:
        raise ValueError("project_state_json.project.root_item is missing")
    project["root_item"] = compact_root_item(project["root_item"])
    return result


def expand_project_root(state: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(state)
    project = result.get("project")
    if not isinstance(project, dict):
        raise ValueError("project_state_json.project must be an object")
    project["root_item"] = expand_root_item(project.get("root_item"))
    return result


def collect_opaque_ids(texts: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for text in texts:
        for match in OPAQUE_ID_RE.finditer(text):
            value = match.group(0).lower()
            if value not in seen:
                seen.add(value)
                ordered.append(value)
    return ordered


def encode_local_ids(text: str, id_map: list[str]) -> str:
    index_by_id = {value.lower(): index for index, value in enumerate(id_map)}

    def replace(match: re.Match[str]) -> str:
        value = match.group(0).lower()
        try:
            index = index_by_id[value]
        except KeyError as error:
            raise ValueError(f"opaque ID is absent from the row map: {value}") from error
        return encode_local_index(index)

    return OPAQUE_ID_RE.sub(replace, text)


def decode_local_ids(text: str, id_map: list[str]) -> str:
    replacements = [(encode_local_index(index), value) for index, value in enumerate(id_map)]
    # A two-digit base-64 code can contain a one-digit code as a suffix. Longest
    # first preserves the token sequence boundaries established by the map.
    for encoded, value in sorted(replacements, key=lambda item: len(item[0]), reverse=True):
        text = text.replace(encoded, value)
    return text


@dataclass(frozen=True)
class LocalIdRowCodec:
    id_map: list[str]

    @classmethod
    def from_texts(cls, *texts: str) -> "LocalIdRowCodec":
        return cls(collect_opaque_ids(texts))

    def encode(self, text: str) -> str:
        return encode_local_ids(text, self.id_map)

    def decode(self, text: str) -> str:
        return decode_local_ids(text, self.id_map)

#!/usr/bin/env python3
"""Release checker for compact-v3 semantic-guidance datasets."""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import types
from pathlib import Path
from typing import Any

from compact_v2_codec import OPAQUE_ID_RE, decode_local_index
from export_compact_v3_semantic import (
    ANNOTATION_FIELDS,
    INPUT_FIXED_PROMPT,
    INPUT_GUIDANCE_LABEL,
    INPUT_PROFILE,
    OLD_FINAL_INSTRUCTION,
    PLAN_ID_FIELD,
    TARGET_FIXED_PROMPT,
    TARGET_PROFILE,
)


LOCAL_ID_RE = re.compile(r"(?:<\|L[0-3][0-9A-F]\|>)+")


def compact_v2_check_row(row: dict[str, Any]) -> None:
    """Load structural checks without paying the tokenizer/model import cost."""
    module_name = "check_ms_swift_compact_v2"
    module = sys.modules.get(module_name)
    if module is None:
        prior_transformers = sys.modules.get("transformers")
        stub = types.ModuleType("transformers")
        stub.AddedToken = object
        stub.Qwen2_5OmniProcessor = object
        sys.modules["transformers"] = stub
        try:
            module = __import__(module_name)
        finally:
            if prior_transformers is None:
                sys.modules.pop("transformers", None)
            else:
                sys.modules["transformers"] = prior_transformers
    module.check_row(row)


def check_tokenizer(manifest_path: Path, base_model: str | None) -> dict[str, Any]:
    from transformers import AddedToken, Qwen2_5OmniProcessor

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_path = base_model or manifest["baseModel"]
    processor = Qwen2_5OmniProcessor.from_pretrained(model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    added = tokenizer.add_tokens(
        [AddedToken(item["literal"], normalized=False, special=False) for item in manifest["tokens"]],
        special_tokens=False,
    )
    if added != manifest["addedTokenCount"]:
        raise ValueError(f"tokenizer added {added}, expected {manifest['addedTokenCount']}")
    for item in manifest["tokens"]:
        ids = tokenizer.encode(item["literal"], add_special_tokens=False)
        if ids != [item["tokenId"]]:
            raise ValueError(f"domain token is not atomic: {item['literal']!r} -> {ids}")
        if tokenizer.decode(ids, skip_special_tokens=True) != item["literal"]:
            raise ValueError(f"domain token does not survive normal decode: {item['literal']!r}")
    return {"addedTokens": added, "tokenizerLength": len(tokenizer)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--profile", choices=(INPUT_PROFILE, TARGET_PROFILE), required=True)
    parser.add_argument("--tokenizer-manifest", type=Path, required=True)
    parser.add_argument("--base-model")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-errors", type=int, default=100)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--skip-tokenizer-check", action="store_true")
    return parser.parse_args()


def message(row: dict[str, Any], role: str) -> dict[str, Any]:
    matches = [
        item
        for item in row.get("messages", [])
        if isinstance(item, dict) and item.get("role") == role
    ]
    if len(matches) != 1 or not isinstance(matches[0].get("content"), str):
        raise ValueError(f"expected exactly one string {role} message")
    return matches[0]


def validate_plan(plan: Any, id_map_size: int) -> None:
    if not isinstance(plan, list):
        raise ValueError("semantic plan must be an array")
    for index, item in enumerate(plan):
        expected_fields = (PLAN_ID_FIELD, *ANNOTATION_FIELDS)
        if not isinstance(item, dict) or tuple(item) != expected_fields:
            raise ValueError(
                f"semantic plan item {index} must contain exactly {list(expected_fields)}"
            )
        for field in expected_fields:
            value = item[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"semantic plan item {index}.{field} is empty")
            if OPAQUE_ID_RE.search(value):
                raise ValueError(f"semantic plan item {index}.{field} contains a raw opaque ID")
            for match in LOCAL_ID_RE.finditer(value):
                local_index = decode_local_index(match.group(0))
                if local_index >= id_map_size:
                    raise ValueError(
                        f"semantic plan item {index}.{field} local ID {local_index} exceeds map"
                    )
        if not item[PLAN_ID_FIELD].startswith("clip:"):
            raise ValueError(f"semantic plan item {index}.{PLAN_ID_FIELD} is not a clip ID")


def extract_input_plan(user_text: str) -> list[dict[str, str]]:
    marker = INPUT_GUIDANCE_LABEL + "\n"
    if user_text.count(marker) != 1:
        raise ValueError("input profile must contain exactly one semantic_guidance_json block")
    start = user_text.index(marker) + len(marker)
    plan, _ = json.JSONDecoder().raw_decode(user_text[start:])
    return plan


def compatibility_row(
    row: dict[str, Any], calls: list[dict[str, Any]], profile: str
) -> dict[str, Any]:
    compat = copy.deepcopy(row)
    assistant = message(compat, "assistant")
    assistant["content"] = json.dumps(
        {"gtToolCalls": calls}, ensure_ascii=False, separators=(",", ":")
    )
    user = message(compat, "user")
    if profile == INPUT_PROFILE:
        marker = "\n\n" + INPUT_GUIDANCE_LABEL
        marker_index = user["content"].rfind(marker)
        if marker_index < 0:
            raise ValueError("cannot adapt input-guidance prompt for compact-v2 checks")
        user["content"] = user["content"][:marker_index] + "\n\n" + OLD_FINAL_INSTRUCTION
    else:
        if user["content"].count(TARGET_FIXED_PROMPT) != 1:
            raise ValueError("cannot adapt target-plan prompt for compact-v2 checks")
        user["content"] = user["content"].replace(TARGET_FIXED_PROMPT, OLD_FINAL_INSTRUCTION)
    return compat


def check_v3_row(row: dict[str, Any], profile: str) -> None:
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    if metadata.get("datasetProfile") != profile:
        raise ValueError(
            f"datasetProfile={metadata.get('datasetProfile')!r}, expected {profile!r}"
        )
    if metadata.get("targetEnvelope") != "ToolCalls-v1":
        raise ValueError("targetEnvelope must be ToolCalls-v1")
    id_map = metadata.get("localIdMap")
    if not isinstance(id_map, list):
        raise ValueError("localIdMap must be an array")

    assistant = message(row, "assistant")
    target = json.loads(assistant["content"])
    if not isinstance(target, dict):
        raise ValueError("assistant target must be an object")
    if "gtToolCalls" in target:
        raise ValueError("legacy gtToolCalls is forbidden in compact-v3")
    calls = target.get("ToolCalls")
    if not isinstance(calls, list) or any(not isinstance(call, dict) for call in calls):
        raise ValueError("ToolCalls must be an array of objects")

    user_text = message(row, "user")["content"]
    if profile == INPUT_PROFILE:
        if "semanticPlan" in target:
            raise ValueError("input profile target must not contain semanticPlan")
        plan = extract_input_plan(user_text)
        if INPUT_FIXED_PROMPT not in user_text:
            raise ValueError("input profile fixed guidance prompt is missing")
    else:
        if INPUT_GUIDANCE_LABEL in user_text:
            raise ValueError("target profile user input must not contain semantic guidance")
        if TARGET_FIXED_PROMPT not in user_text:
            raise ValueError("target profile fixed semantic-plan prompt is missing")
        if list(target) != ["semanticPlan", "ToolCalls"]:
            raise ValueError("target profile keys must be ordered semanticPlan, ToolCalls")
        plan = target.get("semanticPlan")
    validate_plan(plan, len(id_map))
    if int(metadata.get("semanticAnnotationCount", -1)) != len(plan):
        raise ValueError("semanticAnnotationCount does not match the semantic plan")

    # Reuse every inherited compact-v2 structural/media check after adapting
    # only the versioned target envelope in memory.
    compact_v2_check_row(compatibility_row(row, calls, profile))


def main() -> int:
    args = parse_args()
    dataset = args.dataset.expanduser().resolve()
    errors: list[dict[str, Any]] = []
    rows = 0
    cases: set[str] = set()
    with dataset.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            if args.max_rows is not None and rows >= args.max_rows:
                break
            rows += 1
            try:
                row = json.loads(line)
                check_v3_row(row, args.profile)
                cases.add(str((row.get("metadata") or {}).get("case_id")))
            except Exception as error:  # noqa: BLE001
                if len(errors) < args.max_errors:
                    errors.append(
                        {
                            "line": line_number,
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )

    tokenizer = None
    if not args.skip_tokenizer_check:
        try:
            tokenizer = check_tokenizer(args.tokenizer_manifest, args.base_model)
        except Exception as error:  # noqa: BLE001
            errors.append({"line": None, "error": f"tokenizer: {type(error).__name__}: {error}"})
    result = {
        "ok": not errors,
        "profile": args.profile,
        "codecVersion": "compact-v2-root-local-id",
        "targetEnvelope": "ToolCalls-v1",
        "totalHardFailures": len(errors),
        "cases": len(cases),
        "files": [{"path": str(dataset), "rows": rows}],
        "tokenizer": tokenizer,
        "errors": errors,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

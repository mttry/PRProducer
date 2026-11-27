#!/usr/bin/env python3
"""Validate compact-v2 structure, local IDs, media settings, and tokenizer."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterator

from transformers import AddedToken, Qwen2_5OmniProcessor

from compact_v2_codec import (
    CODEC_VERSION,
    LOCAL_ID_CODEC_VERSION,
    ROOT_CODEC_VERSION,
    OPAQUE_ID_RE,
    decode_local_index,
    expand_project_root,
)
from check_ms_swift_training_data import (
    FORBIDDEN_TEXT_PATTERNS,
    SOURCE_ASSET_ALLOWED_KEYS,
    STATE_FORBIDDEN_KEYS,
    TARGET_FORBIDDEN_KEYS,
    TRUNCATION_MARKER,
    active_sequence_issues,
    compact_codec_issues,
    compact_root_item_issues,
    count_forbidden_keys,
    effect_semantic_issues,
    extract_json_after_label,
    is_truncated,
    project_item_extra_key_paths,
    source_asset_duration_issues,
    text_conditioning_issues,
)
from migrate_ms_swift_compact_v2 import MEDIA_COLUMNS, STATE_END, STATE_START


LOCAL_SEQUENCE_RE = re.compile(r"(?:<\|L[0-3][0-9A-F]\|>)+")
FORBIDDEN_NORMALIZED_KEYS = {
    "bakedcurve",
    "bakedcurves",
    "previewframesizewidth",
    "previewframesizeheight",
    "sequenceid",
    "inseconds",
    "outseconds",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--tokenizer-manifest", required=True, type=Path)
    parser.add_argument("--base-model")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-errors", type=int, default=100)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def normalized_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", key.lower())


def forbidden_paths(value: Any, prefix: str = "$") -> list[str]:
    issues: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}"
            if normalized_key(str(key)) in FORBIDDEN_NORMALIZED_KEYS:
                issues.append(path)
            issues.extend(forbidden_paths(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            issues.extend(forbidden_paths(child, f"{prefix}[{index}]"))
    return issues


def message(row: dict[str, Any], role: str) -> str:
    matches = [item for item in row.get("messages", []) if item.get("role") == role]
    if len(matches) != 1 or not isinstance(matches[0].get("content"), str):
        raise ValueError(f"expected one string {role} message")
    return matches[0]["content"]


def state_text(user: str) -> str:
    start = user.index(STATE_START) + len(STATE_START)
    end = user.index(STATE_END, start)
    return user[start:end]


def check_row(row: dict[str, Any]) -> None:
    for column in MEDIA_COLUMNS:
        value = row.get(column)
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ValueError(f"{column} must be an array of strings")

    metadata = row.get("metadata") or {}
    if metadata.get("codec") != CODEC_VERSION:
        raise ValueError(f"codec={metadata.get('codec')!r}")
    if metadata.get("rootCodec") != ROOT_CODEC_VERSION:
        raise ValueError(f"rootCodec={metadata.get('rootCodec')!r}")
    if metadata.get("localIdCodec") != LOCAL_ID_CODEC_VERSION:
        raise ValueError(f"localIdCodec={metadata.get('localIdCodec')!r}")
    id_map = metadata.get("localIdMap")
    if not isinstance(id_map, list) or any(not isinstance(value, str) for value in id_map):
        raise ValueError("localIdMap must be a string array")
    if len(set(id_map)) != len(id_map):
        raise ValueError("localIdMap contains duplicate IDs")
    if any(OPAQUE_ID_RE.fullmatch(value) is None for value in id_map):
        raise ValueError("localIdMap contains a non-opaque ID")

    user = message(row, "user")
    target_text = message(row, "assistant")
    stale_patterns = sorted(
        pattern for pattern in FORBIDDEN_TEXT_PATTERNS if pattern in user or pattern in target_text
    )
    if stale_patterns:
        raise ValueError(f"forbidden text patterns remain: {stale_patterns}")
    if TRUNCATION_MARKER in user or TRUNCATION_MARKER in target_text:
        raise ValueError("literal truncation marker remains")
    if OPAQUE_ID_RE.search(user) or OPAQUE_ID_RE.search(target_text):
        raise ValueError("raw opaque ID remains in model-facing text")
    for match in LOCAL_SEQUENCE_RE.finditer(user + "\n" + target_text):
        index = decode_local_index(match.group(0))
        if index >= len(id_map):
            raise ValueError(f"local ID index {index} is outside map size {len(id_map)}")

    state = json.loads(state_text(user))
    expanded = expand_project_root(state)
    project = expanded.get("project")
    if not isinstance(project, dict) or not isinstance(project.get("root_item"), dict):
        raise ValueError("expanded root_item is not an object")
    target = json.loads(target_text)
    if is_truncated(metadata, "promptState") or is_truncated(metadata, "target"):
        raise ValueError("prompt or target is truncated")
    state_forbidden, state_forbidden_paths = count_forbidden_keys(expanded, STATE_FORBIDDEN_KEYS)
    if state_forbidden:
        raise ValueError(f"state forbidden fields remain: {state_forbidden_paths[:20]}")
    target_forbidden, target_forbidden_paths = count_forbidden_keys(target, TARGET_FORBIDDEN_KEYS)
    if target_forbidden:
        raise ValueError(f"target forbidden fields remain: {target_forbidden_paths[:20]}")
    state_codec_issues = compact_codec_issues(expanded, prompt_state=True)
    if state_codec_issues:
        raise ValueError(f"state compact codec contract failed: {state_codec_issues[:10]}")
    target_codec_issues = compact_codec_issues(target, prompt_state=False)
    if target_codec_issues:
        raise ValueError(f"target compact codec contract failed: {target_codec_issues[:10]}")
    item_issues = project_item_extra_key_paths(expanded)
    if item_issues:
        raise ValueError(f"project_item contract failed: {item_issues[:10]}")
    root_issues = compact_root_item_issues(expanded)
    if root_issues:
        raise ValueError(f"compact root-item contract failed: {root_issues[:10]}")
    sequence_issues = active_sequence_issues(expanded)
    if sequence_issues:
        raise ValueError(f"active-sequence contract failed: {sequence_issues[:10]}")
    semantic_issues = effect_semantic_issues(target)
    if semantic_issues:
        raise ValueError(f"effect semantic contract failed: {semantic_issues[:10]}")
    source_asset = extract_json_after_label(user, "source_asset_json")
    if isinstance(source_asset, dict):
        extra_source_keys = sorted(set(source_asset) - SOURCE_ASSET_ALLOWED_KEYS)
        if extra_source_keys:
            raise ValueError(f"source_asset contains extra keys: {extra_source_keys}")
    duration_issues = source_asset_duration_issues(source_asset)
    if duration_issues:
        raise ValueError(f"source intrinsic-duration contract failed: {duration_issues[:10]}")
    text_issues = text_conditioning_issues(source_asset, target)
    if text_issues:
        raise ValueError(f"text conditioning contract failed: {text_issues[:10]}")
    forbidden = forbidden_paths(state) + forbidden_paths(target)
    if forbidden:
        raise ValueError("forbidden fields remain: " + ", ".join(forbidden[:20]))

    kwargs = row.get("chat_template_kwargs") or {}
    if float(kwargs.get("fps", -1)) != 1.0:
        raise ValueError(f"fps must be 1.0, got {kwargs.get('fps')!r}")
    if int(kwargs.get("nframes", -1)) != 64:
        raise ValueError(f"nframes must be 64, got {kwargs.get('nframes')!r}")
    if int(kwargs.get("min_pixels", -1)) != 37632:
        raise ValueError(f"min_pixels must be 37632, got {kwargs.get('min_pixels')!r}")
    if int(kwargs.get("max_pixels", -1)) != 99568:
        raise ValueError(f"max_pixels must be 99568, got {kwargs.get('max_pixels')!r}")


def missing_media_schema_seeds(path: Path, max_rows: int = 16) -> list[str]:
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= max_rows:
                break
            row = json.loads(line)
            for column in MEDIA_COLUMNS:
                value = row.get(column)
                if isinstance(value, list) and any(isinstance(item, str) for item in value):
                    seen.add(column)
    return sorted(set(MEDIA_COLUMNS) - seen)


def check_tokenizer(manifest_path: Path, base_model: str | None) -> dict[str, Any]:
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


def iter_jsonl_range(path: Path, start: int, end: int) -> Iterator[tuple[int, str]]:
    """Yield complete lines whose starting byte belongs to [start, end)."""
    with path.open("rb") as handle:
        if start:
            handle.seek(start - 1)
            if handle.read(1) != b"\n":
                handle.readline()
        while True:
            offset = handle.tell()
            if offset >= end:
                break
            raw_line = handle.readline()
            if not raw_line:
                break
            yield offset, raw_line.decode("utf-8")


def check_range(path: Path, start: int, end: int, max_errors: int) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    cases: set[str] = set()
    errors: list[dict[str, Any]] = []
    for offset, line in iter_jsonl_range(path, start, end):
        if not line.strip():
            continue
        counts["rows"] += 1
        try:
            row = json.loads(line)
            check_row(row)
            cases.add(str((row.get("metadata") or {}).get("case_id")))
        except Exception as error:  # noqa: BLE001
            counts["hardFailures"] += 1
            if len(errors) < max_errors:
                errors.append({"byteOffset": offset, "error": str(error)})
    return {"counts": dict(counts), "cases": sorted(cases), "errors": errors}


def check_parallel(
    dataset: Path,
    workers: int,
    max_errors: int,
) -> tuple[Counter[str], set[str], list[dict[str, Any]]]:
    size = dataset.stat().st_size
    workers = max(1, min(workers, size or 1))
    ranges = [
        (size * index // workers, size * (index + 1) // workers)
        for index in range(workers)
    ]
    counts: Counter[str] = Counter()
    cases: set[str] = set()
    errors: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(check_range, dataset, start, end, max_errors)
            for start, end in ranges
        ]
        for completed, future in enumerate(as_completed(futures), 1):
            result = future.result()
            counts.update(result["counts"])
            cases.update(result["cases"])
            errors.extend(result["errors"])
            errors = sorted(errors, key=lambda item: item["byteOffset"])[:max_errors]
            print(
                json.dumps(
                    {
                        "event": "compact_v2_parallel_check_progress",
                        "completedWorkers": completed,
                        "workers": workers,
                        **counts,
                    }
                ),
                flush=True,
            )
    return counts, cases, errors


def main() -> int:
    args = parse_args()
    errors: list[dict[str, Any]] = []
    counts = Counter()
    cases: set[str] = set()
    dataset = args.dataset.expanduser().resolve()
    if args.workers > 1 and args.max_rows is not None:
        raise ValueError("--max-rows is only supported with --workers 1")
    if args.workers > 1:
        counts, cases, errors = check_parallel(dataset, args.workers, args.max_errors)
    else:
        with dataset.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                if args.max_rows is not None and counts["rows"] >= args.max_rows:
                    break
                counts["rows"] += 1
                try:
                    row = json.loads(line)
                    check_row(row)
                    cases.add(str((row.get("metadata") or {}).get("case_id")))
                except Exception as error:  # noqa: BLE001
                    counts["hardFailures"] += 1
                    if len(errors) < args.max_errors:
                        errors.append({"line": line_number, "error": str(error)})
                if counts["rows"] % 10000 == 0:
                    print(json.dumps({"event": "compact_v2_check_progress", **counts}), flush=True)
    missing_seeds = missing_media_schema_seeds(dataset)
    if missing_seeds:
        counts["hardFailures"] += 1
        errors.insert(
            0,
            {
                "scope": "datasetSchema",
                "error": f"first rows do not seed string values for {missing_seeds}",
            },
        )
        errors = errors[: args.max_errors]
    tokenizer_result = None
    try:
        tokenizer_result = check_tokenizer(args.tokenizer_manifest.expanduser().resolve(), args.base_model)
    except Exception as error:  # noqa: BLE001
        counts["hardFailures"] += 1
        errors.append({"scope": "tokenizer", "error": str(error)})
    summary = {
        "ok": counts["hardFailures"] == 0,
        "codecVersion": CODEC_VERSION,
        "totalHardFailures": counts["hardFailures"],
        "cases": len(cases),
        "files": [{"path": str(dataset), "rows": counts["rows"]}],
        "tokenizer": tokenizer_result,
        "errors": errors,
    }
    output = args.output or args.dataset.parent / "check_ms_swift_training_data.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

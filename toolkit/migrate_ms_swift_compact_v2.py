#!/usr/bin/env python3
"""Migrate compact-v1 JSONL to compact-v2 root/local-ID training data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from compact_v2_codec import (
    CODEC_VERSION,
    LOCAL_ID_CODEC_VERSION,
    ROOT_CODEC_VERSION,
    LocalIdRowCodec,
    compact_project_root,
    expand_project_root,
    omit_component_aliases,
)


STATE_START = "\nproject_state_json:\n"
STATE_END = "\n\nReturn the exact JSON tool calls for this step."
DATASET_VARIANT = "compact-v2-root-local-id-domain-token"
MEDIA_COLUMNS = ("images", "videos", "audios")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--tokenizer-manifest", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--keep-parts", action="store_true")
    return parser.parse_args()


def get_message(row: dict[str, Any], role: str) -> dict[str, Any]:
    messages = row.get("messages")
    if not isinstance(messages, list):
        raise ValueError("messages must be an array")
    matches = [message for message in messages if isinstance(message, dict) and message.get("role") == role]
    if len(matches) != 1 or not isinstance(matches[0].get("content"), str):
        raise ValueError(f"expected exactly one string {role} message")
    return matches[0]


def split_state(user_text: str) -> tuple[str, str, str]:
    start = user_text.find(STATE_START)
    if start < 0:
        raise ValueError("user content is missing project_state_json marker")
    state_start = start + len(STATE_START)
    end = user_text.find(STATE_END, state_start)
    if end < 0:
        raise ValueError("user content is missing project_state_json terminator")
    return user_text[:state_start], user_text[state_start:end], user_text[end:]


def normalize_media_columns(row: dict[str, Any]) -> None:
    for column in MEDIA_COLUMNS:
        value = row.get(column)
        if value is None:
            row[column] = []
        elif not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ValueError(f"{column} must be an array of strings")


def transform_row(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    normalize_media_columns(row)
    user = get_message(row, "user")
    assistant = get_message(row, "assistant")
    prefix, old_state_text, suffix = split_state(user["content"])
    old_state = json.loads(old_state_text)
    compact_state = compact_project_root(old_state)
    if expand_project_root(compact_state) != old_state:
        raise ValueError("compact root round trip changed project state")
    compact_state_text = json.dumps(compact_state, ensure_ascii=False, separators=(",", ":"))
    pre_local_user = prefix + compact_state_text + suffix
    old_target = assistant["content"]
    target_payload = json.loads(old_target)
    if not isinstance(target_payload, dict):
        raise ValueError("assistant target must be an object")
    calls_key = "ToolCalls" if "ToolCalls" in target_payload else "gtToolCalls"
    if calls_key not in target_payload:
        raise ValueError("assistant target is missing ToolCalls/gtToolCalls")
    target_payload[calls_key] = omit_component_aliases(target_payload[calls_key])
    compact_target = json.dumps(target_payload, ensure_ascii=False, separators=(",", ":"))

    local_codec = LocalIdRowCodec.from_texts(pre_local_user, compact_target)
    new_user = local_codec.encode(pre_local_user)
    new_target = local_codec.encode(compact_target)
    if local_codec.decode(new_user) != pre_local_user:
        raise ValueError("local ID user-content round trip failed")
    if local_codec.decode(new_target) != compact_target:
        raise ValueError("local ID target round trip failed")
    user["content"] = new_user
    assistant["content"] = new_target

    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        row["metadata"] = metadata
    metadata.update(
        {
            "codec": CODEC_VERSION,
            "rootCodec": ROOT_CODEC_VERSION,
            "localIdCodec": LOCAL_ID_CODEC_VERSION,
            "localIdMap": local_codec.id_map,
            "targetOmittedFields": ["componentAlias"],
        }
    )
    _, final_state_text, _ = split_state(new_user)
    truncation = metadata.setdefault("truncation", {})
    truncation["promptState"] = {
        "truncated": False,
        "originalChars": len(final_state_text),
        "finalChars": len(final_state_text),
        "maxChars": 1_000_000,
    }
    truncation["target"] = {
        "truncated": False,
        "originalChars": len(new_target),
        "finalChars": len(new_target),
        "maxChars": 1_000_000,
    }
    row["chat_template_kwargs"] = {
        **(row.get("chat_template_kwargs") or {}),
        "fps": 1.0,
        "nframes": 64,
    }
    return row, {
        "oldUserChars": len(pre_local_user),
        "newUserChars": len(new_user),
        "oldTargetChars": len(old_target),
        "newTargetChars": len(new_target),
        "localIds": len(local_codec.id_map),
    }


def worker_segment(
    index: int,
    input_path: str,
    output_path: str,
    start: int,
    end: int,
    max_rows: int | None,
) -> dict[str, Any]:
    stats = {
        "rows": 0,
        "oldUserChars": 0,
        "newUserChars": 0,
        "oldTargetChars": 0,
        "newTargetChars": 0,
        "localIds": 0,
    }
    cases: set[str] = set()
    started = time.perf_counter()
    with Path(input_path).open("rb") as source, Path(output_path).open("w", encoding="utf-8") as output:
        if start:
            source.seek(start - 1)
            if source.read(1) != b"\n":
                source.readline()
        line_number = 0
        while True:
            position = source.tell()
            if position >= end:
                break
            line = source.readline()
            if not line:
                break
            line_number += 1
            if not line.strip():
                continue
            if max_rows is not None and stats["rows"] >= max_rows:
                break
            try:
                row, row_stats = transform_row(json.loads(line))
            except Exception as error:  # noqa: BLE001
                raise RuntimeError(f"segment={index} byte={position} line={line_number}: {error}") from error
            output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            stats["rows"] += 1
            for key, value in row_stats.items():
                stats[key] += value
            metadata = row.get("metadata") or {}
            if metadata.get("case_id") is not None:
                cases.add(str(metadata["case_id"]))
            if stats["rows"] % 10000 == 0:
                print(
                    json.dumps({"event": "compact_v2_progress", "part": index, "rows": stats["rows"]}),
                    flush=True,
                )
    return {
        "part": index,
        "path": output_path,
        "cases": sorted(cases),
        "seconds": round(time.perf_counter() - started, 3),
        **stats,
    }


def select_schema_seed_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    missing = set(MEDIA_COLUMNS)
    selected: list[dict[str, Any]] = []
    for result in sorted(results, key=lambda item: item["part"]):
        path = Path(result["path"])
        with path.open("rb") as handle:
            while missing:
                offset = handle.tell()
                raw_line = handle.readline()
                if not raw_line:
                    break
                row = json.loads(raw_line)
                covered = {
                    column
                    for column in MEDIA_COLUMNS
                    if isinstance(row.get(column), list) and row[column]
                }
                if not covered.intersection(missing):
                    continue
                metadata = row.get("metadata") or {}
                selected.append(
                    {
                        "path": str(path),
                        "offset": offset,
                        "rawLine": raw_line,
                        "mediaColumns": sorted(covered),
                        "caseId": str(metadata.get("case_id")),
                        "stepIndex": metadata.get("step_index"),
                    }
                )
                missing.difference_update(covered)
        if not missing:
            break
    if missing:
        raise ValueError(f"cannot seed HuggingFace JSON schema; no non-empty values for {sorted(missing)}")
    return selected


def build_artifacts(
    output_dir: Path,
    output: Path,
    source_manifest_path: Path | None,
    tokenizer_manifest_path: Path,
    results: list[dict[str, Any]],
    schema_seed_rows: list[dict[str, Any]],
) -> None:
    rows = sum(item["rows"] for item in results)
    cases = sorted({case for item in results for case in item["cases"]})
    output_sha = sha256_file(output)
    output_bytes = output.stat().st_size
    tokenizer_target = output_dir / "compact_v2_tokenizer_manifest.json"
    shutil.copy2(tokenizer_manifest_path, tokenizer_target)
    tokenizer_sha = sha256_file(tokenizer_target)

    source_manifest: dict[str, Any] = {}
    if source_manifest_path and source_manifest_path.is_file():
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    manifest = {
        **source_manifest,
        "contract": source_manifest.get("contract", "training-data-export-contract-0710"),
        "datasetVariant": DATASET_VARIANT,
        "codecVersion": CODEC_VERSION,
        "rootCodecVersion": ROOT_CODEC_VERSION,
        "localIdCodecVersion": LOCAL_ID_CODEC_VERSION,
        "trainCaseCount": len(cases),
        "trainCaseIds": cases,
        "trainExport": {
            "path": str(output),
            "recordCount": rows,
            "bytes": output_bytes,
            "sha256": output_sha,
        },
        "tokenizerManifest": {
            "path": str(tokenizer_target),
            "sha256": tokenizer_sha,
        },
    }
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    version = {
        "contract": manifest["contract"],
        "datasetVariant": DATASET_VARIANT,
        "codecVersion": CODEC_VERSION,
        "rootCodecVersion": ROOT_CODEC_VERSION,
        "localIdCodecVersion": LOCAL_ID_CODEC_VERSION,
        "rows": rows,
        "cases": len(cases),
        "bytes": output_bytes,
        "sha256": output_sha,
        "tokenizerManifestSha256": tokenizer_sha,
    }
    (output_dir / "version_metadata.json").write_text(
        json.dumps(version, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    migration = {
        "codecVersion": CODEC_VERSION,
        "rows": rows,
        "cases": len(cases),
        "oldUserChars": sum(item["oldUserChars"] for item in results),
        "newUserChars": sum(item["newUserChars"] for item in results),
        "oldTargetChars": sum(item["oldTargetChars"] for item in results),
        "newTargetChars": sum(item["newTargetChars"] for item in results),
        "localIds": sum(item["localIds"] for item in results),
        "schemaSeedRows": [
            {
                key: value
                for key, value in item.items()
                if key in {"mediaColumns", "caseId", "stepIndex"}
            }
            for item in schema_seed_rows
        ],
        "parts": [{key: value for key, value in item.items() if key not in {"cases", "path"}} for item in results],
    }
    migration["userCharReduction"] = 1 - migration["newUserChars"] / max(1, migration["oldUserChars"])
    migration["targetCharReduction"] = 1 - migration["newTargetChars"] / max(1, migration["oldTargetChars"])
    (output_dir / "compact_v2_migration_summary.json").write_text(
        json.dumps(migration, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = output_dir / ".compact_v2_parts"
    parts_dir.mkdir()
    workers = 1 if args.max_rows is not None else max(1, min(args.workers, os.cpu_count() or 1))
    file_size = input_path.stat().st_size
    boundaries = [file_size * index // workers for index in range(workers + 1)]
    jobs = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for index in range(workers):
            part_path = parts_dir / f"part-{index:04d}.jsonl"
            jobs.append(
                executor.submit(
                    worker_segment,
                    index,
                    str(input_path),
                    str(part_path),
                    boundaries[index],
                    boundaries[index + 1],
                    args.max_rows,
                )
            )
        results = []
        for future in as_completed(jobs):
            result = future.result()
            results.append(result)
            print(json.dumps({"event": "compact_v2_part_done", **result, "cases": len(result["cases"])}), flush=True)
    results.sort(key=lambda item: item["part"])
    schema_seed_rows = select_schema_seed_rows(results)
    skipped_offsets = {
        (item["path"], item["offset"])
        for item in schema_seed_rows
    }
    output = output_dir / "train.ms_swift.jsonl"
    temporary = output.with_suffix(".jsonl.tmp")
    with temporary.open("wb") as target:
        for item in schema_seed_rows:
            target.write(item["rawLine"])
        for result in results:
            with Path(result["path"]).open("rb") as source:
                while True:
                    offset = source.tell()
                    raw_line = source.readline()
                    if not raw_line:
                        break
                    if (result["path"], offset) not in skipped_offsets:
                        target.write(raw_line)
    temporary.replace(output)
    source_manifest = args.source_manifest
    if source_manifest is None:
        candidate = input_path.parent / "split_manifest.json"
        source_manifest = candidate if candidate.is_file() else None
    build_artifacts(
        output_dir,
        output,
        source_manifest.expanduser().resolve() if source_manifest else None,
        args.tokenizer_manifest.expanduser().resolve(),
        results,
        schema_seed_rows,
    )
    if not args.keep_parts:
        shutil.rmtree(parts_dir)
    print(json.dumps({"event": "compact_v2_migration_done", "output": str(output)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

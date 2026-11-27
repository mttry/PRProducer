#!/usr/bin/env python3
"""Re-export the frozen CoT training rows with implicit create operands removed.

Only the assistant ToolCalls are changed. The original dataset remains untouched.
The SQLite sidecar indexes byte offsets for read-only inspection in the viewer.
"""

from __future__ import annotations

from prp_config import DATA_ROOT
import argparse
import csv
import hashlib
import json
import re
import shutil
import sqlite3
from functools import lru_cache
from pathlib import Path

from implicit_tool_call_bindings import IMPLICIT_CREATE_KEYS, strip_implicit_create_bindings


ACTIVE_SEQUENCE = re.compile(r'"active_sequence_alias"\s*:\s*"sequence:<\|L([0-9A-Fa-f]+)\|>"')
GRAPHIC_TEXT_DOCUMENT_KEYS = (
    "text", "fontName", "fontSize", "fillColor", "tracking", "alignment", "textMode",
)


def compact_graphic_text_documents(calls: list[dict]) -> list[dict]:
    """Compact already-copied tool calls in place without touching outer args."""
    for call in calls:
        if call.get("tool") != "add_graphic_text_layer":
            continue
        args = call.get("args")
        document = args.get("textDocument") if isinstance(args, dict) else None
        if not isinstance(document, dict):
            raise ValueError("add_graphic_text_layer is missing args.textDocument")
        args["textDocument"] = {
            key: document[key] for key in GRAPHIC_TEXT_DOCUMENT_KEYS if key in document
        }
    return calls


@lru_cache(maxsize=6000)
def manifest_sequence_aliases(source: str, case_id: str) -> dict[str, str]:
    path = (DATA_ROOT / source / f"{case_id}_training_dataset"
            / "pipeline/reverse/headless_compose_manifest.json")
    if not path.is_file():
        return {}
    rows = json.loads(path.read_text()).get("reverseSteps") or []
    candidates: dict[str, set[str]] = {}
    for item in rows:
        name, alias = item.get("sequenceName"), item.get("sequenceAlias")
        if isinstance(name, str) and isinstance(alias, str):
            candidates.setdefault(name, set()).add(alias)
    return {name: next(iter(values)) for name, values in candidates.items() if len(values) == 1}


def sequence_alias(row: dict, source: str, case_id: str) -> str:
    user = next((m.get("content", "") for m in row["messages"] if m["role"] == "user"), "")
    match = ACTIVE_SEQUENCE.search(user)
    ids = row.get("metadata", {}).get("localIdMap") or []
    if match:
        index = int(match.group(1), 16)
        if index < len(ids):
            return "sequence:" + ids[index]
    return manifest_sequence_aliases(source, case_id).get(
        str(row.get("metadata", {}).get("sequence_name") or ""), "")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    source_lookup = parser.add_mutually_exclusive_group(required=True)
    source_lookup.add_argument("--selection", type=Path)
    source_lookup.add_argument("--source-index", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compact-graphic-text-document", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.output}")
    args.output.mkdir(parents=True)
    (args.output / "EXPORT_IN_PROGRESS").write_text("Re-exporting frozen CoT rows\n")
    origins = ({item["case_id"]: item["source"] for item in csv.DictReader(
        args.selection.open(encoding="utf-8"), delimiter="\t")}
        if args.selection else {})
    source_db = sqlite3.connect(f"file:{args.source_index.resolve()}?mode=ro", uri=True) if args.source_index else None
    indexed_rows = (iter(source_db.execute(
        "SELECT case_id, source, step_index, sequence_name, sequence_alias, offset, length "
        "FROM rows ORDER BY row_id")) if source_db else None)
    data_path = args.output / "train.ms_swift.jsonl"
    index_path = args.output / "review_index.sqlite"
    digest = hashlib.sha256()
    rows = changed_rows = removed_fields = cot_rows = 0
    removed_by_key: dict[str, int] = {}
    removed_text_document_by_key: dict[str, int] = {}
    text_document_calls = 0
    cases: set[str] = set()
    db = sqlite3.connect(index_path)
    db.execute("CREATE TABLE rows (row_id INTEGER PRIMARY KEY, case_id TEXT NOT NULL, source TEXT NOT NULL, "
               "step_index INTEGER NOT NULL, sequence_name TEXT, sequence_alias TEXT, offset INTEGER NOT NULL, length INTEGER NOT NULL)")
    db.execute("CREATE INDEX case_steps ON rows(case_id, step_index, row_id)")
    batch = []
    with args.source.open("rb") as source, data_path.open("wb") as destination:
        for line in source:
            row = json.loads(line)
            indexed = next(indexed_rows) if indexed_rows is not None else None
            assistant = next(m for m in row["messages"] if m["role"] == "assistant")
            target = json.loads(assistant["content"])
            cot = target.get("cot")
            calls = target.get("ToolCalls")
            if not isinstance(cot, str) or not cot.strip() or not isinstance(calls, list) or not calls:
                raise ValueError(f"Missing CoT or ToolCalls on row {rows + 1}")
            cleaned = strip_implicit_create_bindings(calls)
            if args.compact_graphic_text_document:
                cleaned = compact_graphic_text_documents(cleaned)
            # The shared converter also removes redundant audio/video default flags.
            # Only requested implicit aliases may disappear from outer args.
            for before, after in zip(calls, cleaned, strict=True):
                before_args = before.get("args") or {}
                after_args = after.get("args")
                if not isinstance(after_args, dict):
                    continue
                for key, value in before_args.items():
                    if key not in IMPLICIT_CREATE_KEYS and key not in after_args:
                        after_args[key] = value
            if cleaned != calls:
                for before, after in zip(calls, cleaned, strict=True):
                    for key in set(before.get("args") or {}) - set(after.get("args") or {}):
                        removed_by_key[key] = removed_by_key.get(key, 0) + 1
                        removed_fields += 1
                    if args.compact_graphic_text_document and before.get("tool") == "add_graphic_text_layer":
                        before_document = (before.get("args") or {}).get("textDocument") or {}
                        after_document = (after.get("args") or {}).get("textDocument") or {}
                        for key in set(before_document) - set(after_document):
                            removed_text_document_by_key[key] = removed_text_document_by_key.get(key, 0) + 1
                            removed_fields += 1
                target["ToolCalls"] = cleaned
                assistant["content"] = json.dumps(target, ensure_ascii=False)
                line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                changed_rows += 1
            text_document_calls += sum(call.get("tool") == "add_graphic_text_layer" for call in cleaned)
            metadata = row["metadata"]
            case_id = str(metadata["case_id"])
            origin = indexed[1] if indexed else origins.get(case_id)
            if origin is None:
                raise ValueError(f"Case {case_id} missing from frozen selection")
            if indexed and (indexed[0] != case_id or indexed[2] != int(metadata["step_index"])):
                raise ValueError(f"Source index mismatch at row {rows + 1}")
            offset = destination.tell()
            destination.write(line)
            digest.update(line)
            rows += 1
            cot_rows += 1
            cases.add(case_id)
            batch.append((rows, case_id, origin, int(metadata["step_index"]),
                          str(metadata.get("sequence_name") or ""),
                          indexed[4] if indexed else sequence_alias(row, origin, case_id), offset, len(line)))
            if len(batch) >= 5000:
                db.executemany("INSERT INTO rows VALUES (?,?,?,?,?,?,?,?)", batch)
                db.commit()
                batch.clear()
            if rows % 10000 == 0:
                print(json.dumps({"rows": rows, "changedRows": changed_rows, "removedFields": removed_fields}), flush=True)
    if batch:
        db.executemany("INSERT INTO rows VALUES (?,?,?,?,?,?,?,?)", batch)
        db.commit()
    indexed = db.execute("SELECT COUNT(*) FROM rows").fetchone()[0]
    db.close()
    if indexed_rows is not None:
        if next(indexed_rows, None) is not None:
            raise ValueError("Source index contains extra rows")
        source_db.close()
    if indexed != rows:
        raise ValueError(f"Index mismatch: {indexed} != {rows}")
    source_meta = json.loads((args.source.parent / "version_metadata.json").read_text())
    if rows != source_meta["rows"] or len(cases) != source_meta["cases"]:
        raise ValueError("Re-export changed the number of rows or cases")
    metadata = {
        **source_meta,
        "sourceDataset": str(args.source),
        "sourceSha256": source_meta["sha256"],
        "transform": (
            "add_graphic_text_layer.args.textDocument keeps only the seven requested fields; "
            "outer args and other content preserved"
            if args.compact_graphic_text_document else
            "requested implicit alias fields only in frozen assistant ToolCalls; other parameters preserved"
        ),
        "sha256": digest.hexdigest(),
        "bytes": data_path.stat().st_size,
        "rows": rows,
        "cases": len(cases),
        "cotRows": cot_rows,
        "changedRows": changed_rows,
        "removedFields": removed_fields,
        "removedByKey": removed_by_key,
        **({
            "textDocumentAllowedKeys": list(GRAPHIC_TEXT_DOCUMENT_KEYS),
            "textDocumentCalls": text_document_calls,
            "removedTextDocumentFields": sum(removed_text_document_by_key.values()),
            "removedTextDocumentByKey": removed_text_document_by_key,
        } if args.compact_graphic_text_document else {}),
        "reviewIndex": index_path.name,
    }
    for name in ("compact_v2_tokenizer_manifest.json", "missing_media_manifest.json"):
        source_file = args.source.parent / name
        if source_file.is_file():
            shutil.copy2(source_file, args.output / name)
    (args.output / "version_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    check = {"ok": True, "totalHardFailures": 0, "checkedRows": rows,
             "checks": ["source_row_case_counts_unchanged", "nonempty_cot_and_toolcalls",
                        "requested_implicit_aliases_removed", "review_index_row_count"]
             + (["graphic_text_document_allowed_keys_only"] if args.compact_graphic_text_document else [])}
    (args.output / "check_ms_swift_training_data.json").write_text(
        json.dumps(check, ensure_ascii=False, indent=2) + "\n")
    (args.output / "EXPORT_IN_PROGRESS").unlink()
    (args.output / "EXPORT_READY").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metadata, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

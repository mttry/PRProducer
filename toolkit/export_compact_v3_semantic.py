#!/usr/bin/env python3
"""Augment compact-v2 SFT rows with Stage2 clip semantics.

The physical project/local-ID codec stays compact-v2.  Compact-v3 is a
versioned dataset profile that adds semantic guidance either to the user input
or to a structured assistant-side semanticPlan before ToolCalls.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import time
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Iterable, Mapping

from tqdm.auto import tqdm

from compact_v2_codec import (
    CODEC_VERSION,
    OPAQUE_ID_RE,
    decode_local_ids,
    encode_local_index,
    omit_component_aliases,
)


INPUT_PROFILE = "compact-v3-input-guidance-v1"
TARGET_PROFILE = "compact-v3-target-semantic-plan-v1"
ANNOTATION_FIELDS = ("function", "timing", "layout")
SILENT_NESTED_AUDIO_ANNOTATION = {
    "function": (
        "Preserves the nested sequence's audio-track structure without adding "
        "audible content."
    ),
    "timing": "Follows the timing of the nested sequence placement.",
    "layout": "Placed on an audio track; visual layout does not apply.",
}
PLAN_ID_FIELD = "clipId"
OLD_FINAL_INSTRUCTION = "Return the exact JSON tool calls for this step."
INPUT_GUIDANCE_LABEL = "semantic_guidance_json:"
INPUT_FIXED_PROMPT = (
    "Use the semantic guidance as high-level editing intent.\n"
    "Infer executable parameters from the source media and current project state.\n"
    "Return only one exact JSON object containing a ToolCalls array for this step."
)
TARGET_FIXED_PROMPT = (
    "Before the executable calls, reproduce the high-level function, timing, and layout "
    "for each clip handled in this step.\n"
    "Return one exact JSON object containing semanticPlan followed by ToolCalls."
)
CLIP_ALIAS_RE = re.compile(r"^clip:(000f[0-9a-fA-F]+)$")
CLIP_REFERENCE_RE = re.compile(r"clip:(000f[0-9a-fA-F]+)")


class ExportError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-jsonl", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--annotation-run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("input", "target"), required=True)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--progress-every", type=int, default=10000)
    parser.add_argument("--annotation-cache-cases", type=int, default=32)
    parser.add_argument(
        "--allow-incomplete-cases",
        action="store_true",
        help="Pilot-only: do not preflight every source case before streaming rows.",
    )
    parser.add_argument(
        "--completed-cases-only",
        action="store_true",
        help=(
            "Snapshot completed Stage2 cases at startup and skip source rows from "
            "all other cases."
        ),
    )
    parser.add_argument(
        "--missing-annotation-policy",
        choices=("error", "empty-plan"),
        default="error",
        help=(
            "Keep strict annotation coverage by default.  The empty-plan policy is "
            "intended only for target-profile evaluation sets whose tool-call GT must "
            "be retained even when Stage2 annotations are unavailable."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path, *, show_progress: bool = False) -> str:
    digest = hashlib.sha256()
    progress = tqdm(
        total=path.stat().st_size,
        desc="Source SHA256",
        unit="B",
        unit_scale=True,
        dynamic_ncols=True,
        disable=not show_progress,
    )
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
            progress.update(len(chunk))
    progress.close()
    return digest.hexdigest()


def assistant_message(row: Mapping[str, Any]) -> dict[str, Any]:
    matches = [
        message
        for message in row.get("messages", [])
        if isinstance(message, dict) and message.get("role") == "assistant"
    ]
    if len(matches) != 1 or not isinstance(matches[0].get("content"), str):
        raise ExportError("row must contain exactly one string assistant message")
    return matches[0]


def user_message(row: Mapping[str, Any]) -> dict[str, Any]:
    matches = [
        message
        for message in row.get("messages", [])
        if isinstance(message, dict) and message.get("role") == "user"
    ]
    if len(matches) != 1 or not isinstance(matches[0].get("content"), str):
        raise ExportError("row must contain exactly one string user message")
    return matches[0]


def source_case_ids(path: Path) -> list[str]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    values = manifest.get("trainCaseIds")
    if not isinstance(values, list) or not values:
        raise ExportError(f"source manifest has no trainCaseIds: {path}")
    return [str(value) for value in values]


def source_row_count(path: Path) -> int | None:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    train_export = manifest.get("trainExport") or {}
    for value in (
        train_export.get("recordCount"),
        train_export.get("rows"),
        manifest.get("trainRowCount"),
    ):
        if isinstance(value, int) and value >= 0:
            return value
    return None


def validate_case_artifacts(run_root: Path, case_id: str) -> None:
    work_dir = run_root / "work" / case_id
    status_path = work_dir / "semantic_status.json"
    annotation_path = work_dir / "sequence_annotations.json"
    if not status_path.is_file() or not annotation_path.is_file():
        raise ExportError(f"case {case_id} has no completed Stage2 artifacts")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("stage") != "stage2_complete":
        raise ExportError(f"case {case_id} status is {status.get('stage')!r}, not stage2_complete")


def preflight_annotations(run_root: Path, case_ids: Iterable[str]) -> None:
    missing: list[str] = []
    for case_id in case_ids:
        try:
            validate_case_artifacts(run_root, case_id)
        except (OSError, ValueError, ExportError):
            missing.append(case_id)
            if len(missing) >= 100:
                break
    if missing:
        raise ExportError(
            f"Stage2 annotation preflight failed for {len(missing)} case(s), examples={missing[:20]}"
        )


def partition_completed_cases(
    run_root: Path,
    case_ids: Iterable[str],
    *,
    show_progress: bool = False,
) -> tuple[list[str], list[str]]:
    values = list(case_ids)
    completed: list[str] = []
    incomplete: list[str] = []
    for case_id in tqdm(
        values,
        desc="Stage2 snapshot",
        unit="case",
        dynamic_ncols=True,
        disable=not show_progress,
    ):
        try:
            validate_case_artifacts(run_root, case_id)
        except (OSError, ValueError, ExportError):
            incomplete.append(case_id)
        else:
            completed.append(case_id)
    return completed, incomplete


def normalize_alias(value: Any, prefix: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExportError(f"missing {prefix.rstrip(':')} identifier")
    text = value.strip()
    return text if text.startswith(prefix) else f"{prefix}{text}"


def load_case_annotation(run_root: Path, case_id: str) -> dict[str, Any]:
    validate_case_artifacts(run_root, case_id)
    work_dir = run_root / "work" / case_id
    payload = json.loads((work_dir / "sequence_annotations.json").read_text(encoding="utf-8"))
    sequences = payload.get("sequences")
    if not isinstance(sequences, list):
        raise ExportError(f"case {case_id} sequence_annotations.sequences must be an array")

    by_clip: dict[str, dict[str, str]] = {}
    clip_sequence: dict[str, str] = {}
    for sequence in sequences:
        if not isinstance(sequence, dict):
            raise ExportError(f"case {case_id} contains a non-object sequence annotation")
        sequence_alias = normalize_alias(sequence.get("sequence_alias"), "sequence:")
        clips = sequence.get("clips")
        if not isinstance(clips, list):
            raise ExportError(f"case {case_id} {sequence_alias} clips must be an array")
        for clip in clips:
            if not isinstance(clip, dict):
                raise ExportError(f"case {case_id} {sequence_alias} contains a non-object clip")
            clip_alias = normalize_alias(clip.get("clip_id"), "clip:")
            if clip_alias in by_clip:
                raise ExportError(f"case {case_id} repeats annotation for {clip_alias}")
            annotation: dict[str, str] = {}
            for field in ANNOTATION_FIELDS:
                value = clip.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ExportError(f"case {case_id} {clip_alias}.{field} is empty")
                annotation[field] = value.strip()
            by_clip[clip_alias] = annotation
            clip_sequence[clip_alias] = sequence_alias

    linked_audio_to_video: dict[str, str] = {}
    silent_nested_audio: set[str] = set()
    linkage_path = work_dir / "stage2_linkage_report.json"
    if linkage_path.is_file():
        linkage = json.loads(linkage_path.read_text(encoding="utf-8"))
        for pair in linkage.get("linked_av_pairs") or []:
            if not isinstance(pair, dict):
                continue
            audio = normalize_alias(pair.get("audio_clip_alias"), "clip:")
            video = normalize_alias(pair.get("video_clip_alias"), "clip:")
            if audio in linked_audio_to_video and linked_audio_to_video[audio] != video:
                raise ExportError(f"case {case_id} has conflicting linked A/V mapping for {audio}")
            linked_audio_to_video[audio] = video
        for item in linkage.get("silent_nested_audio") or []:
            if not isinstance(item, dict):
                continue
            silent_nested_audio.add(normalize_alias(item.get("audio_clip_alias"), "clip:"))

    return {
        "by_clip": by_clip,
        "clip_sequence": clip_sequence,
        "linked_audio_to_video": linked_audio_to_video,
        "silent_nested_audio": silent_nested_audio,
        "schema_version": payload.get("schema_version"),
    }


class CaseAnnotationCache:
    def __init__(self, run_root: Path, capacity: int) -> None:
        self.run_root = run_root
        self.capacity = max(1, capacity)
        self.values: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def get(self, case_id: str) -> dict[str, Any]:
        value = self.values.pop(case_id, None)
        if value is None:
            value = load_case_annotation(self.run_root, case_id)
        self.values[case_id] = value
        while len(self.values) > self.capacity:
            self.values.popitem(last=False)
        return value


def collect_clip_aliases(value: Any) -> list[str]:
    """Collect primary clip operands from tool calls.

    ``linkedAudioClipAlias`` is an output/reference of a linked A/V create call,
    not a separately annotated Stage2 clip.  Restricting extraction to the
    canonical ``clipAlias`` operand also avoids pulling relationship references
    into the semantic plan.
    """
    result: list[str] = []
    seen: set[str] = set()

    def visit(item: Any) -> None:
        if isinstance(item, dict):
            clip_alias = item.get("clipAlias")
            if isinstance(clip_alias, str) and CLIP_ALIAS_RE.fullmatch(clip_alias):
                normalized = clip_alias.lower()
                if normalized not in seen:
                    seen.add(normalized)
                    result.append(normalized)
            for key, child in item.items():
                if key == "clipAlias":
                    continue
                visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)

    visit(value)
    return result


def encode_annotation(value: str, id_map: list[str]) -> str:
    index_by_id = {item.lower(): index for index, item in enumerate(id_map)}

    def hide_unavailable_clip(match: re.Match[str]) -> str:
        if match.group(1).lower() in index_by_id:
            return match.group(0)
        return "another clip"

    value = CLIP_REFERENCE_RE.sub(hide_unavailable_clip, value)

    def encode_or_hide(match: re.Match[str]) -> str:
        index = index_by_id.get(match.group(0).lower())
        if index is None:
            return "unavailable item"
        return encode_local_index(index)

    return OPAQUE_ID_RE.sub(encode_or_hide, value)


def semantic_plan_for_row(
    calls: list[dict[str, Any]],
    annotations: Mapping[str, Any],
    id_map: list[str],
) -> tuple[list[dict[str, str]], list[str]]:
    requested = collect_clip_aliases(calls)
    linked = annotations["linked_audio_to_video"]
    by_clip = annotations["by_clip"]
    silent_nested_audio = annotations["silent_nested_audio"]
    canonical: list[str] = []
    seen: set[str] = set()
    for clip_alias in requested:
        resolved = linked.get(clip_alias, clip_alias)
        if resolved in seen:
            continue
        seen.add(resolved)
        canonical.append(resolved)

    plan: list[dict[str, str]] = []
    for clip_alias in canonical:
        annotation = by_clip.get(clip_alias)
        if annotation is None and clip_alias in silent_nested_audio:
            annotation = SILENT_NESTED_AUDIO_ANNOTATION
        if annotation is None:
            raise ExportError(f"no Stage2 annotation for touched clip {clip_alias}")
        plan.append(
            {
                PLAN_ID_FIELD: encode_annotation(clip_alias, id_map),
                **{
                    field: encode_annotation(str(annotation[field]), id_map)
                    for field in ANNOTATION_FIELDS
                },
            }
        )
    return plan, canonical


def replace_final_instruction(user_text: str, replacement: str) -> str:
    if user_text.count(OLD_FINAL_INSTRUCTION) != 1:
        raise ExportError("user message does not contain exactly one legacy final instruction")
    return user_text.replace(OLD_FINAL_INSTRUCTION, replacement)


def transform_row(
    source: dict[str, Any],
    *,
    mode: str,
    annotation_cache: CaseAnnotationCache,
    missing_annotation_policy: str = "error",
) -> tuple[dict[str, Any], dict[str, Any]]:
    row = copy.deepcopy(source)
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        raise ExportError("row metadata must be an object")
    if metadata.get("codec") != CODEC_VERSION:
        raise ExportError(f"source codec must be {CODEC_VERSION}, got {metadata.get('codec')!r}")
    case_id = str(metadata.get("case_id"))
    id_map = metadata.get("localIdMap")
    if not isinstance(id_map, list) or any(not isinstance(item, str) for item in id_map):
        raise ExportError("metadata.localIdMap must be a string array")

    assistant = assistant_message(row)
    try:
        stable_target = json.loads(decode_local_ids(assistant["content"], id_map))
    except (json.JSONDecodeError, ValueError) as error:
        raise ExportError(f"cannot decode compact-v2 assistant target: {error}") from error
    if not isinstance(stable_target, dict) or not isinstance(stable_target.get("gtToolCalls"), list):
        raise ExportError("source assistant target must contain gtToolCalls")
    calls = stable_target["gtToolCalls"]
    if any(not isinstance(call, dict) for call in calls):
        raise ExportError("gtToolCalls contains a non-object call")

    missing_annotations = False
    try:
        case_annotations = annotation_cache.get(case_id)
    except (OSError, ValueError, ExportError):
        if missing_annotation_policy != "empty-plan":
            raise
        case_annotations = None
        missing_annotations = True
    if case_annotations is None:
        plan, clip_aliases = [], []
    else:
        plan, clip_aliases = semantic_plan_for_row(calls, case_annotations, id_map)
    compact_calls = omit_component_aliases(
        json.loads(assistant["content"])["gtToolCalls"]
    )

    user = user_message(row)
    if mode == "input":
        guidance = json.dumps(plan, ensure_ascii=False, separators=(",", ":"))
        replacement = f"{INPUT_GUIDANCE_LABEL}\n{guidance}\n\n{INPUT_FIXED_PROMPT}"
        user["content"] = replace_final_instruction(user["content"], replacement)
        target = {"ToolCalls": compact_calls}
        profile = INPUT_PROFILE
    else:
        user["content"] = replace_final_instruction(user["content"], TARGET_FIXED_PROMPT)
        target = {"semanticPlan": plan, "ToolCalls": compact_calls}
        profile = TARGET_PROFILE
    assistant["content"] = json.dumps(target, ensure_ascii=False, separators=(",", ":"))

    metadata["datasetProfile"] = profile
    metadata["targetEnvelope"] = "ToolCalls-v1"
    metadata["targetOmittedFields"] = ["componentAlias"]
    metadata["semanticAnnotationCount"] = len(plan)
    target_truncation = (metadata.get("truncation") or {}).get("target")
    if isinstance(target_truncation, dict):
        target_truncation["originalChars"] = len(assistant["content"])
        target_truncation["finalChars"] = len(assistant["content"])

    return row, {
        "case_id": case_id,
        "step_index": metadata.get("step_index"),
        "semantic_count": len(plan),
        "clip_aliases": clip_aliases,
        "missing_annotations": missing_annotations,
    }


def main() -> int:
    args = parse_args()
    if args.completed_cases_only and args.allow_incomplete_cases:
        raise ExportError(
            "--completed-cases-only and --allow-incomplete-cases are mutually exclusive"
        )
    source_jsonl = args.source_jsonl.expanduser().resolve()
    source_manifest = args.source_manifest.expanduser().resolve()
    annotation_root = args.annotation_run_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_jsonl = output_dir / "train.ms_swift.jsonl"
    audit_path = output_dir / "semantic_augmentation.audit.jsonl"
    manifest_path = output_dir / "semantic_augmentation_manifest.json"
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise ExportError(f"refusing to replace non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        for path in (output_jsonl, audit_path, manifest_path):
            path.unlink(missing_ok=True)

    case_ids = source_case_ids(source_manifest)
    expected_source_rows = source_row_count(source_manifest)
    selected_case_ids: set[str] | None = None
    incomplete_case_ids: list[str] = []
    if args.completed_cases_only:
        completed_case_ids, incomplete_case_ids = partition_completed_cases(
            annotation_root, case_ids, show_progress=True
        )
        if not completed_case_ids:
            raise ExportError("no completed Stage2 cases are available for export")
        selected_case_ids = set(completed_case_ids)
        print(
            json.dumps(
                {
                    "event": "compact_v3_completed_case_snapshot",
                    "sourceCases": len(case_ids),
                    "completedCases": len(completed_case_ids),
                    "skippedIncompleteCases": len(incomplete_case_ids),
                }
            ),
            flush=True,
        )
    elif not args.allow_incomplete_cases and args.missing_annotation_policy == "error":
        preflight_annotations(annotation_root, case_ids)

    source_sha = sha256_file(source_jsonl, show_progress=True)
    cache = CaseAnnotationCache(annotation_root, args.annotation_cache_cases)
    counts: Counter[str] = Counter()
    cases: set[str] = set()
    output_digest = hashlib.sha256()
    started = time.monotonic()
    row_progress = tqdm(
        total=expected_source_rows,
        desc=f"Compact-v3 {args.mode}",
        unit="row",
        dynamic_ncols=True,
    )
    try:
        with source_jsonl.open(encoding="utf-8") as source, output_jsonl.open(
            "w", encoding="utf-8"
        ) as output, audit_path.open("w", encoding="utf-8") as audit:
            for line_number, line in enumerate(source, 1):
                row_progress.update(1)
                if not line.strip():
                    continue
                if args.max_rows is not None and counts["rows"] >= args.max_rows:
                    break
                source_row = json.loads(line)
                source_metadata = source_row.get("metadata")
                if not isinstance(source_metadata, dict):
                    raise ExportError(f"row {line_number}: row metadata must be an object")
                source_case_id = str(source_metadata.get("case_id"))
                if selected_case_ids is not None and source_case_id not in selected_case_ids:
                    counts["rows_skipped_incomplete_case"] += 1
                    continue
                try:
                    row, row_audit = transform_row(
                        source_row,
                        mode=args.mode,
                        annotation_cache=cache,
                        missing_annotation_policy=args.missing_annotation_policy,
                    )
                except Exception as error:  # noqa: BLE001
                    failure = {
                        "line": line_number,
                        "error": f"{type(error).__name__}: {error}",
                    }
                    audit.write(json.dumps(failure, ensure_ascii=False) + "\n")
                    raise ExportError(f"row {line_number}: {error}") from error
                encoded = (
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                ).encode("utf-8")
                output.write(encoded.decode("utf-8"))
                output_digest.update(encoded)
                audit.write(
                    json.dumps(row_audit, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
                counts["rows"] += 1
                semantic_count = int(row_audit["semantic_count"])
                counts["semantic_items"] += semantic_count
                counts["rows_missing_annotations"] += int(
                    bool(row_audit["missing_annotations"])
                )
                counts[
                    "rows_without_semantics" if semantic_count == 0 else "rows_with_semantics"
                ] += 1
                if semantic_count > 1:
                    counts["rows_with_multiple_semantics"] += 1
                cases.add(row_audit["case_id"])
                if counts["rows"] % 1000 == 0:
                    row_progress.set_postfix(
                        exported=counts["rows"],
                        cases=len(cases),
                        skipped=counts["rows_skipped_incomplete_case"],
                        refresh=False,
                    )
                if args.progress_every > 0 and counts["rows"] % args.progress_every == 0:
                    print(
                        json.dumps(
                            {
                                "event": "compact_v3_export_progress",
                                "mode": args.mode,
                                "rows": counts["rows"],
                                "cases": len(cases),
                                "semanticItems": counts["semantic_items"],
                                "elapsedSeconds": round(time.monotonic() - started, 1),
                            }
                        ),
                        flush=True,
                    )
    finally:
        row_progress.set_postfix(
            exported=counts["rows"],
            cases=len(cases),
            skipped=counts["rows_skipped_incomplete_case"],
            refresh=False,
        )
        row_progress.close()

    profile = INPUT_PROFILE if args.mode == "input" else TARGET_PROFILE
    manifest = {
        "schema": "compact-v3-semantic-augmentation-manifest-v1",
        "datasetProfile": profile,
        "baseCodec": CODEC_VERSION,
        "targetEnvelope": "ToolCalls-v1",
        "mode": args.mode,
        "semanticFields": list(ANNOTATION_FIELDS),
        "sourceJsonl": str(source_jsonl),
        "sourceJsonlSha256": source_sha,
        "sourceManifest": str(source_manifest),
        "completedCasesOnly": bool(args.completed_cases_only),
        "missingAnnotationPolicy": args.missing_annotation_policy,
        "sourceCaseCount": len(case_ids),
        "eligibleCaseCount": len(selected_case_ids) if selected_case_ids is not None else len(case_ids),
        "skippedIncompleteCaseCount": len(incomplete_case_ids),
        "annotationRunRoot": str(annotation_root),
        "outputJsonl": str(output_jsonl),
        "outputRows": counts["rows"],
        "outputCases": len(cases),
        "outputBytes": output_jsonl.stat().st_size,
        "outputSha256": output_digest.hexdigest(),
        "counts": dict(counts),
        "elapsedSeconds": round(time.monotonic() - started, 1),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

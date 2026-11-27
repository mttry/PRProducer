#!/usr/bin/env python3
"""Build a complete reverse-rendered training dataset from one downloaded example folder."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Input a downloaded example folder (like output from download_motionarray_examples.py) "
            "and build a portable reverse-rendered training dataset folder with relative paths."
        )
    )
    parser.add_argument("example_dir", help="Path to one example directory, e.g. .../motionarray/33503")
    parser.add_argument("-o", "--output-dir", required=True, help="Training dataset output directory.")
    parser.add_argument("--indent", type=int, default=2, help="JSON indentation. Defaults to 2.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite the output directory if it exists.")
    parser.add_argument("--patch-media-paths", action="store_true", help="Pass through to reverse rendering.")
    parser.add_argument("--restart-premiere", action="store_true", help="Pass through to reverse rendering.")
    parser.add_argument(
        "--close-premiere-projects-before-run",
        action="store_true",
        help="Pass through to reverse rendering.",
    )
    parser.add_argument("--restart-udt", action="store_true", help="Pass through to reverse rendering.")
    parser.add_argument("--no-unload-udt-plugins", action="store_true", help="Pass through to reverse rendering.")
    parser.add_argument("--project-open-timeout-seconds", type=int, help="Pass through to reverse rendering.")
    parser.add_argument(
        "--export-sequence-timeout-seconds",
        type=float,
        help=(
            "Pass through to reverse rendering. A single export over this threshold "
            "marks the case as complex and skips it."
        ),
    )
    parser.add_argument("--udt-timeout-seconds", type=int, help="Pass through to reverse rendering.")
    parser.add_argument("--udt-connect-attempts", type=int, help="Pass through to reverse rendering.")
    parser.add_argument(
        "--udt-connect-retry-delay-seconds",
        type=float,
        help="Pass through to reverse rendering.",
    )
    parser.add_argument("--panel-timeout-seconds", type=int, help="Pass through to reverse rendering.")
    parser.add_argument("--app-open-settle-seconds", type=float, help="Pass through to reverse rendering.")
    parser.add_argument(
        "--skip-music-insertion",
        action="store_true",
        help="Do not scan the example folder for external music or insert it into empty final sequences.",
    )
    parser.add_argument(
        "--music-file",
        help="Explicit music file to insert. Defaults to the first audio file found under the example folder.",
    )
    parser.add_argument(
        "--force-music-insertion",
        action="store_true",
        help="Pass through to reverse rendering: insert music even if the selected sequence already has audio.",
    )
    parser.add_argument(
        "--skip-manual-asset-insertion",
        action="store_true",
        help="Do not fill manual-needed empty visual sequences with stock assets.",
    )
    parser.add_argument(
        "--manual-asset-bank-root",
        help="Stock asset bank root for manual-needed empty visual sequences.",
    )
    parser.add_argument(
        "--manual-asset-manifest",
        help="Explicit stock asset manifest JSONL.",
    )
    parser.add_argument(
        "--manual-asset-max-slots",
        type=int,
        default=64,
        help="Maximum empty visual sequences to fill in one project. Defaults to 64.",
    )
    parser.add_argument("--motionarray-case-id", default="", help="Motion Array case id for deterministic asset choice.")
    parser.add_argument("--motionarray-item-tags", default="", help="Motion Array tags for stock theme selection.")
    parser.add_argument("--motionarray-item-details", default="", help="Motion Array details for stock theme selection.")
    parser.add_argument("--motionarray-item-url", default="", help="Motion Array URL for stock theme selection.")
    parser.add_argument(
        "--defer-compose-to-headless",
        action="store_true",
        help=(
            "Do not stitch differential reverse renders locally. Instead, output a headless Linux "
            "compose manifest/script and stop before local dataset assembly."
        ),
    )
    parser.add_argument(
        "--compose-locally",
        action="store_true",
        help="Override the default headless compose mode and continue local stitching/dataset assembly.",
    )
    parser.add_argument(
        "--skip-if-success-within-seconds",
        type=float,
        default=0.0,
        help="Skip the build if build_summary.json reports a recent successful run.",
    )
    return parser.parse_args()


def ensure_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {path}. Use --overwrite to replace it.")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _tail_output(text: str | None, *, max_lines: int = 20) -> str:
    if not text:
        return ""
    lines = [line for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return ""
    return "\n".join(lines[-max_lines:])


def write_command_log(
    log_path: Path,
    *,
    label: str,
    cwd: Path,
    completed: subprocess.CompletedProcess[str],
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        f"label: {label}\n"
        f"cwd: {cwd}\n"
        f"command: {' '.join(str(part) for part in completed.args)}\n"
        f"returncode: {completed.returncode}\n\n"
        "=== STDOUT ===\n"
        f"{completed.stdout or ''}\n\n"
        "=== STDERR ===\n"
        f"{completed.stderr or ''}\n"
    )
    log_path.write_text(text, encoding="utf-8")


def run_step(label: str, command: list[str], cwd: Path, *, command_log_path: Path | None = None) -> None:
    print(f"[{label}]")
    completed = subprocess.run(
        command,
        cwd=str(cwd),
        check=False,
        capture_output=True,
        text=True,
    )
    if command_log_path is not None:
        write_command_log(command_log_path, label=label, cwd=cwd, completed=completed)
    if completed.returncode == 0:
        return
    stderr_tail = _tail_output(completed.stderr)
    stdout_tail = _tail_output(completed.stdout)
    if stderr_tail:
        print(f"[error] {label} stderr:\n{stderr_tail}", file=sys.stderr)
    elif stdout_tail:
        print(f"[error] {label} stdout:\n{stdout_tail}", file=sys.stderr)
    raise subprocess.CalledProcessError(
        completed.returncode,
        command,
        output=completed.stdout,
        stderr=completed.stderr,
    )


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=indent)
        handle.write("\n")


MEDIA_PATH_TAG_RE = re.compile(r"<(ActualMediaFilePath|MediaFilePath|FilePath|RelativePath)>(.*?)</\1>", re.S)
MEDIA_TITLE_RE = re.compile(r"<Title>(.*?)</Title>", re.S)
MEDIA_BLOCK_RE = re.compile(r"<Media\b.*?</Media>", re.S)
MEDIA_EXTENSIONS = {
    ".mov",
    ".mp4",
    ".mxf",
    ".avi",
    ".mpeg",
    ".mpg",
    ".wav",
    ".mp3",
    ".m4a",
    ".aif",
    ".aiff",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".webp",
    ".psd",
}
PREVIEW_PATH_MARKERS = (
    "adobe premiere pro preview files",
    "adobe premiere pro video previews",
    "adobe premiere pro audio previews",
    "/preview files/",
    "\\preview files\\",
    ".prv/",
    ".prv\\",
)


def read_prproj_text(path: Path) -> str:
    try:
        with gzip.open(path, "rb") as handle:
            return handle.read().decode("utf-8", errors="ignore")
    except OSError:
        return path.read_text(encoding="utf-8", errors="ignore")


def media_filename(value: str) -> str:
    return value.strip().replace("\\", "/").rsplit("/", 1)[-1]


def is_media_path(value: str) -> bool:
    return Path(media_filename(value)).suffix.lower() in MEDIA_EXTENSIONS


def is_preview_render_reference(values: list[str], title: str) -> bool:
    joined = " ".join(values).replace("\\", "/").lower()
    if any(marker.replace("\\", "/") in joined for marker in PREVIEW_PATH_MARKERS):
        return True
    names = [media_filename(value) for value in values]
    rendered_name_re = re.compile(r"^Rendered - [0-9a-f-]+\.mpe?g$", re.I)
    return rendered_name_re.match(title.strip()) is not None or any(rendered_name_re.match(name) for name in names)


def media_integrity_report(prproj_path: Path, example_dir: Path) -> dict[str, Any]:
    available_names = {path.name.lower() for path in example_dir.rglob("*") if path.is_file()}
    text = read_prproj_text(prproj_path)
    required_missing: dict[str, list[str]] = {}
    preview_missing: set[str] = set()
    required_ref_count = 0
    preview_ref_count = 0

    for block in MEDIA_BLOCK_RE.findall(text):
        title_match = MEDIA_TITLE_RE.search(block)
        title = title_match.group(1).strip() if title_match else ""
        values = [match.group(2).strip() for match in MEDIA_PATH_TAG_RE.finditer(block)]
        values = [value for value in values if value and is_media_path(value)]
        if not values:
            continue
        filenames = sorted({media_filename(value) for value in values if media_filename(value)})
        if not filenames:
            continue
        exists_by_name = any(filename.lower() in available_names for filename in filenames)
        if is_preview_render_reference(values, title):
            preview_ref_count += 1
            if not exists_by_name:
                preview_missing.update(filenames)
            continue
        required_ref_count += 1
        if not exists_by_name:
            required_missing.setdefault(title or filenames[0], filenames)

    missing_items = [
        {"title": title, "filenames": filenames}
        for title, filenames in sorted(required_missing.items())
    ]
    return {
        "projectPath": str(prproj_path),
        "exampleDir": str(example_dir),
        "requiredMediaRefCount": required_ref_count,
        "previewMediaRefCount": preview_ref_count,
        "missingRequiredMediaCount": len(missing_items),
        "missingRequiredMedia": missing_items[:100],
        "missingPreviewMediaCount": len(preview_missing),
        "missingPreviewMedia": sorted(preview_missing)[:100],
    }


def ffprobe_duration_seconds(video_path: Path) -> float | None:
    if not video_path.is_file():
        return None
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    try:
        return float((completed.stdout or "").strip())
    except (TypeError, ValueError):
        return None


def summarize_reverse_counts(reverse_manifest: dict[str, Any]) -> dict[str, int]:
    reverse_steps = reverse_manifest.get("reverseSteps") or []
    clip_count = 0
    transition_count = 0
    for step in reverse_steps:
        entity_alias = str(step.get("entityAlias") or "")
        if entity_alias.startswith("clip:"):
            clip_count += 1
        elif entity_alias.startswith("transition:"):
            transition_count += 1
    return {
        "stepCount": len(reverse_steps),
        "clipCount": clip_count,
        "transitionCount": transition_count,
        "reverseStepCount": len(reverse_steps),
    }


def complex_case_skip_status(reverse_manifest: dict[str, Any]) -> dict[str, Any] | None:
    final_status = reverse_manifest.get("finalStatus")
    if not isinstance(final_status, dict):
        return None
    skip_reason = str(final_status.get("skipReason") or "").strip()
    if final_status.get("stage") == "skipped" and skip_reason == "complex_case_export_sequence_timeout":
        return final_status
    return None


def top_level_sequence_render_info(
    manifest: dict[str, Any],
    *,
    manifest_base_dir: Path,
) -> tuple[str | None, str | None, Path | None]:
    selected_sequence = manifest.get("selectedSequence") or {}
    selected_alias = selected_sequence.get("alias")
    selected_name = selected_sequence.get("name")
    reverse_steps = manifest.get("reverseSteps") or []

    def resolve_candidate(path_text: str | None) -> Path | None:
        if not path_text:
            return None
        path = Path(path_text).expanduser()
        if path.is_absolute():
            return path.resolve()
        return (manifest_base_dir / path).resolve()

    if reverse_steps:
        first_step = reverse_steps[0]
        if not selected_alias:
            selected_alias = first_step.get("sequenceAlias")
        if not selected_name:
            selected_name = first_step.get("sequenceName")
        base_render = first_step.get("baseRenderVideoPath")
        if base_render:
            return selected_alias, selected_name, resolve_candidate(base_render)

    for step in reverse_steps:
        if step.get("sequenceAlias") != selected_alias:
            continue
        base_render = step.get("baseRenderVideoPath")
        if base_render:
            return selected_alias, selected_name, resolve_candidate(base_render)
        raw_render = step.get("rawRenderVideoPath")
        if raw_render:
            return selected_alias, selected_name, resolve_candidate(raw_render)
        render_path = step.get("renderVideoPath")
        if render_path:
            return selected_alias, selected_name, resolve_candidate(render_path)
    return selected_alias, selected_name, None


def should_skip_recent_success(output_dir: Path, *, fresh_seconds: float) -> bool:
    if fresh_seconds <= 0:
        return False
    summary_path = output_dir / "build_summary.json"
    if not summary_path.is_file():
        return False
    try:
        summary = load_json(summary_path)
    except Exception:
        return False
    finished_at = ((summary.get("runTiming") or {}).get("finishedEpochSeconds"))
    if not isinstance(finished_at, (int, float)):
        try:
            finished_at = summary_path.stat().st_mtime
        except OSError:
            return False
    return (time.time() - float(finished_at)) <= fresh_seconds


def prproj_resolution_rank(path: Path) -> tuple[int, str]:
    name = path.name.lower()
    if " hd " in f" {name} " or name.endswith("hd.prproj") or " hd cc " in f" {name} ":
        return (0, name)
    if "4k" in name:
        return (1, name)
    if "8k" in name:
        return (2, name)
    return (3, name)


def choose_best_prproj(candidates: list[Path]) -> Path:
    if not candidates:
        raise FileNotFoundError("No usable .prproj candidates were provided.")
    return sorted(
        (candidate.resolve() for candidate in candidates),
        key=lambda path: (
            prproj_resolution_rank(path)[0],
            len(path.name),
            path.name.lower(),
        ),
    )[0]


def find_primary_prproj(example_dir: Path) -> Path:
    def is_usable_project(path: Path) -> bool:
        if path.name.startswith("._"):
            return False
        if "__MACOSX" in path.parts:
            return False
        if "Auto-Save" in path.parts or "Adobe Premiere Pro Auto-Save" in path.parts:
            return False
        return True

    metadata_path = example_dir / "metadata.json"
    if metadata_path.is_file():
        metadata = load_json(metadata_path)
        primary_value = str(metadata.get("primary_prproj") or "").strip()
        if primary_value:
            primary_candidate = Path(primary_value)
            if not primary_candidate.is_absolute():
                primary_candidate = example_dir / primary_candidate
            if primary_candidate.is_file() and is_usable_project(primary_candidate):
                return primary_candidate.resolve()

        extracted_root = Path(metadata.get("extracted_dir") or "extracted")
        if not extracted_root.is_absolute():
            extracted_root = example_dir / extracted_root
        prproj_files = metadata.get("prproj_files") or []
        metadata_candidates = []
        for relative_path in prproj_files:
            candidate = extracted_root / relative_path
            if candidate.is_file() and is_usable_project(candidate):
                metadata_candidates.append(candidate)
        if metadata_candidates:
            return choose_best_prproj(metadata_candidates)

    candidates = sorted(
        path
        for path in example_dir.rglob("*.prproj")
        if is_usable_project(path)
    )
    if not candidates:
        raise FileNotFoundError(f"No primary .prproj found under {example_dir}")
    return choose_best_prproj(candidates)


def copy_example_assets(example_dir: Path, dataset_dir: Path) -> str:
    dest = dataset_dir / "source_example"
    shutil.copytree(example_dir, dest)
    return "source_example"


def detect_unsupported_shape_graphics(exported_json: Any) -> dict[str, Any] | None:
    if not isinstance(exported_json, dict):
        return None

    shape_tree_path_count = 0
    shape_component_count = 0

    def walk(node: Any) -> None:
        nonlocal shape_tree_path_count, shape_component_count
        if isinstance(node, dict):
            tree_path = node.get("tree_path")
            if isinstance(tree_path, str) and "\\Shapes\\" in tree_path:
                shape_tree_path_count += 1
            match_name = node.get("match_name")
            if match_name == "AE.ADBE Shape":
                shape_component_count += 1
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(exported_json)
    if shape_tree_path_count <= 0 and shape_component_count <= 0:
        return None

    return {
        "reason": "unsupported_shape_graphics",
        "shapeTreePathCount": shape_tree_path_count,
        "shapeComponentCount": shape_component_count,
    }


def relativize_inplace(
    value: Any,
    *,
    base_dir: Path,
    source_dir: Path,
    source_relative_root: str,
) -> Any:
    import os

    if isinstance(value, dict):
        return {
            key: relativize_inplace(
                child,
                base_dir=base_dir,
                source_dir=source_dir,
                source_relative_root=source_relative_root,
            )
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [
            relativize_inplace(
                child,
                base_dir=base_dir,
                source_dir=source_dir,
                source_relative_root=source_relative_root,
            )
            for child in value
        ]
    if isinstance(value, str) and value.startswith("/"):
        try:
            resolved = Path(value).expanduser().resolve()
            try:
                return str(resolved.relative_to(base_dir).as_posix())
            except ValueError:
                pass
            try:
                return str((Path(source_relative_root) / resolved.relative_to(source_dir)).as_posix())
            except ValueError:
                pass
            return os.path.relpath(str(resolved), base_dir)
        except Exception:
            return value
    return value


def main() -> int:
    started_at = time.time()
    args = parse_args()
    defer_compose_to_headless = not bool(args.compose_locally)
    script_dir = Path(__file__).resolve().parent
    python_executable = sys.executable or "python3"

    example_dir = Path(args.example_dir).expanduser().resolve()
    if not example_dir.is_dir():
        raise FileNotFoundError(f"Example directory not found: {example_dir}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    if should_skip_recent_success(output_dir, fresh_seconds=args.skip_if_success_within_seconds):
        summary_path = output_dir / "build_summary.json"
        print(
            json.dumps(
                {
                    "mode": "reverse_only_dataset",
                    "status": "skipped_recent_success",
                    "summary": str(summary_path),
                    "skipIfSuccessWithinSeconds": args.skip_if_success_within_seconds,
                },
                ensure_ascii=False,
                indent=args.indent,
            )
        )
        return 0
    ensure_output_dir(output_dir, args.overwrite)

    prproj_path = find_primary_prproj(example_dir)
    pipeline_dir = output_dir / "pipeline"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    case_log_dir = output_dir.parent / "_pipeline_case_logs" / example_dir.name
    case_log_dir.mkdir(parents=True, exist_ok=True)
    preflight_json_path = pipeline_dir / "_preflight_export.json"
    reverse_render_build_log_path = case_log_dir / "reverse_render_build.log"

    media_report = media_integrity_report(prproj_path, example_dir)
    write_json(pipeline_dir / "media_integrity_report.json", media_report, indent=args.indent)
    if media_report["missingRequiredMediaCount"] > 0:
        finished_epoch_seconds = time.time()
        summary = {
            "mode": "reverse_only_dataset",
            "status": "skipped_missing_required_media",
            "skipReason": "missing_required_media",
            "inputExampleDir": str(example_dir),
            "primaryProject": str(prproj_path),
            "mediaIntegrityReport": str(pipeline_dir / "media_integrity_report.json"),
            "missingRequiredMediaCount": media_report["missingRequiredMediaCount"],
            "missingRequiredMedia": media_report["missingRequiredMedia"],
            "missingPreviewMediaCount": media_report["missingPreviewMediaCount"],
            "runTiming": {
                "startedEpochSeconds": started_at,
                "startedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started_at)),
                "finishedEpochSeconds": finished_epoch_seconds,
                "finishedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "durationSeconds": round(finished_epoch_seconds - started_at, 3),
            },
        }
        write_json(output_dir / "build_summary.json", summary, indent=args.indent)
        print(json.dumps(summary, ensure_ascii=False, indent=args.indent))
        return 0

    run_step(
        "preflight prproj_to_json",
        [
            python_executable,
            str(script_dir / "prproj_to_json.py"),
            str(prproj_path),
            "--output",
            str(preflight_json_path),
        ],
        script_dir,
    )
    preflight_export = load_json(preflight_json_path)
    unsupported_shape_info = detect_unsupported_shape_graphics(preflight_export)
    if unsupported_shape_info is not None:
        finished_epoch_seconds = time.time()
        summary = {
            "mode": "reverse_only_dataset",
            "status": "skipped_unsupported_shape_graphics",
            "skipReason": unsupported_shape_info["reason"],
            "inputExampleDir": str(example_dir),
            "primaryProject": str(prproj_path),
            "preflightExportJson": str(preflight_json_path),
            "shapeTreePathCount": unsupported_shape_info["shapeTreePathCount"],
            "shapeComponentCount": unsupported_shape_info["shapeComponentCount"],
            "runTiming": {
                "startedEpochSeconds": started_at,
                "startedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started_at)),
                "finishedEpochSeconds": finished_epoch_seconds,
                "finishedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "durationSeconds": round(finished_epoch_seconds - started_at, 3),
            },
        }
        write_json(output_dir / "build_summary.json", summary, indent=args.indent)
        print(json.dumps(summary, ensure_ascii=False, indent=args.indent))
        return 0

    run_step(
        "reverse render build",
        [
            python_executable,
            str(script_dir / "prproj_reverse_steps_to_video.py"),
            str(prproj_path),
            "-o",
            str(pipeline_dir / "reverse"),
            "--overwrite",
            "--case-log-dir",
            str(case_log_dir),
            *(["--patch-media-paths"] if args.patch_media_paths else []),
            *(["--restart-premiere"] if args.restart_premiere else []),
            *(
                ["--close-premiere-projects-before-run"]
                if args.close_premiere_projects_before_run
                else []
            ),
            *(["--restart-udt"] if args.restart_udt else []),
            *(["--no-unload-udt-plugins"] if args.no_unload_udt_plugins else []),
            *(
                ["--project-open-timeout-seconds", str(args.project_open_timeout_seconds)]
                if args.project_open_timeout_seconds is not None
                else []
            ),
            *(
                ["--export-sequence-timeout-seconds", str(args.export_sequence_timeout_seconds)]
                if args.export_sequence_timeout_seconds is not None
                else []
            ),
            *(
                ["--udt-timeout-seconds", str(args.udt_timeout_seconds)]
                if args.udt_timeout_seconds is not None
                else []
            ),
            *(
                ["--udt-connect-attempts", str(args.udt_connect_attempts)]
                if args.udt_connect_attempts is not None
                else []
            ),
            *(
                ["--udt-connect-retry-delay-seconds", str(args.udt_connect_retry_delay_seconds)]
                if args.udt_connect_retry_delay_seconds is not None
                else []
            ),
            *(
                ["--panel-timeout-seconds", str(args.panel_timeout_seconds)]
                if args.panel_timeout_seconds is not None
                else []
            ),
            *(
                ["--app-open-settle-seconds", str(args.app_open_settle_seconds)]
                if args.app_open_settle_seconds is not None
                else []
            ),
            *(
                ["--music-root", str(example_dir)]
                if not args.skip_music_insertion
                else []
            ),
            *(
                ["--music-file", str(Path(args.music_file).expanduser().resolve())]
                if args.music_file and not args.skip_music_insertion
                else []
            ),
            *(["--force-music-insertion"] if args.force_music_insertion and not args.skip_music_insertion else []),
            *(["--skip-manual-asset-insertion"] if args.skip_manual_asset_insertion else []),
            *(
                ["--manual-asset-bank-root", str(Path(args.manual_asset_bank_root).expanduser().resolve())]
                if args.manual_asset_bank_root and not args.skip_manual_asset_insertion
                else []
            ),
            *(
                ["--manual-asset-manifest", str(Path(args.manual_asset_manifest).expanduser().resolve())]
                if args.manual_asset_manifest and not args.skip_manual_asset_insertion
                else []
            ),
            *(
                ["--manual-asset-max-slots", str(max(0, args.manual_asset_max_slots))]
                if not args.skip_manual_asset_insertion
                else []
            ),
            *(
                ["--motionarray-case-id", args.motionarray_case_id]
                if args.motionarray_case_id and not args.skip_manual_asset_insertion
                else []
            ),
            *(
                ["--motionarray-item-tags", args.motionarray_item_tags]
                if args.motionarray_item_tags and not args.skip_manual_asset_insertion
                else []
            ),
            *(
                ["--motionarray-item-details", args.motionarray_item_details]
                if args.motionarray_item_details and not args.skip_manual_asset_insertion
                else []
            ),
            *(
                ["--motionarray-item-url", args.motionarray_item_url]
                if args.motionarray_item_url and not args.skip_manual_asset_insertion
                else []
            ),
            *(["--defer-compose-to-headless"] if defer_compose_to_headless else []),
        ],
        script_dir,
        command_log_path=reverse_render_build_log_path,
    )

    reverse_dir = pipeline_dir / "reverse"
    reverse_manifest_path = reverse_dir / "reverse_pipeline_manifest.json"
    reverse_manifest = load_json(reverse_manifest_path) if reverse_manifest_path.is_file() else {}
    reverse_skip_status = complex_case_skip_status(reverse_manifest)
    if reverse_skip_status is not None:
        finished_epoch_seconds = time.time()
        summary = {
            "mode": "reverse_only_dataset",
            "status": "skipped_complex_case_export_sequence_timeout",
            "skipReason": reverse_skip_status.get("skipReason"),
            "inputExampleDir": str(example_dir),
            "primaryProject": str(prproj_path),
            "premierePrepareLog": str(reverse_dir / "logs" / "premiere_prepare.json"),
            "reverseManifest": str(reverse_manifest_path),
            "exportSequenceTimeoutSeconds": reverse_skip_status.get("exportSequenceTimeoutSeconds"),
            "watchdogEventPath": reverse_skip_status.get("watchdogEventPath"),
            "latestStep": reverse_skip_status.get("latestStep"),
            "runTiming": {
                "startedEpochSeconds": started_at,
                "startedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started_at)),
                "finishedEpochSeconds": finished_epoch_seconds,
                "finishedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "durationSeconds": round(finished_epoch_seconds - started_at, 3),
            },
        }
        write_json(output_dir / "build_summary.json", summary, indent=args.indent)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    reverse_stats = summarize_reverse_counts(reverse_manifest)
    headless_manifest_path = reverse_dir / "headless_compose_manifest.json"
    headless_manifest = load_json(headless_manifest_path) if headless_manifest_path.is_file() else {}
    top_level_manifest_source = headless_manifest if headless_manifest else reverse_manifest
    top_level_manifest_base_dir = headless_manifest_path.parent if headless_manifest else reverse_manifest_path.parent
    top_level_sequence_alias, top_level_sequence_name, top_level_render_path = top_level_sequence_render_info(
        top_level_manifest_source,
        manifest_base_dir=top_level_manifest_base_dir,
    )
    if defer_compose_to_headless:
        finished_epoch_seconds = time.time()
        final_render_duration = (
            ffprobe_duration_seconds(top_level_render_path)
            if top_level_render_path is not None
            else None
        )
        duration_source = str(top_level_render_path) if top_level_render_path is not None else None
        summary = {
            "mode": "reverse_only_headless_compose_pending",
            "inputExampleDir": str(example_dir),
            "primaryProject": str(prproj_path),
            "premierePrepareLog": str(reverse_dir / "logs" / "premiere_prepare.json"),
            "reverseManifest": str(reverse_manifest_path),
            "headlessComposeManifest": str(headless_manifest_path),
            "headlessComposeScript": str(script_dir / "compose_reverse_renders_headless.py"),
            "headlessComposeCommand": (
                f"python3 {script_dir / 'compose_reverse_renders_headless.py'} "
                f"{headless_manifest_path}"
            ),
            "topLevelSequenceAlias": top_level_sequence_alias,
            "topLevelSequenceName": top_level_sequence_name,
            "stats": reverse_stats,
            "finalRenderedVideoDurationSeconds": final_render_duration,
            "finalRenderedVideoDurationSource": duration_source,
            "runTiming": {
                "startedEpochSeconds": started_at,
                "startedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started_at)),
                "finishedEpochSeconds": finished_epoch_seconds,
                "finishedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "durationSeconds": round(finished_epoch_seconds - started_at, 3),
            },
        }
        write_json(output_dir / "build_summary.json", summary, indent=args.indent)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    reverse_stem = prproj_path.stem
    reverse_tool_calls_json = reverse_dir / f"{reverse_stem}.tool_calls.json"
    training_steps_path = reverse_dir / f"{reverse_stem}.training_steps.json"
    run_step(
        "training step metadata build",
        [
            python_executable,
            str(script_dir / "tool_calls_to_forward_training_steps.py"),
            str(reverse_tool_calls_json),
            "-o",
            str(training_steps_path),
        ],
        script_dir,
    )

    with_videos_path = reverse_dir / f"{reverse_stem}.training_steps.with_videos.json"
    run_step(
        "attach reverse videos",
        [
            python_executable,
            str(script_dir / "attach_reverse_videos_to_forward_steps.py"),
            str(training_steps_path),
            str(reverse_dir / "reverse_pipeline_manifest.json"),
            "-o",
            str(with_videos_path),
        ],
        script_dir,
    )

    dataset_dir = output_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    run_step(
        "assemble dataset",
        [
            python_executable,
            str(script_dir / "assemble_training_dataset_from_steps.py"),
            str(with_videos_path),
            str(reverse_dir / "reverse_pipeline_manifest.json"),
            "-o",
            str(dataset_dir),
        ],
        script_dir,
    )

    dataset_json_path = dataset_dir / "step.json"
    dataset_json = load_json(dataset_json_path)
    source_relative_root = copy_example_assets(example_dir, dataset_dir)
    dataset_json["exampleSourceRelativePath"] = source_relative_root
    dataset_json = relativize_inplace(
        dataset_json,
        base_dir=dataset_dir,
        source_dir=example_dir,
        source_relative_root=source_relative_root,
    )
    write_json(dataset_json_path, dataset_json, indent=args.indent)

    finished_epoch_seconds = time.time()
    final_render_duration = (
        ffprobe_duration_seconds(top_level_render_path)
        if top_level_render_path is not None
        else None
    )
    summary = {
        "mode": "reverse_only_dataset",
        "inputExampleDir": str(example_dir),
        "primaryProject": str(prproj_path),
        "premierePrepareLog": str(reverse_dir / "logs" / "premiere_prepare.json"),
        "reverseManifest": str(reverse_manifest_path),
        "trainingSteps": str(training_steps_path),
        "trainingStepsWithVideos": str(with_videos_path),
        "outputDatasetDir": str(dataset_dir),
        "stepJson": str(dataset_dir / "step.json"),
        "topLevelSequenceAlias": top_level_sequence_alias,
        "topLevelSequenceName": top_level_sequence_name,
        "stats": {
            **reverse_stats,
            "datasetStepCount": (dataset_json.get("stats") or {}).get("stepCount"),
            "datasetSequenceCompleteStepCount": (dataset_json.get("stats") or {}).get("sequenceCompleteStepCount"),
            "datasetClipInsertStepCount": (dataset_json.get("stats") or {}).get("clipInsertStepCount"),
        },
        "stepCount": reverse_stats["stepCount"],
        "clipCount": reverse_stats["clipCount"],
        "finalRenderedVideoDurationSeconds": final_render_duration,
        "finalRenderedVideoDurationSource": str(top_level_render_path) if top_level_render_path is not None else None,
        "runTiming": {
            "startedEpochSeconds": started_at,
            "startedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started_at)),
            "finishedEpochSeconds": finished_epoch_seconds,
            "finishedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "durationSeconds": round(finished_epoch_seconds - started_at, 3),
        },
    }
    write_json(output_dir / "build_summary.json", summary, indent=args.indent)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

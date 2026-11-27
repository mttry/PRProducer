"""Shared discovery, sampling and persistence for asset captions.

Audio is not sent to the vision model; it receives a conservative deterministic
signal-only label so downstream project annotation has complete asset coverage.

This script intentionally reuses the audited discovery/projection/media logic
from ``semantic_case_annotation.pipeline`` and writes resumable artifacts under
an independent run root. Source case directories are never modified.
"""

from __future__ import annotations

from prp_config import API_KEY_FILE
import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

# Allow both ``python -m semantic_case_annotation...`` and direct execution of
# this file by absolute path.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantic_case_annotation.pipeline import (
    ASSET_SCHEMA,
    DATA_ROOT,
    SCHEMA_VERSION,
    SELECTION_SUMMARY,
    TRAIN_IDS,
    VALIDATION_IDS,
    Config,
    PipelineError,
    atomic_write_json,
    case_directory,
    discover_case_inputs,
    file_lock,
    parse_json_output,
    read_ids,
    read_json,
    sample_asset,
    sample_visual_media,
    utc_now,
    validate_schema,
)


DEFAULT_KEY_FILE = API_KEY_FILE
DEFAULT_RUN_ROOT = Path(
    "outputs/"
    "semantic_case_annotation_runs/gemini35_flash"
)


def load_api_key(key_file: Path) -> str:
    key = os.environ.get("API_KEY", "").strip()
    if key:
        return key
    if not key_file.is_file():
        raise PipelineError("model", f"API key file does not exist: {key_file}")
    completed = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1" >/dev/null 2>&1; printf %s "${API_KEY:-}"',
            "bash",
            str(key_file),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    key = completed.stdout.strip()
    if not key:
        raise PipelineError("model", f"API_KEY is empty after sourcing {key_file}")
    return key


def parse_model_json(text: str) -> Any:
    try:
        return parse_json_output(text)
    except PipelineError:
        # Decode the first complete object when a model adds a short prefix.
        start = text.find("{")
        if start < 0:
            raise
        try:
            value, _ = json.JSONDecoder().raw_decode(text[start:])
            return value
        except json.JSONDecodeError as exc:
            raise PipelineError("model", f"model output is not valid JSON: {exc}") from exc


def valid_existing_caption(item: Any, sha256: str) -> bool:
    return bool(
        isinstance(item, dict)
        and item.get("sha256") == sha256
        and not validate_schema(item.get("caption"), ASSET_SCHEMA)
    )


def should_reuse_existing_caption(
    item: Any,
    *,
    sha256: str,
    caption_contract: str,
    reuse_valid_existing: bool,
) -> bool:
    if not valid_existing_caption(item, sha256):
        return False
    return bool(
        item.get("caption_contract") == caption_contract or reuse_valid_existing
    )


class AssetCaptionClient(Protocol):
    model: str

    def call(
        self,
        prompt: str,
        image_paths: Sequence[Path],
        schema_name: str,
        schema: Mapping[str, Any],
    ) -> tuple[Any, dict[str, Any]]: ...


def asset_prompt(asset: Mapping[str, Any], language: str) -> str:
    if language == "zh":
        return (
            "你在为视频编辑项目做素材事实标注。请综合全部采样帧，只描述明确可见的"
            "主体、文字、颜色、构图、透明区域、时间变化及可能的编辑用途。素材名只能"
            "作为弱线索，视觉证据优先。若素材包含 alpha，请结合 alpha 统计判断其是"
            "叠加图形、matte、遮幅、logo、背景或其他用途；不确定时明确写入"
            "uncertainties。caption 必须简洁但信息完整。\n\n素材信息：\n"
            + json.dumps(asset, ensure_ascii=False, indent=2)
        )
    return (
        "Create a factual asset annotation for a video-editing project. Consider all "
        "sampled frames together. Describe only clearly supported subjects, visible "
        "text, colors, composition, transparency, temporal changes, and likely editing "
        "utility. Treat the filename as weak evidence and the pixels as primary evidence. "
        "When alpha statistics are present, use them to distinguish overlays, mattes, "
        "letterbox bars, logos, backgrounds, or other transparent graphics. Put unresolved "
        "issues in uncertainties. For transparent assets whose RGB content is not "
        "discernible in the supplied preview, do not infer a hidden shape, color, or "
        "logo from the filename or alpha statistics; record that limitation in "
        "uncertainties. Keep caption concise but informative.\n\nAsset metadata:\n"
        + json.dumps(asset, ensure_ascii=False, indent=2)
    )


def deterministic_audio_caption(asset: Mapping[str, Any], language: str) -> dict[str, Any]:
    metadata = asset.get("media_metadata") or {}
    analysis = asset.get("audio_analysis") or {}
    duration = metadata.get("duration_seconds")
    streams = metadata.get("streams") or []
    audio_stream = next(
        (item for item in streams if item.get("codec_type") == "audio"), {}
    )
    sample_rate = audio_stream.get("sample_rate")
    channels = audio_stream.get("channels")
    lufs = analysis.get("integrated_lufs")
    peak = analysis.get("true_peak_dbfs")
    silences = analysis.get("silence_intervals") or []
    facts = []
    if duration is not None:
        facts.append(f"duration={duration:.3f}s")
    if sample_rate:
        facts.append(f"sample_rate={sample_rate}Hz")
    if channels:
        facts.append(f"channels={channels}")
    if lufs is not None:
        facts.append(f"integrated_loudness={lufs} LUFS")
    if peak is not None:
        facts.append(f"true_peak={peak} dBFS")
    if silences:
        facts.append(f"detected_silence_intervals={len(silences)}")
    detail = ", ".join(facts) if facts else "technical signal metadata only"
    if language == "zh":
        caption = f"音频素材；现有证据仅支持信号级描述（{detail}），无法确认具体内容。"
        characteristics = detail
        uncertainty = "未向模型提供音频波形或听觉内容，不能判断语音、音乐、乐器、情绪或转写。"
    else:
        caption = (
            f"Audio asset with signal-level evidence only ({detail}); its semantic "
            "content cannot be determined."
        )
        characteristics = detail
        uncertainty = (
            "No audible content was supplied to the model, so speech, music, instruments, "
            "mood, and transcription are unknown."
        )
    return {
        "caption": caption,
        "visual_elements": [],
        "alpha_or_matte_role": None,
        "audio_characteristics": characteristics,
        "confidence": "medium",
        "uncertainties": [uncertainty],
    }


def caption_asset(
    asset: Mapping[str, Any],
    *,
    client: AssetCaptionClient,
    run_root: Path,
    work_dir: Path,
    language: str,
    caption_contract: str,
    force: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    sha = str(asset["sha256"])
    contract_id = hashlib.sha256(caption_contract.encode("utf-8")).hexdigest()[:16]
    cache_path = (
        run_root
        / "asset_cache"
        / sha
        / f"caption.{language}.{contract_id}.json"
    )
    lock_path = (
        run_root
        / "asset_cache"
        / ".locks"
        / f"{sha}.{language}.{contract_id}.lock"
    )
    with file_lock(lock_path):
        if cache_path.is_file() and not force:
            cached = read_json(cache_path)
            errors = validate_schema(cached.get("caption"), ASSET_SCHEMA)
            if (
                not errors
                and cached.get("sha256") == sha
                and cached.get("caption_contract") == caption_contract
            ):
                return {
                    **asset,
                    "caption": cached["caption"],
                    "caption_contract": caption_contract,
                    "cache_hit": True,
                }, None

        if asset["media_type"] == "audio":
            value = deterministic_audio_caption(asset, language)
            usage = None
        else:
            model_input = {
                "name": asset.get("name"),
                "media_type": asset.get("media_type"),
                "media_metadata": asset.get("media_metadata"),
            }
            images = [Path(path) for path in asset.get("samples", [])]
            value, usage = client.call(
                asset_prompt(model_input, language),
                images,
                f"asset_{sha[:16]}",
                ASSET_SCHEMA,
            )

        atomic_write_json(
            cache_path,
            {
                "schema_version": SCHEMA_VERSION,
                "sha256": sha,
                "language": language,
                "model": client.model if asset["media_type"] != "audio" else "deterministic",
                "caption_contract": caption_contract,
                "caption": value,
                "created_at": utc_now(),
            },
        )
        return {
            **asset,
            "caption": value,
            "caption_contract": caption_contract,
            "cache_hit": False,
        }, usage


def selected_case_ids(args: argparse.Namespace) -> list[str]:
    case_ids: list[str]
    if args.case_ids:
        case_ids = sorted(set(args.case_ids))
    elif args.manifest:
        rows = [
            json.loads(line)
            for line in args.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        case_ids = sorted(
            {
                str(row["case_id"])
                for row in rows
                if args.split == "all" or row.get("split") == args.split
            }
        )
    else:
        train = read_ids(args.train_ids)
        validation = read_ids(args.validation_ids)
        if args.split == "train":
            case_ids = sorted(train)
        elif args.split == "validation":
            case_ids = sorted(validation)
        else:
            case_ids = sorted(set(train) | set(validation))
    num_shards = int(getattr(args, "num_shards", 1))
    shard_index = int(getattr(args, "shard_index", 0))
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise PipelineError(
            "arguments",
            f"require num_shards>=1 and 0<=shard_index<num_shards; got "
            f"{shard_index}/{num_shards}",
        )
    return case_ids[shard_index::num_shards]


def process_case(
    case_id: str,
    *,
    args: argparse.Namespace,
    client: AssetCaptionClient,
) -> dict[str, Any]:
    case_dir, warnings = case_directory(args.data_root, case_id)
    if case_dir is None:
        raise PipelineError("discovery", f"{case_id}: {warnings}")
    work_dir = args.run_root / "work" / case_id
    work_dir.mkdir(parents=True, exist_ok=True)
    config = Config(
        train_ids=args.train_ids,
        validation_ids=args.validation_ids,
        selection_summary=args.selection_summary,
        data_root=args.data_root,
        run_root=args.run_root,
        backend="none",
        ffmpeg_timeout=args.ffmpeg_timeout,
    )
    discovered = discover_case_inputs(case_id, case_dir, work_dir, config)
    used_assets = discovered["input_manifest"]["used_assets"]
    if getattr(args, "require_assets", False) and not used_assets:
        warnings = discovered["input_manifest"].get("warnings") or []
        raise PipelineError(
            "discovery",
            f"{case_id}: resolved zero used assets; warnings={warnings[:20]}",
        )

    existing_path = work_dir / "asset_captions.json"
    existing = read_json(existing_path) if existing_path.is_file() and not args.force else []
    completed = {
        str(item["sha256"]): item
        for item in existing
        if isinstance(item, dict) and item.get("sha256")
    }
    sampled_assets: list[dict[str, Any]] = []
    usages: list[dict[str, Any]] = []
    caption_jobs: list[tuple[str, dict[str, Any], str]] = []
    for asset in used_assets:
        sha = str(asset["sha256"])
        sample_dir = work_dir / "media" / "assets" / sha
        if asset["media_type"] in {"image", "video"}:
            frame_count = 1 if asset["media_type"] == "image" else args.video_frames
            # Include the sampling contract in the directory name. Otherwise a
            # resumed run could silently reuse older 1280px frames after the
            # requested resolution is lowered.
            visual_dir = (
                sample_dir
                / f"visual_{frame_count}f_maxw{args.sample_max_width}_q2"
            )
            samples, metadata = sample_visual_media(
                Path(str(asset["source_path"])),
                visual_dir,
                str(asset["media_type"]),
                frame_count,
                config.ffmpeg_timeout,
                max_width=args.sample_max_width,
            )
            sampled = {
                **asset,
                "samples": [str(path) for path in samples],
                "media_metadata": metadata,
                "audio_analysis": None,
            }
        else:
            sampled = sample_asset(asset, sample_dir, config)
        if sampled["media_type"] in {"image", "video"}:
            contract_prefix = getattr(
                client, "caption_contract_prefix", "asset-caption-v2"
            )
            caption_contract = (
                f"{contract_prefix}:model={client.model}:"
                f"language={args.language}:frames={len(sampled.get('samples', []))}:"
                f"max_width={args.sample_max_width}:jpeg_q=2:"
                f"max_tokens={args.max_tokens}"
            )
        else:
            caption_contract = (
                f"deterministic-audio-caption-v1:language={args.language}"
            )
        sampled["caption_contract"] = caption_contract
        sampled_assets.append(sampled)
        if not args.force and should_reuse_existing_caption(
            completed.get(sha),
            sha256=sha,
            caption_contract=caption_contract,
            reuse_valid_existing=bool(
                getattr(args, "reuse_valid_existing_captions", False)
            ),
        ):
            continue
        caption_jobs.append((sha, sampled, caption_contract))

    def run_caption_job(
        job: tuple[str, dict[str, Any], str]
    ) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
        sha, sampled, caption_contract = job
        labeled, usage = caption_asset(
            sampled,
            client=client,
            run_root=args.run_root,
            work_dir=work_dir,
            language=args.language,
            caption_contract=caption_contract,
            force=args.force,
        )
        return sha, labeled, usage

    asset_workers = max(1, int(getattr(args, "asset_workers", 1)))
    if asset_workers == 1 or len(caption_jobs) <= 1:
        results = (run_caption_job(job) for job in caption_jobs)
        for sha, labeled, usage in results:
            completed[sha] = labeled
            if usage:
                usages.append(usage)
            atomic_write_json(
                existing_path, [completed[key] for key in sorted(completed)]
            )
    else:
        # Load/discover one project at a time while parallelizing only its
        # bounded sampled-asset requests. This avoids holding several large
        # Premiere project projections in memory merely to achieve API
        # concurrency.
        with ThreadPoolExecutor(
            max_workers=min(asset_workers, len(caption_jobs))
        ) as executor:
            futures = {
                executor.submit(run_caption_job, job): job[0]
                for job in caption_jobs
            }
            for future in as_completed(futures):
                sha, labeled, usage = future.result()
                completed[sha] = labeled
                if usage:
                    usages.append(usage)
                atomic_write_json(
                    existing_path, [completed[key] for key in sorted(completed)]
                )

    captions = [completed[key] for key in sorted(completed)]
    atomic_write_json(work_dir / "sampled_assets.json", sampled_assets)
    atomic_write_json(existing_path, captions)
    if usages:
        usage_path = work_dir / "caption_token_calls.json"
        previous = read_json(usage_path) if usage_path.is_file() else []
        atomic_write_json(usage_path, [*previous, *usages])
    status = {
        "schema_version": SCHEMA_VERSION,
        "case_id": case_id,
        "stage": "asset_captions_complete",
        "asset_count": len(captions),
        "visual_asset_count": sum(
            item.get("media_type") in {"image", "video"} for item in captions
        ),
        "audio_asset_count": sum(item.get("media_type") == "audio" for item in captions),
        "updated_at": utc_now(),
    }
    atomic_write_json(work_dir / "caption_status.json", status)
    return status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-ids", nargs="*", help="Explicit case IDs")
    parser.add_argument(
        "--split",
        choices=("train", "validation", "all"),
        default="all",
        help="Split used with authoritative ID files or --manifest",
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--train-ids", type=Path, default=TRAIN_IDS)
    parser.add_argument("--validation-ids", type=Path, default=VALIDATION_IDS)
    parser.add_argument("--selection-summary", type=Path, default=SELECTION_SUMMARY)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--api-url")
    parser.add_argument("--api-key-file", type=Path, default=DEFAULT_KEY_FILE)
    parser.add_argument("--model")
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Concurrent loaded cases",
    )
    parser.add_argument(
        "--asset-workers",
        type=int,
        default=1,
        help="Concurrent caption requests within one loaded case",
    )
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--retries", type=int, default=12)
    parser.add_argument("--request-timeout", type=int, default=300)
    parser.add_argument("--ffmpeg-timeout", type=int, default=180)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum completion tokens per asset caption request",
    )
    parser.add_argument(
        "--video-frames",
        type=int,
        default=5,
        help="Uniformly sampled frames sent for each video asset",
    )
    parser.add_argument(
        "--sample-max-width",
        type=int,
        default=512,
        help="Downscale visual samples to at most this width before Base64 encoding",
    )
    parser.add_argument(
        "--min-request-interval",
        type=float,
        default=0.25,
        help="Compatibility option for model-specific clients",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--reuse-valid-existing-captions",
        action="store_true",
        help=(
            "Keep schema-valid existing captions even when their model contract "
            "differs; only missing or invalid assets are sent to the current model"
        ),
    )
    return parser

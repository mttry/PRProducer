#!/usr/bin/env python3
"""Qwen3.5 LoRA single-step and autoregressive Validation60 evaluation."""

from __future__ import annotations

from prp_config import alias_path
import argparse
import copy
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from compact_v2_codec import decode_local_ids  # noqa: E402
from effect_aware_tool_metrics import (  # noqa: E402
    empty_effect_aware_raw,
    finalize_effect_aware,
    merge_effect_aware_raw,
)
from evaluate_qwen_omni_tool_call_metrics import (  # noqa: E402
    ParsedToolCall,
    build_component_semantics,
    evaluate_apply_effect_metrics,
    evaluate_clip_motion_metrics,
    evaluate_clip_opacity_metrics,
    evaluate_create_clip_metrics,
    evaluate_effect_param_keyframe_metrics,
    evaluate_effect_param_metrics,
    evaluate_ensure_effect_metrics,
    f1,
    flatten_args,
    lcs_alignment,
    maybe_parse_json,
    normalize_tool_calls,
    safe_div,
    values_equal,
)
from implicit_tool_call_bindings import complete_implicit_create_bindings  # noqa: E402
from self_forcing_dataset_utils import (  # noqa: E402
    PromptRolloutState,
    build_self_forced_row,
    compact_v2_id_map,
    decode_compact_v2_value,
    implicit_tool_call_context,
    parse_assistant_tool_calls,
    row_step_index,
)
from self_forcing_ffmpeg_observations import FFmpegSelfForcingObservationSession  # noqa: E402
from core_sequence_state_reward import REWARD_VERSION  # noqa: E402
from weighted_state_reward import REWARD_WEIGHTS  # noqa: E402


def mapped(paths: list[str]) -> list[str]:
    return [str(alias_path(path)) for path in paths]


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def assistant_text(row: dict[str, Any]) -> str:
    return str(next(message["content"] for message in row["messages"] if message["role"] == "assistant"))


def infer_request(engine: Any, config: Any, row: dict[str, Any]) -> tuple[str, str | None, int | None]:
    from prproducer.audio_caption_input import replace_audio_inputs

    prepared = replace_audio_inputs(copy.deepcopy(row))
    if hasattr(engine, "infer_row"):
        prepared["images"] = mapped(prepared.get("images", []))
        prepared["videos"] = mapped(prepared.get("videos", []))
        return engine.infer_row(prepared, config.max_tokens)
    from swift.infer_engine import InferRequest

    request = InferRequest(
        messages=[copy.deepcopy(message) for message in prepared["messages"] if message["role"] != "assistant"],
        images=mapped(prepared.get("images", [])),
        videos=mapped(prepared.get("videos", [])),
        audios=mapped(prepared.get("audios", [])),
        chat_template_kwargs=prepared.get("chat_template_kwargs", {}),
    )
    response = engine.infer([request], config)[0]
    if isinstance(response, Exception):
        raise response
    choice = response.choices[0]
    usage = getattr(response, "usage", None)
    tokens = getattr(usage, "completion_tokens", None) if usage is not None else None
    return str(choice.message.content), getattr(choice, "finish_reason", None), tokens


def make_engine(args: argparse.Namespace) -> tuple[Any, Any]:
    if args.backend == "vllm-http":
        from types import SimpleNamespace
        from prproducer.qwen35_vllm_eval_client import Qwen35VllmEvalClient

        engine = Qwen35VllmEvalClient(args.vllm_url, args.vllm_model, args.max_input_tokens)
        return engine, SimpleNamespace(max_tokens=args.max_tokens)
    import torch
    from swift.infer_engine import RequestConfig, TransformersEngine

    engine = TransformersEngine(
        str(args.model),
        adapters=[str(args.checkpoint)],
        device_map="npu:0",
        torch_dtype=torch.bfloat16,
        attn_impl="sdpa",
        max_batch_size=1,
    )
    engine.template.max_length = args.max_input_tokens
    engine.template.truncation_strategy = "raise"
    print(
        json.dumps({"event": "eval_input_limit", "maxInputTokens": args.max_input_tokens, "overlong": "skip"}),
        flush=True,
    )
    return engine, RequestConfig(max_tokens=args.max_tokens, temperature=0)


IGNORED_ID_ALIASES = {
    "clipAlias", "sequenceAlias", "projectItemAlias", "componentAlias", "sourceProjectItemAlias"
}
CURRENT_STEP_CLIP = "clip:__current_step__"
LINKED_AUDIO_CLIP = "clip:__linked_audio__"


def current_step_scoring_calls(payload: Any) -> tuple[list[ParsedToolCall], list[ParsedToolCall]]:
    """Compare observable call arguments; bind edits to this step's inserted clip.

    The insert-only Validation60 target has one create call per step and omits
    object IDs. IDs emitted by a model are not evidence of a different edit.
    Keep only the presence of a linked-audio reference, not its generated ID.
    """
    comparable: list[ParsedToolCall] = []
    for call in normalize_tool_calls(payload):
        args = copy.deepcopy(call.args) if isinstance(call.args, dict) else call.args
        if isinstance(args, dict):
            for key in IGNORED_ID_ALIASES:
                args.pop(key, None)
            if args.get("linkedAudioClipAlias"):
                args["linkedAudioClipAlias"] = LINKED_AUDIO_CLIP
            else:
                args.pop("linkedAudioClipAlias", None)
        comparable.append(ParsedToolCall(tool=call.tool, args=args))

    effect_calls = copy.deepcopy(comparable)
    for call in effect_calls:
        if isinstance(call.args, dict):
            call.args["clipAlias"] = CURRENT_STEP_CLIP
    return comparable, effect_calls


def score_prediction(record: dict[str, Any]) -> dict[str, Any]:
    metadata = record["metadata"]
    local_ids = metadata.get("localIdMap", [])
    pred_text = decode_local_ids(str(record.get("predText") or ""), local_ids)
    gt_text = decode_local_ids(str(record["gtText"]), local_ids)
    pred_payload, parse_error = maybe_parse_json(pred_text)
    gt_payload, gt_parse_error = maybe_parse_json(gt_text)
    result = {
        "sampleIndex": record["sampleIndex"],
        "metadata": metadata,
        "skippedLongInput": bool(record.get("skippedLongInput")),
        "skippedGenerationError": "generationError" in record,
        "predTokenLen": record.get("predTokenLen"),
        "finishReason": record.get("finishReason"),
        "predText": record.get("predText", ""),
        "predReasoning": record.get("predReasoning", ""),
        "gtText": record["gtText"],
    }
    if result["skippedLongInput"]:
        result.update(
            inputLengthError=record["inputLengthError"],
            parseSuccess=False,
            emptyPrediction=True,
        )
        return result
    if "generationError" in record:
        result.update(
            generationError=record["generationError"],
            parseSuccess=False,
            parseError=record["generationError"],
            emptyPrediction=True,
        )
        return result
    if gt_parse_error is not None:
        result.update(skippedGtParseError=True, gtParseError=gt_parse_error, parseSuccess=False)
        return result
    pred_calls, pred_effect_calls = current_step_scoring_calls(pred_payload)
    gt_calls, gt_effect_calls = current_step_scoring_calls(gt_payload)
    pred_tools = [call.tool for call in pred_calls]
    gt_tools = [call.tool for call in gt_calls]
    effect_raw = empty_effect_aware_raw()
    clip_alias_map = evaluate_create_clip_metrics(gt_effect_calls, pred_effect_calls, effect_raw)
    evaluate_clip_motion_metrics(gt_effect_calls, pred_effect_calls, clip_alias_map, effect_raw)
    evaluate_clip_opacity_metrics(gt_effect_calls, pred_effect_calls, clip_alias_map, effect_raw)
    evaluate_ensure_effect_metrics(gt_effect_calls, pred_effect_calls, clip_alias_map, effect_raw)
    evaluate_apply_effect_metrics(gt_effect_calls, pred_effect_calls, clip_alias_map, effect_raw)
    gt_components = build_component_semantics(gt_effect_calls)
    pred_components = build_component_semantics(pred_effect_calls, clip_alias_map)
    evaluate_effect_param_metrics(gt_effect_calls, pred_effect_calls, gt_components, pred_components, effect_raw)
    evaluate_effect_param_keyframe_metrics(
        gt_effect_calls, pred_effect_calls, gt_components, pred_components, effect_raw
    )
    alignment = lcs_alignment(gt_tools, pred_tools)
    matched_keys = exact_values = exact_calls = gt_keys_count = pred_keys_count = 0
    full_exact = parse_error is None and len(gt_calls) == len(pred_calls) == len(alignment)
    for gt_index, pred_index in alignment:
        gt_flat = flatten_args(gt_calls[gt_index].args)
        pred_flat = flatten_args(pred_calls[pred_index].args)
        gt_keys, pred_keys = set(gt_flat), set(pred_flat)
        common = gt_keys & pred_keys
        matched_keys += len(common)
        gt_keys_count += len(gt_keys)
        pred_keys_count += len(pred_keys)
        current_exact = sum(
            values_equal(gt_flat[key], pred_flat[key], abs_tol=1e-4, rel_tol=1e-3)
            for key in common
        )
        exact_values += current_exact
        call_exact = len(gt_keys) == len(pred_keys) == len(common) == current_exact
        exact_calls += int(call_exact)
        full_exact = full_exact and call_exact
    tool_precision = safe_div(len(alignment), len(pred_calls))
    tool_recall = safe_div(len(alignment), len(gt_calls))
    key_precision = safe_div(matched_keys, pred_keys_count)
    key_recall = safe_div(matched_keys, gt_keys_count)
    value_precision = safe_div(exact_values, pred_keys_count)
    value_recall = safe_div(exact_values, gt_keys_count)
    result.update(
        parseSuccess=parse_error is None,
        parseError=parse_error,
        emptyPrediction=not bool(str(record.get("predText") or "").strip()),
        toolNameExactSequence=pred_tools == gt_tools,
        toolNamePrecision=tool_precision,
        toolNameRecall=tool_recall,
        toolNameF1=f1(tool_precision, tool_recall),
        paramKeyPrecision=key_precision,
        paramKeyRecall=key_recall,
        paramKeyF1=f1(key_precision, key_recall),
        paramValuePrecision=value_precision,
        paramValueRecall=value_recall,
        paramValueF1=f1(value_precision, value_recall),
        matchedToolCount=len(alignment),
        gtToolCount=len(gt_calls),
        predToolCount=len(pred_calls),
        gtParamLeafCount=gt_keys_count,
        predParamLeafCount=pred_keys_count,
        matchedParamLeafCount=matched_keys,
        exactValueMatchCount=exact_values,
        exactParamCallCount=exact_calls,
        matchedCallCount=len(alignment),
        fullExactMatch=full_exact,
        effectAwareRaw=effect_raw,
    )
    return result


def summarize_single(scored: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    valid = [
        item for item in scored
        if not item.get("skippedLongInput")
        and not item.get("skippedGenerationError")
        and not item.get("skippedGtParseError")
    ]
    effect_raw = empty_effect_aware_raw()
    for item in valid:
        merge_effect_aware_raw(effect_raw, item.get("effectAwareRaw") or {})
    matched_tools = sum(int(item.get("matchedToolCount", 0)) for item in valid)
    gt_tools = sum(int(item.get("gtToolCount", 0)) for item in valid)
    pred_tools = sum(int(item.get("predToolCount", 0)) for item in valid)
    gt_keys = sum(int(item.get("gtParamLeafCount", 0)) for item in valid)
    pred_keys = sum(int(item.get("predParamLeafCount", 0)) for item in valid)
    matched_keys = sum(int(item.get("matchedParamLeafCount", 0)) for item in valid)
    exact_values = sum(int(item.get("exactValueMatchCount", 0)) for item in valid)
    exact_calls = sum(int(item.get("exactParamCallCount", 0)) for item in valid)
    matched_calls = sum(int(item.get("matchedCallCount", 0)) for item in valid)
    tool_precision, tool_recall = safe_div(matched_tools, pred_tools), safe_div(matched_tools, gt_tools)
    key_precision, key_recall = safe_div(matched_keys, pred_keys), safe_div(matched_keys, gt_keys)
    value_precision, value_recall = safe_div(exact_values, pred_keys), safe_div(exact_values, gt_keys)
    return {
        "jsonl": str(args.dataset),
        "adapter": str(args.checkpoint),
        "shardIndex": args.rank,
        "numShards": args.workers,
        "sampleCount": len(scored),
        "evaluatedSampleCount": len(valid),
        "skippedLongInputCount": sum(item.get("skippedLongInput", False) for item in scored),
        "skippedGenerationErrorCount": sum(item.get("skippedGenerationError", False) for item in scored),
        "skippedGtParseErrorCount": sum(item.get("skippedGtParseError", False) for item in scored),
        "parseSuccessCount": sum(item.get("parseSuccess", False) for item in valid),
        "emptyPredictionCount": sum(item.get("emptyPrediction", False) for item in valid),
        "fullExactMatchCount": sum(item.get("fullExactMatch", False) for item in valid),
        "toolExactSequenceCount": sum(item.get("toolNameExactSequence", False) for item in valid),
        "toolName": {
            "exactSequenceRate": safe_div(sum(item.get("toolNameExactSequence", False) for item in valid), len(valid)),
            "precision": tool_precision,
            "recall": tool_recall,
            "f1": f1(tool_precision, tool_recall),
            "matchedTools": matched_tools,
            "gtTools": gt_tools,
            "predTools": pred_tools,
        },
        "parameters": {
            "keyPrecision": key_precision,
            "keyRecall": key_recall,
            "keyF1": f1(key_precision, key_recall),
            "valuePrecision": value_precision,
            "valueRecall": value_recall,
            "valueF1": f1(value_precision, value_recall),
            "exactMatchedCallRate": safe_div(exact_calls, matched_calls),
            "exactMatchedCallCount": exact_calls,
            "matchedCallCount": matched_calls,
            "gtParamLeafCount": gt_keys,
            "predParamLeafCount": pred_keys,
            "matchedParamLeafCount": matched_keys,
            "exactValueMatchCount": exact_values,
        },
        "effectAwareRaw": effect_raw,
        "effectAware": finalize_effect_aware(effect_raw),
    }


def preflight(args: argparse.Namespace) -> int:
    """Validate the deployed evaluator before any model is loaded on NPU."""
    if not args.dataset.is_file():
        raise FileNotFoundError(args.dataset)
    if not (args.checkpoint / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(args.checkpoint / "adapter_model.safetensors")
    rows = load_rows(args.dataset)
    if len(rows) != 10019:
        raise ValueError(f"expected 10019 Validation60 rows, found {len(rows)}")
    cases = {str((row.get("metadata") or {}).get("case_id")) for row in rows}
    if len(cases) != 60:
        raise ValueError(f"expected 60 Validation60 cases, found {len(cases)}")
    first = rows[0]
    target = assistant_text(first)
    exact = score_prediction(
        {
            "sampleIndex": 0,
            "metadata": first["metadata"],
            "gtText": target,
            "predText": target,
            "finishReason": "preflight",
            "predTokenLen": None,
        }
    )
    if not exact.get("parseSuccess") or not exact.get("fullExactMatch"):
        raise RuntimeError("single-step exact-match metric preflight failed")
    required_weights = {
        "time": 0.25,
        "layout": 0.30,
        "relation": 0.20,
        "opacity": 0.125,
        "other_effect": 0.125,
    }
    if REWARD_WEIGHTS != required_weights:
        raise RuntimeError(f"unexpected terminal reward weights: {REWARD_WEIGHTS}")
    report = {
        "schema": "qwen35-validation60-evaluator-preflight-v1",
        "dataset": str(args.dataset),
        "checkpoint": str(args.checkpoint),
        "rows": len(rows),
        "cases": len(cases),
        "singleStepExactMatch": True,
        "terminalRewardVersion": REWARD_VERSION,
        "terminalRewardWeights": REWARD_WEIGHTS,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "preflight.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


def single_worker(args: argparse.Namespace) -> int:
    import torch
    from swift.template.base import MaxLengthError

    rows = load_rows(args.dataset)
    output_jsonl = args.output_dir / "single" / "shards" / f"shard_{args.rank}.jsonl"
    output_json = output_jsonl.with_suffix(".json")
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    seen: dict[int, dict[str, Any]] = {}
    if output_jsonl.exists():
        for line in output_jsonl.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            seen[int(record["sampleIndex"])] = record
    if args.retry_indices_json is not None:
        if args.backend != "vllm-http":
            raise ValueError("retry-indices-json requires vllm-http")
        retry_indices = set(json.loads(args.retry_indices_json.read_text(encoding="utf-8")))
        selected = sorted(retry_indices.intersection(seen))
        if selected:
            engine, config = make_engine(args)
            for index in selected:
                row = rows[index]
                record = {
                    "sampleIndex": index,
                    "metadata": row["metadata"],
                    "gtText": assistant_text(row),
                }
                started = time.monotonic()
                try:
                    content, finish_reason, tokens = infer_request(engine, config, row)
                    record.update(predText=content, finishReason=finish_reason, predTokenLen=tokens,
                                  predReasoning=getattr(engine, "last_reasoning", ""))
                except MaxLengthError as error:
                    record.update(predText="", skippedLongInput=True, inputLengthError=str(error))
                except Exception as error:  # noqa: BLE001
                    record.update(predText="", generationError=f"{type(error).__name__}: {error}")
                record["elapsedSeconds"] = time.monotonic() - started
                seen[index] = score_prediction(record)
                print(json.dumps({"mode": "single-retry", "rank": args.rank, "sampleIndex": index,
                                  "error": record.get("generationError")}, ensure_ascii=False), flush=True)
            temporary_jsonl = output_jsonl.with_name(f".{output_jsonl.name}.retry-{os.getpid()}.tmp")
            temporary_jsonl.write_text(
                "".join(json.dumps(seen[index], ensure_ascii=False) + "\n" for index in sorted(seen)),
                encoding="utf-8",
            )
            os.replace(temporary_jsonl, output_jsonl)
            temporary_json = output_json.with_name(f".{output_json.name}.retry-{os.getpid()}.tmp")
            temporary_json.write_text(
                json.dumps(summarize_single(list(seen.values()), args), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary_json, output_json)
        return 0
    known_indices = set(seen)
    if args.backend == "vllm-http":
        # A resumed run may use a different number of HTTP clients. Keep the
        # original shard ownership, but do not request completed rows again.
        for shard in output_jsonl.parent.glob("shard_*.jsonl"):
            if shard == output_jsonl:
                continue
            with shard.open(encoding="utf-8") as stream:
                for line in stream:
                    known_indices.add(int(json.loads(line)["sampleIndex"]))
    engine, config = make_engine(args)
    with output_jsonl.open("a", encoding="utf-8") as handle:
        for index in range(args.rank, len(rows), args.workers):
            if index in known_indices:
                continue
            row = rows[index]
            started = time.monotonic()
            record = {
                "sampleIndex": index,
                "metadata": row["metadata"],
                "gtText": assistant_text(row),
            }
            try:
                content, finish_reason, tokens = infer_request(engine, config, row)
                record.update(predText=content, finishReason=finish_reason, predTokenLen=tokens,
                              predReasoning=getattr(engine, "last_reasoning", ""))
            except MaxLengthError as error:
                record.update(predText="", skippedLongInput=True, inputLengthError=str(error))
            except Exception as error:  # noqa: BLE001
                record.update(predText="", generationError=f"{type(error).__name__}: {error}")
            record["elapsedSeconds"] = time.monotonic() - started
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            seen[index] = record
            known_indices.add(index)
            print(
                json.dumps(
                    {
                        "mode": "single",
                        "rank": args.rank,
                        "sampleIndex": index,
                        "elapsedSeconds": record["elapsedSeconds"],
                        "error": record.get("generationError"),
                        "skippedLongInput": record.get("skippedLongInput", False),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if args.backend == "transformers":
                torch.npu.empty_cache()
    scored = [score_prediction(seen[index]) for index in sorted(seen)]
    output_jsonl.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in scored),
        encoding="utf-8",
    )
    output_json.write_text(
        json.dumps(summarize_single(scored, args), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


def trajectory_id(row: dict[str, Any]) -> str:
    metadata = row.get("metadata") or {}
    value = metadata.get("self_forcing_trajectory_id")
    if not isinstance(value, str) or not value:
        raise ValueError(f"missing self_forcing_trajectory_id: {metadata}")
    return value


def multi_worker(args: argparse.Namespace) -> int:
    import torch
    from swift.template.base import MaxLengthError

    shard = args.source_dir / "source_shards" / f"shard_{args.rank:02d}.jsonl"
    rows = load_rows(shard)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[trajectory_id(row)].append(row)
    for values in groups.values():
        values.sort(key=row_step_index)
    rollout_dir = args.output_dir / "rollout"
    output_jsonl = rollout_dir / f"shard_{args.rank:02d}.jsonl"
    skipped_dir = rollout_dir / "skipped_long_input"
    skipped_dir.mkdir(parents=True, exist_ok=True)
    skipped_jsonl = skipped_dir / f"shard_{args.rank:02d}.jsonl"
    ffmpeg_root = rollout_dir / "ffmpeg" / f"shard_{args.rank:02d}"
    rollout_dir.mkdir(parents=True, exist_ok=True)
    engine, config = make_engine(args)
    session = FFmpegSelfForcingObservationSession(
        state_root=args.state_root,
        media_root=args.media_root,
        output_root=ffmpeg_root,
        width=640,
        fps=15,
        training_profile=True,
        render_timeout_seconds=args.render_timeout,
    )
    records = 0
    with output_jsonl.open("w", encoding="utf-8") as handle, skipped_jsonl.open("w", encoding="utf-8") as skipped_handle:
        for item_id, trajectory_rows in sorted(groups.items()):
            first_metadata = trajectory_rows[0]["metadata"]
            case_id = str(first_metadata["case_id"])
            sequence_alias = str(first_metadata["self_forcing_sequence_alias"])
            session.start_trajectory(
                case_id=case_id, trajectory_id=item_id, sequence_alias=sequence_alias
            )
            if session.environment is None:
                raise RuntimeError(session.initialization_error)
            rollout_state = PromptRolloutState()
            trajectory_records: list[dict[str, Any]] = []
            for ordinal, row in enumerate(trajectory_rows):
                override, omit_current, state_source = session.prompt_policy()
                forced, gt_project_state = build_self_forced_row(
                    row,
                    rollout_state,
                    [],
                    replace_project_state=True,
                    include_rollout_history=False,
                    max_history_steps=0,
                    omit_current_render=omit_current,
                    current_render_override=override,
                )
                started = time.monotonic()
                content = ""
                finish_reason = None
                generation_error = None
                try:
                    content, finish_reason, _tokens = infer_request(engine, config, forced)
                    calls, parse_error = parse_assistant_tool_calls(content)
                except MaxLengthError as error:
                    skipped = {
                        "trajectoryId": item_id,
                        "caseId": case_id,
                        "sequenceAlias": sequence_alias,
                        "sourceSteps": len(trajectory_rows),
                        "firstOverlongOrdinal": ordinal,
                        "firstOverlongStepIndex": row_step_index(row),
                        "maxInputTokens": args.max_input_tokens,
                        "inputLengthError": str(error),
                    }
                    skipped_handle.write(json.dumps(skipped, ensure_ascii=False) + "\n")
                    skipped_handle.flush()
                    print(json.dumps({"mode": "multi", "rank": args.rank, "skippedLongSequence": skipped}, ensure_ascii=False), flush=True)
                    if args.backend == "transformers":
                        torch.npu.empty_cache()
                    break
                except Exception as error:  # noqa: BLE001
                    calls, parse_error = [], f"{type(error).__name__}: {error}"
                    generation_error = parse_error
                calls = decode_compact_v2_value(calls or [], compact_v2_id_map(forced))
                default_sequence, source_asset = implicit_tool_call_context(forced)
                calls = complete_implicit_create_bindings(
                    calls,
                    default_sequence_alias=default_sequence,
                    default_project_item_alias=source_asset,
                    existing_clip_aliases=rollout_state.clip_alias_to_sequence,
                    bind_insert_to_new_clip=True,
                )
                rollout_state.apply_tool_calls(
                    calls,
                    gt_project_state=gt_project_state,
                    default_sequence_alias=default_sequence,
                    default_project_item_alias=source_asset,
                )
                try:
                    transition = session.step(
                        calls,
                        source_step_index=row_step_index(row),
                        default_sequence_alias=default_sequence,
                        render_observation=ordinal < len(trajectory_rows) - 1,
                    )
                except Exception as error:
                    # Retain the actual prediction before surfacing execution
                    # failures; completed-trajectory output cannot contain it yet.
                    failure_dir = rollout_dir / "execution_failures"
                    failure_dir.mkdir(parents=True, exist_ok=True)
                    failure_path = failure_dir / f"rank_{args.rank:02d}.json"
                    failure_path.write_text(json.dumps({
                        "trajectoryId": item_id,
                        "stepIndex": row_step_index(row),
                        "predText": content,
                        "parsedJson": {"ToolCalls": calls},
                        "error": f"{type(error).__name__}: {error}",
                    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    raise
                record = {
                    "metadata": forced["metadata"],
                    "rolloutSource": "model_rollout" if parse_error is None else "model_rollout_invalid_noop",
                    "rolloutError": parse_error,
                    "predText": content,
                    "predReasoning": getattr(engine, "last_reasoning", ""),
                    "parsedJson": {"ToolCalls": calls} if parse_error is None else None,
                    "finishReason": finish_reason,
                    "generationError": generation_error,
                    "stateVideoSource": state_source,
                    "transition": transition,
                    "elapsedSeconds": time.monotonic() - started,
                }
                trajectory_records.append(record)
                print(
                    json.dumps(
                        {
                            "mode": "multi",
                            "rank": args.rank,
                            "trajectory": item_id,
                            "step": row_step_index(row),
                            "parseError": parse_error,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                if args.backend == "transformers":
                    torch.npu.empty_cache()
            else:
                for record in trajectory_records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                records += len(trajectory_records)
    (ffmpeg_root / "summary.json").write_text(
        json.dumps({**session.summary(), "records": records}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


def launch(args: argparse.Namespace, worker_mode: str) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    children = []
    for rank in range(args.workers):
        log_dir = args.output_dir / ("single/logs" if worker_mode == "single-worker" else "rollout/logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        log = (log_dir / f"rank_{rank:02d}.log").open("a", encoding="utf-8")
        env = dict(
            os.environ,
            ASCEND_RT_VISIBLE_DEVICES=str(rank),
            ASCEND_VISIBLE_DEVICES=str(rank),
        )
        command = [
            sys.executable,
            __file__,
            "--mode",
            worker_mode,
            "--rank",
            str(rank),
            "--workers",
            str(args.workers),
            "--dataset",
            str(args.dataset),
            "--checkpoint",
            str(args.checkpoint),
            "--model",
            str(args.model),
            "--output-dir",
            str(args.output_dir),
            "--source-dir",
            str(args.source_dir),
            "--state-root",
            str(args.state_root),
            "--media-root",
            str(args.media_root),
            "--max-tokens",
            str(args.max_tokens),
            "--max-input-tokens",
            str(args.max_input_tokens),
            "--render-timeout",
            str(args.render_timeout),
            "--backend",
            args.backend,
            "--vllm-url",
            args.vllm_url,
            "--vllm-model",
            args.vllm_model,
        ]
        if args.retry_indices_json is not None:
            command.extend(("--retry-indices-json", str(args.retry_indices_json)))
        children.append((subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT), log))
    codes = []
    for child, log in children:
        codes.append(child.wait())
        log.close()
    completion = {"mode": worker_mode, "workers": args.workers, "exitCodes": codes}
    path = args.output_dir / ("single/completion.json" if worker_mode == "single-worker" else "rollout/completion.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(completion, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(completion), flush=True)
    return 1 if any(codes) else 0


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("preflight", "single-launch", "single-worker", "multi-launch", "multi-worker"),
        required=True,
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path(os.environ.get("PRPRODUCER_EDITOR_BASE_MODEL", "Qwen/Qwen3.5-9B")))
    parser.add_argument("--source-dir", type=Path, default=root / "unused-source")
    parser.add_argument("--state-root", type=Path, default=Path(os.environ.get("PRPRODUCER_CREATIVEPR_ROOT", "data/creativepr")))
    parser.add_argument(
        "--media-root", type=Path, default=Path(os.environ.get("PRPRODUCER_CREATIVEPR_SOURCE_ROOT", "data/creativepr_sources"))
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-input-tokens", type=int, default=20000)
    parser.add_argument("--backend", choices=("transformers", "vllm-http"), default="transformers")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8035")
    parser.add_argument("--vllm-model", default="qwen3.5-9b")
    parser.add_argument("--retry-indices-json", type=Path)
    parser.add_argument("--render-timeout", type=float, default=60.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers < 1 or not 0 <= args.rank < args.workers:
        raise ValueError("invalid workers/rank")
    if args.max_input_tokens < 1:
        raise ValueError("max-input-tokens must be positive")
    if args.mode == "preflight":
        return preflight(args)
    if args.mode == "single-worker":
        return single_worker(args)
    if args.mode == "multi-worker":
        return multi_worker(args)
    return launch(args, "single-worker" if args.mode == "single-launch" else "multi-worker")


if __name__ == "__main__":
    raise SystemExit(main())

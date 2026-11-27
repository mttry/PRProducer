"""Worker-local vLLM/FFmpeg orchestration using existing exported step rows.

No new prompt or semantic-plan schema; no SSH or Premiere runtime.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace


def load_steps(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("No step inputs")
    for row in rows:
        row["messages"] = [m for m in row["messages"] if m["role"] != "assistant"]
    return rows


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def run(args: argparse.Namespace) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from prproducer.evaluate_qwen35_validation60 import infer_request
    from prproducer.qwen35_vllm_eval_client import Qwen35VllmEvalClient
    from ffmpeg_online_rl_env import FFmpegOnlineRLConfig, FFmpegOnlineRLEnvironment
    from implicit_tool_call_bindings import complete_implicit_create_bindings
    from self_forcing_dataset_utils import (
        PromptRolloutState, build_self_forced_row, compact_v2_id_map,
        decode_compact_v2_value, implicit_tool_call_context, parse_assistant_tool_calls,
    )

    rows = load_steps(args.rows)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    template = json.loads(args.state_json.read_text())
    config = FFmpegOnlineRLConfig(
        state_json=args.state_json, sequence=args.sequence, media_root=args.media_root,
        output_dir=args.output_dir, width=args.width, height=args.height, fps=args.fps,
        full_duration=True, preserve_non_target_sequences=True, prune_render_state=True,
    )
    env = FFmpegOnlineRLEnvironment(config, empty=True, template_state=template)
    prompt_state = PromptRolloutState()
    client = Qwen35VllmEvalClient("http://127.0.0.1:8035", "qwen3.5-9b", 11000)
    request_config = SimpleNamespace(max_tokens=4096)
    manifest = {"host": socket.gethostname(), "pid": os.getpid(),
                "backend": "vllm-http+ffmpeg", "sequence": args.sequence, "steps": []}
    observation = None
    try:
        for ordinal, row in enumerate(rows):
            step_dir = args.output_dir / f"step_{ordinal + 1:04d}"
            step_dir.mkdir()
            forced, source_state = build_self_forced_row(
                row, prompt_state, [], replace_project_state=True,
                include_rollout_history=False, max_history_steps=0,
                omit_current_render=observation is None,
                current_render_override=str(observation) if observation else None,
            )
            if forced["metadata"]["self_forcing"]["projectStateParseError"]:
                raise ValueError("Invalid project state in step input")
            sequence, asset = implicit_tool_call_context(forced)
            if sequence != args.sequence:
                raise ValueError(f"Step targets {sequence!r}, expected {args.sequence!r}")
            save(step_dir / "input.json", forced)
            content, finish, tokens = infer_request(client, request_config, forced)
            save(step_dir / "model_output.json", {
                "content": content, "reasoning": client.last_reasoning,
                "finishReason": finish, "completionTokens": tokens,
            })
            calls, error = parse_assistant_tool_calls(content)
            if error:
                raise ValueError(f"Step {ordinal + 1}: {error}")
            calls = decode_compact_v2_value(calls, compact_v2_id_map(forced))
            calls = complete_implicit_create_bindings(
                calls, default_sequence_alias=sequence, default_project_item_alias=asset,
                existing_clip_aliases=env.state.clips_by_alias, bind_insert_to_new_clip=True,
            )
            save(step_dir / "tool_calls.json", calls)
            applied, ignored = env.state.apply_calls(calls, default_sequence=sequence)
            if ignored:
                raise ValueError(f"Step {ordinal + 1}: {ignored} calls not applied; "
                                 f"{env.state.ignored_reasons}")
            prompt_state.apply_tool_calls(
                calls, gt_project_state=source_state, default_sequence_alias=sequence,
                default_project_item_alias=asset,
            )
            state_path = env._write_state(step_dir, args.sequence)
            render_sequence = env.state.sequences_by_alias[sequence]["name"]
            observation, _ = env._render(state_path, step_dir, render_sequence)
            entry = {"step": ordinal + 1, "host": socket.gethostname(),
                     "input": str(step_dir / "input.json"), "state": str(state_path),
                     "output": str(step_dir / "model_output.json"),
                     "video": str(observation), "applied": applied}
            manifest["steps"].append(entry)
            save(args.output_dir / "run_manifest.json", manifest)
            print(json.dumps(entry), flush=True)
        manifest.update(status="complete", final_video=str(observation))
        save(args.output_dir / "final_state.json", env.state.state)
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        save(args.output_dir / "run_manifest.json", manifest)
        raise
    save(args.output_dir / "run_manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--state-json", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    # Do not silently change the plan's render specifications.
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--fps", type=float, required=True)
    args = parser.parse_args()
    if min(args.width, args.height, args.fps) <= 0:
        parser.error("Render dimensions and fps must be positive")
    print(json.dumps(run(args), ensure_ascii=False))


if __name__ == "__main__":
    main()

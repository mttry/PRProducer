#!/usr/bin/env python3
"""FFmpeg state-video sessions for multi-trajectory self-forcing rollout."""

from __future__ import annotations

import hashlib
import json
import re
import signal
import time
from pathlib import Path
from typing import Any

from ffmpeg_online_rl_env import FFmpegOnlineRLConfig, FFmpegOnlineRLEnvironment


def resolve_case_state_json(state_root: Path, case_id: str) -> Path:
    reverse_dir = state_root / f"{case_id}_training_dataset" / "pipeline" / "reverse"
    if not reverse_dir.is_dir():
        raise FileNotFoundError(f"missing reverse state directory: {reverse_dir}")
    # The exported project state is normally the sole simple <project>.json
    # file.  Derived files such as *.training_clean.forward_steps.json can be
    # many gigabytes; parsing every JSON merely to identify the project state
    # makes online environment initialization unnecessarily expensive.
    simple_candidates = sorted(
        candidate
        for candidate in reverse_dir.glob("*.json")
        if "." not in candidate.stem
        and candidate.stem
        not in {"reverse_pipeline_manifest", "headless_compose_manifest", "headless_compose_result"}
    )
    if len(simple_candidates) == 1:
        return simple_candidates[0]
    matches: list[Path] = []
    for candidate in sorted(reverse_dir.glob("*.json")):
        if candidate.stat().st_size > 512 * 1024 * 1024:
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        project = payload.get("project") if isinstance(payload, dict) else None
        if isinstance(project, dict) and isinstance(project.get("sequences"), list):
            matches.append(candidate)
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one exported Premiere state for case {case_id}, "
            f"found {[str(path) for path in matches]}"
        )
    return matches[0]


def safe_trajectory_dir_name(case_id: str, trajectory_id: str) -> str:
    readable = re.sub(r"[^A-Za-z0-9_.-]+", "_", trajectory_id).strip("_")[:96]
    digest = hashlib.sha1(trajectory_id.encode("utf-8")).hexdigest()[:10]
    return f"{case_id}__{readable}__{digest}"


class FFmpegSelfForcingObservationSession:
    """Maintain one renderable predicted state while trajectories are sequential."""

    def __init__(
        self,
        *,
        state_root: Path,
        media_root: Path,
        output_root: Path,
        width: int = 640,
        fps: float = 15.0,
        training_profile: bool = True,
        render_timeout_seconds: float = 60.0,
    ) -> None:
        self.state_root = state_root
        self.media_root = media_root
        self.output_root = output_root
        self.width = width
        self.fps = fps
        self.training_profile = training_profile
        self.render_timeout_seconds = float(render_timeout_seconds)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.environment: FFmpegOnlineRLEnvironment | None = None
        self.trajectory_id: str | None = None
        self.case_id: str | None = None
        self.sequence_alias: str | None = None
        self.initialization_error: str | None = None
        self.current_observation: Path | None = None
        self.current_source = "empty_predicted_state"
        self.render_attempts = 0
        self.render_successes = 0
        self.render_failures = 0
        self.render_skipped_final_steps = 0
        self.render_elapsed_seconds = 0.0
        self.prompt_source_counts: dict[str, int] = {}
        self.trajectory_count = 0
        self.failure_examples: list[dict[str, Any]] = []

    def start_trajectory(self, *, case_id: str, trajectory_id: str, sequence_alias: str) -> None:
        self.trajectory_count += 1
        self.trajectory_id = trajectory_id
        self.case_id = case_id
        self.sequence_alias = sequence_alias
        self.environment = None
        self.initialization_error = None
        self.current_observation = None
        self.current_source = "empty_predicted_state"
        try:
            state_json = resolve_case_state_json(self.state_root, case_id)
            renderer_selector = sequence_alias.rsplit(":", 1)[-1]
            config = FFmpegOnlineRLConfig(
                state_json=state_json,
                sequence=renderer_selector,
                media_root=self.media_root / case_id,
                output_dir=self.output_root
                / safe_trajectory_dir_name(case_id, trajectory_id),
                width=self.width,
                fps=self.fps,
                preset="veryfast",
                training_profile=self.training_profile,
                preserve_non_target_sequences=True,
                prune_render_state=True,
            )
            self.environment = FFmpegOnlineRLEnvironment(config, empty=True)
        except Exception as error:  # noqa: BLE001
            self.initialization_error = f"{type(error).__name__}: {error}"

    def prompt_policy(self) -> tuple[str | None, bool, str]:
        source = self.current_source
        self.prompt_source_counts[source] = self.prompt_source_counts.get(source, 0) + 1
        if source == "ffmpeg_predicted_state" and self.current_observation is not None:
            return str(self.current_observation), False, source
        if source == "gt_fallback_after_ffmpeg_failure":
            return None, False, source
        return None, True, "empty_predicted_state"

    def step(
        self,
        calls: list[dict[str, Any]],
        *,
        source_step_index: int,
        default_sequence_alias: str | None,
        render_observation: bool = True,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if render_observation:
            self.render_attempts += 1
        else:
            self.render_skipped_final_steps += 1
        if self.environment is None:
            transition = {
                "observationVideo": None,
                "renderError": self.initialization_error or "online renderer was not initialized",
                "elapsedSeconds": 0.0,
            }
        else:
            previous_handler = signal.getsignal(signal.SIGALRM)

            def render_timeout_handler(_signum: int, _frame: Any) -> None:
                raise TimeoutError(
                    f"FFmpeg observation exceeded {self.render_timeout_seconds:g} seconds"
                )

            signal.signal(signal.SIGALRM, render_timeout_handler)
            if render_observation and self.render_timeout_seconds > 0:
                signal.setitimer(signal.ITIMER_REAL, self.render_timeout_seconds)
            try:
                try:
                    transition = self.environment.step(
                        {"toolCalls": calls},
                        sequence=self.environment.config.sequence,
                        default_sequence_alias=default_sequence_alias or self.sequence_alias,
                        compute_legacy_reward=False,
                        render_observation=render_observation,
                    )
                except TimeoutError as error:
                    transition = {
                        "observationVideo": None,
                        "renderError": f"TimeoutError: {error}",
                        "elapsedSeconds": self.render_timeout_seconds,
                    }
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                signal.signal(signal.SIGALRM, previous_handler)
        transition.update(
            {
                "caseId": self.case_id,
                "trajectoryId": self.trajectory_id,
                "sourceStepIndex": source_step_index,
            }
        )
        elapsed = time.perf_counter() - started
        self.render_elapsed_seconds += elapsed
        if not render_observation:
            return transition
        observation = transition.get("observationVideo")
        if isinstance(observation, str) and observation and not transition.get("renderError"):
            self.render_successes += 1
            self.current_observation = Path(observation)
            self.current_source = "ffmpeg_predicted_state"
        else:
            self.render_failures += 1
            self.current_observation = None
            self.current_source = "gt_fallback_after_ffmpeg_failure"
            if len(self.failure_examples) < 100:
                self.failure_examples.append(
                    {
                        "caseId": self.case_id,
                        "trajectoryId": self.trajectory_id,
                        "sourceStepIndex": source_step_index,
                        "error": transition.get("renderError") or "missing observation video",
                    }
                )
        return transition

    def summary(self) -> dict[str, Any]:
        failure_rate = self.render_failures / self.render_attempts if self.render_attempts else 0.0
        return {
            "schema": "self-forcing-ffmpeg-observation-summary-v1",
            "stateVideoPolicy": "ffmpeg_predicted_state_gt_fallback",
            "trajectoryCount": self.trajectory_count,
            "renderAttempts": self.render_attempts,
            "renderSuccesses": self.render_successes,
            "renderFailures": self.render_failures,
            "renderSkippedFinalSteps": self.render_skipped_final_steps,
            "renderFailureRate": failure_rate,
            "renderElapsedSeconds": round(self.render_elapsed_seconds, 3),
            "meanRenderSeconds": (
                round(self.render_elapsed_seconds / self.render_attempts, 4)
                if self.render_attempts
                else 0.0
            ),
            "renderTimeoutSeconds": self.render_timeout_seconds,
            "promptStateVideoSourceCounts": dict(sorted(self.prompt_source_counts.items())),
            "failureExamples": self.failure_examples,
        }

    def write_summary(self, path: Path) -> dict[str, Any]:
        payload = self.summary()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return payload

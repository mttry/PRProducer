#!/usr/bin/env python3
"""Compare terminal states from two or more online core-sequence rollouts."""

from __future__ import annotations

from prp_config import alias_path
import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from v2_geometry_scoring import resolve_state_for_scoring
from core_sequence_state_reward import (
    _component_name,
    _properties,
    find_sequence,
    match_clips,
    score_core_sequence_states,
    sequence_clips,
)


METRICS = ("reward", "layout", "time", "relation", "opacity", "effect")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--core-tsv",
        type=Path,
        default=root
        / "sequence_core_analysis/validation60_v2_20260805_r2/core_sequences_v2.tsv",
    )
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="LABEL=RUN_DIR",
        help="Online rollout run; repeat for every model being compared.",
    )
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument(
        "--media-root",
        type=Path,
        default=Path(os.environ.get('PRPRODUCER_CREATIVEPR_SOURCE_ROOT', 'data/creativepr_sources')),
        help="Rollout media root (case media is <root>/<case_id>); resolves v2 sizes to Scale",
    )
    parser.add_argument(
        "--skip-long-input-dir",
        type=Path,
        action="append",
        help="Skipped-trajectory directory; repeat to exclude the union across compared runs.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--csv-output",
        type=Path,
        help="Optional flat per-trajectory CSV for spreadsheet inspection.",
    )
    return parser.parse_args()


def parse_run(value: str) -> tuple[str, Path]:
    label, separator, path = value.partition("=")
    if not separator or not label or not path:
        raise ValueError(f"invalid --run {value!r}; expected LABEL=RUN_DIR")
    return label, Path(path).expanduser().resolve()


def load_core_rows(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    result = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            node = str(row["sequence_alias"]).rsplit(":", 1)[-1]
            result[(str(row["case_id"]), node)] = row
    return result


def resolve_state_path(value: str) -> Path:
    """Resolve the shared dataset path on either controller or worker mounts."""
    path = Path(value)
    if path.is_file():
        return path
    controller_prefix = ''
    if value.startswith(controller_prefix):
        worker_path = alias_path(value)
        if worker_path.is_file():
            return worker_path
    raise FileNotFoundError(path)


def discover_terminals(run_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    result = {}
    root = run_dir / "rollout/ffmpeg"
    for trajectory in sorted(root.glob("shard_*/*/trajectory.jsonl")):
        with trajectory.open(encoding="utf-8") as handle:
            first = json.loads(next(handle))
        sequence = str(first["sequence"]).rsplit(":", 1)[-1]
        case_id = trajectory.parent.name.split("__", 1)[0]
        states = sorted(trajectory.parent.glob("step_*/state.json"))
        if not states:
            continue
        result[(case_id, sequence)] = {
            "state": states[-1],
            "steps": len(states),
            "trajectory": trajectory,
        }
    return result


def load_skipped_long_input_keys(path: Path | None) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    if path is None:
        return keys
    for shard in sorted(path.glob("shard_*.jsonl")):
        with shard.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                key = (str(record["caseId"]), str(record["sequenceAlias"]).rsplit(":", 1)[-1])
                if key in keys:
                    raise ValueError(f"duplicate skipped long-input sequence: {key}")
                keys.add(key)
    return keys


def number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def indexed_property(component: dict[str, Any] | None, index: int) -> dict[str, Any] | None:
    if not component:
        return None
    for prop in _properties(component):
        try:
            if int(prop.get("index")) == index:
                return prop
        except (TypeError, ValueError):
            continue
    return None


def component(clip: Any, match_name: str) -> dict[str, Any] | None:
    target = match_name.casefold()
    for item in clip.components:
        if _component_name(item).casefold() == target:
            return item
    return None


def pair(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    return number(value[0]), number(value[1])


def is_nondefault_motion(item: dict[str, Any]) -> bool:
    for prop in _properties(item):
        if prop.get("keyframes"):
            return True
        try:
            index = int(prop.get("index"))
        except (TypeError, ValueError):
            continue
        value = prop.get("value")
        if index in (0, 5):
            xy = pair(value)
            if xy and (abs(xy[0] - 0.5) > 1e-6 or abs(xy[1] - 0.5) > 1e-6):
                return True
        elif index in (1, 2) and abs(number(value) - 100.0) > 1e-6:
            return True
        elif index == 4 and abs(number(value)) > 1e-6:
            return True
        elif index in (7, 8, 9, 10) and abs(number(value)) > 1e-6:
            return True
    return False


def state_tendency_counts(clips: Iterable[Any]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for clip in clips:
        counts["clips"] += 1
        motion = component(clip, "AE.ADBE Motion")
        if motion:
            counts["motionComponents"] += 1
            if is_nondefault_motion(motion):
                counts["motionNondefaultClips"] += 1
            if any(prop.get("keyframes") for prop in _properties(motion)):
                counts["motionKeyframedClips"] += 1
        opacity = component(clip, "AE.ADBE Opacity")
        if opacity:
            counts["opacityComponents"] += 1
            opacity_prop = indexed_property(opacity, 0)
            blend_prop = indexed_property(opacity, 1)
            if opacity_prop and abs(number(opacity_prop.get("value"), 100.0) - 100.0) > 1e-6:
                counts["opacityNondefaultClips"] += 1
            if opacity_prop and opacity_prop.get("keyframes"):
                counts["opacityKeyframedClips"] += 1
            try:
                blend = int(blend_prop.get("value")) if blend_prop else None
            except (TypeError, ValueError):
                blend = None
            if blend == 18:
                counts["blendNormalClips"] += 1
            elif blend is None:
                counts["blendMalformedClips"] += 1
            else:
                counts["blendNonNormalClips"] += 1
        if any(
            prop.get("keyframes")
            for item in clip.components
            if _component_name(item).casefold()
            not in {"ae.adbe motion", "ae.adbe opacity"}
            for prop in _properties(item)
        ):
            counts["otherEffectKeyframedClips"] += 1
    return counts


def source_identity(clip: Any) -> str:
    if clip.source_node_id:
        return f"node:{clip.source_node_id}"
    return f"name:{(clip.source_name or clip.name).strip().casefold()}"


def cross_media_counts(gt_clips: list[Any], pred_clips: list[Any]) -> Counter[str]:
    gt: dict[str, Counter[str]] = defaultdict(Counter)
    pred: dict[str, Counter[str]] = defaultdict(Counter)
    for clip in gt_clips:
        gt[source_identity(clip)][clip.track_type] += 1
    for clip in pred_clips:
        pred[source_identity(clip)][clip.track_type] += 1
    result: Counter[str] = Counter()
    for identity in set(gt) | set(pred):
        gt_video, gt_audio = gt[identity]["video"], gt[identity]["audio"]
        pred_video, pred_audio = pred[identity]["video"], pred[identity]["audio"]
        result["videoToAudio"] += min(
            max(gt_video - pred_video, 0), max(pred_audio - gt_audio, 0)
        )
        result["audioToVideo"] += min(
            max(gt_audio - pred_audio, 0), max(pred_video - gt_video, 0)
        )
    if result["videoToAudio"] or result["audioToVideo"]:
        result["affectedTrajectories"] = 1
    return result


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "std": None, "median": None}
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        position = (len(ordered) - 1) * fraction
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return ordered[lower]
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values),
        "min": ordered[0],
        "p10": percentile(0.10),
        "median": percentile(0.50),
        "p90": percentile(0.90),
        "max": ordered[-1],
    }


def tendency_summary(counts: Counter[str]) -> dict[str, Any]:
    result = dict(counts)
    motion = counts["motionComponents"]
    opacity = counts["opacityComponents"]
    result.update(
        {
            "motionNondefaultRate": counts["motionNondefaultClips"] / motion if motion else None,
            "motionKeyframedRate": counts["motionKeyframedClips"] / motion if motion else None,
            "opacityNondefaultRate": counts["opacityNondefaultClips"] / opacity if opacity else None,
            "opacityKeyframedRate": counts["opacityKeyframedClips"] / opacity if opacity else None,
            "blendNonNormalRate": counts["blendNonNormalClips"] / opacity if opacity else None,
            "blendNormalRate": counts["blendNormalClips"] / opacity if opacity else None,
        }
    )
    return result


def main() -> int:
    args = parse_args()
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    runs = dict(parse_run(value) for value in args.run)
    if len(runs) != len(args.run):
        raise ValueError("run labels must be unique")
    core_rows = load_core_rows(args.core_tsv)
    skipped_keys: set[tuple[str, str]] = set()
    for skipped_dir in args.skip_long_input_dir or []:
        skipped_keys.update(load_skipped_long_input_keys(skipped_dir))
    terminals = {
        label: {key: value for key, value in discover_terminals(path).items() if key not in skipped_keys}
        for label, path in runs.items()
    }
    keys = sorted(set.intersection(*(set(items) for items in terminals.values())))
    missing_core = [key for key in keys if key not in core_rows]
    if missing_core:
        raise KeyError(f"{len(missing_core)} trajectories are absent from core TSV")

    grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key in keys:
        grouped[core_rows[key]["state_json"]].append(key)

    per_trajectory = []
    metric_values = {label: {name: [] for name in METRICS} for label in runs}
    tendency = {"ground_truth": Counter(), **{label: Counter() for label in runs}}
    cross_media = {label: Counter() for label in runs}
    clip_counts = {label: Counter() for label in runs}

    for gt_path, group in grouped.items():
        gt_state = json.loads(resolve_state_path(gt_path).read_text(encoding="utf-8"))
        for key in group:
            case_id, sequence = key
            row = core_rows[key]
            gt_sequence = find_sequence(gt_state, sequence)
            gt_clips = sequence_clips(gt_sequence)
            tendency["ground_truth"].update(state_tendency_counts(gt_clips))
            record: dict[str, Any] = {
                "caseId": case_id,
                "sequenceAlias": f"sequence:{sequence}",
                "sequenceName": row["core_sequence"],
                "models": {},
            }
            for label in runs:
                terminal = terminals[label][key]
                pred_state = json.loads(terminal["state"].read_text(encoding="utf-8"))
                # v2 rollouts store sizes; resolve them to Scale like the renderer does.
                pred_state, _v2_report = resolve_state_for_scoring(
                    pred_state, args.media_root / case_id if args.media_root else None)
                details = score_core_sequence_states(
                    pred_state, gt_state, sequence, fps=args.fps
                )
                pred_clips = sequence_clips(find_sequence(pred_state, sequence))
                tendency[label].update(state_tendency_counts(pred_clips))
                cross_media[label].update(cross_media_counts(gt_clips, pred_clips))
                clip_counts[label].update(details["counts"])
                values = {"reward": float(details["reward"])}
                values.update(
                    {
                        name: float(details["scores"][name])
                        if name in details["scores"]
                        else None
                        for name in METRICS
                        if name != "reward"
                    }
                )
                for name, value in values.items():
                    if value is not None:
                        metric_values[label][name].append(value)
                record["models"][label] = {
                    "steps": terminal["steps"],
                    "terminalState": str(terminal["state"]),
                    "metrics": values,
                    "counts": details["counts"],
                    "videoToAudio": cross_media_counts(gt_clips, pred_clips)["videoToAudio"],
                    "audioToVideo": cross_media_counts(gt_clips, pred_clips)["audioToVideo"],
                }
            per_trajectory.append(record)

    summaries = {}
    for label in runs:
        summaries[label] = {
            "runDir": str(runs[label]),
            "trajectoryCount": len(keys),
            "skippedLongInputTrajectoryCount": len(skipped_keys),
            "metrics": {
                name: distribution(metric_values[label][name]) for name in METRICS
            },
            "crossMedia": dict(cross_media[label]),
            "clipCounts": dict(clip_counts[label]),
            "defaultStaticNormal": tendency_summary(tendency[label]),
        }

    pairwise = {}
    labels = list(runs)
    if len(labels) == 2:
        left, right = labels
        for name in METRICS:
            deltas = []
            wins = ties = losses = 0
            for record in per_trajectory:
                left_value = record["models"][left]["metrics"].get(name)
                right_value = record["models"][right]["metrics"].get(name)
                if left_value is None or right_value is None:
                    continue
                delta = right_value - left_value
                deltas.append(delta)
                if delta > 1e-9:
                    wins += 1
                elif delta < -1e-9:
                    losses += 1
                else:
                    ties += 1
            pairwise[name] = {
                "left": left,
                "right": right,
                "deltaRightMinusLeft": distribution(deltas),
                "rightWins": wins,
                "ties": ties,
                "rightLosses": losses,
            }

    output = {
        "schema": "online-rollout-model-comparison-v1",
        "coreTsv": str(args.core_tsv.resolve()),
        "fps": args.fps,
        "commonTrajectoryCount": len(keys),
        "groundTruthDefaultStaticNormal": tendency_summary(tendency["ground_truth"]),
        "summaries": summaries,
        "pairwise": pairwise,
        "trajectories": per_trajectory,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.csv_output:
        args.csv_output.parent.mkdir(parents=True, exist_ok=True)
        labels = list(runs)
        fields = ["case_id", "sequence_alias", "sequence_name"]
        for label in labels:
            fields.extend(
                [f"{label}_steps", *(f"{label}_{name}" for name in METRICS)]
            )
            fields.extend([f"{label}_video_to_audio", f"{label}_audio_to_video"])
        if len(labels) == 2:
            left, right = labels
            fields.extend(f"delta_{right}_minus_{left}_{name}" for name in METRICS)
        with args.csv_output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for record in per_trajectory:
                row = {
                    "case_id": record["caseId"],
                    "sequence_alias": record["sequenceAlias"],
                    "sequence_name": record["sequenceName"],
                }
                for label in labels:
                    model = record["models"][label]
                    row[f"{label}_steps"] = model["steps"]
                    for name in METRICS:
                        row[f"{label}_{name}"] = model["metrics"].get(name)
                    row[f"{label}_video_to_audio"] = model["videoToAudio"]
                    row[f"{label}_audio_to_video"] = model["audioToVideo"]
                if len(labels) == 2:
                    left, right = labels
                    for name in METRICS:
                        row[f"delta_{right}_minus_{left}_{name}"] = (
                            record["models"][right]["metrics"].get(name)
                            - record["models"][left]["metrics"].get(name)
                        )
                writer.writerow(row)
    print(json.dumps({key: value for key, value in output.items() if key != "trajectories"}, ensure_ascii=False, indent=2))
    print(f"wrote {args.output}")
    if args.csv_output:
        print(f"wrote {args.csv_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

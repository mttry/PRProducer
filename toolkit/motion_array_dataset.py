#!/usr/bin/env python3
"""PyTorch-style dataset for Motion Array editing training.

This dataset does not write expanded per-step state JSONs to disk.
Instead, it reconstructs the full tree-shaped project state lazily inside
``__getitem__`` using:

1. forward tool calls from ``*.tool_calls.json``
2. reverse render mappings from ``reverse_pipeline_manifest.json``
3. the exported project JSON ``*.json`` as the reference tree schema

The returned sample is intended for omni-model training where each step
contains:

- input state JSON: a full tree-shaped project state
- input current render video: the reverse-rendered pre-action video
- input source asset: the material used by this step
- output tool calls: the operation that inserts/configures the material
"""

from __future__ import annotations

from prp_config import CREATIVEPR_ROOT, CREATIVEPR_SOURCE_ROOT
import copy
import json
import sys
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from case_media_path_resolution import resolve_migrated_media
from sequence_render_policy import sequence_render_policy


class TorchDataset:
    """Minimal Dataset protocol without importing torch in JSON export workers."""

    pass


REPO_ROOT = Path(__file__).resolve().parents[1]
PRPROJ_READER_DIR = REPO_ROOT / "data_pipeline" / "prproj_reader"
if str(PRPROJ_READER_DIR) not in sys.path:
    sys.path.insert(0, str(PRPROJ_READER_DIR))

from tool_calls_to_forward_training_steps import build_steps_payload  # type: ignore  # noqa: E402
from atomic_tool_call_converter import convert_tool_call_sequence_to_atomic_v1  # noqa: E402


DEFAULT_DATASET_ROOT = CREATIVEPR_ROOT
DEFAULT_DOWNLOAD_ROOT = CREATIVEPR_SOURCE_ROOT
TICKS_PER_SECOND = 254_016_000_000


@dataclass
class LoadedCase:
    case_id: str
    case_dir: Path
    reverse_dir: Path
    download_dir: Path
    tool_calls_path: Path
    clean_steps_path: Path | None
    reverse_manifest_path: Path
    project_json_path: Path
    steps: list[dict[str, Any]]
    reference_project_json: dict[str, Any]
    reverse_video_by_clip_key: dict[tuple[str | None, str | None], Path]
    reverse_render_mode_by_clip_key: dict[tuple[str | None, str | None], str]
    source_render_by_sequence: dict[str, Path]
    reference_item_by_node_id: dict[str, dict[str, Any]]
    reference_sequence_by_node_id: dict[str, dict[str, Any]]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def alias_node_id(alias: str | None) -> str | None:
    if not alias or ":" not in alias:
        return None
    return alias.split(":", 1)[1]


def infer_case_id(case_dir: Path) -> str:
    name = case_dir.name
    if name.endswith("_training_dataset"):
        return name[: -len("_training_dataset")]
    return name


def find_case_dirs(dataset_root: Path, case_ids: list[str] | None) -> list[Path]:
    if case_ids:
        return [dataset_root / f"{case_id}_training_dataset" for case_id in case_ids]
    return sorted(dataset_root.glob("*_training_dataset"))


def find_reverse_dir(case_dir: Path) -> Path:
    reverse_dir = case_dir / "pipeline" / "reverse"
    if not reverse_dir.exists():
        raise FileNotFoundError(f"Missing reverse dir: {reverse_dir}")
    return reverse_dir


def find_forward_tool_calls_path(reverse_dir: Path) -> Path:
    candidates = sorted(
        path
        for path in reverse_dir.glob("*.tool_calls*.json")
        if not path.name.endswith(".reverse.tool_calls.json")
        and ".reverse." not in path.name
        and ".steps" not in path.name
        and ".training_steps" not in path.name
    )
    if not candidates:
        raise FileNotFoundError(f"No forward tool_calls.json found in {reverse_dir}")
    blob_text_candidates = [path for path in candidates if path.name.endswith(".tool_calls.blob_text.json")]
    if blob_text_candidates:
        return blob_text_candidates[0]
    return candidates[0]


def find_clean_training_steps_path(reverse_dir: Path) -> Path | None:
    candidates = sorted(reverse_dir.glob("*.training_clean.forward_steps.json"))
    if not candidates:
        return None
    return candidates[0]


def find_project_json_path(reverse_dir: Path) -> Path:
    candidates = sorted(
        path
        for path in reverse_dir.glob("*.json")
        if path.name not in {"reverse_pipeline_manifest.json", "headless_compose_manifest.json", "headless_compose_result.json"}
        and not path.name.endswith(".tool_calls.json")
        and ".tool_calls." not in path.name
        and not path.name.endswith(".steps.json")
        and ".steps." not in path.name
    )
    if not candidates:
        raise FileNotFoundError(f"No exported project JSON found in {reverse_dir}")
    blob_text_candidates = [path for path in candidates if path.name.endswith(".blob_text.json")]
    if blob_text_candidates:
        return blob_text_candidates[0]
    return candidates[0]


def remap_legacy_absolute_path(path_text: str, *, case_id: str, case_dir: Path, download_dir: Path) -> Path:
    candidate = Path(path_text).expanduser()
    if candidate.exists():
        return candidate.resolve()

    normalized = path_text.replace("\\", "/")
    normalized_candidate = Path(normalized).expanduser()
    if normalized_candidate.exists():
        return normalized_candidate.resolve()

    training_dataset_marker = f"/{case_id}_training_dataset/"
    if training_dataset_marker in normalized:
        suffix = normalized.split(training_dataset_marker, 1)[1]
        mapped = (case_dir / suffix).resolve()
        if mapped.exists():
            return mapped
        return resolve_migrated_media(path_text, case_id=case_id,
            case_dir=case_dir, download_dir=download_dir) or mapped

    download_marker = f"/{case_id}/"
    if download_marker in normalized:
        suffix = normalized.split(download_marker, 1)[1]
        mapped = (download_dir / suffix).resolve()
        if mapped.exists():
            return mapped
        return resolve_migrated_media(path_text, case_id=case_id,
            case_dir=case_dir, download_dir=download_dir) or mapped

    migrated = resolve_migrated_media(path_text, case_id=case_id,
        case_dir=case_dir, download_dir=download_dir)
    if migrated is not None:
        return migrated

    # Some reverse exports preserve Windows absolute paths like
    # C:\WORKS\...\Project\Assets\file.png. Map the meaningful tail
    # into the extracted download tree for this case.
    windows_path = PureWindowsPath(path_text)
    if windows_path.is_absolute():
        windows_parts = list(windows_path.parts[1:])
        lower_parts = [part.lower() for part in windows_parts]
        for marker in ("project", "premiere pro", "package", "fonts", "help"):
            if marker in lower_parts:
                start = lower_parts.index(marker)
                remapped = (download_dir / "extracted").joinpath(*windows_parts[start:])
                if remapped.exists():
                    return remapped.resolve()
        filename = windows_parts[-1] if windows_parts else None
        if filename:
            matches = list((download_dir / "extracted").rglob(filename))
            if len(matches) == 1:
                return matches[0].resolve()

    return candidate.resolve()


def resolve_local_path(
    path_text: str | None,
    *,
    case_id: str,
    case_dir: Path,
    reverse_dir: Path,
    download_dir: Path,
) -> Path | None:
    if not path_text:
        return None
    candidate = Path(path_text).expanduser()
    if candidate.is_absolute() or PureWindowsPath(path_text).is_absolute():
        return remap_legacy_absolute_path(path_text, case_id=case_id, case_dir=case_dir, download_dir=download_dir)
    return (reverse_dir / candidate).resolve()


def build_reverse_video_by_clip_key(
    reverse_manifest: dict[str, Any],
    *,
    case_id: str,
    case_dir: Path,
    reverse_dir: Path,
    download_dir: Path,
) -> dict[tuple[str | None, str | None], Path]:
    index: dict[tuple[str | None, str | None], Path] = {}
    for reverse_step in reverse_manifest.get("reverseSteps") or []:
        if reverse_step.get("renderMode") == "synthetic_empty":
            continue
        render_path = resolve_local_path(
            reverse_step.get("renderVideoPath"),
            case_id=case_id,
            case_dir=case_dir,
            reverse_dir=reverse_dir,
            download_dir=download_dir,
        )
        if render_path is None:
            continue
        key = (reverse_step.get("sequenceName"), reverse_step.get("entityAlias"))
        index[key] = render_path
    return index


def build_reverse_render_mode_by_clip_key(reverse_manifest: dict[str, Any]) -> dict[tuple[str | None, str | None], str]:
    index: dict[tuple[str | None, str | None], str] = {}
    for reverse_step in reverse_manifest.get("reverseSteps") or []:
        key = (reverse_step.get("sequenceName"), reverse_step.get("entityAlias"))
        mode = reverse_step.get("renderMode")
        if isinstance(mode, str):
            index[key] = mode
    return index


def build_source_render_by_sequence(
    reverse_manifest: dict[str, Any],
    *,
    case_id: str,
    case_dir: Path,
    reverse_dir: Path,
    download_dir: Path,
) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for reverse_step in reverse_manifest.get("reverseSteps") or []:
        sequence_alias = str(reverse_step.get("sequenceAlias") or "")
        if not sequence_alias or sequence_alias in index:
            continue
        preferred_path = reverse_step.get("baseRenderVideoPath") or reverse_step.get("renderVideoPath")
        resolved = resolve_local_path(
            preferred_path,
            case_id=case_id,
            case_dir=case_dir,
            reverse_dir=reverse_dir,
            download_dir=download_dir,
        )
        if resolved is not None:
            index[sequence_alias] = resolved
    return index


def build_steps_for_case(
    tool_calls_path: Path,
    *,
    convert_gt_tool_calls_to_atomic_v1: bool = True,
    convert_context_tool_calls_to_atomic_v1: bool = True,
    steps_path: Path | None = None,
    reference_sequence_by_node_id: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if steps_path is not None:
        steps_doc = load_json(steps_path)
    else:
        tool_plan = load_json(tool_calls_path)
        steps_doc = build_steps_payload(tool_plan, tool_calls_path)
    training_step_types = {"clip_insert", "transition_insert"}
    steps = [step for step in (steps_doc.get("steps") or []) if step.get("stepType") in training_step_types]
    if convert_gt_tool_calls_to_atomic_v1 or convert_context_tool_calls_to_atomic_v1:
        for step in steps:
            sequence_id = alias_node_id(step.get("sequenceAlias"))
            reference_sequence = (reference_sequence_by_node_id or {}).get(str(sequence_id))
            video_tracks = (
                reference_sequence.get("video_tracks")
                if isinstance(reference_sequence, dict)
                else None
            )
            if convert_context_tool_calls_to_atomic_v1:
                step["contextToolCallsBefore"] = convert_tool_call_sequence_to_atomic_v1(
                    step.get("contextToolCallsBefore") or [],
                    video_tracks=video_tracks,
                )
            if convert_gt_tool_calls_to_atomic_v1:
                step["gtToolCalls"] = convert_tool_call_sequence_to_atomic_v1(
                    step.get("gtToolCalls") or [],
                    video_tracks=video_tracks,
                )
    return steps


def build_reference_item_index(root_item: dict[str, Any]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}

    def visit(node: dict[str, Any]) -> None:
        node_id = node.get("node_id")
        if isinstance(node_id, str):
            index[node_id] = node
        for child in node.get("children") or []:
            if isinstance(child, dict):
                visit(child)

    visit(root_item)
    return index


def build_reference_sequence_index(project_json: dict[str, Any]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    sequences = ((project_json.get("project") or {}).get("sequences") or [])
    for sequence in sequences:
        project_item = sequence.get("project_item") or {}
        node_id = project_item.get("node_id")
        if isinstance(node_id, str):
            index[node_id] = sequence
    return index


def seconds_payload(seconds: float | int | None) -> dict[str, Any] | None:
    if seconds is None:
        return None
    seconds_value = float(seconds)
    ticks = int(round(seconds_value * TICKS_PER_SECOND))
    return {
        "seconds": seconds_value,
        "ticks": str(ticks),
    }


def convert_component_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    converted = {
        "index": snapshot.get("index"),
        "display_name": snapshot.get("displayName"),
        "match_name": snapshot.get("matchName"),
        "properties": [],
    }
    for prop in snapshot.get("properties") or []:
        property_payload = {
            "index": prop.get("index"),
            "display_name": prop.get("displayName"),
        }
        for key, value in prop.items():
            if key in {"index", "displayName"}:
                continue
            property_payload[key] = copy.deepcopy(value)
        converted["properties"].append(property_payload)
    return converted


def infer_media_type_from_track(track_type: str | None) -> str:
    if track_type == "audio":
        return "Audio"
    return "Video"


def materialize_project_item(
    project_item_alias: str | None,
    reference_item_by_node_id: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    node_id = alias_node_id(project_item_alias)
    if not node_id:
        return None
    reference = reference_item_by_node_id.get(node_id)
    if reference is None:
        return None
    return copy.deepcopy(reference)


def materialize_clip_project_item(
    project_item_alias: str | None,
    reference_item_by_node_id: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    node_id = alias_node_id(project_item_alias)
    if not node_id:
        return None
    reference = reference_item_by_node_id.get(node_id)
    if reference is None:
        return None
    payload = {
        "node_id": reference.get("node_id"),
        "name": reference.get("name"),
        "type": reference.get("type"),
        "is_sequence": reference.get("is_sequence"),
    }
    if reference.get("generated_type") is not None:
        payload["generated_type"] = reference.get("generated_type")
    return payload


def materialize_clip_entry(
    clip_entry: dict[str, Any],
    *,
    reference_item_by_node_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    media_type = infer_media_type_from_track(clip_entry.get("trackType"))
    payload = {
        "index": 0,
        "kind": "graphic_clip" if clip_entry.get("kind") == "graphic_clip" else "clip",
        "name": clip_entry.get("name"),
        "node_id": alias_node_id(clip_entry.get("alias")),
        "match_name": "",
        "media_type": media_type,
        "type": 1,
        "disabled": bool(clip_entry.get("disabled", False)),
        "start": seconds_payload(clip_entry.get("startTimeSeconds")),
        "end": seconds_payload(clip_entry.get("endTimeSeconds")),
        "in_point": seconds_payload(clip_entry.get("sourceInSeconds", 0.0)),
        "out_point": seconds_payload(clip_entry.get("sourceOutSeconds", 0.0)),
        "duration": seconds_payload(clip_entry.get("durationSeconds")),
        "project_item": materialize_clip_project_item(clip_entry.get("projectItemAlias"), reference_item_by_node_id),
        "text_content": copy.deepcopy(clip_entry.get("textContent") or []),
        "components": [
            convert_component_snapshot(component) for component in (clip_entry.get("components") or [])
        ],
    }
    if clip_entry.get("playBackwards") or clip_entry.get("play_backwards"):
        # Source in/out stay forward-ordered on a reversed clip, so without this the
        # prompt state would describe an already-reversed clip as playing forward.
        # Emitted only when true (unlike "disabled"): the key has no compact-v2 domain
        # token, so it costs raw tokens, and ~85% of clips play forward.
        payload["play_backwards"] = True
    return payload


def materialize_transition_entry(transition_entry: dict[str, Any]) -> dict[str, Any]:
    snapshot = transition_entry.get("snapshot") or {}
    return {
        "name": transition_entry.get("name"),
        "node_id": alias_node_id(transition_entry.get("alias")),
        "match_name": transition_entry.get("matchName"),
        "media_type": infer_media_type_from_track(transition_entry.get("trackType")),
        "start": seconds_payload(snapshot.get("startTimeSeconds")),
        "end": seconds_payload(snapshot.get("endTimeSeconds")),
        "duration": seconds_payload(snapshot.get("durationSeconds")),
        "snapshot": copy.deepcopy(snapshot),
    }


def materialize_track_entries(
    tracks: list[dict[str, Any]],
    *,
    media_type: str,
    reference_tracks: list[dict[str, Any]] | None,
    reference_item_by_node_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    reference_by_index = {
        int(track.get("index")): track for track in (reference_tracks or []) if isinstance(track, dict)
    }
    materialized: list[dict[str, Any]] = []
    for track in tracks:
        track_index = int(track.get("index") or 0)
        reference = reference_by_index.get(track_index) or {}
        clips = [materialize_clip_entry(clip, reference_item_by_node_id=reference_item_by_node_id) for clip in (track.get("clips") or [])]
        for clip_index, clip in enumerate(clips):
            clip["index"] = clip_index
        transitions = [materialize_transition_entry(item) for item in (track.get("transitions") or [])]
        materialized.append(
            {
                "index": track_index,
                "id": reference.get("id", track_index + 1),
                "name": reference.get("name", f"{'视频' if media_type == 'Video' else '音频'} {track_index + 1}"),
                "media_type": media_type,
                "clips": clips,
                "transitions": transitions,
            }
        )
    return materialized


def materialize_sequence_entry(
    sequence_entry: dict[str, Any],
    *,
    reference_sequence_by_node_id: dict[str, dict[str, Any]],
    reference_item_by_node_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    node_id = alias_node_id(sequence_entry.get("projectItemAlias") or sequence_entry.get("alias"))
    reference = reference_sequence_by_node_id.get(str(node_id)) if node_id else None
    payload = {
        "index": reference.get("index") if isinstance(reference, dict) else None,
        "name": sequence_entry.get("name"),
        "sequence_id": reference.get("sequence_id") if isinstance(reference, dict) else None,
        "frame_size": copy.deepcopy(reference.get("frame_size")) if isinstance(reference, dict) else None,
        "project_item": materialize_project_item(sequence_entry.get("projectItemAlias"), reference_item_by_node_id),
        "markers": copy.deepcopy(sequence_entry.get("markers") or []),
        "video_tracks": materialize_track_entries(
            sequence_entry.get("videoTracks") or [],
            media_type="Video",
            reference_tracks=(reference or {}).get("video_tracks") if isinstance(reference, dict) else None,
            reference_item_by_node_id=reference_item_by_node_id,
        ),
        "audio_tracks": materialize_track_entries(
            sequence_entry.get("audioTracks") or [],
            media_type="Audio",
            reference_tracks=(reference or {}).get("audio_tracks") if isinstance(reference, dict) else None,
            reference_item_by_node_id=reference_item_by_node_id,
        ),
    }
    return payload


def prune_reference_tree(
    node: dict[str, Any],
    *,
    kept_node_ids: set[str],
) -> dict[str, Any] | None:
    node_id = node.get("node_id")
    pruned_children = []
    for child in node.get("children") or []:
        if not isinstance(child, dict):
            continue
        pruned = prune_reference_tree(child, kept_node_ids=kept_node_ids)
        if pruned is not None:
            pruned_children.append(pruned)

    keep_self = node_id in kept_node_ids or bool(pruned_children)
    if not keep_self:
        return None

    cloned = copy.deepcopy(node)
    cloned["children"] = pruned_children
    return cloned


def used_root_node_ids(normalized_state: dict[str, Any], root_node_id: Any) -> set[str]:
    """Return created sequence IDs and project-item IDs used by timeline clips."""
    kept = {str(root_node_id)} if root_node_id is not None else set()
    for sequence in normalized_state.get("sequences") or []:
        if not isinstance(sequence, dict):
            continue
        sequence_id = alias_node_id(sequence.get("projectItemAlias") or sequence.get("alias"))
        if sequence_id:
            kept.add(sequence_id)
        for track_key in ("videoTracks", "audioTracks"):
            for track in sequence.get(track_key) or []:
                if not isinstance(track, dict):
                    continue
                for clip in track.get("clips") or []:
                    if not isinstance(clip, dict):
                        continue
                    project_item_id = alias_node_id(clip.get("projectItemAlias"))
                    if project_item_id:
                        kept.add(project_item_id)
    return kept


def materialize_project_state_json(
    normalized_state: dict[str, Any],
    *,
    reference_project_json: dict[str, Any],
    reference_item_by_node_id: dict[str, dict[str, Any]],
    reference_sequence_by_node_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    project_meta = normalized_state.get("project") or {}
    root_item = ((reference_project_json.get("project") or {}).get("root_item") or {})

    kept_node_ids = used_root_node_ids(normalized_state, root_item.get("node_id"))

    sequences = [
        materialize_sequence_entry(
            sequence_entry,
            reference_sequence_by_node_id=reference_sequence_by_node_id,
            reference_item_by_node_id=reference_item_by_node_id,
        )
        for sequence_entry in (normalized_state.get("sequences") or [])
    ]

    return {
        "project": {
            "name": project_meta.get("name"),
            "path": project_meta.get("sourceProjectPath"),
            "target_project_path": project_meta.get("targetProjectPath"),
            "active_sequence_alias": normalized_state.get("activeSequenceAlias"),
            "root_item": prune_reference_tree(root_item, kept_node_ids=kept_node_ids),
            "sequences": sequences,
        }
    }


def materialize_prompt_project_state_json(
    normalized_state: dict[str, Any],
    *,
    reference_project_json: dict[str, Any],
    reference_item_by_node_id: dict[str, dict[str, Any]],
    reference_sequence_by_node_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    project_meta = normalized_state.get("project") or {}
    root_item = ((reference_project_json.get("project") or {}).get("root_item") or {})

    kept_node_ids = used_root_node_ids(normalized_state, root_item.get("node_id"))

    active_sequence_alias = normalized_state.get("activeSequenceAlias")
    active_sequence_payloads: list[dict[str, Any]] = []
    for sequence_entry in (normalized_state.get("sequences") or []):
        sequence_alias = sequence_entry.get("alias") or sequence_entry.get("projectItemAlias")
        if active_sequence_alias and sequence_alias != active_sequence_alias:
            continue
        active_sequence_payloads.append(
            materialize_sequence_entry(
                sequence_entry,
                reference_sequence_by_node_id=reference_sequence_by_node_id,
                reference_item_by_node_id=reference_item_by_node_id,
            )
        )
        break

    return {
        "project": {
            "name": project_meta.get("name"),
            "active_sequence_alias": active_sequence_alias,
            "root_item": prune_reference_tree(root_item, kept_node_ids=kept_node_ids),
            "sequences": active_sequence_payloads,
        }
    }


def resolve_source_asset(
    source_asset: dict[str, Any] | None,
    *,
    case_id: str,
    case_dir: Path,
    reverse_dir: Path,
    download_dir: Path,
    source_render_by_sequence: dict[str, Path],
    reference_sequence_by_node_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    if source_asset is None:
        return None
    resolved = copy.deepcopy(source_asset)
    file_path = source_asset.get("filePath")
    if isinstance(file_path, str):
        local_path = resolve_local_path(
            file_path,
            case_id=case_id,
            case_dir=case_dir,
            reverse_dir=reverse_dir,
            download_dir=download_dir,
        )
        if local_path is not None:
            resolved["resolvedFilePath"] = str(local_path)
            resolved["resolvedFileExists"] = local_path.exists()
    if source_asset.get("kind") == "sequence_render":
        sequence_alias = str(source_asset.get("sequenceAlias") or "")
        reference_sequence = (reference_sequence_by_node_id or {}).get(
            str(alias_node_id(sequence_alias) or "")
        )
        policy = sequence_render_policy(reference_sequence)
        resolved["_sequenceRenderPolicy"] = policy
        if (
            resolved.get("durationSeconds") is None
            and policy["duration_seconds"] is not None
        ):
            resolved["durationSeconds"] = policy["duration_seconds"]
        render_path = source_render_by_sequence.get(sequence_alias)
        if render_path is None:
            # Empty sequences may have no reverseSteps entry; only use their
            # own canonical base render if it actually exists.
            canonical = reverse_dir / "renders" / (sequence_alias.replace("sequence:", "sequence-") + ".base.raw.mp4")
            if canonical.is_file():
                render_path = canonical
        if render_path is not None:
            resolved["resolvedRenderVideoPath"] = str(render_path)
            resolved["resolvedRenderVideoExists"] = render_path.exists()
    return resolved


class MotionArrayOmniDataset(TorchDataset):
    def __init__(
        self,
        dataset_root: str | Path = DEFAULT_DATASET_ROOT,
        download_root: str | Path = DEFAULT_DOWNLOAD_ROOT,
        case_ids: list[str] | None = None,
        cache_cases: bool = True,
        convert_gt_tool_calls_to_atomic_v1: bool = True,
        convert_context_tool_calls_to_atomic_v1: bool = True,
        include_context_tool_calls: bool = True,
        prefer_clean_training_steps: bool = False,
        require_clean_training_steps: bool = False,
    ) -> None:
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        self.download_root = Path(download_root).expanduser().resolve()
        self.case_dirs = find_case_dirs(self.dataset_root, case_ids)
        self.cache_cases = cache_cases
        self.convert_gt_tool_calls_to_atomic_v1 = convert_gt_tool_calls_to_atomic_v1
        self.convert_context_tool_calls_to_atomic_v1 = convert_context_tool_calls_to_atomic_v1
        self.include_context_tool_calls = include_context_tool_calls
        self.prefer_clean_training_steps = prefer_clean_training_steps
        self.require_clean_training_steps = require_clean_training_steps
        self._case_cache: dict[str, LoadedCase] = {}
        self._sample_index: list[tuple[str, int]] = []

        for case_dir in self.case_dirs:
            case_id = infer_case_id(case_dir)
            loaded = self._load_case(case_id) if cache_cases else self._load_case(case_id, store=False)
            for step_index in range(len(loaded.steps)):
                self._sample_index.append((case_id, step_index))

    def __len__(self) -> int:
        return len(self._sample_index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        case_id, step_offset = self._sample_index[index]
        case = self._load_case(case_id)
        step = case.steps[step_offset]

        current_state = step.get("currentProjectStateMetadata")
        if not isinstance(current_state, dict):
            raise ValueError(f"Step {step.get('index')} in case {case_id} is missing currentProjectStateMetadata")

        full_project_state = materialize_project_state_json(
            current_state,
            reference_project_json=case.reference_project_json,
            reference_item_by_node_id=case.reference_item_by_node_id,
            reference_sequence_by_node_id=case.reference_sequence_by_node_id,
        )

        sequence_alias = step.get("sequenceAlias")
        current_sequence_state = None
        if sequence_alias:
            for sequence in full_project_state["project"]["sequences"]:
                project_item = sequence.get("project_item") or {}
                if alias_node_id(sequence_alias) == project_item.get("node_id"):
                    current_sequence_state = sequence
                    break

        head_call = (step.get("gtToolCalls") or [{}])[0]
        head_args = head_call.get("args") if isinstance(head_call, dict) else {}
        entity_alias = (
            head_args.get("clipAlias") or head_args.get("transitionAlias")
            if isinstance(head_args, dict)
            else None
        )
        reverse_key = (step.get("sequenceName"), entity_alias)
        current_render_video_path = case.reverse_video_by_clip_key.get(reverse_key)
        current_render_mode = case.reverse_render_mode_by_clip_key.get(reverse_key)
        current_render_is_empty = current_render_mode == "synthetic_empty"

        sample = {
            "case_id": case.case_id,
            "case_dir": str(case.case_dir),
            "step_index": step.get("index"),
            "step_type": step.get("stepType"),
            "sequence_alias": sequence_alias,
            "sequence_name": step.get("sequenceName"),
            "input": {
                "state_json": full_project_state,
                "current_sequence_state_json": current_sequence_state,
                "current_render_video_path": str(current_render_video_path) if current_render_video_path else None,
                "current_render_mode": current_render_mode,
                "current_render_is_empty": current_render_is_empty,
                "source_asset": resolve_source_asset(
                    step.get("sourceAsset"),
                    case_id=case.case_id,
                    case_dir=case.case_dir,
                    reverse_dir=case.reverse_dir,
                    download_dir=case.download_dir,
                    source_render_by_sequence=case.source_render_by_sequence,
                    reference_sequence_by_node_id=case.reference_sequence_by_node_id,
                ),
            },
            "output": {
                "context_tool_calls_before": (
                    copy.deepcopy(step.get("contextToolCallsBefore") or [])
                    if self.include_context_tool_calls
                    else []
                ),
                "gt_tool_calls": copy.deepcopy(step.get("gtToolCalls") or []),
            },
        }
        return sample

    def iter_export_samples_for_case(self, case_id: str):
        case = self._load_case(case_id)
        for step in case.steps:
            current_state = step.get("currentProjectStateMetadata")
            if not isinstance(current_state, dict):
                raise ValueError(
                    f"Step {step.get('index')} in case {case_id} is missing currentProjectStateMetadata"
                )

            prompt_project_state = materialize_prompt_project_state_json(
                current_state,
                reference_project_json=case.reference_project_json,
                reference_item_by_node_id=case.reference_item_by_node_id,
                reference_sequence_by_node_id=case.reference_sequence_by_node_id,
            )

            current_sequence_state = None
            sequences = (prompt_project_state.get("project") or {}).get("sequences") or []
            if sequences:
                current_sequence_state = sequences[0]

            sequence_alias = step.get("sequenceAlias")
            head_call = (step.get("gtToolCalls") or [{}])[0]
            head_args = head_call.get("args") if isinstance(head_call, dict) else {}
            entity_alias = (
                head_args.get("clipAlias") or head_args.get("transitionAlias")
                if isinstance(head_args, dict)
                else None
            )
            reverse_key = (step.get("sequenceName"), entity_alias)
            current_render_video_path = case.reverse_video_by_clip_key.get(reverse_key)
            current_render_mode = case.reverse_render_mode_by_clip_key.get(reverse_key)
            current_render_is_empty = current_render_mode == "synthetic_empty"

            yield {
                "case_id": case.case_id,
                "case_dir": str(case.case_dir),
                "step_index": step.get("index"),
                "step_type": step.get("stepType"),
                "sequence_alias": sequence_alias,
                "sequence_name": step.get("sequenceName"),
                "input": {
                    "prompt_state_json": prompt_project_state,
                    "current_sequence_state_json": current_sequence_state,
                    "current_render_video_path": str(current_render_video_path) if current_render_video_path else None,
                    "current_render_mode": current_render_mode,
                    "current_render_is_empty": current_render_is_empty,
                    "source_asset": resolve_source_asset(
                        step.get("sourceAsset"),
                        case_id=case.case_id,
                        case_dir=case.case_dir,
                        reverse_dir=case.reverse_dir,
                        download_dir=case.download_dir,
                        source_render_by_sequence=case.source_render_by_sequence,
                        reference_sequence_by_node_id=case.reference_sequence_by_node_id,
                    ),
                },
                "output": {
                    "context_tool_calls_before": (
                        copy.deepcopy(step.get("contextToolCallsBefore") or [])
                        if self.include_context_tool_calls
                        else []
                    ),
                    "gt_tool_calls": copy.deepcopy(step.get("gtToolCalls") or []),
                },
            }

    def _load_case(self, case_id: str, *, store: bool = True) -> LoadedCase:
        if case_id in self._case_cache:
            return self._case_cache[case_id]

        case_dir = self.dataset_root / f"{case_id}_training_dataset"
        reverse_dir = find_reverse_dir(case_dir)
        download_dir = self.download_root / case_id
        tool_calls_path = find_forward_tool_calls_path(reverse_dir)
        clean_steps_path = find_clean_training_steps_path(reverse_dir)
        if self.require_clean_training_steps and clean_steps_path is None:
            raise FileNotFoundError(f"No *.training_clean.forward_steps.json found in {reverse_dir}")
        reverse_manifest_path = reverse_dir / "reverse_pipeline_manifest.json"
        project_json_path = find_project_json_path(reverse_dir)

        reverse_manifest = load_json(reverse_manifest_path)
        reference_project_json = load_json(project_json_path)
        reference_root_item = ((reference_project_json.get("project") or {}).get("root_item") or {})
        reference_item_by_node_id = build_reference_item_index(reference_root_item)
        reference_sequence_by_node_id = build_reference_sequence_index(reference_project_json)

        loaded = LoadedCase(
            case_id=case_id,
            case_dir=case_dir,
            reverse_dir=reverse_dir,
            download_dir=download_dir,
            tool_calls_path=tool_calls_path,
            clean_steps_path=clean_steps_path,
            reverse_manifest_path=reverse_manifest_path,
            project_json_path=project_json_path,
            steps=build_steps_for_case(
                tool_calls_path,
                convert_gt_tool_calls_to_atomic_v1=self.convert_gt_tool_calls_to_atomic_v1,
                convert_context_tool_calls_to_atomic_v1=self.convert_context_tool_calls_to_atomic_v1,
                steps_path=clean_steps_path if self.prefer_clean_training_steps else None,
                reference_sequence_by_node_id=reference_sequence_by_node_id,
            ),
            reference_project_json=reference_project_json,
            reverse_video_by_clip_key=build_reverse_video_by_clip_key(
                reverse_manifest,
                case_id=case_id,
                case_dir=case_dir,
                reverse_dir=reverse_dir,
                download_dir=download_dir,
            ),
            reverse_render_mode_by_clip_key=build_reverse_render_mode_by_clip_key(reverse_manifest),
            source_render_by_sequence=build_source_render_by_sequence(
                reverse_manifest,
                case_id=case_id,
                case_dir=case_dir,
                reverse_dir=reverse_dir,
                download_dir=download_dir,
            ),
            reference_item_by_node_id=reference_item_by_node_id,
            reference_sequence_by_node_id=reference_sequence_by_node_id,
        )

        if store and self.cache_cases:
            self._case_cache[case_id] = loaded
        return loaded


if __name__ == "__main__":
    dataset = MotionArrayOmniDataset(case_ids=["15691"])
    print(f"dataset_size={len(dataset)}")
    sample = dataset[0]
    print(json.dumps(sample, ensure_ascii=False, indent=2)[:6000])

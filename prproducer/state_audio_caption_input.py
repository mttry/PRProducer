"""Attach source-audio evidence to every existing timeline audio clip."""
from prp_config import SHARED_PREFIXES
import copy
from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess

from compact_v2_codec import decode_local_index

STATE_AUDIO_VERSION = "state-audio-caption-v1"


def expand_id(value, metadata):
    mapping = metadata.get("localIdMap", [])
    return re.sub(r"(?:<\|L[0-3][0-9A-F]\|>)+",
                  lambda m: str(mapping[decode_local_index(m[0])]), str(value))


@lru_cache(maxsize=16)
def case_sources(case_id):
    from semantic_case_annotation.pipeline import (
        build_case_media_index, case_directory, discover_source_roots,
    )
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", case_id):
        raise ValueError("Invalid case ID")
    matches = []
    for mount in SHARED_PREFIXES:
        for name in ("motion_array", "storyblocks", "prmuban"):
            base = Path(mount) / "FilmEditing/data" / name
            if not base.is_dir():
                continue
            case_dir, _ = case_directory(base, case_id)
            if case_dir is not None:
                matches.append(case_dir)
        if matches:
            break
    if len(matches) != 1:
        raise ValueError(f"Expected one case directory for {case_id}, found {len(matches)}")
    directory = matches[0]
    return directory, build_case_media_index(discover_source_roots(directory, case_id))


def resolve_clip_source(clip, metadata):
    from prproducer.audio_caption_input import resolve_path
    from semantic_case_annotation.pipeline import resolve_source_path
    item = clip.get("project_item", {})
    for field in ("media_path", "source_path", "path"):
        if item.get(field):
            try:
                return resolve_path(item[field])
            except FileNotFoundError:
                pass
    directory, media_index = case_sources(str(metadata["case_id"]))
    if item.get("is_sequence"):
        node = expand_id(item.get("node_id", ""), metadata).removeprefix("sequence:")
        if not re.fullmatch(r"[0-9a-fA-F]+", node):
            raise ValueError(f"Invalid nested sequence ID: {node}")
        for suffix in ("base.mp4", "base.raw.mp4"):
            path = directory / "pipeline/reverse/renders" / f"sequence-{node}.{suffix}"
            if path.is_file():
                return path
        raise FileNotFoundError(f"No source render for nested sequence {node}")
    path, warnings = resolve_source_path(directory, media_index, item.get("name") or clip.get("name"),
                                        item.get("media_path") or item.get("source_path"))
    if path is None:
        raise FileNotFoundError("; ".join(warnings))
    return path


def has_audio_stream(path):
    output = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a",
                                      "-show_entries", "stream=index", "-of", "json", str(path)], timeout=60)
    return bool(json.loads(output).get("streams"))


def enrich_state_audio_clips(row, captioner, resolver=resolve_clip_source, probe=has_audio_stream):
    result = copy.deepcopy(row)
    evidence = []
    source_cache = {}
    for message in result.get("messages", []):
        if message.get("role") != "user" or not isinstance(message.get("content"), str):
            continue
        text = message["content"]
        marker = "project_state_json:\n"
        if marker not in text:
            continue
        start = text.index(marker) + len(marker)
        start += len(text[start:]) - len(text[start:].lstrip())
        state, length = json.JSONDecoder().raw_decode(text[start:])
        clips_found = False
        for sequence in state.get("project", {}).get("sequences", []):
            for track in sequence.get("audio_tracks", []):
                for clip in track.get("clips", []):
                    clips_found = True
                    record = {"clip_id": clip.get("node_id"), "clip_name": clip.get("name"),
                              "track_index": track.get("index")}
                    try:
                        path = resolver(clip, result.get("metadata", {}))
                        key = str(path)
                        if key not in source_cache:
                            if not probe(path):
                                source_cache[key] = {"status": "no_audio_stream"}
                            else:
                                source_cache[key] = {"status": "available", "record": captioner(path)}
                        cached = source_cache[key]
                        if cached["status"] == "available":
                            clip["audio_caption"] = {
                                "status": "available", "time_basis": "source_media_seconds",
                                **copy.deepcopy(cached["record"]["caption"])}
                            record["model"] = cached["record"].get("model")
                        else:
                            clip["audio_caption"] = {"status": "no_audio_stream"}
                        record.update(source=key, status=cached["status"])
                    except Exception as exc:
                        clip["audio_caption"] = {"status": "unavailable"}
                        record.update(status="unavailable", error=f"{type(exc).__name__}: {exc}")
                    evidence.append(record)
        if clips_found:
            message["content"] = text[:start] + json.dumps(state, ensure_ascii=False, separators=(",", ":")) + text[start + length:]
    if evidence:
        result["state_audio_caption_evidence"] = evidence
        result["state_audio_caption_version"] = STATE_AUDIO_VERSION
    return result

"""Replace unsupported audio inputs with cached timestamped acoustic evidence."""
from prp_config import API_KEY_FILE, LLM_BASE_URL, alias_path
import base64
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import fcntl

ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen3.5-omni-flash"
ENDPOINT = LLM_BASE_URL
VERSION = "timestamped-audio-input-v1"
PROMPT = """Describe only the audible evidence in the supplied audio, in English.
Return JSON: {"overall_description": "...", "temporal_segments": [
{"start_seconds": 0.0, "end_seconds": 1.0, "description": "..."}]}.
Use seconds relative to the START OF THIS AUDIO CHUNK, not the project timeline.
Cover the complete supplied chunk with chronological non-overlapping segments.
Describe meaningful changes in music, rhythm, intensity, voices, sound effects,
silence, entrances, exits and fades. Use concise descriptions; do not invent
events, visual content, editing intent or exact beats unsupported by hearing.
Do not infer content from a filename. Do not output lyrics or long transcripts.
Time boundaries are estimates based on audible changes, not frame-exact labels.
Output only the JSON object, without markdown.
"""


def resolve_path(value):
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if isinstance(value, dict):
        value = value.get("path") or value.get("audio")
    if not isinstance(value, str):
        raise ValueError("Audio input must have a local file path")
    for candidate in (value, str(alias_path(value))):
        if Path(candidate).is_file():
            return Path(candidate)
    raise FileNotFoundError(value)


def validate(value, duration):
    if not isinstance(value, dict) or not isinstance(value.get("overall_description"), str):
        raise ValueError("Missing audio overall_description")
    segments = value.get("temporal_segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("Missing audio temporal_segments")
    previous = 0.0
    for segment in segments:
        a, b = segment.get("start_seconds"), segment.get("end_seconds")
        if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) for t in (a, b)):
            raise ValueError("Invalid audio timestamp")
        if not 0 <= a < b <= duration + 0.1 or a < previous or a - previous > 0.5:
            raise ValueError("Audio timestamps overlap, have gaps or exceed chunk duration")
        if not isinstance(segment.get("description"), str) or not segment["description"].strip():
            raise ValueError("Missing audio segment description")
        previous = b
    if duration - previous > 0.5:
        raise ValueError("Audio caption does not cover the chunk ending")
    return value


def split_simultaneous_audio_segments(value):
    """Represent simultaneous model descriptions as non-overlapping intervals.

    Omni may describe a continuous music bed and a short voice on top of it
    with overlapping timestamps. Preserve both audible descriptions while
    retaining the export's chronological, non-overlapping segment contract.
    Gaps are not synthesized here; ``validate`` will still reject them.
    """
    original = value.get("temporal_segments") if isinstance(value, dict) else None
    if not isinstance(original, list) or len(original) < 2:
        return value
    if not all(
        isinstance(segment, dict)
        and all(isinstance(segment.get(key), (int, float)) and not isinstance(segment.get(key), bool)
                and math.isfinite(segment[key]) for key in ("start_seconds", "end_seconds"))
        and isinstance(segment.get("description"), str) and segment["description"].strip()
        for segment in original
    ):
        return value
    boundaries = sorted({float(segment[key]) for segment in original
                         for key in ("start_seconds", "end_seconds")})
    normalized = []
    for start, end in zip(boundaries, boundaries[1:]):
        if end <= start:
            continue
        active = []
        for segment in original:
            if segment["start_seconds"] < end and segment["end_seconds"] > start:
                description = segment["description"].strip()
                if description not in active:
                    active.append(description)
        if not active:
            continue
        description = " ".join(active)
        if normalized and normalized[-1]["end_seconds"] == start and normalized[-1]["description"] == description:
            normalized[-1]["end_seconds"] = end
        else:
            normalized.append({"start_seconds": start, "end_seconds": end,
                               "description": description})
    result = dict(value)
    result["temporal_segments"] = normalized
    return result


def caption_audio(source, cache_dir=None, api_min_interval_seconds=0):
    source = resolve_path(source)
    cache = Path(cache_dir or ROOT / "audio_timestamp_caption_cache")
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    digest.update((VERSION + MODEL + PROMPT).encode())
    key = digest.hexdigest()
    target = cache / (key + ".json")
    retry_after_incomplete_attempt = (cache / (key + ".attempts.jsonl")).exists()
    # Export workers may not have the API credential. Check the cache
    # before creating a lock file so they cannot leave root-owned locks that
    # prevent the workspace caption prefill from writing missing entries.
    if target.exists():
        record = json.loads(target.read_text())
        validate(record["caption"], record["duration_seconds"])
        return record
    from semantic_case_annotation.caption_assets_shared import load_api_key
    api_key = load_api_key(Path(os.environ.get("AUDIO_CAPTION_API_KEY_FILE", str(API_KEY_FILE))))
    with (cache / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            record = json.loads(target.read_text())
            validate(record["caption"], record["duration_seconds"])
            return record
        probe = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                         "-of", "json", str(source)], timeout=60)
        duration = float(json.loads(probe)["format"]["duration"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid audio duration")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        responses, segments, descriptions = [], [], []
        with tempfile.TemporaryDirectory(prefix="audio-caption-") as tmp:
            starts = list(range(0, math.ceil(duration), 30))
            # MP3 duration metadata often exceeds an exact 30-second boundary
            # by a few encoder-padding samples. A separate sub-second tail is
            # rejected by the audio endpoint as an empty clip.
            if len(starts) > 1 and duration - starts[-1] < 1.0:
                starts.pop()
            for start in starts:
                length = min(30, duration - start)
                if start == starts[-1]:
                    length = duration - start
                audio = Path(tmp) / "chunk.mp3"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", str(source),
                                "-t", str(length), "-map", "0:a:0", "-ac", "1", "-ar", "16000",
                                "-b:a", "48k", str(audio)], check=True, capture_output=True, timeout=120)
                body = {"model": MODEL, "temperature": 0, "max_tokens": 2048,
                        "messages": [{"role": "user", "content": [
                            {"type": "text", "text": PROMPT + f"\nChunk duration: {length:.4f} seconds."
                             + ("\nA prior attempt left an interval unlabeled. Cover every interval,"
                                " including continuous music and silence, with no gaps or overlap."
                                if retry_after_incomplete_attempt else "")},
                            {"type": "input_audio", "input_audio": {"format": "mp3", "data":
                             "data:audio/mpeg;base64," + base64.b64encode(audio.read_bytes()).decode()}}]}]}
                request = urllib.request.Request(ENDPOINT + "/chat/completions", data=json.dumps(body).encode(),
                           headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"})
                for attempt in range(4):
                    try:
                        if api_min_interval_seconds:
                            # The export runs in many processes. Rate-limit only
                            # its API requests, not unrelated caption callers.
                            with (cache / ".cot_export_api_rate.lock").open("a+") as api_lock:
                                fcntl.flock(api_lock, fcntl.LOCK_EX)
                                api_lock.seek(0)
                                previous = api_lock.read().strip()
                                next_allowed = float(previous) if previous else 0.0
                                time.sleep(max(0.0, next_allowed - time.time()))
                                api_lock.seek(0)
                                api_lock.truncate()
                                api_lock.write(str(time.time() + api_min_interval_seconds))
                                api_lock.flush()
                            with opener.open(request, timeout=300) as response:
                                result = json.load(response)
                        else:
                            with opener.open(request, timeout=300) as response:
                                result = json.load(response)
                        break
                    except urllib.error.HTTPError as exc:
                        if exc.code not in (429, 502, 503, 504) or attempt == 3:
                            raise
                    except urllib.error.URLError:
                        if attempt == 3:
                            raise
                    time.sleep((5, 15, 30)[attempt])
                # Preserve responses even if validation fails; never silently drop audio.
                with (cache / (key + ".attempts.jsonl")).open("a") as log:
                    log.write(json.dumps({"chunk_start": start, "response": result}) + "\n")
                choice = result["choices"][0]
                if choice.get("finish_reason") != "stop":
                    raise ValueError("Audio caption output truncated")
                content = choice["message"]["content"].strip()
                if content.startswith("```"):
                    content = content.split("\n", 1)[1].rsplit("```", 1)[0]
                value = json.loads(content)
                tail_adjustment = 0.0
                tail_segments = value.get("temporal_segments") if isinstance(value, dict) else None
                if isinstance(tail_segments, list) and tail_segments:
                    last_end = tail_segments[-1].get("end_seconds")
                    if isinstance(last_end, (int, float)) and not isinstance(last_end, bool):
                        gap = length - last_end
                        if -2.0 <= gap < -0.1 and tail_segments[-1].get("start_seconds", -1) >= length - 0.01:
                            # The model sometimes invents a silence segment
                            # after the physical end of a short final chunk.
                            tail_segments.pop()
                            tail_adjustment = round(gap, 4)
                        elif -2.0 <= gap < -0.1 and tail_segments[-1].get("start_seconds", length) < length:
                            tail_segments[-1]["end_seconds"] = length
                            tail_adjustment = round(gap, 4)
                        elif 0.5 < gap <= 2.0:
                            # The model rounds a continuous ending to 29 s
                            # in a 30 s chunk. Extend only that final segment;
                            # do not invent a new acoustic event.
                            tail_segments[-1]["end_seconds"] = length
                            tail_adjustment = round(gap, 4)
                value = validate(split_simultaneous_audio_segments(value), length)
                for segment in value["temporal_segments"]:
                    segment["start_seconds"] = round(start + segment["start_seconds"], 4)
                    segment["end_seconds"] = round(start + min(length, segment["end_seconds"]), 4)
                segments.extend(value["temporal_segments"])
                descriptions.append(value["overall_description"])
                responses.append({"chunk_start": start, "usage": result.get("usage"),
                                  "model": result.get("model"),
                                  "tail_boundary_adjustment_seconds": tail_adjustment})
        caption = validate({"overall_description": " ".join(descriptions), "temporal_segments": segments}, duration)
        record = {"version": VERSION, "model": MODEL, "source": str(source), "duration_seconds": duration,
                  "coverage": "full_contiguous_30s_chunks", "caption": caption, "requests": responses}
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        temp.replace(target)
        return record


def replace_audio_inputs(row, captioner=caption_audio):
    from prproducer.state_audio_caption_input import enrich_state_audio_clips
    if not row.get("audios"):
        return enrich_state_audio_clips(row, captioner)
    result = copy.deepcopy(row)
    count = sum(m.get("content", "").count("<audio>") for m in result["messages"]
                if m.get("role") == "user" and isinstance(m.get("content"), str))
    if count != len(row["audios"]):
        raise ValueError(f"Audio placeholder count {count} != bindings {len(row['audios'])}")
    captions = [captioner(path) for path in row["audios"]]
    index = 0
    for message in result["messages"]:
        if message.get("role") != "user":
            continue
        pieces = message["content"].split("<audio>")
        content = pieces[0]
        for piece in pieces[1:]:
            evidence = "Audio caption (timestamps in source-media seconds):\n" + json.dumps(captions[index]["caption"], ensure_ascii=False)
            content += evidence + piece
            index += 1
        message["content"] = content
    result["audios"] = []
    result["audio_caption_evidence"] = captions
    return enrich_state_audio_clips(result, captioner)

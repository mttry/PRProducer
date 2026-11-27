"""Gemini audio annotation for creative runs; training defaults stay unchanged."""
from prp_config import API_KEY_FILE, CATALOG_DB, GEMINI_BASE_URL
import base64
from email.utils import parsedate_to_datetime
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

from prproducer.audio_caption_input import PROMPT, resolve_path, validate, split_simultaneous_audio_segments

MODEL = "gemini-2.5-flash"
VERSION = "creative-gemini-audio-v1"
ENDPOINT = GEMINI_BASE_URL.rstrip("/") + "/models/" + MODEL + ":generateContent"


def _validated_chunk(result, length):
    candidate = result['candidates'][0]
    if candidate.get('finishReason') != 'STOP':
        raise ValueError('Gemini audio caption incomplete')
    value = json.loads(''.join(part.get('text', '') for part in candidate['content']['parts']
                               if not part.get('thought')))
    return validate(split_simultaneous_audio_segments(value), length)


def _completed_chunks(journal, lengths):
    """The journal name binds source bytes, model, version and prompt via their hash."""
    completed = {}
    if not journal.exists():
        return completed
    with journal.open() as handle:
        for line in handle:
            try:
                entry = json.loads(line)
                start = entry['chunk_start']
                if isinstance(start, bool) or start not in lengths:
                    continue
                length = lengths[start]
                # Legacy journals derive the same range from the same hashed source
                # and the unchanged VERSION's 30-second partition algorithm.
                if not math.isclose(entry.get('chunk_length', length), length, abs_tol=1e-6):
                    continue
                result = entry['response']
                completed[start] = (result, _validated_chunk(result, length))
            except (ValueError, TypeError, KeyError, IndexError):
                # Incomplete responses, failed validation and torn trailing lines
                # are never considered completed chunks.
                continue
    return completed


def _rate_limit_delay(error):
    value = (error.headers or {}).get('Retry-After', '')
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            seconds = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            seconds = 0
    return max(60, seconds) if math.isfinite(seconds) else 60


def _record_chunk_response(journal, start, length, result):
    with journal.open('ab+') as log:
        log.seek(0, os.SEEK_END)
        if log.tell():
            log.seek(-1, os.SEEK_END)
            needs_separator = log.read(1) != b'\n'
            log.seek(0, os.SEEK_END)
            if needs_separator:
                log.write(b'\n')
        log.write((json.dumps({'chunk_start': start, 'chunk_length': length,
                               'response': result}) + '\n').encode())


def catalog_caption(source, duration=None):
    """Caption recorded when the library audio was indexed, as an annotation record.

    Matched by content sha256: creative runs read hash-named local cache copies, so
    neither the path nor the file name survives. Returns None when not in the library.
    """
    import sqlite3
    source = Path(source)
    database = os.environ.get('FILMEDITING_CATALOG_DB') or next(
        (str(p) for p in (Path(os.environ.get('FILMEDITING_LOCAL_CACHE', '/nonexistent')) / 'catalog_v2.sqlite',
                          Path(CATALOG_DB))
         if p.is_file()), None)
    if not database:
        return None
    digest = hashlib.sha256()
    with source.open('rb') as handle:
        for data in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(data)
    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "select source_path, caption from assets where sha256 = ? and media_type = 'audio' "
            "and caption is not null and trim(caption) != '' limit 1", (digest.hexdigest(),)).fetchone()
    if row is None:
        return None
    path, caption = row
    if duration is None:
        duration = float(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1", str(source)], timeout=60))
    value = validate({"overall_description": caption.strip(), "temporal_segments": [
        {"start_seconds": 0.0, "end_seconds": round(duration, 4), "description": caption.strip()}]}, duration)
    return {"version": "catalog-caption-fallback-v1", "model": "catalog", "source": str(source),
            "catalog_source": path, "duration_seconds": duration,
            "coverage": "whole_track_catalog_caption", "caption": value, "requests": []}


def caption_audio(source, cache_dir=None):
    """Gemini audio annotation; falls back to the library caption when Gemini is unavailable."""
    try:
        return gemini_caption_audio(source, cache_dir)
    except (urllib.error.URLError, TimeoutError) as exc:
        # Quota exhaustion (402) and outages must not end a run whose audio is already
        # captioned in the library; online audio without a library caption still fails.
        record = catalog_caption(resolve_path(source))
        if record is None:
            raise
        record['gemini_error'] = f'{type(exc).__name__}: {exc}'
        return record


def gemini_caption_audio(source, cache_dir=None):
    shared = os.environ.get('FILMEDITING_AUDIO_CAPTION_SHARED_CACHE')
    if shared:
        from prproducer.creative_audio_shared_cache import annotate_with_shared_cache
        return annotate_with_shared_cache(source, cache_dir, Path(shared), _gemini_caption_audio_local)
    return _gemini_caption_audio_local(source, cache_dir)


def _chunk_lengths(duration):
    starts = list(range(0, math.ceil(duration), 30))
    if len(starts) > 1 and duration - starts[-1] < 1:
        starts.pop()
    return {start: duration - start if start == starts[-1] else 30 for start in starts}


def _gemini_caption_audio_local(source, cache_dir=None):
    source = resolve_path(source)
    cache = Path(cache_dir or source.parent / ".creative_audio_captions")
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for data in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(data)
    digest.update((MODEL + VERSION + PROMPT).encode())
    key = digest.hexdigest()
    target = cache / (key + ".json")
    if target.exists():
        record = json.loads(target.read_text())
        validate(record["caption"], record["duration_seconds"])
        return record
    from semantic_case_annotation.caption_assets_shared import load_api_key
    api_key = os.environ.get('AUDIO_CAPTION_API_KEY') or load_api_key(Path(
        os.environ.get("AUDIO_CAPTION_API_KEY_FILE", str(API_KEY_FILE))))
    duration = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(source)], timeout=60))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid audio duration")
    lengths = _chunk_lengths(duration)
    starts = list(lengths)
    journal = cache / (key + '.attempts.jsonl')
    completed = _completed_chunks(journal, lengths)
    segments, descriptions, responses = [], [], []
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with tempfile.TemporaryDirectory(prefix="creative-gemini-audio-") as tmp:
        for start in starts:
            length = lengths[start]
            if start in completed:
                result, value = completed[start]
                print(f'Reuse verified audio caption chunk: {start:g}s-{start + length:g}s', flush=True)
            else:
                audio = Path(tmp) / "chunk.mp3"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", str(source), "-t", str(length), "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-b:a", "48k", str(audio)], check=True, capture_output=True, timeout=120)
                body = {"contents": [{"role": "user", "parts": [
                    {"text": PROMPT + f"\nChunk duration: {length:.4f} seconds."},
                    {"inlineData": {"mimeType": "audio/mp3", "data": base64.b64encode(audio.read_bytes()).decode()}}]}],
                    "generationConfig": {"temperature": 0, "maxOutputTokens": 2048, "thinkingConfig": {"thinkingBudget": 0}, "responseMimeType": "application/json"}}
                request = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"})
                tries = int(os.environ.get('GEMINI_AUDIO_MAX_ATTEMPTS', '4'))
                for attempt in range(tries):
                    try:
                        print(f'Gemini audio caption request: {source.name}, '
                              f'{start:g}s-{start + length:g}s, attempt {attempt + 1}/{tries}', flush=True)
                        with opener.open(request, timeout=300) as response:
                            result = json.load(response)
                        _record_chunk_response(journal, start, length, result)
                        value = _validated_chunk(result, length)
                        break
                    except urllib.error.HTTPError as error:
                        if error.code not in (429, 502, 503, 504) or attempt == tries - 1:
                            raise
                        delay = _rate_limit_delay(error) if error.code == 429 else (5, 15, 30, 60)[min(attempt, 3)]
                        # Optional pool of keys (comma separated, never logged): rotate on rate limits.
                        pool = [k for k in os.environ.get('AUDIO_CAPTION_API_KEY_POOL', '').split(',') if k]
                        if error.code == 429 and pool:
                            api_key = pool[(attempt + 1) % len(pool)]
                            request = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(), headers={
                                "Authorization": "Bearer " + api_key, "Content-Type": "application/json"})
                            delay = 20
                        print(f'Gemini audio HTTP {error.code}; retry after {delay:g}s', flush=True)
                    except (urllib.error.URLError, TimeoutError) as error:
                        if attempt == tries - 1:
                            raise
                        delay = (5, 15, 30, 60)[min(attempt, 3)]
                        print(f'Gemini audio {type(error).__name__}; '
                              f'retry after {delay:g}s', flush=True)
                    except (ValueError, KeyError, IndexError) as error:
                        if attempt == tries - 1:
                            raise
                        print(f'Gemini audio annotation invalid: {error}; '
                              f'relisten to the same {length:g}s chunk', flush=True)
                        body['contents'][0]['parts'][0]['text'] = (
                            PROMPT + f'\nChunk duration: {length:.4f} seconds.\n'
                            f'The previous annotation failed validation: {error}. '
                            'Listen to the complete attached audio again and return a complete '
                            'annotation covering this full chunk. Include audible silence or fades '
                            'where supported by listening; do not invent events or merely extend '
                            'timestamps without assessing the audio.')
                        request = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(),
                            headers={'Authorization': 'Bearer ' + api_key, 'Content-Type': 'application/json'})
                        continue
                    time.sleep(delay)
            descriptions.append(value["overall_description"])
            for segment in value["temporal_segments"]:
                segments.append({**segment, "start_seconds": round(start + segment["start_seconds"], 4), "end_seconds": round(start + min(length, segment["end_seconds"]), 4)})
            responses.append({"chunk_start": start, "usage": result.get("usageMetadata")})
    caption = validate({"overall_description": " ".join(descriptions), "temporal_segments": segments}, duration)
    record = {"version": VERSION, "model": MODEL, "source": str(source), "duration_seconds": duration, "coverage": "full_contiguous_30s_chunks", "caption": caption, "requests": responses}
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    temp.replace(target)
    return record

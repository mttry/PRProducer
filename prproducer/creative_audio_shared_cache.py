"""Opt-in reuse of verified Gemini audio annotations across creative cases."""
import fcntl
import hashlib
import json
import math
from pathlib import Path
import subprocess
import uuid


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp_' + uuid.uuid4().hex)
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def _identity(source, audio):
    digest = hashlib.sha256()
    with source.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    source_hash = digest.hexdigest()
    digest.update((audio.MODEL + audio.VERSION + audio.PROMPT).encode())
    duration = float(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_entries', 'format=duration',
        '-of', 'default=nw=1:nk=1', str(source)], timeout=60))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Invalid audio duration')
    lengths = audio._chunk_lengths(duration)
    return digest.hexdigest(), {
        'source_sha256': source_hash, 'model': audio.MODEL, 'version': audio.VERSION,
        'prompt_sha256': hashlib.sha256(audio.PROMPT.encode()).hexdigest(),
        'duration_seconds': duration, 'chunks': [[start, length] for start, length in lengths.items()]}


def _verified_record(path, identity, audio):
    try:
        record = json.loads(path.read_text())
        if (record.get('version') != identity['version'] or record.get('model') != identity['model']
                or record.get('coverage') != 'full_contiguous_30s_chunks'
                or not math.isclose(record['duration_seconds'], identity['duration_seconds'], abs_tol=1e-6)):
            return None
        audio.validate(record['caption'], identity['duration_seconds'])
        return record
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _copy_verified_chunks(source, target, lengths, audio, *, prefer_source=False):
    existing = audio._completed_chunks(target, lengths)
    for start, (response, _) in audio._completed_chunks(source, lengths).items():
        if start not in existing or (prefer_source and existing[start][0] != response):
            audio._record_chunk_response(target, start, lengths[start], response)


def _publish_complete_record(record, local_journal, shared_target, shared_journal, lengths, audio):
    # A completed caption and its chunk responses must come from the same producer.
    temporary = shared_journal.with_name(shared_journal.name + '.tmp_' + uuid.uuid4().hex)
    temporary.touch()
    _copy_verified_chunks(local_journal, temporary, lengths, audio)
    temporary.replace(shared_journal)
    _write_json(shared_target, record)


def annotate_with_shared_cache(source, cache_dir, shared_root, annotate_local):
    from prproducer import creative_audio_caption_gemini as audio
    source = audio.resolve_path(source)
    cache = Path(cache_dir or source.parent / '.creative_audio_captions')
    cache.mkdir(parents=True, exist_ok=True)
    shared_root.mkdir(parents=True, exist_ok=True)
    key, identity = _identity(source, audio)
    lengths = dict(identity['chunks'])
    local_target, local_journal = cache / (key + '.json'), cache / (key + '.attempts.jsonl')
    directory = shared_root / key
    with (shared_root / (key + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            matches = json.loads((directory / 'identity.json').read_text()) == identity
        except (OSError, ValueError):
            matches = False
        if not matches:
            if directory.exists():
                directory.rename(directory.with_name(directory.name + '.invalid_' + uuid.uuid4().hex))
            directory.mkdir()
            _write_json(directory / 'identity.json', identity)
        shared_target, shared_journal = directory / 'caption.json', directory / 'chunks.jsonl'
        local_record = _verified_record(local_target, identity, audio)
        shared_record = _verified_record(shared_target, identity, audio)
        if local_record is not None:
            if shared_record is None:
                _publish_complete_record(local_record, local_journal, shared_target,
                                         shared_journal, lengths, audio)
            return local_record
        if local_target.exists():
            local_target.rename(local_target.with_name(local_target.name + '.invalid_' + uuid.uuid4().hex))
        if shared_record is not None:
            _copy_verified_chunks(shared_journal, local_journal, lengths, audio, prefer_source=True)
            record = {**shared_record, 'source': str(source), 'shared_cache_source': str(shared_target)}
            _write_json(local_target, record)
            print(f'Reuse verified shared audio caption: {source.name}', flush=True)
            return record
        _copy_verified_chunks(shared_journal, local_journal, lengths, audio)
        try:
            record = annotate_local(source, cache_dir=cache)
        finally:
            # Partial success remains reusable after a later HTTP 429 or outage.
            _copy_verified_chunks(local_journal, shared_journal, lengths, audio)
        audio.validate(record['caption'], identity['duration_seconds'])
        _publish_complete_record(record, local_journal, shared_target, shared_journal, lengths, audio)
        return record

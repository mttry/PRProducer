"""Resolve template preview audio to independently annotated package downloads."""
from prp_config import alias_path
import hashlib
import json
from pathlib import Path
import re


def has_spoken_preview(candidate):
    """Positive speech/watermark evidence, including JSON-encoded audio captions."""
    value = candidate.get('caption') or ''
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            pass
    pending = [value]
    pattern = re.compile(
        r"\b(?:says?|saying|speaks?|speaking|announces?|announcing|interjects?|interjecting|utters?|uttering)\b"
        r"[^.!?\n]{0,70}\bpreview\b|\bspoken\s+['\"]?preview\b|"
        r"\bpreview['\"]?\s+watermark\b|\blyrics:\s*preview\b", re.I)
    while pending:
        part = pending.pop()
        if isinstance(part, dict):
            pending.extend(part.values())
        elif isinstance(part, list):
            pending.extend(part)
        elif isinstance(part, str):
            for match in pattern.finditer(part):
                evidence = part[max(0, match.start()-50):match.end()]
                if not re.search(r'\b(?:no|not|never|without|absence of)\b[^.!?\n]*$', evidence, re.I):
                    return True
    return False


def package_audio_candidate(candidate, cache_dir, *, annotate=None):
    source = alias_path(candidate.get('source_path', ''))
    named_preview = re.search(r'(?:^|[-_ .])preview(?:[-_ .]|$)', source.stem, re.I)
    spoken_preview = has_spoken_preview(candidate)
    if not (named_preview or spoken_preview):
        return candidate
    parts = source.parts
    try:
        index = parts.index('motion_array_download')
        if not parts[index + 1].isdigit() or parts[index + 2] != 'extracted':
            return candidate
        case = Path(*parts[:index + 2])
        metadata = json.loads((case / 'metadata.json').read_text())
        record = metadata.get('mp3') or {}
        package = alias_path(record.get('local_path', ''))
        if not package.resolve().is_relative_to((case / 'package').resolve()) or not package.is_file():
            return candidate
        if not package.stat().st_size or (record.get('size') and package.stat().st_size != record['size']):
            return candidate
    except (OSError, ValueError, IndexError):
        return candidate
    digest = hashlib.sha256(package.read_bytes()).hexdigest()
    if annotate is None:
        from prproducer.creative_audio_caption_gemini import caption_audio
        annotate = caption_audio
    cache = Path(cache_dir) / digest
    annotation = annotate(package, cache_dir=cache)
    # A package audio track may differ in length, content or watermark status.
    # No caption, ranking score or duration from the preview is transferable.
    return {'sha256': digest, 'name': package.name, 'source_path': str(package),
            'path': str(package), 'media_type': 'audio', 'aclass': 'audio',
            'duration_seconds': annotation['duration_seconds'],
            'caption': json.dumps(annotation['caption'], ensure_ascii=False),
            '_audio_caption_cache_dir': str(cache),
            'package_audio_origin': {'case_id': case.name, 'metadata': str(case/'metadata.json'),
                                     'preview_source': str(source),
                                     'preview_sha256': candidate.get('sha256')}}

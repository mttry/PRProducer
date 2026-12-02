"""Timestamp-grounded AssetCollector selection, before Editor receives any media."""
from prp_config import CAPTION_API_KEY, CAPTION_BASE_URL, CAPTION_MODEL
import copy
import hashlib
import json
import math
import re
from pathlib import Path
import subprocess


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def probe_duration(path):
    value = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries',
        'format=duration', '-of', 'default=nw=1:nk=1', str(path)], timeout=90))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'Invalid media duration: {path}')
    return value


def bind_caption_source(record, path):
    """A copied file may reuse evidence only after its bytes match the caption source."""
    path = Path(path)
    if record.get('source') == str(path):
        return record
    original = Path(record.get('source') or '/nonexistent')
    def digest(source):
        result = hashlib.sha256()
        with source.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024*1024), b''):
                result.update(chunk)
        return result.digest()
    if (not original.is_file() or original.stat().st_size != path.stat().st_size
            or digest(original) != digest(path)):
        raise ValueError('Temporal evidence source differs from prepared media')
    return {**record, 'source': str(path), 'caption_original_source': record['source']}


def selected_caption(caption, start, end):
    segments = []
    for segment in caption['temporal_segments']:
        lo, hi = max(start, segment['start_seconds']), min(end, segment['end_seconds'])
        if hi > lo:
            segments.append({'start_seconds': round(lo-start, 6),
                'end_seconds': round(hi-start, 6), 'description': segment['description']})
    if not segments:
        raise ValueError('Selected interval has no timestamped caption evidence')
    return {'overall_description': ' '.join(dict.fromkeys(s['description'] for s in segments)),
            'temporal_segments': segments}


def positive(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def selection_errors(value, sources, request, durations=None):
    if not isinstance(value, dict) or not positive(value.get('target_duration_seconds')):
        return ['Expected a finite positive target_duration_seconds']
    target = value['target_duration_seconds']
    explicit = request.get('project', {}).get('target_duration_sec')
    errors = []
    if explicit is not None and (not positive(explicit) or abs(target-explicit) > .001):
        errors.append('Respect the original explicit project duration')
    rows = value.get('assets')
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        return errors + ['Expected asset selection objects']
    if sorted(str(r.get('asset_order')) for r in rows) != sorted(str(s['asset_order']) for s in sources):
        return errors + ['Every source must appear exactly once']
    by_order = {s['asset_order']: s for s in sources}
    for row in rows:
        source = by_order[row['asset_order']]
        duration = row.get('insertion_duration_seconds')
        if not positive(duration) or duration > target + .001:
            errors.append(f"Invalid insertion duration: {row['asset_order']}")
            continue
        if source['type'] in ('video', 'audio'):
            start, end = row.get('source_start_seconds'), row.get('source_end_seconds')
            if not (isinstance(start, (int, float)) and not isinstance(start, bool)
                    and math.isfinite(start) and start >= 0 and positive(end)
                    and start < end <= source['duration_seconds'] + .001
                    and abs(end-start-duration) <= .001):
                errors.append(f"Invalid source range or duration mismatch: {row['asset_order']}")
        elif row.get('source_start_seconds') is not None or row.get('source_end_seconds') is not None:
            errors.append('Static assets have no source time range')
        bound = (durations or {}).get(row['asset_order'])
        if bound and not bound['min'] - .001 <= duration <= bound['max'] + .001:
            errors.append(f"Asset {row['asset_order']}: insertion_duration_seconds must be within "
                          f"[{bound['min']}, {bound['max']}] (fixed by AssetCollector timing)")
    return errors


def crop_media(source, kind, start, end, output_dir):
    source, output_dir = Path(source), Path(output_dir)
    if not (0 <= start < end <= probe_duration(source) + .001):
        raise ValueError('Invalid source crop range')
    output_dir.mkdir(parents=True, exist_ok=True)
    streams = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams',
        '-of', 'json', str(source)], timeout=90))['streams']
    alpha = any(s.get('pix_fmt', '').startswith(('rgba', 'argb', 'bgra', 'abgr', 'yuva', 'gbrap'))
                for s in streams if s.get('codec_type') == 'video')
    suffix = '.wav' if kind == 'audio' else '.mov' if alpha else '.mp4'
    signature = f'{source.resolve()}:{source.stat().st_size}:{source.stat().st_mtime_ns}:{start}:{end}'
    target = output_dir / (hashlib.sha256(signature.encode()).hexdigest()[:20] + suffix)
    if target.exists():
        if abs(probe_duration(target)-(end-start)) > .1:
            raise ValueError('Cached crop has an unexpected duration')
        return target
    temporary = target.with_name(target.stem + '.partial' + suffix)
    command = ['ffmpeg', '-v', 'error', '-y', '-i', str(source), '-ss', str(start), '-t', str(end-start)]
    if kind == 'audio':
        command += ['-map', '0:a:0', '-c:a', 'pcm_s16le']
    else:
        command += ['-map', '0:v:0', '-map', '0:a?', '-c:v',
                    'prores_ks' if alpha else 'libx264', '-threads', '2']
        command += ['-profile:v', '4', '-pix_fmt', 'yuva444p10le'] if alpha else ['-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p']
        command += ['-c:a', 'aac']
    subprocess.run(command + [str(temporary)], check=True, capture_output=True, timeout=900)
    if abs(probe_duration(temporary)-(end-start)) > .1:
        raise ValueError('Rendered crop has an unexpected duration')
    temporary.replace(target)
    return target


def caption_video(source, directory, client=None):
    from semantic_case_annotation.pipeline import sample_visual_media
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    frames, metadata = sample_visual_media(Path(source), directory/'frames', 'video', 16, 120)
    if client is None:
        from semantic_case_annotation.caption_assets_qwen36 import Qwen36CaptionClient
        class EvidenceClient(Qwen36CaptionClient):
            def _post(self, *args, **kwargs):
                response = super()._post(*args, **kwargs)
                with (directory/'raw_responses.jsonl').open('a') as handle:
                    handle.write(json.dumps(response, ensure_ascii=False)+'\n')
                # qwen38-27b-xp may wrap the object as {"answer": {...}}, as creative_caption_input
                # already handles for visual captions; unwrap before schema validation.
                for choice in response.get('choices', []):
                    message = choice.get('message', {})
                    content = message.get('content', '') or ''
                    tagged = re.fullmatch(r'\s*<answer>(.*)</answer>\s*', content, re.S)
                    if tagged:   # some replies wrap the JSON in <answer> tags
                        content = message['content'] = tagged.group(1)
                    try:
                        value = json.loads(content)
                    except (ValueError, TypeError):
                        continue
                    if isinstance(value, dict) and set(value) == {'answer'} and isinstance(value['answer'], dict):
                        message['content'] = json.dumps(value['answer'], ensure_ascii=False)
                return response
        client = EvidenceClient(model=CAPTION_MODEL, route_api_keys={CAPTION_MODEL: CAPTION_API_KEY},
            base_url=CAPTION_BASE_URL,
            timeout=120, retries=3, max_tokens=4096,
            attempt_usage_log=directory/'attempts.jsonl')
    schema = {'type': 'object', 'required': ['overall_description', 'temporal_segments'],
        'properties': {'overall_description': {'type': 'string'}, 'temporal_segments': {
            'type': 'array', 'items': {'type': 'object',
                'required': ['start_seconds', 'end_seconds', 'description'],
                'properties': {'start_seconds': {'type': 'number'}, 'end_seconds': {'type': 'number'},
                               'description': {'type': 'string'}}}}}}
    prompt = ('Describe this source video in English for an editing asset selector. '
        'The 16 images are in chronological order, sampled with the training sampler. '
        'Give an overall description and timestamped temporal_segments covering the source. '
        'Describe visible subjects, changes, entrances, exits, empty intervals and useful holds. '
        'Do not invent events between sampled observations. All times are SOURCE seconds. '
        'Source metadata and exact image timestamps: '+json.dumps(metadata)+
        # An example rather than the raw schema: given the schema, the model sometimes returns the schema.
        '\nReturn only a JSON object of this form (your own content, times in source seconds): '
        '{"overall_description": "<what the whole source shows>", "temporal_segments": '
        '[{"start_seconds": 0.0, "end_seconds": 2.5, "description": "<what happens in this span>"}]}')
    caption, usage = client.call(prompt, frames, 'temporal_video_caption', schema)
    from prproducer.audio_caption_input import validate
    caption = validate(caption, probe_duration(source))
    record = {'source': str(source), 'model': client.model, 'caption': caption,
        'duration_seconds': probe_duration(source), 'sample_times_seconds': metadata['sample_times_seconds'],
        'media_metadata': metadata, 'usage': usage}
    save(directory/'caption.json', record)
    return record


def prepare_temporal_sources(plan, request, prepared, audio, directory, durations=None):
    """durations: optional {asset_order: {'min', 'max'}} insertion lengths fixed beforehand
    (composite timing budget); the selector then only chooses which source span to use."""
    """Return a planning request and cropped bindings; original request/media remain intact."""
    from prproducer.creative_plan_adapter import adapt
    from prproducer.creative_two_stage import structured_call
    from prproducer.creative_audio_caption_gemini import gemini_caption_audio
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    prepared, audio = copy.deepcopy(prepared), copy.deepcopy(audio)
    records, sources = {}, []
    for ordinal, step in enumerate(adapt(plan)):
        item = step['source']; kind = item['type']; saved = prepared[ordinal]
        source = {'asset_order': item['asset_order'], 'type': kind,
                  'acquisition': {k: v for k, v in item.items() if not k.startswith('_')},
                  'prepared_source': copy.deepcopy(saved)}
        if kind in ('video', 'audio'):
            path = Path(saved['path']); source['duration_seconds'] = probe_duration(path)
            cache = directory/f'asset_{ordinal:03d}'
            if kind == 'video':
                evidence_path = cache/'caption.json'
                record = json.loads(evidence_path.read_text()) if evidence_path.exists() else None
                if record and record.get('source') != str(path):   # the media was re-prepared (e.g. stretched)
                    cache = cache/hashlib.md5(str(path).encode()).hexdigest()[:10]
                    evidence_path = cache/'caption.json'
                    record = json.loads(evidence_path.read_text()) if evidence_path.exists() else None
                if not record:
                    record = caption_video(path, cache)
            else:
                record = audio.get(str(path), {})
                if record.get('model') != 'gemini-2.5-flash' or not record.get('caption', {}).get('temporal_segments'):
                    record = gemini_caption_audio(path, cache/'audio_caption')
            record = bind_caption_source(record, path)
            records[ordinal] = record
            source['timestamped_caption'] = record['caption']
        sources.append(source)
    save(directory/'source_temporal_captions.json', sources)
    payload = {'original_request': request, 'sources': sources}
    if durations:
        payload['required_insertion_durations'] = [{'asset_order': k, 'min_seconds': v['min'], 'max_seconds': v['max']}
                                                    for k, v in sorted(durations.items())]
    system = '''You are AssetCollector's temporal source selector. Sources are frozen.
Choose a coherent target_duration_seconds for the requested finished sequence, respecting
any explicit user/project duration. For EVERY asset choose insertion_duration_seconds.
For video/audio also choose source_start_seconds and source_end_seconds based on its
timestamped content: their difference MUST equal insertion_duration_seconds, fit within
the real source, and not exceed target_duration_seconds. Prefer complete useful motion
and avoid empty/inappropriate sections. No looping, stretching or acquisition. Static
images/text have null source_start_seconds/source_end_seconds. Reason about opening,
hold and ending together; avoid a long soundtrack/effect extending a short intro.
Do not require all assets to fill the sequence. Keep original query, source identities
and content unchanged. These numeric choices prepare physical source crops, not Editor
tool calls. Return only {"target_duration_seconds": number, "assets": [{"asset_order":
integer, "insertion_duration_seconds": number, "source_start_seconds": number|null,
"source_end_seconds": number|null, "reason": string}]}.'''
    if durations:
        system += '''
required_insertion_durations in the payload are fixed by the film's timing budget:
every listed asset's insertion_duration_seconds MUST lie within its [min_seconds, max_seconds]
(equal bounds mean an exact length). For those assets choose only which part of the source
to use. A video/audio source shorter than its required length cannot be used: say so in reason.'''
    cached = directory/'source_selection.json'
    selection = json.loads(cached.read_text()) if cached.exists() else None
    if selection is None or selection_errors(selection, sources, request, durations):   # absent or stale
        selection = structured_call(system, payload, directory/'selection_calls',
                                    lambda v: selection_errors(v, sources, request, durations))
    errors = selection_errors(selection, sources, request, durations)
    if errors:
        raise ValueError(str(errors))
    save(cached, selection)
    by_order = {row['asset_order']: row for row in selection['assets']}
    for ordinal, step in enumerate(adapt(plan)):
        row = by_order[step['asset_order']]; saved = prepared[ordinal]
        saved['temporal_selection'] = copy.deepcopy(row)
        kind = step['source']['type']
        if kind not in ('video', 'audio'):
            continue
        original = Path(saved['path']); start = row['source_start_seconds']; end = row['source_end_seconds']
        cropped = crop_media(original, kind, start, end, directory/'cropped')
        caption = selected_caption(records[ordinal]['caption'], start, end)
        saved['source_provenance'] = {'original_path': str(original),
            'source_start_seconds': start, 'source_end_seconds': end}
        saved['path'] = str(cropped)
        saved['caption'] = json.dumps(caption, ensure_ascii=False)
        saved['source_metadata'] = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-show_format', '-show_streams', '-of', 'json', str(cropped)], timeout=90))
        saved['duration_seconds'] = probe_duration(cropped)
        if kind == 'audio':
            audio[str(cropped)] = {**records[ordinal], 'source': str(cropped),
                'caption': caption, 'duration_seconds': saved['duration_seconds'],
                'source_provenance': saved['source_provenance'], 'coverage': 'selected_interval_rebased'}
    updated = copy.deepcopy(request)
    updated.setdefault('project', {})['target_duration_sec'] = selection['target_duration_seconds']
    save(directory/'planning_request.json', updated)
    save(directory/'prepared_assets.json', {'prepared': prepared, 'audio': audio})
    return updated, prepared, audio

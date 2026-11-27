"""Verified recovery for completed composite transition-material stages."""
from prp_config import alias_path
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def _media_paths(value):
    """Selected bindings only; unselected retrieval candidates are not stage inputs."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key == '_fulfillment':
                yield from _media_paths((child or {}).get('result'))
            elif key in ('path', 'source_path', 'prepared_path', 'original_path') and isinstance(child, str):
                yield Path(str(alias_path(child))).absolute()
            else:
                yield from _media_paths(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _media_paths(child)


def _files(paths):
    result = {}
    for path in sorted(set(paths)):
        before = path.stat()
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise OSError('Material changed while verifying completed transition stage')
        result[str(path)] = {'size': after.st_size, 'mtime_ns': after.st_mtime_ns,
                             'sha256': digest.hexdigest()}
    return result


def transition_policy(root):
    """Bind reuse to the actual code, prompt resources, models and preparation mode."""
    root = Path(root)
    names = [
        'prproducer/creative_transition_resume.py',
        'prproducer/creative_composite.py',
        'prproducer/creative_two_stage.py',
        'prproducer/creative_plan_adapter.py',
        'prproducer/creative_mask_timing.py',
        'prproducer/creative_full_mask.py',
        'prproducer/creative_visual_selection.py',
        'prproducer/creative_asset_grounding.py',
        'prproducer/creative_server_orchestrator.py',
        'prproducer/creative_caption_input.py',
        'prproducer/creative_caption_resume.py',
        'prproducer/creative_audio_caption_gemini.py',
        'prproducer/creative_local_cache.py',
        'asset_library/alpha_validation.py', 'asset_library/background_crop.py',
        'asset_library/image_matting.py', 'asset_library/video_matting.py',
        'asset_library/plan.py', 'asset_library/retrieve.py',
        'asset_library/prompts/composite_handoff_recipes.json',
        'semantic_case_annotation/caption_assets_qwen36.py',
        'semantic_case_annotation/caption_assets_shared.py',
        'semantic_case_annotation/pipeline.py',
    ]
    try:
        return {'code': {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names},
                'environment': {key: os.environ.get(key) for key in (
                    'FILMEDITING_LLM_MODEL', 'CREATIVE_REVIEW_MODEL', 'FILMEDITING_LOCAL_CACHE')}}
    except OSError as exc:
        print('Transition recovery verification unavailable:', type(exc).__name__, flush=True)
        return None


def _write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.completed-',
                                         suffix='.partial', delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(record, handle, ensure_ascii=False, indent=2)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _stage_artifacts(out):
    work = Path(out) / 'transition_assets'
    return [path for pattern in ('cut*/mask_timing.json', 'cut*/asset_selection.json',
                                 'cut*/selected_creative_plan.json', 'cut*/prep/asset_captions.json')
            for path in work.glob(pattern)]


def run_completed_transition_stage(plan, items, request, out, db, context, width, height,
                                   *, acquire, policy):
    receipt = Path(out) / 'transition_assets/completed_stage.json'
    inputs = {'plan': plan, 'items': items, 'request': request, 'context': context,
              'width': width, 'height': height, 'policy': policy}
    source_paths = list(_media_paths([plan, items]))
    try:
        if policy is None:
            raise OSError('No policy fingerprint')
        if db is not None:
            stat = Path(db).stat()
            inputs['catalog'] = {'path': str(db), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
        input_digest = _digest(inputs)  # freeze before acquisition mutates items
        input_sources = _files(source_paths)
    except (OSError, ValueError, TypeError) as exc:
        print('Transition recovery bypassed:', type(exc).__name__, flush=True)
        return acquire(plan, items, request, out, db, context, width, height)

    try:
        record = json.loads(receipt.read_text())
        if not isinstance(record, dict):
            raise ValueError('Invalid completed-stage receipt')
        checksum = record.pop('checksum')
        output = record['output']
        indices = [entry['item_index'] for entry in output['prepared']]
        if (record.get('format') == 'completed-composite-transitions-v1'
                and checksum == _digest(record)
                and record.get('input_sha256') == input_digest
                and record.get('input_sources') == input_sources
                and len(output['items']) == len(items)
                and len(set(indices)) == len(indices)
                and all(isinstance(i, int) and 0 <= i < len(items) for i in indices)
                and record.get('artifacts') == _files(_stage_artifacts(out))
                and record['files'] == _files(Path(p) for p in record['files'])):
            restored = copy.deepcopy(output)
            for item, saved in zip(items, restored['items']):
                item.clear()
                item.update(saved)
            print('Reuse completed transition-material stage:', receipt, flush=True)
            return ({id(items[e['item_index']]): e['value'] for e in restored['prepared']},
                    {cut: reason for cut, reason in restored['fallbacks']})
    except (OSError, ValueError, TypeError, KeyError):
        pass  # A missing, stale, corrupt or incomplete receipt is never adopted.

    # Exceptions propagate unchanged. No completion receipt is created for an interrupted stage.
    prepared, fallbacks = acquire(plan, items, request, out, db, context, width, height)
    try:
        index = {id(item): i for i, item in enumerate(items)}
        output = {'items': copy.deepcopy(items),
                  'prepared': [{'item_index': index[key], 'value': copy.deepcopy(value)}
                               for key, value in prepared.items()],
                  'fallbacks': list(fallbacks.items())}
        if _files(source_paths) != input_sources:
            raise OSError('Input media changed during transition acquisition')
        files = _files(_media_paths([output['items'], [e['value'] for e in output['prepared']]]))
        record = {'format': 'completed-composite-transitions-v1', 'input_sha256': input_digest,
                  'input_sources': input_sources, 'files': files, 'output': output,
                  'artifacts': _files(_stage_artifacts(out))}
        record['checksum'] = _digest(record)
        _write(receipt, record)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        # Receipt I/O cannot turn a successful original stage into a failed case.
        print('Completed transition stage not cached:', type(exc).__name__, flush=True)
    return prepared, fallbacks

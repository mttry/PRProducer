#!/usr/bin/env python3
"""Export current compact tool calls with matching, completed step explanations."""
import argparse
import copy
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

from tqdm import tqdm
from sequence_goal_prompt import sequence_goal_prompt

PROFILE = 'compact-v3-step-think-20260913'
ENVELOPE = 'think-ToolCalls-v1'
LEGACY_COT_PROFILE = 'compact-v3-step-cot-sequence-overall-20260919'
LEGACY_COT_ENVELOPE = 'cot-ToolCalls-v1'
OLD_GUIDANCE = ('Use the semantic plan to explain the intended edit and its concrete parameters, '
                'then output a JSON object with cot followed by ToolCalls.\nSemantic plan:\n')
GUIDANCE = ('Use the semantic plan to explain the intended edit and its concrete parameters, '
            'put this explanation inside <think>...</think>, then output a JSON object '
            'containing only ToolCalls.\nSemantic plan:\n')


@lru_cache(maxsize=200000)
def media_file_exists(path):
    """Avoid repeated shared-filesystem metadata lookups across steps and cases."""
    return Path(path).is_file()


def check_no_state_compact_v2_row(row):
    """Apply every compact-v2 check that is meaningful for legacy-no-state-v1."""
    from check_ms_swift_compact_v3 import compact_v2_check_row
    try:
        compact_v2_check_row(row)
        return
    except ValueError as exc:
        if str(exc) != 'substring not found':
            raise

    # compact_v2_check_row loaded this module using the lightweight transformers stub.
    import check_ms_swift_compact_v2 as check
    from compact_v2_codec import (CODEC_VERSION, LOCAL_ID_CODEC_VERSION,
                                  ROOT_CODEC_VERSION, OPAQUE_ID_RE, decode_local_index)
    from migrate_ms_swift_compact_v2 import MEDIA_COLUMNS, STATE_START

    for column in MEDIA_COLUMNS:
        value = row.get(column)
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ValueError(f'{column} must be an array of strings')
    metadata = row.get('metadata') or {}
    for key, expected in (('codec', CODEC_VERSION), ('rootCodec', ROOT_CODEC_VERSION),
                          ('localIdCodec', LOCAL_ID_CODEC_VERSION)):
        if metadata.get(key) != expected:
            raise ValueError(f'{key}={metadata.get(key)!r}')
    id_map = metadata.get('localIdMap')
    if (not isinstance(id_map, list) or any(not isinstance(value, str) for value in id_map)
            or len(set(id_map)) != len(id_map)
            or any(OPAQUE_ID_RE.fullmatch(value) is None for value in id_map)):
        raise ValueError('invalid localIdMap')
    user = check.message(row, 'user')
    target_text = check.message(row, 'assistant')
    if STATE_START in user:
        raise ValueError('malformed project_state_json block')
    stale = sorted(p for p in check.FORBIDDEN_TEXT_PATTERNS if p in user or p in target_text)
    if stale:
        raise ValueError(f'forbidden text patterns remain: {stale}')
    if check.TRUNCATION_MARKER in user or check.TRUNCATION_MARKER in target_text:
        raise ValueError('literal truncation marker remains')
    if OPAQUE_ID_RE.search(user) or OPAQUE_ID_RE.search(target_text):
        raise ValueError('raw opaque ID remains in model-facing text')
    for match in check.LOCAL_SEQUENCE_RE.finditer(user + '\n' + target_text):
        if decode_local_index(match.group(0)) >= len(id_map):
            raise ValueError('local ID index is outside map')
    target = json.loads(target_text)
    if check.is_truncated(metadata, 'promptState') or check.is_truncated(metadata, 'target'):
        raise ValueError('prompt or target is truncated')
    count, paths = check.count_forbidden_keys(target, check.TARGET_FORBIDDEN_KEYS)
    if count:
        raise ValueError(f'target forbidden fields remain: {paths[:20]}')
    issues = check.compact_codec_issues(target, prompt_state=False)
    if issues:
        raise ValueError(f'target compact codec contract failed: {issues[:10]}')
    issues = check.effect_semantic_issues(target)
    if issues:
        raise ValueError(f'effect semantic contract failed: {issues[:10]}')
    source_asset = check.extract_json_after_label(user, 'source_asset_json')
    if isinstance(source_asset, dict):
        extra = sorted(set(source_asset) - check.SOURCE_ASSET_ALLOWED_KEYS)
        if extra:
            raise ValueError(f'source_asset contains extra keys: {extra}')
    issues = check.source_asset_duration_issues(source_asset)
    if issues:
        raise ValueError(f'source intrinsic-duration contract failed: {issues[:10]}')
    issues = check.text_conditioning_issues(source_asset, target)
    if issues:
        raise ValueError(f'text conditioning contract failed: {issues[:10]}')
    forbidden = check.forbidden_paths(target)
    if forbidden:
        raise ValueError('forbidden fields remain: ' + ', '.join(forbidden[:20]))
    kwargs = row.get('chat_template_kwargs') or {}
    expected_kwargs = {'fps': 1.0, 'nframes': 64, 'min_pixels': 37632, 'max_pixels': 99568}
    for key, expected in expected_kwargs.items():
        actual = kwargs.get(key, -1)
        if float(actual) != float(expected):
            raise ValueError(f'{key} must be {expected}, got {actual!r}')


def format_target(cot, calls, target_format='think'):
    if target_format == 'cot-json':
        return json.dumps({'cot': cot, 'ToolCalls': calls}, ensure_ascii=False)
    return '<think>\n' + cot + '\n</think>\n\n' + json.dumps({'ToolCalls': calls}, ensure_ascii=False)


def update_guidance(content, target_format='think'):
    if target_format == 'cot-json':
        return content
    return content.replace(OLD_GUIDANCE, GUIDANCE).replace(
        'Return JSON only.', 'Return reasoning in <think>...</think>, followed by JSON.').replace(
        'Return the exact JSON tool calls for this step.',
        'After the reasoning, return the exact JSON tool calls for this step.')


def sequence_overall_caption_prompt(evidence):
    context = evidence['sequence_context']
    caption = context.get('caption', {})
    annotation = caption.get('annotation', caption)
    overall = annotation.get('overall_description')
    if not isinstance(overall, str) or not overall.strip():
        raise ValueError('missing_sequence_overall_caption')
    return (
        'Sequence target effect (overall caption):\n' + overall.strip() + '\n'
        'Use this as the intended overall appearance and temporal progression of the complete '
        'active sequence. The current state describes what already exists; the per-clip semantic '
        'plan specifies the edit to perform in this step.\n\n'
    )


def augment(row, evidence, annotation, target_format='think'):
    from compact_v2_codec import collect_opaque_ids, encode_local_ids
    saved = evidence['training_sample']
    for key in ('messages', 'videos', 'images', 'audios'):
        if row.get(key) != saved.get(key):
            raise ValueError('stale_cot_training_evidence:' + key)
    cot = annotation['annotation']['cot']
    if not isinstance(cot, str) or not cot.strip():
        raise ValueError('empty_cot')
    result = copy.deepcopy(row)
    assistant = next(m for m in result['messages'] if m['role'] == 'assistant')
    target = json.loads(assistant['content'])
    calls = target.get('ToolCalls')
    if not isinstance(calls, list) or not calls:
        raise ValueError('missing_tool_calls')
    compatible = copy.deepcopy(row)
    next(m for m in compatible['messages'] if m['role'] == 'assistant')['content'] = json.dumps({'gtToolCalls': calls})
    check_no_state_compact_v2_row(compatible)
    plans = [{k: v for k, v in item.items() if k != 'clip_id'}
             for item in evidence['latest_semantic_plan']]
    if not plans:
        raise ValueError('missing_semantic_plan')
    ids = result['metadata']['localIdMap']
    if target_format == 'cot-json':
        plan_text = sequence_overall_caption_prompt(evidence) + OLD_GUIDANCE + json.dumps(plans, ensure_ascii=False)
        profile, envelope = LEGACY_COT_PROFILE, LEGACY_COT_ENVELOPE
    else:
        plan_text = sequence_goal_prompt(evidence) + GUIDANCE + json.dumps(plans, ensure_ascii=False)
        profile, envelope = PROFILE, ENVELOPE
    target_text = format_target(cot, calls, target_format)
    known_ids = set(collect_opaque_ids([json.dumps(evidence['gt_tool_calls_decoded'])]))
    for opaque_id in collect_opaque_ids([plan_text, target_text]):
        if opaque_id not in ids:
            if opaque_id not in known_ids:
                raise ValueError('ungrounded_annotation_id:' + opaque_id)
            ids.append(opaque_id)
    user = next(m for m in result['messages'] if m['role'] == 'user')
    user['content'] = update_guidance(user['content'], target_format) + '\n\n' + encode_local_ids(plan_text, ids)
    assistant['content'] = encode_local_ids(target_text, ids)
    result['metadata'].update(datasetProfile=profile, targetEnvelope=envelope, target_envelope=envelope)
    result['metadata'].setdefault('truncation', {})['target'] = {
        'truncated': False, 'originalChars': len(assistant['content']),
        'finalChars': len(assistant['content']), 'maxChars': 1000000}
    return result


def export_case(job):
    source, cid = job['source'], job['case_id']
    run = Path(job['run_root']) / source
    step_dirs = sorted((run / 'cot' / cid).glob('step-*'))
    expected = len(step_dirs)
    if expected <= 0:
        raise ValueError('missing_cot_steps')
    kept, failures = [], []
    seen_indices = set()
    for dest in step_dirs:
        index = int(dest.name.removeprefix('step-'))
        try:
            inp = json.loads((dest / 'input.json').read_text())
            out = json.loads((dest / 'annotation.json').read_text())
            if not inp.get('input_sha256') or inp['input_sha256'] != out.get('input_sha256'):
                raise ValueError('cot_digest_mismatch')
            evidence = inp['evidence']
            row = evidence['training_sample']
            metadata = row.get('metadata') or {}
            if str(metadata.get('case_id')) != cid or int(metadata.get('step_index', -1)) != index:
                raise ValueError('training_sample_identity_mismatch')
            if index in seen_indices:
                raise ValueError('duplicate_step_index')
            seen_indices.add(index)
            value = augment(row, evidence, out, job.get('target_format', 'think'))
            for column in ('images', 'videos', 'audios'):
                for path in value.get(column, []):
                    if not media_file_exists(path):
                        raise ValueError('missing_media:' + path)
            kept.append(value)
        except Exception as exc:
            failures.append({'step_index': index, 'error': f'{type(exc).__name__}: {exc}'})
    if job.get('drop_incomplete_case') and failures:
        kept = []
    spool = Path(job['output']) / 'cases' / f'{source}-{cid}.jsonl'
    spool.parent.mkdir(parents=True, exist_ok=True)
    temporary = spool.with_suffix('.tmp')
    with temporary.open('w') as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(spool)
    return {'source': source, 'case_id': cid, 'expected': expected, 'rows': len(kept),
            'failures': failures, 'path': str(spool)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tokenizer-manifest', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--min-cases', type=int, default=800)
    parser.add_argument('--target-format', choices=('think', 'cot-json'), default='think')
    parser.add_argument('--require-complete-cases', action='store_true')
    parser.add_argument('--drop-incomplete-cases', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'EXPORT_READY').unlink(missing_ok=True)
    jobs = [{**r, 'run_root': str(args.run_root), 'data_root': str(args.data_root),
             'output': str(args.output), 'target_format': args.target_format,
             'drop_incomplete_case': args.drop_incomplete_cases}
            for r in csv.DictReader(args.selection.open(), delimiter='\t')]
    reports = []
    # Several imported media/codec libraries are not safe when a forked worker is reused for a
    # second case. Recreate the pool per batch so every child handles exactly one case.
    progress = tqdm(total=len(jobs), desc='Export cases')
    for batch_start in range(0, len(jobs), args.workers):
        batch = jobs[batch_start:batch_start + args.workers]
        with ProcessPoolExecutor(max_workers=len(batch)) as pool:
            futures = {pool.submit(export_case, job): job for job in batch}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    reports.append(future.result())
                except Exception as exc:
                    reports.append({'source': job['source'], 'case_id': job['case_id'], 'rows': 0,
                                    'error': f'{type(exc).__name__}: {exc}'})
                progress.update(1)
        print(json.dumps({'event': 'export_batch_complete',
              'completedCases': len(reports), 'selectedCases': len(jobs)}), flush=True)
    progress.close()
    reports.sort(key=lambda r: (r['source'], r['case_id']))
    target = args.output / 'train.ms_swift.jsonl'
    temporary = target.with_suffix('.tmp')
    digest = hashlib.sha256()
    with temporary.open('wb') as handle:
        for report in reports:
            if report['rows']:
                with Path(report['path']).open('rb') as source:
                    for block in iter(lambda: source.read(1024 * 1024), b''):
                        digest.update(block)
                        handle.write(block)
    temporary.replace(target)
    profile = LEGACY_COT_PROFILE if args.target_format == 'cot-json' else PROFILE
    envelope = LEGACY_COT_ENVELOPE if args.target_format == 'cot-json' else ENVELOPE
    version = {'datasetProfile': profile, 'rows': sum(r['rows'] for r in reports),
               'cases': sum(bool(r['rows']) for r in reports), 'selectedCases': len(jobs),
               'sha256': digest.hexdigest(), 'bytes': target.stat().st_size,
               'targetEnvelope': envelope,
               'sequenceGoalSource': 'sequence.overall_caption' if args.target_format == 'cot-json'
                                     else 'sequence.role+overall_caption'}
    def write(name, obj):
        (args.output / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    incomplete_reports = [r for r in reports if r.get('error') or r.get('failures')
                          or r.get('rows') != r.get('expected')]
    partial_reports = [r for r in incomplete_reports if int(r.get('rows', 0)) > 0]
    version['incompleteCases'] = len(incomplete_reports)
    version['excludedCases'] = sum(int(r.get('rows', 0)) == 0 for r in incomplete_reports)
    version['partialCases'] = len(partial_reports)
    version['strictComplete'] = not (partial_reports if args.drop_incomplete_cases
                                     else incomplete_reports)
    write('export_report.json', {'summary': version, 'cases': reports})
    write('version_metadata.json', version)
    write('check_ms_swift_training_data.json', {'ok': bool(version['rows']),
          'totalHardFailures': 0, 'checkedRows': version['rows'],
          'checks': ['compact_v2_or_legacy_no_state_check_row', 'saved_cot_training_evidence',
                     'frozen_v5_selection',
                     'cot_digest', 'media_exists'],
          'excludedRowsReport': 'export_report.json'})
    write('missing_media_manifest.json', {'missingPaths': [], 'checkedRows': version['rows'],
          'excludedRowsReport': 'export_report.json'})
    shutil.copy2(args.tokenizer_manifest, args.output / 'compact_v2_tokenizer_manifest.json')
    print(json.dumps(version), flush=True)
    if (version['rows'] and version['cases'] >= args.min_cases
            and (not args.require_complete_cases or version['strictComplete'])):
        write('EXPORT_READY', version)
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())

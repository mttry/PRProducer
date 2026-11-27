"""CPU-only paired input ablation; preserve every frozen state, medium and target."""
import argparse
import copy
import hashlib
import json
import re
import shutil
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from compact_v2_codec import decode_local_ids, encode_local_ids
from prproducer.validation60_holdout import load_holdout

VARIANTS = ('source-caption-with-plan', 'source-caption-overall-only')
PARENT = ROOT / 'geometry-sft-full-20261013/sft-training-ready-20261017-v2'
PLAN_INSTRUCTION = ('Use the semantic plan to explain the intended edit and its concrete parameters '
    'inside <think>...</think>. Then return a JSON object containing only ToolCalls.\nSemantic plan:\n')
GOAL_EXPLANATION = ('Use this as the intended overall appearance and temporal progression of the complete '
    'active sequence. The current state describes what already exists; the per-clip semantic '
    'plan specifies the edit to perform in this step.')
OVERALL_INSTRUCTION = ('Use the overall sequence target, current state and current source asset to '
    'choose and explain the next edit inside <think>...</think>. Then return a JSON object '
    'containing only ToolCalls.')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def section(text, label):
    marker = label + ':\n'
    if text.count(marker) != 1:
        raise ValueError('missing/ambiguous section: ' + label)
    return json.JSONDecoder().raw_decode(text.split(marker, 1)[1])[0]


def caption_from_evidence(row, evidence):
    md = row['metadata']
    if str(evidence['case_id']) != str(md['case_id']) or int(evidence['step_index']) != int(md['step_index']):
        raise ValueError('annotation case/step mismatch')
    user = next(m['content'] for m in row['messages'] if m['role'] == 'user')
    source = section(user, 'source_asset_json')
    if source is None:
        return None
    actual = evidence.get('source_asset')
    if not isinstance(actual, dict):
        raise ValueError('missing annotated source asset')
    alias = source.get('projectItemAlias')
    if alias and actual.get('projectItemAlias'):
        alias = decode_local_ids(alias, md['localIdMap'])
        if alias != actual.get('projectItemAlias'):
            raise ValueError('source project-item identity mismatch')
    else:
        if alias and source.get('kind') not in ('generated_item', 'text_graphic'):
            raise ValueError('missing annotated project-item identity')
        if source.get('name') != actual.get('name') or source.get('kind') != actual.get('kind'):
            raise ValueError('non-project source identity mismatch')
    values = []
    for item in evidence.get('asset_captions') or []:
        caption = item.get('caption') or (item.get('annotation') or {}).get('overall_description')
        if isinstance(caption, str) and caption.strip():
            values.append(caption.strip())
    values = list(dict.fromkeys(values))
    if len(values) != 1:
        raise ValueError(f'expected one authoritative source caption, found {len(values)}')
    return values[0]


def transform(row, caption, variant):
    if variant not in VARIANTS:
        raise ValueError('unknown variant')
    result = copy.deepcopy(row)
    user = next(m for m in result['messages'] if m['role'] == 'user')
    old = user['content']
    if 'Source asset caption:\n' in old:
        raise ValueError('independent source caption already present')
    source = section(old, 'source_asset_json')
    if source is not None and (not isinstance(caption, str) or not caption.strip()):
        raise ValueError('missing source caption')
    if source is None and caption is not None:
        raise ValueError('caption supplied for a sourceless transition')
    if old.count('Sequence target effect (overall caption):\n') != 1:
        raise ValueError('missing/ambiguous overall caption')
    if old.count(PLAN_INSTRUCTION) != 1:
        raise ValueError('unexpected frozen semantic-plan instruction')
    plan = section(old, 'Semantic plan')
    if not isinstance(plan, list) or not plan:
        raise ValueError('invalid frozen semantic plan')
    content = old
    if caption is not None:
        marker = '\n\nproject_state_json:\n'
        if content.count(marker) != 1:
            raise ValueError('missing/ambiguous state boundary')
        # JSON-quote the string so caption text cannot inject prompt sections or IDs.
        encoded_caption = encode_local_ids(caption, result['metadata']['localIdMap'])
        block = '\n\nSource asset caption:\n' + json.dumps(encoded_caption, ensure_ascii=False)
        content = content.replace(marker, block + marker, 1)
    if variant == VARIANTS[1]:
        before, plans = content.split(PLAN_INSTRUCTION)
        _, consumed = json.JSONDecoder().raw_decode(plans)
        if plans[consumed:].strip():
            raise ValueError('unexpected text after semantic plan')
        if before.count(GOAL_EXPLANATION) != 1:
            raise ValueError('unexpected frozen goal explanation')
        before = before.replace(GOAL_EXPLANATION,
            'Use this as the intended overall appearance and temporal progression of the complete '
            'active sequence. Choose the next edit from this target, the current state and the current source asset.')
        content = before + OVERALL_INSTRUCTION + '\n'
        if re.search(r'semantic plan', content, re.I):
            # A caption itself may mention plans; do not silently strip arbitrary prose.
            raise ValueError('semantic-plan reference remains in overall-only input')
    user['content'] = content
    result['metadata']['sourceCaptionVariant'] = {
        'version': '20261019-v1', 'variant': variant,
        'sourceCaptionPresent': caption is not None,
        'captionSource': 'frozen_step_evidence.asset_captions' if caption is not None else None,
        'stepSemanticPlanPresent': variant == VARIANTS[0]}
    # Hard invariants: no state/source JSON, target/CoT or media mutation.
    for label in ('project_state_json', 'source_asset_json'):
        if section(content, label) != section(old, label):
            raise ValueError(label + ' changed')
    for a, b in zip(row['messages'], result['messages']):
        if a['role'] != 'user' and a != b:
            raise ValueError('non-user message changed')
    for key in set(row) - {'messages', 'metadata'}:
        if row[key] != result[key]:
            raise ValueError(key + ' changed')
    return result


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent', type=Path, default=PARENT)
    p.add_argument('--input', type=Path, help='Optional byte-identical local copy of parent JSONL')
    p.add_argument('--annotation-root', type=Path, default=ROOT / 'difficulty_full_annotation_qwen38_20260906')
    p.add_argument('--case-index', type=Path, default=ROOT / '0924-cot-think-clip-caption-unified/review_index_0924.sqlite')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit', type=int, help='Smoke only; never produces EXPORT_READY')
    args = p.parse_args()
    if args.work.exists() or args.output.exists():
        raise FileExistsError('Use fresh work/output directories; never overwrite prior exports')
    args.work.mkdir(parents=True); args.output.mkdir(parents=True)
    parent = json.loads((args.parent / 'version_metadata.json').read_text())
    parent_check = json.loads((args.parent / 'check_ms_swift_training_data.json').read_text())
    if not (args.parent / 'TRAINING_READY').exists() or not parent_check.get('ok') or parent_check.get('totalHardFailures') != 0:
        raise ValueError('Parent must be a checked training-ready release')
    dataset = args.input or args.parent / 'train.ms_swift.jsonl'
    holdout, frozen = load_holdout()
    with sqlite3.connect('file:' + str(args.case_index) + '?mode=ro', uri=True) as db:
        pairs = db.execute('SELECT DISTINCT case_id, source FROM rows').fetchall()
    sources = {}
    for cid, source in pairs:
        if cid in sources and sources[cid] != source:
            raise ValueError('ambiguous case source: ' + cid)
        sources[cid] = source
    progress = dict(status='exporting', rows=0, successfulPairs=0, failed=0, startedAt=time.time(),
                    source=str(dataset), output=str(args.output), work=str(args.work), npuRequired=False)
    def publish(**changes):
        progress.update(changes, updatedAt=time.time())
        save(args.output / 'progress.json', progress)
        print(json.dumps(progress, ensure_ascii=False), flush=True)
    def resolve(job):
        index, row = job
        try:
            md = row['metadata']; cid = str(md['case_id'])
            if cid in holdout:
                raise ValueError('Validation60 overlap: ' + cid)
            source = section(row['messages'][1]['content'], 'source_asset_json')
            if source is None:
                return index, row, None, None, None
            path = args.annotation_root / sources[cid] / 'cot' / cid / f"step-{int(md['step_index']):04d}" / 'input.json'
            evidence = json.loads(path.read_text())['evidence']
            caption = caption_from_evidence(row, evidence)
            return index, row, caption, str(path), None
        except Exception as exc:
            return index, row, None, None, f'{type(exc).__name__}: {exc}'
    streams = {}
    for variant in VARIANTS:
        d = args.work / variant; d.mkdir()
        streams[variant] = (d / 'train.ms_swift.jsonl').open('x')
    cases, sequences, seen = set(), set(), set()
    digest = hashlib.sha256()
    publish()
    try:
        with dataset.open('rb') as source, (args.work / 'errors.jsonl').open('x') as errors, \
             (args.work / 'caption_provenance.jsonl').open('x') as receipts, \
             ThreadPoolExecutor(max_workers=args.workers) as pool:
            exhausted = False
            while not exhausted:
                jobs = []
                for _ in range(256):
                    if args.limit and progress['rows'] + len(jobs) >= args.limit:
                        exhausted = True; break
                    raw = source.readline()
                    if not raw:
                        exhausted = True; break
                    digest.update(raw)
                    jobs.append((progress['rows'] + len(jobs), json.loads(raw)))
                for index, row, caption, evidence_path, error in pool.map(resolve, jobs):
                    md = row['metadata']; cid = str(md['case_id'])
                    try:
                        if error:
                            raise ValueError(error)
                        identity = (cid, md['sequence_name'], md['step_index'])
                        if identity in seen:
                            raise ValueError('duplicate training row')
                        seen.add(identity)
                        results = {v: transform(row, caption, v) for v in VARIANTS}
                        for v in VARIANTS:
                            streams[v].write(json.dumps(results[v], ensure_ascii=False) + '\n')
                        receipts.write(json.dumps({'rowIndex': index, 'caseId': cid,
                            'stepIndex': md['step_index'], 'evidence': evidence_path,
                            'captionSha256': hashlib.sha256(caption.encode()).hexdigest() if caption else None}) + '\n')
                        cases.add(cid); sequences.add(identity[:2]); progress['successfulPairs'] += 1
                    except Exception as exc:
                        errors.write(json.dumps({'rowIndex': index, 'caseId': cid,
                            'stepIndex': md['step_index'], 'error': str(exc)}, ensure_ascii=False) + '\n')
                        progress['failed'] += 1
                    progress['rows'] += 1
                for stream in streams.values(): stream.flush()
                errors.flush(); receipts.flush(); publish()
        for stream in streams.values(): stream.close()
        if progress['failed']:
            raise ValueError('Rows failed; no release marker produced. See work/errors.jsonl')
        if args.limit:
            publish(status='smoke_complete'); return
        if digest.hexdigest() != parent['sha256'] or progress['rows'] != parent['rows']:
            raise ValueError('Parent hash/row count mismatch; no release')
        publish(status='publishing')
        for variant in VARIANTS:
            out = args.output / variant; out.mkdir()
            target = out / 'train.ms_swift.jsonl'
            shutil.copyfile(args.work / variant / target.name, target)
            checksum = sha256(target)
            meta = copy.deepcopy(parent)
            meta.update(datasetProfile='qwen35-' + variant + '-20261019', rows=progress['rows'],
                cases=len(cases), sequences=len(sequences), sha256=checksum, bytes=target.stat().st_size,
                parentDataset=str(args.parent), parentDatasetSha256=parent['sha256'],
                stepSemanticPlanPresent=variant == VARIANTS[0], sourceAssetCaptionPresent=True,
                captionAnnotationRoot=str(args.annotation_root),
                variantExporterSha256=sha256(Path(__file__)),
                sourceAssetCaptionPolicy='frozen per-step asset_captions, outside state JSON; absent for sourceless transitions')
            save(out / 'version_metadata.json', meta)
            save(out / 'check_ms_swift_training_data.json', dict(ok=True, totalHardFailures=0,
                checkedRows=progress['rows'], checks=['parent_hash_verified', 'caption_source_identity',
                'exact_state_source_JSON_preserved', 'targets_CoT_and_media_unchanged',
                'paired_row_order', 'unique_case_sequence_step', 'Validation60_disjoint'],
                inheritedChecks=str(args.parent / 'check_ms_swift_training_data.json')))
            save(out / 'VALIDATION60_ISOLATED_READY', dict(schema='validation60-isolated-training-v1',
                holdoutSha256=frozen['evaluationDatasetSha256'], holdoutCaseCount=len(holdout),
                datasetSha256=checksum, rows=progress['rows'], cases=len(cases), overlapCaseCount=0))
            for name in ('qwen35_compact_v2_tokenizer_manifest.json', 'train.media-cache.jsonl'):
                shutil.copyfile(args.parent / name, out / name)
            missing = json.loads((args.parent / 'missing_media_manifest.json').read_text())
            missing.update(dataset=str(target), rows=progress['rows'],
                           sourceCriterion='Media bindings unchanged from hash-verified parent release')
            save(out / 'missing_media_manifest.json', missing)
            save(out / 'EXPORT_READY', dict(rows=progress['rows'], sha256=checksum))
        shutil.copyfile(args.work / 'caption_provenance.jsonl', args.output / 'caption_provenance.jsonl')
        publish(status='export_complete', cases=len(cases), sequences=len(sequences),
                lengthCaches='must be rebuilt before TRAINING_READY; no stale parent sidecars copied')
    except Exception as exc:
        publish(status='failed', error=str(exc)); raise
    finally:
        for stream in streams.values(): stream.close()


if __name__ == '__main__':
    main()

"""Validate/finalize a clip-track-v2 export; optionally build fresh CPU sidecars."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prproducer.clip_track_state import STATE_FORMAT, MARKER, unpack_state, pack_state
from prproducer.validation60_holdout import load_holdout
from export_v3_timebase_targets_state import actual_id


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def finalize(release, parent, evaluation=False):
    if (release / 'TRAINING_READY').exists():
        raise ValueError('Refusing to rewrite a prepared release')
    holdout_ids, holdout = load_holdout()
    digest = hashlib.sha256()
    cases, sequences = set(), set()
    rows = audio = 0
    for raw in (release / 'train.ms_swift.jsonl').open('rb'):
        digest.update(raw)
        r = json.loads(raw)
        md = r['metadata']
        if md['state_format'] != STATE_FORMAT:
            raise ValueError('Wrong state format')
        cases.add(str(md['case_id']))
        text = next(m['content'] for m in r['messages'] if m['role'] == 'user')
        st = json.JSONDecoder().raw_decode(text, text.index(MARKER) + len(MARKER))[0]
        sequences.add((str(md['case_id']), actual_id(st['sequence']['project_item']['node_id'], md['localIdMap'])))
        if pack_state(unpack_state(st)) != st:
            raise ValueError('State roundtrip failed')
        for kind in ('video', 'audio'):
            ids = [c['track'] for c in st['clips'] if c['trackType'] == kind]
            if len(ids) != len(set(ids)):
                raise ValueError('Non-exclusive track')
        targets = [m for m in r['messages'] if m['role'] == 'assistant']
        if targets:
            calls = json.loads(targets[0]['content'])['ToolCalls']
            audio += any(c.get('args', {}).get('trackType') == 'audio' for c in calls)
        rows += 1
    if (cases - holdout_ids if evaluation else cases & holdout_ids):
        raise ValueError('Train/evaluation case isolation failed')
    parent_meta = json.loads((parent / 'version_metadata.json').read_text())
    for name in ('qwen35_compact_v2_tokenizer_manifest.json', 'missing_media_manifest.json',
                 'train.media-cache.jsonl', 'text_font_style_table.json', 'text_style_catalog.json'):
        src = parent / name
        if not src.is_file():
            raise FileNotFoundError(src)
        dst = release / name
        if not dst.exists():
            dst.symlink_to(src.resolve())
    metadata = {k: v for k, v in parent_meta.items() if k in {
        'datasetProfile', 'sourceAssetCaptionPresent', 'stepSemanticPlanPresent', 'sourceAssetCaptionPolicy',
        'fontGeometryRevision', 'fontCoTAudited', 'fontSemanticPlanAudited', 'videoSampling',
        'textStyleColorRevision', 'qwen35TokenizerManifest', 'sequenceGoalSource'}}
    metadata.update(rows=rows, cases=len(cases), sequences=len(sequences), audioRows=audio,
        bytes=(release / 'train.ms_swift.jsonl').stat().st_size, sha256=digest.hexdigest(),
        parentDataset=str(parent), parentDatasetSha256=parent_meta['sha256'],
        timebase='v3-absolute-20261026', targetEnvelope='ToolCalls-only-v3', stateFormat=STATE_FORMAT,
        trackLayout='one-clip-per-track-per-media-type', audio='explicit_steps_and_parameters_preserved',
        nativeTransitions='dropped', intendedTrainingMaxLengthTotalTokens=11000,
        exportLengthEnforced=False, evaluation=evaluation,
        convertReport=json.loads((release / 'CONVERT_REPORT.json').read_text()))
    save(release / 'version_metadata.json', metadata)
    if not evaluation:
        save(release / 'VALIDATION60_ISOLATED_READY', {
            'schema': 'validation60-isolated-training-v1', 'holdoutSha256': holdout['evaluationDatasetSha256'],
            'holdoutCaseCount': len(holdout_ids), 'datasetSha256': digest.hexdigest(),
            'rows': rows, 'cases': len(cases), 'overlapCaseCount': 0})
    save(release / 'check_ms_swift_training_data.json', {
        'ok': True, 'totalHardFailures': 0, 'rows': rows, 'audioRows': audio,
        'checks': ['clip_state_roundtrip', 'exclusive_tracks', 'state_format', 'case_isolation', 'toolcalls_json']})
    save(release / 'EXPORT_READY', {k: metadata[k] for k in ('rows', 'cases', 'sha256', 'stateFormat')})
    return metadata


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--parent', type=Path, default=ROOT / 'single_object_flatten_v5_v3_l1_20261027_training_final')
    p.add_argument('--evaluation', action='store_true')
    p.add_argument('--tokenize', action='store_true')
    p.add_argument('--work', type=Path)
    p.add_argument('--tokenizer-python', default='/data/film-sft-prep-cpu-20261017/bin/python')
    a = p.parse_args()
    meta = finalize(a.release, a.parent, a.evaluation)
    print(json.dumps({k: meta[k] for k in ('rows', 'cases', 'audioRows', 'sha256')}), flush=True)
    if a.tokenize:
        if a.evaluation or not a.work:
            p.error('--tokenize needs --work and a training release')
        subprocess.run([sys.executable, str(ROOT / 'prproducer/prepare_source_caption_training.py'),
                        '--dataset', str(a.release), '--local-dataset', str(a.release / 'train.ms_swift.jsonl'),
                        '--work', str(a.work), '--tokenizer-python', a.tokenizer_python], check=True)

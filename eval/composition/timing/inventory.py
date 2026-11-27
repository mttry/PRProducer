"""Freeze saved terminal artifacts; do not launch or resume any model jobs."""
import json
from pathlib import Path
import time
from collections import Counter
from adapters import digest, TRAIN

OUT = Path(__file__).resolve().parent
FROZEN = TRAIN / 'composition_ablation_core_20261103'
SKILL = TRAIN / 'composition_skill_full841_isolated_20261107'


def save(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.pending')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n'); tmp.replace(path)


def main():
    import socket
    if EVAL_REQUIRE_HOST and socket.gethostname() == EVAL_REQUIRE_HOST:
        raise RuntimeError('Worker required')
    groups = json.load(open(FROZEN / 'manifest.json'))['sequences']
    assert len(groups) == 841 and len({g['id'] for g in groups}) == 841
    rows = []; methods = {}
    specs = [('sft6830', FROZEN, 'runs/main', None),
             ('sft_no_video', FROZEN, 'runs/no_visual', None),
             ('rl4000', TRAIN / 'composition_rl4000_core_20261107', 'runs/main', None),
             ('ds_editor_original', FROZEN, 'runs/deepseek', 'new'),
             ('ds_editor_shared_track', FROZEN, 'deepseek_shared_track_v1/deepseek', 'new')]
    for label, root, sub, split in specs:
        selected = [g for g in groups if split is None or g['split'] == split]
        for g in selected:
            folder = root / sub / g['id']; override = None
            if sub.startswith('runs/'):
                op = root / 'retry_overrides' / sub.split('/')[-1] / (g['id'] + '.json')
                if op.exists():
                    override = dict(path=str(op), sha256=digest(op)); value = json.load(op.open())
                    folder = Path(value['attempt_dir'])
            status_path = folder / 'status.json'
            status = json.load(status_path.open()) if status_path.exists() else {'status': 'absent'}
            row = dict(method=label, id=g['id'], split=g['split'], sequence=g['sequence_alias'],
                       original_status=status['status'], kind='native', folder=str(folder),
                       state=str(folder / 'pred_state.json'), override=override)
            if status_path.exists():
                row.update(status_path=str(status_path), status_sha256=digest(status_path))
            state_path = Path(row['state'])
            if status['status'] == 'complete' and state_path.exists() and status.get('completed_steps') == g['steps']:
                row.update(status='ready', state_sha256=digest(state_path))
            else:
                row.update(status='unavailable', reason=status.get('error') or status.get('reason') or status['status'])
            rows.append(row)
        methods[label] = dict(planned=len(selected))
    legacy = TRAIN / 'composition_experiments_20261102/deepseek_validation60/multi/terminal_state_metrics.json'
    d = json.load(legacy.open()); by_id = {}
    for item in d['trajectories']:
        model = item.get('models', {}).get('deepseek')
        if model:
            by_id['old_' + item['caseId'] + '_' + item['sequenceAlias'].split(':')[-1]] = model
    for g in [g for g in groups if g['split'] == 'old']:
        value = by_id.get(g['id']); path = Path(value['terminalState']) if value else None
        row = dict(method='ds_editor_legacy', id=g['id'], split='old', sequence=g['sequence_alias'], kind='native',
                   provenance=dict(legacy_summary=str(legacy), sha256=digest(legacy)))
        if path and path.exists():
            row.update(status='ready', state=str(path), state_sha256=digest(path), original_status='historical_scored_terminal')
        else:
            row.update(status='unavailable', reason='No saved historical terminal state')
        rows.append(row)
    methods['ds_editor_legacy'] = dict(planned=441)
    cohort = json.load(open(SKILL / 'results/cohort.json'))
    for g in cohort['cases']:
        folder = SKILL / 'results/cases' / g['id']; path = folder / 'status.json'; status = json.load(path.open())
        row = dict(method='skill_ds', id=g['id'], split=g['split'], sequence='sequence:' + g['id'].split('_')[-1],
                   kind='skill', folder=str(folder), original_status=status['status'], status_path=str(path), status_sha256=digest(path))
        receipt = status.get('live_capture_receipt')
        if status.get('live_capture_status') == 'verified' and receipt:
            rec = json.load(open(receipt)); capture = rec.get('retained_capture')
            if capture and Path(capture).exists():
                row.update(status='ready', receipt=receipt, receipt_sha256=digest(receipt),
                           capture=capture, capture_sha256=rec['capture_sha256'], movie=status['final_video'], movie_sha256=rec['output_sha256'])
            else:
                row.update(status='unavailable', reason='Verified capture absent')
        else:
            row.update(status='unavailable', reason='Generation/capture binding unavailable')
        rows.append(row)
    methods['skill_ds'] = dict(planned=841)
    for method, item in methods.items():
        item['counts'] = dict(Counter(r['status'] for r in rows if r['method'] == method))
    result = dict(created_at=time.time(), methods=methods, cases=rows,
                  cohort=str(FROZEN / 'manifest.json'), cohort_sha256=digest(FROZEN / 'manifest.json'))
    save(OUT / 'inventory.json', result)
    print(json.dumps(methods), flush=True)


if __name__ == '__main__':
    main()

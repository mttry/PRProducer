"""Isolated no-state-JSON adapter around the existing core rollout."""
import argparse, importlib.util, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent
ROOT = TRAIN.parent
REFERENCE = ROOT / 'composition_ablation_core_20261103'
sys.path[:0] = [str(TRAIN), str(REFERENCE), str(ROOT), str(ROOT / 'qwen35_runtime')]
from export import remove_state

def load_runner():
    spec = importlib.util.spec_from_file_location('no_metadata_reference_core', REFERENCE / 'run_core.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    original = runner.base.make_input
    def make_input(*args, **kwargs):
        before = original(*args, **kwargs)
        after = remove_state(before)
        assert {k:v for k,v in before.items() if k != 'messages'} == {k:v for k,v in after.items() if k != 'messages'}
        assert all(a == b for a,b in zip(before['messages'], after['messages']) if a['role'] != 'user')
        for message in after['messages']:
            assert 'project_state_json' not in message['content']
            assert 'current sequence state JSON' not in message['content']
        before_text=next(m['content'] for m in before['messages'] if m['role']=='user')
        after_text=next(m['content'] for m in after['messages'] if m['role']=='user')
        assert before_text.split('Semantic plan:',1)[1] == after_text.split('Semantic plan:',1)[1]
        return after
    runner.base.make_input = make_input
    return runner

def main():
    assert 'worker' in os.uname().nodename
    p = argparse.ArgumentParser()
    p.add_argument('--id', required=True)
    p.add_argument('--url', required=True)
    a = p.parse_args()
    out = HERE / 'runs' / a.id
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'status.json').exists():
        return
    # Atomic shared-filesystem ownership across the original and added workers.
    try:
        (out / '.execution_claim').mkdir()
    except FileExistsError:
        for _ in range(600):
            if (out / 'status.json').exists():
                return
            time.sleep(0.1)
        raise RuntimeError('claim owner did not publish status')
    groups = json.loads((HERE / 'cohort.json').read_text())['sequences']
    g = next(g for g in groups if g['id'] == a.id)
    initial = out / f'status.initial-{os.getpid()}'
    initial.write_text(json.dumps(dict(id=g['id'], split=g['split'],
        model='no_metadata', status='running', completed_steps=0, total_steps=g['steps'])))
    initial.replace(out / 'status.json')
    try:
        runner = load_runner()
        result = runner.run(g, 'no_metadata', a.url, out)
    except Exception as exc:
        (out / 'status.json').write_text(json.dumps(dict(id=g['id'], split=g['split'],
            model='no_metadata', status='failed', failure_stage='process_initialization',
            error=f'{type(exc).__name__}: {exc}')))
        raise
    if result['status'] != 'complete':
        raise SystemExit(1)

if __name__ == '__main__':
    main()

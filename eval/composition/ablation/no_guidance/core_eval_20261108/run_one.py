"""Isolated no-guidance adapter around the existing core rollout."""
import argparse, importlib.util, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent
ROOT = TRAIN.parent
REFERENCE = ROOT / 'composition_ablation_core_20261103'
sys.path[:0] = [str(TRAIN), str(REFERENCE), str(ROOT), str(ROOT / 'qwen35_runtime')]
from export import remove_guidance

def load_runner():
    spec = importlib.util.spec_from_file_location('no_guidance_reference_core', REFERENCE / 'run_core.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    original = runner.base.make_input
    def make_input(*args, **kwargs):
        before = original(*args, **kwargs)
        after = remove_guidance(before)
        assert {k:v for k,v in before.items() if k != 'messages'} == {k:v for k,v in after.items() if k != 'messages'}
        assert all(a == b for a,b in zip(before['messages'], after['messages']) if a['role'] != 'user')
        return after
    runner.base.make_input = make_input
    return runner

def main():
    assert 'worker' in os.uname().nodename
    p = argparse.ArgumentParser()
    p.add_argument('--id', required=True)
    p.add_argument('--url', required=True)
    a = p.parse_args()
    runner = load_runner()
    g = next(g for g in runner.selection() if g['id'] == a.id)
    out = HERE / 'runs' / g['id']
    if (out / 'status.json').exists():
        raise FileExistsError(out)
    result = runner.run(g, 'no_guidance', a.url, out)
    if result['status'] != 'complete':
        raise SystemExit(1)

if __name__ == '__main__':
    main()

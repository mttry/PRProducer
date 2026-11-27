"""Run one fixed new-core DeepSeek trajectory with shared-track compatibility."""

import argparse
import json
from pathlib import Path

import run_core
from deepseek_shared_track_adapter_20261103 import configure_deepseek_shared_tracks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--id', required=True)
    parser.add_argument('--run', default='deepseek_shared_track_v1')
    args = parser.parse_args()
    manifest = json.loads((run_core.HERE / 'manifest.json').read_text())
    assert manifest['counts']['new']['sequences'] == 400
    group = next(g for g in manifest['sequences'] if g['id'] == args.id and g['split'] == 'new')
    out = run_core.HERE / args.run / 'deepseek' / args.id
    if (out / 'status.json').exists():
        raise FileExistsError(out)
    configure_deepseek_shared_tracks(run_core)
    status = run_core.run(group, 'deepseek', 'http://127.0.0.1:8052', out)
    (out / 'shared_track_contract.json').write_text(json.dumps({
        'contract': 'v3 clip-centric state with multiple clips permitted per track',
        'model': 'deepseek-v4-flash',
        'scorer': 'core-sequence-state-json-v9-arithmetic-relation20',
        'fixed_new_core_id': args.id,
        'status': status['status'],
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()

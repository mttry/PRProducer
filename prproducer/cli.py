"""Command line entry points.

    python -m prproducer.cli plan   --query "..." --case-id demo --output-dir runs/demo
    python -m prproducer.cli render --plan runs/demo --case-id demo --output-dir runs/demo/render
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _ready_paths(plan_dir: Path) -> tuple[Path, Path]:
    plan = plan_dir / 'creative_plan.json'
    assets = plan_dir / 'prepared_assets.json'
    for path in (plan, assets):
        if not path.is_file():
            raise SystemExit(f'missing {path}; run `plan` first or point --plan at a ready case')
    return plan, assets


def cmd_plan(args) -> None:
    from prp_config import CATALOG_DB
    from prproducer import creative_composite as composite

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    db = Path(args.db or CATALOG_DB)
    if not db.is_file():
        raise SystemExit(f'asset catalog not found: {db}\n'
                         'build one with asset_library/build_catalog_v2.py or set PRPRODUCER_CATALOG_DB')
    manifest = composite.collect(args.query, args.case_id, out, db, width=args.width,
                                 height=args.height, fps=args.fps)
    print(json.dumps({'status': 'ready', 'case_id': args.case_id, 'output_dir': str(out),
                      'plan': str(out / 'creative_plan.json'),
                      'prepared_assets': str(out / 'prepared_assets.json')}, indent=2))


def cmd_render(args) -> None:
    from prproducer import creative_server_orchestrator as orchestrator

    plan_dir = Path(args.plan)
    if (plan_dir / 'creative_plan.json').is_file():
        plan, assets = _ready_paths(plan_dir)
    else:
        plan, assets = _ready_paths(plan_dir / 'plans' / args.case_id)
    argv = ['--plan', str(plan), '--prepared-assets', str(assets), '--case-id', args.case_id,
            '--output-dir', str(args.output_dir), '--width', str(args.width),
            '--height', str(args.height), '--fps', str(args.fps)]
    if args.resume:
        argv.append('--resume')
    sys.argv = ['creative_server_orchestrator', *argv]
    manifest = orchestrator.main()
    if not isinstance(manifest, dict):
        # main() prints the manifest itself and may return nothing; read it from disk.
        path = Path(args.output_dir) / 'run_manifest.json'
        manifest = json.loads(path.read_text()) if path.is_file() else {}
    print(json.dumps({'status': manifest.get('status'), 'final_video': manifest.get('final_video'),
                      'steps': len(manifest.get('steps', []))}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--case-id', required=True)
    common.add_argument('--width', type=int, default=1920)
    common.add_argument('--height', type=int, default=1080)
    common.add_argument('--fps', type=float, default=24)

    p = sub.add_parser('plan', parents=[common], help='AssetCollector + EditPlanner')
    p.add_argument('--query', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--db', help='asset catalog SQLite (default: PRPRODUCER_CATALOG_DB)')
    p.set_defaults(func=cmd_plan)

    r = sub.add_parser('render', parents=[common], help='PREditor + ToolExecutor')
    r.add_argument('--plan', required=True, help='plan directory produced by `plan`')
    r.add_argument('--output-dir', required=True)
    r.add_argument('--resume', action='store_true')
    r.set_defaults(func=cmd_render)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()

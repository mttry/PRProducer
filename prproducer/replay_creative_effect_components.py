"""Repair effect components from saved calls without new model inference.

Only existing effect components are replaced in a copy of the final state.
Clip timing, layout, assets and all original evidence stay untouched.
"""
import argparse
import copy
import json
import shutil
from pathlib import Path

from ffmpeg_online_rl_env import (FFmpegOnlineRLConfig, RenderablePremiereState,
                                  TYPED_EFFECT_COMPONENT_IDENTITIES, render_args)
from render_premiere_state_with_ffmpeg import PremiereRenderer


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def localize_video(output, manifest):
    video = Path(manifest['final_video'])
    if output.resolve() not in video.resolve().parents:
        target = output / 'final.mp4'
        shutil.copy2(video, target)
        manifest['render_source_video'] = str(video)
        manifest['final_video'] = str(target)


def repair_state(source):
    original = json.loads((source / 'final_state.json').read_text())
    state = RenderablePremiereState(original, empty=False)
    changes = []
    for step in sorted(source.glob('step_*')):
        calls_path = step / 'tool_calls.json'
        if not calls_path.is_file():
            continue
        for call in json.loads(calls_path.read_text()):
            tool = call.get('tool')
            canonical_tool = 'apply_motion_blur_effect' if tool == 'apply_directional_blur_effect' else tool
            identity = TYPED_EFFECT_COMPONENT_IDENTITIES.get(canonical_tool)
            if identity is None:
                continue
            args = call.get('args') or {}
            clip = state.clips_by_alias.get(args.get('clipAlias'))
            if clip is None:
                raise ValueError(f'{step.name}: missing clip for {tool}')
            alias = args.get('componentAlias')
            matches = [c for c in clip.get('components', []) if
                       (alias and c.get('component_alias') == alias) or
                       (not alias and c.get('match_name') in {identity[0], f'ONLINE.UNSUPPORTED.{tool}'})]
            if len(matches) != 1:
                raise ValueError(f'{step.name}: expected one existing component for {tool}, got {len(matches)}')
            before = copy.deepcopy(matches[0])
            # Loaded final states index clips, but do not populate the effect
            # alias lookup. Bind the exact existing component, especially when
            # replacing ONLINE.UNSUPPORTED with a newly recognized identity.
            state.components_by_alias[before['component_alias']] = matches[0]
            state.component_clip_alias[before['component_alias']] = args.get('clipAlias')
            replay = copy.deepcopy(call)
            replay['args']['componentAlias'] = before['component_alias']
            if not state.apply_call(replay):
                raise ValueError(f'{step.name}: effect replay rejected: {state.ignored_reasons[-1:]}')
            after = state.components_by_alias[before['component_alias']]
            if after != before:
                changes.append({'step': step.name, 'tool': tool, 'clip': args.get('clipAlias'),
                                'before': before, 'after': copy.deepcopy(after)})
    return original, state.state, changes


def run(source, output, prepare_only=False, verification_root=None):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'run_manifest.json'
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text())
        if existing.get('status') == 'complete':
            localize_video(output, existing)
            save(manifest_path, existing)
            return
    source_manifest = source / 'run_manifest.json'
    if not source_manifest.is_file():
        error_path = source.parent / (source.name + '.collector_error.json')
        error = json.loads(error_path.read_text()) if error_path.is_file() else {'error': 'No completed source run'}
        save(manifest_path, {'status': 'failed', 'phase': 'original_asset_collection',
                             'prediction_source': str(source), **error})
        return
    previous = json.loads(source_manifest.read_text())
    if previous.get('status') != 'complete':
        raise ValueError(f'Original run is not complete: {source}')
    original, repaired, changes = repair_state(source)
    state_path = output / 'final_state.json'
    save(state_path, repaired)
    save(output / 'effect_component_repair.json', changes)
    manifest = {'status': 'prepared', 'prediction_source': str(source), 'replay_only': True,
                'changed_effect_calls': len(changes), 'steps': [],
                'note': 'Saved effect calls re-executed; no new inference, asset collection, timing/layout or parameter-strength changes.'}
    save(manifest_path, manifest)
    if prepare_only:
        return
    video = None
    if original == repaired:
        video = Path(previous['final_video'])
        manifest['reused_unchanged_original'] = True
    if verification_root is not None and video is None:
        verified = verification_root / source.name.removeprefix('logo_intro_')
        verified_state = verified / 'state.json'
        verified_render = verified / 'render' / 'manifest.json'
        if verified_state.is_file() and verified_render.is_file():
            # Reuse only a byte-equivalent JSON state rendered by the independent
            # verification run, never an unverified visual approximation.
            record = json.loads(verified_render.read_text())
            if json.loads(verified_state.read_text()) == repaired and record.get('status') == 'completed':
                video = Path(record['commands'][-1]['output'])
                manifest['reused_identical_verified_state'] = str(verified_state)
    if video is None:
        manifest['status'] = 'running'
        save(manifest_path, manifest)
        sequence = repaired['project']['sequences'][0]['name']
        config = FFmpegOnlineRLConfig(state_json=state_path, sequence=sequence, media_root=source,
            output_dir=output, width=1920, height=1080, fps=24, full_duration=True)
        args = render_args(config, state_path, output / 'render', sequence)
        args.ffmpeg_threads = args.ffmpeg_filter_threads = args.ffmpeg_filter_complex_threads = 4
        video = PremiereRenderer(args).run()
    if not video.is_file():
        raise FileNotFoundError(video)
    manifest.update(status='complete', final_video=str(video))
    localize_video(output, manifest)
    save(manifest_path, manifest)
    print(source.name, 'complete', len(changes), video, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--verification-root', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--cases', nargs='+', required=True)
    options = parser.parse_args()
    for case in options.cases:
        cid = 'logo_intro_' + case
        try:
            run(options.source_root / cid, options.output_root / cid,
                options.prepare_only, options.verification_root)
        except Exception as exc:
            destination = options.output_root / cid
            destination.mkdir(parents=True, exist_ok=True)
            path = destination / 'run_manifest.json'
            manifest = json.loads(path.read_text()) if path.is_file() else {}
            manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            save(path, manifest)
            print(cid, manifest['error'], flush=True)

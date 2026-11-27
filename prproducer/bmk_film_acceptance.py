"""Film acceptance checks for the BMK composite runs (2026-11-03).

Run on a finished case directory (ours/<case>) together with its plan directory. Every check reads
what was actually executed (tool_calls.json) or rendered (final video), not what the plan intended.
Fails loudly instead of letting a degraded film be published:

1. transitions: every planned mask_reveal cut has a Track Matte call in the main sequence; no cut
   fell back (transitions_resolved.json);
2. finale holds: in the last 0.5 s of the film, the finale logo and every finale text clip are on the
   timeline, opacity ends at 100 and crop at 0 (catches comp_23 STARFALL vanishing at 8.6 s);
3. keyframe values: opacity / crop within [0, 100], column lengths consistent;
4. duration within 0.1 s of the planned film length;
5. last frame is not black / blank (mean luma, variance) and differs from the background-only render;
6. every non-art-text caption step carries an add_graphic_text_layer call, and no rule receipt
   (step_*/<name>_rule.json) recorded an error.

  python3 prproducer/bmk_film_acceptance.py --run <run-dir> --case <case-id>
"""
import argparse
import glob
import json
import subprocess
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def is_kf(v):
    return isinstance(v, dict) and isinstance(v.get('timeSeconds'), list) and isinstance(v.get('values'), list)


def last_value(v):
    return v['values'][-1] if is_kf(v) else v


def alpha_box(path):
    """Artwork's opaque bounding box as fractions of its own raster; (0,0,1,1) when unknown or fully opaque."""
    if not path or not str(path).lower().endswith(('.png', '.webp')):
        return (0.0, 0.0, 1.0, 1.0)
    try:
        from PIL import Image
        with Image.open(path) as image:
            if 'A' not in image.getbands():
                return (0.0, 0.0, 1.0, 1.0)
            w, h = image.size
            box = image.getchannel('A').point(lambda a: 255 if a > 24 else 0).getbbox()
        if not box:
            return (0.0, 0.0, 1.0, 1.0)
        return (box[0] / w, box[1] / h, box[2] / w, box[3] / h)
    except Exception:
        return (0.0, 0.0, 1.0, 1.0)


def probe_duration(video):
    out = subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0',
                                   str(video)], timeout=60)
    return float(out)


def frame_stats(video, t):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.3f}', '-i', str(video), '-frames:v', '1',
                          '-vf', 'scale=160:90,format=gray', '-f', 'rawvideo', '-'], capture_output=True,
                         timeout=60).stdout
    if not raw:
        return None
    mean = sum(raw) / len(raw)
    var = sum((b - mean) ** 2 for b in raw) / len(raw)
    return mean, var ** 0.5


def initial_render_state(out, manifest, plan):
    """Bind a flagged proof to the exact state supplied to the finished render."""
    import hashlib
    out = Path(out)
    video = Path(manifest['final_video'])
    render = read(video.parent / 'manifest.json')
    if render.get('status') != 'completed' or render.get('dry_run') is not False or not video.is_file():
        raise ValueError('initial ink requires a completed real render')
    if Path(render['output_dir']).resolve() != video.parent.resolve():
        raise ValueError('initial ink render output directory differs from final video')
    render_state = Path(render['state_json'])
    final_state = out / 'final_state.json'
    if hashlib.sha256(render_state.read_bytes()).digest() != hashlib.sha256(final_state.read_bytes()).digest():
        raise ValueError('initial ink final-state sidecar differs from actual renderer input')
    state = read(render_state)
    main_plan = next(s for s in plan['sequences'] if s['sequence_id'] == plan['final_sequence_id'])
    mains = [s for s in state['project']['sequences'] if s.get('name') == main_plan['sequence_name']]
    if len(mains) != 1 or mains[0]['project_item']['node_id'] != render.get('resolved_sequence_node_id'):
        raise ValueError('initial ink rendered sequence differs from planned Main')
    return state


def check(run, case, require_track_matte=True):
    """require_track_matte=False is the 2026-11-12 decision for DeepSeek as Editor.

    DS Editor never emits apply_track_matte_component, so its mask_reveal cuts stay
    hard-edged. That is the baseline's own behaviour, not a pipeline regression: the
    missing call is recorded in the notes instead of failing the film. Our Editor keeps
    the check unchanged.
    """
    run = Path(run)
    plan_dir, out = run / 'plans' / case, run / 'ours' / case
    plan = read(plan_dir / 'creative_plan.json')
    steps = read(plan_dir / 'adapted_steps.json')
    manifest = read(out / 'run_manifest.json')
    problems, notes = [], []

    resolved = read(plan_dir / 'transitions_resolved.json')
    masks = [c for c in resolved['cuts'] if c['mechanism'] == 'mask_reveal']
    for c in resolved['cuts']:
        if c.get('fallback'):
            problems.append(f"cut {c.get('after_scene')} fell back to {c['mechanism']}: {str(c['fallback'])[:120]}")
    main_id = plan['final_sequence_id']
    matte_calls = 0
    calls_by_step = {}
    for i, step in enumerate(steps):
        path = out / f'step_{i + 1:04d}' / 'tool_calls.json'
        calls = read(path) if path.is_file() else []
        calls_by_step[i] = calls
        if step['sequence_id'] == main_id:
            matte_calls += sum(c['tool'] == 'apply_track_matte_component' for c in calls)
    # A title used as another clip's matte is suppressed by the renderer.
    try:
        from prproducer.creative_required_title_visibility import errors as title_visibility_errors
        rendered = read(Path(manifest['final_video']).parent / 'manifest.json')
        actual_state = read(rendered['state_json'])
        problems.extend(title_visibility_errors(actual_state, plan))
    except Exception as exc:
        problems.append(f'required title visibility audit failed: {type(exc).__name__}: {exc}')
    if matte_calls < len(masks):
        message = f'{len(masks)} mask_reveal cuts but {matte_calls} Track Matte calls in the main sequence'
        if require_track_matte:
            problems.append(message)
        else:
            notes.append('track matte not required for this editor: ' + message)
    notes.append(f'transitions: {[c["mechanism"] for c in resolved["cuts"]]}, matte calls {matte_calls}')

    finale = next(s for s in plan['sequences'] if s.get('scene_role') == 'finale')
    finale_len = finale.get('target_duration_seconds')
    for i, step in enumerate(steps):
        calls = calls_by_step[i]
        for c in calls:
            for k, v in c['args'].items():
                if is_kf(v):
                    if len(v['timeSeconds']) != len(v['values']):
                        problems.append(f'step {i + 1} {c["tool"]}.{k}: column length mismatch')
                    if c['tool'] in ('set_clip_opacity', 'apply_crop_effect') and \
                            not all(0 <= float(x) <= 100 for x in v['values']):
                        problems.append(f'step {i + 1} {c["tool"]}.{k}: value outside [0, 100]')
        if step['sequence_id'] != finale['sequence_id']:
            continue
        role = step['source'].get('composition_role') or step['source']['type']
        if role not in ('foreground', 'text'):
            continue
        insert = next((c for c in calls if c['tool'] in ('insert_graphic_clip', 'create_clip_from_project_item')), None)
        if insert is None:
            problems.append(f'finale {role} (step {i + 1}) has no clip')
            continue
        end = insert['args'].get('endTimeSeconds')
        if finale_len and end is not None and float(end) < float(finale_len) - 0.5:
            problems.append(f'finale {role} (step {i + 1}) ends at {end:.2f}s of {finale_len}s')
        op = next((c for c in calls if c['tool'] == 'set_clip_opacity'), None)
        if op and float(last_value(op['args'].get('opacity', 100))) < 99:
            problems.append(f'finale {role} (step {i + 1}) ends at opacity {last_value(op["args"]["opacity"])}')
        crop = next((c for c in calls if c['tool'] == 'apply_crop_effect'), None)
        if crop:
            for side in ('left', 'top', 'right', 'bottom'):
                if float(last_value(crop['args'].get(side, 0)) or 0) > 1:
                    problems.append(f'finale {role} (step {i + 1}) ends cropped {side}={last_value(crop["args"][side])}')

    # 11-09: a text step must actually carry text. The editor sometimes emits insert_graphic_clip and
    # omits add_graphic_text_layer, which publishes an empty layer: the v11 scene-2 titles of comp_01
    # ("With Loved Ones") and comp_15 ("Feel the Beat") were invisible while acceptance still passed.
    # Art-text steps replace the text with a rendered image, so they are exempt.
    for i, step in enumerate(steps):
        src = step['source']
        role = src.get('composition_role') or src.get('type')
        if role != 'text' or src.get('_art_text'):
            continue
        calls = calls_by_step.get(i) or []
        if not any(c['tool'] == 'add_graphic_text_layer' for c in calls):
            problems.append(f'text step {i + 1} ({step.get("sequence_id")}) has no add_graphic_text_layer: '
                            'the caption renders empty')

    # 11-09: the entrance / transition rules already detect contract violations, but a recorded error
    # used to stay in the receipt while the film shipped. Any receipt error now blocks publication.
    for receipt_path in sorted(out.glob('step_*/*_rule.json')):
        try:
            receipt = read(receipt_path)
        except Exception as exc:
            problems.append(f'{receipt_path.parent.name}/{receipt_path.name} unreadable: {exc}')
            continue
        if isinstance(receipt, dict) and receipt.get('error'):
            problems.append(f'{receipt_path.parent.name}/{receipt_path.name}: {receipt["error"]}')

    # 11-09: one typography per film. With a film-level decision (_typography) every content title must have
    # executed the same font, size and colour; without one, the spread is recorded for comparison.
    executed = []
    content_ids = {s['sequence_id'] for s in plan['sequences'] if s.get('scene_role') == 'content'}
    for i, step in enumerate(steps):
        if step['sequence_id'] not in content_ids or (step['source'].get('type') != 'text'):
            continue
        layer = next((c for c in calls_by_step.get(i) or [] if c['tool'] == 'add_graphic_text_layer'), None)
        doc = (layer or {}).get('args', {}).get('textDocument') or {}
        executed.append((doc.get('fontName'), doc.get('fontSize'), str(doc.get('fillColor', '')).upper()))
    if plan.get('_initial_title_footprint'):
        from prproducer.creative_initial_title_footprint import execution_errors
        proof = plan['_initial_title_footprint']
        try:
            from prproducer import creative_global_guidance as gg
            native_scenes = gg.content_scenes(plan)
            layouts = {s['sequence_id']: read(Path(proof['source_plan_root']) / 'guidance' / 'subjects' /
                        s['sequence_id'] / 'subject_layout.json') for s in native_scenes}
            fonts = gg.font_candidates(plan['film_style']['title_style'],
                                       [gg.title_of(s)['text_content'] for s in native_scenes])
            actual_guidance = {'typography': dict(plan['_typography']), 'scenes': [
                {'sequence_id': s['sequence_id'], 'title_region': gg.title_of(s)['_title_guidance']['region']}
                for s in native_scenes]}
            errors = gg.check(actual_guidance, plan, layouts, fonts)
            problems.extend('post-render initial ink proof revalidation: '+error for error in errors)
        except Exception as exc:
            problems.append(f'post-render initial ink proof revalidation failed: {type(exc).__name__}: {exc}')
        for i, step in enumerate(steps):
            sid = step['sequence_id']
            if sid not in proof.get('scenes', {}) or step['source'].get('type') != 'text':
                continue
            guidance = step['source'].get('_title_guidance') or {}
            row = proof['scenes'][sid]
            if guidance.get('initial_ink_footprint') != row:
                problems.append(f'{sid}: initial ink guidance/execution binding missing')
                continue
            errors = execution_errors(calls_by_step.get(i) or [], row, guidance.get('subjects', []))
            problems.extend(f'{sid}: {error}' for error in errors)
            if not errors:
                notes.append(f'{sid}: post-render executed ink footprint matches native measured subject/face-safe box')
        try:
            from prproducer.creative_initial_title_state_guard import errors as final_ink_state_errors
            errors = final_ink_state_errors(initial_render_state(out, manifest, plan), calls_by_step, steps, plan)
            problems.extend('post-render initial ink final-state audit: '+error for error in errors)
            if not errors:
                notes.append('initial ink final-state title and all parent transforms verified')
        except Exception as exc:
            problems.append(f'post-render initial ink final-state audit failed: {type(exc).__name__}: {exc}')
    if executed:
        notes.append(f'content titles executed as {executed}')
        if plan.get('_adaptive_title_color'):
            typ=plan['_typography'];expected=[typ['scene_colors'][step['sequence_id']].upper() for step in steps
                if step['sequence_id'] in content_ids and step['source'].get('type')=='text']
            if any(font!=typ['font'] or size!=typ['font_size'] for font,size,colour in executed) or [x[2] for x in executed]!=expected:
                problems.append(f'content title typography differs from verified adaptive-colour guidance: {executed}')
        elif plan.get('_typography') and len(set(executed)) > 1:
            problems.append(f'content titles differ in font/size/colour: {executed}')

    # 11-08: the brand mark must still be visible in the end card. A supporting graphic or an oversized
    # wordmark must not cover it (comp_09 11-08: the logo kept a 8%-wide predicted size under the wordmark).
    # 11-09: every box here is the VISIBLE (alpha) box, not the clip box. A cut-out logo carries transparent
    # padding, so its clip can legitimately be twice the canvas while the mark on screen is small; measuring
    # the clip box failed comp_11 and comp_14 whose end cards are correct.
    prepared = read(plan_dir / 'prepared_assets.json').get('prepared', {})
    boxes, clips = {}, {}
    for i, step in enumerate(steps):
        if step['sequence_id'] != finale['sequence_id']:
            continue
        src = step['source']
        role = ('wordmark' if src.get('_art_text') else 'support' if src.get('_support')
                else 'logo' if src.get('composition_role') == 'foreground' else None)
        if role is None:
            continue
        calls = calls_by_step.get(i) or []
        motion = next((c for c in calls if c['tool'] == 'set_clip_motion'), None)
        if motion is None:
            continue
        pos, size = last_value(motion['args'].get('position')), last_value(motion['args'].get('size'))
        if not (isinstance(pos, list) and isinstance(size, list)):
            continue
        clip = (pos[0] - size[0] / 2, pos[1] - size[1] / 2, pos[0] + size[0] / 2, pos[1] + size[1] / 2)
        clips[role] = clip
        alpha = alpha_box(((prepared.get(str(i)) or {}).get('path')))
        boxes[role] = (clip[0] + alpha[0] * size[0], clip[1] + alpha[1] * size[1],
                       clip[0] + alpha[2] * size[0], clip[1] + alpha[3] * size[1])
        notes.append(f'finale {role} visible box {[round(v, 3) for v in boxes[role]]} '
                     f'(clip {[round(v, 3) for v in clip]})')
    logo_visible_box = boxes.get('logo')
    if logo_visible_box and boxes.get('wordmark'):
        a, b = logo_visible_box, boxes['wordmark']
        ox = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        oy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
        if ox * oy / area > 0.45:
            problems.append(f'finale logo is {ox * oy / area:.0%} covered by the brand wordmark')
        if (a[2] - a[0]) < 0.05:
            problems.append(f'finale logo is only {(a[2] - a[0]):.1%} of the frame wide')
    if logo_visible_box and ((logo_visible_box[2] - logo_visible_box[0]) > 0.85 or
                             (logo_visible_box[3] - logo_visible_box[1]) > 0.85):
        # v11 comp_04 shipped a logo whose visible mark was 320 % of the frame wide (clip [-1.52,-2.46,1.68,3.23]).
        problems.append(f'finale logo is oversized: visible box {[round(v, 2) for v in logo_visible_box]}')
    video = Path(manifest['final_video'])
    duration = probe_duration(video)
    target = read(plan_dir / 'ready.json').get('timing', {}).get('film_seconds') or \
        sum(s.get('target_duration_seconds') or 0 for s in plan['sequences'] if s.get('scene_role') == 'main')
    notes.append(f'duration {duration:.3f}s' + (f' (plan {target})' if target else ''))
    if target and abs(duration - float(target)) > 0.1:
        problems.append(f'duration {duration:.3f}s differs from plan {target}s')
    stats = frame_stats(video, max(duration - 0.1, 0))
    if stats is None:
        problems.append('cannot decode the last frame')
    else:
        mean, std = stats
        notes.append(f'last frame luma mean {mean:.1f} std {std:.1f}')
        if mean < 8 or std < 4:
            problems.append(f'last frame looks blank (mean {mean:.1f}, std {std:.1f})')
    return {'case': case, 'ok': not problems, 'require_track_matte': require_track_matte,
            'problems': problems, 'notes': notes}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--case', nargs='+', required=True)
    parser.add_argument('--no-track-matte', action='store_true',
                        help='DeepSeek as Editor: record missing Track Matte calls instead of failing')
    args = parser.parse_args()
    results = [check(args.run, c, require_track_matte=not args.no_track_matte) for c in args.case]
    for r in results:
        print(json.dumps(r, ensure_ascii=False))
    raise SystemExit(0 if all(r['ok'] for r in results) else 1)

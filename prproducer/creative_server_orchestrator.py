"""Query/fulfilled-plan -> worker-local RL tool calls -> FFmpeg final video."""
from __future__ import annotations
from prp_config import CATALOG_DB, EDITOR_BASE_URL, alias_path, is_shared_path
import argparse
import copy
import importlib.util
import json
import subprocess
import os
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prproducer.creative_plan_adapter import adapt
from prproducer.server_orchestrator import save
from prproducer.source_time_compat import media_duration, intersect_insert_source_times, normalize_insert_source_times


def local_path(value):
    return alias_path(value)


def text_source(item, width, height):
    return {"kind": "text_graphic", "name": item["text_content"],
            "projectItemAlias": None, "textContent": [item["text_content"]],
            "sourceDisplaySize": [width, height]}


def media_display_size(path, kind):
    """Read intrinsic geometry for the v3/L1 state view without guessing kind."""
    if kind == 'image':
        from PIL import Image
        with Image.open(path) as image:
            return list(image.size)
    if kind == 'video':
        raw = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height', '-of', 'json', str(path)], timeout=60)
        stream = json.loads(raw)['streams'][0]
        return [stream['width'], stream['height']]
    return None


def localizable_insert_ids(calls, existing):
    """Give newly allocated runtime clips IDs recognized by the training codec."""
    occupied = set(existing)
    replacements = {}
    for call in calls:
        if call.get("tool") not in {"create_clip_from_project_item", "insert_graphic_clip"}:
            continue
        alias = call["args"]["clipAlias"]
        candidate = "clip:000f" + alias.split(":", 1)[1]
        while candidate in occupied:
            candidate += "0"
        replacements[alias] = candidate
        occupied.add(candidate)

    def replace(value):
        if isinstance(value, str):
            return replacements.get(value, value)
        if isinstance(value, list):
            return [replace(item) for item in value]
        if isinstance(value, dict):
            return {key: replace(item) for key, item in value.items()}
        return value

    return replace(calls)


def media_source(item, directory):
    fulfillment = item.get("_fulfillment") or {}
    candidates = fulfillment.get("local") or []
    if fulfillment.get("result"):
        candidates = [fulfillment["result"]] + candidates
    for candidate in candidates:
        path = local_path(candidate.get("source_path") or candidate.get("path") or "")
        from prproducer.creative_local_cache import cached_source
        if is_shared_path(path):
            path = cached_source(path)
        if path.is_file():
            return path, candidate
    # Download only a retrieved provider URL; never invent a replacement asset.
    for candidate in fulfillment.get("stock") or []:
        if not candidate.get("url"):
            continue
        import tempfile
        from prproducer.stock_fetch import fetch_to_path
        extension = ".mp4" if item["type"] == "video" else ".jpg"
        path = directory / f"{candidate['source']}_{candidate['id']}{extension}"
        with tempfile.TemporaryDirectory(dir=directory, prefix='stock-download-') as temporary:
            partial = Path(temporary) / ('media' + extension)
            fetch_to_path(candidate['url'], partial)
            if path.exists():
                raise FileExistsError(path)
            partial.rename(path)
        return path, candidate
    raise ValueError(f"Unfulfilled source: {item.get('query') or item.get('prompt')}; {fulfillment.get('error')}")


def make_row(payload, guidance, sequence_target, *, v3_item_kinds=None,
             v3_source_sizes=None, v3_sequence_duration=None):
    from export_ms_swift_qwen_omni_dataset import (
        DEFAULT_SYSTEM_PROMPT, build_media_prefix_and_payloads, build_user_text)
    from demo_qwen_omni_infer_from_payload import encode_record_as_compact_v2
    from export_selected_step_cot import update_guidance, sequence_overall_caption_prompt
    if not isinstance(sequence_target, str) or not sequence_target.strip():
        raise ValueError('Missing sequence_target; run AssetCollector phase two first')
    prefix, images, videos, audios, valid, skipped = build_media_prefix_and_payloads(
        payload, vision_min_pixels=37632, vision_max_pixels=99568, max_ratio=200,
        audio_max_seconds=None, audio_max_samples=None)
    if not valid or skipped:
        raise ValueError(f"Invalid input media: {skipped}")
    body, truncation = build_user_text(payload, 0)
    row = {"messages": [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                        {"role": "user", "content": prefix + body}],
           "metadata": {"case_id": payload["case_id"], "step_index": payload["step_index"],
                        "sequence_name": payload["sequence_name"], "truncation": truncation},
           "images": images, "videos": videos, "audios": audios}
    row = encode_record_as_compact_v2(row)
    user = row["messages"][1]
    # The compact-v2 parser uses the original trailing instruction as its state
    # terminator. Rewrite instructions only after state/ID encoding, as in export.
    user["content"] = update_guidance(user["content"])
    goal = sequence_overall_caption_prompt({'sequence_context': {
        'caption': {'overall_description': sequence_target.strip()}}})
    user["content"] += ("\n\n" + goal +
        "Use the semantic plan to explain the intended edit and its concrete parameters "
        "inside <think>...</think>. Then return a JSON object containing only ToolCalls.\n"
        "Semantic plan:\n" + json.dumps(guidance, ensure_ascii=False) + "\n")
    duration = payload.get('sequence_duration_seconds')
    if os.environ.get('CREATIVE_SEQUENCE_DURATION') == '1' and duration is not None:
        # SPEC_TIMEBASE_TEXTCLIP_FLATTEN_20261026 section 3: the line after sequence_name.
        line = f"sequence_name: {payload['sequence_name']}\n"
        if user['content'].count(line) != 1:
            raise ValueError('Missing/ambiguous sequence_name line for sequence duration')
        user['content'] = user['content'].replace(
            line, line + f"sequence_duration_seconds: {round(float(duration), 4):g}\n", 1)
    if os.environ.get('CREATIVE_SOURCE_ASSET_CAPTION') == '1':
        from compact_v2_codec import encode_local_ids
        caption = payload['input']['source_asset'].get('caption')
        generated = payload['input']['source_asset'].get('kind') == 'generated_item'
        if not isinstance(caption, str) or (not caption.strip() and not generated):
            raise ValueError('Missing current source asset caption for caption-trained checkpoint')
        marker = '\n\nproject_state_json:\n'
        if user['content'].count(marker) != 1:
            raise ValueError('Missing/ambiguous state boundary for source caption')
        encoded = encode_local_ids(caption, row['metadata']['localIdMap'])
        block = '\n\nSource asset caption:\n' + json.dumps(encoded, ensure_ascii=False)
        user['content'] = user['content'].replace(marker, block + marker, 1)
    if v3_sequence_duration is not None:
        from prproducer.creative_v3_l1_prompt import convert_row
        row = convert_row(row, native_item_kinds=v3_item_kinds or {},
                          native_source_sizes=v3_source_sizes or {},
                          sequence_duration_seconds=v3_sequence_duration)
    return row


def preallocate_tracks(sequence, assets):
    """One available track per material, separated by media type; no forced binding."""
    from self_forcing_dataset_utils import ensure_track
    for kind in ("video", "audio"):
        count = sum((item["type"] == "audio") == (kind == "audio") for item in assets)
        if count:
            ensure_track(sequence, kind, count - 1)


def apply_creative_calls(state, calls, sequence):
    """Skip only undefined tools, retaining failures of defined operations."""
    executed, skipped = [], []
    for index, call in enumerate(calls):
        previous_reasons = len(state.ignored_reasons)
        if state.apply_call(call, default_sequence=sequence):
            executed.append(call)
            continue
        reasons = state.ignored_reasons[previous_reasons:]
        if reasons and all(reason.get("reason") == "unsupported_tool" for reason in reasons):
            skipped.append({"call_index": index, "call": call, "reasons": reasons})
            continue
        raise ValueError(f"Defined tool call not applied: {call}; {reasons}")
    return executed, skipped


def apply_fixed_timing(calls, fixed):
    """AssetCollector-fixed placement of a main-sequence clip (user-approved 10-27).

    The inserted clip's timeline/source range is set to the fixed budget; the model's own values
    stay in tool_calls.original.json and in the returned changes. Track and effects are kept.
    """
    result, changes = copy.deepcopy(calls), []
    duration = fixed['end_seconds'] - fixed['start_seconds']
    for index, call in enumerate(result):
        if call.get('tool') != 'create_clip_from_project_item':
            continue
        args = call['args']
        before = {k: args.get(k) for k in ('startTimeSeconds', 'endTimeSeconds', 'sourceInSeconds',
                                            'sourceOutSeconds', 'originalSourceOutSeconds')}
        args.update(startTimeSeconds=fixed['start_seconds'], endTimeSeconds=fixed['end_seconds'],
                    sourceInSeconds=fixed['source_in_seconds'], sourceOutSeconds=fixed['source_out_seconds'])
        if args.get('originalSourceInSeconds') is not None:
            args['originalSourceOutSeconds'] = round(float(args['originalSourceInSeconds']) + duration, 4)
        after = {k: args.get(k) for k in before}
        if after != before:
            changes.append({'call_index': index, 'before': before, 'after': after})
    return result, changes


def adjustment_source_clock(state, calls, new_aliases):
    """Keep an adjustment layer's own source clock, as Premiere and the training rows do.

    Its keyframes are written on that clock (originalSourceInSeconds, about 3600 s). The
    online state stores sourceInSeconds (0), so the renderer can only floor the keyframes to
    3600 s and the whole animation lands up to 0.4 s late on a 0.2-0.4 s layer. Media-less
    adjustment clips use the in-point for nothing else.
    """
    from ffmpeg_online_rl_env import seconds_payload
    changes = []
    for call in calls:
        args = call.get("args") or {}
        alias = args.get("clipAlias")
        if (call.get("tool") != "create_clip_from_project_item" or alias not in new_aliases
                or args.get("originalSourceInSeconds") is None):
            continue
        clip = state.clips_by_alias[alias]
        start = float(args["originalSourceInSeconds"])
        end = float(args.get("originalSourceOutSeconds",
                             start + float(args.get("sourceOutSeconds", 0)) - float(args.get("sourceInSeconds", 0))))
        changes.append({"clipAlias": alias, "in_point": [clip["in_point"], start],
                        "out_point": [clip["out_point"], end]})
        clip["in_point"], clip["out_point"] = seconds_payload(start), seconds_payload(end)
    return changes


def negate_matte(path, channel, directory):
    """Normalize matte polarity without converting source alpha to lossy luma."""
    if channel == 'alpha':
        target = directory / f'{Path(path).stem}.negated_alpha_argb_v1.mov'
        if not target.exists():
            partial = target.with_suffix('.partial.mov')
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-threads', '2',
                '-i', str(path), '-map', '0:v:0', '-map_metadata', '-1', '-write_tmcd', '0', '-an',
                '-vf', 'format=argb,negate=negate_alpha=1', '-vsync', '0', '-c:v', 'qtrle', '-pix_fmt', 'argb',
                '-threads', '2', str(partial)], check=True, capture_output=True, timeout=600)
            partial.replace(target)
        return target
    # Preserve the existing luminance-matte behavior and cache filename.
    target = directory / f'{Path(path).stem}.negated.mp4'
    if not target.exists():
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(path), '-map', '0:v:0', '-an',
                        '-vf', 'format=gray,negate,format=yuv420p', '-c:v', 'libx264', '-crf', '12',
                        str(target)], check=True, capture_output=True, timeout=600)
    return target


# Kept around the measured reveal so the hand-off is not cut on its first or last frame.
MATTE_TRIM_HEAD_SECONDS = 0.1
MATTE_TRIM_TAIL_SECONDS = 0.2


def trim_matte_to_reveal(path, validation, directory, output_size=None):
    """Cut a transition matte to its measured reveal.

    Library mattes often hold blank for seconds before the shape appears (one circle
    matte waits 2.6 s of 3.4 s) and some swing back after revealing. The Editor cannot
    see either, and the plan starts the matte together with its consumer, so the
    prepared source runs only from just before the reveal starts to just after it ends.
    It is also fitted to the output frame like a background plate: a 4K matte placed at
    native size in a 1080p edit shows only its centre and reveals twice as fast.
    """
    motion = validation.get('matte_motion') or {}
    start, end = motion.get('reveal_start_seconds'), motion.get('reveal_end_seconds')
    duration = motion.get('duration_seconds')
    if motion.get('static') or start is None or end is None or duration is None:
        return path
    head = max(0.0, start - MATTE_TRIM_HEAD_SECONDS)
    keep = min(duration, end + MATTE_TRIM_TAIL_SECONDS) - head
    fit = []
    if output_size:
        width, height = output_size
        size = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height', '-of', 'csv=p=0', str(path)], timeout=60).decode().strip()
        if size != f'{width},{height}':
            fit = ['-vf', f'scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}']
    if head <= 0.0 and head + keep >= duration and not fit:
        return path
    alpha = validation.get('compositing', {}).get('matte_channel') == 'alpha'
    target = directory / f"{Path(path).stem}.reveal{'.mov' if alpha else '.mp4'}"
    if not target.exists():
        # Re-encode for a frame-exact head cut; ProRes 4444 keeps an alpha matte's alpha.
        codec = (['-c:v', 'prores_ks', '-profile:v', '4444', '-pix_fmt', 'yuva444p10le'] if alpha
                 else ['-c:v', 'libx264', '-crf', '12', '-pix_fmt', 'yuv420p'])
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{head:.4f}', '-i', str(path),
                        '-t', f'{keep:.4f}', '-map', '0:v:0', '-an', *fit, *codec, str(target)],
                       check=True, capture_output=True, timeout=600)
    validation['matte_trim'] = {'source': str(path), 'prepared_path': str(target),
                                'start_seconds': round(head, 4), 'kept_seconds': round(keep, 4),
                                'source_seconds': duration}
    return target


def prepare_assets(steps, output_dir, assets_dir, resume=False, completed=0, output_size=None):
    """Resolve and caption all acquired sources before the first Editor call."""
    from prproducer.creative_caption_input import visual_caption
    from prproducer.creative_audio_caption_gemini import caption_audio
    from asset_library.image_matting import prepare_image
    from asset_library.video_matting import prepare_video
    prepared, audio = {}, {}
    for ordinal, step in enumerate(steps):
        item = step["source"]
        directory = output_dir / f"step_{ordinal + 1:04d}"
        directory.mkdir(exist_ok=resume)
        if item["type"] in ("sequence", "generated"):
            # A nested render exists only after editing its child sequence; a generated
            # item (adjustment layer) has no media to resolve or caption.
            continue
        if item["type"] == "text":
            prepared[ordinal] = {"caption": "Text graphic displaying exactly: " + item["text_content"]}
            continue
        path, candidate = media_source(item, assets_dir)
        if item.get('composition_role') == 'effect' or item.get('asset_class') in ('effect', 'mask'):
            if item.get('_fulfillment', {}).get('mode') == 'generate':
                raise ValueError('Effect generation is forbidden; retrieve an existing effect source')
            from asset_library.alpha_validation import require_effect_compositing
            item.setdefault('_fulfillment', {})['alpha_validation'] = require_effect_compositing(
                path, item['type'], directory, candidate.get('compositing_decision'),
                mask=item.get('asset_class') == 'mask')
            if item.get('asset_class') == 'mask' and item['type'] == 'video':
                validation = item['_fulfillment']['alpha_validation']
                if (validation.get('matte_motion') or {}).get('normalizable'):
                    channel = validation['compositing'].get('matte_channel')
                    path = negate_matte(path, channel, directory)
                    validation = require_effect_compositing(
                        path, item['type'], directory / 'normalized_matte', candidate.get('compositing_decision'),
                        mask=True)
                    validation['normalized_from'] = {'channel': channel, 'reverse': False}
                    item['_fulfillment']['alpha_validation'] = validation
                trimmed = trim_matte_to_reveal(path, validation, directory, output_size)
                if trimmed != path:
                    trim = validation['matte_trim']
                    normalized = validation.get('normalized_from')
                    validation = require_effect_compositing(
                        trimmed, item['type'], directory / 'trimmed_matte',
                        candidate.get('compositing_decision'), mask=True)
                    validation.update(matte_trim=trim, **({'normalized_from': normalized} if normalized else {}))
                    item['_fulfillment']['alpha_validation'] = validation
                    path = trimmed
                if item.get('_handoff') and not validation['compositing'].get('matte_persists_after_end'):
                    raise ValueError('Prepared hand-off matte does not leave its scene fully visible: '
                                     + str(validation['compositing'].get('matte_summary')))
                # Stage two and the stacking check read the decision: give them the
                # measurements of the file that will actually be edited.
                decision = candidate.setdefault('compositing_decision', {})
                decision.update({k: v for k, v in validation['compositing'].items() if k.startswith('matte_')})
        if item.get('composition_role') == 'background':
            # Covers reused/retained sources that bypass candidate review too.
            if output_size is None:
                raise ValueError('Background preparation requires the output dimensions')
            report = candidate.get('background_crop') or {}
            if (report.get('output_dimensions') != list(output_size)
                    or report.get('prepared_path') != str(path)):
                from asset_library.background_crop import prepare_background
                candidate = prepare_background({**candidate, 'source_path': str(path)},
                    item['type'], *output_size, directory / 'background_preparation')
                item.setdefault('_fulfillment', {})['result'] = candidate
                path = Path(candidate['source_path'])
        if item["type"] == "image" and item.get('composition_role') != 'background' and (ordinal >= completed or
                (directory / (path.stem + ".cutout.json")).exists()):
            path = prepare_image(item, path, directory)
        if item['type'] == 'video':
            path = prepare_video(item, path, directory)
        if item["type"] == "audio":
            # Reuse the content-hash-validated online acquisition caption cache.
            record = caption_audio(path, cache_dir=candidate.get('_audio_caption_cache_dir') or directory / "audio_caption")
            audio[str(path)] = record
            caption = json.dumps(record["caption"], ensure_ascii=False)
        else:
            evidence = directory / "visual_caption.json"
            if item.get('_handoff') and item.get('asset_class') == 'mask' and item['type'] == 'video':
                from prproducer.creative_caption_resume import caption_for_source
                caption = caption_for_source(path, item['type'], directory, visual_caption)
            elif resume and evidence.exists():
                record = json.loads(evidence.read_text())
                from prproducer.creative_local_cache import cached_source
                if cached_source(record["source"]) != path:
                    raise ValueError("Saved caption source differs from resolved asset")
                caption = record["annotation"]["caption"]
            else:
                caption = visual_caption(path, item["type"], directory)
        prepared[ordinal] = {"path": str(path), "caption": caption}
        if item['type'] == 'image':
            from PIL import Image
            from asset_library.image_matting import alpha_stats
            with Image.open(path) as image:
                prepared[ordinal]['source_metadata'] = {'width': image.width, 'height': image.height,
                    'alpha': alpha_stats(image.convert('RGBA'))}
            alpha = prepared[ordinal]['source_metadata']['alpha']
            if alpha['alpha_min'] == 0 and alpha['alpha_max'] == 255:
                caption += (' Measured alpha evidence: this RGBA source contains transparent pixels '
                            f"({alpha['transparent_fraction']:.1%} of the canvas) and opaque foreground pixels. "
                            'Composite using its alpha; RGB colors in fully transparent pixels are not a visible background.')
                prepared[ordinal]['caption'] = caption
        if item['type'] == 'video':
            alpha = item.get('_fulfillment', {}).get('video_postprocessing', {}).get('alpha_validation', {})
            if alpha.get('usable'):
                caption += (' Measured alpha evidence: this prepared video contains transparent '
                            'and visible foreground pixels. Composite using its source alpha; '
                            'RGB colors in fully transparent pixels are not a visible background.')
                prepared[ordinal]['caption'] = caption
        candidate = item.get('_fulfillment', {}).get('result')
        if isinstance(candidate, dict):
            candidate['caption'] = caption
    save(output_dir / "asset_captions.json", prepared)
    return prepared, audio


def run(args):
    # Online stock retrieval uses its own keys, never the ModelProxy credential.
    stock_keys = Path(os.environ.get('PRPRODUCER_STOCK_KEYS_FILE', str(Path.home() / '.config/prproducer/stock_api_keys.env')))
    if stock_keys.is_file():
        import shlex
        for line in stock_keys.read_text().splitlines():
            name, separator, raw = line.removeprefix('export ').partition('=')
            name = name.strip()
            if separator and name in ('PIXABAY_API_KEY', 'PEXELS_API_KEY'):
                values = shlex.split(raw, comments=True)
                if len(values) == 1:
                    os.environ.setdefault(name, values[0])
    from ffmpeg_online_rl_env import FFmpegOnlineRLConfig, FFmpegOnlineRLEnvironment
    from implicit_tool_call_bindings import complete_implicit_create_bindings
    from self_forcing_dataset_utils import (PromptRolloutState, decode_compact_v2_value,
                                           compact_v2_id_map, parse_assistant_tool_calls)
    from prproducer.creative_caption_input import visual_caption, prepare_audio
    from prproducer.qwen35_vllm_eval_client import Qwen35VllmEvalClient
    tool_contract = os.environ.get('CREATIVE_TOOL_CONTRACT', 'v2')
    if tool_contract not in {'v2', 'v3', 'clip-track-v2'}:
        raise ValueError(f'Unknown creative tool contract: {tool_contract}')
    clip_track_contract = tool_contract == 'clip-track-v2'
    if clip_track_contract:
        # Same v3 tools/clocks; only the model-facing state representation changes.
        tool_contract = 'v3'
    if tool_contract == 'v3' and os.environ.get('CREATIVE_SOURCE_ASSET_CAPTION') != '1':
        raise ValueError('v3/L1 inference requires the trained source asset caption block')
    resume = getattr(args, "resume", False)
    args.output_dir.mkdir(parents=True, exist_ok=resume)
    assets_dir = args.output_dir / "assets"
    assets_dir.mkdir(exist_ok=resume)
    manifest = json.loads((args.output_dir / "run_manifest.json").read_text()) if resume else {"steps": []}
    completed = len(manifest["steps"])
    # Keep already-queued, explicitly frozen raw-prediction comparisons intact.
    # New production runs default to the approved classified interval policy.
    comparison_config = args.output_dir.parent.parent / 'run_config.json'
    frozen_raw_comparison = (comparison_config.is_file() and
        json.loads(comparison_config.read_text()).get('source_interval_repair_added') is False)
    manifest['source_interval_policy'] = 'frozen_original' if frozen_raw_comparison else 'classified_v1'
    manifest.update(host=socket.gethostname(), pid=os.getpid(), status="running")
    manifest.pop("error", None)
    save(args.output_dir / "run_manifest.json", manifest)
    def phase(label, step=None):
        manifest.update(phase=label, current_step=step)
        manifest.setdefault('events', []).append({'phase': label, 'step': step,
            'time': datetime.now(timezone.utc).isoformat()})
        save(args.output_dir / 'run_manifest.json', manifest)
    try:
        two_stage = not args.plan and getattr(args, 'two_stage', True)
        phase('素材 query/prompt 规划' if two_stage else '概念提取 / 五字段规划')
        if args.plan:
            document = json.loads(args.plan.read_text())
            plan = document.get("plan", document)
            original_request = args.plan.parent / 'planner_request.json'
            if original_request.is_file() and original_request.parent != args.output_dir:
                save(args.output_dir / 'planner_request.json', json.loads(original_request.read_text()))
        else:
            # Keep the existing planning model and retrieval implementation;
            # use the native five-field semantic-plan rules.
            sys.path.insert(0, str(ROOT / "asset_library"))
            spec = importlib.util.spec_from_file_location("existing_asset_plan", ROOT / "asset_library/plan.py")
            planner = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(planner)
            from semantic_case_annotation.caption_assets_shared import load_api_key
            if not os.environ.get("API_KEY"):
                os.environ["API_KEY"] = load_api_key(Path(os.environ["AUDIO_CAPTION_API_KEY_FILE"]))
            if two_stage:
                from prproducer.creative_two_stage import plan_acquisition
                plan, request = plan_acquisition(args.query, args.case_id, args.output_dir,
                                                width=args.width, height=args.height)
                meta = {'workflow': 'two_stage', 'validation_errors': []}
            else:
                plan, request, meta = planner.plan(args.query, schema="five-fields",
                    single_sequence=True, case_id=args.case_id)
            save(args.output_dir / "planner_request.json", request)
            save(args.output_dir / "planned_sequences.json", plan)
            save(args.output_dir / "planner_metadata.json", meta)
            if meta.get("validation_errors"):
                raise ValueError(f"Planner validation failed: {meta['validation_errors']}")
            # Generate images in the bounded visual-review loop, never generate video here.
            phase('素材检索 / 候选收集')
            planner.fulfill(plan, db=str(args.db), do_generate=False, gen_dir=str(assets_dir),
                            image_model="gemini-2.5-flash-image-preview")
        save(args.output_dir / "creative_plan.json", plan)
        from prproducer.creative_asset_grounding import select_assets
        if not resume:
            phase('素材评分 / 生图 / 选定')
            if getattr(args, 'retain_selected_assets', False):
                select_assets(plan, assets_dir, args.db, do_generate=args.generate, retain_selected=True)
            else:
                from prproducer.creative_visual_selection import select_visual_assets
                request = json.loads((args.output_dir / 'planner_request.json').read_text()) if (args.output_dir / 'planner_request.json').is_file() else {}
                select_visual_assets(plan, assets_dir, args.db, do_generate=args.generate,
                    acquisition_only=two_stage,
                    context={'original_query': request.get('user_query') or args.query,
                             'project_request': request,
                             'output': {'width': args.width, 'height': args.height, 'fps': args.fps}})
        steps = adapt(plan)
        phase('素材预处理 / 裁切抠图 / caption')
        if getattr(args, 'prepared_assets', None):
            frozen = json.loads(args.prepared_assets.read_text())
            prepared_assets = {int(k): v for k, v in frozen['prepared'].items()}
            prepared_audio = frozen['audio']
            if set(prepared_assets) != set(range(len(steps))):
                raise ValueError('Frozen prepared-source count differs from editing steps')
            for ordinal, step in enumerate(steps):
                saved = prepared_assets[ordinal]
                if saved['asset_order'] != step['asset_order'] or saved['sequence_id'] != step['sequence_id']:
                    raise ValueError('Frozen prepared-source identity differs from editing step')
                if step['source']['type'] not in ('text', 'sequence', 'generated') and not Path(saved['path']).is_file():
                    raise FileNotFoundError(saved['path'])
        else:
            prepared_assets, prepared_audio = prepare_assets(
                steps, args.output_dir, assets_dir, resume, completed,
                output_size=(args.width, args.height))
        save(args.output_dir / 'caption_prepared_creative_plan.json', plan)
        if two_stage:
            phase('时间戳标注 / 素材选段 / 实际裁切')
            from prproducer.creative_temporal_sources import prepare_temporal_sources
            request, prepared_assets, prepared_audio = prepare_temporal_sources(
                plan, request, prepared_assets, prepared_audio, args.output_dir / 'temporal_sources')
            phase('选定素材 / 全局五字段规划')
            from prproducer.creative_two_stage import plan_selected
            plan_selected(plan, request, prepared_assets, args.output_dir)
            steps = adapt(plan)
        # Captions describe the prepared sources for Editor inputs. Do not run a
        # second caption-only acceptance or rewrite the selected semantic plans.
        save(args.output_dir / "creative_plan.json", plan)
        save(args.output_dir / "adapted_steps.json", steps)
        from prproducer.creative_fixed_tracks import RULE, fixed_main_tracks, apply_fixed_tracks
        fixed_tracks = fixed_main_tracks(plan)
        fixed_clip_bindings = {}
        if fixed_tracks:
            manifest['main_track_policy'] = RULE
            save(args.output_dir / 'fixed_main_tracks.json', {
                'rule': RULE, 'placements': [dict(sequence_id=sid, asset_order=order, **value)
                    for (sid, order), value in fixed_tracks.items()]})
        sequences, sequence_nodes = [], {}
        children = []
        for ordinal, sequence in enumerate(plan["sequences"]):
            node = f"000f{0x91000000 + ordinal:08x}"
            sequence_nodes[sequence["sequence_id"]] = node
            project_item = {"node_id": node, "name": sequence["sequence_name"], "type": 1, "is_sequence": True}
            children.append(copy.deepcopy(project_item))
            initial_sequence = {"name": sequence["sequence_name"], "project_item": project_item,
                              "frame_size": {"width": args.width, "height": args.height},
                              "video_tracks": [], "audio_tracks": []}
            preallocate_tracks(initial_sequence, sequence["assets"])
            sequences.append(initial_sequence)
        template = {"project": {"name": args.case_id, "root_item": {
            "name": args.case_id, "node_id": "000f90000000", "type": 0, "is_sequence": False, "children": children},
            "sequences": sequences}}
        state_path = args.output_dir / "initial_state.json"
        save(state_path, template)
        config = FFmpegOnlineRLConfig(state_json=state_path, sequence=sequences[0]["name"],
            media_root=args.output_dir, output_dir=args.output_dir, width=args.width,
            height=args.height, fps=args.fps, full_duration=True, prune_render_state=True)
        env = FFmpegOnlineRLEnvironment(config, template_state=template)
        prompt_state = PromptRolloutState()
        external_model = os.environ.get("CREATIVE_EDITOR_MODEL")
        if external_model:
            from prproducer.creative_api_editor_client import ApiEditorClient
            client = ApiEditorClient(external_model, os.environ["CREATIVE_EDITOR_API_KEY_FILE"])
            manifest["editor_model"] = external_model
        else:
            client = Qwen35VllmEvalClient(os.environ.get("CREATIVE_VLLM_BASE_URL", EDITOR_BASE_URL), "qwen3.5-9b", 11000)
        observations = {}
        source_paths = {}
        v3_item_kinds, v3_source_sizes = {}, {}
        for ordinal, step in enumerate(steps):
            directory = args.output_dir / f"step_{ordinal + 1:04d}"
            directory.mkdir(exist_ok=True)
            item = step["source"]
            node = sequence_nodes[step["sequence_id"]]
            alias = f"sequence:{node}"
            current = env.state.sequences_by_alias[alias]
            source = {"kind": item["type"], "name": item.get("text_content") or f"Asset {ordinal + 1}"}
            caption = ""
            if item["type"] == "sequence":
                source_node = sequence_nodes[item["source_sequence_id"]]
                # Training names a nested source by its child sequence ("Scene 01"), not an ordinal.
                source["name"] = next(s["sequence_name"] for s in plan["sequences"]
                                      if s["sequence_id"] == item["source_sequence_id"])
                source.update(kind="sequence_render", projectItemAlias=f"project-item:{source_node}",
                              sequenceAlias=f"sequence:{source_node}",
                              resolvedRenderVideoPath=str(observations[item["source_sequence_id"]]))
                source_paths[source_node] = observations[item["source_sequence_id"]]
                if tool_contract == 'v3':
                    # Training rows give a nested source its child frame size; the L1 state needs it
                    # to omit an identity Motion on the nested clip, as the training state does.
                    source['sourceDisplaySize'] = [args.width, args.height]
                caption = (json.loads((directory / "visual_caption.json").read_text())["annotation"]["caption"]
                    if ordinal < completed else visual_caption(source_paths[source_node], "video", directory))
            elif item["type"] == "text":
                source = text_source(item, args.width, args.height)
                caption = prepared_assets[ordinal]["caption"]
            elif item["type"] == "generated":
                # Premiere's source-less Adjustment Layer, as the training rows present it:
                # a generated_item with an empty caption. The renderer recognises it by its
                # media-less project item named "Adjustment Layer".
                if item.get("generated_kind") != "adjustment_layer":
                    raise ValueError(f"Unsupported generated item: {item.get('generated_kind')}")
                source_node = f"000f{0x93000000 + ordinal:08x}"
                source = {"kind": "generated_item", "name": "Adjustment Layer",
                          "projectItemAlias": f"project-item:{source_node}",
                          "sourceDisplaySize": [args.width, args.height]}
                project_item = {"node_id": source_node, "name": "Adjustment Layer", "type": 1,
                                "media_path": "", "is_sequence": False, "is_offline": False,
                                "generated_type": "adjustment_layer"}
                env.state.state["project"]["root_item"]["children"].append(project_item)
                env.state._remember_project_item(project_item)
            else:
                path = Path(prepared_assets[ordinal]["path"])
                source_node = f"000f{0x92000000 + ordinal:08x}"
                source.update(name=path.name, resolvedFilePath=str(path), projectItemAlias=f"project-item:{source_node}")
                source_paths[source_node] = path
                caption = prepared_assets[ordinal]["caption"]
                project_item = {"node_id": source_node, "name": path.name, "type": 1,
                                "media_path": str(path), "is_sequence": False, "is_offline": False}
                env.state.state["project"]["root_item"]["children"].append(project_item)
                env.state._remember_project_item(project_item)
                if tool_contract == 'v3':
                    display_size = media_display_size(path, item['type'])
                    if display_size:
                        source['sourceDisplaySize'] = display_size
            if tool_contract == 'v3' and source.get('projectItemAlias'):
                item_node = source['projectItemAlias'].split(':', 1)[1]
                v3_item_kinds[item_node] = (item.get('generated_kind') or source['kind'])
                if source.get('sourceDisplaySize'):
                    v3_source_sizes[item_node] = tuple(source['sourceDisplaySize'])
            source['caption'] = caption
            snapshot = copy.deepcopy(env.state.state)
            snapshot["project"]["active_sequence_alias"] = alias
            if ordinal < completed:
                calls = json.loads((directory / "tool_calls.json").read_text())
                fixed = fixed_tracks.get((step['sequence_id'], int(step['asset_order'])))
                if fixed is not None:
                    _, track_changes, bindings = apply_fixed_tracks(calls, fixed, fixed_clip_bindings)
                    if track_changes:
                        raise ValueError('Saved main-sequence calls violate fixed tracks; rerun the main '
                                         'sequence in a new output directory instead of reusing stale renders')
                    fixed_clip_bindings.update(bindings)
                if clip_track_contract:
                    from prproducer.clip_track_state import assert_exclusive_inserts
                    assert_exclusive_inserts(calls, current)
                previous = set(env.state.clips_by_alias)
                executed, skipped = apply_creative_calls(env.state, calls, alias)
                if clip_track_contract:
                    from prproducer.clip_track_state import assert_exclusive_sequence
                    assert_exclusive_sequence(current)
                save(directory / "skipped_tool_calls.json", skipped)
                for clip_alias in set(env.state.clips_by_alias) - previous:
                    if caption:
                        env.state.clips_by_alias[clip_alias]["caption"] = caption
                if item["type"] == "generated" and tool_contract == 'v2':
                    adjustment_source_clock(env.state, executed, set(env.state.clips_by_alias) - previous)
                prompt_state.apply_tool_calls(executed, gt_project_state=snapshot,
                    default_sequence_alias=alias, default_project_item_alias=source.get("projectItemAlias"))
                observations[step["sequence_id"]] = Path(manifest["steps"][ordinal]["video"])
                continue
            # Use the same tool-call-derived components as evaluation/training,
            # not the renderer's internal component representation.
            prompt_snapshot = prompt_state.project_state_for_prompt(snapshot)
            prompt_current = prompt_state.sequence_by_alias[alias]
            payload = {"case_id": args.case_id, "step_index": ordinal + 1,
                       "sequence_name": current["name"], "input": {
                           "state_json": prompt_snapshot, "current_sequence_state_json": copy.deepcopy(prompt_current),
                           "current_render_is_empty": step["sequence_id"] not in observations,
                           "current_render_video_path": str(observations[step["sequence_id"]]) if step["sequence_id"] in observations else None,
                           "source_asset": source}}
            active_plan = next(s for s in plan['sequences'] if s['sequence_id'] == step['sequence_id'])
            sequence_target = active_plan.get('sequence_target')
            if active_plan.get('target_duration_seconds') is not None:
                payload['sequence_duration_seconds'] = active_plan['target_duration_seconds']
            v3_duration = None
            if tool_contract == 'v3':
                sequence_plan = next(s for s in plan['sequences']
                                     if s['sequence_id'] == step['sequence_id'])
                explicit = (sequence_plan.get('target_duration_seconds')
                            or plan.get('target_duration_seconds')
                            or os.environ.get('CREATIVE_V3_SEQUENCE_DURATION_SECONDS'))
                if explicit is None:
                    raise ValueError('v3 requires an explicit target_duration_seconds')
                v3_duration = float(explicit)
            row = make_row(payload, step["semantic_plan"], sequence_target,
                            v3_item_kinds=v3_item_kinds, v3_source_sizes=v3_source_sizes,
                            v3_sequence_duration=v3_duration)
            # Save the caption-conditioned row actually used by inference,
            # rather than its pre-audio-caption intermediate representation.
            row, audio_records = prepare_audio(row, directory, source_paths, prepared_audio)
            if audio_records:
                caption = json.dumps(audio_records[0]["caption"], ensure_ascii=False)
            if clip_track_contract:
                # Audio enrichment reads the L1 project view. Pack only after
                # enriching it so existing audio clips keep their evidence.
                from prproducer.clip_track_state import rewrite_prompt
                row = rewrite_prompt(row)
            benchmark_query = os.environ.get('CREATIVE_BENCHMARK_QUERY', '')
            if benchmark_query:
                from prproducer.stock_fetch import add_benchmark_request as add_request
                row = add_request(row, benchmark_query)
            save(directory / "input.json", row)
            phase('Editor 推理 / CoT / ToolCalls', ordinal + 1)
            from prproducer.creative_resume_prediction import predict_step
            prediction = predict_step(client, row, directory, 4096)
            content = prediction['content']
            save(directory / "model_output.json", prediction)
            calls, error = parse_assistant_tool_calls(content)
            if error:
                raise ValueError(error)
            calls = decode_compact_v2_value(calls, compact_v2_id_map(row))
            if tool_contract == 'v3':
                from prproducer.creative_v3_l1_execution import native_inserts, normalize_text_interval_precision
                save(directory / 'tool_calls.v3.json', calls)
                calls, precision_changes = normalize_text_interval_precision(calls, item.get('generated_kind') or item['type'])
                save(directory / 'text_interval_precision_compat.json', {'changes':precision_changes})
                if os.environ.get('CREATIVE_NORMALIZE_GENERATED_TEXT_CLOCK') == '1':
                    from prproducer.creative_v3_l1_execution import normalize_generated_text_clock
                    calls, text_clock_changes = normalize_generated_text_clock(calls)
                    save(directory / 'generated_text_clock_compat.json', {'changes': text_clock_changes})
                calls = native_inserts(calls, item.get('generated_kind') or item['type'])
            calls = complete_implicit_create_bindings(calls, default_sequence_alias=alias,
                default_project_item_alias=source.get("projectItemAlias"),
                existing_clip_aliases=env.state.clips_by_alias, bind_insert_to_new_clip=True)
            calls = localizable_insert_ids(calls, env.state.clips_by_alias)
            if tool_contract == 'v3':
                from prproducer.creative_v3_l1_execution import native_keyframes
                calls, clock_warnings = native_keyframes(calls, env.state.clips_by_alias, args.fps)
                save(directory / 'v3_clock_warnings.json', clock_warnings)
            save(directory / 'tool_calls.original.json', calls)
            model_layout_calls_before_bindings = copy.deepcopy(calls)
            fixed = fixed_tracks.get((step['sequence_id'], int(step['asset_order'])))
            if fixed is not None:
                calls, track_changes, bindings = apply_fixed_tracks(calls, fixed, fixed_clip_bindings)
                fixed_clip_bindings.update(bindings)
                save(directory / 'fixed_tracks_compat.json', {
                    'rule': RULE, 'fixed': fixed, 'changes': track_changes})
            if item.get('_fixed_timing'):
                calls, fixed_changes = apply_fixed_timing(calls, item['_fixed_timing'])
                save(directory / 'fixed_timing_compat.json', {
                    'rule': 'assetcollector_fixed_timing_v1', 'fixed': item['_fixed_timing'],
                    'changes': fixed_changes})
            if not frozen_raw_comparison:
                calls, normalization_changes = normalize_insert_source_times(
                    calls, item['type'], source_paths.get((source.get('projectItemAlias') or '').split(':')[-1]))
                save(directory / 'source_interval_compat.json', {
                    'source_kind': item['type'], 'changes': normalization_changes})
            if item['type'] in {'video', 'audio', 'sequence'}:
                duration = media_duration(source_paths[source_node])
                calls, changes = intersect_insert_source_times(calls, duration)
                save(directory / 'source_time_compat.json', {
                    'rule': 'model_source_interval_intersect_actual_media_interval',
                    'source_duration_seconds': duration, 'changes': changes})
            if os.environ.get('CREATIVE_MODEL_PREDICTIONS_ONLY') == '1':
                from prproducer.creative_entrance_keyframes import column_errors
                from prproducer.creative_model_layout_only import validate_model_layout
                from prproducer.creative_resume_prediction import row_digest
                save(directory / 'tool_calls.model.json', model_layout_calls_before_bindings)
                policy_receipt, column_problems = validate_model_layout(
                    calls, model_layout_calls_before_bindings, column_errors)
                save(directory / 'model_layout_policy.json', policy_receipt)
                if column_problems:
                    repair = directory / 'prediction_repair_request.json'
                    if repair.is_file():
                        raise ValueError(f'Keyframe columns still invalid after one repair: {column_problems[0]}')
                    save(repair, {'input_sha256': row_digest(row), 'previous_content': content,
                                  'error': column_problems[0], 'source': 'model-layout-only format validation'})
                    raise ValueError(f'Keyframe columns invalid ({column_problems[0]}); repair request written')
            elif os.environ.get('CREATIVE_ENTRANCE_KEYFRAMES') == 'rule':
                # 11-03: entrance animation written by rule from the Editor's settled values; value
                # sanity, finale hold and layout guards recorded in entrance_rule.json.
                from prproducer.creative_entrance_keyframes import rewrite_step, column_errors
                from prproducer.creative_resume_prediction import row_digest
                save(directory / 'tool_calls.model.json', calls)
                calls, entrance_receipt = rewrite_step(
                    calls, plan=plan, step=step, case_id=args.case_id, prepared=prepared_assets.get(ordinal),
                    observation=observations.get(step['sequence_id']), all_steps=steps,
                    all_prepared=prepared_assets)
                if plan.get('_handoffs'):
                    # 11-05 v9: scene hand-offs beyond Track Matte (creative_transitions_v9.py).
                    if plan.get('_handoff_mode') == 'model':
                        # 11-05 v10: the Editor's keyframes are kept where they pass validation.
                        from prproducer.creative_transitions_v10 import arbitrate
                        calls, entrance_receipt['handoff'] = arbitrate(
                            json.loads((directory / 'tool_calls.model.json').read_text()), calls, plan, step,
                            prepared_assets.get(ordinal))
                    else:
                        from prproducer.creative_transitions_v9 import rewrite as handoff_rewrite
                        calls, entrance_receipt['handoff'] = handoff_rewrite(calls, plan, step,
                                                                             prepared_assets.get(ordinal))
                save(directory / 'entrance_rule.json', entrance_receipt)
                column_problems = column_errors(calls)
                # 11-09: a mandatory call the Editor never emitted leaves an empty layer on the
                # timeline. The rule already detects it, but the receipt error used to be ignored, so
                # the film shipped with an invisible element: the v11 scene-2 titles of comp_01
                # ("With Loved Ones") and comp_15 ("Feel the Beat") rendered blank, and comp_04 lost
                # the finale logo placement. Route it through the same one-shot repair as the column
                # check so the Editor re-predicts the step instead of the rule inventing a layout.
                if not column_problems and entrance_receipt.get('error'):
                    column_problems = [entrance_receipt['error']]
                if column_problems:
                    repair = directory / 'prediction_repair_request.json'
                    if repair.is_file():
                        raise ValueError(f'Keyframe columns still invalid after one repair: {column_problems[0]}')
                    save(repair, {'input_sha256': row_digest(row), 'previous_content': content,
                                  'error': column_problems[0], 'source': 'entrance-rule column check'})
                    raise ValueError(f'Keyframe columns invalid ({column_problems[0]}); repair request written')
            if clip_track_contract:
                from prproducer.clip_track_state import assert_exclusive_inserts
                assert_exclusive_inserts(calls, current)
            save(directory / "tool_calls.json", calls)
            phase('ToolCalls 执行', ordinal + 1)
            previous = set(env.state.clips_by_alias)
            compatibility_start = len(env.state.compatibility_events)
            executed, skipped = apply_creative_calls(env.state, calls, alias)
            if clip_track_contract:
                from prproducer.clip_track_state import assert_exclusive_sequence
                assert_exclusive_sequence(current)
            applied = len(executed)
            save(directory / "skipped_tool_calls.json", skipped)
            save(directory / 'tool_call_compatibility.json',
                 env.state.compatibility_events[compatibility_start:])
            for clip_alias in set(env.state.clips_by_alias) - previous:
                if caption:
                    env.state.clips_by_alias[clip_alias]["caption"] = caption
            if item["type"] == "generated" and tool_contract == 'v2':
                save(directory / 'adjustment_source_clock.json',
                     adjustment_source_clock(env.state, executed, set(env.state.clips_by_alias) - previous))
            prompt_state.apply_tool_calls(executed, gt_project_state=snapshot,
                default_sequence_alias=alias, default_project_item_alias=source.get("projectItemAlias"))
            path = env._write_state(directory, current["name"])
            phase('FFmpeg 渲染 state video', ordinal + 1)
            video, _ = env._render(path, directory, current["name"])
            observations[step["sequence_id"]] = video
            manifest["steps"].append({"step": ordinal + 1, "sequence": step["sequence_id"],
                                      "host": socket.gethostname(), "video": str(video), "applied": applied,
                                      "skipped_undefined_tools": len(skipped)})
            save(args.output_dir / "run_manifest.json", manifest)
        manifest.update(status="complete", final_video=str(observations[plan["final_sequence_id"]]))
        save(args.output_dir / "final_state.json", env.state.state)
        phase('完成')
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        save(args.output_dir / "run_manifest.json", manifest)
        raise
    save(args.output_dir / "run_manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--query")
    source.add_argument("--plan", type=Path)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=Path(CATALOG_DB))
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--two-stage", action=argparse.BooleanOptionalAction, default=True,
                        help="For query inputs, acquire/score sources before generating semantic plans")
    parser.add_argument("--retain-selected-assets", action="store_true",
                        help="Review only previously selected sources when iterating a verified composition; still recaption all sources")
    parser.add_argument("--visual-feedback", type=Path,
                        help="Observed previous-render issues to revise only the five-field intent plan")
    parser.add_argument("--resume", action="store_true", help="Replay saved completed calls and retry only unfinished steps")
    parser.add_argument("--prepared-assets", type=Path,
                        help="Reuse frozen prepared media/captions without repeating acquisition or preparation")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--fps", type=float, required=True)
    args = parser.parse_args()
    if min(args.width, args.height, args.fps) <= 0:
        parser.error("Render dimensions and fps must be positive")
    print(json.dumps(run(args), ensure_ascii=False))


if __name__ == "__main__":
    main()

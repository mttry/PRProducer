"""Caption-grounded acquisition and five-field planning for creative runs."""
from __future__ import annotations
from prp_config import alias_path
import copy
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def ask(system, payload, media=None, diagnostic_dir=None, json_retry=None, max_tokens=12000):
    sys.path.insert(0, str(ROOT / 'asset_library'))
    import plan as planner
    import requests
    if not os.environ.get('API_KEY') and os.environ.get('AUDIO_CAPTION_API_KEY_FILE'):
        from semantic_case_annotation.caption_assets_shared import load_api_key
        os.environ['API_KEY'] = load_api_key(Path(os.environ['AUDIO_CAPTION_API_KEY_FILE']))
    session = requests.Session()
    session.trust_env = False
    user_content = json.dumps(payload, ensure_ascii=False)
    if media:
        user_content = [{'type': 'text', 'text': user_content}] + media
    messages = [{'role': 'system', 'content': system},
                {'role': 'user', 'content': user_content}]
    if json_retry is not None:
        messages.extend([
            {'role': 'assistant', 'content': json_retry['response']},
            {'role': 'user', 'content': (
                'Your previous response is not valid JSON: '
                + json_retry['error'] + '. Return the complete corrected JSON only. '
                'Keep the original scoring criteria, candidate evidence and output schema. '
                'Correct JSON syntax; do not relax acceptance or invent evidence.')},
        ])
    model = (os.environ.get('CREATIVE_REVIEW_MODEL') or planner.DEFAULT_MODEL) if media else planner.DEFAULT_MODEL
    body = {'model': model, 'max_tokens': max_tokens, 'messages': messages}
    # Reasoning models (the gpt-6.x PTU deployments) reject any temperature but the
    # default; older chat models keep the deterministic setting.
    if not model.startswith('gpt-6'):
        body['temperature'] = 0
    import time
    for attempt in range(5):
        response = session.post(planner.BASE + '/chat/completions',
            headers={'Authorization': 'Bearer ' + planner._key()}, json=body, timeout=420)
        # Rate limits and transient gateway errors are retried here; validation and
        # format retries stay with the callers.
        if response.status_code not in (429, 500, 502, 503, 504) or attempt == 4:
            break
        delay = (10, 20, 40, 60)[attempt]
        if response.status_code == 429:
            delay = max(60, delay)
        retry_after = response.headers.get('Retry-After')
        if isinstance(retry_after, str):
            try:
                seconds = float(retry_after)
            except ValueError:
                from email.utils import parsedate_to_datetime
                try:
                    seconds = parsedate_to_datetime(retry_after).timestamp() - time.time()
                except (ValueError, TypeError, OverflowError):
                    seconds = 0
            import math
            if math.isfinite(seconds):
                delay = max(delay, seconds)
        print(f'Editor API HTTP {response.status_code}; retry {attempt + 1}/4 after {delay:g}s', flush=True)
        time.sleep(delay)
    if response.status_code == 413:
        size = len(json.dumps(body, ensure_ascii=False).encode())
        images = sum(1 for m in messages if isinstance(m['content'], list)
                     for part in m['content'] if part.get('type') == 'image_url')
        print(f'Request too large: {size / 1e6:.2f} MB body, {images} images', flush=True)
    if response.status_code >= 400 and diagnostic_dir is not None:
        import uuid
        directory = Path(diagnostic_dir)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ('review_http_error_' + uuid.uuid4().hex + '.json')).open('x') as handle:
            os.chmod(handle.name, 0o600)
            json.dump({'model': model, 'status': response.status_code,
                       'body': response.text[:8000]}, handle, ensure_ascii=False, indent=2)
    response.raise_for_status()
    body = response.json()
    choice = body['choices'][0]
    content = choice['message']['content'] or ''
    if not content.strip() and choice.get('finish_reason') == 'length' and max_tokens < 48000:
        # A reasoning model can spend the whole budget thinking and return no answer at all;
        # that is a budget problem, not a format error, so ask again with a larger budget.
        print(f'Review reply empty after {max_tokens} tokens of reasoning; retrying with {max_tokens * 2}',
              flush=True)
        return ask(system, payload, media=media, diagnostic_dir=diagnostic_dir,
                   json_retry=json_retry, max_tokens=max_tokens * 2)
    diagnostic_path = None
    diagnostic = {'model': model, 'max_tokens': max_tokens,
                  'finish_reason': choice.get('finish_reason'), 'usage': body.get('usage'),
                  'response': body}
    if json_retry is not None:
        diagnostic['json_retry'] = json_retry
    if diagnostic_dir is not None:
        import uuid
        directory = Path(diagnostic_dir)
        directory.mkdir(parents=True, exist_ok=True)
        diagnostic_path = directory / ('review_response_' + uuid.uuid4().hex + '.json')
    try:
        return json.loads(content[content.find('{'):content.rfind('}') + 1])
    except json.JSONDecodeError as exc:
        diagnostic['parse_error'] = {'message': exc.msg, 'position': exc.pos,
                                     'line': exc.lineno, 'column': exc.colno}
        raise
    finally:
        if diagnostic_path is not None:
            with diagnostic_path.open('x') as handle:
                os.chmod(diagnostic_path, 0o600)
                json.dump(diagnostic, handle, ensure_ascii=False, indent=2)


def select_assets(plan, assets_dir, db, do_generate=False, retain_selected=False, *, context=None):
    """Review catalog captions before committing; never accept rank alone."""
    sys.path.insert(0, str(ROOT / 'asset_library'))
    import retrieve
    import generate
    decisions = []
    for sequence in plan['sequences']:
        for item in sequence['assets']:
            fulfillment = item.get('_fulfillment') or {}
            if fulfillment.get('mode') != 'retrieve':
                continue
            for attempt in range(3):
                if item['type'] == 'audio' and not retain_selected:
                    from prproducer.creative_visual_selection import download_stock_videos
                    if attempt:
                        fulfillment['stock'] = retrieve.search_stock(
                            decision['retry_query'], media='audio', per_page=3)
                    online = download_stock_videos(fulfillment,
                        assets_dir / 'stock' / f'{sequence["sequence_id"]}_{item["asset_order"]}' / str(attempt),
                        media='audio')
                    # Unlike catalog entries, online music has no actual caption.
                    # Give the existing caption-based selector real audio evidence.
                    from prproducer.creative_audio_caption_gemini import caption_audio
                    captioned = []
                    for candidate in online:
                        cache_dir = Path(candidate['source_path']).parent / 'audio_caption'
                        try:
                            annotation = caption_audio(Path(candidate['source_path']), cache_dir=cache_dir)
                        except Exception as exc:
                            # Without real audio evidence the selector cannot judge it; skip it
                            # rather than failing a case the library candidates may still serve.
                            print(f"  ! online audio caption unavailable, skipped: {type(exc).__name__}", flush=True)
                            continue
                        candidate['caption'] = json.dumps(annotation['caption'], ensure_ascii=False)
                        candidate['_audio_caption_cache_dir'] = str(cache_dir)
                        captioned.append(candidate)
                    fulfillment['local'] = fulfillment.get('local', []) + captioned
                    from prproducer.creative_package_audio import package_audio_candidate, has_spoken_preview
                    resolved = []
                    seen_audio = set()
                    for candidate in fulfillment['local']:
                        try:
                            candidate = package_audio_candidate(candidate, assets_dir / 'package_audio_captions')
                        except Exception as exc:
                            print(f'  ! package audio annotation unavailable, preview skipped: {type(exc).__name__}', flush=True)
                            # A failed replacement must not make the original preview
                            # eligible again. Other candidates remain available.
                            continue
                        if has_spoken_preview(candidate):
                            print('  ! spoken Preview watermark in actual caption, skipped', flush=True)
                            continue
                        identity = candidate.get('sha256') or candidate.get('source_path')
                        if identity not in seen_audio:
                            resolved.append(candidate)
                            seen_audio.add(identity)
                    fulfillment['local'] = resolved
                candidates = [c for c in fulfillment.get('local', [])
                              if Path(str(alias_path(c.get('source_path', '')))).is_file()]
                if retain_selected:
                    selected = fulfillment.get('result') or {}
                    if not Path(str(alias_path(selected.get('source_path', '')))).is_file():
                        raise ValueError(f"Retained source is unavailable for asset {item['asset_order']}")
                    candidates = [selected]
                decision = ask(
                    'Select an asset based on its actual caption, not ranking or filename. Return JSON '
                    '{"candidate_index": integer or null, "reason": string, "retry_query": string, '
                    '"image_prompt": string or null}. Indices are zero-based. Reject wrong subjects, '
                    'wrong colors, unrelated objects, and mixed-object animations when a single subject '
                    'is required. Effects must be retrieved, never segmented or generated. '
                    'Verified alpha permits Normal blending. Opaque effects require an existing '
                    'actual-frame compositing_decision confirming overlay suitability and '
                    'a supported non-Normal blend mode; do not infer this from captions alone. '
                    'Do not suggest Editor keying as background removal. '
                    'For a non-effect image without a suitable match, return null and an '
                    'image_prompt depicting only the requested subject (including custom marks or '
                    'specific ornament arrangements). Foreground images must be isolated on a plain '
                    'background for subject segmentation; background plates must be full canvas. '
                    'Do not put greetings or extra text in images. For unmatched video/audio return '
                    'a revised search query; do not invent evidence.'
                    + (' For audio, all explicit user requirements remain mandatory. '
                       'Use context.original_query to distinguish them from discretionary planning. '
                       'Do not promote planner-invented instruments, exact instrument combinations, '
                       'or added ambience into user requirements. A suitable track may use different '
                       'instruments when its actual caption supports the user-required mood and theme. '
                       'Do not claim sounds or instruments absent from the actual caption. '
                       'Preserve explicitly requested instrumentation, vocals, mood and sound events; '
                       'reject spoken watermarks and other genuine incompatibilities. '
                       'Explain any tolerated discretionary difference in reason.'
                       if context and item['type'] == 'audio' else ''),
                    {'asset': {k: v for k, v in item.items() if not k.startswith('_')},
                     'candidates': candidates, **({'context': context} if context else {})})
                decisions.append({'sequence': sequence['sequence_id'], 'asset_order': item['asset_order'],
                                  'attempt': attempt + 1, 'decision': decision, 'candidates': candidates})
                (assets_dir.parent / 'asset_selection.json').write_text(
                    json.dumps(decisions, ensure_ascii=False, indent=2))
                print(f"Asset {item['asset_order']} review {attempt + 1}: {decision['reason']}", flush=True)
                index = decision.get('candidate_index')
                if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(candidates):
                    fulfillment['result'] = candidates[index]
                    break
                if retain_selected:
                    raise ValueError(f"Retained source failed caption review for asset {item['asset_order']}: {decision['reason']}")
                if item['type'] == 'image' and decision.get('image_prompt'):
                    if not do_generate:
                        raise ValueError('Caption review requires image generation; enable --generate')
                    prompt = decision['image_prompt']
                    result = generate.generate_image(prompt, model='gemini-2.5-flash-image-preview',
                        out_path=str(assets_dir / f"grounded_{sequence['sequence_id']}_{item['asset_order']}.png"))
                    item['prompt'], item['query'] = prompt, None
                    fulfillment = {'mode': 'generate', 'prompt': prompt, 'result': result,
                                   'rejected_retrieval': copy.deepcopy(fulfillment)}
                    item['_fulfillment'] = fulfillment
                    break
                if attempt == 2 or not decision.get('retry_query'):
                    raise ValueError(f"No caption-grounded asset for {item['asset_order']}: {decision}")
                fulfillment['local'] = retrieve.search_local(str(db), decision['retry_query'],
                    aclass='audio' if item['type'] == 'audio' else item.get('asset_class'),
                    media_type=item['type'], top_k=12)
            (assets_dir.parent / 'asset_selection.json').write_text(
                json.dumps(decisions, ensure_ascii=False, indent=2))
            print(f"Caption-grounded acquisition: {sequence['sequence_id']} asset {item['asset_order']}", flush=True)
            (assets_dir.parent / 'selected_creative_plan.json').write_text(
                json.dumps(plan, ensure_ascii=False, indent=2))
    return decisions


def align_plans(steps, prepared, output_dir, visual_feedback=None):
    """Rewrite only intent fields against live source evidence; retain topology."""
    fields = ('function', 'temporal_placement', 'spatial_layout', 'clip_relations', 'effect_behavior')
    items = [{'step': i, 'intent': step['semantic_plan'][0], 'type': step['source']['type'],
              'caption': prepared.get(i, {}).get('caption'),
              'source_metadata': prepared.get(i, {}).get('source_metadata'),
              'compositing_decision': step['source'].get('_fulfillment', {}).get('result', {}).get('compositing_decision'),
              'path': prepared.get(i, {}).get('path')} for i, step in enumerate(steps)]
    result = ask(
        'Align these editing intents to actual acquired asset captions. Return JSON {"steps": '
        '[{"step": integer, "plan": {"function": string, "temporal_placement": string, '
        '"spatial_layout": string, "clip_relations": string, "effect_behavior": string}}]}. '
        'Preserve each asset role and the requested composition; do not describe objects absent from '
        'the caption. Only use local, qualitative timing (early/middle/later/throughout); no seconds '
        'or numeric source intervals, no parent timeline. Describe positions and motion, covering '
        'relationships and any justified matte dependencies. Background removal belongs exclusively '
        'to AssetCollector preprocessing, NEVER to the Editor. Static image foregrounds are prepared '
        'as cutouts preserving their complete subject and aspect ratio; backgrounds/full-frame scenes '
        'keep their background and are prepared to the target aspect ratio before editing. Video '
        'foregrounds needing cleanup use AssetCollector framewise cutout before captioning. '
        'Effects must be retrieved, not segmented or generated. Verified alpha permits Normal '
        'compositing. For opaque effects, preserve the supplied actual-frame reviewer '
        'compositing_decision and its explicit blend_mode in effect_behavior. Never substitute '
        'Normal blending or invent alpha for an approved opaque overlay. If an opaque effect '
        'has no reviewer-approved compositing decision, or a foreground needs unperformed '
        'background removal, return an error. Never request Ultra Key, Color Key, chroma keying '
        'or segmentation in any of the five intent fields. '
        'Preserve prepared source alpha. Matte dependencies are only for intended compositional '
        'mask relationships, not asset background removal. '
        'Grain must not add a gray wash: use a restrained appropriate blend. Do not introduce track '
        'matte links without an actual mask role. Avoid speculative artistic plugins such as Metallic '
        'Look or ProcAmp; use the existing supported effect vocabulary below. Respect source aspect '
        'ratio: background must fill output canvas; small emblems stay modest and leave text readable. '
        'Measured source_metadata alpha takes precedence over any caption guessing a background from '
        'the invisible RGB channels of transparent pixels. A segmented RGBA source is a foreground '
        'cutout, not an opaque background plate. '
        'Every current source must match its original required subject; if it does not, return '
        '{"error": "describe mismatch"} instead of relabeling it.\n' +
        (ROOT / 'asset_library/prompts/editing_effect_vocabulary.md').read_text() +
        ('\nObserved previous-render feedback is supplied. Correct the specified visual problems '
         'through these same five intent fields, without changing sources, topology, or inventing '
         'tool calls. Make spatial extent and separation explicit enough to prevent the observed '
         'overlap. Prefer basic Motion sizing/positioning over stacking redundant Transform effects. '
         'If feedback supplies measured source dimensions, output dimensions, or a minimum native-source '
         'spatial scale, retain those concrete spatial facts in spatial_layout rather than replacing '
         'them with vague fill-frame wording. Spatial dimensions and scale percentages are allowed; '
         'they are not numerical temporal intervals. Do not prescribe tool calls. '
         'Retain qualitative local timing, not numerical time intervals.' if visual_feedback else ''),
        {'assets': items, 'previous_render_feedback': visual_feedback} if visual_feedback else items)
    if 'error' in result:
        raise ValueError('Actual caption rejects acquired assets: ' + result['error'])
    updates = result.get('steps', [])
    if sorted(x['step'] for x in updates) != list(range(len(steps))):
        raise ValueError('Caption alignment omitted or duplicated a step')
    for update in updates:
        plan = update['plan']
        if set(plan) != set(fields) or not all(isinstance(plan[k], str) for k in fields):
            raise ValueError('Caption alignment must preserve five string fields')
        step = steps[update['step']]
        decision = step['source'].get('_fulfillment', {}).get('result', {}).get('compositing_decision')
        if decision:
            # Preserve the selected reviewer's requirement through caption alignment.
            plan['effect_behavior'] = (
                f"Use {decision['blend_mode']} blending for the selected effect. "
                + decision['compositing_reason'] + ' ' + plan['effect_behavior'])
        step['source'].update(plan)
        step['semantic_plan'] = [plan]
    (output_dir / 'caption_grounded_plans.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))

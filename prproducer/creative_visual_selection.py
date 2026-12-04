"""Actual-frame candidate review for the creative AssetCollector, not Editor inputs."""
from __future__ import annotations

import base64
import copy
import io
import json
import os
import shutil
import time
import math
from pathlib import Path
import subprocess

from PIL import Image

from prproducer.creative_asset_grounding import ask, select_assets

from asset_library.plan import DEFAULT_MODEL
MODEL = os.environ.get('CREATIVE_REVIEW_MODEL') or DEFAULT_MODEL
IMAGE_MODEL = 'gemini-2.5-flash-image-preview'
MAX_GENERATION_ROUNDS = 3
EFFECT_RETRIEVAL_ROUNDS = 2  # extra next-ranked library batches after a rejected effect batch
FIELDS = ('function', 'temporal_placement', 'spatial_layout', 'clip_relations', 'effect_behavior')
REVIEW_PROMPT = '''You are the visual asset reviewer for a video editing project. Look at the
actual candidate image or timestamped video frames, not just its filename or caption.
The supplied context explains the user's original request, the complete composition,
this asset's intended role, retrieval query/generation prompt, and five-field edit intent.
composition_role is the explicit composition classification: background (full-frame
scene plate), foreground (specific subject/logo/tree), effect (decorative overlay or
matte), or text (separate editable text). Do not confuse this with image/video media
type or the semantic/effect/mask retrieval-library asset_class. Evaluate candidates
against their assigned composition_role; do not reinterpret a foreground as a
background merely because the candidate has an opaque background.
Rate EACH candidate's aesthetic_quality and query_alignment from 0 to 10. overall_score
is the equal-weight average of these two scores. Explain visible evidence, defects,
and suitability for compositing. Decide acceptable yourself; there is NO fixed score threshold.
Reject wrong subjects/colors, unrelated objects, baked-in greetings or extra text,
watermarks, and technical incompatibility. Logos may contain the requested letter/mark
but greeting text must be a separate text layer. Respect the actual duration and aspect
ratio metadata: a short video cannot cover a longer intended span unless a loop was
explicitly planned. Do not assume looping or invent missing frames. Video frames are
sparse samples, not proof that subtle grain is static. Effect assets must be retrieved.
Verified meaningful source alpha allows Normal compositing; an RGBA label alone is
not sufficient evidence. Without usable alpha, accept ONLY if you confirm from visible
evidence and composition context that it is suitable as an overlay and explicitly
specify screen, multiply or overlay blending with a compositing_reason. For example,
black-backed bright particles can use screen; do not accept arbitrary opaque scenes.
For EVERY effect candidate return overlay_suitable (boolean), blend_mode (normal for
verified alpha; a supported non-Normal mode for an accepted opaque overlay; null if
unsuitable), and compositing_reason (visible-evidence explanation). A mask may use EITHER
signal: verified alpha, or the luminance of high-contrast black-and-white footage with no
alpha. Accept a black-and-white mask candidate for its luminance when you can see the
bright areas forming the reveal shape; a coloured or mid-grey candidate is not a luma
matte. Never propose Editor keying, segmentation or effect generation.
Select the HIGHEST overall_score among acceptable candidates. If none are acceptable,
set selected_index to null.
When a candidate does not fit details invented by the planner, you may adapt THIS asset's
five-field semantic plan to the actual available candidate, but only without violating
the user's original_query. Distinguish explicit user requirements from discretionary
planner choices. Preserve user-required subjects, logo identity, exact text, theme,
colors, and any explicit timing or placement constraints. Do not silently replace a
required wood interior with gray concrete or a required network with unrelated imagery.
For example, if the user only requests red Christmas ornaments and the planner proposes
left-and-right framing, a suitable right-edge ornament source may instead use right-edge
framing; do not claim that the source contains both sides. Prefer unchanged plans when
the candidate already fits. Revisions may change ONLY function, temporal_placement,
spatial_layout, clip_relations and effect_behavior for this candidate. Do not change
asset type, composition_role, asset_class, asset count, other assets, sequence structure,
or the user query. Use local qualitative timing, not numeric seconds or parent times.
Describe actual visible source content and feasible editing; never assign background
removal to the Editor or bypass alpha/blend/mask requirements.
For each candidate, return plan_adjustment=null if no revision is needed or it cannot
be made query-compatible. Otherwise return plan_adjustment={"reason": string,
"query_compatibility_reason": string, "semantic_plan": {"function": string,
"temporal_placement": string, "spatial_layout": string, "clip_relations": string,
"effect_behavior": string}}. Explain which discretionary planner choice changes and
why ALL explicit user requirements remain satisfied. Score query_alignment against the
original user request and the feasible revised intent, never a weakened user request.
Mark acceptable=true only if the candidate satisfies the user request and all technical
requirements under the unchanged or explicitly revised plan. Only the selected
candidate's revision will be applied before Editor input construction.
When reviewing non-effect, non-mask IMAGE candidates and none
is acceptable, improved_generation_prompt is MANDATORY: return a non-empty string,
never null, an empty string, or an omitted field. Do not stop at rejection or merely
describe why the image is unsuitable. Write a complete, directly usable replacement
image-generation prompt addressing the specific visible defects while preserving the
original required subject, composition role and user request. Keep greetings and other
editable text out of the generated image; only a specifically requested logo letter/mark
may be included. For foregrounds, request the complete subject on a plain background
for AssetCollector cutout, not fake checkerboard transparency. For backgrounds, request
a full-canvas plate appropriate to the target composition. Returning this prompt does
NOT make the rejected candidate acceptable; the replacement will be generated and reviewed.
In improved_generation_prompt, omit watermark-related wording entirely. Do not output
"no watermark", "no watermarks", "without watermark", "watermark-free",
"remove watermark", "去水印", "无水印", or equivalent wording. Negative instructions
about watermarks can be misinterpreted as requests to remove an existing watermark.
Describe the desired original artwork, subject and composition instead. This restriction
applies to image-generation prompts, not to assessing visible defects in candidates.
This requirement does not apply to video candidates, effect overlays or masks: preserve
their existing retrieval-only rules and do not propose generation for them.
For foregrounds, score the SUBJECT ITSELF: its identity, color, completeness,
visual quality and fit to the requested composition. Do NOT reject a foreground
solely for an opaque/colored/dirty background, absent native alpha, or a baked-in
checkerboard. Such backgrounds are handled by AssetCollector cutout preprocessing:
set needs_cutout=true and explain what background must be removed. A checkerboard
is not real transparency, but is also not grounds for rejection by itself.
Opaque panels, split-color backdrops and white rectangles that are BEHIND the
foreground subject are backgrounds too, not prohibited subject objects. Do not
mark acceptable=false because you speculate that fine stems/edges or such a
background will be difficult to segment. Cutout quality is assessed AFTER the
cutout operation, not guessed here. Do not penalize subject aesthetic_quality or
query_alignment solely because its removable background is visually distracting.
If the visible subject matches the request and has no subject-specific defect,
mark it acceptable=true with needs_cutout=true, regardless of these backdrops.
Reject defects of the subject itself (wrong subject, missing required parts,
unrelated objects inseparable from the subject, prohibited text or watermarks),
not the absence of ready-to-composite transparency. This exception applies ONLY
to foregrounds, not background plates, effect overlays or masks.
An isolated static image foreground can be prepared by background removal,
preserving the complete subject and aspect ratio.
Existing meaningful alpha is reused without further segmentation. Background/full-frame
scene assets are not segmented and are prepared to fill the target aspect ratio by
proportional scaling and center cropping before editing. Video foregrounds can be
segmented by AssetCollector's general-object framewise cutout pipeline, preserving
dimensions, frame rate and duration. Fine particles and glow require visual verification.
Never assign background removal to the Editor or prescribe Ultra Key,
Color Key or chroma keying in the editing intent. A background plate should fill the
canvas. Do not add text except a specifically requested logo mark.
For EVERY foreground candidate output needs_cutout (boolean) and cutout_reason
(visible-evidence explanation). Set true when an unwanted background must be
removed to layer this subject; false when usable alpha already exists or no
background removal is needed. This requests AssetCollector preprocessing, NOT
an Editor effect. A removable background does not by itself make a foreground video
unacceptable; judge subject suitability and explain the required cutout.
Non-foreground candidates use false.
For videos do NOT propose image replacement or video generation: failure stops the run.
Return ONLY JSON: {"candidates": [{"candidate_index": 0, "aesthetic_quality": number,
"query_alignment": number, "overall_score": number, "acceptable": boolean,
"reason": string, "needs_cutout": boolean, "cutout_reason": string,
"overlay_suitable": boolean, "blend_mode": string or null, "compositing_reason": string,
"plan_adjustment": null or {"reason": string, "query_compatibility_reason": string,
"semantic_plan": {"function": string, "temporal_placement": string, "spatial_layout": string,
"clip_relations": string, "effect_behavior": string}}}], "selected_index": integer or null, "reason": string,
"improved_generation_prompt": string or null}. Score every candidate exactly once.
Before responding, check: if no non-effect, non-mask image candidate is acceptable,
selected_index must be null AND improved_generation_prompt must be a complete non-empty
replacement generation prompt. A rejection-only response is incomplete.'''


def resolve(candidate):
    value = candidate.get('source_path') or candidate.get('path')
    if not value:
        return None
    from prproducer.creative_local_cache import cached_source
    path = cached_source(value)
    return path if path.is_file() else None


STOCK_CACHE = Path(os.environ.get('FILMEDITING_STOCK_CACHE',
                                  Path(__file__).resolve().parents[1] / 'asset_library' / 'stock_cache'))


def _stock_cache_path(candidate, extension):
    """One cached file per provider item and rendition; queries across cases share stock hits."""
    if not candidate.get('source') or candidate.get('id') is None:
        return None
    width = candidate.get('width') or 'x'
    return STOCK_CACHE / str(candidate['source']) / f"{candidate['id']}_{width}{extension}"


def _place(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def download_stock_videos(fulfillment, directory, media='video'):
    """Materialize online candidates for the same actual-frame review as local videos.

    Downloads go through a shared byte cache keyed by provider, id and rendition width, so the
    same stock clip is fetched once across all cases."""
    import tempfile
    from prproducer.stock_fetch import fetch_to_path
    directory.mkdir(parents=True, exist_ok=True)
    candidates = []
    errors = []
    for index, candidate in enumerate(fulfillment.get('stock') or []):
        if not candidate.get('url'):
            continue
        extension = {'audio': '.mp3', 'image': '.jpg'}.get(media, '.mp4')
        target = directory / f'candidate_{index:02d}{extension}'
        cached = _stock_cache_path(candidate, extension)
        try:
            fallback = os.environ.get('FILMEDITING_STOCK_CACHE_FALLBACK')
            if not target.is_file() and cached is not None and not cached.exists() and fallback:
                legacy = Path(fallback) / cached.relative_to(STOCK_CACHE)
                if legacy.is_file():
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=cached.parent, prefix='reuse-') as temporary:
                        staged = Path(temporary) / cached.name
                        shutil.copyfile(legacy, staged)
                        staged.replace(cached)
            if not target.is_file() and cached is not None and cached.is_file():
                _place(cached, target)
            if not target.is_file():
                with tempfile.TemporaryDirectory(dir=directory, prefix='download-') as temporary:
                    partial = Path(temporary) / ('media' + extension)
                    fetch_to_path(candidate['url'], partial)
                    if target.exists():
                        raise FileExistsError('Candidate target already exists')
                    if cached is not None and not cached.exists():
                        cached.parent.mkdir(parents=True, exist_ok=True)
                        staged = cached.with_name(cached.name + f'.{os.getpid()}.partial')
                        shutil.copyfile(partial, staged)
                        staged.replace(cached)
                    partial.rename(target)
            candidates.append({**candidate, 'path': str(target), 'source_path': str(target),
                               'name': candidate.get('name') or f"{candidate['source']} {media} {candidate['id']}",
                               'media_type': media})
        except OSError as exc:
            # Preserve provider provenance without logging credential-bearing URLs.
            errors.append({'source': candidate.get('source'), 'id': candidate.get('id'),
                           'error': type(exc).__name__,
                           'bridge_unavailable': 'Mac stock worker unavailable:' in str(exc)})
    fulfillment['stock_download_errors'] = errors
    fulfillment['downloaded_stock'] = candidates
    return candidates


def image_url(path, side=768, quality=88):
    with Image.open(path) as original:
        image = original.convert('RGBA')
        background = Image.new('RGBA', image.size, 'white')
        background.alpha_composite(image)
        image = background.convert('RGB')
        image.thumbnail((side, side))
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=quality)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()


# The PTU gateway returns 413 for more than 50 images in one request, and for large
# bodies. Frames are first thinned evenly per candidate to fit the image cap, then
# shrunk to fit the byte budget, so every candidate keeps its time coverage.
MAX_REQUEST_IMAGES = 50
MEDIA_BUDGET_BYTES = 850_000


def even_subset(frames, count):
    if len(frames) <= count:
        return frames
    step = len(frames) / count
    return [frames[int(i * step + step / 2)] for i in range(count)]
FRAME_ENCODINGS = ((768, 88), (512, 80), (384, 72), (288, 65))


def frame_urls(paths):
    for side, quality in FRAME_ENCODINGS:
        urls = [image_url(path, side, quality) for path in paths]
        if sum(len(url) for url in urls) <= MEDIA_BUDGET_BYTES:
            break
    return urls


def visual_evidence(candidate, kind, directory):
    path = resolve(candidate)
    if not path:
        raise ValueError('Candidate has no available local media: ' + str(candidate.get('name')))
    directory.mkdir(parents=True, exist_ok=True)
    if kind == 'image':
        with Image.open(path) as image:
            metadata = {'width': image.width, 'height': image.height, 'mode': image.mode}
        from asset_library.alpha_validation import inspect_alpha
        metadata['alpha_validation'] = inspect_alpha(path, kind)
        return {'path': str(path), 'metadata': metadata, 'frames': [{'path': str(path), 'timestamp': None}]}
    metadata = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_entries',
        'format=duration:stream=codec_type,width,height,r_frame_rate,duration', '-of', 'json', str(path)]))
    duration = float(metadata['format']['duration'])
    # At most 2 fps and 8 frames, distributed over the actual source duration.
    count = max(1, min(8, math.floor(duration * 2)))
    frames = []
    for i in range(count):
        timestamp = duration * (i + 0.5) / count
        frame = directory / f'frame_{i:02d}.jpg'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', str(timestamp), '-i', str(path),
                        '-frames:v', '1', '-vf', 'scale=768:-2', '-threads', '1', str(frame)],
                       check=True, capture_output=True, timeout=90)
        frames.append({'path': str(frame), 'timestamp': timestamp})
    return {'path': str(path), 'metadata': metadata, 'duration_seconds': duration, 'frames': frames}


# Validation messages that mean "the reply is malformed", so the reviewer is asked again.
# Anything else — an out-of-range score, a selection inconsistent with the scores — is a
# hard failure and is never re-asked or repaired.
REASKABLE = ('requires acceptability', 'requires a selected_index')


def validate_review(value, count, item=None, evidence=None):
    scores = value.get('candidates', [])
    if sorted(s.get('candidate_index') for s in scores) != list(range(count)):
        raise ValueError('Visual review must score each candidate once')
    for score in scores:
        for field in ('aesthetic_quality', 'query_alignment'):
            v = score.get(field)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 10:
                raise ValueError('Invalid visual score: ' + field)
        if not isinstance(score.get('acceptable'), bool) or not isinstance(score.get('reason'), str):
            raise ValueError('Visual review requires acceptability and visible-evidence reason')
        adjustment = score.get('plan_adjustment')
        if adjustment is not None:
            if (not isinstance(adjustment, dict)
                    or set(adjustment) != {'reason', 'query_compatibility_reason', 'semantic_plan'}
                    or not all(isinstance(adjustment.get(k), str) and adjustment[k].strip()
                               for k in ('reason', 'query_compatibility_reason'))):
                raise ValueError('Plan adjustment requires revision and query-compatibility reasons')
            revised = adjustment['semantic_plan']
            if (not isinstance(revised, dict) or set(revised) != set(FIELDS)
                    or not all(isinstance(revised[k], str) and revised[k].strip() for k in FIELDS)):
                raise ValueError('Plan adjustment must contain exactly five non-empty string fields')
        score['overall_score'] = (score['aesthetic_quality'] + score['query_alignment']) / 2
        if item and item.get('composition_role') == 'foreground':
            if (not isinstance(score.get('needs_cutout'), bool)
                    or not isinstance(score.get('cutout_reason'), str)
                    or not score['cutout_reason'].strip()):
                raise ValueError('Foreground review requires needs_cutout and cutout_reason')
        if item and (item.get('composition_role') == 'effect' or item.get('asset_class') in ('effect', 'mask')):
            from asset_library.alpha_validation import validate_effect_compositing
            try:
                score['compositing'] = validate_effect_compositing(
                    evidence[score['candidate_index']]['metadata']['alpha_validation'], score,
                    mask=item.get('asset_class') == 'mask')
                if item.get('_handoff') and not (score['compositing'].get('matte_persists_after_end')
                                                 or score['compositing'].get('matte_normalizable')):
                    # The incoming scene must stay visible once the hand-off matte ends.
                    raise ValueError('Hand-off matte does not finish fully revealing its scene: '
                                     + str(score['compositing'].get('matte_summary')))
            except ValueError as exc:
                score['acceptable'] = False
                score['technical_rejection'] = str(exc)
    if item and (item.get('composition_role') == 'effect' or item.get('asset_class') in ('effect', 'mask')
                 or (item.get('composition_role') == 'foreground' and item['type'] == 'video')):
        eligible = [s for s in scores if s['acceptable']]
        value['selected_index'] = max(eligible, key=lambda s: s['overall_score'])['candidate_index'] if eligible else None
    accepted = [s for s in scores if s['acceptable']]
    if 'selected_index' not in value:
        # Absent is not a decision: the schema requires the key, and an explicit null below
        # still means "nothing acceptable". Asked again, like any other missing field.
        raise ValueError('Visual review requires a selected_index (an integer or null)')
    selected = value.get('selected_index')
    if not accepted:
        if selected is not None:
            raise ValueError('Review selected an unacceptable candidate')
    elif selected not in [s['candidate_index'] for s in accepted if s['overall_score'] == max(x['overall_score'] for x in accepted)]:
        raise ValueError('Review did not select the highest-scoring acceptable candidate')
    return value


def acquisition_review_prompt():
    """Same scoring/preparation policy, without an edit plan to assess or revise."""
    prompt = REVIEW_PROMPT.replace(
        "The supplied context explains the user's original request, the complete composition,\n"
        "this asset's intended role, retrieval query/generation prompt, and five-field edit intent.",
        "The supplied context contains the original user request and the acquisition inventory.\n"
        "Assess this asset's role and retrieval query/generation prompt, not a predetermined layout.\n"
        "There is no semantic plan yet. Do not invent placement/timing requirements or revise a plan.")
    start = prompt.index('When a candidate does not fit details invented by the planner,')
    end = prompt.index('When reviewing non-effect, non-mask IMAGE candidates')
    acquisition_policy = '''At acquisition time, all explicit user requirements remain mandatory: required
subjects and actions, setting, logo identity, exact text, theme, and explicitly requested
colors must be present. Do not promote planner-invented details into user requirements.
The inventory's search query, generation prompt and film-style description include
discretionary design preferences. A suitable candidate may differ in such preferences
without violating the original user query: for example neutral sparse particles rather
than a planner-invented two-color particle palette, or a simple water-drop emblem with
a minor line detail rather than a planner-invented perfectly empty single contour.
Keep the assigned composition role and core subject. Prefer candidates coherent with
the film's look and explain every tolerated discretionary difference in the reason.
Never excuse a missing user-required subject/action/setting, change the user's query,
invent invisible content, assume looping or recoloring, or weaken alpha/blending,
mask, watermark, readability or other technical requirements. Judge the actual source
and its feasible composition. No semantic plan exists yet: return plan_adjustment=null
and do not invent or rewrite one. Score against the user's query and the assigned role.
'''
    prompt = prompt[:start] + acquisition_policy + prompt[end:]
    start = prompt.index('"plan_adjustment": null or {')
    end = prompt.index('"improved_generation_prompt": string or null}', start)
    prompt = prompt[:start] + ('"plan_adjustment": null}], "selected_index": integer or null, '
        '"reason": string,\n') + prompt[end:]
    return prompt


class ProviderBlockedCandidates(ValueError):
    """No supplied candidate could be assessed by the provider."""


class StockDownloadUnavailable(OSError):
    """Unreviewed stock must wait for transport, not consume query rewrites."""


def _content_blocked(error):
    response = getattr(error, 'response', None)
    if response is None or response.status_code != 400:
        return False
    try:
        return response.json().get('error', {}).get('code') == 'content_blocked'
    except (ValueError, AttributeError):
        return False


def review_candidates(item, candidates, context, directory, *, acquisition_only=False):
    """Keep provider-blocked media out; independently assess remaining candidates."""
    import requests
    try:
        return _review_candidates_once(item, candidates, context, directory,
                                       acquisition_only=acquisition_only)
    except requests.HTTPError as error:
        if not _content_blocked(error):
            raise
        if len(candidates) == 1:
            raise ProviderBlockedCandidates('The provider blocked the sole visual candidate') from error
    survivors, scores, evidence, decisions, blocked = [], [], [], [], []
    for original_index, candidate in enumerate(list(candidates)):
        single = [candidate]
        subdir = directory / 'provider_isolation' / f'candidate_{original_index:02d}'
        try:
            decision, actual = _review_candidates_once(item, single, context, subdir,
                                                       acquisition_only=acquisition_only)
        except requests.HTTPError as error:
            if not _content_blocked(error):
                raise
            blocked.append(original_index)
            print(f'Provider blocked candidate {original_index}; exclude this media', flush=True)
            continue
        score = copy.deepcopy(decision['candidates'][0])
        score['candidate_index'] = len(survivors)
        scores.append(score)
        survivors.extend(single)
        evidence.extend(actual)
        decisions.append(decision)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'provider_isolation.json').write_text(json.dumps({
        'blocked_original_indices': blocked, 'reviewed_count': len(survivors)}, indent=2))
    if not survivors:
        raise ProviderBlockedCandidates('The provider blocked every visual candidate')
    candidates[:] = survivors
    acceptable = [score for score in scores if score['acceptable']]
    best = max(acceptable or scores, key=lambda score: score['overall_score'])
    index = best['candidate_index']
    result = {'candidates': scores, 'selected_index': index if acceptable else None,
              'reason': best['reason'],
              'improved_generation_prompt': decisions[index].get('improved_generation_prompt')}
    return validate_review(result, len(candidates), item, evidence), evidence


def _review_candidates_once(item, candidates, context, directory, *, acquisition_only=False):
    evidence, kept = [], []
    for i, candidate in enumerate(candidates):
        try:
            evidence.append(visual_evidence(candidate, item['type'], directory / f'candidate_{i:02d}'))
            kept.append(candidate)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError) as exc:
            # A corrupt or truncated download must not end the case; the remaining
            # candidates are still reviewed.
            print(f'  ! candidate {i} unreadable, dropped: {type(exc).__name__}', flush=True)
    if not kept:
        raise ValueError('No readable candidate media for asset ' + str(item.get('asset_order')))
    # In place: callers index this same list with the returned selected_index.
    candidates[:] = kept
    if item.get('composition_role') == 'effect' or item.get('asset_class') in ('effect', 'mask'):
        from asset_library.alpha_validation import inspect_alpha
        is_mask = item.get('asset_class') == 'mask'
        for candidate, actual in zip(candidates, evidence):
            # visual_evidence measures images as plain overlays; a mask also needs its
            # luminance fallback and measured motion, so always re-measure masks.
            if is_mask or 'alpha_validation' not in actual['metadata']:
                actual['metadata']['alpha_validation'] = inspect_alpha(
                    actual['path'], item['type'], mask=is_mask)
    payload = {'context': context, 'asset': {k: v for k, v in item.items() if not k.startswith('_')},
               'candidates': [{**c, 'candidate_index': i, 'actual_media': evidence[i]}
                              for i, c in enumerate(candidates)]}
    media = []
    per_candidate = max(1, MAX_REQUEST_IMAGES // max(1, len(evidence)))
    shown = [even_subset(candidate['frames'], per_candidate) for candidate in evidence]
    urls = iter(frame_urls([frame['path'] for frames in shown for frame in frames]))
    for i, frames in enumerate(shown):
        media.append({'type': 'text', 'text': f'Candidate {i}: actual {item["type"]} evidence'})
        for frame in frames:
            if frame['timestamp'] is not None:
                media.append({'type': 'text', 'text': f'Source timestamp {frame["timestamp"]:.3f}s'})
            media.append({'type': 'image_url', 'image_url': {'url': next(urls)}})
    import requests
    import time
    json_retry = None
    for format_attempt in range(3):
        try:
            # 5 attempts with backoff: 10-28 the gateway returned bursts of 502s for a few minutes.
            for attempt in range(5):
                try:
                    options = {'media': media, 'diagnostic_dir': directory}
                    if json_retry is not None:
                        options['json_retry'] = json_retry
                    value = ask(acquisition_review_prompt() if acquisition_only else REVIEW_PROMPT,
                                payload, **options)
                    break
                except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
                    status = getattr(getattr(exc, 'response', None), 'status_code', None)
                    if attempt == 4 or (status is not None and status not in (429, 500, 502, 503, 504)):
                        raise
                    print(f'Visual review gateway retry {attempt + 1}/4 (HTTP {status})', flush=True)
                    time.sleep((30, 60, 120, 180)[attempt])
        except json.JSONDecodeError as exc:
            if format_attempt == 2:
                raise
            json_retry = {'response': exc.doc,
                          'error': f'{exc.msg} at line {exc.lineno}, column {exc.colno}',
                          'attempt': format_attempt + 2}
            print(f'Visual review JSON retry {format_attempt + 1}/2: '
                  f'{json_retry["error"]}', flush=True)
            continue
        if acquisition_only and any(s.get('plan_adjustment') is not None for s in value.get('candidates', [])):
            raise ValueError('Acquisition-only review cannot revise a semantic plan')
        try:
            decision = validate_review(value, len(candidates), item, evidence)
            break
        except ValueError as exc:
            # A reply that omits a required field is asked again, like a malformed one.
            # Out-of-range or inconsistent values stay a hard failure: they are never
            # re-asked or fixed.
            if format_attempt == 2 or not any(m in str(exc) for m in REASKABLE):
                raise
            json_retry = {'response': json.dumps(value, ensure_ascii=False)[:4000], 'error': str(exc),
                          'attempt': format_attempt + 2}
            print(f'Visual review schema retry {format_attempt + 1}/2: {exc}', flush=True)
    if context.get('mask_timing_policy') and item.get('asset_class') == 'mask' and item.get('_handoff'):
        from prproducer.creative_mask_timing import apply_review_policy
        apply_review_policy(decision, evidence)
    return decision, evidence


def _generation_output_path(assets_dir, sequence_id, asset_order, round_number):
    path = assets_dir / f'visual_{sequence_id}_{asset_order}_gen{round_number}.png'
    if path.exists():
        import uuid
        path = path.with_name(path.stem + '_retry_' + uuid.uuid4().hex[:12] + path.suffix)
    return str(path)


def select_visual_assets(plan, assets_dir, db, do_generate=False, context=None, *, acquisition_only=False,
                         resume=False):
    """Review both retrieved and generated visuals; preserve complete decision history."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'asset_library'))
    import generate
    history_file = assets_dir.parent / 'asset_selection.json'
    history = json.loads(history_file.read_text()) if resume and history_file.exists() else []
    context = {'task': 'Create an editable layered video, then render it with the RL Editor and FFmpeg',
               **(context or {}), 'composition': [
                   {'sequence_id': s['sequence_id'], 'sequence_name': s.get('sequence_name'),
                    'assets': [{k: v for k, v in a.items() if not k.startswith('_')} for a in s['assets']]}
                   for s in plan['sequences']]}
    if acquisition_only:
        def reject_semantic_fields(value):
            if isinstance(value, dict):
                if set(value).intersection(FIELDS):
                    raise ValueError('Acquisition scoring context must not contain semantic-plan fields')
                for child in value.values():
                    reject_semantic_fields(child)
            elif isinstance(value, list):
                for child in value:
                    reject_semantic_fields(child)
        reject_semantic_fields(context)
    def save():
        (assets_dir.parent / 'asset_selection.json').write_text(json.dumps(history, ensure_ascii=False, indent=2))
        (assets_dir.parent / 'selected_creative_plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    for sequence in plan['sequences']:
        for item in sequence['assets']:
            if item['type'] not in ('image', 'video'):
                continue
            fulfillment = item.get('_fulfillment') or {}
            if resume and fulfillment.get('result') and not context.get('mask_timing_policy'):
                # Only reuse an actual completed selection, not an unreviewed generated candidate.
                entry = next((e for e in reversed(history)
                              if e.get('sequence') == sequence['sequence_id']
                              and e.get('asset_order') == item['asset_order']
                              and e.get('decision', {}).get('selected_index') is not None), None)
                if entry:
                    index = entry['decision']['selected_index']
                    chosen = entry['candidates'][index]
                    selected = fulfillment['result']
                    if ((chosen.get('source_path') or chosen.get('path')) ==
                            (selected.get('source_path') or selected.get('path'))):
                        print(f'Reuse reviewed visual: asset {item["asset_order"]}', flush=True)
                        continue
            if fulfillment.get('mode') not in ('retrieve', 'generate'):
                continue
            if (fulfillment['mode'] == 'generate' and
                    (item.get('composition_role') == 'effect' or item.get('asset_class') in ('effect', 'mask'))):
                raise ValueError('Effect generation is forbidden; retrieve a source for alpha or reviewed overlay compositing')
            candidates, seen = [], set()
            available = fulfillment.get('local', []) if fulfillment['mode'] == 'retrieve' else []
            # Stock photography is the main source for photo scenes: the local library
            # is mostly motion-template material, so image stock must be reviewed too.
            if (fulfillment['mode'] == 'retrieve' and item['type'] in ('video', 'image')
                    and item.get('composition_role') != 'effect'
                    and item.get('asset_class') not in ('effect', 'mask')):
                available = available + download_stock_videos(fulfillment,
                    assets_dir / 'stock' / f'{sequence["sequence_id"]}_{item["asset_order"]}',
                    media=item['type'])
            if fulfillment.get('result'):
                available = available + [fulfillment['result']]
            for candidate in available:
                path = resolve(candidate)
                if path and str(path.resolve()) not in seen:
                    seen.add(str(path.resolve())); candidates.append(candidate)
            pending_stock = item['type'] == 'video' and any(
                error.get('bridge_unavailable') for error in fulfillment.get('stock_download_errors', []))
            if pending_stock and not candidates:
                save()
                raise StockDownloadUnavailable(
                    f'Mac bridge unavailable; asset {item["asset_order"]} has pending stock downloads; '
                    'retrieval budget preserved')
            generation_round = 0
            if context.get('mask_timing_policy') and item.get('asset_class') == 'mask':
                from prproducer.creative_mask_timing import CANDIDATE_LIMIT
                candidates = candidates[:CANDIDATE_LIMIT]
            retrieval_round = 0
            prompt = item.get('prompt')
            generation_options = {}
            if item.get('composition_role') == 'background':
                output = context.get('output', {})
                width, height = output.get('width'), output.get('height')
                if all(isinstance(v, int) and not isinstance(v, bool) and v > 0
                       for v in (width, height)):
                    divisor = math.gcd(width, height)
                    generation_options['aspect_ratio'] = f'{width // divisor}:{height // divisor}'
            if not candidates and fulfillment['mode'] == 'generate':
                if item['type'] == 'video':
                    raise ValueError('Video generation is disabled; use retrieved video candidates')
                if not do_generate:
                    raise ValueError('Image collection requires --generate')
                generation_round = 1
                result = generate.generate_image(prompt, model=IMAGE_MODEL,
                    out_path=_generation_output_path(assets_dir, sequence['sequence_id'], item['asset_order'], 1),
                    **generation_options)
                candidates = [result]
            elif fulfillment['mode'] == 'generate':
                generation_round = 1
            while True:
                phase = 'generation' if generation_round else 'retrieval'
                directory = (assets_dir / 'reviews' / f'{sequence["sequence_id"]}_{item["asset_order"]}'
                             / f'{phase}_{generation_round or retrieval_round}')
                if generation_round and len(candidates) == 1:
                    source_name = Path(candidates[0].get('path') or candidates[0].get('source_path') or '').stem
                    if '_retry_' in source_name:
                        directory = directory.with_name(directory.name + '_retry_' + source_name.rsplit('_retry_', 1)[1])
                directory.mkdir(parents=True, exist_ok=True)
                if item.get('composition_role') == 'background':
                    from asset_library.background_crop import prepare_background
                    output = context.get('output', {})
                    candidates = [prepare_background(candidate, item['type'],
                        output.get('width'), output.get('height'), directory / f'prepared_{i:02d}')
                        for i, candidate in enumerate(candidates)]
                print(f'Visual review start: asset {item["asset_order"]}, {phase} round {generation_round or retrieval_round}, {len(candidates)} candidates', flush=True)
                options = {'acquisition_only': True} if acquisition_only else {}
                try:
                    decision, evidence = review_candidates(item, candidates, context, directory, **options)
                except ValueError as error:
                    blocked = isinstance(error, ProviderBlockedCandidates)
                    if not blocked and not str(error).startswith('No readable candidate media for asset '):
                        raise
                    if not blocked and pending_stock:
                        save()
                        raise StockDownloadUnavailable(
                            f'Mac bridge unavailable; asset {item["asset_order"]} has pending stock downloads; '
                            'retrieval budget preserved') from error
                    # This is a request rejection, not a low-quality assessment.
                    # Exclude the supplied media and use the existing retrieval or
                    # generation retry path; never select an unassessed candidate.
                    decision = {'candidates': [], 'selected_index': None,
                                'reason': str(error),
                                'request_error': 'content_blocked' if blocked else 'no_readable_media',
                                'improved_generation_prompt': prompt if item['type'] == 'image' else None}
                    evidence = []
                entry = {'sequence': sequence['sequence_id'], 'asset_order': item['asset_order'],
                         'type': item['type'], 'phase': phase, 'generation_round': generation_round,
                         'retrieval_round': retrieval_round,
                         'model': MODEL, 'context': copy.deepcopy(context), 'query': item.get('query'),
                         'prompt': prompt, 'candidates': copy.deepcopy(candidates),
                         'evidence': evidence, 'decision': decision}
                history.append(entry); save()
                selected = decision['selected_index']
                print(f'Visual review done: asset {item["asset_order"]}, selected={selected}: {decision.get("reason")}', flush=True)
                if selected is not None:
                    score = next(s for s in decision['candidates'] if s['candidate_index'] == selected)
                    adjustment = score.get('plan_adjustment')
                    if adjustment is not None and not acquisition_only:
                        entry['applied_plan_adjustment'] = {
                            'before': {k: item.get(k) for k in FIELDS},
                            'after': copy.deepcopy(adjustment['semantic_plan']),
                            'reason': adjustment['reason'],
                            'query_compatibility_reason': adjustment['query_compatibility_reason']}
                        item.update(copy.deepcopy(adjustment['semantic_plan']))
                        print(f'Visual review plan adjusted: asset {item["asset_order"]}: '
                              f'{adjustment["reason"]}', flush=True)
                    if item.get('composition_role') == 'effect' or item.get('asset_class') in ('effect', 'mask'):
                        score = next(s for s in decision['candidates'] if s['candidate_index'] == selected)
                        candidates[selected]['compositing_decision'] = {
                            'overlay_suitable': score.get('overlay_suitable'),
                            'blend_mode': score['compositing']['blend_mode'],
                            'compositing_reason': score['compositing']['reason'], 'model': MODEL,
                            # Measured, not chosen by the reviewer: the matte channel (alpha,
                            # or luminance when there is no usable alpha), its inversion and
                            # when the reveal completes.
                            **{k: v for k, v in score['compositing'].items()
                               if k.startswith('matte_')}}
                        mode = score['compositing']['blend_mode']
                        if not acquisition_only:
                            item['effect_behavior'] = (
                                f'Use {mode} blending for the selected effect. '
                                + score['compositing']['reason'])
                    if item.get('composition_role') == 'foreground':
                        score = next(s for s in decision['candidates'] if s['candidate_index'] == selected)
                        candidates[selected]['cutout_decision'] = {
                            'needs_cutout': score['needs_cutout'], 'reason': score['cutout_reason'], 'model': MODEL}
                    if generation_round:
                        item['_fulfillment'] = {'mode': 'generate', 'prompt': prompt, 'result': candidates[selected],
                                                'rejected_retrieval': copy.deepcopy(fulfillment) if fulfillment['mode'] == 'retrieve' else None}
                        item['prompt'], item['query'] = prompt, None
                    else:
                        fulfillment['result'] = candidates[selected]
                    # Later reviewers must see the selected intent, not the stale plan.
                    context['composition'] = [
                        {'sequence_id': s['sequence_id'], 'sequence_name': s.get('sequence_name'),
                         'assets': [{k: v for k, v in a.items() if not k.startswith('_')}
                                    for a in s['assets']]} for s in plan['sequences']]
                    save(); break
                if pending_stock:
                    save()
                    raise StockDownloadUnavailable(
                        f'Mac bridge unavailable; asset {item["asset_order"]} has unreviewed stock downloads; '
                        'retrieval budget preserved')
                if item.get('composition_role') == 'effect' or item.get('asset_class') in ('effect', 'mask'):
                    # Generation stays forbidden; review the next-ranked library matches instead.
                    more = []
                    if fulfillment['mode'] == 'retrieve' and retrieval_round < EFFECT_RETRIEVAL_ROUNDS:
                        from asset_library.retrieve import search_local
                        aclass = item.get('asset_class') if item.get('asset_class') in ('effect', 'mask') else None
                        ranked = search_local(str(db), fulfillment['query'], aclass=aclass,
                                              media_type=item['type'], top_k=4 * (retrieval_round + 3))
                        if aclass == 'mask':
                            # Same reason as plan.fulfill: real matte sources are filed
                            # under `effect` too, so the retry must look there as well.
                            ranked += search_local(str(db), fulfillment['query'], aclass='effect',
                                                   media_type=item['type'],
                                                   top_k=4 * (retrieval_round + 3))
                        for candidate in ranked:
                            path = resolve(candidate)
                            if path and str(path.resolve()) not in seen and len(more) < 4:
                                seen.add(str(path.resolve())); more.append(candidate)
                    if not more:
                        raise ValueError('No acceptable effect with verified alpha or reviewer-approved overlay blending; generation and segmentation are forbidden')
                    retrieval_round += 1
                    print(f'Effect batch rejected: asset {item["asset_order"]}, reviewing next-ranked batch {retrieval_round}', flush=True)
                    candidates = more
                    continue
                if item['type'] == 'video':
                    raise ValueError(f'No acceptable video for asset {item["asset_order"]}; video generation disabled: {decision.get("reason")}')
                if generation_round >= MAX_GENERATION_ROUNDS:
                    raise ValueError(f'Image asset {item["asset_order"]} failed all 3 generation/review rounds')
                prompt = decision.get('improved_generation_prompt')
                if not prompt or not do_generate:
                    raise ValueError('Rejected image requires an improved generation prompt and --generate')
                generation_round += 1
                result = generate.generate_image(prompt, model=IMAGE_MODEL,
                    out_path=_generation_output_path(assets_dir, sequence['sequence_id'], item['asset_order'], generation_round),
                    **generation_options)
                candidates = [result]
    # Audio continues using its existing caption-based review; visual scoring is image/video only.
    audio_plan = {'sequences': [{**s, 'assets': [a for a in s['assets'] if a['type'] == 'audio']}
                                for s in plan['sequences']]}
    audio_dir = assets_dir / 'audio_review'
    audio_dir.mkdir(exist_ok=True)
    select_assets(audio_plan, audio_dir, db, do_generate=False, context=context)
    save()
    return history

"""Acquisition-only inventory -> existing collection/review -> global five-field plan."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
import subprocess

from prproducer.creative_asset_grounding import ask
from prproducer.creative_plan_adapter import adapt

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('function', 'temporal_placement', 'spatial_layout', 'clip_relations', 'effect_behavior')
ASSET_KEYS = {'asset_order', 'type', 'composition_role', 'asset_class', 'effect_role',
              'source_asset_id', 'source_sequence_id', 'query', 'prompt', 'text_content', 'usage_scope'}
# A mask only works as a Track Matte if its consumer is known: the Editor references
# the matte by track index while that track is still empty, so acquisition must say
# which asset the mask reveals. Internal to AssetCollector; never reaches the Editor,
# whose input keeps the five semantic fields only (see creative_plan_adapter).
MATTE_TARGET = 'matte_target'


def planner_module():
    from asset_library import plan
    return plan


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


TASK_DIR = ROOT / 'asset_library/prompts/tasks'
TASK_TYPES = ('intro', 'transition', 'slideshow', 'composite')
HANDOFF_TASKS = ('transition', 'slideshow')


def task_module(task_type):
    """Slots a task overrides: 'composition', 'masks' and 'phase-two'.

    The core prompt is shared by every task; a module replaces only the parts whose
    rules differ. intro keeps the core composition and effect-role sections, so
    existing intro runs are planned exactly as before.
    """
    if task_type not in TASK_TYPES:
        raise ValueError(f'Unknown task_type {task_type!r}; expected one of {TASK_TYPES}')
    text = (TASK_DIR / f'{task_type}.md').read_text()
    slots = {}
    for part in re.split(r'<!--\s*slot:\s*', text)[1:]:
        name, _, body = part.partition('-->')
        slots[name.strip()] = body.strip() + '\n'
    return slots


def acquisition_prompt(task_type='intro'):
    planner = planner_module()
    module = task_module(task_type)
    base = (ROOT / 'asset_library/prompts/sequence_plan_single_sequence.md').read_text()
    if 'composition' in module:
        # Replace the intro-shaped composition and effect-role quota with the task's own.
        start, end = base.index('## Composition'), base.index('## Audio')
        base = base[:start] + module['composition'] + '\n' + base[end:]
        # The task module already plans its music; drop the generic audio section.
        start, end = base.index('## Audio'), base.index('## Asset sources')
        base = base[:start] + base[end:]
    start, end = base.index('## Per-item edit intent'), base.index('## Output')
    base = base[:start] + base[end:]
    base = base.replace('"usage_scope": "group | global",\n'
                        '          "function": "<semantic role>",\n'
                        '          "timing": "<relative placement and all internal changes>",\n'
                        '          "layout": "<mostly static spatial composition>"',
                        '"usage_scope": "group | global"')
    base = base.replace('"asset_class": "semantic | effect | mask | audio, or null for text/sequence items",',
        '"composition_role": "background | foreground | effect | text, or null for audio",\n'
        '          "asset_class": "semantic | effect | mask, or null for text",\n'
        '          "matte_target": "<masks only: asset_order of the asset it reveals; null otherwise>",')
    # Preserve acquisition/preparation policies from the current native workflow,
    # not its detailed edit-intent instructions or editing-effect vocabulary.
    native = planner.system_prompt('five-fields')
    appendix = native[native.index('## Required composition classification'):]
    appendix = appendix.replace('Put that reviewed requirement in effect_behavior;',
                                'Store that decision during acquisition;')
    appendix = appendix.replace('in any semantic-plan field:', 'during editing:')
    base = base.replace('Every item\'s five semantic fields refer to this one sequence and its clips.',
                        'Every acquisition item belongs to this one sequence.')
    base = base.replace('Describe\nocclusion, overlaps and matte dependencies in the semantic fields using the\nvisible elements and their roles.',
                        'Detailed layer, timing and matte dependencies will be planned after selection.')
    # asset_order is only a stable inventory identifier in phase one.
    start, end = base.index('## Ordering'), base.index('## Output')
    base = base[:start] + ('## Inventory identifiers\nasset_order is contiguous from 1 and only identifies '
        'materials, not their final layer order or timing. Do not plan editing yet.\n\n') + base[end:]
    image_rules = (ROOT / 'asset_library/prompts/sequence_plan_five_fields.md').read_text()
    image_rules = image_rules[image_rules.index('## Keep generated images and text independent'):]
    return (base + '\n' + appendix + '\n' + image_rules + '''

## Acquisition-only phase (final override)
Output only the single-sequence acquisition inventory, routing metadata and acquisition
query/prompt, or exact text_content for editable text. composition_role MUST be included.
Do not output function, temporal_placement, spatial_layout, clip_relations,
effect_behavior, timing, layout, semantic_plan, track indices or keyframes.
Do not impose a detailed arrangement, reveal choreography or exact placement on
retrieval/generation prompts. Include required subject, appearance and format only.
Preserve explicit user constraints. Do not introduce editing effects as extra assets.
All video, effect, mask and audio acquisition is retrieval-only. Do not add new
generation capabilities. Add no keys beyond the existing schema except matte_target.

''' + module['masks'])


def validate_handoffs(assets, task_type):
    """A transition or slideshow is only buildable if every hand-off has its own mask.

    Without this the planner can satisfy the prompt in words and still return an
    inventory with no matte, which only surfaces as a hard cut after editing.
    """
    if task_type not in HANDOFF_TASKS:
        return []
    errors = []
    scenes = sorted(a['asset_order'] for a in assets
                    if a.get('composition_role') == 'background' and a.get('asset_class') == 'semantic')
    masks = [a for a in assets if a.get('asset_class') == 'mask']
    targets = sorted(a.get(MATTE_TARGET) for a in masks if isinstance(a.get(MATTE_TARGET), int))
    if task_type == 'transition' and len(scenes) != 2:
        errors.append(f'A transition plans exactly two full-frame scenes (background/semantic); got {len(scenes)}')
    if task_type == 'slideshow' and len(scenes) < 2:
        errors.append(f'A slideshow plans at least two full-frame scenes; got {len(scenes)}')
    if len(scenes) >= 2:
        if len(masks) != len(scenes) - 1:
            errors.append(f'{len(scenes)} scenes need exactly {len(scenes) - 1} hand-off masks; got {len(masks)}')
        if targets != scenes[1:]:
            errors.append(f'Each scene after the first must be the matte_target of one mask: '
                          f'scenes {scenes}, mask targets {targets}')
    if sum(a.get('type') == 'audio' for a in assets) != 1:
        errors.append('Plan exactly one background music item')
    return errors


def intro_reveal_target(assets):
    """The full-frame background an intro opens by revealing (the first one listed)."""
    scenes = sorted(a['asset_order'] for a in assets
                    if a.get('composition_role') == 'background' and a.get('asset_class') == 'semantic')
    return scenes[0] if scenes else None


def validate_intro_reveal(assets, task_type):
    """An intro with a full-frame background opens on exactly one background-reveal matte.

    Image/video matte consumers in training are almost always full frame; a small logo
    or title under a matte is rare, so masks are kept off foreground items here.
    """
    if task_type != 'intro':
        return []
    target = intro_reveal_target(assets)
    masks = [a for a in assets if a.get('asset_class') == 'mask']
    if target is None:
        return ['An intro without a full-frame background plans no mask'] if masks else []
    if len(masks) != 1 or masks[0].get(MATTE_TARGET) != target:
        return [f'Plan exactly one mask with {MATTE_TARGET} {target} (the full-frame background '
                f'revealed at the opening); got targets {[m.get(MATTE_TARGET) for m in masks]}']
    return []


def validate_acquisition(plan, request, task_type='intro'):
    planner = planner_module()
    errors = planner.validate(plan, request, single_sequence=True)
    for seq in plan.get('sequences', []):
        errors += validate_handoffs(seq.get('assets', []), task_type)
        errors += validate_intro_reveal(seq.get('assets', []), task_type)
    if plan.get('case_id') != request['case_id']:
        errors.append('Acquisition case_id differs from request')
    for seq in plan.get('sequences', []):
        assets = seq.get('assets', [])
        orders = {a.get('asset_order') for a in assets}
        consumers = [a.get(MATTE_TARGET) for a in assets if a.get('asset_class') == 'mask']
        for item in assets:
            allowed = ASSET_KEYS | {MATTE_TARGET}
            if not set(item) <= allowed or not ASSET_KEYS <= set(item):
                errors.append(f'Acquisition keys must be exactly routing/source keys, '
                              f'plus {MATTE_TARGET} only on masks: {sorted(set(item) ^ ASSET_KEYS)}')
            kind, role, cls = item.get('type'), item.get('composition_role'), item.get('asset_class')
            target = item.get(MATTE_TARGET)
            if cls == 'mask':
                # Without a declared consumer the Editor has no resolvable matte track.
                if not isinstance(target, int) or isinstance(target, bool):
                    errors.append(f'Mask asset {item.get("asset_order")} must declare an integer {MATTE_TARGET}')
                elif target == item.get('asset_order'):
                    errors.append(f'Mask asset {item.get("asset_order")} cannot matte itself')
                elif target not in orders:
                    errors.append(f'Mask {MATTE_TARGET} {target!r} is not an asset_order in this sequence')
                else:
                    consumer = next(a for a in assets if a.get('asset_order') == target)
                    if consumer.get('asset_class') == 'mask' or consumer.get('type') == 'audio':
                        errors.append(f'Mask {MATTE_TARGET} {target} must be a visible non-mask asset')
                    if consumers.count(target) > 1:
                        errors.append(f'Multiple masks declare {MATTE_TARGET} {target}; '
                                      'one provider serves one consumer in this workflow')
            elif target is not None:
                errors.append(f'{MATTE_TARGET} is only valid on an asset_class=mask item')
            if kind == 'text':
                valid_role = role == 'text' and cls is None
            elif kind == 'audio':
                valid_role = role is None and cls == 'semantic'
            else:
                valid_role = (role in ('background', 'foreground') and cls == 'semantic'
                              or role == 'effect' and cls in ('effect', 'mask'))
            if not valid_role:
                errors.append(f'Invalid acquisition classification: {kind}/{role}/{cls}')
            if item.get('prompt') and (kind != 'image' or cls in ('effect', 'mask')):
                errors.append('Generation is limited to non-effect, non-mask images')
    return errors


def structured_call(system, payload, directory, validator):
    """Bounded retries, retain raw API diagnostics and validation errors per attempt."""
    last, seen = None, []
    for attempt in range(1, 4):
        attempt_dir = Path(directory) / f'attempt_{attempt}'
        attempt_dir.mkdir(parents=True, exist_ok=True)
        save(attempt_dir / 'request.json', {'system': system, 'payload': payload})
        try:
            value = ask(system, payload, diagnostic_dir=attempt_dir)
            save(attempt_dir / 'output.json', value)
            errors = validator(value)
            save(attempt_dir / 'validation.json', errors)
            if not errors:
                return value
            last = '; '.join(errors)
        except Exception as exc:
            last = f'{type(exc).__name__}: {exc}'
            save(attempt_dir / 'error.json', {'error': last})
        seen.append(last)
        # Every earlier error, not just the last: a retry that fixes one rule must not break another.
        payload = {**payload, 'previous_validation_error': last if len(seen) == 1 else
                   ' | '.join(f'attempt {i}: {e}' for i, e in enumerate(seen, 1)) + ' (fix all of these)'}
    raise ValueError('Two-stage planning failed after 3 attempts: ' + str(last))


def plan_acquisition(query, case_id, output_dir, *, width=1920, height=1080, task_type='intro'):
    out = Path(output_dir)
    request = planner_module().build_request(query, case_id=case_id, resolution=f'{width}x{height}')
    save(out / 'planner_request.json', request)
    result = structured_call(acquisition_prompt(task_type), request, out / 'stage1_calls',
                             lambda value: validate_acquisition(value, request, task_type))
    save(out / 'acquisition_plan.json', result)
    return result, request


def selected_payload(plan, prepared):
    rows = []
    for ordinal, step in enumerate(adapt(plan)):
        item = step['source']
        source = (item.get('_fulfillment') or {}).get('result') or {}
        record = {'asset_order': item['asset_order'],
                  'acquisition': {k: v for k, v in item.items() if not k.startswith('_')},
                  'prepared_source': copy.deepcopy(prepared[ordinal])}
        if item['type'] in ('video', 'audio'):
            record['actual_media_metadata'] = json.loads(subprocess.check_output([
                'ffprobe', '-v', 'error', '-show_entries',
                'format=duration:stream=codec_type,width,height,r_frame_rate,duration',
                '-of', 'json', prepared[ordinal]['path']], timeout=90))
        for key in ('compositing_decision', 'cutout_decision', 'background_crop'):
            if key in source:
                record[key] = copy.deepcopy(source[key])
        rows.append(record)
    return rows


# Stacking words the annotated training plans actually use. The GT never says
# "immediately": adjacency comes from the insertion order and the +1 convention the
# model learnt, so requiring that word here would reject every training plan.
STACKING = re.compile(r'\b(?:above|below|over|under|beneath|underlies|overlies|'
                      r'on top of|sits\s+\w+|layered)\b', re.I)
MATTE_WORDS = re.compile(r'matte|mask', re.I)
LINEAR_WIPE = re.compile(r'linear\s+wipe', re.I)
CHANNEL_WORDS = re.compile(r'alpha|luma|luminance|lightness|saturation|brightness', re.I)
# A plan must stay qualitative: a literal track number cannot be verified here and is
# absent from every annotated plan.
TRACK_LITERAL = re.compile(r'\b(?:video\s+)?track\s*(?:index\s*)?\d+'
                           r'|\bV\d+\b|\bnext\s+track\b|\btrack\s+above\b'
                           r'|\blayer\s+index\b', re.I)


INVERTED = re.compile(r'\binvert(?:ed|s|ing)?\b|\binverse\b|\binversion\b|\breversed\b', re.I)
# "non-inverted", "not inverted", "without inversion" negate it, as case 17 wrote.
NOT_INVERTED = re.compile(r'\b(?:non|un)-?invert\w*|\bnot\s+invert\w*|'
                          r'\b(?:without|no)\s+(?:any\s+)?inver\w*', re.I)


def states_inversion(text):
    return bool(INVERTED.search(NOT_INVERTED.sub(' ', text or '')))


def matte_decision(item):
    result = (item.get('_fulfillment') or {}).get('result') or {}
    return result.get('compositing_decision') or {}


def validate_matte_stacking(assets, rows):
    """Both sides of every Track Matte pair must state an adjacent, channelled reveal."""
    errors = []
    by_order = {a['asset_order']: a for a in rows}
    for item in assets:
        for field, text in by_order.get(item['asset_order'], {}).items():
            if field != 'asset_order' and TRACK_LITERAL.search(text or ''):
                errors.append(f"Asset {item['asset_order']} {field} names a literal track; "
                              'describe stacking qualitatively')
        if item.get('asset_class') != 'mask' or item.get(MATTE_TARGET) is None:
            continue
        target = int(item[MATTE_TARGET])
        provider, consumer = by_order.get(item['asset_order']), by_order.get(target)
        if not provider or not consumer:
            errors.append(f"Missing semantic plan for matte pair {item['asset_order']}->{target}")
            continue
        for label, row in (('mask', provider), ('matte consumer', consumer)):
            relations = row['clip_relations']
            if not STACKING.search(relations):
                errors.append(f"Asset {row['asset_order']} ({label}) clip_relations must state the "
                              'matte stacking, as the training plans do with above/below')
            if not MATTE_WORDS.search(relations):
                errors.append(f"Asset {row['asset_order']} ({label}) clip_relations must name the "
                              'matte relationship')
        # The consumer carries the channel; a provider may simply say what it mattes.
        if not CHANNEL_WORDS.search(consumer['clip_relations']):
            errors.append(f"Asset {consumer['asset_order']} (matte consumer) clip_relations must "
                          'name the alpha/luminance channel driving the reveal')
        reverse = matte_decision(item).get('matte_reverse')
        if reverse is True and not states_inversion(consumer['clip_relations']):
            errors.append(f"Asset {consumer['asset_order']} (matte consumer): the measured matte is "
                          'inverted; say so in clip_relations')
        if reverse is False and any(states_inversion(r['clip_relations']) for r in (provider, consumer)):
            errors.append(f"Matte pair {item['asset_order']}->{target}: the measured matte is not "
                          'inverted; do not describe an inversion')
        if MATTE_WORDS.search(provider['function']) is None:
            errors.append(f"Mask {provider['asset_order']} function must describe supplying the mask")
    return errors


def plan_selected(plan, request, prepared, output_dir, task_type='intro', context=None, extra_validator=None):
    """context adds payload keys (a composite scene's film_target/hand-offs); extra_validator
    returns further errors for the five-field rows."""
    out = Path(output_dir)
    payload = {'original_request': request, 'selected_assets': selected_payload(plan, prepared),
               **(context or {})}
    if task_type == 'composite':
        from prproducer.creative_scene_locality import local_scene_payload
        payload, locality_audit = local_scene_payload(payload)
        out.mkdir(parents=True, exist_ok=True)
        save(out / 'scene_locality_input_audit.json', locality_audit)
    rules = (ROOT / 'asset_library/prompts/sequence_plan_five_fields.md').read_text()
    vocabulary = (ROOT / 'asset_library/prompts/editing_effect_vocabulary.md').read_text()
    system = '''You are phase two of AssetCollector. All sources have ALREADY been acquired,
reviewed, prepared and captioned. Now design one coherent layered edit using precisely
these sources, respecting the original user query. Use actual captions, dimensions,
durations, alpha and compositing decisions. Do not select/reject/retrieve/regenerate
assets, change the text, add/remove assets or change their acquisition metadata.
prepared_source.temporal_selection contains AssetCollector's chosen insertion duration
and original source range. Media paths now refer to the physically cropped source;
its caption timestamps start at zero. Respect the selected durations and project
target duration when designing relative timing; do not reinterpret provenance times
as placement times or ask Editor to trim the original source. Keep the five fields
qualitative as in training.
Plan spatial relationships, relative timing, occlusion and supported editing effects
globally across all assets. Preserve reviewer-selected blending and prepared alpha.
Inventory order identifies assets; it is not a mandatory visual stacking order.
Keep timing/space descriptions qualitative, not numeric seconds/coordinates.
Return ONLY {"sequence_target": string, "assets": [{"asset_order": integer, "function": string,
"temporal_placement": string, "spatial_layout": string, "clip_relations": string,
"effect_behavior": string}]}. Every selected asset exactly once; no other keys.
sequence_target is a detailed English caption of the intended COMPLETE sequence,
not a caption of one source or a list of editing tools. Describe the overall visual
style, palette and background; every selected visible subject and exact title text;
their intended screen regions, relative sizes, spacing, hierarchy and compositing;
and the opening, entrance/reveal, main hold and closing progression. Describe the
soundtrack when selected. Be specific and coherent rather than merely repeating
the query or saying "a polished intro". Keep it consistent with all five-field plans,
the original query and the actual prepared sources. Do not invent assets, effects
or text. Use qualitative timing and layout, not exact seconds or coordinates, and
describe only this sequence's local composition, never a parent timeline.
Do not reopen acquisition or run a second caption accept/reject gate.
The following rules describe the five fields; source acquisition sections do not
authorize replacing the already frozen materials.\n''' + rules + '\n' + vocabulary + '''

Final phase-two override: selected sources and their verified preparation/compositing
decisions are frozen. An opaque effect already accepted with Screen, Multiply or Overlay
must retain that reviewed blend in effect_behavior; the earlier alpha-only acquisition
wording does not authorize rejection or replacement of these selected sources. Do not
add asset requirements or acquire extra masks. No new caption acceptance gate.
''' + task_module(task_type).get('phase-two', '') + '''

Track Matte stacking: a selected asset_class=mask source carries matte_target, the
asset_order of the visible asset it reveals. The Editor references a matte by track
index before that track is filled, so the stacking must be unambiguous and adjacent.
State it from BOTH sides, in clip_relations, naming the other side by its visible
description, exactly as the training plans do ("Layered above the logo clip. Acts as
the matte source...", "Sits below the mask clip that acts as its luma matte."):
- the mask's clip_relations places it ABOVE the asset it mattes and names that
  consumer and its own matte-source role;
- the consumer's clip_relations places it BELOW that mask and says its visibility is
  constrained by the matte, with the channel and any inversion.
The channel is not yours to choose: the mask's compositing_decision carries a measured
matte_channel. "alpha" means describe an alpha matte; "luma" means the source is
black-and-white footage with no usable alpha, so describe a LUMINANCE matte driven by
its bright areas. Never describe a luma source as supplying alpha, and never ask for a
blend mode on a mask — it is consumed as a matte, not composited as a visible layer.
Inversion is measured as well. matte_reverse true means the consumer's clip_relations
says the matte is INVERTED; false means it says nothing about inversion. matte_static
true means a fixed shape that keeps the consumer inside it for as long as both run —
describe it as constraining the consumer, not as a reveal.
matte_persists_after_end true means the consumer may continue after the matte has
finished revealing it; the matte source was already cut where its reveal completes.
false means the consumer disappears when the matte ends, so its temporal_placement
must end together with the matte.
The provider is inserted in the step straight after its consumer, so write the
stacking as a plain above/below relationship; do not invent adjacency wording.
Keep a mask's function about supplying the mask, not about being a visible subject.
Leave a pure mask's effect_behavior as "None" unless the reveal itself changes over
time, and never place the dependency in effect_behavior.
Prefer one Track Matte relationship per mask; do not offer Track Matte and Set Matte
as alternatives in the same description, and do not describe a matte for an asset
that was merely cut out during preprocessing.
Never name a track, track number, layer index or "next track" in any field: these are
qualitative stacking descriptions, exactly as in the training plans.
'''
    # Typography style and fill color close a text item's function, in the training plans' sentence.
    from semantic_case_annotation.add_text_font_color_to_plan import normalize_function
    font_catalog = json.loads((ROOT / 'asset_library/prompts/text_style_catalog.json').read_text())['styles']
    system += '\n' + (ROOT / 'asset_library/prompts/sequence_plan_text_font_color.md').read_text().replace(
        '{style_catalog}', '\n'.join(f'- {style}: {count}' for style, count in font_catalog.items()))
    text_orders = {a['asset_order'] for a in plan['sequences'][0]['assets'] if a.get('type') == 'text'}
    # Phase-two wording only: preserve acquisition and the five-field schema.
    system += '\n' + (ROOT / 'asset_library/prompts/sequence_plan_spatial_training_style.md').read_text()
    expected = [a['asset_order'] for a in plan['sequences'][0]['assets']]
    def validate(value):
        if not isinstance(value, dict) or set(value) != {'sequence_target', 'assets'} or not isinstance(value['assets'], list):
            return ['Expected sequence_target and an assets list']
        if not isinstance(value['sequence_target'], str) or not value['sequence_target'].strip():
            return ['Expected a nonempty detailed sequence_target caption']
        rows = value['assets']
        if any(not isinstance(a, dict) for a in rows):
            return ['Expected semantic objects']
        if sorted(a.get('asset_order', -1) for a in rows) != sorted(expected):
            return ['Selected asset identities/count must remain unchanged']
        if any(set(a) != {'asset_order', *FIELDS} or
               any(not isinstance(a.get(k), str) or not a[k].strip() for k in FIELDS) for a in rows):
            return ['Each selected asset requires exactly five nonempty semantic fields']
        font_errors = [f"Asset {a['asset_order']} (text): {error}" for a in rows
                       if a['asset_order'] in text_orders
                       for error in [normalize_function(a['function'], font_catalog)[1]] if error]
        candidate = copy.deepcopy(plan)
        by_order = {a['asset_order']: a for a in rows}
        for item in candidate['sequences'][0]['assets']:
            item.update({k: by_order[item['asset_order']][k] for k in FIELDS})
        wipe_errors = [f"Asset {a['asset_order']} (text): effect_behavior must describe its Linear Wipe "
                       'entrance from fully hidden to fully visible' for a in rows
                       if task_type == 'intro' and a['asset_order'] in text_orders
                       and not LINEAR_WIPE.search(a['effect_behavior'])]
        extra_errors = extra_validator(rows) if extra_validator else []
        if task_type == 'composite' and payload.get('scene_role') == 'finale':
            from prproducer.creative_scene_locality import validate_finale_timing
            extra_errors += validate_finale_timing(plan['sequences'][0]['assets'], rows, value['sequence_target'])
        return (font_errors + wipe_errors + extra_errors
                + planner_module().validate(candidate, request, schema='five-fields', single_sequence=True)
                + validate_matte_stacking(plan['sequences'][0]['assets'], rows))
    result = structured_call(system, payload, out / 'stage2_calls', validate)
    for row in result['assets']:
        if row['asset_order'] in text_orders:
            row['function'] = normalize_function(row['function'], font_catalog)[0]
    plan['sequences'][0]['sequence_target'] = result['sequence_target'].strip()
    by_order = {a['asset_order']: a for a in result['assets']}
    for item in plan['sequences'][0]['assets']:
        item.update({key: by_order[item['asset_order']][key] for key in FIELDS})
    save(out / 'semantic_plan.json', result)
    save(out / 'creative_plan.json', plan)
    return plan


def collect(query, case_id, output_dir, db, *, width=1920, height=1080, fps=24, phase=None,
            resume=False, task_type='intro'):
    """Same acquisition/preparation as production; stop at Editor-ready planning."""
    from prproducer.creative_visual_selection import select_visual_assets
    from prproducer.creative_server_orchestrator import prepare_assets
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    assets = out / 'assets'
    assets.mkdir(exist_ok=True)
    notify = phase or (lambda text: None)
    notify('stage1_acquisition_queries')
    if (out / 'acquisition_plan.json').exists():
        plan = json.loads((out / 'acquisition_plan.json').read_text())
        request = json.loads((out / 'planner_request.json').read_text())
        if request['user_query'] != query or request['case_id'] != case_id:
            raise ValueError('Frozen acquisition request differs from current query')
        errors = validate_acquisition(plan, request, task_type)
        if errors:
            raise ValueError(str(errors))
    else:
        plan, request = plan_acquisition(query, case_id, out, width=width, height=height,
                                         task_type=task_type)
    if resume and (out / 'selected_acquisition_plan.json').exists():
        plan = json.loads((out / 'selected_acquisition_plan.json').read_text())
    else:
        checkpoint = out / 'selected_creative_plan.json'
        retrieved = out / 'retrieved_acquisition_plan.json'
        if resume and (checkpoint.exists() or retrieved.exists()):
            plan = json.loads((checkpoint if checkpoint.exists() else retrieved).read_text())
        else:
            notify('retrieval')
            planner_module().fulfill(plan, db=str(db), do_generate=False, gen_dir=str(assets),
                                     image_model='gemini-2.5-flash-image-preview')
            save(out / 'retrieved_acquisition_plan.json', plan)
        notify('scoring_and_selection')
        if task_type in HANDOFF_TASKS or task_type == 'intro':
            # Internal flag (underscore keys never reach prompts): a hand-off matte must
            # leave its incoming scene visible after it ends, so review rejects others.
            # The intro background reveal has the same requirement.
            for item in plan['sequences'][0]['assets']:
                if item.get('asset_class') == 'mask':
                    item['_handoff'] = True
        select_visual_assets(plan, assets, db, do_generate=True, acquisition_only=True,
            **({'resume': True} if resume else {}),
            context={'original_query': query, 'project_request': request,
                     'output': {'width': width, 'height': height, 'fps': fps}})
        save(out / 'selected_acquisition_plan.json', plan)
    notify('preparation_and_caption')
    prepared, audio = prepare_assets(adapt(plan), out, assets, resume=resume,
                                     output_size=(width, height))
    save(out / 'caption_prepared_acquisition_plan.json', plan)
    notify('timestamp_caption_and_source_selection')
    from prproducer.creative_temporal_sources import prepare_temporal_sources
    request, prepared, audio = prepare_temporal_sources(plan, request, prepared, audio, out / 'temporal_sources')
    notify('stage2_semantic_plan')
    plan_selected(plan, request, prepared, out, task_type)
    save(out / 'adapted_steps.json', adapt(plan))
    notify('collector_complete')
    return plan, prepared, audio

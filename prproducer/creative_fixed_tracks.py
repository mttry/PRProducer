"""Deterministic, clip-exclusive tracks for composite main sequences."""
from __future__ import annotations

import copy

from prproducer.creative_plan_adapter import matte_insertion_order


RULE = 'composite_main_one_clip_per_track_v1'


def fixed_main_tracks(plan):
    """Allocate by insertion/layer order, with independent audio/video indices.

    Resolve matte_target by asset identity, never by the model's predicted track.
    This also applies to saved composite plans without regenerating their assets.
    """
    if not str(plan.get('schema_version', '')).startswith('asset_collector_composite_plan.'):
        return {}
    main = next(s for s in plan['sequences'] if s['sequence_id'] == plan['final_sequence_id'])
    placements, counts = {}, {'audio': 0, 'video': 0}
    for item in matte_insertion_order(main['assets']):
        order = int(item['asset_order'])
        if order in placements:
            raise ValueError('Duplicate main-sequence asset_order')
        kind = 'audio' if item['type'] == 'audio' else 'video'
        placements[order] = {'trackType': kind, 'trackIndex': counts[kind]}
        counts[kind] += 1
    for item in main['assets']:
        if item.get('asset_class') != 'mask':
            continue
        provider = placements[int(item['asset_order'])]
        target = placements.get(int(item['matte_target']))
        if (target is None or target['trackType'] != 'video'
                or provider['trackType'] != 'video'
                or provider['trackIndex'] <= target['trackIndex']):
            raise ValueError('Invalid fixed-track matte target')
        if 'matteVideoTrackIndex' in target:
            raise ValueError('Multiple matte providers for one main-sequence clip')
        target['matteVideoTrackIndex'] = provider['trackIndex']
    return {(main['sequence_id'], order): value for order, value in placements.items()}


def apply_fixed_tracks(calls, fixed, previous_clips=None):
    """Return rewritten calls, audit changes, and the newly bound clip placement.

    Exactly one insert is allowed per main-sequence asset. Existing consumer
    references can be updated by a later provider step using previous_clips.
    Missing effects are not invented; channel/reverse/effect parameters stay intact.
    """
    result = copy.deepcopy(calls)
    inserts = [c for c in result if c.get('tool') in {
        'create_clip_from_project_item', 'insert_text_clip', 'insert_graphic_clip'}]
    if len(inserts) != 1 or inserts[0]['tool'] != 'create_clip_from_project_item':
        raise ValueError('Fixed main tracks require exactly one media/sequence insert per asset')
    args = inserts[0]['args']
    alias = args.get('clipAlias')
    if not alias or alias in (previous_clips or {}):
        raise ValueError('Fixed main tracks require a unique bound clip alias')
    bindings = dict(previous_clips or {})
    bindings[alias] = fixed
    args.update(trackType=fixed['trackType'], trackIndex=fixed['trackIndex'])
    if fixed['trackType'] == 'video':
        # A linked audio insert would silently create a second, unallocated clip.
        args.update(suppressLinkedAudio=True, audioTrackIndex=-1)
    for call in result:
        if call.get('tool') != 'apply_track_matte_component':
            continue
        matte = call['args']
        consumer = bindings.get(matte.get('clipAlias'))
        if (matte.get('clipAlias') == alias and 'matteVideoTrackIndex' not in fixed
                and fixed['trackType'] == 'video'):
            # The current inserted item is a planned provider. Redirect only a
            # self-targeted existing effect, and only to its unique known consumer.
            candidates = [key for key, value in (previous_clips or {}).items()
                          if value.get('matteVideoTrackIndex') == fixed['trackIndex']]
            if len(candidates) == 1:
                matte['clipAlias'] = candidates[0]
                consumer = bindings[candidates[0]]
        if consumer is None or 'matteVideoTrackIndex' not in consumer:
            raise ValueError('Track Matte consumer has no planned fixed-track provider')
        matte['matteVideoTrackIndex'] = consumer['matteVideoTrackIndex']
    changes = [{'call_index': i, 'before': before, 'after': after}
               for i, (before, after) in enumerate(zip(calls, result)) if before != after]
    return result, changes, {alias: dict(fixed)}

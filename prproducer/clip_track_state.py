"""Shared, lossless L1 <-> clip-centric prompt codec (including audio)."""
from __future__ import annotations

import copy
import json

STATE_FORMAT = 'clip-track-v2-audio-20261029'
MARKER = '\n\nproject_state_json:\n'
OLD_INSTR = 'Given the current project video state, the full project state JSON, and the source asset'
NEW_INSTR = 'Given the current project video state, the current sequence state JSON, and the source asset'
OLD_GUIDE = ('- In project_state_json below, only the active sequence listed in active_sequence_alias is shown; '
             'empty tracks are omitted and default-valued properties are not listed.\n'
             '- In project_state_json below, only the active sequence listed in active_sequence_alias has detailed '
             'timeline state under project.sequences.')
NEW_GUIDE = ('- project_state_json below lists the clips already in the active sequence. Video and audio use '
             'separate track indices. Every clip occupies its own track; higher video tracks composite above '
             'lower ones. Default-valued properties are omitted; keyframe times are absolute sequence times.\n'
             '- Place a new clip on an empty track of its trackType. Track Matte uses a zero-based video track '
             'index; Set Matte uses video track id (index + 1). Preserve audio steps and audio parameters.')
FIELDS = {'node_id': 'id', 'startTimeSeconds': 'start', 'endTimeSeconds': 'end',
          'sourceInSeconds': 'in', 'sourceOutSeconds': 'out', 'project_item': 'item'}
NAMED = {'motion': 'motion', 'opacity': 'opacity', 'graphic_text_layer': 'text_layer'}


def active_sequence(state):
    p = state['project']
    return next(s for s in p['sequences']
                if 'sequence:' + str(s['project_item']['node_id']) == p['active_sequence_alias'])


def pack_state(state):
    """Retain clip IDs, component order/metadata and sequence metadata exactly.

    Empty tracks are metadata only; IDs must remain visible for edits to old clips.
    Unlike v1, no component or audio parameter is flattened away or discarded.
    """
    seq = active_sequence(state)
    info = copy.deepcopy({k: v for k, v in seq.items() if k not in ('video_tracks', 'audio_tracks')})
    clips, tracks = [], {}
    for kind in ('video', 'audio'):
        tracks[kind] = []
        for track in seq.get(kind + '_tracks', []):
            tracks[kind].append(copy.deepcopy({k: v for k, v in track.items() if k != 'clips'}))
            if len(track.get('clips', [])) > 1:
                raise ValueError(f'{kind} track {track["index"]} contains multiple clips')
            for c in track.get('clips', []):
                out = {'trackType': kind, 'track': track['index']}
                out.update({FIELDS.get(k, k): copy.deepcopy(v) for k, v in c.items() if k != 'components'})
                order, effects = [], []
                for comp in c.get('components', []):
                    name = NAMED.get(comp.get('component'))
                    # Only the simple, unique component form gets a short named field.
                    if name and name not in out and set(comp) == {'component', 'properties'}:
                        out[name] = copy.deepcopy(comp['properties'])
                        order.append(name)
                    else:
                        order.append(len(effects))
                        effects.append(copy.deepcopy(comp))
                if 'components' in c:
                    out['component_order'] = order
                if effects:
                    out['effects'] = effects
                clips.append(out)
    return {'sequence': info, 'tracks': tracks, 'clips': clips}


def unpack_state(packed):
    seq = copy.deepcopy(packed['sequence'])
    for kind in ('video', 'audio'):
        seq[kind + '_tracks'] = [dict(copy.deepcopy(t), clips=[])
                                 for t in packed['tracks'][kind]]
    inverse = {v: k for k, v in FIELDS.items()}
    component_names = {v: k for k, v in NAMED.items()}
    for c in packed['clips']:
        out = {inverse.get(k, k): copy.deepcopy(v) for k, v in c.items()
               if k not in {'trackType', 'track', 'component_order', 'effects', *component_names}}
        if 'component_order' in c:
            out['components'] = [copy.deepcopy(c['effects'][key]) if isinstance(key, int)
                                 else {'component': component_names[key], 'properties': copy.deepcopy(c[key])}
                                 for key in c['component_order']]
        track = next(t for t in seq[c['trackType'] + '_tracks'] if t['index'] == c['track'])
        track['clips'].append(out)
    return {'project': {'active_sequence_alias': 'sequence:' + seq['project_item']['node_id'],
                        'sequences': [seq]}}


def rewrite_prompt(row, packed=None):
    result = copy.deepcopy(row)
    user = next(m for m in result['messages'] if m['role'] == 'user')
    text = user['content']
    if text.count(MARKER) != 1 or text.count(OLD_GUIDE) != 1 or text.count(OLD_INSTR) != 1:
        raise ValueError('Expected the v3/L1 prompt contract')
    start = text.index(MARKER) + len(MARKER)
    state, end = json.JSONDecoder().raw_decode(text, start)
    packed = pack_state(state) if packed is None else packed
    text = text[:start] + json.dumps(packed, ensure_ascii=False, separators=(',', ':')) + text[end:]
    user['content'] = text.replace(OLD_GUIDE, NEW_GUIDE).replace(OLD_INSTR, NEW_INSTR)
    result['metadata']['state_format'] = STATE_FORMAT
    return result


def assert_exclusive_inserts(calls, sequence):
    """Hard constraint for the new checkpoint: never reuse an occupied track.

    Keep model-chosen empty indices (and forward matte references) intact. An
    invalid prediction fails explicitly rather than silently rewiring old effects.
    Composite mains additionally have their preplanned deterministic allocation.
    """
    occupied = {(kind, t['index']) for kind in ('video', 'audio')
                for t in sequence.get(kind + '_tracks', []) if t.get('clips')}
    for call in calls:
        if call['tool'] in ('create_clip_from_project_item', 'insert_text_clip', 'insert_graphic_clip'):
            args = call['args']
            kind = (str(args.get('trackType') or 'video').lower()
                    if call['tool'] == 'create_clip_from_project_item' else 'video')
            key = (kind, int(args.get('trackIndex', 0)))
            if kind not in {'video', 'audio'} or key[1] < 0:
                raise ValueError(f'Invalid clip-track-v2 insertion track {key}')
            if key in occupied:
                raise ValueError(f'clip-track-v2 insertion reuses occupied track {key}')
            occupied.add(key)


def assert_exclusive_sequence(sequence):
    for kind in ('video', 'audio'):
        for track in sequence.get(kind + '_tracks', []):
            if len(track.get('clips', [])) > 1:
                raise ValueError(f'clip-track-v2 execution produced multiple clips on {kind} {track["index"]}')

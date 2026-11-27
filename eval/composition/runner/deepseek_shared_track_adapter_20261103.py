"""DeepSeek-only adapter for the v3 core evaluation with shared tracks.

This module leaves the main and no-visual model runners untouched. The final
state still goes through the existing v9 relation/overlap/matte scorer.
"""

from __future__ import annotations

import copy

from qwen35_runtime import clip_track_state


SHARED_TRACK_GUIDE = (
    '- project_state_json below lists the clips already in the active sequence. '
    'Video and audio use separate track indices. A track may contain multiple clips; '
    'higher video tracks composite above lower ones. Default-valued properties are '
    'omitted; keyframe times are absolute sequence times.\n'
    '- Choose a track for each new clip according to the intended timing, overlap, '
    'layer order, and matte relationships. Track Matte uses a zero-based video track '
    'index; Set Matte uses video track id (index + 1). Preserve audio steps and audio parameters.'
)


def pack_state_with_shared_tracks(state):
    """Use the clip-centric prompt schema while preserving all clips on a track."""
    seq = clip_track_state.active_sequence(state)
    info = copy.deepcopy({k: v for k, v in seq.items() if k not in ('video_tracks', 'audio_tracks')})
    clips, tracks = [], {}
    for kind in ('video', 'audio'):
        tracks[kind] = []
        for track in seq.get(kind + '_tracks', []):
            tracks[kind].append(copy.deepcopy({k: v for k, v in track.items() if k != 'clips'}))
            for clip in track.get('clips', []):
                out = {'trackType': kind, 'track': track['index']}
                out.update({clip_track_state.FIELDS.get(k, k): copy.deepcopy(v)
                            for k, v in clip.items() if k != 'components'})
                order, effects = [], []
                for component in clip.get('components', []):
                    name = clip_track_state.NAMED.get(component.get('component'))
                    if name and name not in out and set(component) == {'component', 'properties'}:
                        out[name] = copy.deepcopy(component['properties'])
                        order.append(name)
                    else:
                        order.append(len(effects))
                        effects.append(copy.deepcopy(component))
                if 'components' in clip:
                    out['component_order'] = order
                if effects:
                    out['effects'] = effects
                clips.append(out)
    return {'sequence': info, 'tracks': tracks, 'clips': clips}


def configure_deepseek_shared_tracks(run_core):
    """Install only inside a dedicated DeepSeek evaluation process."""
    run_core.NEW_GUIDE = SHARED_TRACK_GUIDE
    run_core.base.pack_state = pack_state_with_shared_tracks
    run_core.base.assert_exclusive_inserts = lambda calls, sequence: None
    run_core.base.assert_exclusive_sequence = lambda sequence: None

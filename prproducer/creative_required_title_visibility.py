"""Required content headlines must render as text, never hidden matte providers.

Track Matte suppresses its provider video track in the native renderer. A valid
Text document and opacity therefore do not establish that the title is visible.
There is deliberately no metadata opt-out without a separately verified design.
"""
import math


def _clips(sequence):
    return [(i, clip) for i, track in enumerate(sequence.get('video_tracks', []))
            for clip in track.get('clips', [])]


def _text_documents(clip):
    result = []
    for component in clip.get('components', []):
        if component.get('match_name') != 'AE.ADBE Text':
            continue
        props = [p for p in component.get('properties', []) if p.get('index') == 0]
        if len(props) == 1 and isinstance(props[0].get('value'), dict):
            result.append(props[0]['value'].get('text'))
    return result


def _providers(sequence):
    providers = {}
    for track, clip in _clips(sequence):
        for component in clip.get('components', []):
            if component.get('match_name') != 'AE.ADBE Legacy Key Track Matte':
                continue
            props = [p for p in component.get('properties', []) if p.get('index') == 0]
            if len(props) != 1 or props[0].get('keyframes'):
                raise ValueError('Track Matte provider binding is missing, ambiguous or animated')
            value = props[0].get('value')
            if (props[0].get('value_semantics', 'zero_based_track_index') != 'zero_based_track_index'
                    or type(value) not in (int, float) or not math.isfinite(value)
                    or value != int(value) or not 0 <= value < len(sequence.get('video_tracks', []))):
                raise ValueError('Track Matte provider index has no valid native binding')
            providers.setdefault(int(value), []).append({'consumer_track': track,
                'consumer_clip': clip.get('name'), 'consumer_node_id': clip.get('node_id')})
    return providers


def errors(state, plan):
    """Read actual final state plus the unchanged plan; never mutate either.

    The same check applies to a title's own track and all containing sequence
    tracks through Main. Masks on other tracks remain valid. Pixel QA and other
    acceptance checks still decide contrast, timing and on-screen geometry.
    """
    required = [(scene, asset) for scene in plan.get('sequences', [])
                if scene.get('scene_role') == 'content'
                for asset in scene.get('assets', []) if asset.get('type') == 'text']
    if not required:
        return []
    problems = []
    try:
        sequences = state['project']['sequences']
        main_plan = next(s for s in plan['sequences'] if s['sequence_id'] == plan['final_sequence_id'])
        mains = [s for s in sequences if s.get('name') == main_plan['sequence_name']]
        if len(mains) != 1:
            raise ValueError('planned Main cannot be resolved uniquely')
        main = mains[0]
        provider_map = {id(s): _providers(s) for s in sequences}
        def hierarchy(sequence, seen):
            node = sequence.get('project_item', {}).get('node_id')
            if not node or node in seen:
                raise ValueError('required-title hierarchy has missing IDs or a cycle')
            if sequence is main:
                return
            parents = [(s, i, clip) for s in sequences for i, clip in _clips(s)
                       if clip.get('project_item', {}).get('is_sequence')
                       and clip['project_item'].get('node_id') == node]
            if not parents:
                raise ValueError('required-title scene has no visible path to Main')
            for parent, index, clip in parents:
                if clip.get('disabled'):
                    raise ValueError('required-title parent clip is disabled')
                if index in provider_map[id(parent)]:
                    raise ValueError('containing sequence track '+str(index)+' in '+parent['name']+
                                     ' is a hidden matte provider')
                hierarchy(parent, seen | {node})
        for scene_plan, asset in required:
            sid = scene_plan['sequence_id']; text = asset.get('text_content')
            try:
                scenes = [s for s in sequences if s.get('name') == scene_plan['sequence_name']]
                if len(scenes) != 1 or not isinstance(text, str) or not text:
                    raise ValueError('required title/scene cannot be resolved uniquely')
                scene = scenes[0]
                matches = [(index, clip) for index, clip in _clips(scene) if text in _text_documents(clip)]
                if len(matches) != 1:
                    raise ValueError('required full Text document is missing or duplicated')
                index, clip = matches[0]
                if clip.get('disabled'):
                    raise ValueError('required title clip is disabled')
                if index in provider_map[id(scene)]:
                    raise ValueError('video track '+str(index)+' in '+scene['name']+
                                     ' is a hidden matte provider for '+str(provider_map[id(scene)][index]))
                hierarchy(scene, set())
            except (KeyError, TypeError, ValueError) as exc:
                problems.append(sid+' required title '+repr(text)+': '+str(exc))
    except (KeyError, TypeError, ValueError, StopIteration) as exc:
        problems.append('required title visibility audit failed: '+str(exc))
    return problems

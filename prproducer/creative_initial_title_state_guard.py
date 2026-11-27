"""Fail-closed final-state geometry audit for opt-in initial title ink proofs."""
import math


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _props(component):
    return {p.get('display_name'): p for p in component.get('properties', [])}


def _same(value, expected, tolerance=1e-7):
    if isinstance(expected, list):
        return (isinstance(value, list) and len(value) == len(expected)
                and all(_same(a, b, tolerance) for a, b in zip(value, expected)))
    if type(expected) is bool:
        return value is expected
    return _number(value) and abs(value-expected) <= tolerance


def _identity(component, defaults):
    if len(component.get('properties', [])) != len(_props(component)):
        raise ValueError('duplicate transform properties')
    for name, prop in _props(component).items():
        if name not in defaults or prop.get('keyframes') or not _same(prop.get('value'), defaults[name]):
            raise ValueError('unverified or nonidentity transform property: '+str(name))


def _range(prop, low, high, *, check_interpolation=True):
    values = [prop.get('value')] + [k.get('value') for k in prop.get('keyframes', [])]
    if any(not _number(v) or not low <= v <= high for v in values):
        raise ValueError('effect value outside proven range')
    for key in prop.get('keyframes', []):
        if check_interpolation and key.get('curve', {}).get('interpolation', 0) != 0:
            raise ValueError('effect interpolation has no proven range bound')


MOTION = {'Position': [.5, .5], 'Scale': 100, 'Scale Width': 100, 'Uniform Scale': True,
          'Rotation': 0, 'Anchor Point': [.5, .5], 'Anti-flicker Filter': 0,
          'Crop Left': 0, 'Crop Top': 0, 'Crop Right': 0, 'Crop Bottom': 0,
          'Size Width': 1, 'Size Height': 1}


def _opacity(component):
    props = _props(component)
    if set(props)-{'Opacity', 'Blend Mode'}:
        raise ValueError('unverified opacity property')
    if 'Opacity' in props:
        _range(props['Opacity'], 0, 100)
    # The renderer reads indexed_prop(opacity, 1), default 18 (Normal).
    # A legacy duplicate at index 2 with value 0 is inert metadata.
    for prop in component.get('properties', []):
        if prop.get('display_name') == 'Blend Mode':
            if (prop.get('keyframes') or (prop.get('index'), prop.get('value')) not in [(1, 18), (2, 0)]):
                raise ValueError('non-normal or unverified indexed opacity blend')


def _component(component, *, parent):
    name = component.get('match_name')
    if name == 'AE.ADBE Motion':
        indices = {name: i for i, name in enumerate(MOTION)}
        if any(p.get('index') != indices.get(p.get('display_name')) for p in component.get('properties', [])):
            raise ValueError('Motion property indices differ from native contract')
        _identity(component, MOTION)
    elif name == 'AE.ADBE Opacity':
        _opacity(component)
    elif parent and name == 'AE.ADBE Legacy Key Track Matte':
        props = _props(component)
        if set(props)-{'Matte', 'Composite Using', 'Reverse'} or any(p.get('keyframes') for p in props.values()):
            raise ValueError('unverified parent matte properties')
    elif not parent and name == 'AE.ADBE Gaussian Blur 2':
        props = _props(component)
        if set(props)-{'blurriness', 'blurDimensions', 'repeatEdgePixels'} or 'blurriness' not in props:
            raise ValueError('unverified Gaussian blur properties')
        _range(props['blurriness'], 0, 50)
        if 'blurDimensions' in props:
            _identity({'properties': [props['blurDimensions']]}, {'blurDimensions': 0})
        if 'repeatEdgePixels' in props:
            _identity({'properties': [props['repeatEdgePixels']]}, {'repeatEdgePixels': False})
    elif not parent and name in ('AE.ADBE Crop', 'AE.ADBE Crop 2'):
        props = _props(component)
        if set(props)-{'Left', 'Top', 'Right', 'Bottom', 'Edge Feather', 'left', 'top', 'right', 'bottom', 'edgeFeather'}:
            raise ValueError('unverified crop properties')
        for prop in props.values():
            _range(prop, 0, 100)
    else:
        raise ValueError('unverified final-state component: '+str(name))


def _text(component, row):
    props = _props(component)
    if len(component.get('properties', [])) != 2 or any(p.get('index') != {'Source Text': 0, 'Transform': 1}.get(p.get('display_name')) for p in component.get('properties', [])):
        raise ValueError('Text component indices differ from native contract')
    if set(props) != {'Source Text', 'Transform'} or props['Source Text'].get('keyframes'):
        raise ValueError('final title has unknown or animated text structure')
    doc = props['Source Text'].get('value') or {}
    if set(doc)-{'text', 'alignment', 'leading', 'text_mode', 'text_mode_source', 'style'}:
        raise ValueError('final title has unmeasured document styling')
    if (doc.get('text') != row['text'] or doc.get('alignment') != 'left'
            or doc.get('text_mode') != 'point_text' or doc.get('bounds') or doc.get('style_runs')):
        raise ValueError('final title document differs from measured point text')
    style = doc.get('style') or {}
    def val(name, default=None):
        value = style.get(name, {'value': default})
        if not isinstance(value, dict) or value.get('keyframes'):
            raise ValueError('unverified animated text style')
        return value.get('value')
    if (val('font_name') != row['font'] or val('font_size') != row['font_size']
            or str(val('fill_color')).upper() != row['color'].upper()
            or val('tracking', 0) != 0 or val('fill_visible', True) is not True):
        raise ValueError('final title font, size, color or tracking differs from proof')
    permitted = {'font_name', 'font_size', 'fill_color', 'tracking', 'fill_visible', 'stroke_visible'}
    if set(style)-permitted or val('stroke_visible', False):
        raise ValueError('final title has unmeasured text styling')
    expected = {'Position': row['position'], 'Size Width': row['size'][0], 'Size Height': row['size'][1],
                'Scale': 100, 'Horizontal Scale': 100, 'Uniform Scale': True, 'Rotation': 0,
                'Opacity': 100, 'Anchor Point': [.5, .5], 'Skew': 0, 'Skew Axis': 0}
    transform = _props(props['Transform'])
    indices = {name: i for i, name in enumerate(expected, 2)}
    # Native order: Position, Scale, Horizontal Scale, Uniform Scale,
    # Rotation, Opacity, Anchor Point, Size Width, Size Height.
    indices.update({'Position': 2, 'Scale': 3, 'Horizontal Scale': 4, 'Uniform Scale': 5,
                    'Rotation': 6, 'Opacity': 7, 'Anchor Point': 8, 'Size Width': 9, 'Size Height': 10})
    if len(props['Transform'].get('properties', [])) != len(transform) or any(p.get('index') != indices.get(p.get('display_name')) for p in transform.values()):
        raise ValueError('Text transform indices differ from native contract')
    if not {'Position', 'Size Width', 'Size Height'} <= set(transform):
        raise ValueError('final title geometry missing')
    for name, prop in transform.items():
        if (name not in expected or prop.get('keyframes')
                or not _same(prop.get('value'), expected[name], 1/1920 if name in ('Position', 'Size Width', 'Size Height') else 1e-7)):
            raise ValueError('final title geometry differs from measured ink: '+str(name))
    position = transform['Position']['value']
    size = [transform['Size Width']['value'], transform['Size Height']['value']]
    actual_box = [position[0]-size[0]/2, position[1]-size[1]/2,
                  position[0]+size[0]/2, position[1]+size[1]/2]
    expected_box = row.get('box') or [row['position'][0]-row['size'][0]/2,
        row['position'][1]-row['size'][1]/2, row['position'][0]+row['size'][0]/2,
        row['position'][1]+row['size'][1]/2]
    if any(abs(a-b) > 1/1920 for a, b in zip(actual_box, expected_box)):
        raise ValueError('final title combined position/size drift exceeds proven box tolerance')
    if component.get('v2_geometry', {}).get('anchorPoint', [.5, .5]) != [.5, .5]:
        raise ValueError('final title geometry anchor differs from proof')
    if set(component.get('v2_geometry', {}))-{'anchorPoint'}:
        raise ValueError('final title has unverified geometry metadata')


def _clips(sequence):
    return [c for t in sequence.get('video_tracks', []) for c in t.get('clips', [])]


def _adjustment(clip):
    item = clip.get('project_item') or {}
    return (clip.get('is_adjustment_layer') is True or clip.get('_renderer_pr_adjustment_layer') is True
            or item.get('generated_type') == 'adjustment_layer'
            or (not item.get('is_sequence') and not item.get('media_path')
                and str(item.get('name', clip.get('name', ''))).casefold()
                in ('adjustment layer', 'adjustment_layer', '调整图层')))


def _seconds(clock):
    value = clock.get('seconds') if isinstance(clock, dict) else clock
    if not _number(value):
        raise ValueError('missing actual clip/keyframe clock')
    return value


def _background(clip, title):
    if clip.get('disabled'):
        raise ValueError('proven background is disabled')
    frame = clip.get('frame_size') or {}
    if frame.get('width') != 1920 or frame.get('height') != 1080:
        raise ValueError('proven background logical canvas differs from source measurements')
    for component in clip.get('components', []):
        if component.get('match_name') != 'AE.ADBE Gaussian Blur 2':
            if component.get('match_name') not in ('AE.ADBE Motion', 'AE.ADBE Opacity'):
                raise ValueError('unverified background effect changes source coordinates')
            _component(component, parent=True)
            continue
        props = _props(component)
        if set(props)-{'blurriness', 'blurDimensions', 'repeatEdgePixels'} or 'blurriness' not in props:
            raise ValueError('unverified background blur properties')
        blur = props['blurriness']
        keys = blur.get('keyframes', [])
        if not keys:
            _range(blur, 0, 0)
            continue
        times = [_seconds(k.get('time')) for k in keys]
        if times != sorted(set(times)) or keys[-1].get('value') != 0:
            raise ValueError('background blur has no verified resolved tail')
        resolved = _seconds(clip.get('start')) + times[-1] - _seconds(clip.get('in_point'))
        if resolved > _seconds(title.get('start')) + 1e-6:
            raise ValueError('background blur has not resolved before proven title enters')
        # The native renderer holds the final value after the last keyframe.
        # All animated blur is therefore outside the title's active interval;
        # its earlier easing cannot enlarge the proven title footprint.
        _range(blur, 0, 500, check_interpolation=False)


def errors(state, calls_by_step, steps, plan):
    """Inspect the completed render's actual state, including every path to Main.

    Call provenance locates the newly created clip by its stable native node ID;
    assertions concern final-state components, so later edits cannot hide behind
    the earlier text-step calls. Unflagged plans retain their existing checks.
    """
    proof = plan.get('_initial_title_footprint')
    if not proof:
        return []
    problems = []
    try:
        sequences = state['project']['sequences']
        nodes = [s.get('project_item', {}).get('node_id') for s in sequences]
        if any(not n for n in nodes) or len(set(nodes)) != len(nodes):
            raise ValueError('final sequence identities missing or duplicated')
        main_plan = next(s for s in plan['sequences'] if s['sequence_id'] == plan['final_sequence_id'])
        mains = [s for s in sequences if s.get('name') == main_plan.get('sequence_name', 'Main')]
        if len(mains) != 1:
            raise ValueError('final Main sequence cannot be resolved uniquely')
        main = mains[0]
        def hierarchy(sequence, seen):
            node = sequence['project_item']['node_id']
            if node in seen:
                raise ValueError('final sequence hierarchy contains a cycle')
            if sequence.get('frame_size') != {'width': 1920, 'height': 1080}:
                raise ValueError('final sequence canvas differs from proven canvas')
            if sequence.get('components') or any(t.get('components') for t in sequence.get('video_tracks', [])):
                raise ValueError('unverified sequence or track effects')
            if any(_adjustment(c) for c in _clips(sequence)):
                raise ValueError('unverified adjustment layer on proven title hierarchy')
            if sequence is main:
                return
            parents = [(s, c) for s in sequences for c in _clips(s)
                       if c.get('project_item', {}).get('is_sequence')
                       and c['project_item'].get('node_id') == node]
            if not parents:
                raise ValueError('proven title sequence has no verified path to Main')
            for parent, clip in parents:
                if clip.get('disabled'):
                    raise ValueError('proven title parent clip is disabled')
                for component in clip.get('components', []):
                    _component(component, parent=True)
                hierarchy(parent, seen | {node})
        for sid, row in proof['scenes'].items():
            try:
                indices = [i for i, step in enumerate(steps)
                           if step['sequence_id'] == sid and step['source'].get('type') == 'text']
                if len(indices) != 1:
                    raise ValueError('proof scene must resolve exactly one executed text step')
                calls = calls_by_step.get(indices[0], [])
                inserts = [c for c in calls if c['tool'] in ('insert_text_clip', 'insert_graphic_clip')]
                layers = [c for c in calls if c['tool'] == 'add_graphic_text_layer']
                if len(inserts) != 1 or len(layers) != 1:
                    raise ValueError('proven title insertion or layer identity missing')
                args = inserts[0]['args']; alias = args.get('clipAlias', '')
                sequence_alias = args.get('sequenceAlias', '')
                if (not alias.startswith('clip:') or not sequence_alias.startswith('sequence:')
                        or layers[0]['args'].get('clipAlias') != alias):
                    raise ValueError('proven title native aliases are not bound')
                matches = [(s, c) for s in sequences for c in _clips(s) if c.get('node_id') == alias[5:]]
                if len(matches) != 1:
                    raise ValueError('proven title final clip missing or duplicated')
                sequence, clip = matches[0]
                if sequence['project_item']['node_id'] != sequence_alias[9:] or clip.get('disabled'):
                    raise ValueError('proven title final sequence or enabled state differs')
                if clip.get('frame_size') != {'width': 1920, 'height': 1080}:
                    raise ValueError('final title clip canvas differs from measured canvas')
                backgrounds = [c for c in _clips(sequence)
                               if c.get('project_item', {}).get('media_path') == row['source']]
                if len(backgrounds) != 1:
                    raise ValueError('proven source plate cannot be resolved uniquely in final scene')
                _background(backgrounds[0], clip)
                text = [c for c in clip.get('components', []) if c.get('match_name') == 'AE.ADBE Text']
                if len(text) != 1:
                    raise ValueError('proven title must have exactly one final Text component')
                _text(text[0], row)
                gaussians = 0
                for component in clip.get('components', []):
                    if component is text[0]:
                        continue
                    gaussians += component.get('match_name') == 'AE.ADBE Gaussian Blur 2'
                    _component(component, parent=False)
                if gaussians > 1:
                    raise ValueError('stacked blur exceeds proven envelope')
                hierarchy(sequence, set())
            except (KeyError, TypeError, ValueError, StopIteration) as exc:
                problems.append(sid+': final-state ink guard: '+str(exc))
    except (KeyError, TypeError, ValueError, StopIteration) as exc:
        problems.append('final-state ink guard: '+str(exc))
    return problems

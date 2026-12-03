"""Local-time-only inputs and legality checks for the finale's opening/hold timing."""
import copy
import re

VERSION = 'scene-local-opening-hold-v1'
LATE = re.compile(r'\b(?:in|during|towards?|near|until)\s+(?:the\s+)?(?:latter|second|last|final|closing)'
                  r'\s+(?:half|part|portion|third|section)\b', re.I)
WAIT = re.compile(r'\b(?:after|once|until)\s+(?:the\s+)?(?:backdrop|background|entrance window|'
                  r'opening reveal|reveal completes|reveal ends)\b', re.I)
EXTERNAL = re.compile(r'\b(?:previous|next|following|preceding|other|first|second|third)\s+scene\b|'
                      r'\bmain sequence\b|\bparent timeline\b', re.I)


def finale_elements(assets):
    """(asset_order, element) for the brand group, in stacking order."""
    foregrounds = [a for a in assets if a.get('composition_role') == 'foreground']
    texts = [a for a in assets if a.get('type') == 'text']
    return ([(foregrounds[0]['asset_order'], 'logo')] if foregrounds else []) + \
           [(t['asset_order'], 'brand' if i == 0 else 'tagline') for i, t in enumerate(texts)]


def local_scene_payload(payload):
    """Remove placement advice from provenance, without mutating frozen assets."""
    result = copy.deepcopy(payload)
    removed = {'version': VERSION, 'film_target': result.pop('film_target', None)}
    request = result.get('original_request', {})
    removed['global_user_query'] = request.get('user_query')
    request['user_query'] = ('Plan only this current sequence in its own local time, beginning at zero. '
                             'Use exactly the selected assets and their exact text, following the supplied scene role '
                             'and visual style. Do not schedule this sequence within the whole film.')
    # The acquired inventory/caption carries scene content; a global inventory
    # and original brief belong in provenance rather than local timing decisions.
    if 'asset_inventory' in request:
        removed['asset_inventory'] = request.pop('asset_inventory')
    timing = result.get('scene_timing', {})
    removed['parent_timing'] = {k: v for k, v in timing.items()
                              if k not in ('sequence_id', 'duration_seconds', 'entrance_seconds', 'exit_seconds')}
    result['scene_timing'] = {k: timing[k] for k in
        ('sequence_id', 'duration_seconds', 'entrance_seconds', 'exit_seconds') if k in timing}
    result['scene_timing']['local_start_seconds'] = 0.0
    result['time_reference'] = 'All output timing refers only to this sequence, whose clock starts at zero.'
    removed['temporal_selection_provenance'] = []
    for asset in result['selected_assets']:
        selection = asset.get('prepared_source', {}).get('temporal_selection')
        if not isinstance(selection, dict):
            continue
        discarded = {}
        if 'reason' in selection:
            discarded['reason'] = selection.pop('reason')
        if asset['acquisition']['type'] in ('image', 'text'):
            for key in ('insertion_duration_seconds', 'source_start_seconds', 'source_end_seconds'):
                if key in selection:
                    discarded[key] = selection.pop(key)
            asset['prepared_source']['timing_scope'] = (
                'Static source: no intrinsic playback limit; this sequence plan determines its placement and duration.')
        if discarded:
            removed['temporal_selection_provenance'].append({'asset_order': asset['asset_order'], **discarded})
    return result, removed


# Match an entrance statement about a brand element, rather than treating an
# unrelated atmosphere/background timing clause as the brand's schedule.
BRAND_ENTRANCE = re.compile(
    r"\b(?:logo|emblem|wordmark|brand(?: name| group)?|tagline)\b"
    r"[^.;!?]{0,100}?\b(?:appear\w*|enter\w*|fade\w*\s+in|reveal\w*|form\w*)\b", re.I)


def target_delays_brand(sequence_target):
    for sentence in re.split(r'[.;!?]\s*', sequence_target):
        # Separate a new subject's schedule within a compound sentence. Keep a
        # leading temporal adjunct ("After the backdrop establishes, the logo...")
        # attached to its brand entrance, but not a later bokeh/overlay clause.
        clauses = re.split(r',\s*(?=(?:(?:and|while|then|but)\s+)?(?:the|a|an|its)\b)',
                           sentence, flags=re.I)
        for index, clause in enumerate(clauses):
            if not BRAND_ENTRANCE.search(clause):
                continue
            previous = clauses[index - 1].strip() if index else ''
            if re.match(r'^(?:after|once|until|in|during|towards?|near)\b', previous, re.I):
                clause = previous + ', ' + clause
            if LATE.search(clause) or WAIT.search(clause):
                return True
    return False


def validate_finale_timing(assets, rows, sequence_target=None):
    errors = []
    by_order = {a['asset_order']: a for a in rows}
    for order, element in finale_elements(assets):
        row = by_order.get(order, {})
        for field in ('function', 'temporal_placement', 'spatial_layout', 'clip_relations', 'effect_behavior'):
            if LATE.search(row.get(field, '')) or WAIT.search(row.get(field, '')):
                errors.append(f"Asset {order} {field} introduces a delayed finale entrance; "
                              "time it from the start of this sequence in seconds (e.g. enters at 0.3 s), "
                              "not after the backdrop, the entrance window or a reveal")
        if row and not re.search(r'\b(?:through|to|until)\s+(?:its|the|this sequence.s)\s+end\b|'
                                 r'\bremains?\s+(?:fully\s+)?visible\b|\bholds?\b|\bfor the rest of\b',
                                 row.get('temporal_placement', ''), re.I):
            errors.append(f"Asset {order} (finale {element}): temporal_placement must say "
                          'it stays visible to the end of the sequence')
    if sequence_target is not None:
        if EXTERNAL.search(sequence_target) or target_delays_brand(sequence_target):
            errors.append('sequence_target delays the brand or refers outside the current sequence')
    return errors

"""Restore missing immutable source sequences without replacing edited state."""
import copy
from pathlib import Path


def restore_missing_source_sequences(state, source_assets, rebuild_opaque=False):
    sequences = state.setdefault('project', {}).setdefault('sequences', [])
    known = {(s.get('project_item') or {}).get('node_id'): s for s in sequences}
    candidates = {}
    for sequence in source_assets.get('project', {}).get('sequences') or []:
        node = (sequence.get('project_item') or {}).get('node_id')
        if node:
            candidates.setdefault(node, []).append(sequence)
    donors = {node: values[0] for node, values in candidates.items() if len(values) == 1}
    queue = list(sequences)
    records = []
    for sequence in queue:
        for track in sequence.get('video_tracks') or []:
            for clip in track.get('clips') or []:
                item = clip.get('project_item') or {}
                node = item.get('node_id')
                donor = donors.get(node)
                media = item.get('media_path') or ''
                opaque_cache = (rebuild_opaque and media and Path(media).name == f'sequence-{node}.base.raw.mp4'
                                and {'pipeline','reverse','renders'}.issubset(set(Path(media).parts)))
                if (not donor or (media and not opaque_cache) or clip.get('text_content')
                    or any(c.get('match_name') == 'AE.ADBE Text' for c in clip.get('components') or [])):
                    continue
                if item.get('name') and item['name'] != donor.get('name'):
                    continue
                imported = node not in known
                if imported:
                    source = copy.deepcopy(donor)
                    sequences.append(source)
                    queue.append(source)
                    known[node] = source
                # Source item classification is immutable asset metadata, not a
                # Motion/Opacity/text edit. Keep all parent clip fields intact.
                original_kind = item.get('is_sequence')
                item['is_sequence'] = True
                if imported or original_kind is not True:
                    records.append({'source_node_id': node, 'source_name': donor.get('name'),
                                    'imported_missing_sequence': imported,
                                    'original_is_sequence': original_kind,
                                    'rebuild_opaque_source_cache': bool(opaque_cache),
                                    'consumer_clip': clip.get('name')})
    return records

"""Curated dynamic-mask suites used by the composite transition stage.

A suite is deliberately narrower than a downloaded template pack: every member
shares one visual theme and one original source pack.  A film chooses one suite
and rotates its members, giving variation without changing transition language.
"""

import copy
import json
import sqlite3
import os
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CATALOG = ROOT / 'asset_library' / 'prompts' / 'dynamic_mask_sets_v1.json'
CATALOG_COLUMNS = (
    'sha256', 'name', 'aclass', 'style', 'media_type', 'duration_seconds', 'width', 'height',
    'has_alpha', 'needs_chroma_key', 'mask_pair_of', 'pack_name', 'caption', 'source_path',
    'audio_content_type', 'audio_mood'
)


def load_catalog(path=DEFAULT_CATALOG):
    value = json.loads(Path(path).read_text())
    errors = validate_catalog(value)
    if errors:
        raise ValueError('Invalid dynamic mask set catalog: ' + '; '.join(errors))
    inventory_path = os.environ.get('FILMEDITING_MASK_INVENTORY')
    if inventory_path:
        inventory = json.loads(Path(inventory_path).read_text())
        if inventory.get('status') != 'complete':
            raise ValueError('Mask technical inventory is not complete')
        if inventory.get('catalog_sha256') != hashlib.sha256(Path(path).read_bytes()).hexdigest():
            raise ValueError('Mask technical inventory belongs to another catalog')
        usable = {row['sha256'] for row in inventory['members'] if row.get('usable')}
        filtered = []
        for suite in value['sets']:
            members = [m for m in suite['members'] if m['sha256'] in usable]
            if len(members) >= 2:
                filtered.append({**suite, 'members': members})
        if not filtered:
            raise ValueError('No mask suite has two technically usable distinct transitions')
        value = {**value, 'sets': filtered, 'technical_inventory': inventory_path}
    return value


def validate_catalog(value):
    errors = []
    if not isinstance(value, dict) or not isinstance(value.get('sets'), list):
        return ['catalog must contain a sets list']
    seen_sets, seen_members = set(), set()
    for row in value['sets']:
        if not isinstance(row, dict):
            errors.append('every set must be an object')
            continue
        set_id = row.get('set_id')
        if not set_id or set_id in seen_sets:
            errors.append(f'duplicate or missing set_id {set_id!r}')
        seen_sets.add(set_id)
        theme, pack = row.get('theme'), row.get('source_pack_id')
        if not isinstance(theme, str) or not theme.strip():
            errors.append(f'{set_id}: one non-empty theme is required')
        if not isinstance(pack, str) or not pack.strip():
            errors.append(f'{set_id}: one source pack is required')
        members = row.get('members')
        if not isinstance(members, list) or len(members) < 2:
            errors.append(f'{set_id}: at least two mask members are required')
            continue
        local = set()
        for member in members:
            sha = member.get('sha256') if isinstance(member, dict) else None
            if not isinstance(sha, str) or len(sha) != 64:
                errors.append(f'{set_id}: every member needs a sha256')
                continue
            if sha in local or sha in seen_members:
                errors.append(f'{set_id}: duplicate member {sha}')
            local.add(sha); seen_members.add(sha)
            member_pack = member.get('source_pack_id', pack)
            if member_pack != pack:
                errors.append(f'{set_id}: every member must come from source pack {pack}')
    return errors


def set_options(catalog):
    return [{'set_id': row['set_id'], 'theme': row['theme'], 'style_tags': row.get('style_tags', [])}
            for row in catalog['sets']]


def allocate_members(catalog, set_id, count):
    if count < 0:
        raise ValueError('count must be non-negative')
    try:
        suite = next(row for row in catalog['sets'] if row['set_id'] == set_id)
    except StopIteration as exc:
        raise ValueError(f'Unknown dynamic mask set {set_id!r}') from exc
    members = suite['members']
    if count > len(members):
        raise ValueError(f'Dynamic mask set {set_id!r} has {len(members)} members for {count} cuts')
    out = []
    for member in members[:count]:
        value = copy.deepcopy(member)
        value.update(set_id=set_id, theme=suite['theme'], source_pack_id=suite['source_pack_id'],
                     pack_name=suite.get('pack_name'))
        out.append(value)
    return out


def members_of(catalog, set_id):
    """Return every member of one curated suite with suite metadata attached."""
    try:
        suite = next(row for row in catalog['sets'] if row['set_id'] == set_id)
    except StopIteration as exc:
        raise ValueError(f'Unknown dynamic mask set {set_id!r}') from exc
    out = []
    for member in suite['members']:
        value = copy.deepcopy(member)
        value.update(set_id=set_id, theme=suite['theme'], source_pack_id=suite['source_pack_id'],
                     pack_name=suite.get('pack_name'))
        out.append(value)
    return out


def candidates_for_cut(item, used_sha256):
    """Only successful earlier cuts consume variants; planned reservations do not."""
    assigned = item['_mask_member']
    return ([assigned] if assigned['sha256'] not in used_sha256 else []) + [
        m for m in item.get('_mask_suite_members', ())
        if m['sha256'] != assigned['sha256'] and m['sha256'] not in used_sha256]


def seed_exact_candidate(item, db, member):
    """Restrict a transition item to its assigned catalog member."""
    uri = f'file:{Path(db)}?mode=ro'
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    try:
        columns = ','.join(CATALOG_COLUMNS)
        row = con.execute(f'SELECT {columns} FROM assets WHERE sha256=?', (member['sha256'],)).fetchone()
    finally:
        con.close()
    if row is None:
        raise ValueError(f"Curated mask {member['sha256']} is absent from {db}")
    candidate = dict(row)
    item['_fulfillment'] = {
        'mode': 'retrieve', 'query': item['query'], 'asset_class': 'mask',
        'local': [candidate], 'stock': [], 'curated_mask_set': member['set_id'],
        'curated_mask_member': member['sha256']
    }
    return item


def seed_suite_candidates(item, db, members):
    """Restrict a transition item to ordered candidates from one curated suite.

    The first member remains the planned variant.  Additional members are a
    same-theme fallback only; the generic effect retrieval path must never be
    entered for curated masks.
    """
    if not members:
        raise ValueError('A curated mask item needs at least one suite member')
    set_ids = {member['set_id'] for member in members}
    packs = {member['source_pack_id'] for member in members}
    if len(set_ids) != 1 or len(packs) != 1:
        raise ValueError('Curated mask candidates must belong to one set and one source pack')
    uri = f'file:{Path(db)}?mode=ro'
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    try:
        columns = ','.join(CATALOG_COLUMNS)
        rows = []
        for member in members:
            row = con.execute(f'SELECT {columns} FROM assets WHERE sha256=?',
                              (member['sha256'],)).fetchone()
            if row is not None:
                rows.append(dict(row))
    finally:
        con.close()
    if not rows:
        raise ValueError(f"Curated mask suite {next(iter(set_ids))!r} is absent from {db}")
    item['_fulfillment'] = {
        'mode': 'retrieve', 'query': item['query'], 'asset_class': 'mask',
        'local': rows, 'stock': [], 'curated_mask_set': next(iter(set_ids)),
        'curated_mask_pack': next(iter(packs)),
        'curated_mask_members': [row['sha256'] for row in rows],
    }
    return item

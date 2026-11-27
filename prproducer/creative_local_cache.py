"""Opt-in, byte-preserving local cache for the AssetCollector smoke workflow."""
from prp_config import alias_path, is_shared_path
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3


def cached_source(path):
    """Keep source identities in plans; decode a local byte-identical copy."""
    path = alias_path(path)
    root = os.environ.get('FILMEDITING_LOCAL_CACHE')
    media = {'.mp4', '.mov', '.m4v', '.webm', '.mkv', '.avi', '.mpg', '.mpeg',
             '.gif', '.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff',
             '.psd', '.svg', '.wav', '.mp3', '.m4a', '.aac', '.flac', '.ogg',
             '.opus', '.aif', '.aiff', '.wma', '.exr', '.dpx', '.tga'}
    if not root or not is_shared_path(path) or path.suffix.lower() not in media:
        return path
    return materialize_source(path, Path(root) / 'sources')


def materialize_source(path, root):
    path, root = Path(path), Path(root)
    root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(str(path).encode()).hexdigest()
    target = root / (key + path.suffix)
    record = root / (key + '.json')
    with (root / (key + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_file() and record.is_file():
            value = json.loads(record.read_text())
            if value['source'] != str(path) or value['size'] != target.stat().st_size:
                raise ValueError('Local source-cache identity/size mismatch')
            # A retry may overwrite a candidate at the same path. Reuse only
            # the same source version, while retaining frozen copies if removed.
            if not path.is_file():
                return target
            current = path.stat()
            if (value['size'], value.get('source_mtime_ns'), value.get('source_ctime_ns')) == (
                    current.st_size, current.st_mtime_ns, current.st_ctime_ns):
                return target
        if not path.is_file():
            return path
        partial = target.with_suffix(target.suffix + '.partial')
        digest = hashlib.sha256()
        before = path.stat()
        print('Cache source copy:', path.name, before.st_size, 'bytes', flush=True)
        with path.open('rb') as source, partial.open('wb') as dest:
            for chunk in iter(lambda: source.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
                dest.write(chunk)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError('Source changed while copying; cached file not committed')
        if partial.stat().st_size != before.st_size:
            raise ValueError('Incomplete source-cache copy')
        partial.replace(target)
        value = {'source': str(path), 'local': str(target), 'size': before.st_size,
                 'source_mtime_ns': before.st_mtime_ns,
                 'source_ctime_ns': before.st_ctime_ns, 'sha256': digest.hexdigest()}
        temporary = record.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
        temporary.replace(record)
        return target


def snapshot_database(source, directory):
    """SQLite backup handles WAL consistently; cache cannot silently change ranking data."""
    source, directory = Path(source), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / 'catalog_v2.sqlite'
    proof = directory / 'catalog_snapshot.json'
    with (directory / 'catalog.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists() and proof.exists():
            if json.loads(proof.read_text())['source'] != str(source):
                raise ValueError('Database cache belongs to a different catalog')
            return target
        partial = directory / 'catalog_v2.sqlite.partial'
        sidecars = [Path(str(source) + suffix) for suffix in ('-wal', '-journal')]
        before = source.stat()
        method = 'sqlite_online_backup'
        if not any(p.exists() for p in sidecars):
            # A frozen catalog can be read sequentially instead of hundreds of
            # thousands of network-backed SQLite page reads.
            with source.open('rb') as src, partial.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            after = source.stat()
            if ((before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
                    or partial.stat().st_size != before.st_size
                    or any(p.exists() for p in sidecars)):
                raise ValueError('Catalog changed while copying; refusing inconsistent snapshot')
            method = 'frozen_file_copy_no_wal_or_journal'
        else:
            with sqlite3.connect(source.as_uri() + '?mode=ro', uri=True) as src:
                with sqlite3.connect(partial) as dst:
                    src.backup(dst, pages=8192)
        with sqlite3.connect(partial) as dst:
            if dst.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise ValueError('Local catalog backup failed quick_check')
            count = dst.execute('SELECT count(*) FROM assets').fetchone()[0]
        partial.replace(target)
        proof.write_text(json.dumps({'source': str(source), 'local': str(target),
            'rows': count, 'backup': method, 'quick_check': 'ok'}, indent=2))
        return target

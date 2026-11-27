import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from prproducer.creative_local_cache import cached_source, materialize_source, snapshot_database


class LocalCacheTest(unittest.TestCase):
    def test_replaced_source_refreshes_cached_bytes(self):
        for content in (b'new longer media', b'NEW'):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as t:
                root = Path(t); source = root / 'source.mov'
                source.write_bytes(b'old')
                target = materialize_source(source, root / 'cache')
                time.sleep(0.02)  # Separate filesystem timestamp ticks.
                source.write_bytes(content)
                self.assertEqual(materialize_source(source, root / 'cache'), target)
                self.assertEqual(target.read_bytes(), content)

    def test_same_size_change_with_restored_mtime_refreshes_cache(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); source = root / 'source.mov'
            source.write_bytes(b'old')
            target = materialize_source(source, root / 'cache')
            before = source.stat()
            time.sleep(0.02)
            source.write_bytes(b'NEW')
            os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertNotEqual(source.stat().st_ctime_ns, before.st_ctime_ns)
            materialize_source(source, root / 'cache')
            self.assertEqual(target.read_bytes(), b'NEW')

    def test_unchanged_source_is_not_read_again(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); source = root / 'source.mov'
            source.write_bytes(b'original')
            target = materialize_source(source, root / 'cache')
            original_open = Path.open
            def guarded_open(path, *args, **kwargs):
                if path == source:
                    self.fail('Unchanged source should only require metadata checks')
                return original_open(path, *args, **kwargs)
            with patch.object(Path, 'open', guarded_open):
                self.assertEqual(materialize_source(source, root / 'cache'), target)

    def test_legacy_record_is_refreshed_when_source_exists(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); source = root / 'source.mov'
            source.write_bytes(b'original')
            materialize_source(source, root / 'cache')
            record = next((root / 'cache').glob('*.json'))
            value = json.loads(record.read_text())
            value.pop('source_ctime_ns', None)
            record.write_text(json.dumps(value))
            materialize_source(source, root / 'cache')
            self.assertEqual(json.loads(record.read_text())['source_ctime_ns'], source.stat().st_ctime_ns)

    def test_source_cache_does_not_relocate_python_entrypoints(self):
        source = '/repo/asset_library/image_matting.py'
        with patch.dict('os.environ', {'FILMEDITING_LOCAL_CACHE': '/data/media-cache'}), \
                patch('prproducer.creative_local_cache.materialize_source') as copy:
            self.assertEqual(cached_source(source), Path(source))
            copy.assert_not_called()

    def test_local_copy_preserves_bytes_and_frozen_source_identity(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); source = root / 'source.mov'
            content = b'original media bytes' * 10000
            source.write_bytes(content)
            target = materialize_source(source, root / 'cache')
            self.assertEqual(target.read_bytes(), content)
            record = json.loads(next((root / 'cache').glob('*.json')).read_text())
            self.assertEqual(record['source'], str(source))
            self.assertEqual(record['sha256'], hashlib.sha256(content).hexdigest())
            # A batch reuses the same frozen copy; it does not reread the network source.
            source.unlink()
            self.assertEqual(materialize_source(source, root / 'cache'), target)

    def test_missing_candidate_still_returns_unavailable_original(self):
        with tempfile.TemporaryDirectory() as t:
            missing = Path(t) / 'absent.mp4'
            self.assertEqual(materialize_source(missing, Path(t) / 'cache'), missing)

    def test_cache_is_opt_in_and_local_paths_are_unchanged(self):
        with patch.dict('os.environ', {}, clear=True):
            self.assertEqual(cached_source('/data/example.mov'), Path('/data/example.mov'))
        with patch.dict('os.environ', {'FILMEDITING_LOCAL_CACHE': '/data/cache'}):
            self.assertEqual(cached_source('/data/work/source.mov'), Path('/data/work/source.mov'))

    def test_sqlite_snapshot_preserves_data_and_fts_order(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); source = root / 'catalog.sqlite'
            with sqlite3.connect(source) as db:
                db.execute('PRAGMA journal_mode=WAL')
                db.execute('CREATE TABLE assets(id INTEGER PRIMARY KEY, caption TEXT)')
                db.execute('CREATE VIRTUAL TABLE assets_fts USING fts5(caption)')
                db.executemany('INSERT INTO assets(caption) VALUES (?)', [('gold logo',), ('gold tree',)])
                db.executemany('INSERT INTO assets_fts(caption) VALUES (?)', [('gold logo',), ('gold tree',)])
                db.commit()
                expected = db.execute("SELECT rowid FROM assets_fts WHERE assets_fts MATCH 'gold' ORDER BY bm25(assets_fts)").fetchall()
                local = snapshot_database(source, root / 'cache')
            with sqlite3.connect(local) as db:
                self.assertEqual(db.execute('SELECT count(*) FROM assets').fetchone()[0], 2)
                actual = db.execute("SELECT rowid FROM assets_fts WHERE assets_fts MATCH 'gold' ORDER BY bm25(assets_fts)").fetchall()
            self.assertEqual(expected, actual)
            self.assertEqual(snapshot_database(source, root / 'cache'), local)

    def test_frozen_catalog_snapshot_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); source = root / 'catalog.sqlite'
            with sqlite3.connect(source) as db:
                db.execute('CREATE TABLE assets(id INTEGER PRIMARY KEY)')
                db.execute('INSERT INTO assets VALUES (7)')
            before = source.read_bytes()
            local = snapshot_database(source, root / 'cache')
            self.assertEqual(local.read_bytes(), before)
            proof = json.loads((root / 'cache/catalog_snapshot.json').read_text())
            self.assertEqual(proof['backup'], 'frozen_file_copy_no_wal_or_journal')


if __name__ == '__main__':
    unittest.main()

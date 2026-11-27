import json
import tempfile
import unittest
from pathlib import Path
from prproducer.creative_prepared_checkpoint import load_checkpoint


class PreparedCheckpointTests(unittest.TestCase):
    def test_frozen_media_is_used_and_query_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            media = root / 'source.mp4'
            media.write_bytes(b'fixture')
            (root / 'planner_request.json').write_text(json.dumps({'user_query': 'query'}))
            (root / 'plan.json').write_text(json.dumps({'case_id': 'comp_01'}))
            (root / 'prepared.json').write_text(json.dumps({'prepared': {'0': {'path': str(media), 'caption': 'frozen'}}}))
            marker = root / 'assets_ready.json'
            marker.write_text(json.dumps({'phase': 'assets_prepared', 'plan': str(root/'plan.json'),
                                          'prepared_assets': str(root/'prepared.json')}))
            _, prepared, _ = load_checkpoint(marker, 'query')
            self.assertEqual(prepared[0]['caption'], 'frozen')
            with self.assertRaisesRegex(ValueError, 'query differs'):
                load_checkpoint(marker, 'another query')
            media.unlink()
            with self.assertRaises(FileNotFoundError):
                load_checkpoint(marker, 'query')


if __name__ == '__main__':
    unittest.main()

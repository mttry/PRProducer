import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from render_premiere_state_with_ffmpeg import PremiereRenderer


class TransparentCompanionTests(unittest.TestCase):
    def test_preview_never_used_in_place_of_alpha(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r = PremiereRenderer.__new__(PremiereRenderer)
            r.nested_render_root = root
            r.nested_prerenders = {}
            r.args = SimpleNamespace(prefer_decoded_internal_titles=False)
            seq = {'project_item': {'node_id': 'abc'}}
            preview = root / 'sequence-abc.base.raw.mp4'
            preview.write_bytes(b'original')
            self.assertEqual(r.nested_prerender(seq), preview)
            preview.with_name(preview.name + '.transparency.json').write_text(
                json.dumps({'preview_only_background': True}))
            with self.assertRaises(FileNotFoundError):
                r.nested_prerender(seq)
            alpha = preview.with_suffix('.alpha.mov')
            alpha.write_bytes(b'alpha')
            self.assertEqual(r.nested_prerender(seq), alpha)
            self.assertEqual(r.nested_prerenders['abc'], str(alpha))


if __name__ == '__main__':
    unittest.main()

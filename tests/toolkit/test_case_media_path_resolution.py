from pathlib import Path
import tempfile
import unittest

from case_media_path_resolution import resolve_migrated_media
from motion_array_dataset import remap_legacy_absolute_path, resolve_source_asset


class MediaPathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def put(self, relative, content=b'media'):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def resolve(self, source, cid, old):
        return remap_legacy_absolute_path(old, case_id=cid,
            case_dir=self.root / source / (cid + '_training_dataset'),
            download_dir=self.root / (source + '_download') / cid)

    def test_shared_stock(self):
        path = self.put('assets/stock_packs/a/videos/file.mp4')
        self.assertEqual(self.resolve('motion_array', '123',
            '/Users/mac/data/assets/stock_packs/a/videos/file.mp4'), path)
        self.assertEqual(self.resolve('motion_array', '123',
            '/Users/mac/filmedit-workspace/pr_process_tool/motionarray/assets/stock_packs/a/videos/file.mp4'), path)

    def test_storyblocks_singular_and_slug(self):
        cid = 'storyblock-7064470-qe7l3yq2vq-c23bbc8cff'
        path = self.put('storyblock_download/7064470-qe7l3yq2vq/extracted/Assets/v.mp4')
        self.assertEqual(self.resolve('storyblocks', cid,
            f'/Users/mac/download/storyblock/{cid}/extracted/Assets/v.mp4'), path)

    def test_prmuban_extra_extracted_level(self):
        cid = 'prmuban-electric-logo-reveal-220974-b0edc28b59'
        path = self.put('prmuban_download/Electric Logo Reveal 220974/extracted/Electric Logo Reveal 220974/Premiere Pro/1.mov')
        self.assertEqual(self.resolve('prmuban', cid,
            f'/Users/mac/{cid}/extracted/Premiere Pro/1.mov'), path)

    def test_different_duplicate_names_not_guessed(self):
        cid = 'prmuban-electric-logo-reveal-220974-b0edc28b59'
        self.put('prmuban_download/Electric Logo Reveal 220974/extracted/a/1.mov', b'a')
        self.put('prmuban_download/Electric-logo-reveal-220974/extracted/b/1.mov', b'b')
        self.assertIsNone(resolve_migrated_media(f'/Users/{cid}/1.mov', case_id=cid,
            case_dir=self.root / 'prmuban' / (cid + '_training_dataset'),
            download_dir=self.root / 'prmuban_download' / cid))

    def test_identical_duplicate_names(self):
        cid = 'prmuban-electric-logo-reveal-220974-b0edc28b59'
        a = self.put('prmuban_download/Electric Logo Reveal 220974/extracted/a/1.mov')
        b = self.put('prmuban_download/Electric-logo-reveal-220974/extracted/b/1.mov')
        self.assertIn(self.resolve('prmuban', cid, f'/Users/{cid}/1.mov'), [a, b])

    def test_preserved_relative_path_disambiguates_orientation(self):
        cid = 'prmuban-demo-abcdef1234'
        self.put('prmuban_download/Demo/extracted/vertical/1.mov', b'v')
        landscape = self.put('prmuban_download/Demo/extracted/landscape/1.mov', b'l')
        self.assertEqual(self.resolve('prmuban', cid,
            f'/Users/{cid}/extracted/landscape/1.mov'), landscape)

    def test_legacy_zip_cyrillic_filename(self):
        actual = self.put('motion_array_download/160292/extracted/Footages/bgc\u00df.mov')
        self.assertEqual(self.resolve('motion_array', '160292',
            '/Users/160292/extracted/Footages/bgc\u0441.mov'), actual)

    def test_render_never_uses_other_case(self):
        self.put('motion_array/456_training_dataset/pipeline/reverse/renders/sequence-abc.base.raw.mp4')
        path = self.resolve('motion_array', '123',
            '/Users/123_training_dataset/pipeline/reverse/renders/sequence-abc.base.raw.mp4')
        self.assertFalse(path.exists())

    def test_unindexed_canonical_render(self):
        path = self.put('motion_array/123_training_dataset/pipeline/reverse/renders/sequence-abc.base.raw.mp4')
        case = self.root / 'motion_array/123_training_dataset'
        resolved = resolve_source_asset({'kind': 'sequence_render', 'sequenceAlias': 'sequence:abc'},
            case_id='123', case_dir=case, reverse_dir=case / 'pipeline/reverse',
            download_dir=self.root / 'motion_array_download/123', source_render_by_sequence={})
        self.assertEqual(resolved['resolvedRenderVideoPath'], str(path))


if __name__ == '__main__':
    unittest.main()

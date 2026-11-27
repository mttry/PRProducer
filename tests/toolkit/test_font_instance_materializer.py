import tempfile
import unittest
from pathlib import Path

from PIL import ImageFont
from fontTools.ttLib import TTCollection, TTFont

from font_instance_materializer import materialize_font
from geometric_tool_call_converter_v2 import TextMeasurer
from renderer_font_resolver import FontResolver, file_faces, match_face


SOURCE = Path(__file__).resolve().parent / 'pr_gt_font_bundle/fonts/Oxanium_wght_.ttf'


class FontInstanceTests(unittest.TestCase):
    def test_named_instance_is_static_and_has_selected_metrics(self):
        with tempfile.TemporaryDirectory() as root:
            path = materialize_font(SOURCE, 7 << 16, cache_root=root)
            with TTFont(path) as font:
                self.assertNotIn('fvar', font)
                self.assertEqual(font['OS/2'].usWeightClass, 800)
                self.assertEqual(font['name'].getDebugName(6), 'OxaniumRoman-ExtraBold')
            expected = ImageFont.truetype(str(SOURCE), 100, index=7 << 16)
            actual = ImageFont.truetype(path, 100)
            base = ImageFont.truetype(str(SOURCE), 100)
            self.assertEqual(actual.getbbox('NEW YEAR'), expected.getbbox('NEW YEAR'))
            actual_mask, expected_mask = actual.getmask('NEW YEAR'), expected.getmask('NEW YEAR')
            self.assertEqual(actual_mask.size, expected_mask.size)
            # Static instancing rounds contours to font design units. Permit
            # sub-one-level average antialias variation, not a different weight.
            mean_alpha_error = sum(abs(a-b) for a,b in zip(bytes(actual_mask),bytes(expected_mask))) / len(bytes(actual_mask))
            self.assertLess(mean_alpha_error, 0.25)
            self.assertNotEqual(actual.getbbox('NEW YEAR'), base.getbbox('NEW YEAR'))
            self.assertEqual(actual.getname()[1], 'ExtraBold')
            resolver = FontResolver(root)
            self.assertEqual(resolver.resolve('OxaniumRoman-ExtraBold')['path'], path)
            mtime = Path(path).stat().st_mtime_ns
            self.assertEqual(materialize_font(SOURCE, 7 << 16, cache_root=root), path)
            self.assertEqual(Path(path).stat().st_mtime_ns, mtime)

    def test_explicit_coordinates_override_named_instance(self):
        with tempfile.TemporaryDirectory() as root:
            bold = materialize_font(SOURCE, 7 << 16, cache_root=root)
            light = materialize_font(SOURCE, 7 << 16, 'wght=300', cache_root=root)
            self.assertNotEqual(bold, light)
            with TTFont(light) as font:
                self.assertNotIn('fvar', font)
                self.assertEqual(font['OS/2'].usWeightClass, 300)
                self.assertEqual(font['name'].getDebugName(17), 'Light')
            with self.assertRaisesRegex(ValueError, 'out of range'):
                materialize_font(SOURCE, 999 << 16, cache_root=root)
            with self.assertRaisesRegex(ValueError, 'unknown variation axis'):
                materialize_font(SOURCE, 0, 'fake=300', cache_root=root)

    def test_default_face_is_unchanged(self):
        self.assertEqual(materialize_font(SOURCE), str(SOURCE))

    def test_missing_instance_postscript_name_uses_selected_style_not_base_style(self):
        with tempfile.TemporaryDirectory() as root:
            source = str(Path(root) / 'variable.ttf')
            with TTFont(SOURCE) as font:
                font['fvar'].instances[6].postscriptNameID = 0xFFFF
                font.save(source)
            selected = materialize_font(source, 7 << 16, cache_root=Path(root) / 'cache')
            with TTFont(selected) as font:
                self.assertEqual(font['name'].getDebugName(6), 'Oxanium-ExtraBold')
                self.assertEqual(font['OS/2'].usWeightClass, 800)

    def test_collection_face_is_extracted_as_face_zero(self):
        with tempfile.TemporaryDirectory() as root:
            collection = TTCollection()
            collection.fonts = [TTFont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),
                                TTFont('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')]
            source = str(Path(root) / 'faces.ttc')
            try:
                collection.save(source)
            finally:
                collection.close()
            selected = materialize_font(source, 1, cache_root=Path(root) / 'cache')
            with TTFont(selected) as font:
                self.assertEqual(font['name'].getDebugName(6), 'DejaVuSans-Bold')
            self.assertEqual(ImageFont.truetype(selected, 100).getbbox('NEW YEAR'),
                             ImageFont.truetype(source, 100, index=1).getbbox('NEW YEAR'))

    def test_converter_export_measurement_and_fresh_resolver_agree(self):
        measurer = TextMeasurer()
        document = measurer.prepare_document({
            'text': 'NEW YEAR', 'fontName': 'Oxanium-ExtraBold', 'fontSize': 100})
        self.assertEqual(document['fontName'], 'OxaniumRoman-ExtraBold')
        self.assertEqual(document['fontSize'], 100)
        path = measurer.font_path(document['fontName'])
        stat = Path(path).stat()
        self.assertEqual(file_faces(path, stat.st_mtime_ns, stat.st_size)[0]['postscript'][0],
                         document['fontName'])
        self.assertEqual(measurer.measure(document)['fontPath'], path)
        self.assertEqual(FontResolver().resolve(document['fontName'])['path'], path)

    def test_generated_cache_does_not_introduce_new_exact_family_aliases(self):
        face = dict(postscript=['OxaniumRoman-ExtraBold'], full=['Oxanium ExtraBold'],
                    families=['Oxanium'], styles=['ExtraBold'], path='instance.ttf',
                    materialized_instance=True)
        self.assertIsNone(match_face('Oxanium-ExtraBold', [face]))
        self.assertEqual(match_face('OxaniumRoman-ExtraBold', [face]), face)


if __name__ == '__main__':
    unittest.main()

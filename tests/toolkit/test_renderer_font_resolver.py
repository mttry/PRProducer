import unittest
from renderer_font_resolver import match_face, records, FontResolver


class FontFaceTests(unittest.TestCase):
    def setUp(self):
        self.faces = records(
            'Example,Example Black\tBlack,Regular\tExample Black\tExample-Black\t/black.ttf\t0\n'
            'Example\tRegular\tExample Regular\tExample-Regular\t/regular.ttf\t0\n'
            'Example\tBold Italic\tExample Bold Italic\tExample-BoldItalic\t/bolditalic.ttf\t0\n'
        )

    def test_family_does_not_pick_secondary_regular_label_of_black(self):
        self.assertEqual(match_face('Example', self.faces)['path'], '/regular.ttf')

    def test_postscript_fullname_and_family_style(self):
        for name in ['Example-BoldItalic', 'Example Bold Italic', 'example_bold_italic']:
            self.assertEqual(match_face(name, self.faces)['path'], '/bolditalic.ttf')

    def test_missing_style_is_not_exact_match(self):
        self.assertIsNone(match_face('Example-SemiBold', self.faces))
        self.assertIsNone(match_face('Exam', self.faces))

    def test_variable_summary_with_blank_style_is_not_regular(self):
        summary = records('Example\t\tExample Thin Italic\t\t/variable.ttf\t0\n')
        self.assertEqual(match_face('Example', summary + self.faces)['path'], '/regular.ttf')

    def test_case_font_version_has_priority(self):
        local = dict(self.faces[1], path='/case/regular.ttf')
        self.assertEqual(match_face('Example-Regular', [local] + self.faces)['path'], '/case/regular.ttf')

    def test_nonzero_collection_face_not_claimed_as_face_zero(self):
        self.assertEqual(records('Example\tBold\tExample Bold\tExample-Bold\t/a.ttc\t1\n'), [])

    def test_explicit_legacy_postscript_aliases(self):
        faces = records(
            'Expressway\tRegular\tExpressway Regular\tExpressway-Regular\t/expressway.otf\t0\n'
            'Coolvetica\tRegular\tCoolvetica Regular\tCoolvetica-Regular\t/coolvetica.otf\t0\n'
            'Dancing Script\tRegular\tDancing Script Regular\tDancingScript-Regular\t/dancing.ttf\t0\n'
        )
        expected = {
            'ExpresswayRg-Regular': '/expressway.otf',
            'CoolveticaRg-Regular': '/coolvetica.otf',
            'DancingScriptOT': '/dancing.ttf',
        }
        for requested, path in expected.items():
            face = match_face(requested, faces)
            self.assertEqual(face['path'], path)
            self.assertEqual(face['compatibility_alias']['requested'], requested)

    def test_real_montserrat_weights(self):
        resolver = FontResolver()
        for request, filename in [('Montserrat', 'Montserrat-Regular.ttf'),
                                  ('Montserrat-Bold', 'Montserrat-Bold.ttf'),
                                  ('Montserrat SemiBold Italic', 'Montserrat-SemiBoldItalic.ttf')]:
            face = resolver.resolve(request)
            self.assertIsNotNone(face)
            self.assertIn(filename.removesuffix('.ttf'), face['postscript'])


if __name__ == '__main__':
    unittest.main()

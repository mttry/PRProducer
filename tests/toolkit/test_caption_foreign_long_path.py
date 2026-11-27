import tempfile
import unittest
from pathlib import Path

from semantic_case_annotation.pipeline import resolve_source_path


class ForeignLongPathTest(unittest.TestCase):
    def test_long_windows_path_resolves_by_existing_index(self):
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            local = case / 'Placeholder1-HD.jpg'
            local.write_bytes(b'local media')
            foreign = 'E:\\' + ('long-directory\\' * 30) + local.name
            result, warnings = resolve_source_path(
                case, {local.name.lower(): [local]}, local.name, foreign)
            self.assertEqual(result, local)
            self.assertEqual(warnings, [])

    def test_foreign_missing_is_reported(self):
        result, warnings = resolve_source_path(
            Path('/case'), {}, 'missing.jpg', 'E:\\' + ('long\\' * 100) + 'missing.jpg')
        self.assertIsNone(result)
        self.assertEqual(warnings, ['source_asset_missing:missing.jpg'])


if __name__ == '__main__':
    unittest.main()

from pathlib import Path
import tempfile
import unittest

from case_media_path_resolution import resolve_migrated_media


class ExtraSeparatorTest(unittest.TestCase):
    def test_exact_subdirectory_wins_over_different_same_name_asset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = root / 'motion_array/1_training_dataset'
            download = root / 'motion_array_download/1'
            expected = download / 'extracted/selected/video.mov'
            other = download / 'extracted/other/video.mov'
            for path, content in [(expected, b'first'), (other, b'other')]:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            resolved = resolve_migrated_media('/Users/old/1/extracted//selected/video.mov',
                case_id='1', case_dir=case, download_dir=download)
            self.assertEqual(resolved, expected.resolve())
            ambiguous = resolve_migrated_media('/Users/old/1/extracted//absent/video.mov',
                case_id='1', case_dir=case, download_dir=download)
            self.assertIsNone(ambiguous)

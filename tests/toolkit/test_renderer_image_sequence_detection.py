"""A numbered still must not be mistaken for an image sequence."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
import render_premiere_state_with_ffmpeg as r


class ImageSequenceDetectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.renderer = object.__new__(r.PremiereRenderer)
        self.renderer.detected_image_sequences = {}
        self.renderer._project_media_basenames = set()
        self.renderer.warn = Mock()

    def tearDown(self):
        self.temp.cleanup()

    def make(self, names):
        for name in names:
            (self.root / name).write_bytes(b'')

    def test_reference_to_a_later_file_is_a_single_still(self):
        """Shot_11.png beside Shot_01..Shot_12.png is one of twelve placeholders."""
        self.make('Shot_%02d.png' % i for i in range(1, 13))
        self.assertIsNone(self.renderer.detect_image_sequence(self.root / 'Shot_11.png'))
        self.assertEqual(self.renderer.detected_image_sequences, {})

    def test_reference_to_the_first_file_is_a_sequence(self):
        self.make('frame_%03d.png' % i for i in range(1, 25))
        found = self.renderer.detect_image_sequence(self.root / 'frame_001.png')
        self.assertEqual(found, (str(self.root / 'frame_%03d.png'), 1, 24))

    def test_a_sequence_starting_above_one_is_still_detected(self):
        self.make('frame_%03d.png' % i for i in range(7, 20))
        found = self.renderer.detect_image_sequence(self.root / 'frame_007.png')
        self.assertEqual(found, (str(self.root / 'frame_%03d.png'), 7, 13))

    def test_separately_imported_stills_stay_stills(self):
        self.make('Replace_%02d.png' % i for i in range(1, 5))
        self.renderer._project_media_basenames = {
            'replace_01.png', 'replace_02.png', 'replace_03.png'}
        self.assertIsNone(self.renderer.detect_image_sequence(self.root / 'Replace_01.png'))


if __name__ == '__main__':
    unittest.main()

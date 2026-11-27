import copy
import unittest
import tempfile
from pathlib import Path
from PIL import Image

from prproducer.source_time_compat import intersect_insert_source_times, normalize_insert_source_times


class SourceTimeCompatibilityTests(unittest.TestCase):
    def test_static_image_repair_and_keyframes_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'flower.png'
            Image.new('RGBA', (2, 2)).save(path)
            calls = self.call(3599.9964, 3598.0044)
            calls[0]['args'].update(startTimeSeconds=1.001, endTimeSeconds=9.009)
            calls.append({'tool': 'set_clip_opacity', 'args': {'opacity': {
                'timeSeconds': [3599.9964, 3608.0044], 'values': [0, 100]}}})
            original = copy.deepcopy(calls)
            result, changes = normalize_insert_source_times(calls, 'image', path)
            self.assertEqual(calls, original)
            self.assertAlmostEqual(result[0]['args']['sourceOutSeconds'], 3608.0044)
            self.assertEqual(result[0]['args']['startTimeSeconds'], 1.001)
            self.assertEqual(result[1], calls[1])
            self.assertEqual(len(changes), 1)
            # A positive but conflicting source duration also yields to timeline end.
            calls[0]['args']['sourceOutSeconds'] = 3600.9964
            result, _ = normalize_insert_source_times(calls, 'image', path)
            self.assertAlmostEqual(result[0]['args']['sourceOutSeconds'], 3608.0044)

    def test_timed_valid_source_wins_and_invalid_source_falls_back(self):
        calls = self.call(1, 5)
        calls[0]['args']['endTimeSeconds'] = 12
        result, _ = normalize_insert_source_times(calls, 'video')
        self.assertEqual(result[0]['args']['endTimeSeconds'], 6)
        calls[0]['args']['sourceOutSeconds'] = 0
        result, _ = normalize_insert_source_times(calls, 'video')
        self.assertEqual(result[0]['args']['sourceOutSeconds'], 11)
        result, _ = intersect_insert_source_times(result, 7)
        self.assertEqual(result[0]['args']['sourceOutSeconds'], 7)
        self.assertEqual(result[0]['args']['endTimeSeconds'], 8)

    def test_invalid_both_rejected(self):
        with self.assertRaises(ValueError):
            normalize_insert_source_times(self.call(5, 2), 'audio')

    def test_nonfinite_source_out_uses_valid_timeline(self):
        for value in (None, float('nan'), float('inf')):
            calls = self.call(0, 4)
            calls[0]['args']['sourceOutSeconds'] = value
            result, _ = normalize_insert_source_times(calls, 'audio')
            self.assertEqual(result[0]['args']['sourceOutSeconds'], 4)

    def test_animated_image_not_treated_as_static(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'animation.png'
            Image.new('RGBA', (2, 2), 'red').save(path, save_all=True,
                append_images=[Image.new('RGBA', (2, 2), 'blue')], duration=100)
            with self.assertRaisesRegex(ValueError, 'Animated source'):
                normalize_insert_source_times(self.call(0, 6), 'image', path)

    def test_numbered_frames_not_treated_as_static(self):
        with self.assertRaisesRegex(ValueError, 'Image sequence'):
            normalize_insert_source_times(self.call(0, 6), 'image_sequence')

    def test_selected_single_frame_does_not_infer_sequence_from_siblings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'Grain_00000.png'
            Image.new('RGBA', (2, 2)).save(path)
            Image.new('RGBA', (2, 2)).save(path.with_name('Grain_00001.png'))
            result, _ = normalize_insert_source_times(self.call(0, 6), 'image', path)
            self.assertEqual(result[0]['args']['sourceOutSeconds'], 6)

    def test_unrelated_numbered_images_remain_static(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / '10.png'
            Image.new('RGBA', (2, 2)).save(path)
            Image.new('RGBA', (2, 2)).save(path.with_name('11.png'))
            result, _ = normalize_insert_source_times(self.call(0, 6), 'image', path)
            self.assertEqual(result[0]['args']['sourceOutSeconds'], 6)

    def test_text_untouched(self):
        calls = self.call(3, 2)
        result, changes = normalize_insert_source_times(calls, 'text')
        self.assertEqual(result, calls)
        self.assertFalse(changes)

    def call(self, start, end, **extra):
        return [{'tool': 'create_clip_from_project_item', 'args': {
            'startTimeSeconds': 2, 'endTimeSeconds': 2 + end - start,
            'sourceInSeconds': start, 'sourceOutSeconds': end, **extra}}]

    def test_source_out_clamped_and_original_preserved(self):
        calls = self.call(0, 10)
        before = copy.deepcopy(calls)
        result, changes = intersect_insert_source_times(calls, 6.3667)
        self.assertEqual(calls, before)
        self.assertEqual(result[0]['args']['sourceOutSeconds'], 6.3667)
        self.assertAlmostEqual(result[0]['args']['endTimeSeconds'], 8.3667)
        self.assertEqual(len(changes), 1)

    def test_valid_interval_unchanged(self):
        calls = self.call(1, 5)
        result, changes = intersect_insert_source_times(calls, 6)
        self.assertEqual(result, calls)
        self.assertFalse(changes)

    def test_negative_source_in_and_duration_form(self):
        result, _ = intersect_insert_source_times(self.call(-2, 10, durationSeconds=12), 6)
        self.assertEqual(result[0]['args']['sourceInSeconds'], 0)
        self.assertEqual(result[0]['args']['durationSeconds'], 6)
        self.assertEqual(result[0]['args']['endTimeSeconds'], 8)

    def test_empty_intersection_rejected(self):
        for start, end in ((7, 10), (-4, -1), (3, 3), (5, 2)):
            with self.assertRaises(ValueError):
                intersect_insert_source_times(self.call(start, end), 6)

    def test_effects_and_text_not_modified(self):
        calls = [{'tool': 'set_clip_opacity', 'args': {
            'opacity': {'timeSeconds': [0, 10], 'values': [100, 0]}}},
            {'tool': 'insert_graphic_clip', 'args': {'durationSeconds': 10}}]
        result, changes = intersect_insert_source_times(calls, 6)
        self.assertEqual(result, calls)
        self.assertFalse(changes)


if __name__ == '__main__':
    unittest.main()

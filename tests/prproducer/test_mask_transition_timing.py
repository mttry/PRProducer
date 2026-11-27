import unittest
import copy
import tempfile
import subprocess
from pathlib import Path
from unittest.mock import patch

from prproducer import creative_composite as comp
from prproducer import creative_mask_timing as timing


def candidate(index, score, start, end):
    return {'candidate_index': index, 'overall_score': score, 'acceptable': True,
            'motion': {'reveal_start_seconds': start, 'reveal_end_seconds': end,
                       'persists_after_end': True, 'static': False}}


class MaskTimingTest(unittest.TestCase):
    def test_overlap_independent_of_source_length(self):
        self.assertEqual(comp.cut_overlap({'mechanism': 'mask_reveal'}, {'duration_seconds': 2.4}), .6)
        self.assertEqual(comp.cut_overlap({'mechanism': 'crossfade'}), .5)

    def test_native_candidates_preferred_and_close_scores_use_deadline(self):
        report = timing.choose_candidate([candidate(0, 10, .1, 1.1),
                                         candidate(1, 8, .1, .45), candidate(2, 7.5, .1, .58)])
        self.assertEqual(report['selected_index'], 2)
        self.assertEqual(report['mode'], 'native')

    def test_large_score_gap_wins_over_duration(self):
        report = timing.choose_candidate([candidate(0, 9, .1, .45), candidate(1, 7, .1, .58)])
        self.assertEqual(report['selected_index'], 0)

    def test_trimmed_leading_hold_counts_towards_deadline(self):
        report = timing.choose_candidate([candidate(0, 8, 3.0, 3.58)])
        self.assertFalse(report['candidates'][0]['eligible'])
        self.assertEqual(report['mode'], 'retime')
        self.assertLessEqual(report['target_reveal_end_rel'], .6)

    def test_speedup_and_slowdown_bounds(self):
        report = timing.choose_candidate([candidate(0, 9, .1, .15)])
        self.assertIsNone(report['selected_index'])
        report = timing.choose_candidate([candidate(0, 9, .1, .9)])
        self.assertEqual(report['mode'], 'retime')
        self.assertAlmostEqual(report['speed_factor'], 1.6)

    def test_long_reveal_keeps_highest_score_and_caps_speed_with_tail_crop(self):
        # The best candidate needs 2.9362x without cropping. Keep the existing
        # ranking, but retain its final 1 s of reveal and play that at 2x.
        report = timing.choose_candidate([candidate(0, 9, .1, 1.5681),
                                          candidate(1, 8.5, .1, .8917)])
        self.assertEqual(report['selected_index'], 0)
        self.assertEqual(report['mode'], 'retime')
        self.assertEqual(report['speed_factor'], 2)
        self.assertAlmostEqual(report['target_reveal_end_rel'], .6)

    def test_incomplete_reveal_is_not_selected(self):
        row = candidate(0, 9, .1, None)
        self.assertIsNone(timing.choose_candidate([row])['selected_index'])

    def test_mask_interval_caps_to_scene_and_rejects_late_reveal(self):
        self.assertEqual(timing.mask_duration(7, 4, .5), 4)
        self.assertEqual(timing.mask_duration(.8, 4, .5), .8)
        with self.assertRaises(ValueError):
            timing.mask_duration(1, 4, .7)
        with self.assertRaises(ValueError):
            timing.mask_duration(1, .3, .5)

    def test_finale_reading_floor_is_not_silently_shortened(self):
        scene = {'sequence_id': 'end', 'scene_role': 'finale', 'assets': [
            {'asset_order': 1, 'type': 'text', 'text_content': 'Hello', 'composition_role': 'text'}]}
        with self.assertRaises(ValueError):
            comp.scene_durations(scene, {'duration_seconds': 3.0, 'entrance_seconds': .6,
                                         'exit_seconds': 0})

    def test_review_records_measurements_and_native_selection(self):
        decision = {'selected_index': 0, 'candidates': [
            {'candidate_index': 0, 'overall_score': 9, 'acceptable': True},
            {'candidate_index': 1, 'overall_score': 7, 'acceptable': True}]}
        evidence = [{'path': str(i), 'metadata': {'alpha_validation': {'matte_motion':
                    candidate(i, 0, .1, end)['motion']}}} for i, end in enumerate([1.0, .5])]
        report = timing.apply_review_policy(decision, evidence)
        self.assertEqual(decision['selected_index'], 1)
        self.assertEqual(report['mode'], 'native')
        self.assertEqual(len(report['candidates']), 2)

    def test_reused_failed_mask_has_receipt_for_each_cut(self):
        import json
        rows = [dict(type='video', asset_class='mask', query='same mask', _cut=i,
                     _fulfillment={'mode': 'retrieve', 'local': []}) for i in (1, 2)]
        plan = {'case_id': 'test', 'final_sequence_id': 'main', 'sequences': [
            {'sequence_id': 'main', 'assets': []}]}
        def external_review(shell, assets, *args, **kwargs):
            # Stand in only for the external VLM; exercise real fallback/receipt handling.
            (assets.parent / 'asset_selection.json').write_text(json.dumps([
                {'decision': {'mask_timing': {'H': .6, 'candidates': [], 'selected_index': None}}}]))
            raise ValueError('No feasible reviewed mask')
        with tempfile.TemporaryDirectory() as tmp, patch(
                'prproducer.creative_visual_selection.select_visual_assets', external_review):
            _, fallbacks = comp.acquire_transition_items(plan, rows, {}, Path(tmp), 'unused', {}, 1920, 1080)
            self.assertEqual(set(fallbacks), {1, 2})
            self.assertTrue((Path(tmp) / 'transition_assets/cut2/mask_timing.json').is_file())

    def test_retime_preserves_tail_and_actual_reveal_deadline(self):
        from asset_library.alpha_validation import require_effect_compositing
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            source = work / 'mask.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                            'color=white:s=160x90:r=30:d=1.2', '-vf', 'fade=t=out:st=0.1:d=0.8',
                            '-c:v', 'libx264', '-threads', '1', str(source)], check=True)
            decision = {'overlay_suitable': True, 'blend_mode': 'normal',
                        'compositing_reason': 'Full-frame grayscale reveal'}
            validation = require_effect_compositing(source, 'video', work / 'validate', decision, mask=True)
            item = {'_fulfillment': {'result': {'caption': 'White to black reveal',
                    'compositing_decision': copy.deepcopy(validation['compositing'])},
                    'alpha_validation': validation}}
            value = comp.finish_handoff_mask(item, {'path': str(source), 'duration_seconds': 1.2}, work, {})
            self.assertLessEqual(value['reveal_end_rel'], .6)
            self.assertLessEqual(value['retime_speed_factor'], 2)
            self.assertGreaterEqual(value['duration_seconds'] - value['reveal_end_rel'], .2)
            self.assertTrue(item['_fulfillment']['alpha_validation']['compositing']['matte_persists_after_end'])

    def test_retime_timecoded_matte_does_not_extend_container_duration(self):
        # Stock mattes carry Apple timecode. Copying that track through VFR
        # retiming can inflate a subsecond reveal into a minute-long file.
        from asset_library.alpha_validation import require_effect_compositing
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            source = work / 'timecoded.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                            'color=white:s=160x90:r=60:d=1.2', '-vf', 'fade=t=out:st=0.1:d=0.8',
                            '-c:v', 'libx264', '-threads', '1', '-timecode', '00:00:00:00',
                            str(source)], check=True)
            result = comp.retime_matte(source, .6, work, reveal_start=.1, reveal_end=.9)
            self.assertLess(comp.media_seconds(result), 1.0)
            from asset_library.alpha_validation import signal_profile, residual_profile
            profile = signal_profile(result, 'video', 'luma')
            residual = residual_profile(result, 'luma', True, [t for t, _ in profile])
            self.assertEqual(len(residual), len(profile))
            validation = require_effect_compositing(result, 'video', work / 'validate',
                {'overlay_suitable': True, 'blend_mode': 'normal',
                 'compositing_reason': 'Full-frame grayscale reveal'}, mask=True)
            self.assertEqual(validation['pixel_samples'], len(profile) * 160 * 90)
            self.assertLessEqual(validation['matte_motion']['reveal_end_seconds'], .6)

    def test_long_reveal_crop_preserves_opening_and_complete_spatial_reveal(self):
        from asset_library.alpha_validation import require_effect_compositing
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            source = work / 'long_spatial_wipe.mp4'
            # White-to-black spatial wipe: .1 s head, 2 s reveal, .5 s tail.
            signal = 'if(lt(X/W,clip((T-0.1)/2,0,1)),0,255)'
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                            'color=white:s=160x90:r=30:d=2.6', '-vf',
                            f"format=rgb24,geq=r='{signal}':g='{signal}':b='{signal}'",
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-threads', '1',
                            str(source)], check=True)
            decision = {'overlay_suitable': True, 'blend_mode': 'normal',
                        'compositing_reason': 'Full-frame spatial wipe'}
            validation = require_effect_compositing(source, 'video', work / 'validate', decision, mask=True)
            item = {'_fulfillment': {'result': {'caption': 'Left-to-right wipe',
                    'compositing_decision': copy.deepcopy(validation['compositing'])},
                    'alpha_validation': validation}}
            try:
                value = comp.finish_handoff_mask(item, {'path': str(source), 'duration_seconds': 2.6}, work, {})
            except ValueError as error:
                self.fail(f'Long reveal should be cropped at 2x instead of rejected: {error}')
            self.assertEqual(value['retime_speed_factor'], 2)
            self.assertLessEqual(value['reveal_end_rel'], .6)
            self.assertGreaterEqual(value['duration_seconds'] - value['reveal_end_rel'], .2)
            motion = item['_fulfillment']['alpha_validation']['matte_motion']
            self.assertTrue(motion['reverse'])
            self.assertTrue(motion['persists_after_end'])
            self.assertGreaterEqual(motion['reveal_end_seconds'] - motion['reveal_start_seconds'], .35)

            def frame(t):
                return subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(value['path']),
                    '-ss', str(t), '-frames:v', '1', '-vf', 'format=gray', '-f', 'rawvideo', '-'], timeout=30)

            opening, middle, ending = frame(0), frame(.2), frame(.7)
            self.assertEqual(len(opening), 160 * 90)
            self.assertGreater(min(opening), 245)
            # Distinguish retaining the latter reveal from speeding the whole
            # motion beyond the cap: already >45% open at .2 s, not ~20%.
            self.assertGreater(sum(v < 10 for v in middle) / len(middle), .45)
            self.assertLess(max(ending), 10)

import copy
import unittest
from pathlib import Path

from affine_tool_fold import matrix, point
from ffmpeg_online_rl_env import RenderablePremiereState
from render_premiere_state_with_ffmpeg import PremiereRenderer
import v2_geometry_execution as v2


def curve(times, values, **extra):
    return {'timeSeconds': times, 'values': values, 'interpolation': 'bezier',
            'inVelocity': 0, 'outVelocity': 0, **extra}


class FakeMeasurer:
    """Ink 200x50 px, 40 px above the baseline, starting 5 px right of the origin."""
    def measure(self, document):
        return {'widthPixels': 200.0, 'heightPixels': 50.0,
                'inkBoundsFromBaseline': [5.0, -40.0, 205.0, 10.0]}


class SizeAndPlanTests(unittest.TestCase):
    def test_legacy_args_are_not_v2(self):
        self.assertFalse(v2.is_v2({'position': [.5, .5], 'scale': 80}))
        self.assertTrue(v2.is_v2({'keyframesByProperty': {'size': [{'timeSeconds': 0, 'value': [1, 1]}]}}))

    def test_vector_axis_and_static_sizes_split(self):
        width, height = v2.split_size(curve([0, 1], [[.2, .3], [.4, .6]]))
        self.assertEqual((width['values'], height['values']), ([.2, .4], [.3, .6]))
        self.assertEqual(v2.split_size([.5, curve([0, 1], [.1, .2])])[0], .5)

    def test_export_rounding_restores_whole_uniform_scale(self):
        # 0.3281/0.46875 and 0.3889/0.5556 are a four-decimal export of 70%.
        args = v2.scale_args([0.3281, 0.3889], v2.reference_factors(
            {'referenceSize': [0.46875, 0.5555555555555556]}))
        self.assertEqual(args, {'scale': 70.0, 'uniformScale': True})

    def test_still_constant_axis_curve_becomes_static(self):
        args = v2.scale_args(curve([0, 1], [[.5, .5], [.5, 1.0]]), (100, 100), 'scaleHeight', 'scaleWidth')
        self.assertEqual(args['scaleWidth'], 50.0)
        self.assertEqual(args['scaleHeight']['values'], [50.0, 100.0])

    def test_flat_motion_size_waits_for_renderer_reference(self):
        plan = v2.plan('set_clip_motion', {'position': [.3, .4], 'anchorPoint': [.5, .5],
                                           'size': [.25, .5], 'rotation': 15, 'opacity': 50})
        self.assertEqual(plan['size'], [.25, .5])
        self.assertNotIn('scale', plan['motion'])
        self.assertEqual(plan['transforms'], [v2.opacity_transform(50)])

    def test_layouts_map_to_transform_then_motion(self):
        plan = v2.plan('set_clip_motion', {'layouts': [
            {'position': [.45, .5], 'anchorPoint': [.5, .5], 'size': [.5, .5], 'referenceSize': [.5, .5],
             'positionSpace': 'source', 'rotation': 20, 'skew': 5},
            {'position': [.5, .5], 'anchorPoint': [.5, .5], 'size': [.25, .25], 'referenceSize': [.5, .5],
             'positionSpace': 'canvas'}]})
        self.assertEqual(plan['transforms'], [{'anchorPoint': [.5, .5], 'position': [.45, .5], 'skew': 5,
                                               'rotation': 20, 'scaleHeight': 100.0, 'scaleWidth': 100.0}])
        self.assertEqual(plan['motion'], {'position': [.5, .5], 'anchorPoint': [.5, .5],
                                          'scale': 50.0, 'uniformScale': True})
        self.assertIsNone(plan['size'])

    def test_skew_on_flat_motion_is_reported_not_dropped(self):
        plan = v2.plan('set_clip_motion', {'position': [.5, .5], 'size': [1, 1], 'skew': 10})
        self.assertEqual(plan['unsupported'], ['set_clip_motion.skew'])

    def test_staged_text_recentering_keeps_composition(self):
        canvas = [1920, 1080]
        text = {'position': [0.0, -0.03], 'anchorPoint': [.5, .5], 'size': [.3, .05],
                'referenceSize': [.3, .05], 'positionSpace': 'canvas'}
        outer = {'position': [.5, .5], 'anchorPoint': [0.0, 0.0], 'size': [1.4, 1.4],
                 'referenceSize': [1, 1], 'positionSpace': 'canvas'}
        plan = v2.plan('add_graphic_text_layer', {'layouts': [copy.deepcopy(text), copy.deepcopy(outer)]})
        center = [plan['text']['position'][i] * canvas[i] for i in (0, 1)]
        self.assertEqual([round(c / canvas[i], 6) for i, c in enumerate(center)], [.5, .5])

        def place(motion, local):
            return point(matrix('set_clip_motion', {**motion, 'scale': 140, 'uniformScale': True},
                                canvas, canvas), [local[i] * canvas[i] for i in (0, 1)])
        original = place({'position': [.5, .5], 'anchorPoint': [0, 0]}, text['position'])
        moved = place(plan['motion'], plan['text']['position'])
        self.assertAlmostEqual(original[0], moved[0], places=6)
        self.assertAlmostEqual(original[1], moved[1], places=6)


class LegacyTextTests(unittest.TestCase):
    doc = {'text': 'Hi', 'fontName': 'X', 'fontSize': 100, 'alignment': 'left', 'textMode': 'point_text'}

    def test_render_fit_uses_width_limit_and_centers_shorter_ink(self):
        # 200x50 ink inside a 100x200 box: maximum uniform scale is 50%.
        legacy, _ = v2.legacy_text_transform(self.doc, position=[.5, .5],
            anchor=[.5, .5], size=[.1, .4], canvas=(1000, 500),
            measurer=FakeMeasurer(), baseline_origin=False, fit_to_box=True)
        self.assertEqual(legacy['scale'], 50.0)
        self.assertEqual(legacy['horizontalScale'], 50.0)
        self.assertAlmostEqual(legacy['position'][0] * 1000 + 52.5, 500)
        self.assertAlmostEqual(legacy['position'][1] * 500 + 12.5, 250)

    def test_render_fit_uses_height_limit_without_stretching(self):
        legacy, _ = v2.legacy_text_transform(self.doc, position=[.5, .5],
            anchor=[.5, .5], size=[.4, .1], canvas=(1000, 500),
            measurer=FakeMeasurer(), baseline_origin=False, fit_to_box=True)
        self.assertEqual(legacy['scale'], 100.0)
        self.assertAlmostEqual(legacy['position'][0] * 1000 + 105, 500)
        self.assertAlmostEqual(legacy['position'][1] * 500 + 25, 250)

    def test_render_fit_preserves_noncentral_anchor_and_baseline(self):
        legacy, _ = v2.legacy_text_transform(self.doc, position=[.2, .3],
            anchor=[0, 0], size=[.1, .4], canvas=(1000, 500),
            measurer=FakeMeasurer(), baseline_origin=True, fit_to_box=True)
        # Bbox center is (250,250); ink top 237.5; baseline is 20px below top.
        self.assertAlmostEqual(legacy['position'][0] * 1000 + 52.5, 250)
        self.assertAlmostEqual(legacy['position'][1] * 500, 257.5)

    def test_render_fit_multiline_respects_height_limit(self):
        legacy, _ = v2.legacy_text_transform({**self.doc, 'text': 'Hi\nHi'},
            position=[.5, .5], anchor=[.5, .5], size=[.8, .02],
            canvas=(1000, 500), measurer=FakeMeasurer(),
            baseline_origin=False, fit_to_box=True)
        self.assertEqual(legacy['scale'], 20.0)

    def test_ink_center_lands_on_v2_position(self):
        legacy, notes = v2.legacy_text_transform(self.doc, position=[.5, .5], anchor=[.5, .5],
            size=[400 / 1000, 100 / 500], canvas=(1000, 500), measurer=FakeMeasurer(), baseline_origin=False)
        self.assertEqual((legacy['scale'], legacy['horizontalScale'], legacy['anchorPoint']), (200.0, 200.0, [0.0, 0.0]))
        # Origin x: ink spans origin+10..origin+410 at 200%; its center is at 500 px.
        self.assertAlmostEqual(legacy['position'][0] * 1000 + 210, 500)
        # Top-of-ink drawing: the 100 px tall box starts 50 px above the center.
        self.assertAlmostEqual(legacy['position'][1] * 500, 200)
        self.assertEqual(notes, [])

    def test_vector_group_text_uses_first_baseline(self):
        legacy, _ = v2.legacy_text_transform(self.doc, position=[.5, .5], anchor=[.5, .5],
            size=[.4, .2], canvas=(1000, 500), measurer=FakeMeasurer(), baseline_origin=True)
        self.assertAlmostEqual(legacy['position'][1] * 500, 200 + 80)

    def test_box_text_uses_frame_and_reports_assumed_scale(self):
        legacy, notes = v2.legacy_text_transform({**self.doc, 'alignment': 'center', 'textMode': 'box_text'},
            position=curve([0, 1], [[.5, .5], [.6, .5]]), anchor=[.5, .5], size=[.4, .2],
            canvas=(1000, 500), measurer=FakeMeasurer(), baseline_origin=False)
        self.assertEqual(legacy['position']['values'], [[.5, .4], [.6, .4]])
        self.assertEqual(notes, ['box_text_scale_assumed_100'])


class StateWriterTests(unittest.TestCase):
    def state(self):
        item = {'node_id': 'm', 'name': 'm.png', 'media_path': '/x/m.png', 'is_sequence': False}
        return RenderablePremiereState({'project': {'root_item': {'node_id': 'r', 'children': [item]},
            'sequences': [{'name': 'S', 'project_item': {'node_id': 's'}, 'frame_size': {'width': 1920, 'height': 1080},
                           'video_tracks': [], 'audio_tracks': []}]}}, empty=False)

    def insert(self, state):
        self.assertTrue(state.apply_call({'tool': 'create_clip_from_project_item', 'args': {
            'clipAlias': 'clip:c', 'projectItemAlias': 'project-item:m', 'sourceOutSeconds': 1}},
            default_sequence='sequence:s'))

    def test_flat_motion_keeps_size_properties_and_counts_one_call(self):
        state = self.state()
        self.insert(state)
        self.assertTrue(state.apply_call({'tool': 'set_clip_motion', 'args': {
            'clipAlias': 'clip:c', 'position': [.3, .4], 'size': curve([0, 1], [[.2, .2], [.4, .4]])}}))
        motion = state.clips_by_alias['clip:c']['components'][0]
        by_index = {p['index']: p for p in motion['properties']}
        self.assertEqual((by_index[1]['value'], by_index[11]['display_name']), (100, 'Size Width'))
        self.assertEqual([k['value'] for k in by_index[12]['keyframes']], [.2, .4])
        self.assertEqual(state.applied_counts, {'create_clip_from_project_item': 1, 'set_clip_motion': 1})

    def test_layouts_write_named_transform_components_before_motion(self):
        state = self.state()
        self.insert(state)
        stage = {'position': [.5, .5], 'anchorPoint': [.5, .5], 'size': [1, 1], 'referenceSize': [1, 1],
                 'positionSpace': 'source'}
        self.assertTrue(state.apply_call({'tool': 'set_clip_motion', 'args': {'clipAlias': 'clip:c', 'layouts': [
            stage, {**stage, 'rotation': 30}, {**stage, 'positionSpace': 'canvas', 'size': [.5, .5]}]}}))
        components = state.clips_by_alias['clip:c']['components']
        self.assertEqual([c['match_name'] for c in components],
                         ['AE.ADBE Geometry2', 'AE.ADBE Geometry2', 'AE.ADBE Motion'])
        self.assertEqual(components[1]['component_alias'], 'component:clip:c:v2-layout:1')
        self.assertEqual({p['display_name']: p['value'] for p in components[2]['properties']}['Scale'], 50.0)

    def test_invalid_deferred_motion_size_is_ignored_without_partial_mutation(self):
        for size in (100, {}, [1], {'timeSeconds': [0], 'values': [1]},
                     {'timeSeconds': [0, .6673, 1.001], 'interpolation': 'bezier'}):
            with self.subTest(size=size):
                state = self.state()
                self.insert(state)
                before = copy.deepcopy(state.clips_by_alias['clip:c'])
                self.assertFalse(state.apply_call({'tool': 'set_clip_motion', 'args': {
                    'clipAlias': 'clip:c', 'position': [.2, .3], 'size': size}}))
                self.assertEqual(state.clips_by_alias['clip:c'], before)
                self.assertEqual(state.ignored_counts['set_clip_motion'], 1)
                self.assertIn('invalid_v2_geometry', state.ignored_reasons[-1]['reason'])

    def test_invalid_text_size_is_ignored_before_inserting_component(self):
        state = self.state()
        self.insert(state)
        before = copy.deepcopy(state.clips_by_alias['clip:c'])
        self.assertFalse(state.apply_call({'tool': 'add_graphic_text_layer', 'args': {
            'clipAlias': 'clip:c', 'textDocument': {'text': 'Hello', 'fontSize': 50},
            'position': [.5, .5], 'size': 100}}))
        self.assertEqual(state.clips_by_alias['clip:c'], before)
        self.assertIn('invalid_v2_geometry', state.ignored_reasons[-1]['reason'])

    def test_renderer_contains_text_without_changing_scoring_geometry(self):
        state = self.state()
        self.insert(state)
        self.assertTrue(state.apply_call({'tool': 'add_graphic_text_layer', 'args': {
            'clipAlias': 'clip:c', 'textDocument': LegacyTextTests.doc,
            'position': [.5, .5], 'anchorPoint': [.5, .5], 'size': [.1, .4]}}))
        source_clip = state.clips_by_alias['clip:c']
        seq = {'frame_size': {'width': 1000, 'height': 500}}
        # Same normalization is reused by scoring; retain its legacy inverse.
        for scoring, expected_scale in ((False, 50.0), (True, 400.0)):
            clip = copy.deepcopy(source_clip)
            clip['frame_size'] = seq['frame_size']
            item = next(c for c in clip['components'] if c['match_name'] == 'AE.ADBE Text')
            transform = item['properties'][1]
            renderer = object.__new__(PremiereRenderer)
            renderer._v2_text_measurer = FakeMeasurer()
            renderer.media_root = Path('.')
            renderer.v2_premiere_text_origin = scoring
            renderer.warn = lambda *args, **kwargs: None
            renderer.normalize_v2_text(clip, seq, item, transform, 'test')
            props = {p['index']: p['value'] for p in transform['properties']}
            self.assertEqual(props[3], expected_scale)


if __name__ == '__main__':
    unittest.main()

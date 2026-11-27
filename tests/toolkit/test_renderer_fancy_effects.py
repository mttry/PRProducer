"""Pixel tests execute the emitted FFmpeg graphs, not just string assertions."""
import shutil
import subprocess
import unittest
from types import SimpleNamespace

import numpy as np

from render_premiere_state_with_ffmpeg import PremiereRenderer, SUPPORTED_COMPONENTS
from renderer_legacy_effects import normalize_legacy_effects


def renderer():
    r = object.__new__(PremiereRenderer)
    r.args = SimpleNamespace(fps=10)
    r.proxy_scale = 1
    r.warnings, r.effect_usage = [], []
    r._warning_keys, r._effect_usage_keys = set(), set()
    return r


def component(name, values):
    return {'match_name': 'AE.ADBE ' + name, 'properties': [
        dict(index=i, **({'keyframes': v} if isinstance(v, list) and v and isinstance(v[0], dict) else {'value': v}))
        for i, v in enumerate(values)]}


def keys(values, times=None):
    times = times or [i / 10 for i in range(len(values))]
    return [{'time': {'seconds': t}, 'value': v, 'curve': {'interpolation': 0}}
            for t, v in zip(times, values)]


def render(r, source, name, comp, frames=10):
    filters = [source + '[src]']
    fn = getattr(r, 'apply_' + name)
    extra = (frames / r.args.fps,) if name == 'echo' else ()
    out = fn('src', comp, filters, 'test', 'test', 0, *extra)
    result = subprocess.run(['ffmpeg', '-v', 'error', '-filter_complex_threads', '1',
        '-filter_complex', ';'.join(filters), '-map', '[' + out + ']',
        '-frames:v', str(frames), '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'],
        capture_output=True, timeout=30)
    if result.returncode:
        raise AssertionError(result.stderr.decode()[-4000:])
    return np.frombuffer(result.stdout, np.uint8).reshape(-1, 32, 64, 4)


BAR = "nullsrc=s=64x32:r=10:d=1,format=rgba,geq=r=255:g=0:b=0:a='255*between(X,4+30*T,7+30*T)*between(Y,8,23)'"
RECT = "nullsrc=s=64x32:r=10:d=1,format=rgba,geq=r=255:g=0:b=0:a='255*between(X,8,55)*between(Y,4,27)'"


@unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg required')
class FancyEffectsTest(unittest.TestCase):
    def test_roughen_zero_is_identity(self):
        r = renderer(); graph = []
        self.assertEqual(r.apply_roughen_edges('src', component('Roughen Edges', [0, 0]), graph, 't', 't', 0), 'src')
        self.assertEqual(graph, [])

    def test_roughen_animates_alpha_and_recovers_zero_border(self):
        comp = component('Roughen Edges', [0, keys([12, 0], [0, .9]), 1, 1, 100, 0, [0, 0], 2, 0, 1, 0])
        pixels = render(renderer(), RECT, 'roughen_edges', comp)
        self.assertLess(pixels[0, :, :, 3].sum(), pixels[-1, :, :, 3].sum())
        self.assertEqual(pixels[-1, :, :, 3].sum(), 48 * 24 * 255)
        self.assertTrue(np.all(pixels[:, :4, :, 3] == 0))
        np.testing.assert_array_equal(pixels[..., 0], 255)

    def test_roughen_is_deterministic_and_seed_changes_edges(self):
        def run(seed):
            return render(renderer(), RECT, 'roughen_edges', component('Roughen Edges', [0, 12, 1, 1, 30, 0, [0, 0], 2, 90, 1, seed]))
        a = run(0)
        np.testing.assert_array_equal(a, run(0))
        self.assertFalse(np.array_equal(a, run(4)))

    def test_all_roughen_styles_render(self):
        for kind in range(8):
            with self.subTest(kind=kind):
                p = render(renderer(), RECT, 'roughen_edges', component('Roughen Edges', [kind, 8, 1, 1, 50, 0, [0, 0], 2, 0, 1, 0, '#00FF00']))
                self.assertEqual(len(p), 10)

    def test_echo_negative_time_adds_past_position(self):
        p = render(renderer(), BAR, 'echo', component('Echo', [-.2, 1, 1, 1, 0]))
        self.assertGreater(p[5, 15, 14, 3], 240)  # t=.3 past bar
        self.assertGreater(p[5, 15, 20, 3], 240)  # t=.5 current bar
        self.assertEqual(p[5, 15, 30, 3], 0)
        self.assertEqual(len(p), 10)

    def test_echo_positive_time_adds_future_position(self):
        p = render(renderer(), BAR, 'echo', component('Echo', [.2, 1, 1, 1, 0]))
        self.assertGreater(p[3, 15, 14, 3], 240)
        self.assertGreater(p[3, 15, 20, 3], 240)
        self.assertEqual(len(p), 10)

    def test_echo_animated_count_removes_trail(self):
        p = render(renderer(), BAR, 'echo', component('Echo', [-.2, keys([1, 0], [0, .9]), 1, 1, 0]))
        self.assertEqual(p[-1, 15, 26, 3], 0)
        self.assertGreater(p[-1, 15, 32, 3], 240)

    def test_echo_decay_and_transparency(self):
        p = render(renderer(), BAR, 'echo', component('Echo', [-.2, 1, 1, .5, 0]))
        self.assertAlmostEqual(int(p[5, 15, 14, 3]), 127, delta=2)
        self.assertGreater(p[5, 15, 14, 0], 248)

    def test_echo_all_operators_render_and_preserve_duration(self):
        for op in range(7):
            with self.subTest(op=op):
                p = render(renderer(), BAR, 'echo', component('Echo', [-.2, 2, 1, .7, op]))
                self.assertEqual(len(p), 10)

    def test_echo_missing_frames_are_omitted_in_average(self):
        p = render(renderer(), BAR, 'echo', component('Echo', [-.2, 2, 1, 1, 6]))
        self.assertGreater(p[0, 15, 5, 3], 250)

    def test_echo_composite_front_back_have_opposite_order(self):
        src = "nullsrc=s=64x32:r=10:d=1,format=rgba,geq=r='200*T':g=0:b=0:a=255"
        back = render(renderer(), src, 'echo', component('Echo', [-.2, 1, 1, 1, 4]))
        front = render(renderer(), src, 'echo', component('Echo', [-.2, 1, 1, 1, 5]))
        self.assertAlmostEqual(int(back[5, 15, 20, 0]), 100, delta=2)
        self.assertAlmostEqual(int(front[5, 15, 20, 0]), 60, delta=2)

    def test_echo_zero_count_and_zero_decay(self):
        for count, decay in ((0, 1), (2, 0)):
            p = render(renderer(), BAR, 'echo', component('Echo', [-.2, count, 1, decay, 0]))
            self.assertEqual(p[5, 15, 14, 3], 0)
            self.assertGreater(p[5, 15, 20, 3], 240)

    def test_echo_minimum_does_not_include_missing_past(self):
        p = render(renderer(), BAR, 'echo', component('Echo', [-.2, 2, 1, 1, 2]))
        self.assertGreater(p[0, 15, 5, 3], 250)

    def test_effect_stack_dispatch_and_order(self):
        r = renderer(); filters = []
        a = component('Roughen Edges', [0, 5]); a['index'] = 3
        b = component('Echo', [-.2, 1, 1, .5, 0]); b['index'] = 2
        out, _, _, _ = r.apply_effect_stack('src', {'components': [b, a]}, filters,
            'test', 'test', 0, 64, 32, 64, 32, 1, 1)
        self.assertTrue(out.endswith('_echo'))
        self.assertIn('[test_fx0_roughen]format=gbrap,premultiply', ';'.join(filters))

    def test_echo_out_of_clip_time_does_not_extend_video(self):
        p = render(renderer(), BAR, 'echo', component('Echo', [30, 2, 1, 1, 6]))
        self.assertEqual(len(p), 10)
        self.assertGreater(p[-1, 15, 32, 3], 240)

    def test_echo_unsupported_animation_and_count_fail_explicitly(self):
        for comp in [component('Echo', [keys([-.1, -.2]), 1]), component('Echo', [-.1, 31])]:
            with self.assertRaises(ValueError):
                renderer().apply_echo('s', comp, [], 't', 't', 0, 1)

    def test_directional_blur_preserves_direction_and_zero_endpoint(self):
        r = renderer()
        source = "nullsrc=s=64x32:r=10:d=1,format=rgba,geq=r=255:g=0:b=0:a='255*between(X,30,33)*between(Y,14,17)'"
        p = render(r, source, 'motion_blur', component('Motion Blur', [45, keys([20, 0], [0, .9])]))
        yy, xx = np.indices((32, 64))
        weights = p[0, :, :, 3].astype(float)
        along = ((xx-31.5)+(yy-15.5))**2
        across = ((xx-31.5)-(yy-15.5))**2
        self.assertGreater((along*weights).sum(), 4*(across*weights).sum())
        self.assertEqual(p[-1, :, :, 3].sum(), 16*255)
        self.assertGreater(p[0, 15, 31, 0], 240)
        self.assertTrue(any(x['details'].get('adapter') == 'directional_taps' for x in r.effect_usage))

    def test_normalize_echo_and_roughen_indexes(self):
        echo = {'match_name': 'AE.ADBE Echo', 'properties': [
            {'index': 0, 'display_name': '衰减', 'value': .5},
            {'index': 1, 'display_name': '残影时间（秒）', 'value': -.2}]}
        rough = {'match_name': 'ONLINE.UNSUPPORTED.apply_roughen_edges_effect',
                 'properties': [{'index': 0, 'display_name': 'border', 'value': 10}]}
        normalize_legacy_effects([echo, rough])
        self.assertEqual([p['index'] for p in echo['properties']], [3, 0])
        self.assertEqual(rough['properties'][0]['index'], 1)
        self.assertIn(rough['match_name'], SUPPORTED_COMPONENTS)
        native = {'match_name': 'AE.ADBE Roughen Edges', 'properties': [
            {'index': 1, 'display_name': '边缘颜色', 'value': '#00FF00'},
            {'index': 2, 'display_name': '边框', 'value': 10}]}
        normalize_legacy_effects(native)
        self.assertEqual([p['index'] for p in native['properties']], [11, 1])


if __name__ == '__main__':
    unittest.main()

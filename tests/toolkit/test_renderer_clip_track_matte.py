"""Track Matte follows Premiere's per-clip semantics (2026-10-28):
- a matte request applies only to the clip that carries it, not to other clips on its track;
- a matte source is hidden only while a consumer clip that references it is on screen.
These render real states end to end through the executor and the FFmpeg renderer."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import subprocess

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / 'prproducer')]
W, H, FPS = 64, 36, 10


def still(path, rgb):
    from PIL import Image
    Image.new('RGBA', (W, H), (*rgb, 255)).save(path)
    return path


def render(tmp, clips):
    """clips: [(color, track, start, end, matte_source_or_None)] -> rgb frames (RGBA over black)."""
    from ffmpeg_online_rl_env import RenderablePremiereState, FFmpegOnlineRLConfig, render_args
    from render_premiere_state_with_ffmpeg import PremiereRenderer
    from creative_server_orchestrator import apply_creative_calls
    seq = {'node_id': '000f91000000', 'name': 'T', 'type': 1, 'is_sequence': True}
    items, calls = [], []
    for n, (rgb, track, start, end, matte) in enumerate(clips):
        node = f'000f92{n:06x}'
        path = still(tmp / f'c{n}.png', rgb)
        items.append({'node_id': node, 'name': path.name, 'type': 1, 'media_path': str(path),
                      'is_sequence': False, 'is_offline': False})
        alias = f'clip:000f93{n:06x}'
        calls.append({'tool': 'create_clip_from_project_item', 'args': {
            'trackType': 'video', 'trackIndex': track, 'startTimeSeconds': start, 'endTimeSeconds': end,
            'sourceInSeconds': 3600, 'sourceOutSeconds': 3600 + end - start, 'name': path.name,
            'projectItemAlias': f'project-item:{node}', 'sequenceAlias': 'sequence:000f91000000',
            'clipAlias': alias}})
        if matte is not None:
            calls.append({'tool': 'apply_track_matte_component', 'args': {
                'clipAlias': alias, 'matteVideoTrackIndex': matte, 'compositeUsing': 'matte_luma', 'reverse': False}})
    template = {'project': {'name': 'p', 'root_item': {'name': 'p', 'node_id': '000f90000000', 'type': 0,
                'is_sequence': False, 'children': [seq] + items},
                'sequences': [{'name': 'T', 'project_item': seq, 'frame_size': {'width': W, 'height': H},
                               'video_tracks': [], 'audio_tracks': []}]}}
    state = RenderablePremiereState(template, empty=False)
    for item in items:
        state._remember_project_item(item)
    applied, skipped = apply_creative_calls(state, calls, 'sequence:000f91000000')
    assert not skipped, skipped
    import json
    (tmp / 'state.json').write_text(json.dumps(state.state))
    cfg = FFmpegOnlineRLConfig(state_json=tmp / 'state.json', sequence='T', media_root=tmp, output_dir=tmp,
                               width=W, height=H, fps=FPS, full_duration=True)
    video = PremiereRenderer(render_args(cfg, tmp / 'state.json', tmp / 'out', 'T')).run()
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3).astype(int)


def at(frames, t):
    return frames[int(round(t * FPS)), H // 2, W // 2]


@unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg required')
class ClipTrackMatteTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_source_hidden_only_while_consumed(self):
        # V0 red 0-1 s matted by V1; V1 white 0-2 s. After the consumer ends, the matte shows.
        f = render(self.tmp, [((255, 0, 0), 0, 0, 1, 1), ((255, 255, 255), 1, 0, 2, None)])
        np.testing.assert_allclose(at(f, 0.5), [255, 0, 0], atol=12)       # revealed red, source hidden
        np.testing.assert_allclose(at(f, 1.5), [255, 255, 255], atol=12)   # source no longer consumed

    def test_matte_applies_only_to_its_clip(self):
        # V0: red 0-1 s matted by V2 (black -> hidden), green 1-2 s with no matte. V2 black 0-1 s.
        f = render(self.tmp, [((255, 0, 0), 0, 0, 1, 2), ((0, 255, 0), 0, 1, 2, None),
                              ((0, 0, 0), 2, 0, 1, None)])
        self.assertLess(at(f, 0.5).max(), 20)                               # red fully matted out
        np.testing.assert_allclose(at(f, 1.5), [0, 255, 0], atol=12)       # green untouched

    def test_whole_track_consumer_unchanged(self):
        # The common layout (one consumer per track, matte covering it) still hides the source fully.
        f = render(self.tmp, [((255, 0, 0), 0, 0, 2, 1), ((255, 255, 255), 1, 0, 2, None)])
        np.testing.assert_allclose(at(f, 0.5), [255, 0, 0], atol=12)
        np.testing.assert_allclose(at(f, 1.5), [255, 0, 0], atol=12)


if __name__ == '__main__':
    unittest.main()

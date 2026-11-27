import json
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace

from ffmpeg_online_rl_env import RenderablePremiereState
from render_premiere_state_with_ffmpeg import PremiereRenderer
from test_ffmpeg_online_rl_env import sample_state


class LinearWipeRegression(unittest.TestCase):
    def renderer(self):
        r = object.__new__(PremiereRenderer)
        r.args = SimpleNamespace(fps=10)
        r.proxy_scale = 1
        r.warnings, r.effect_usage = [], []
        r._warning_keys, r._effect_usage_keys = set(), set()
        return r

    def test_saved_gpt_call_retains_animated_properties(self):
        p = Path(__file__).parent / 'logo5_old_semantic_20260916/gpt6/74053_sequence_000f4251/step_0002/result.json'
        if not p.exists():
            self.skipTest('Saved GPT fixture is unavailable')
        call = next(c for c in json.loads(p.read_text())['transition']['atomicToolCalls']
                    if c['tool'] == 'apply_linear_wipe_effect')
        state = RenderablePremiereState(sample_state())
        state.apply_call({'tool': 'create_clip_from_project_item', 'args': {
            'clipAlias': call['args']['clipAlias'], 'sequenceAlias': 'sequence:seq1',
            'projectItemAlias': 'project-item:asset1', 'trackType': 'video',
            'trackIndex': 0, 'startTimeSeconds': 0, 'sourceInSeconds': 0, 'sourceOutSeconds': 2}})
        self.assertTrue(state.apply_call(call))
        clip = state.clips_by_alias[call['args']['clipAlias']]
        comp = next(c for c in clip['components'] if c['match_name'] == 'AE.ADBE Linear Wipe')
        self.assertEqual([p['index'] for p in comp['properties']], [0, 1, 2])
        self.assertEqual([k['value'] for k in comp['properties'][0]['keyframes']], [0, 100])
        self.assertEqual([k['value'] for k in comp['properties'][2]['keyframes']], [100, 0])
        filters = []
        self.renderer().apply_linear_wipe('source', comp, filters, 'clip', 'test', 0)
        graph = 'color=white:s=32x16:r=10:d=1.1,format=rgba[source];' + ';'.join(filters) + ';[clip_linear_wipe]format=rgba,alphaextract[out]'
        process = subprocess.run(['ffmpeg', '-v', 'error', '-filter_complex_threads', '1',
            '-filter_complex', graph, '-map', '[out]', '-frames:v', '11',
            '-threads', '1', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True)
        self.assertEqual(process.returncode, 0, process.stderr.decode())
        data = process.stdout
        means = [sum(data[i:i+512])/512 for i in range(0, len(data), 512)]
        self.assertEqual(len(means), 11)
        self.assertGreater(means[0], means[5])
        self.assertGreater(means[5], means[10])
        self.assertEqual(means[-1], 0)

    def test_legacy_angle_at_index_zero_is_not_completion(self):
        comp = {'properties': [{'index': 0, 'display_name': 'wipeAngle', 'value': 90}]}
        filters = []
        self.renderer().apply_linear_wipe('source', comp, filters, 'clip', 'test', 0)
        self.assertIn('(90-(90))*PI/180', filters[0])
        self.assertIn('max(0,min(1,(0)/100))', filters[0])


if __name__ == '__main__':
    unittest.main()

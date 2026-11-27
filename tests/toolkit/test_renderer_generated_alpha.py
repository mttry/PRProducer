import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from renderer_generated_alpha import recover_generated_alpha


class GeneratedAlphaTests(unittest.TestCase):
    def test_archived_recipe_preserves_real_black_and_restores_only_canvas_alpha(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'generated_nested' / 'node'
            source.mkdir(parents=True)
            image = root / 'opaque-black.png'
            Image.new('RGB', (16, 16), 'black').save(image)
            script = source / 'old-filter.txt'
            script.write_text('''[0:v]format=rgba[image];
color=c=black:s=64x64:r=8:d=1,format=rgba[sequence_base];
[sequence_base][image]overlay=x=24:y=24:format=auto[composition];
[composition]format=yuv420p[video_out]''')
            old = source / 'original.mp4'
            command = ['ffmpeg', '-v', 'error', '-y', '-filter_complex_threads', '2',
                '-loop', '1', '-framerate', '8', '-t', '1', '-i', str(image),
                '-filter_complex_script', str(script), '-map', '[video_out]',
                '-c:v', 'libx264', '-threads', '2', '-t', '1', str(old)]
            subprocess.run(command, check=True, timeout=60)
            (source / 'manifest.json').write_text(json.dumps({
                'status': 'completed', 'resolved_sequence_node_id': 'node', 'duration_seconds': 1,
                'commands': [{'kind': 'final', 'output': str(old), 'filter_script': str(script), 'argv': command}]}))
            self.assertIsNone(recover_generated_alpha(old, 'other-node', 'ffmpeg', 2, root/'cache'))
            output, rebuilt, info = recover_generated_alpha(old, 'node', 'ffmpeg', 2, root/'cache')
            raw = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '2', '-i', str(output),
                '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'],
                capture_output=True, check=True, timeout=60).stdout
            frame = np.frombuffer(raw, np.uint8).reshape(64, 64, 4)
            self.assertEqual(frame[0, 0, 3], 0)
            np.testing.assert_array_equal(frame[32, 32], [0, 0, 0, 255])
            self.assertIn(str(image), rebuilt)
            cached, command, cached_info = recover_generated_alpha(old, 'node', 'ffmpeg', 2, root/'cache')
            self.assertEqual(cached, output)
            self.assertIsNone(command)
            self.assertEqual(info, cached_info)

    def test_ordinary_video_is_never_reinterpreted(self):
        self.assertIsNone(recover_generated_alpha(Path('Black Video.mp4'), 'node', 'ffmpeg', 2, Path('.')))


if __name__ == '__main__':
    unittest.main()

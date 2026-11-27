import random
from pathlib import Path
import subprocess
import tempfile
import unittest

from render_premiere_state_with_ffmpeg import hue_geq_filter, PREMIERE_BLEND_MODES


def reference(back, source):
    b, s = back[:3], source[:3]
    lum = lambda c: .3*c[0] + .59*c[1] + .11*c[2]
    sat = max(b)-min(b)
    spread = max(s)-min(s)
    color = [(v-min(s))*sat/spread if spread else 0 for v in s]
    shift = lum(b)-lum(color)
    color = [v+shift for v in color]
    low, high, light = min(color), max(color), lum(color)
    if low < 0:
        color = [light+(v-light)*light/(light-low) for v in color]
    if high > 255:
        color = [light+(v-light)*(255-light)/(high-light) for v in color]
    ab, a = back[3]/255, source[3]/255
    out = a+ab*(1-a)
    return [((a*ab*v+a*(1-ab)*s[i]+ab*(1-a)*b[i])/out if out else 0) for i,v in enumerate(color)]+[255*out]


class HueTest(unittest.TestCase):
    def test_rgba_pixels(self):
        rng = random.Random(268445)
        cases = [((0,0,0,255),(255,0,0,255)), ((128,128,128,255),(255,0,0,255)),
                 ((0,0,255,255),(255,0,0,255)), ((20,100,200,255),(250,0,0,0)),
                 ((0,0,0,0),(255,20,30,128)), ((0,0,0,0),(0,0,0,0))]
        cases += [(tuple(rng.randrange(256) for _ in range(4)),tuple(rng.randrange(256) for _ in range(4))) for _ in range(16)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for back, source in cases:
                args = ['ffmpeg','-v','error','-filter_complex_threads','1']
                for name, pixel in [('b',back),('s',source)]:
                    path=root/name; path.write_bytes(bytes(pixel)*4)
                    args += ['-f','rawvideo','-pixel_format','rgba','-video_size','2x2','-framerate','1','-i',str(path)]
                graph=';'.join(hue_geq_filter('0:v','1:v','out'))
                p=subprocess.run(args+['-filter_complex',graph,'-map','[out]','-frames:v','1','-threads','1','-f','rawvideo','-pix_fmt','rgba','-'],capture_output=True,check=True)
                expected=reference(back,source)
                self.assertEqual(len(p.stdout),16)
                for i,value in enumerate(p.stdout):
                    self.assertLessEqual(abs(value-expected[i%4]),2,(back,source,list(p.stdout[:4]),expected))
        self.assertEqual(PREMIERE_BLEND_MODES[10][1],'hue_rgb')


if __name__ == '__main__':
    unittest.main()

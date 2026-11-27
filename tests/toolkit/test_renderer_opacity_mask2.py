"""Mask2 regression: a real exported heart must not become a rectangle/ellipse."""
import base64
import json
import socket
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from render_premiere_state_with_ffmpeg import PremiereRenderer, decode_aemask_path, parse_args


HEART = "AgAAAAEAAABWeQAAAAIAAAAEAAAAAAAAABMU1D48+GA/ExTUPjz4YD8TFNQ+PPhgPwEAAAB3eFg//f9/PhxYfj8qmh8/0dIyPxg++L0BAAAAIiPjPkw22T4T7O0+6D7YPpqX0T7ByNo+AQAAABkeHj6XbDI+WkHCPp4+sb2upaW9NdnkPgE="


class OpacityMask2Tests(unittest.TestCase):
    def test_real_212741_mask2_path_decodes(self):
        points = decode_aemask_path({'raw_base64': HEART})
        self.assertIsNotNone(points)
        self.assertEqual(len(points), 4)
        self.assertAlmostEqual(points[0]['anchor'][0], .4142156541)
        self.assertAlmostEqual(points[0]['anchor'][1], .8787877560)
        self.assertAlmostEqual(points[1]['in'][0], .9935319424)

    def test_truncated_mask2_is_not_accepted(self):
        raw = base64.b64decode(HEART)
        self.assertIsNone(decode_aemask_path({'raw_base64': base64.b64encode(raw[:-10]).decode()}))

    def test_render_uses_bezier_boundary_and_zero_opacity(self):
        if 'worker' not in socket.gethostname():
            self.fail('Run rendering tests on worker only')
        # Four cubic segments: bottom, right lobe, notch, left lobe.
        vertices = [
            (.5,.9, .5,.9, .5,.9),
            (.85,.3, 1.05,.6, .65,-.1),
            (.5,.4, .5,.4, .5,.4),
            (.15,.3, .35,-.1, -.05,.6),
        ]
        raw = struct.pack('<3IBII', 2, 1, 31062, 0, 2, 4)
        raw += b''.join(struct.pack('<I6f', 0, *v) for v in vertices) + b'\x01'
        path = {'raw_base64': base64.b64encode(raw).decode()}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            Image.new('RGBA',(160,100),(0,200,0,255)).save(root/'bg.png')
            Image.new('RGBA',(160,100),(200,0,0,255)).save(root/'fg.png')
            mask = {'match_name':'AE.ADBE AEMask2',
                    'properties':[{'index':9,'display_name':'路径','value':path}],
                    'internal_properties':[{'index':19,'value':0},{'index':20,'value':100},
                                           {'index':21,'value':0},{'index':24,'value':0}]}
            clips=[]
            for i,name in enumerate(['bg.png','fg.png']):
                clip={'name':name,'start':{'seconds':0},'end':{'seconds':.2},
                      'project_item':{'node_id':name,'media_path':str(root/name)},'components':[]}
                if i:
                    clip['components']=[{'match_name':'AE.ADBE Opacity','properties':[],
                                         'subcomponents':[mask]}]
                clips.append({'index':i,'id':i+1,'clips':[clip]})
            state={'project':{'sequences':[{'name':'T','project_item':{'node_id':'T'},
                   'frame_size':{'width':160,'height':100},'video_tracks':clips,'audio_tracks':[]}]}}
            for opacity,inverted in [(100,False),(0,False),(100,True)]:
                mask['internal_properties'][1]['value']=opacity
                mask['internal_properties']=[p for p in mask['internal_properties'] if p.get('display_name')!='Inverted']
                mask['internal_properties'].append({'display_name':'Inverted','value':inverted})
                source=root/'state.json';source.write_text(json.dumps(state))
                args=parse_args(['--state-json',str(source),'--sequence','T','--output-dir',str(root/f'out{opacity}_{inverted}'),
                    '--media-root',str(root),'--width','160','--height','100','--fps','10','--preset','ultrafast',
                    '--ffmpeg-threads','2','--ffmpeg-filter-complex-threads','2','--strict-state-json'])
                video=PremiereRenderer(args).run()
                data=subprocess.check_output(['ffmpeg','-v','error','-threads','2','-i',str(video),
                    '-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-threads','2','-'])
                frame=np.frombuffer(data,np.uint8).reshape(100,160,3)
                if inverted:
                    np.testing.assert_allclose(frame[55,80],[0,200,0],atol=6)
                    np.testing.assert_allclose(frame[22,80],[200,0,0],atol=6)
                elif opacity:
                    np.testing.assert_allclose(frame[55,80],[200,0,0],atol=6)
                    np.testing.assert_allclose(frame[30,40],[200,0,0],atol=6)
                    # The notch must stay transparent; an ellipse would fill it.
                    np.testing.assert_allclose(frame[22,80],[0,200,0],atol=6)
                else:
                    np.testing.assert_allclose(frame[55,80],[0,200,0],atol=6)
                np.testing.assert_allclose(frame[95,5],[200,0,0] if inverted else [0,200,0],atol=6)


if __name__=='__main__': unittest.main()

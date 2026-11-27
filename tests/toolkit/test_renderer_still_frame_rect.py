import json
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from render_premiere_state_with_ffmpeg import PremiereRenderer, parse_args


class StillFrameRectTests(unittest.TestCase):
    def test_native_clip_frame_rect_does_not_double_scale_a_still(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            image=Image.new('RGB',(32,32),'green')
            image.paste('red',(0,0,8,32)); image.paste('blue',(24,0,32,32))
            image.save(root/'logo.png')
            clip={'name':'logo.png','start':{'seconds':0},'end':{'seconds':.1},
                'frame_size':{'width':64,'height':64,'source':'VideoClipTrackItem.FrameRect'},
                'project_item':{'name':'logo.png','node_id':'logo','is_sequence':False,'media_path':str(root/'logo.png')},
                'components':[{'match_name':'AE.ADBE Motion','properties':[
                    {'index':0,'value':[.5,.5]},{'index':1,'value':200},{'index':3,'value':True},
                    {'index':5,'value':[.5,.5]}]}]}
            state={'project':{'sequences':[{'name':'T','project_item':{'node_id':'T'},
                'frame_size':{'width':64,'height':64},'video_tracks':[{'index':0,'clips':[clip]}],'audio_tracks':[]}]}}
            path=root/'state.json';path.write_text(json.dumps(state))
            args=parse_args(['--state-json',str(path),'--sequence','T','--output-dir',str(root/'out'),
                '--media-root',str(root),'--width','64','--height','64','--fps','10','--preset','ultrafast',
                '--ffmpeg-threads','2','--ffmpeg-filter-complex-threads','2','--strict-state-json'])
            video=PremiereRenderer(args).run()
            raw=subprocess.run(['ffmpeg','-v','error','-threads','2','-i',str(video),'-frames:v','1',
                '-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True).stdout
            frame=np.frombuffer(raw,np.uint8).reshape(64,64,3)
            self.assertGreater(frame[32,4,0],240)
            self.assertGreater(frame[32,32,1],100)
            self.assertGreater(frame[32,60,2],240)


if __name__=='__main__': unittest.main()

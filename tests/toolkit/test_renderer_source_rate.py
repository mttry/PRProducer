import json
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from render_premiere_state_with_ffmpeg import PremiereRenderer, parse_args


class SourceRateTests(unittest.TestCase):
    def test_declared_source_range_is_stretched_and_preview_keeps_original_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for n,color in enumerate(['red','blue']): Image.new('RGB',(64,64),color).save(root/f'frame{n}.png')
            subprocess.run(['ffmpeg','-v','error','-threads','2','-framerate','10','-i',str(root/'frame%d.png'),
                '-frames:v','2','-threads','2','-c:v','ffv1',str(root/'source.mkv')],check=True)
            clip={'name':'slow','start':{'seconds':0},'end':{'seconds':2},
                'in_point':{'seconds':0},'out_point':{'seconds':.2},
                'project_item':{'name':'slow','node_id':'slow','is_sequence':False,'media_path':str(root/'source.mkv')},'components':[]}
            state={'project':{'sequences':[{'name':'T','project_item':{'node_id':'T'},
                'frame_size':{'width':64,'height':64},'video_tracks':[{'index':0,'clips':[clip]}],'audio_tracks':[]}]}}
            path=root/'state.json';path.write_text(json.dumps(state))
            for limit in (None,.75):
                args=['--state-json',str(path),'--sequence','T','--output-dir',str(root/f'out{limit}'),
                    '--media-root',str(root),'--width','64','--height','64','--fps','10','--preset','ultrafast',
                    '--ffmpeg-threads','2','--ffmpeg-filter-complex-threads','2','--strict-state-json','--full-duration']
                if limit: args+=['--max-duration',str(limit)]
                video=PremiereRenderer(parse_args(args)).run()
                raw=subprocess.run(['ffmpeg','-v','error','-threads','2','-i',str(video),
                    '-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True).stdout
                frames=np.frombuffer(raw,np.uint8).reshape(-1,64,64,3)
                self.assertGreater(frames[5,32,32,0],240)
                if limit is None: self.assertGreater(frames[15,32,32,2],240)


if __name__=='__main__': unittest.main()

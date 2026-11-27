import json
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from render_premiere_state_with_ffmpeg import PremiereRenderer, parse_args


class SetMatteCompositeTests(unittest.TestCase):
    def render(self, composite):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            Image.new('RGBA',(64,36),(0,200,0,255)).save(root/'green.png')
            target=Image.new('RGBA',(64,36),(160,0,0,0))
            target.paste((160,0,0,255),(24,12,40,24))
            target.save(root/'target.png')
            Image.new('RGBA',(64,36),(255,255,255,255)).save(root/'matte.png')
            tracks=[]
            for index,file in enumerate(['green.png','target.png','matte.png']):
                clip={'name':file,'start':{'seconds':0},'end':{'seconds':.2},
                    'project_item':{'node_id':file,'name':file,'media_path':str(root/file),'is_sequence':False},
                    'components':[]}
                if index==1:
                    props=[{'index':0,'value':3},{'index':1,'value':0}]
                    if composite is not None: props.append({'index':4,'value':composite})
                    clip['components']=[{'match_name':'AE.ADBE Set Matte2','properties':props}]
                tracks.append({'index':index,'id':index+1,'is_muted':index==2,'clips':[clip]})
            state={'project':{'sequences':[{'name':'T','project_item':{'node_id':'T'},
                'frame_size':{'width':64,'height':36},'video_tracks':tracks,'audio_tracks':[]}]}}
            path=root/'state.json';path.write_text(json.dumps(state))
            args=parse_args(['--state-json',str(path),'--sequence','T','--output-dir',str(root/'out'),
                '--media-root',str(root),'--width','64','--height','36','--fps','10','--preset','ultrafast',
                '--ffmpeg-threads','2','--ffmpeg-filter-complex-threads','2','--strict-state-json'])
            video=PremiereRenderer(args).run()
            raw=subprocess.run(['ffmpeg','-v','error','-threads','2','-i',str(video),'-frames:v','1',
                '-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True).stdout
            return np.frombuffer(raw,np.uint8).reshape(36,64,3)

    def test_default_composite_preserves_transparent_target_area(self):
        frame=self.render(None)
        np.testing.assert_allclose(frame[2,2],[0,200,0],atol=5)
        np.testing.assert_allclose(frame[18,32],[160,0,0],atol=5)

    def test_explicit_replace_alpha_differs_from_composite(self):
        frame=self.render(False)
        self.assertLess(frame[2,2].max(),5)
        np.testing.assert_allclose(frame[18,32],[160,0,0],atol=5)


if __name__=='__main__': unittest.main()

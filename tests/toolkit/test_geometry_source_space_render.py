import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
from render_premiere_state_with_ffmpeg import PremiereRenderer


@unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg unavailable')
class GeometrySourceSpaceRenderTests(unittest.TestCase):
    def test_native_position_and_animated_skew_render(self):
        renderer=object.__new__(PremiereRenderer)
        renderer.args=SimpleNamespace(fps=2)
        renderer.warn=lambda *a,**k:None
        renderer.record_effect=lambda *a,**k:None
        props=[{'index':0,'value':[.5,.5]}, {'index':1,'value':[.6413,.5]},
               {'index':5,'value':0,'keyframes':[
                   {'time':{'seconds':0},'value':0,'curve':{'interpolation':1}},
                   {'time':{'seconds':1},'value':30,'curve':{'interpolation':1}}]},
               {'index':6,'value':90}]
        filters=[]
        out,w,h,_=renderer.apply_geometry_effect('0:v',{'match_name':'AE.ADBE Geometry2','properties':props},
            filters,'probe','probe',0,96,16,192,128,2,1)
        self.assertEqual((w,h),(192,128))
        with tempfile.TemporaryDirectory(prefix='geometry-source-render-') as d:
            script=Path(d)/'filters.txt';script.write_text(';\n'.join(filters)+f';\n[{out}]format=rgba[final]')
            subprocess.run(['ffmpeg','-v','error','-filter_complex_threads','1','-f','lavfi','-i',
                'color=c=white:s=96x16:r=2:d=2,format=rgba','-filter_complex_script',str(script),
                '-map','[final]','-frames:v','4','-threads','1',str(Path(d)/'frame-%02d.png')],check=True,capture_output=True)
            first=Image.open(Path(d)/'frame-01.png').getchannel('A').point(lambda v:255 if v>200 else 0).getbbox()
            later=Image.open(Path(d)/'frame-03.png').getchannel('A').point(lambda v:255 if v>200 else 0).getbbox()
            self.assertIsNotNone(first)
            self.assertLess(abs((first[0]+first[2])/2-(96+(.6413-.5)*96)),2)
            self.assertGreater(later[2]-later[0],first[2]-first[0])


if __name__=='__main__':unittest.main()

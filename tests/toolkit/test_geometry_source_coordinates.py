import unittest,subprocess,copy
from types import SimpleNamespace
import numpy as np
from render_premiere_state_with_ffmpeg import PremiereRenderer

class GeometrySourceCoordinatesTest(unittest.TestCase):
 def render(self, size, position, double):
  r=object.__new__(PremiereRenderer);r.args=SimpleNamespace(fps=30);r.warnings=[];r._warning_keys=set();r.effect_usage=[];r._effect_usage_keys=set()
  def comp(index,pos,scale):return {'index':index,'match_name':'AE.ADBE Geometry','properties':[{'index':0,'value':[.5,.5]},{'index':1,'value':pos},{'index':3,'value':scale},{'index':4,'value':100},{'index':8,'value':100}]}
  clip={'components':([comp(2,[.5,.5],100)] if double else [])+[comp(3,position,12.5)]};before=copy.deepcopy(clip)
  filters=[f'color=red:s={size}x90:r=30:d=0.1,format=rgba[src]']
  out,*_=r.apply_effect_stack('src',clip,filters,'test','test',0,size,90,160,90,.1,1)
  filters.append(f'[{out}]alphaextract[out]')
  p=subprocess.run(['ffmpeg','-v','error','-filter_complex_threads','1','-filter_complex',';'.join(filters),'-map','[out]','-frames:v','1','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True,check=True)
  self.assertEqual(clip,before)
  a=np.frombuffer(p.stdout,np.uint8).reshape(90,160);y,x=np.where(a>128);return x.mean(),y.mean(),len(x)
 def test_negative_source_position_still_visible_in_parent(self):
  x,y,n=self.render(90,[-.199074,.744444],True);self.assertAlmostEqual(x,17,delta=2);self.assertAlmostEqual(y,67,delta=2);self.assertGreater(n,80)
 def test_repeated_identity_does_not_change_coordinate_reference(self):
  self.assertEqual(self.render(90,[-.199074,.744444],True),self.render(90,[-.199074,.744444],False))
 def test_same_size_source_keeps_canvas_coordinates(self):
  x,y,n=self.render(160,[.5,.5],True);self.assertAlmostEqual(x,80,delta=2);self.assertAlmostEqual(y,45,delta=2)
if __name__=='__main__':unittest.main()

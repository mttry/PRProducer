import unittest
from render_premiere_state_with_ffmpeg import PremiereRenderer
class ClockBoundaryTests(unittest.TestCase):
 def test_rounded_hour_clock(self):
  for t in [3599.96,3599.9964,3600,3600.6637]:
   c={'in_point':{'seconds':0},'components':[{'properties':[{'keyframes':[{'time':{'seconds':t}}]}]}]}
   self.assertAlmostEqual(PremiereRenderer.adjustment_keyframe_time_offset(c,.2669),3600-.2669)
 def test_explicit_source_clock_and_local_clock_unchanged(self):
  for source,t,expected in [(3599.9964,3600.6637,3599.9964),(0,0,0),(0,.67,0),(2,3,2)]:
   c={'in_point':{'seconds':source},'components':[{'properties':[{'keyframes':[{'time':{'seconds':t}}]}]}]}
   self.assertAlmostEqual(PremiereRenderer.adjustment_keyframe_time_offset(c,.3),expected-.3)
if __name__=='__main__':unittest.main()

"""Regression: Basic 3D must not introduce rotation or crop at zero distance."""
import unittest
from unittest.mock import Mock
import render_premiere_state_with_ffmpeg as r

class Basic3DTests(unittest.TestCase):
    def renderer(self):
        renderer=object.__new__(r.PremiereRenderer)
        renderer.warn=Mock()
        renderer.apply_geometry_effect=Mock(return_value=('out',960,540,1))
        return renderer
    def call(self,renderer,distance):
        comp={'match_name':'AE.ADBE Basic 3D','properties':[{'index':2,'value':distance}]}
        return renderer.apply_basic_3d('src',comp,[],'test','test',0,1920,2160,960,540,3,.5)
    def test_zero_distance_preserves_tall_raster_for_outer_motion(self):
        renderer=self.renderer()
        self.assertEqual(self.call(renderer,0),('src',1920,2160,.5))
        renderer.apply_geometry_effect.assert_not_called()
    def test_nonzero_distance_has_zero_rotation_and_explicit_opacity(self):
        renderer=self.renderer();self.call(renderer,1)
        synthetic=renderer.apply_geometry_effect.call_args.args[1]
        self.assertEqual(r.prop_value(r.indexed_prop(synthetic,7),None),0)
        self.assertEqual(r.prop_value(r.indexed_prop(synthetic,8),None),100)
        self.assertEqual(r.prop_value(r.indexed_prop(synthetic,3),None),50)
        self.assertTrue(r.prop_value(r.indexed_prop(synthetic,2),None))

if __name__=='__main__':unittest.main()

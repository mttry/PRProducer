import copy
import unittest
from layout_coordinate_precision import round_layout_coordinates


class CoordinatePrecisionTest(unittest.TestCase):
    def test_static_and_nested_curve_values_only(self):
        curve={'timeSeconds':[.12345678,1.98765432],'values':[[.12345678,.87654321],[.000001,.999999]],
               'inVelocity':[.12345678,.87654321],'interpolation':'bezier','inInfluence':[.3456789,.7654321]}
        obj={'position':[.12345678,.500001],'anchorPoint':[.33333333,.66666666],
             'layouts':[{'position':copy.deepcopy(curve),'anchorPoint':[.500001,.25]}],
             'size':[.12345678,.87654321],'rotation':.12345678}
        original=copy.deepcopy(obj);round_layout_coordinates(obj)
        self.assertEqual(obj['position'],[.1235,.5]);self.assertEqual(obj['anchorPoint'],[.3333,.6667])
        changed=obj['layouts'][0]['position'];self.assertEqual(changed['values'],[[.1235,.8765],[0,1]])
        self.assertEqual({k:v for k,v in curve.items() if k!='values'},{k:v for k,v in changed.items() if k!='values'})
        self.assertEqual(obj['size'],original['size']);self.assertEqual(obj['rotation'],original['rotation'])
        self.assertEqual(round_layout_coordinates(obj),0)


if __name__=='__main__':unittest.main()

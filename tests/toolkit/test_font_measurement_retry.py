import copy
import unittest
from unittest.mock import patch
from geometric_tool_call_converter_v2 import TextMeasurer


class FontMeasurementRetryTest(unittest.TestCase):
    def test_normal_measurement_is_unchanged(self):
        m=TextMeasurer();doc={'fontName':'unchanged','fontSize':100,'text':'Title'}
        with patch.object(m,'_measure_at_factor',return_value={'widthPixels':123}) as call:
            self.assertEqual(m.measure(doc),{'widthPixels':123})
            call.assert_called_once_with(doc,64)

    def test_only_internal_multiplier_changes(self):
        m=TextMeasurer();doc={'fontName':'same','fontSize':647,'text':'Opener'};old=copy.deepcopy(doc)
        with patch.object(m,'_measure_at_factor',side_effect=[OSError('invalid argument'),{'widthPixels':10}]) as call:
            result=m.measure(doc)
        self.assertEqual([c.args[1] for c in call.call_args_list],[64,32])
        self.assertEqual(doc,old);self.assertEqual(result['measurementOversampling'],32)

    def test_other_errors_are_not_masked(self):
        m=TextMeasurer()
        with patch.object(m,'_measure_at_factor',side_effect=OSError('font missing')) as call:
            with self.assertRaisesRegex(OSError,'font missing'):m.measure({})
        self.assertEqual(call.call_count,1)

    def test_exhaustion_remains_a_failure(self):
        m=TextMeasurer()
        with patch.object(m,'_measure_at_factor',side_effect=OSError('invalid argument')) as call:
            with self.assertRaises(OSError):m.measure({})
        self.assertEqual(call.call_count,7)

    def test_real_large_glyphs_use_same_face_and_font_size(self):
        m=TextMeasurer();path='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
        doc={'text':'Opener','fontName':'DejaVuSans-Bold','fontSize':647,'tracking':0,'alignment':'left'}
        with patch.object(m,'font_path',return_value=path):
            result=m.measure(doc)
        self.assertEqual(result['fontPath'],path);self.assertEqual(result['fontSize'],647)
        self.assertGreater(result['widthPixels'],2000)
        self.assertLess(result['measurementOversampling'],64)


if __name__=='__main__':unittest.main()

import unittest
from prproducer.creative_v3_l1_execution import native_inserts, normalize_generated_text_clock, normalize_text_interval_precision


class TextClockPrecisionTest(unittest.TestCase):
    def test_approved_submillisecond_text_alignment_preserves_animation(self):
        calls = self.calls(3.0449)
        calls.append({'tool':'set_clip_opacity','args':{'opacity':{'timeSeconds':[1.3347,4.379], 'values':[0,100]}}})
        original = __import__('copy').deepcopy(calls)
        fixed, changes = normalize_text_interval_precision(calls, 'text')
        self.assertEqual(calls, original)
        self.assertEqual(fixed[1], calls[1])
        self.assertEqual(fixed[0]['args']['startTimeSeconds'], 1.3347)
        self.assertEqual(fixed[0]['args']['endTimeSeconds'], 4.379)
        self.assertAlmostEqual(fixed[0]['args']['sourceOutSeconds'], 3.0443)
        self.assertEqual(len(changes), 1)
        native_inserts(fixed, 'text')

    def test_precision_alignment_does_not_repair_other_intervals(self):
        for kind, out in [('video',3.0449), ('text',3.046)]:
            calls=self.calls(out)
            self.assertEqual(normalize_text_interval_precision(calls,kind),(calls,[]))
        calls=self.calls(3.0449);calls[0]['args']['sourceInSeconds']=1
        self.assertEqual(normalize_text_interval_precision(calls,'text'),(calls,[]))

    def calls(self, out):
        return [{'tool': 'insert_text_clip', 'args': {'trackIndex': 3,
            'startTimeSeconds': 1.3347, 'endTimeSeconds': 4.379,
            'sourceInSeconds': 0, 'sourceOutSeconds': out}}]

    def test_one_decimal_quantum_is_not_rejected_by_binary_roundoff(self):
        calls = self.calls(3.0444)
        result = native_inserts(calls, 'text')
        self.assertAlmostEqual(result[0]['args']['durationSeconds'], 3.0443)
        self.assertEqual(calls[0]['args']['sourceOutSeconds'], 3.0444)

    def test_larger_disagreement_remains_invalid(self):
        with self.assertRaises(ValueError):
            native_inserts(self.calls(3.0445), 'text')

    def test_generated_text_equal_spans_normalize_without_changing_animation(self):
        calls = [{'tool':'insert_text_clip','args':{'startTimeSeconds':.5,'endTimeSeconds':3.,
                  'sourceInSeconds':.5,'sourceOutSeconds':3.}},
                 {'tool':'set_clip_opacity','args':{'opacity':{'timeSeconds':[.5,1.,2.,2.5], 'values':[0,100,100,0]}}}]
        fixed, changes = normalize_generated_text_clock(calls)
        self.assertEqual(fixed[0]['args']['sourceInSeconds'], 0)
        self.assertEqual(fixed[0]['args']['sourceOutSeconds'], 2.5)
        self.assertEqual(fixed[1], calls[1])
        self.assertEqual(calls[0]['args']['sourceInSeconds'], .5)
        self.assertEqual(len(changes), 1)
        self.assertEqual(native_inserts(fixed, 'text')[0]['args']['durationSeconds'], 2.5)
        calls[0]['args']['sourceOutSeconds']=4
        self.assertEqual(normalize_generated_text_clock(calls)[1], [])


if __name__ == '__main__':
    unittest.main()

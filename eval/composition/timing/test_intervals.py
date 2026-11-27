import unittest

from intervals import compare, coalesce


def obj(identity='a', start=0, end=4, source_in=10, source_out=14, kind='dynamic', **extra):
    return dict(identity=identity, start=start, end=end, source_in=source_in,
                source_out=source_out, kind=kind, **extra)


class IntervalsTest(unittest.TestCase):
    def test_source_shift_does_not_hide_behind_correct_placement(self):
        r = compare([obj()], [obj(source_in=11, source_out=15)])
        self.assertEqual(r['metrics']['timeline_iou'], 1)
        self.assertAlmostEqual(r['metrics']['source_iou'], 3/5)
        self.assertEqual(r['metrics']['source_in_mae_seconds'], 1)
        self.assertEqual(r['metrics']['source_out_mae_seconds'], 1)

    def test_fades_and_geometry_do_not_change_declared_timing(self):
        r = compare([obj()], [obj(opacity=0, visible=False, offscreen=True)])
        self.assertEqual(r['metrics']['timeline_iou'], 1)
        self.assertEqual(r['metrics']['source_iou'], 1)

    def test_static_virtual_source_clock_is_not_measured(self):
        r = compare([obj(kind='static', source_in=3600, source_out=3604)],
                    [obj(kind='static', source_in=0, source_out=4)])
        self.assertEqual(r['metrics']['timeline_iou'], 1)
        self.assertIsNone(r['metrics']['source_iou'])
        self.assertIsNone(r['metrics']['source_in_mae_seconds'])

    def test_contiguous_equivalent_cuts_merge_but_overlaps_and_gaps_do_not(self):
        cuts = [obj(end=2, source_out=12), obj(start=2, source_in=12)]
        r = compare([obj()], cuts)
        self.assertEqual(r['metrics']['timeline_iou'], 1)
        self.assertEqual(r['metrics']['source_iou'], 1)
        self.assertEqual(len(coalesce([obj(), obj()])), 2)
        self.assertEqual(len(coalesce([obj(end=1), obj(start=2)])), 2)

    def test_invalid_predicted_source_is_zero_and_endpoints_preserved(self):
        r = compare([obj()], [obj(source_out=9)])
        self.assertEqual(r['metrics']['source_iou'], 0)
        self.assertEqual(r['metrics']['source_out_mae_seconds'], 5)

    def test_missing_field_is_unknown_not_zero(self):
        r = compare([obj()], [obj(source_out=None)])
        self.assertIsNone(r['metrics']['source_iou'])
        self.assertEqual(r['metrics']['timeline_iou'], 1)
        self.assertEqual(r['coverage']['source_iou']['unknown'], 1)

    def test_missing_extra_penalties_do_not_invent_endpoint_errors(self):
        r = compare([obj()], [obj(identity='b')])
        self.assertEqual(r['metrics']['timeline_iou'], 0)
        self.assertEqual(r['metrics']['source_iou'], 0)
        self.assertIsNone(r['metrics']['start_mae_seconds'])
        self.assertEqual(r['counts']['missing'], 1)
        self.assertEqual(r['counts']['extra'], 1)

    def test_unknown_identity_does_not_prove_missing_or_extra(self):
        r = compare([obj(identity=None)], [obj()])
        self.assertIsNone(r['metrics']['timeline_iou'])
        self.assertEqual(r['counts']['unknown_prediction'], 1)

    def test_missing_object_endpoint_errors_have_explicit_undefined_coverage(self):
        r = compare([obj()], [])
        self.assertEqual(r['coverage']['start_mae_seconds']['undefined_missing_extra'], 1)
        self.assertEqual(r['coverage']['source_out_mae_seconds']['undefined_missing_extra'], 1)

    def test_invalid_known_extra_does_not_escape_iou_penalty(self):
        r = compare([obj()], [obj(), obj(identity='b', start=5, end=4, source_in=9, source_out=8)])
        self.assertEqual(r['metrics']['timeline_iou'], .5)
        self.assertEqual(r['metrics']['source_iou'], .5)
        self.assertEqual(r['counts']['invalid_prediction_timeline'], 1)
        self.assertEqual(r['counts']['invalid_prediction_source'], 1)

    def test_unresolved_objects_are_counted_in_metric_coverage(self):
        r = compare([obj(identity=None)], [obj()])
        self.assertEqual(r['coverage']['timeline_iou']['unknown'], 2)

    def test_simultaneous_source_instances_are_invariant_to_clip_array_order(self):
        a, b = obj(), obj(source_in=20, source_out=24)
        r = compare([a, b], [b, a])
        self.assertEqual(r['metrics']['timeline_iou'], 1)
        self.assertEqual(r['metrics']['source_iou'], 1)
        self.assertEqual(r['metrics']['source_in_mae_seconds'], 0)


if __name__ == '__main__':
    unittest.main()

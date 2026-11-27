import unittest
from affine_tool_fold import matrix, multiply, point, compose, fold_affine_tools


class SourceSpaceGeometryTests(unittest.TestCase):
    def test_title05_calibration_against_historical_frame(self):
        source,canvas=[630,105],[1920,1080]
        transform={'position':[.64126986265182,.5],'anchorPoint':[.5,.5],
                   'scaleWidth':100,'scaleHeight':100,'skew':10,'skewAxis':90}
        motion={'position':[.4552734375,.54861111111111],'anchorPoint':[.5,.5]}
        stages=[('apply_transform_effect',transform,source),('set_clip_motion',motion,source)]
        result=compose(stages,[.5,.5],source,canvas)
        self.assertAlmostEqual(result['position'][0],.5016276111826284)
        self.assertEqual(result['rotation'],0)
        self.assertEqual((result['skew'],result['skewAxis']),(10,90))
        total=multiply(matrix('set_clip_motion',motion,source,canvas),
                       matrix('apply_transform_effect',transform,source,canvas))
        direct=matrix('set_clip_motion',result,source,canvas)
        self.assertLess(max(abs(total[i][j]-direct[i][j]) for i in range(3) for j in range(3)),1e-8)
        corners=[point(total,p) for p in ([0,0],[630,0],[630,105],[0,105])]
        # Observed threshold-200 white bounds in the historical 1920x1080 MP4:
        # (639,540,1287,643). Rasterization/AA is not exact matrix equality.
        predicted=[min(p[0] for p in corners),min(p[1] for p in corners),
                   max(p[0] for p in corners),max(p[1] for p in corners)]
        for actual,expected in zip(predicted,[639,540,1287,643]):
            self.assertLess(abs(actual-expected),2)

    def test_default_transform_is_identity_in_source_space(self):
        self.assertEqual(matrix('apply_transform_effect',{},[630,105],[1920,1080]),
                         [[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])

    def test_motion_still_uses_canvas_position(self):
        m=matrix('set_clip_motion',{},[630,105],[1920,1080])
        self.assertEqual(point(m,[315,52.5]),[960,540])

    def test_fold_uses_native_source_between_transform_and_motion(self):
        calls=[{'tool':'create_clip_from_project_item','args':{}},
               {'tool':'set_clip_motion','args':{'position':[.4553,.5486]}},
               {'tool':'apply_transform_effect','args':{'position':[.6413,.5],
                    'skew':10,'skewAxis':90}}]
        result=fold_affine_tools(calls,[1920,1080],[630,105])
        a=next(c['args'] for c in result if c['tool']=='set_clip_motion')
        self.assertAlmostEqual(a['position'][0],.5016640625)
        self.assertEqual(a['skewAxis'],90)


if __name__=='__main__':unittest.main()

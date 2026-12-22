import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("scorer", Path(__file__).resolve().parents[1]/"scripts/score_qwen3_vl_real_video.py")
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)


class RealVideoScoring(unittest.TestCase):
    def test_parse(self):
        for raw in ('{"bbox_2d":[1,2,3,4]}', '[{"bbox_2d":[1,2,3,4],"label":"face"}]',
                    '```JSON\n{"bbox_2d":[1,2,3,4]}\n```'):
            self.assertEqual(scorer.parse_box(raw), [1,2,3,4])

    def test_reject(self):
        for raw in ('{"bbox_2d":[true,2,3,4]}', '{"bbox_2d":[1.0,2,3,4]}',
                    '{"bbox_2d":[3,2,1,4]}', '{"bbox_2d":[1,2,3,1001]}',
                    '{"bbox_2d":[1,2,3,4],"label":""}', '{"bbox_2d":[1,2,3,4],"extra":1}',
                    '{"bbox_2d":[1,2,3,4],"bbox_2d":[2,3,4,5]}', 'prose {"bbox_2d":[1,2,3,4]}'):
            with self.assertRaises(ValueError):
                scorer.parse_box(raw)

    def test_metrics(self):
        self.assertEqual(scorer.measure([0,0,1000,1000], [0,0,320,240]), (1.0,0.0))
        self.assertEqual(scorer.measure(None, [0,0,320,240]), (0.0,None))
        self.assertEqual(scorer.measure([0,0,100,100], [100,100,32,24])[0], 0)


class FirstFrameCalibration(unittest.TestCase):
    def test_fit_and_clip(self):
        fitted = scorer.calibration([100,100,500,500], [48,36,64,48])
        self.assertEqual(scorer.calibrate([100,100,500,500], fitted), [48,36,112,84])
        out = scorer.calibrate([900,900,1000,1000], dict(width_ratio=10,height_ratio=10,center_dx=1,center_dy=1))
        self.assertTrue(all(0<=v<=limit for v,limit in zip(out,[320,240,320,240])))

    def test_no_later_initialization(self):
        rows = [dict(frame=i,box=None if i==0 else [0,0,1000,1000],
                     gt_xywh=[0,0,320,240],iou=0 if i==0 else 1,
                     center_error_pixels=None if i==0 else 0) for i in range(32)]
        result = scorer.first_frame_control(rows)
        self.assertFalse(result["initialization_available"])
        self.assertEqual(result["evaluation_frames"],31)
        self.assertEqual(result["groups"]["calibrated"]["mean_iou"],0)
        self.assertEqual(result["groups"]["uncalibrated"]["mean_iou"],1)
        self.assertEqual(result["groups"]["fixed_first_gt"]["mean_iou"],1)

if __name__ == "__main__":
    unittest.main()

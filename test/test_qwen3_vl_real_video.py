import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_qwen3_vl_real_video as scorer
import replay_qwen3_vl_real_video as replay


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

    def test_empty_intersection_is_not_a_center_hit(self):
        fitted = scorer.calibration([900,900,1000,1000], [0,0,32,24])
        empty = scorer.calibrate([0,0,100,100], fitted)
        self.assertIsNone(empty)
        self.assertEqual(scorer.measure_pixels(empty, [0,0,32,24]), (0.0, None))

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


class CausalScaleReplay(unittest.TestCase):
    def test_scale_update_and_missing_frame(self):
        # Native template 64 x 48. Twice the width alone leaves scale unchanged.
        rows = list(replay.predict([
            [400,400,600,600], [300,400,700,600], [300,300,700,700],
            None, [400,400,600,600],
        ], [128,96,64,48]))
        self.assertEqual(rows[0]["aspect_locked"], [128,96,192,144])
        self.assertEqual(rows[1]["fixed_size"], [128,96,192,144])
        self.assertEqual(rows[1]["aspect_locked"], [96,72,224,168])
        self.assertEqual(rows[1]["smoothed"], [112,84,208,156])
        self.assertIsNone(rows[2]["smoothed"])
        self.assertEqual(rows[3]["smoothed"], [120,90,200,150])

    def test_resize_clips_to_frame(self):
        row, = replay.predict([[400,400,600,600], [0,0,100,100]], [128,96,64,48])
        self.assertEqual(row["fixed_size"], [0,0,48,36])
        self.assertEqual(row["smoothed"], [0,0,40,30])

    def test_no_late_initialization_or_skipping(self):
        rows = [dict(frame=i, box=box, gt_xywh=[0,0,320,240])
                for i, box in enumerate([None, [0,0,1000,1000], None])]
        groups = replay.evaluate(rows)["groups"]
        self.assertEqual(groups["raw"]["mean_iou"], .5)
        self.assertEqual(groups["fixed_first_gt"]["valid"], 2)
        for key in ("calibrated", "fixed_size", "aspect_locked", "smoothed"):
            self.assertEqual(groups[key], dict(valid=0, mean_iou=0, iou_ge_05=0, center_le_20=0))

    def test_first_frame_only_and_prefix_invariance(self):
        rows = [dict(frame=i, box=[400,400,600,600], gt_xywh=[128,96,64,48]) for i in range(4)]
        prefix = replay.evaluate(rows[:3], frames=True)["frames"]
        rows[1]["gt_xywh"] = [0,0,10,10]
        rows[3]["box"] = [100,100,900,900]
        changed = replay.evaluate(rows, frames=True)["frames"]
        for original, new in zip(prefix, changed):
            for method, record in original["methods"].items():
                self.assertEqual(record["box_pixels"], new["methods"][method]["box_pixels"])

    def test_archived_baselines_and_scale_results(self):
        reports = replay.archived_scores()
        self.assertEqual([r["scale"] for r in reports], [1,2])
        for report in reports:
            results = replay.replay(report)["results"]
            self.assertEqual(set(results), {"david", "faceocc2"})
            for name, modes in results.items():
                self.assertEqual(set(modes), {"bf16", "mixed"})
                for precision, result in modes.items():
                    self.assertEqual(result["evaluation_frames"], 31)
                    self.assertNotIn("frames", result)
                    original = report["results"][name]["modes"][precision]
                    for key, metrics in original["first_frame_initialized"]["groups"].items():
                        group = result["groups"]["raw" if key == "uncalibrated" else key]
                        for metric, expected in metrics.items():
                            self.assertAlmostEqual(group[metric], expected)
        for name, expected in (("david", .7003), ("faceocc2", .5666)):
            smoothed = results[name]["bf16"]["groups"]["smoothed"]
            self.assertAlmostEqual(smoothed["mean_iou"], expected, places=4)


if __name__ == "__main__":
    unittest.main()

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import score_qwen3_vl_occlusion as s


class OcclusionScoringTests(unittest.TestCase):
    def setUp(self):
        # Geometry is checked separately. The unit fixtures test trace provenance.
        mock = patch.object(s, 'verify_video')
        self.addCleanup(mock.stop)
        mock.start()

    def fixture(self,directory,name):
        clip=directory/(name+'.mp4')
        clip.write_bytes(b'fixture provenance only')
        detections=[]
        for t in range(32):
            boxes=[[round(v*1000/scale) for v,scale in zip(s.truth(name,t,i),(160,128,160,128))]
                   for i in (0,1) if s.visible(name,t,i)]
            detections.append(boxes[::-1] if t%2 else boxes)
        try:
            result=s.associate(detections)
            reason=None
        except ValueError as error:
            result=None;reason=str(error)
        records=[dict(frame=t,raw=json.dumps([{'bbox_2d':b} for b in boxes]),retry=None,boxes=boxes)
                 for t,boxes in enumerate(detections)]
        report=dict(name=name,clip_sha256=hashlib.sha256(clip.read_bytes()).hexdigest(),records=records,result=result,reason=reason)
        return report

    def write(self,directory,name,report):
        (directory/(name+'.json')).write_text(json.dumps(report))

    def test_truth_and_overlong(self):
        with tempfile.TemporaryDirectory() as d:
            directory=Path(d)
            for name in s.NAMES:
                self.write(directory,name,self.fixture(directory,name))
                out=s.score(directory,name)
                self.assertEqual(out['status'],'rejected' if name=='too_long' else 'accepted')
                if name=='too_long':
                    self.assertTrue(out['overlong_rejection_confirmed'])
                    self.assertIsNone(out['identities'])
                else:
                    for identity in out['identities']:
                        self.assertEqual(identity['id_switches'],0)
                        self.assertEqual(identity['hallucinated_hidden'],0)
                        self.assertEqual(identity['reacquired'],identity['expected_reacquired'])
                        self.assertLess(identity['max_center_error_px'],0.12)

    def test_flip_retry_and_empty(self):
        with tempfile.TemporaryDirectory() as d:
            directory=Path(d);name='single_gap'
            report=self.fixture(directory,name)
            row=report['records'][0]
            flipped=[[1000-b[2],b[1],1000-b[0],b[3]] for b in row['boxes']]
            row.update(raw='invalid',retry=json.dumps([{'bbox_2d':b} for b in flipped]))
            self.write(directory,name,report)
            self.assertEqual(s.score(directory,name)['detection']['retry_valid'],1)
            self.assertEqual(s.parse('[]'),[])
            report['records'][1].update(raw='[]',retry='[]',boxes=[])
            self.write(directory,name,report)
            with self.assertRaises(ValueError):s.score(directory,name)

    def test_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            directory=Path(d);name='single_gap'
            for mutate in (lambda r:r.update(clip_sha256='bad'),
                           lambda r:r['records'][0].update(frame=2),
                           lambda r:r['result']['assignments'][0].__setitem__(0,0),
                           lambda r:r['records'][0]['boxes'][0].__setitem__(0,0)):
                report=self.fixture(directory,name);mutate(report);self.write(directory,name,report)
                with self.assertRaises(ValueError):s.score(directory,name)

    def test_filter_only_drops_outliers(self):
        first = [[10, 20, 110, 120], [850, 70, 950, 170]]
        full = [0, 0, 1000, 1000]
        filtered, kept, removed = s.filtered_association([first, [full, first[1]], [full]], 4)
        self.assertEqual(filtered, [first, first[1:], []])
        self.assertEqual(kept, [[0, 1], [1], []])
        self.assertEqual(removed, [[], [1], [1]])
        self.assertEqual(s.associate(filtered)["tracks"][0][1:], [None, None])
        with self.assertRaises(ValueError):
            s.filtered_association([first], float('nan'))

    def test_raw_validation(self):
        for raw in ('NaN','[{"bbox_2d":[false,0,1,1]}]','[{"bbox_2d":[0,0,0,1]}]',
                    '[{"bbox_2d":[0,0,1,1]},{"bbox_2d":[0,0,1,1]}]'):
            with self.assertRaises(ValueError):s.parse(raw)
        self.assertEqual(s.parse('```json\n{"bbox_2d":[0,0,1,1]}\n```'),[[0,0,1,1]])


if __name__=='__main__':unittest.main()

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import score_qwen3_vl_pairs as scorer


class PairScorerTests(unittest.TestCase):
    def fixture(self, key='opposite_2'):
        detections = []
        for i, frame in enumerate(scorer.INDICES):
            pair = [[round(v*1000/s) for v,s in zip(scorer.truth(key,frame,j),(128,96,128,96))] for j in (0,1)]
            detections.append(pair[::-1] if i % 2 else pair)
        result = scorer.association(detections)
        result['permutation_check'] = True
        result['motion'] = [{name: scorer.turns(scorer.INDICES, [scorer.center(b,a) for b in track],120)
                             for a,name in ((0,'horizontal'),(1,'vertical'))} for track in result['tracks']]
        records = [dict(frame=f, seconds=f/8, first_answer=json.dumps([{'bbox_2d':b} for b in pair]),
                        retry=None, boxes=pair) for f,pair in zip(scorer.INDICES,detections)]
        return dict(clip_sha256='digest', source_fps=8, total_frames=256,
                    records=records, result=result, reason=None)

    def score(self, report, key='opposite_2'):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'track.json'
            path.write_text(json.dumps(report))
            return scorer.score(path,key,'digest')

    def test_four_truth_tracks(self):
        for key in scorer.CLIPS.values():
            output = self.score(self.fixture(key),key)
            self.assertEqual(output['status'],'accepted')
            for identity in output['identities']:
                self.assertEqual(identity['id_switches'],0)
                self.assertEqual(identity['wrong_identity_frames'],0)
                self.assertLess(identity['max_center_error_px'],0.1)
                self.assertGreater(identity['min_iou'],0.98)
                self.assertEqual(identity['horizontal']['missed'],0)
                self.assertEqual(identity['horizontal']['extra'],0)

    def test_retry_and_missing(self):
        report = self.fixture()
        row = report['records'][0]
        row['retry'], row['first_answer'] = row['first_answer'], 'not JSON'
        output = self.score(report)
        self.assertEqual(output['counts']['retry_valid'],1)
        row['retry'], row['boxes'] = '[]', None
        report.update(result=None, reason='incomplete pair detection')
        output = self.score(report)
        self.assertEqual(output['status'],'rejected')
        self.assertEqual(output['detected_frames'],31)
        self.assertIsNone(output['identities'])

    def test_reflected_fallback(self):
        report = self.fixture()
        row = report["records"][1]
        row["first_answer"], row["retry"] = "[]", "[]"
        row["mirrored"] = json.dumps([{"bbox_2d": [1000-c,b,1000-a,d]}
                                      for a,b,c,d in row["boxes"]])
        self.assertEqual(self.score(report)["counts"]["reflection_valid"], 1)
        row["retry"] = row["mirrored"]
        with self.assertRaises(ValueError):
            self.score(report)

    def test_ambiguity_retains_quality(self):
        report = self.fixture()
        pair = [[100,100,200,200],[100,100,200,200]]
        # Distinct boxes with the same center are individually valid but unidentifiable.
        pair[1] = [110,110,190,190]
        row = report['records'][0]
        row.update(first_answer=json.dumps([{'bbox_2d':b} for b in pair]), boxes=pair)
        report.update(result=None,reason='ambiguous initial identities')
        output = self.score(report)
        self.assertEqual(output['status'],'rejected')
        self.assertEqual(output['detected_frames'],32)

    def test_tampering(self):
        for mutate in (
            lambda r: r.update(clip_sha256='bad'),
            lambda r: r['records'][0].update(frame=1),
            lambda r: r['records'][0].update(seconds=2),
            lambda r: r['records'][0]['boxes'][0].__setitem__(0,0),
            lambda r: r['result']['swapped'].__setitem__(0,True),
            lambda r: r['result']['margins'].__setitem__(0,0),
            lambda r: r['result']['motion'][0]['horizontal'].update(initial=0),
        ):
            report = self.fixture()
            mutate(report)
            with self.assertRaises(ValueError):
                self.score(report)

    def test_strict_parser(self):
        for payload in ('[{"bbox_2d":[true,0,10,10]},{"bbox_2d":[1,1,2,2]}]',
                        '[{"bbox_2d":[0,0,10,10]},{"bbox_2d":[0,0,10,10]}]',
                        '[{"bbox_2d":[0,0,10,10],"bbox_2d":[1,1,2,2]},{}]',
                        '[]','NaN'):
            with self.assertRaises(ValueError):
                scorer.parse_boxes(payload)
        raw=self.fixture()['records'][0]['first_answer']
        self.assertEqual(scorer.parse_boxes(raw),scorer.parse_boxes('```json\n'+raw+'\n```'))


if __name__ == '__main__':
    unittest.main()

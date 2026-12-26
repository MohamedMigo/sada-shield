from unittest import TestCase
from scripts.phase9_calibrate import select_threshold, operating_point


class ThresholdTests(TestCase):
    def test_validation_only_with_abstention(self):
        rows = [dict(split="validation",expected=y,score=s) for y,s in
                [(0,.5),(1,.7),(1,None),(None,.1)]]
        cut = select_threshold("validation", rows)
        self.assertEqual(cut,.7)
        self.assertEqual(operating_point(rows,cut)["coverage"],2/3)
        for split,inputs in [("test",rows),("validation",rows[:1]),
                             ("validation",rows+[dict(rows[0],split="test")]),
                             ("validation",rows+[dict(rows[1],score=float("nan"))])]:
            with self.assertRaises(ValueError):
                select_threshold(split, inputs)

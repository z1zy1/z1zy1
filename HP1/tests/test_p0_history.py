import unittest
from utils.p0_history import STEPS,REFERENCE,criterion,winner,check_scores


class HistoricalValidation(unittest.TestCase):
    def setUp(self):
        self.points = [dict(step=i,metrics=REFERENCE.copy(),score=0.0) for i in reversed(STEPS)]
        self.report = dict(points=self.points,step=1000,needs_rescore=True)
        self.scores = {p['step']:p['metrics'].copy() for p in self.points}

    def test_recompute(self):
        self.assertEqual(criterion(REFERENCE),0.)
        self.assertEqual(winner(self.points)['step'],1000)
        self.assertTrue(check_scores(self.report,self.scores)['exact'])
        self.points[0]['metrics']['SPICE'] += 1e-13
        self.assertEqual(winner(self.points)['step'],10000)

    def test_reject_wrong_scores(self):
        for bad in (float('nan'),float('inf'),-0.001,0.4375000000000001,True):
            self.scores[2000]['Bleu_4']=bad
            with self.assertRaises(ValueError):
                check_scores(self.report,self.scores)
        self.scores[2000].pop('Bleu_4')
        with self.assertRaises(ValueError):
            check_scores(self.report,self.scores)

    def test_incomplete(self):
        self.scores.pop(5000)
        with self.assertRaises(ValueError):
            check_scores(self.report,self.scores)
        with self.assertRaises(ValueError):
            winner(self.points[:-1])
        with self.assertRaises(ValueError):
            winner(self.points[:-1]+[self.points[0]])


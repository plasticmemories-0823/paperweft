"""Synthetic controls for per-document scoring and the predeclared rule."""
from __future__ import annotations

import unittest
import numpy as np

from scibranch.measure import paired, compare, counts
from scibranch.audit import check_profiles


def report(base, after, prior=.60, replay=True):
    return compare(base,after,prior,ranking="ner",replay=replay)


class TestMeasurements(unittest.TestCase):
    def setUp(self):
        self.control=np.array([[[60,100,100],[40,100,100]]] * 10,dtype=np.int64)
        self.winner=self.control.copy()
        self.winner[:,0,0]+=2

    def test_gate_and_control(self):
        r=report(self.control,self.winner)
        self.assertTrue(r["can_advance"])
        self.assertEqual(r["primary"]["wins"],[10,0])
        self.assertEqual(r["primary"]["ties"],[0,10])
        self.assertFalse(r["crosses_zero"])
        np.testing.assert_allclose(r["primary"]["paired_interval"],[[.02,0],[.02,0]])
        np.testing.assert_allclose(r["primary"]["omit_one_min"],[.02,0])
        self.assertFalse(report(self.control,self.control)["can_advance"])
        self.assertFalse(report(self.control,self.winner,replay=False)["can_advance"])
        self.assertFalse(report(self.control,self.winner,prior=.627)["can_advance"])

    def test_same_pooled_gain_different_article_support(self):
        same_gain=self.control.copy()
        same_gain[0,0,0]+=20
        r=report(self.control,same_gain)
        self.assertFalse(r["can_advance"])
        self.assertFalse(r["checks"]["paper_majority"])
        self.assertFalse(r["checks"]["all_omissions_positive"])
        self.assertTrue(r["crosses_zero"])
        self.assertEqual(r["primary"]["f1"],report(self.control,self.winner)["primary"]["f1"])

    def test_exact_noninferiority(self):
        x=self.winner.copy()
        x[:,1,0]-=1
        r=report(self.control,x)
        self.assertTrue(r["checks"]["minimum_gain"])
        self.assertFalse(r["checks"]["exact_change_limit"])
        self.assertFalse(r["can_advance"])

    def test_relation_metric_partition(self):
        pairs=np.concatenate((self.control,self.control),axis=1)
        n=np.concatenate((self.winner,self.control),axis=1)
        e=np.concatenate((self.control,self.winner),axis=1)
        self.assertFalse(compare(pairs,n,.60,ranking="re_plus",replay=True)["can_advance"])
        self.assertTrue(compare(pairs,e,.60,ranking="re_plus",replay=True)["can_advance"])

    def test_independent_audit_rejects_tampering(self):
        rng=np.random.default_rng(7121)
        samples=rng.integers(0,10,(4096,10)).tolist()
        r=report(self.control,self.winner,prior=0.7744693396226415,replay=False)
        check_profiles(r,"ner",False,samples)
        r["primary"]["counts"][0][0]-=1
        with self.assertRaises(ValueError):
            check_profiles(r,"ner",False,samples)

    def test_reject_mismatched_papers(self):
        for a in [self.winner[:-1],self.winner[:,:1],self.winner.astype(float)]:
            with self.assertRaises(ValueError):
                paired(self.control,a)
        b=self.winner.copy()
        b[1,0,2]+=1
        with self.assertRaises(ValueError):
            paired(self.control,b)
        bad=self.winner.copy()
        bad[2,0,0]+=99
        with self.assertRaises(ValueError):
            paired(self.control,bad)

    def test_overlap_and_direction(self):
        d={"doc_id":"demo","sentences":[["a","b","c","d"]],
           "ner":[[[0,1,"Dataset"],[2,3,"MLModel"]]],
           "relations":[[[2,3,0,1,"trainedOn"]]]}
        out={"doc_id":"demo","sentences":d["sentences"],
             "predicted_ner":[[[0,0,"Dataset"],[3,3,"MLModel"]]],
             "predicted_rel":[[[3,3,0,0,"trainedOn"]]]}
        self.assertEqual(counts([d],[out],4).tolist(),
                         [[[2,2,2],[0,2,2],[1,1,1],[0,1,1]]])
        out["predicted_rel"]=[[[0,0,3,3,"trainedOn"]]]
        self.assertEqual(counts([d],[out],4)[0,2,0],0)


if __name__=="__main__":
    unittest.main()

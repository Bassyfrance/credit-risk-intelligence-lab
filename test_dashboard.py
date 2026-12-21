"""Deterministic tests for packaged evidence and synthetic bin arithmetic."""
import unittest
from pathlib import Path
import math
from dashboard_core import (ROOT,verify,load_scorecard,preset,score_synthetic,pd_from_score,threshold,REF,CHALL,csv)
class DashboardTests(unittest.TestCase):
    def test_package(self):
        self.assertGreater(verify(),20)
    def test_scale(self):
        cfg,_=load_scorecard()
        self.assertAlmostEqual(pd_from_score(600,cfg),1/21,places=12)
        self.assertAlmostEqual(pd_from_score(620,cfg),1/41,places=12)
        self.assertAlmostEqual(pd_from_score(560,cfg),1/6,places=12)
    def test_synthetic_bin_scenarios(self):
        cfg,table=load_scorecard()
        scores=[]
        for mode in ("Lower-points bins","Middle-points bins","Higher-points bins"):
            val=score_synthetic(cfg,table,preset(table,cfg,mode))
            self.assertTrue(0<val["pd"]<1)
            self.assertEqual(len(val["rows"]),11)
            self.assertLessEqual(len(val["reasons"]),3)
            self.assertEqual(len({v["concept"] for v in val["reasons"]}),len(val["reasons"]))
            self.assertTrue(all(v["points_lost"]>=5 for v in val["reasons"]))
            scores.append(val["score"])
        self.assertEqual(scores,sorted(scores))
    def test_invalid_bin(self):
        cfg,table=load_scorecard()
        z=preset(table,cfg,"Middle-points bins")
        z[cfg["feature_order"][0]]="INVALID"
        with self.assertRaises(ValueError):score_synthetic(cfg,table,z)
    def test_frozen_threshold(self):
        self.assertAlmostEqual(threshold(5),1/6)
        with self.assertRaises(ValueError):threshold(7)
    def test_aggregate_counts(self):
        z=csv("reliability_bins.csv")
        for m in (REF,CHALL):
            self.assertEqual(z[z.model.eq(m)].records.sum(),3058)
            self.assertEqual(z[z.model.eq(m)].defaults.sum(),711)
if __name__=="__main__":unittest.main()

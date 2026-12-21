import unittest
import pandas as pd
from streamlit.testing.v1 import AppTest
from pathlib import Path
from reporting_ui import fairness_summary,readable_range,age_calibration,age_context,format_difference,reason_text
class ReportingTests(unittest.TestCase):
    def test_fairness(self):
        z=pd.read_csv("evidence/fairness_flag_replication.csv")
        for part in ("decision_validation","holdout"):
            s=fairness_summary(z,part)
            self.assertIn("XGBoost, under-30",s)
            self.assertIn("Neither model is endorsed",s)
            self.assertIn("Scorecard, under-30",s)
    def test_range_display(self):
        self.assertEqual(readable_range("At most 0.018217944444444443 (ratio units)","mean_bill_limit_ratio"),"At most 1.8% (rounded)")
    def test_age_context(self):
        h=pd.read_csv("evidence/holdout_group_metrics.csv")
        v=pd.read_csv("evidence/validation_group_metrics.csv")
        self.assertEqual(len(age_calibration(h)),8)
        s=age_context(h,v)
        self.assertIn("21.81%",s)
        self.assertIn("23.43%",s)
        self.assertIn("+2.21 pp",s)
        self.assertIn("+1.92 pp",s)
        self.assertIn("not causal",s)
        self.assertIn("+4.70 pp",s)
        self.assertIn("+4.32 pp",s)
    def test_precision_and_words(self):
        self.assertEqual(format_difference(.000017,"log_loss"),"+0.00002")
        self.assertEqual(format_difference(-.002479,"brier_score"),"-0.0025")
        self.assertIn("1.8%",reason_text({"feature":"mean_bill_limit_ratio","reason":"Low recorded mean bill-to-limit ratio: At most 0.018217944444444443 (ratio units)."}))
        self.assertIn("5 of 6",reason_text({"feature":"zero_payment_count","reason":"No payment recorded in 5 of six observed months."}))
    def test_seven_pages(self):
        app=AppTest.from_file(str(Path("streamlit_app.py").resolve()),default_timeout=90)
        app.run()
        for page in ["Overview","Synthetic scorecard","Model performance","Decision economics","Fairness audit","Explanation analysis","Evidence & limitations"]:
            self.assertFalse(app.exception,str(app.exception))
            app.sidebar.radio[0].set_value(page);app.run()
            self.assertFalse(app.exception,f"{page}: {app.exception}")
            print("PASS:",page)
        app.sidebar.radio[0].set_value("Synthetic scorecard");app.run()
        for mode in ["Higher-points bins","Lower-points bins","Middle-points bins"]:
            app.selectbox[0].set_value(mode);app.run()
            self.assertFalse(app.exception,str(app.exception))
        app.sidebar.radio[0].set_value("Fairness audit");app.run()
        for partition in ["Decision validation","Independent holdout"]:
            radio=next(r for r in app.radio if r.label=="Partition")
            radio.set_value(partition);app.run()
            self.assertFalse(app.exception,str(app.exception))
if __name__=="__main__":unittest.main()

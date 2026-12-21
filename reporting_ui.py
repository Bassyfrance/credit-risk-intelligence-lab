"""Presentation-only helpers for frozen aggregate evidence."""
import math
import re
import pandas as pd

REF="B2C_scorecard_F1"
CHALL="B4_xgboost_F1"
DISPLAY_METRICS={"roc_auc":"ROC-AUC","average_precision":"Average precision","gini":"Gini","ks":"KS statistic","brier_score":"Brier score","log_loss":"Log loss","mean_pd":"Mean predicted PD","calibration_gap":"Calibration gap","ece_10_bins":"ECE (10 bins)"}
SHORT_FEATURES={"latest_repayment_status":"Latest status","prior_positive_delay_count":"Prior delay months","zero_payment_count":"Zero-payment months","mean_payment_amount":"Mean payment","credit_limit":"Credit limit","payment_to_positive_bill_ratio":"Payment / bill ratio","mean_bill_limit_ratio":"Mean bill / limit","bill_change_six_month":"6-month bill change","latest_bill_limit_ratio":"Latest bill / limit","zero_bill_count":"Zero-bill months","max_bill_amount":"Maximum bill"}

def _flag(v):
    s=str(v).strip().lower()
    if s not in ("true","false","1","0"):raise ValueError("Unexpected screening flag")
    return s in ("true","1")
def _row(flags,model,group,ref):
    z=flags[(flags.model==model)&(flags.group==group)&(flags.reference==ref)&(flags.metric=="FPR")]
    if len(z)!=1:raise ValueError("Missing or duplicate FPR contrast")
    return z.iloc[0]
def fairness_summary(flags,partition):
    if partition not in ("decision_validation","holdout"):raise ValueError("Unexpected partition")
    rows=[("Scorecard, under-30 vs 30–39",_row(flags,REF,"Under 30","30–39")),("XGBoost, under-30 vs 30–39",_row(flags,CHALL,"Under 30","30–39")),("XGBoost, male vs female",_row(flags,CHALL,"Male","Female"))]
    messages=[]
    for label,row in rows:
        e,lo,hi=[float(row[f"{k}_{partition}"]) for k in ("estimate","ci_lower","ci_upper")]
        if not all(math.isfinite(v) for v in (e,lo,hi)) or not lo<=e<=hi:raise ValueError("Invalid frozen interval")
        flag=_flag(row[f"absolute_flag_{partition}"])
        if partition=="holdout" and _flag(row["same_direction_screen_replication"]):
            status="validation flag replicated"
        elif flag:status="meets pointwise screening rule" if partition=="decision_validation" else "meets descriptive holdout screening rule"
        else:status="does not meet screening rule"
        if not flag and lo>0:status+="; interval remains positive"
        messages.append(f"{label}: {100*e:+.1f} pp (95% CI {100*lo:+.1f} to {100*hi:+.1f} pp; {status}).")
    scope="Independent holdout (descriptive only)" if partition=="holdout" else "Decision validation"
    return scope+": "+" ".join(messages)+" Neither model is endorsed. These are pointwise screens, not causal or legal findings."

NUMBER=re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?")
def readable_range(value,feature):
    if feature in ("mean_bill_limit_ratio","latest_bill_limit_ratio","payment_to_positive_bill_ratio") and "(ratio units)" in value:
        # Rendering only: preserve exact edges in archived table. Add explicit approximation.
        def fmt(m):
            v=100*float(m.group());d=1 if abs(v)>=.1 or v==0 else 3
            return f"{v:.{d}f}%"
        return NUMBER.sub(fmt,value.replace(" (ratio units)",""))+" (rounded)"
    if "NT$" in value:
        return NUMBER.sub(lambda m:f"{float(m.group()):,.0f}",value)+" (rounded)"
    return value
def reason_text(item):
    f=item["feature"];s=str(item["reason"])
    if f=="prior_positive_delay_count":
        s=s.replace("Recorded positive repayment-delay statuses in ","Recorded payment delays in ").replace("of the five prior months","of the previous 5 months")
    if f in ("mean_bill_limit_ratio","latest_bill_limit_ratio","payment_to_positive_bill_ratio"):
        s=readable_range(s,f).replace("(rounded).","(rounded)")
    elif "NT$" in s:s=readable_range(s,f)
    s=s.replace("of six observed months","of 6 observed months")
    if f=="mean_bill_limit_ratio" and s.startswith("Low recorded mean bill-to-limit ratio: At most "):
        match=re.search(r"At most ([+-]?[0-9.]+%)",s)
        if match:s=f"Very low recorded bill relative to the credit limit (approximately {match.group(1)} or less)."
    return s

GAP="calibration_gap_mean_PD_minus_observed_rate"
def age_calibration(df):
    z=df[df.dimension.eq("age")].copy()
    cols=["model","group","records","observed_default_rate","mean_PD",GAP]
    z=z[cols]
    if len(z)!=8 or z.duplicated(["model","group"]).any() or set(z.model)!={REF,CHALL}:
        raise ValueError("Unexpected age calibration inventory")
    if set(z.group)!={"Under 30","30–39","40–49","50+"}:
        raise ValueError("Unexpected age groups")
    if not (z.mean_PD-z.observed_default_rate-z[GAP]).abs().lt(1e-10).all():
        raise ValueError("Frozen age calibration gap mismatch")
    return z

def age_context(holdout,validation):
    h=age_calibration(holdout);v=age_calibration(validation)
    def one(z,m,g):
        return z[(z.model==m)&(z.group==g)].iloc[0]
    hu,hr=one(h,REF,"Under 30"),one(h,REF,"30–39")
    vu,vr=one(v,REF,"Under 30"),one(v,REF,"30–39")
    su,sr=hu,hr
    xu,xr=one(h,CHALL,"Under 30"),one(h,CHALL,"30–39")
    if not (hu.observed_default_rate<hr.observed_default_rate and vu.observed_default_rate>vr.observed_default_rate and su[GAP]>0 and xu[GAP]>0 and sr[GAP]<0 and xr[GAP]<0):
        raise ValueError("Unexpected archived age calibration pattern")
    def per(v):return f"{100*v:.2f}%"
    def pp2(v):return f"{100*v:+.2f} pp"
    return (f"Under-30 accounts had higher observed default prevalence than ages 30–39 on decision validation ({per(vu.observed_default_rate)} vs {per(vr.observed_default_rate)}), but lower prevalence on the independent holdout ({per(hu.observed_default_rate)} vs {per(hr.observed_default_rate)}). "
            f"Both models nevertheless show positive estimated under-30 wrong-decline gaps on both partitions. On the holdout the scorecard and XGBoost overpredict under-30 mean default prevalence by {pp2(su[GAP])} and {pp2(xu[GAP])}, respectively; both underpredict the reference group ({pp2(sr[GAP])}, {pp2(xr[GAP])}). "
            f"The relative calibration disparities (under-30 minus 30–39) are {pp2(su[GAP]-sr[GAP])} for the scorecard and {pp2(xu[GAP]-xr[GAP])} for XGBoost. These group-level estimates are consistent with the observed wrong-decline disparities despite the lower holdout prevalence for under-30 accounts. Mean PD includes all accounts; the wrong-decline rate is conditional on observed non-default. Group calibration estimates are descriptive, without intervals in this report; they are not causal findings or proof that miscalibration caused wrong declines. Neither model is endorsed for operational lending.")

def format_difference(v,metric):
    d=4 if metric=="brier_score" else 3
    if not math.isfinite(float(v)):return "Not reported"
    while v!=0 and round(float(v),d)==0 and d<12:d+=1
    return f"{v:+.{d}f}"

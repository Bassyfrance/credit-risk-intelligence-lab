"""Pure, testable scoring and evidence helpers. No real-account input."""
import hashlib
import json
import math
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
REF="B2C_scorecard_F1"
CHALL="B4_xgboost_F1"
LABELS={REF:"Scorecard",CHALL:"XGBoost"}
FEATURE_LABELS={
 "latest_repayment_status":"Latest repayment status",
 "prior_positive_delay_count":"Prior positive-delay months",
 "zero_payment_count":"Months with zero recorded payments",
 "mean_payment_amount":"Mean recorded payment",
 "credit_limit":"Recorded credit limit",
 "payment_to_positive_bill_ratio":"Aggregate payment / positive bill ratio",
 "mean_bill_limit_ratio":"Mean bill / limit ratio",
 "bill_change_six_month":"Six-month bill change",
 "latest_bill_limit_ratio":"Latest bill / limit ratio",
 "zero_bill_count":"Months with zero recorded bills",
 "max_bill_amount":"Maximum recorded bill",
}
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def verify(root=ROOT):
    m=json.loads((root/"PROJECT_MANIFEST.json").read_text(encoding="utf-8"))
    if not m["research_only"] or m["operational_lending_endorsed"] is not False:
        raise ValueError("Screening restriction missing")
    count=0
    for rel,expected in m["files_sha256"].items():
        p=(root/rel).resolve()
        if not p.is_relative_to(root.resolve()) or not p.is_file() or digest(p)!=expected:
            raise ValueError(f"Package fingerprint mismatch: {rel}")
        count+=1
    return count
def csv(name,root=ROOT,**kwargs):
    return pd.read_csv(root/"evidence"/name,**kwargs)
def norm_bin(v):
    s=str(v)
    try:
        n=float(s)
        if math.isfinite(n) and n.is_integer():return str(int(n))
    except ValueError:pass
    return s
def flag(v):
    return str(v).strip().lower() in ("true","1")
def load_scorecard(root=ROOT):
    cfg=json.loads((root/"evidence/scorecard_parameters.json").read_text(encoding="utf-8"))
    points=csv("scorecard_points.csv",root,dtype={"bin":str})
    reasons=csv("reason_mapping.csv",root,dtype={"bin":str})
    points["bin"]=points.bin.map(norm_bin)
    reasons["bin"]=reasons.bin.map(norm_bin)
    if len(points)!=61 or len(reasons)!=61 or points.duplicated(["feature","bin"]).any() or reasons.duplicated(["feature","bin"]).any():
        raise ValueError("Scorecard or reason inventory mismatch")
    combined=points.merge(reasons,on=["feature","bin"],validate="one_to_one")
    if len(combined)!=61 or set(combined.feature)!=set(cfg["feature_order"]) or len(cfg["feature_order"])!=11:
        raise ValueError("Feature inventory mismatch")
    p=np_array(combined.points_exact)
    if not all(math.isfinite(v) for v in p):raise ValueError("Nonfinite contribution")
    combined["points_lost"]=combined.groupby("feature").points_exact.transform("max")-combined.points_exact
    if combined.points_loss_exact.isna().any() or (combined.points_lost-combined.points_loss_exact).abs().max()>1e-7:
        raise ValueError("Archived loss mismatch")
    return cfg,combined
def np_array(seq):
    return [float(x) for x in seq]
def pd_from_score(score,cfg):
    z=(cfg["reference_score"]-score)*math.log(2)/cfg["pdo"]-math.log(cfg["reference_good_bad_odds"])
    if z>=0:return 1/(1+math.exp(-z))
    e=math.exp(z);return e/(1+e)
def threshold(ratio):
    if ratio not in (3,5,10):raise ValueError("Unsupported cost ratio")
    return 1/(1+ratio)
def preset(table,cfg,kind):
    if kind not in ("Higher-points bins","Middle-points bins","Lower-points bins"):
        raise ValueError("Unknown synthetic scenario")
    out={}
    for feature in cfg["feature_order"]:
        z=table[table.feature.eq(feature)].sort_values(["points_exact","bin"])
        ix={"Higher-points bins":len(z)-1,"Middle-points bins":len(z)//2,"Lower-points bins":0}[kind]
        out[feature]=str(z.iloc[ix].bin)
    return out
def score_synthetic(cfg,table,selected):
    if set(selected)!=set(cfg["feature_order"]):raise ValueError("Exactly 11 characteristics required")
    rows=[]
    for f in cfg["feature_order"]:
        z=table[table.feature.eq(f)&table.bin.eq(norm_bin(selected[f]))]
        if len(z)!=1:raise ValueError("Invalid bin selection")
        rows.append(z.iloc[0].to_dict())
    score=float(cfg["base_points"])+math.fsum(float(z["points_exact"]) for z in rows)
    pd_value=pd_from_score(score,cfg)
    candidates={}
    all_zero_bills=norm_bin(selected["zero_bill_count"])=="6"
    for z in rows:
        loss=float(z["points_lost"])
        if loss<5 or flag(z["semantic_suppressed"]):continue
        concept="limited_recorded_activity" if z["feature"]=="zero_payment_count" and all_zero_bills else z["concept"]
        item=dict(feature=z["feature"],points_lost=loss,concept=concept,reason=z["plain_language_reason"])
        # Same frozen descending loss and feature-name tie break.
        if concept not in candidates or (-loss,z["feature"])<(-candidates[concept]["points_lost"],candidates[concept]["feature"]):
            candidates[concept]=item
    ordered=sorted(candidates.values(),key=lambda z:(-z["points_lost"],z["feature"]))[:3]
    return {"score":score,"pd":pd_value,"rows":rows,"reasons":ordered}

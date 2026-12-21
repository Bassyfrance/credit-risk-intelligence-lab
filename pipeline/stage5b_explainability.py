"""CR5b: frozen scorecard and XGBoost explanations, aggregate only, Outcome C binding."""
import argparse
import hashlib
import json
import runpy
import tempfile
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit

POLICY_SHA="86f79c39b312f8d63a4bcf21fbe43310069ba920720d741c7e9d841585658aa5"
CR5A_SHA="6a266d5545fcc8d4d8a98f311d926bc258b2a41811b5a41cbb0fe080934bd351"
CR4_SHA="16d2971262d081597525123e3ac325942224fa8b04abe9f8938dd48fa1fa0c8a"
CR3_SHA="b038cb65f0c0f113990a4db351f4bfc3b729dc0f8805435888d5268cb825b2d4"
COARSE_SHA="0635f96133d2faba635a387b049e09a5ddca23b876d4bbaa7e628fb342dcaa17"
F1_SHA="9fd95d33f5d3d7c492aedb06d3a01d709baa83828d536c55632240ef014d4ada"
PART_SHA="67ce61a08c8051e7ad7e7bf75c037362f297c7784e66eee22a5cf54e5125630b"
REF,CHALL="B2C_scorecard_F1","B4_xgboost_F1"
T=1/6
FACTOR=20/np.log(2)
TOL=1e-5

def need(ok,msg):
    if not ok:raise RuntimeError(msg)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def checked(p,d):
    need(p.is_file(),f"Missing: {p}")
    need(sha(p)==d,f"Fingerprint mismatch: {p}")
    return p
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def snapshot(paths):return {str(p):sha(p) for base in paths for p in sorted(base.rglob("*")) if p.is_file()}
def err(a,b):
    a,b=np.asarray(a),np.asarray(b)
    need(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),"Invalid equivalence inputs")
    return float(np.max(np.abs(a-b)))

def unwrap_specs(obj,expected=None):
    # Existing stage schemas may store the specifications directly or under a named wrapper.
    if isinstance(obj,dict) and expected and set(expected)<=set(obj):return obj
    for k in ("specifications","woe_specifications","coarse_specifications","features"):
        if isinstance(obj,dict) and k in obj:
            v=obj[k]
            if expected is None or (isinstance(v,dict) and set(expected)<=set(v)):return v
    return obj

def find_column(df,candidates,description):
    for c in candidates:
        if c in df.columns:return c
    raise RuntimeError(f"Cannot identify {description}; available columns: {list(df.columns)}")

def make_w(X,coarse,root):
    dev=runpy.run_path(str(root/"pipeline/stage2_development.py"))
    pts=runpy.run_path(str(root/"pipeline/stage2_3_points_scorecard.py"))
    cs=runpy.run_path(str(root/"pipeline/stage2_4_coarse_scorecard.py"))
    order=coarse["original_feature_order"]; retained=coarse["retained_feature_order"]
    original=read(checked(root/coarse["original_woe_path"],coarse["original_woe_sha256"]))
    specs=read(checked(root/coarse["coarse_specifications_path"],coarse["coarse_specifications_sha256"]))
    original=unwrap_specs(original,order)
    specs=unwrap_specs(specs)
    Wnative,Wnamed,bins=pts["transform_with_bins"](X[order],original,dev["transform_woe"],order)
    W, bins2=cs["apply_coarse_woe"](X[order],Wnamed,bins,specs,retained)
    W=pd.DataFrame(np.asarray(W),index=X.index,columns=retained)
    if isinstance(bins2,pd.DataFrame):
        bins2=bins2.loc[:,retained].copy()
        bins2.index=X.index
    else:
        bins2=pd.DataFrame(bins2,index=X.index,columns=retained)
    need(np.isfinite(W.to_numpy()).all(),"Nonfinite WoE")
    return W,bins2

def exact_points(W,bins,model,table,retained):
    fc=find_column(table,["feature","characteristic","feature_name"],"points-table feature")
    bc=find_column(table,["bin","bin_label","bin_id","bin_key","category"],"points-table bin")
    pc=find_column(table,["points_exact","exact_points","exact_bin_points","bin_points_exact","point_contribution_exact","points"],"exact points")
    # Require unrounded numeric points to match the fitted logistic model.
    tb=table[[fc,bc,pc]].rename(columns={fc:"feature",bc:"bin",pc:"points_exact"}).copy()
    tb["feature"]=tb.feature.astype(str);tb["bin"]=tb.bin.astype(str)
    tb["points_exact"]=pd.to_numeric(tb.points_exact,errors="raise")
    need(set(tb.feature)==set(retained) and not tb.duplicated(["feature","bin"]).any() and np.isfinite(tb.points_exact).all(),"Invalid frozen scorecard points table")
    beta=np.asarray(model.coef_).reshape(-1);intercept=float(np.asarray(model.intercept_).item())
    need(len(beta)==len(retained) and np.all(beta>0),"Unexpected scorecard coefficients")
    if hasattr(model,"feature_names_in_"):need(list(model.feature_names_in_)==list(retained),"Model feature order mismatch")
    actual=pd.DataFrame(-FACTOR*W.to_numpy()*beta,index=W.index,columns=retained)
    # Check all observed bins against the exact archived per-bin lookup. Fail closed
    # if the lookup is rounded or a bin name cannot be resolved.
    lookup_error=0.
    for feature in retained:
        mapping=tb[tb.feature.eq(feature)].set_index("bin").points_exact
        value=bins[feature].astype(str).map(mapping)
        if value.isna().any():
            # Python/CSV numeric representations can differ (e.g. '1.0' vs '1').
            # Resolve only when exactly one archived bin has that numeric label.
            def resolve(s):
                if s in mapping:return mapping[s]
                try: z=float(s)
                except ValueError:return np.nan
                match=[]
                for name,v in mapping.items():
                    try:
                        if float(name)==z:match.append(v)
                    except ValueError:pass
                return match[0] if len(match)==1 else np.nan
            value=bins[feature].astype(str).map(resolve)
        need(value.notna().all(),f"Unmatched archived bins for {feature}: {bins.loc[value.isna(),feature].astype(str).unique().tolist()}")
        lookup_error=max(lookup_error,err(value.to_numpy(),actual[feature].to_numpy()))
        # Use the identical archived float on both sides of the loss subtraction.
        # This avoids classifying floating-point dust in the best bin as a reason.
        actual[feature]=value.to_numpy()
    need(lookup_error<=1e-8,f"Archived point lookup mismatch: {lookup_error}")
    best=tb.groupby("feature").points_exact.max().reindex(retained)
    lost=best-actual
    need(lost.min().min()>=-1e-8,"Negative points lost")
    lost=lost.clip(lower=0)
    base=600-FACTOR*np.log(20)-FACTOR*intercept
    score=base+actual.sum(axis=1)
    pd_reconstruction=expit((600-score)/FACTOR-np.log(20))
    return actual,lost,base,score,pd_reconstruction,tb,lookup_error

def tree_shap(model,X,features,expected_p):
    # Use the same frozen preprocessing and booster as the sklearn pipeline.
    classifier=model.steps[-1][1]
    preprocess=model[:-1]
    z=preprocess.transform(X)
    names=list(preprocess.get_feature_names_out())
    need(z.shape[1]==len(names),"Encoded feature name count mismatch")
    booster=classifier.get_booster()
    dm=xgb.DMatrix(z,feature_names=booster.feature_names)
    kw={}
    # Respect best_iteration if an existing estimator stores it (no new fitting).
    try: bi=classifier.best_iteration
    except (AttributeError,ValueError):bi=None
    if bi is not None:kw["iteration_range"]=(0,int(bi)+1)
    margins=booster.predict(dm,output_margin=True,**kw)
    contrib=booster.predict(dm,pred_contribs=True,**kw)
    need(contrib.shape==(len(X),len(names)+1),"Unexpected TreeSHAP shape")
    margin_error=err(contrib.sum(axis=1,dtype=float),margins)
    prob_error=err(expit(contrib.sum(axis=1,dtype=float)),expected_p)
    need(margin_error<=TOL and prob_error<=TOL,f"TreeSHAP reconstruction failed: {margin_error}, {prob_error}")
    mapped={}
    for i,name in enumerate(names):
        stripped=str(name).split("__")[-1]
        if stripped in features: f=stripped
        elif stripped.startswith("latest_repayment_status_"):f="latest_repayment_status"
        else:raise RuntimeError(f"Unmapped encoded feature: {name}")
        mapped.setdefault(f,[]).append(i)
    need(set(mapped)==set(features),"Encoded features do not match frozen policy")
    grouped=pd.DataFrame({f:contrib[:,cols].sum(axis=1,dtype=float) for f,cols in mapped.items()},index=X.index)
    need(err(grouped.sum(axis=1).to_numpy()+contrib[:,-1],margins)<=TOL,"Grouped SHAP mismatch")
    return grouped,margin_error,prob_error

def family_sum(frame,families):
    return pd.DataFrame({family:frame[[c for c in cols if c in frame]].sum(axis=1)
        for family,cols in families.items()},index=frame.index)

def rank(row,k=3):
    # Do not rank zero or negative contributions. Exact ties alphabetical.
    return sorted((str(c) for c,v in row.items() if float(v)>0),key=lambda c:(-float(row[c]),c))[:k]

def agreement(a,b):
    records=[]
    for i in range(len(a)):
        x,y=rank(a.iloc[i]),rank(b.iloc[i]);sx,sy=set(x),set(y)
        both=bool(sx and sy);u=sx|sy;inter=sx&sy
        records.append(dict(top1=float(x[0]==y[0]) if both else np.nan,
            overlap=len(inter),jaccard=len(inter)/len(u) if u else np.nan,
            no_overlap=not bool(inter),no_scorecard_reason=not bool(sx),no_xgboost_reason=not bool(sy),both_empty=not bool(u)))
    frame=pd.DataFrame(records)
    need(len(frame)>0,"No jointly declined observations")
    return dict(jointly_declined=len(frame),top1_agreement_valid_n=int(frame.top1.notna().sum()),
        top1_agreement_rate=float(frame.top1.mean()) if frame.top1.notna().any() else None,
        mean_top3_overlap=float(frame.overlap.mean()),jaccard_valid_n=int(frame.jaccard.notna().sum()),
        mean_top3_jaccard=float(frame.jaccard.mean()) if frame.jaccard.notna().any() else None,
        no_overlap_count=int(frame.no_overlap.sum()),no_overlap_rate=float(frame.no_overlap.mean()),
        no_scorecard_reason=int(frame.no_scorecard_reason.sum()),no_xgboost_reason=int(frame.no_xgboost_reason.sum()),both_empty=int(frame.both_empty.sum()))

def reason_summary(lost,mask):
    counts={f:[0,0,0] for f in lost}
    n=int(mask.sum()); no_reason=0
    for _,row in lost.loc[mask].iterrows():
        chosen=rank(row)
        if not chosen:no_reason+=1
        for i,f in enumerate(chosen):counts[f][i]+=1
    result=[]
    for f,v in counts.items():
        result.append(dict(feature=f,declines=n,rank1_count=v[0],rank2_count=v[1],rank3_count=v[2],any_top3_count=sum(v),top3_rate=sum(v)/n if n else np.nan,mean_points_lost=float(lost.loc[mask,f].mean())))
    return pd.DataFrame(result).sort_values(["any_top3_count","feature"],ascending=[False,True]),no_reason

def plot_global(scorecard,shap,families,out):
    s=family_sum(scorecard,families).mean().sort_values()
    t=family_sum(shap,families).abs().mean().sort_values()
    fig,axes=plt.subplots(1,2,figsize=(11,4.7))
    for ax,v,title,color,xlabel in [(axes[0],s,"Scorecard — adverse points lost","#007FA3","Mean points lost"),(axes[1],t,"XGBoost — absolute family SHAP","#009E83","Mean absolute log-odds contribution")]:
        ax.barh([x.replace("_"," ").title() for x in v.index],v.values,color=color)
        ax.set_title(title);ax.set_xlabel(xlabel);ax.grid(axis="x",alpha=.18)
    fig.suptitle("Explanation families on jointly declined clients",fontweight="bold")
    fig.text(.5,.025,"Different reference baselines and units; magnitudes are not directly comparable. Historical research only.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.08,1,.93))
    for ext in ("png","svg","pdf"):fig.savefig(out/f"Figure_01_Explanation_Families.{ext}",dpi=250,bbox_inches="tight")
    plt.close(fig)

def main(root):
    r=root/"reports";s5=r/"stage5";a=s5/"CR5a";out=s5/"CR5b"
    need(not out.exists(),f"Output exists; preserved: {out}")
    policy=read(checked(s5/"preregistered_fairness_policy.json",POLICY_SHA))
    fr=read(checked(a/"CR5a_fairness_freeze.json",CR5A_SHA))
    need(fr["policy_sha256"]==POLICY_SHA and fr["cr4_freeze_sha256"]==CR4_SHA and fr["cr3_freeze_sha256"]==CR3_SHA,"CR5a lineage mismatch")
    for name,digest in fr["output_sha256"].items():checked(a/name,digest)
    preliminary=read(a/"preliminary_fairness_disposition.json")
    need(preliminary["provisional_CR5a_screen_outcome"]=="C" and preliminary["xgboost_promotion"]=="PROHIBITED" and preliminary["deployment_ready"] is False,"Unexpected CR5a disposition")
    need(preliminary==fr["preliminary_disposition"],"Disposition lineage mismatch")
    f4=read(checked(r/"stage4/decision_policy_freeze.json",CR4_SHA))
    f3=read(checked(r/"stage3_final/calibration_freeze.json",CR3_SHA))
    coarse=read(checked(r/"stage2_4/coarse_scorecard_freeze.json",COARSE_SHA))
    need(f3["coarse_scorecard_freeze_sha256"]==COARSE_SHA and f4["calibration_freeze_sha256"]==CR3_SHA,"Prior freeze linkage mismatch")
    need(f3["selected_methods"]=={REF:"identity",CHALL:"identity"},"Unexpected calibrators")
    model_path=checked(root/coarse["model_path"],coarse["model_sha256"])
    xgb_path=checked(root/"models/development/B4_xgboost_F1.joblib",coarse["xgboost_sha256"])
    need(f3["scorecard_sha256"]==sha(model_path) and f3["xgboost_sha256"]==sha(xgb_path),"Model hashes differ across freezes")
    checked(root/"pipeline/stage2_4_coarse_scorecard.py",coarse["portable_source_sha256"])
    table_path=checked(r/"stage2_4/coarse_points_table.csv",coarse["points_table_sha256"])
    checked(r/"stage2_4/point_lookup.json",coarse["point_lookup_sha256"])
    checked(r/"stage2_4/scorecard_scaling.json",coarse["scaling_sha256"])
    source4=checked(root/"pipeline/stage4_decision_analysis.py",f4["portable_source_sha256"])
    protected=snapshot([a,r/"stage4",r/"stage3_final",r/"stage2_4",root/"models"])
    print("PASS: CR5a, original models and points evidence verified. Outcome C is binding.",flush=True)
    helper=runpy.run_path(str(source4));ids,y,groups,probs,_=helper["frozen_decision_predictions"](root)
    ids=np.asarray(ids).reshape(-1);y=np.asarray(y,dtype=int).reshape(-1);groups=np.asarray(groups).reshape(-1)
    probs={m:np.asarray(probs[m],dtype=float).reshape(-1) for m in (REF,CHALL)}
    need(len(ids)==2985 and len(set(ids))==2985 and y.sum()==654 and len(set(groups))==2921,"Unexpected decision population")
    part=pd.read_csv(checked(root/"data/partitions/frozen_partition_assignments.csv",PART_SHA)).set_index("ID",verify_integrity=True)
    need(part.loc[ids,"partition"].eq("decision_validation").all(),"Wrong evaluation population")
    need(np.array_equal(part.loc[ids,"profile_group"].astype(str).to_numpy(),groups.astype(str)),"Profile alignment failed")
    families=policy["explainability"]["families"]
    features=coarse["original_feature_order"];retained=coarse["retained_feature_order"]
    need(len(features)==30 and len(retained)==11 and set(features)=={c for cols in families.values() for c in cols} and sum(map(len,families.values()))==30,"Feature-family or scorecard mapping mismatch")
    fp=checked(root/"data/features/F1_sql_engineered_features_v2.parquet",F1_SHA)
    X=pd.read_parquet(fp,columns=["ID"]+features,filters=[("ID","in",ids.tolist())]).set_index("ID",verify_integrity=True).loc[ids,features]
    need(len(X)==2985,"Feature alignment failed")
    W,bins=make_w(X,coarse,root)
    model=joblib.load(model_path)
    table=pd.read_csv(table_path)
    actual,lost,base,points,point_pd,tb,lookup_error=exact_points(W,bins,model,table,retained)
    point_error=err(point_pd,probs[REF])
    native_error=err(model.predict_proba(W)[:,1],probs[REF])
    need(max(point_error,native_error)<=1e-10,"Scorecard reconstruction differs from CR4")
    print(f"PASS: Scorecard exact points, max PD error {point_error:.3g}",flush=True)
    xm=joblib.load(xgb_path)
    # Preserve the original input order stored by the pipeline, not the family order.
    x_order=list(getattr(xm,"feature_names_in_",features))
    need(set(x_order)==set(features),"Unexpected XGBoost input feature order")
    shp,margin_error,shap_prob_error=tree_shap(xm,X[x_order],features,probs[CHALL])
    print(f"PASS: TreeSHAP margin error {margin_error:.3g}; PD error {shap_prob_error:.3g}",flush=True)
    sc_decl=probs[REF]>=T; x_decl=probs[CHALL]>=T; both=sc_decl&x_decl
    need(sc_decl.sum()==1113 and x_decl.sum()==1250,"Frozen decline counts mismatch")
    reason,no_reason=reason_summary(lost,sc_decl)
    sfam=family_sum(lost,families);xfam=family_sum(shp,families)
    agree=agreement(sfam.loc[both],xfam.loc[both])
    global_shap=pd.DataFrame({"feature":shp.columns,"mean_absolute_shap":shp.abs().mean().to_numpy(),"mean_signed_shap":shp.mean().to_numpy()}).sort_values("mean_absolute_shap",ascending=False)
    global_fam=pd.DataFrame({"family":xfam.columns,"mean_absolute_shap":xfam.abs().mean().to_numpy(),"mean_signed_shap":xfam.mean().to_numpy()})
    # Model-bin wording is intentionally neutral and does not imply a causal or monotonic change.
    labels={f:f.replace("_"," ").capitalize() for f in retained}
    labels["latest_repayment_status"]="Latest recorded repayment status category"
    labels["zero_payment_count"]="Recorded zero-payment count category"
    best=tb.groupby("feature").points_exact.max()
    wording=tb.copy();wording["max_points"]=wording.feature.map(best)
    wording["points_lost"]=wording.max_points-wording.points_exact
    wording["neutral_reason_text"]=[f"{labels[f]}: recorded bin {b} received fewer model points than its highest-points frozen bin." if loss>0 else "Highest-points model bin; no adverse reason." for f,b,loss in zip(wording.feature,wording.bin,wording.points_lost)]
    wording["wording_review_status"]="MANUAL_REVIEW_REQUIRED_BEFORE_DASHBOARD"
    wording["causal_or_regulatory_reason"]=False
    # A manual wording audit is deliberately not represented as completed automatically.
    final={"outcome":"C","cr5a_disposition_preserved":True,"scorecard_confirmed_for_decision_use":False,
        "xgboost_promotion":"PROHIBITED","deployment_ready":False,"research_benchmark_models":[REF,CHALL],
        "research_reference_model":REF,"research_reference_not_operational_champion":True,
        "reason":"Unshared scorecard FPR screen under frozen pointwise policy; requires independent replication. Explainability cannot reverse Outcome C.",
        "multiplicity":"16 pointwise screens; no multiplicity adjustment pre-registered; flags require replication.",
        "wording_review":"Manual wording review required before dashboard display; no real-client local explanations exported.",
        "holdout_evaluation":"LOCKED_PENDING_CR5b_REVIEW"}
    with tempfile.TemporaryDirectory(prefix=".CR5b_",dir=s5) as tmp:
        dest=Path(tmp)/"report";dest.mkdir()
        reason.to_csv(dest/"scorecard_reason_frequency.csv",index=False)
        wording.to_csv(dest/"scorecard_reason_wording_audit.csv",index=False)
        global_shap.to_csv(dest/"xgboost_shap_importance.csv",index=False)
        global_fam.to_csv(dest/"xgboost_family_importance.csv",index=False)
        pd.DataFrame([agree]).to_csv(dest/"explanation_family_agreement.csv",index=False)
        (dest/"final_model_selection.json").write_text(json.dumps(final,indent=2)+"\n")
        plot_global(lost.loc[both],shp.loc[both],families,dest)
        checks={"scorecard_point_lookup_max_error":lookup_error,"scorecard_point_pd_error":point_error,"scorecard_model_pd_error":native_error,
            "xgboost_raw_margin_max_error":margin_error,"xgboost_pd_max_error":shap_prob_error,"scorecard_declines":int(sc_decl.sum()),
            "xgboost_declines":int(x_decl.sum()),"jointly_declined":int(both.sum()),"scorecard_declines_without_reason":int(no_reason)}
        (dest/"explanation_integrity_checks.json").write_text(json.dumps(checks,indent=2)+"\n")
        need(protected==snapshot([a,r/"stage4",r/"stage3_final",r/"stage2_4",root/"models"]),"Protected evidence changed")
        checked(s5/"preregistered_fairness_policy.json",POLICY_SHA)
        freeze={"status":"COMPLETE_EXPLANATION_ANALYSIS","policy_sha256":POLICY_SHA,"cr5a_freeze_sha256":CR5A_SHA,"cr4_freeze_sha256":CR4_SHA,
            "portable_source_sha256":sha(Path(__file__).resolve()),"evaluation_records":len(ids),"final_disposition":"C","wording_review":"PENDING_MANUAL_REVIEW",
            "classifier_retraining":False,"calibrator_refitting":False,"threshold_retuning":False,"holdout_evaluated":False,"row_level_export":False,
            "integrity_checks":checks,"output_sha256":{p.name:sha(p) for p in sorted(dest.iterdir())}}
        (dest/"CR5b_explainability_freeze.json").write_text(json.dumps(freeze,indent=2)+"\n")
        need(not out.exists(),"Destination appeared during execution");dest.rename(out)
    print("\nSCORECARD TOP-THREE REASON FREQUENCIES")
    print(reason.to_string(index=False))
    print("\nXGBOOST GLOBAL TREE-SHAP")
    print(global_shap.to_string(index=False))
    print("\nCROSS-MODEL FAMILY AGREEMENT")
    print(json.dumps(agree,indent=2))
    print("\nINTEGRITY CHECKS")
    print(json.dumps(checks,indent=2))
    print("\nFINAL RESEARCH DISPOSITION:",final["outcome"])
    print("PASS: Outcome C preserved; no model promoted; holdout locked.")
    print("CR5b freeze SHA-256:",sha(out/"CR5b_explainability_freeze.json"))
    print("NEXT: Review reason wording and CR5b output before CR6.")

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--root",required=True,type=Path)
    main(parser.parse_args().root.resolve())

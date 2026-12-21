"""CR6: one locked historical holdout evaluation; no model selection or tuning."""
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
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

CR5B1_SHA="9e5b53933b4b888b6f428c20bd724f6d2c83c9d0e12a39c8a73c186dddd4790c"
CR5B_SHA="3ae71449d69cdf4c180131fc7362aa8788eaf0bac3a8d3547d32eb61a33cb966"
CR5A_SHA="6a266d5545fcc8d4d8a98f311d926bc258b2a41811b5a41cbb0fe080934bd351"
POLICY_SHA="86f79c39b312f8d63a4bcf21fbe43310069ba920720d741c7e9d841585658aa5"
CR4_SHA="16d2971262d081597525123e3ac325942224fa8b04abe9f8938dd48fa1fa0c8a"
CR3_SHA="b038cb65f0c0f113990a4db351f4bfc3b729dc0f8805435888d5268cb825b2d4"
COARSE_SHA="0635f96133d2faba635a387b049e09a5ddca23b876d4bbaa7e628fb342dcaa17"
PART_SHA="67ce61a08c8051e7ad7e7bf75c037362f297c7784e66eee22a5cf54e5125630b"
F1_SHA="9fd95d33f5d3d7c492aedb06d3a01d709baa83828d536c55632240ef014d4ada"
RAW_SHA="30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
REF,CHALL=MODELS=("B2C_scorecard_F1","B4_xgboost_F1")
RATIOS=(3,5,10);EPS=1e-12

def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def checked(p,d):
    need(p.is_file(),f"Missing: {p}");need(sha(p)==d,f"Fingerprint mismatch: {p}");return p
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def write_once(p,obj):
    payload=(json.dumps(obj,indent=2,ensure_ascii=False)+"\n").encode("utf-8")
    if p.exists():need(p.read_bytes()==payload,f"Conflicting frozen file: {p}")
    else:
        with p.open("xb") as f:f.write(payload)
    return sha(p)
def output_verified(folder,freeze):
    for name,d in freeze["output_sha256"].items():checked(folder/name,d)
def divide(a,b):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=np.asarray(b)!=0)

def weighted_discrimination(y,p,w):
    # Group equal scores before computing weighted AP and ROC KS.
    ix=np.argsort(-p,kind="stable");s=p[ix];a=y[ix].astype(bool);ww=w[:,ix]
    starts=np.r_[0,np.flatnonzero(np.diff(s)!=0)+1]
    pos=np.add.reduceat(ww*a,starts,axis=1);neg=np.add.reduceat(ww*(~a),starts,axis=1)
    tp=np.cumsum(pos,axis=1);fp=np.cumsum(neg,axis=1)
    totalp=tp[:,-1];totaln=fp[:,-1]
    precision=divide(tp,tp+fp)
    precision=np.nan_to_num(precision,nan=0.)
    ap=divide((pos*precision).sum(axis=1),totalp)
    tpr=divide(tp,totalp[:,None]);fpr=divide(fp,totaln[:,None])
    ks=np.max(tpr-fpr,axis=1)
    # Concordance with half credit for score ties.
    auc=divide((neg*(tp-.5*pos)).sum(axis=1),totalp*totaln)
    return auc,ap,ks

def metrics(y,p,w):
    n=w.sum(axis=1);obs=divide(w@y,n);mean=divide(w@p,n)
    auc,ap,ks=weighted_discrimination(y,p,w)
    q=np.clip(p,EPS,1-EPS)
    ll=-(y*np.log(q)+(1-y)*np.log1p(-q))
    ece=np.zeros(len(w))
    for i in range(10):
        mask=np.minimum(np.floor(p*10).astype(int),9)==i
        ece+=np.abs(w[:,mask]@(p[mask]-y[mask]))
    return dict(roc_auc=auc,average_precision=ap,gini=2*auc-1,ks=ks,
        brier_score=divide(w@((p-y)**2),n),log_loss=divide(w@ll,n),
        mean_pd=mean,observed_default_rate=obs,calibration_gap=mean-obs,ece_10_bins=divide(ece,n))

def calibration_diagnostic(y,p):
    z=logit(np.clip(p,EPS,1-EPS))
    def opt(design,offset):
        def fun(beta):
            eta=design@beta+offset
            return float(np.sum(np.logaddexp(0,eta)-y*eta)),design.T@(expit(eta)-y)
        ans=minimize(fun,np.zeros(design.shape[1]),jac=True,method="BFGS",options={"gtol":1e-6,"maxiter":1000})
        need(np.isfinite(ans.x).all() and np.max(np.abs(fun(ans.x)[1]))<1e-3,"Calibration diagnostic regression failed")
        return ans.x
    a,b=opt(np.column_stack([np.ones(len(y)),z]),np.zeros(len(y)))
    citl=opt(np.ones((len(y),1)),z)[0]
    return dict(calibration_intercept=float(a),calibration_slope=float(b),calibration_in_the_large=float(citl),
        diagnostic_only=True)

def calibration_bins(y,p):
    labels=np.minimum(np.floor(p*10).astype(int),9);rows=[]
    for i in range(10):
        a=labels==i
        if not a.any():continue
        rows.append(dict(bin=i,lower=i/10,upper=(i+1)/10,records=int(a.sum()),defaults=int(y[a].sum()),mean_pd=float(p[a].mean()),observed_default_rate=float(y[a].mean())))
    return rows

def decision(y,p,w,ratio):
    threshold=1/(ratio+1);decline=p>=threshold;approve=~decline
    fn=y*approve;fp=(1-y)*decline;tp=y*decline;tn=(1-y)*approve
    n=w.sum(axis=1)
    a=w@approve;d=w@decline;FN=w@fn;FP=w@fp;TP=w@tp;TN=w@tn
    cost=ratio*fn+fp;exp=np.where(decline,1-p,ratio*p)
    baseline_a=ratio*(w@y)*1000/n;baseline_d=(w@(1-y))*1000/n
    baseline=np.minimum(baseline_a,baseline_d);obs=1000*(w@cost)/n
    return dict(approval_rate=a/n,default_rate_among_approved=divide(FN,a),FPR=divide(FP,FP+TN),TPR=divide(TP,TP+FN),
        precision=divide(TP,TP+FP),observed_cost_per_1000=obs,model_expected_cost_per_1000=1000*(w@exp)/n,
        approve_all_cost_per_1000=baseline_a,decline_all_cost_per_1000=baseline_d,
        best_trivial_cost_per_1000=baseline,relative_saving_vs_best_trivial=divide(baseline-obs,baseline),
        hypothetical_approvals=a,hypothetical_declines=d,TP=TP,FP=FP,TN=TN,FN=FN)

def fig_report(y,probs,bins,out):
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.6))
    for m,color,label in [(REF,"#007FA3","Scorecard"),(CHALL,"#009E83","XGBoost")]:
        p=probs[m];fpr,tpr,_=roc_curve(y,p)
        axes[0].plot(fpr,tpr,color=color,label=f"{label} (AUC {roc_auc_score(y,p):.3f})")
        precision,recall,_=precision_recall_curve(y,p)
        axes[1].plot(recall,precision,color=color,label=f"{label} (AP {average_precision_score(y,p):.3f})")
        g=bins[bins.model.eq(m)]
        axes[2].plot(g.mean_pd,g.observed_default_rate,"o-",color=color,label=label)
    axes[0].plot([0,1],[0,1],"--",color="grey");axes[0].set(xlabel="False positive rate",ylabel="True positive rate",title="ROC discrimination")
    axes[1].axhline(y.mean(),ls="--",color="grey",label=f"Prevalence {y.mean():.3f}");axes[1].set(xlabel="Recall",ylabel="Precision",title="Precision–recall")
    axes[2].plot([0,1],[0,1],"--",color="grey");axes[2].set(xlabel="Mean predicted PD",ylabel="Observed default rate",title="Calibration (10 equal-width bins)")
    for ax in axes:
        ax.set_xlim(0,1);ax.set_ylim(0,1.02);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("Final independent historical holdout — frozen models",fontweight="bold")
    fig.text(.5,.025,"n = 3,058 | 711 defaults | No retraining, recalibration or reselection | Outcome C unchanged",ha="center",fontsize=9)
    fig.tight_layout(rect=[0,.06,1,.93])
    for ext in ("png","svg","pdf"):fig.savefig(out/f"Figure_01_Final_Holdout_Performance.{ext}",dpi=250,bbox_inches="tight")
    plt.close(fig)

def main(root):
    r=root/"reports";s=r/"stage5";out=r/"stage6"
    need(not out.exists(),f"Final holdout already exists; preserved: {out}")
    pp=checked(s/"preregistered_fairness_policy.json",POLICY_SHA)
    a=read(checked(s/"CR5a/CR5a_fairness_freeze.json",CR5A_SHA))
    b=read(checked(s/"CR5b/CR5b_explainability_freeze.json",CR5B_SHA))
    b1=read(checked(s/"CR5b_1/CR5b_1_reporting_freeze.json",CR5B1_SHA))
    for folder,fr in [(s/"CR5a",a),(s/"CR5b",b),(s/"CR5b_1",b1)]:output_verified(folder,fr)
    checked(s/"CR5b_1_reporting_policy.json",b1["reporting_policy_sha256"])
    need(a["preliminary_disposition"]["provisional_CR5a_screen_outcome"]=="C" and b["final_disposition"]==b1["final_disposition"]=="C","Outcome C mismatch")
    need(b1["original_cr5b_freeze_sha256"]==CR5B_SHA and b["cr5a_freeze_sha256"]==CR5A_SHA,"CR5 linkage mismatch")
    final=read(s/"CR5b/final_model_selection.json")
    need(final["outcome"]=="C" and final["deployment_ready"] is False,"Unexpected final model disposition")
    f4=read(checked(r/"stage4/decision_policy_freeze.json",CR4_SHA));f3=read(checked(r/"stage3_final/calibration_freeze.json",CR3_SHA))
    coarse=read(checked(r/"stage2_4/coarse_scorecard_freeze.json",COARSE_SHA))
    need(f4["calibration_freeze_sha256"]==CR3_SHA and f3["coarse_scorecard_freeze_sha256"]==COARSE_SHA,"Model freeze lineage mismatch")
    checked(r/"stage4/decision_validation_predictive_metrics.csv",f4["predictive_metrics_sha256"])
    checked(r/"stage3_final/calibration_oof_metrics.csv",f3["calibration_metrics_sha256"])
    checked(r/"stage4/frozen_policy_decisions.csv",f4["decision_results_sha256"])
    sb=checked(root/"pipeline/stage5b_explainability.py",b["portable_source_sha256"])
    sa=checked(root/"pipeline/stage5a_fairness_proxy.py",a["source_sha256"])
    helper=runpy.run_path(str(sb));fair=runpy.run_path(str(sa))
    protected=helper["snapshot"]([s,r/"stage4",r/"stage3_final",r/"stage2_4",root/"models"])
    sm=checked(root/coarse["model_path"],coarse["model_sha256"])
    xm=checked(root/"models/development/B4_xgboost_F1.joblib",coarse["xgboost_sha256"])
    need(sha(sm)==f3["scorecard_sha256"] and sha(xm)==f3["xgboost_sha256"],"Frozen model digest mismatch")
    need(f3["selected_methods"]=={REF:"identity",CHALL:"identity"},"Unexpected calibration methods")
    for m in MODELS:
        artifact=f3["calibrator_artifacts"][m]
        cp=checked(root/artifact["path"],artifact["sha256"])
        need(joblib.load(cp)["method"]=="identity","Unexpected calibrator content")
    tablep=checked(r/"stage2_4/coarse_points_table.csv",coarse["points_table_sha256"])
    checked(root/"pipeline/stage2_4_coarse_scorecard.py",coarse["portable_source_sha256"])
    checked(root/"pipeline/stage4_decision_analysis.py",f4["portable_source_sha256"])
    checked(r/"stage2_4/point_lookup.json",coarse["point_lookup_sha256"])
    checked(r/"stage2_4/scorecard_scaling.json",coarse["scaling_sha256"])
    # Freeze scope before reading holdout features/outcomes. Recovery may only use identical source/policy.
    policy={"id":"CR6-v1.0","partition":"holdout","expected_records":3058,"expected_defaults":711,
        "models":list(MODELS),"calibration":"identity, both models","primary_ratio":5,"primary_threshold":1/6,"sensitivity_ratios":list(RATIOS),
        "bootstrap":{"unit":"financial profile group","seed":2027,"repetitions":2000,"interval":"paired pointwise percentile 95%"},
        "metrics":["ROC-AUC","AP","Gini","KS max(TPR-FPR)","Brier","log loss","ECE ten equal-width bins","calibration intercept/slope/in-the-large diagnostic","decision costs and trivial benchmarks","demographic replication using CR5 fixed references"],
        "demographic_replication":"Descriptive secondary holdout assessment only, same pointwise screen with no multiplicity adjustment; no champion decision/reversal. Insufficient precision reported.",
        "trivial_baseline":"Best of always approve and always decline on the observed holdout outcomes, a retrospective reference; no policy selection.",
        "final_disposition":"C","deployment_ready":False,"no_model_reselection":True,"no_threshold_retuning":True,"no_calibration_refitting":True,"no_classifier_retraining":True,"no_row_level_export":True,
        "cr5b_1_freeze_sha256":CR5B1_SHA,"portable_source_sha256":sha(Path(__file__).resolve())}
    psha=write_once(r/"stage6_holdout_policy.json",policy)
    write_once(r/"stage6_holdout_access_record.json",{"status":"AUTHORISE_FROZEN_EVALUATION_ONLY","policy_sha256":psha,"source_sha256":policy["portable_source_sha256"],"recovery":"Identical script/policy only, never retune or rerun a completed evaluation."})
    print("PASS: Final holdout protocol and access record frozen. Outcome C binding.",flush=True)
    part=pd.read_csv(checked(root/"data/partitions/frozen_partition_assignments.csv",PART_SHA)).set_index("ID",verify_integrity=True)
    hold=part[part.partition.eq("holdout")];ids=hold.index.to_numpy();groups=hold.profile_group.astype(str).to_numpy()
    need(len(ids)==3058 and len(set(ids))==3058 and len(set(groups))==2923,"Holdout inventory mismatch")
    need(not set(groups)&set(part.loc[~part.partition.eq("holdout"),"profile_group"].astype(str)),"Holdout profile overlap")
    rawp=checked(root/"data/raw/default of credit card clients.xls",RAW_SHA)
    raw=pd.read_excel(rawp,header=1,usecols=["ID","SEX","AGE","default payment next month"]).set_index("ID",verify_integrity=True).loc[ids]
    y=raw["default payment next month"].to_numpy(dtype=int)
    need(y.sum()==711 and set(np.unique(y))=={0,1},"Holdout outcome count mismatch")
    demo=fair["demographics"](raw,ids)
    features=coarse["original_feature_order"];retained=coarse["retained_feature_order"]
    fp=checked(root/"data/features/F1_sql_engineered_features_v2.parquet",F1_SHA)
    X=pd.read_parquet(fp,columns=["ID"]+features,filters=[("ID","in",ids.tolist())]).set_index("ID",verify_integrity=True).loc[ids,features]
    need(len(X)==3058 and len(features)==30 and len(retained)==11,"Holdout features mismatch")
    W,bins=helper["make_w"](X,coarse,root);scorecard=joblib.load(sm);xgb=joblib.load(xm)
    ps=scorecard.predict_proba(W)[:,1]
    _,_,_,_,reconstruction,_,point_lookup_error=helper["exact_points"](W,bins,scorecard,pd.read_csv(tablep),retained)
    point_pd_error=helper["err"](reconstruction,ps);need(point_pd_error<=1e-10,"Holdout points reconstruction failed")
    order=list(getattr(xgb,"feature_names_in_",features));need(set(order)==set(features),"Unexpected XGBoost features")
    px=xgb.predict_proba(X[order])[:,1]
    probs={REF:np.asarray(ps,dtype=float),CHALL:np.asarray(px,dtype=float)}
    need(all(len(p)==len(y) and np.isfinite(p).all() and np.all((p>=0)&(p<=1)) for p in probs.values()),"Invalid PDs")
    print("PASS: Independent holdout inference complete. No model fitting.",flush=True)
    w=fair["group_bootstrap"](groups);ci=fair["intervals"]
    metric_rows=[];calrows=[];binrows=[];allm={};comparisons=[]
    for m,p in probs.items():
        vals=metrics(y,p,w);allm[m]=vals
        need(abs(vals["roc_auc"][0]-roc_auc_score(y,p))<1e-12 and abs(vals["average_precision"][0]-average_precision_score(y,p))<1e-12,"Weighted metric check failed")
        for k,v in vals.items():metric_rows.append(dict(model=m,metric=k,**ci(v)))
        calrows.append(dict(model=m,**calibration_diagnostic(y,p)))
        binrows.extend([dict(model=m,**row) for row in calibration_bins(y,p)])
    for k in allm[REF]:
        comparisons.append(dict(metric=k,contrast="XGBoost minus scorecard",**ci(allm[CHALL][k]-allm[REF][k])))
    mdf=pd.DataFrame(metric_rows);cdf=pd.DataFrame(calrows);bdf=pd.DataFrame(binrows);cmp=pd.DataFrame(comparisons)
    decisions=[];decision_ci=[];costcomp=[]
    for ratio in RATIOS:
        dd={m:decision(y,p,w,ratio) for m,p in probs.items()}
        for m,vals in dd.items():
            row=dict(model=m,cost_ratio=ratio,threshold=1/(ratio+1),**{k:float(v[0]) for k,v in vals.items()})
            row["best_trivial_policy"]="approve_all" if row["approve_all_cost_per_1000"]<=row["decline_all_cost_per_1000"] else "decline_all"
            decisions.append(row)
            for k,v in vals.items():
                if k not in ("hypothetical_approvals","hypothetical_declines","TP","FP","TN","FN"):
                    decision_ci.append(dict(model=m,cost_ratio=ratio,metric=k,**ci(v)))
        ref=dd[REF]["observed_cost_per_1000"];ch=dd[CHALL]["observed_cost_per_1000"]
        costcomp.append(dict(cost_ratio=ratio,contrast="Scorecard minus XGBoost; positive favors XGBoost",**ci(ref-ch),
            **{"relative_"+k:v for k,v in ci(divide(ref-ch,ref)).items()}))
    ddf=pd.DataFrame(decisions)
    groups_df,group_ci,gaps,paired,warnings=fair["fairness"](y,probs,demo,w)
    # Assess the two frozen validation flags on holdout as descriptive replication only.
    old=pd.read_csv(s/"CR5a/fairness_gap_comparison.csv")
    old=old[old.metric.isin(["FPR","TPR"])][["model","dimension","group","reference","metric","estimate","ci_lower","ci_upper","absolute_flag"]]
    new=gaps[gaps.metric.isin(["FPR","TPR"])][["model","dimension","group","reference","metric","estimate","ci_lower","ci_upper","absolute_flag"]]
    replication=old.merge(new,on=["model","dimension","group","reference","metric"],suffixes=("_decision_validation","_holdout"),validate="one_to_one")
    replication["same_direction_screen_replication"]=replication.absolute_flag_decision_validation & replication.absolute_flag_holdout & (np.sign(replication.estimate_decision_validation)==np.sign(replication.estimate_holdout))
    rep_scope="Descriptive pointwise screening only; original Outcome C unchanged regardless of replication."
    replication["interpretation"]=rep_scope
    gaps["precision_interpretation"]=np.where(gaps.inconclusive,"Insufficient support or valid bootstrap draws",
        np.where((gaps.ci_lower<=0)&(gaps.ci_upper>=0)&((gaps.ci_lower<-.05)|(gaps.ci_upper>.05)),
            "Insufficient precision to rule out a material gap", "Pointwise descriptive interval"))
    pre=pd.read_csv(r/"stage4/decision_validation_predictive_metrics.csv").set_index("model")
    comparison=mdf[mdf.metric.isin(["roc_auc","average_precision","brier_score","log_loss"])].copy()
    comparison["decision_validation_value"]=[float(pre.loc[m,k]) for m,k in zip(comparison.model,comparison.metric)]
    comparison["holdout_minus_decision_validation"]=comparison.estimate-comparison.decision_validation_value
    del w
    with tempfile.TemporaryDirectory(prefix=".stage6_",dir=r) as tmp:
        dest=Path(tmp)/"report";dest.mkdir()
        files={"holdout_predictive_metrics":mdf,"holdout_paired_predictive_differences":cmp,"holdout_calibration_diagnostics":cdf,
            "holdout_reliability_bins":bdf,"holdout_frozen_policy_decisions":ddf,"holdout_decision_metric_intervals":pd.DataFrame(decision_ci),
            "holdout_paired_cost_differences":pd.DataFrame(costcomp),"holdout_group_metrics":groups_df,"holdout_group_metric_intervals":group_ci,
            "holdout_fairness_contrasts":gaps,"holdout_paired_fairness_contrasts":paired,"holdout_calibration_warnings":warnings,
            "holdout_descriptive_flag_replication":replication,"holdout_vs_decision_validation":comparison}
        for name,df in files.items():df.to_csv(dest/(name+".csv"),index=False)
        fig_report(y,probs,bdf,dest)
        need(protected==helper["snapshot"]([s,r/"stage4",r/"stage3_final",r/"stage2_4",root/"models"]),"Protected evidence changed")
        checked(pp,POLICY_SHA);checked(r/"stage6_holdout_policy.json",psha)
        manifest={"status":"FINAL_HOLDOUT_COMPLETE","policy_sha256":psha,"portable_source_sha256":sha(Path(__file__).resolve()),
            "cr5b_1_freeze_sha256":CR5B1_SHA,"records":len(ids),"defaults":int(y.sum()),"financial_profile_groups":len(set(groups)),
            "point_lookup_error":point_lookup_error,"point_pd_reconstruction_error":point_pd_error,
            "holdout_evaluated":True,"classifier_retraining":False,"calibrator_refitting":False,"threshold_retuning":False,"model_reselection":False,
            "final_disposition":"C","deployment_ready":False,"row_level_export":False,
            "output_sha256":{p.name:sha(p) for p in sorted(dest.iterdir())}}
        (dest/"holdout_evaluation_freeze.json").write_text(json.dumps(manifest,indent=2)+"\n")
        need(not out.exists(),"Output appeared unexpectedly");dest.rename(out)
    print("\nFINAL HOLDOUT PREDICTIVE METRICS AND 95% CIs");print(mdf.to_string(index=False))
    print("\nCALIBRATION DIAGNOSTICS (NOT REFITTING)");print(cdf.to_string(index=False))
    print("\nFROZEN DECISIONS — HYPOTHETICAL COST");print(ddf[["model","cost_ratio","approval_rate","default_rate_among_approved","observed_cost_per_1000","best_trivial_cost_per_1000","relative_saving_vs_best_trivial"]].to_string(index=False))
    print("\nPAIRED COST DIFFERENCES");print(pd.DataFrame(costcomp).to_string(index=False))
    print("\nFLAG REPLICATION — DESCRIPTIVE ONLY");print(replication[replication.absolute_flag_decision_validation].to_string(index=False))
    print("\nPASS: Final holdout evaluated once under frozen rules.")
    print("PASS: Outcome C preserved; no reselection or deployment endorsement.")
    print("Holdout freeze SHA-256:",sha(out/"holdout_evaluation_freeze.json"))
    print("NEXT: CR7 — Documentation and model card.")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True)
    main(p.parse_args().root.resolve())

"""CR5a: frozen research fairness screens and auxiliary proxy diagnostics."""
import argparse
import hashlib
import json
import runpy
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

POLICY_SHA = "86f79c39b312f8d63a4bcf21fbe43310069ba920720d741c7e9d841585658aa5"
CR4_SHA = "16d2971262d081597525123e3ac325942224fa8b04abe9f8938dd48fa1fa0c8a"
CR3_SHA = "b038cb65f0c0f113990a4db351f4bfc3b729dc0f8805435888d5268cb825b2d4"
PART_SHA = "67ce61a08c8051e7ad7e7bf75c037362f297c7784e66eee22a5cf54e5125630b"
F1_SHA = "9fd95d33f5d3d7c492aedb06d3a01d709baa83828d536c55632240ef014d4ada"
RAW_SHA = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
REF, CHALL = MODELS = ("B2C_scorecard_F1","B4_xgboost_F1")
AGE = ["Under 30","30–39","40–49","50+"]
SEX = ["Female","Male"]
NBOOT, SEED, MIN_VALID = 2000,2027,1900
THRESHOLD = 1/6

def need(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def checked(p,d):
    need(p.is_file(),f"Missing: {p}")
    need(sha(p)==d,f"Fingerprint mismatch: {p}")
    return p

def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))

def snapshot(paths):
    return {str(p):sha(p) for base in paths for p in sorted(base.rglob("*")) if p.is_file()}

def div(a,b):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=np.asarray(b)!=0)

def intervals(v):
    valid=np.asarray(v[1:])[np.isfinite(v[1:])]
    lo,hi=(np.quantile(valid,[.025,.975]) if len(valid)>=MIN_VALID else (np.nan,np.nan))
    return dict(estimate=float(v[0]),ci_lower=float(lo),ci_upper=float(hi),valid_bootstrap=int(len(valid)))

def auc_weights(y,score,w):
    # Weighted Mann-Whitney AUC with exact midranks for tied scores.
    if not len(y): return np.full(w.shape[0],np.nan)
    order=np.argsort(score,kind="stable")
    s=score[order]; yy=y[order].astype(bool); ww=w[:,order]
    starts=np.r_[0,np.flatnonzero(np.diff(s)!=0)+1]
    pos=np.add.reduceat(ww*yy,starts,axis=1)
    neg=np.add.reduceat(ww*(~yy),starts,axis=1)
    earlier=np.cumsum(neg,axis=1)-neg
    return div((pos*(earlier+.5*neg)).sum(axis=1),pos.sum(axis=1)*neg.sum(axis=1))

def group_stats(y,p,w):
    decline=p>=THRESHOLD
    n=w.sum(axis=1); d=w@y; good=n-d
    approved=w@(~decline); missed=w@(y*(~decline)); caught=d-missed
    fp=w@((1-y)*decline)
    mean=div(w@p,n); obs=div(d,n)
    return dict(records=n,defaults=d,nondefaults=good,observed_default_rate=obs,
        approval_rate=div(approved,n),default_rate_among_approved=div(missed,approved),
        TPR=div(caught,d),FPR=div(fp,good),mean_PD=mean,
        calibration_gap_mean_PD_minus_observed_rate=mean-obs,
        Brier_score=div(w@((p-y)**2),n),ROC_AUC=auc_weights(y,p,w),
        approved_count=approved)

def group_bootstrap(groups):
    _,code=np.unique(groups.astype(str),return_inverse=True)
    k=int(code.max())+1
    rng=np.random.default_rng(SEED)
    w=np.ones((NBOOT+1,len(groups)),dtype=np.float64)
    for i in range(1,NBOOT+1):
        w[i]=np.bincount(rng.integers(0,k,k),minlength=k)[code]
    return w

def flag(v):
    d=intervals(v)
    return (np.isfinite(d["ci_lower"]) and abs(d["estimate"])>.05 and
            (d["ci_lower"]>0 or d["ci_upper"]<0))

def band(auc):
    return "weak" if auc<.60 else "moderate" if auc<=.70 else "strong"

def demographics(raw, ids):
    d=raw.loc[ids,["SEX","AGE"]].copy()
    need(d.index.tolist()==ids.tolist() and d.notna().all().all(),"Demographic alignment/missingness failure")
    need(set(d.SEX.unique()) <= {1,2} and d.AGE.between(21,79).all(),"Unexpected demographic coding")
    d["sex"]=d.SEX.map({1:"Male",2:"Female"})
    d["age"]=pd.cut(d.AGE,[0,30,40,50,np.inf],labels=AGE,right=False).astype(str)
    d["intersection"]=d.sex+" | "+d.age
    return d

def fairness(y, probs, demo, w):
    levels={"sex":SEX,"age":AGE,"intersection":[f"{s} | {a}" for s in SEX for a in AGE]}
    stats={}; rows=[]; cis=[]; gaps=[]; comparisons=[]; warnings=[]
    count_keys={"records","defaults","nondefaults","approved_count"}
    for m,p in probs.items():
        for dim,labels in levels.items():
            for g in labels:
                mask=demo[dim].to_numpy()==g
                stats[m,dim,g]=group_stats(y[mask],p[mask],w[:,mask])
            best=np.max(np.stack([stats[m,dim,g]["approval_rate"] for g in labels]),axis=0)
            for g in labels:
                a=stats[m,dim,g]; a["adverse_impact_ratio"]=div(a["approval_rate"],best)
                support=a["defaults"][0]>=30 and a["nondefaults"][0]>=30
                suppress=a["records"][0]<10
                r={"model":m,"dimension":dim,"group":g,"support_30_30":bool(support),"exploratory":dim=="intersection","suppressed_group":bool(suppress)}
                for k,v in a.items():
                    den=a["defaults"][0] if k=="TPR" else a["nondefaults"][0] if k=="FPR" else a["approved_count"][0] if k=="default_rate_among_approved" else min(a["defaults"][0],a["nondefaults"][0]) if k=="ROC_AUC" else a["records"][0]
                    hide=suppress or (k not in count_keys and den<10)
                    # For a small group suppress all its numeric fields; never export IDs.
                    r[k]=np.nan if hide else v[0]
                    if k not in count_keys:
                        q=intervals(v)
                        if hide: q=dict(estimate=np.nan,ci_lower=np.nan,ci_upper=np.nan,valid_bootstrap=0)
                        cis.append(dict(model=m,dimension=dim,group=g,metric=k,**q))
                rows.append(r)
                if dim!="intersection":
                    v=a["calibration_gap_mean_PD_minus_observed_rate"]
                    q=intervals(v)
                    warnings.append(dict(model=m,dimension=dim,group=g,observed_default_rate=a["observed_default_rate"][0],calibration_warning=flag(v) if not suppress else False,**q))
    for dim,ref,groups in [("sex","Female",["Male"]),("age","30–39",[x for x in AGE if x!="30–39"])]:
        for g in groups:
            per={}
            for m in MODELS:
                a,b=stats[m,dim,g],stats[m,dim,ref]
                eligible=min(a["defaults"][0],a["nondefaults"][0],b["defaults"][0],b["nondefaults"][0])>=30
                eo=np.maximum(np.abs(a["TPR"]-b["TPR"]),np.abs(a["FPR"]-b["FPR"]))
                for metric in ("FPR","TPR","equalised_odds_gap","approval_rate","adverse_impact_ratio"):
                    v=eo if metric=="equalised_odds_gap" else a[metric]-b[metric]
                    q=intervals(v); sufficient=eligible and q["valid_bootstrap"]>=MIN_VALID
                    absolute=bool(sufficient and metric in ("FPR","TPR") and flag(v))
                    gaps.append(dict(model=m,dimension=dim,group=g,reference=ref,metric=metric,
                        group_default_rate=a["observed_default_rate"][0],reference_default_rate=b["observed_default_rate"][0],
                        eligible_30_30=bool(eligible),inconclusive=not sufficient,absolute_flag=absolute,**q))
                    if metric in ("FPR","TPR"): per[m,metric]=(v,sufficient,absolute)
            for metric in ("FPR","TPR"):
                x,xok,xf=per[REF,metric]; z,zok,zf=per[CHALL,metric]
                diff=np.abs(x)-np.abs(z); q=intervals(diff)
                sufficient=xok and zok and q["valid_bootstrap"]>=MIN_VALID
                shared=bool(xf and zf and np.sign(x[0])==np.sign(z[0]))
                comparisons.append(dict(dimension=dim,group=g,reference=ref,metric=metric,
                    scorecard_gap=x[0],xgboost_gap=z[0],scorecard_flag=xf,xgboost_flag=zf,
                    shared_flag=shared,unshared_scorecard_flag=bool(xf and not shared),
                    comparative_disadvantage=bool(sufficient and q["estimate"]>.05 and q["ci_lower"]>0),
                    inconclusive=not sufficient,**q))
    return tuple(pd.DataFrame(z) for z in (rows,cis,gaps,comparisons,warnings))

def proxy_scores(probs,demo,w):
    rows=[]
    for model,p in probs.items():
        for dim,labels in [("sex",["Male"]),("age",AGE)]:
            sep=[]
            for g in labels:
                y=(demo[dim].to_numpy()==g).astype(int)
                raw=auc_weights(y,p,w); oriented=np.maximum(raw,1-raw)
                sep.append(oriented)
                rows.append(dict(model=model,target=dim,positive_group=g,raw_auc=raw[0],
                    raw_ci_lower=intervals(raw)["ci_lower"],raw_ci_upper=intervals(raw)["ci_upper"],
                    raw_valid_bootstrap=intervals(raw)["valid_bootstrap"],
                    separation_band=band(oriented[0]),**intervals(oriented)))
            if dim=="age":
                v=np.mean(sep,axis=0)
                rows.append(dict(model=model,target=dim,positive_group="Macro separation",raw_auc=np.nan,
                    separation_band=band(v[0]),**intervals(v)))
    return pd.DataFrame(rows)

def aux_pipeline(X,kind):
    num=[c for c in X if c!="latest_repayment_status"]
    numeric=[("imputer",SimpleImputer(strategy="median",add_indicator=True))]
    if kind=="logistic": numeric.append(("scale",StandardScaler()))
    prep=ColumnTransformer([("numeric",Pipeline(numeric),num),("status",OneHotEncoder(handle_unknown="ignore",sparse_output=False),["latest_repayment_status"])],sparse_threshold=0)
    if kind=="logistic": est=LogisticRegression(C=1,max_iter=1000,solver="lbfgs",class_weight=None)
    elif kind=="gradient_boosting": est=HistGradientBoostingClassifier(max_iter=100,learning_rate=.1,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=0,early_stopping=False,random_state=42)
    else: est=DummyClassifier(strategy="prior")
    return Pipeline([("prep",prep),("classifier",est)])

def auxiliary(X,demo,groups):
    metrics=[]; matrices=[]
    for target,labels in [("sex",SEX),("age",AGE)]:
        y=pd.Categorical(demo[target],categories=labels).codes
        need(np.all(y>=0),"Unknown auxiliary target")
        folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(X,y,groups))
        need(np.array_equal(np.sort(np.concatenate([v for _,v in folds])),np.arange(len(X))),"Auxiliary OOF coverage")
        for tr,va in folds:
            need(not set(groups[tr]) & set(groups[va]),"Proxy fold profile leakage")
            need(set(y[tr])==set(range(len(labels))),"Proxy train fold missing class")
        for kind in ("dummy","logistic","gradient_boosting"):
            pred=np.full((len(X),len(labels)),np.nan)
            for tr,va in folds:
                pipe=aux_pipeline(X,kind); pipe.fit(X.iloc[tr],y[tr])
                need(np.array_equal(pipe.classes_,np.arange(len(labels))),"Proxy class order mismatch")
                pred[va]=pipe.predict_proba(X.iloc[va])
            need(np.isfinite(pred).all(),"Proxy OOF incomplete")
            yh=pred.argmax(1)
            auc=roc_auc_score(y,pred[:,1]) if target=="sex" else roc_auc_score(y,pred,multi_class="ovr",average="macro",labels=np.arange(len(labels)))
            metrics.append(dict(target=target,auxiliary_model=kind,records=len(X),folds=5,roc_auc=auc,
                balanced_accuracy=balanced_accuracy_score(y,yh),interpretation_band=band(auc)))
            cm=confusion_matrix(y,yh,labels=np.arange(len(labels)))
            for i,actual in enumerate(labels):
                for j,predicted in enumerate(labels):
                    matrices.append(dict(target=target,auxiliary_model=kind,actual=actual,predicted=predicted,count=int(cm[i,j])))
            print(f"PASS: Auxiliary {target} / {kind} — OOF AUC {auc:.4f}",flush=True)
    return pd.DataFrame(metrics),pd.DataFrame(matrices)

def make_figure(gaps,dest):
    labels=[("sex","Male"),("age","Under 30"),("age","40–49"),("age","50+")]
    fig,axes=plt.subplots(1,2,figsize=(12,5.3),sharey=True)
    for ax,metric in zip(axes,["FPR","TPR"]):
        for m,color,offset in [(REF,"#007FA3",-.12),(CHALL,"#009E83",.12)]:
            for i,(dim,g) in enumerate(labels):
                row=gaps[(gaps.model==m)&(gaps.dimension==dim)&(gaps.group==g)&(gaps.metric==metric)].iloc[0]
                if np.isfinite(row.ci_lower) and np.isfinite(row.ci_upper):
                    ax.errorbar(100*row.estimate,i+offset,xerr=[[100*max(0,row.estimate-row.ci_lower)],[100*max(0,row.ci_upper-row.estimate)]],fmt="o",color=color,capsize=3,label=("Scorecard" if m==REF else "XGBoost") if i==0 else None)
        ax.axvline(0,color="#777777",lw=1)
        ax.axvline(-5,color="#C78300",ls="--"); ax.axvline(5,color="#C78300",ls="--")
        ax.set_title("Wrong-decline rate (FPR)" if metric=="FPR" else "Default detection (TPR)")
        ax.set_xlabel("Group minus reference, percentage points")
        ax.set_yticks(range(4),["Male vs Female","Under 30 vs 30–39","40–49 vs 30–39","50+ vs 30–39"])
        ax.grid(axis="x",alpha=.2);ax.legend(loc="best",frameon=False)
    axes[0].invert_yaxis()
    fig.suptitle("Demographic error-rate contrasts at the frozen threshold",fontweight="bold")
    fig.text(.5,.03,"Decision validation | Pointwise 95% paired cluster-bootstrap intervals | ±5 pp screening references | Not a compliance test",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.94))
    for ext in ["png","pdf","svg"]: fig.savefig(dest/f"Figure_01_Fairness_Contrasts.{ext}",dpi=220,bbox_inches="tight")
    plt.close(fig)

def main(root):
    r=root/"reports"; s5=r/"stage5"; out=s5/"CR5a"
    need(not out.exists(),f"Output already exists: {out}; preserved")
    pp=checked(s5/"preregistered_fairness_policy.json",POLICY_SHA)
    policy=read_json(pp)
    f4=read_json(checked(r/"stage4/decision_policy_freeze.json",CR4_SHA))
    checked(r/"stage3_final/calibration_freeze.json",CR3_SHA)
    c41=r/"stage4_1"; mf=read_json(c41/"reporting_enhancement_manifest.json")
    need(mf["status"]=="COMPLETE" and mf["source_cr4_freeze_sha256"]==CR4_SHA and mf["source_cr3_freeze_sha256"]==CR3_SHA,"CR4.1 lineage mismatch")
    for name,digest in mf["output_sha256"].items(): checked(c41/name,digest)
    s4=checked(root/"pipeline/stage4_decision_analysis.py",f4["portable_source_sha256"])
    checked(r/"stage4/frozen_policy_decisions.csv",f4["decision_results_sha256"])
    protected=snapshot([r/"stage4",r/"stage4_1",r/"stage3_final",r/"stage2_4",root/"models"])
    print("PASS: Frozen models' upstream report and policy lineage verified.",flush=True)
    # Reuse the existing checked inference function: decision validation only.
    helper=runpy.run_path(str(s4))
    ids,y,groups,probs,_=helper["frozen_decision_predictions"](root)
    ids=np.asarray(ids).reshape(-1); y=np.asarray(y,dtype=int).reshape(-1); groups=np.asarray(groups).reshape(-1)
    probs={m:np.asarray(probs[m],dtype=float).reshape(-1) for m in MODELS}
    need(len(ids)==2985 and len(set(ids))==2985 and y.sum()==654 and set(np.unique(y))=={0,1} and len(set(groups))==2921,"Decision-validation reconciliation failed")
    for m,pd_ in probs.items():
        need(len(pd_)==len(y) and np.isfinite(pd_).all() and np.all((pd_>=0)&(pd_<=1)),"Invalid probabilities")
        frozen=pd.read_csv(r/"stage4/frozen_policy_decisions.csv")
        row=frozen[(frozen.model==m)&(frozen.cost_ratio==5)].iloc[0]
        reject=pd_>=THRESHOLD
        need(np.sum(~reject)==row.hypothetical_approvals and np.sum(y*(~reject))==row.defaulting_clients_approved and np.sum((1-y)*reject)==row.non_defaulting_clients_declined,"Frozen decisions differ")
    part_path=checked(root/"data/partitions/frozen_partition_assignments.csv",PART_SHA)
    partitions=pd.read_csv(part_path).set_index("ID",verify_integrity=True)
    need(partitions.loc[ids,"partition"].eq("decision_validation").all(),"Wrong inference partition")
    need(np.array_equal(partitions.loc[ids,"profile_group"].astype(str).to_numpy(),groups.astype(str)),"Profile group alignment failed")
    train=partitions[partitions.partition.eq("train")]
    need(len(train)==17959 and not set(train.profile_group)&set(groups),"Train population integrity")
    # Excel read selects only ID and two demographics, then immediately subsets authorised IDs.
    # No holdout outcomes or inputs are selected for analysis.
    raw_path=checked(root/"data/raw/default of credit card clients.xls",RAW_SHA)
    raw=pd.read_excel(raw_path,header=1,usecols=["ID","SEX","AGE"]).set_index("ID",verify_integrity=True)
    demo=demographics(raw,ids); train_demo=demographics(raw,train.index.to_numpy())
    del raw
    print("PASS: Decision-validation demographic alignment and decisions verified.",flush=True)
    w=group_bootstrap(groups)
    a,ci,gaps,comp,warnings=fairness(y,probs,demo,w)
    score=proxy_scores(probs,demo,w)
    del w
    # Frozen feature allowlist: each family member exactly once, train IDs only.
    features=[c for family in policy["explainability"]["families"].values() for c in family]
    need(len(features)==len(set(features))==30,"Feature policy invalid")
    fp=checked(root/"data/features/F1_sql_engineered_features_v2.parquet",F1_SHA)
    X=pd.read_parquet(fp,columns=["ID"]+features,filters=[("ID","in",train.index.tolist())]).set_index("ID",verify_integrity=True).loc[train.index]
    need(len(X)==17959 and list(X.columns)==features,"Proxy inputs not allowlisted")
    aux,cm=auxiliary(X,train_demo,train.profile_group.to_numpy())
    c=bool(comp.inconclusive.any() or comp.unshared_scorecard_flag.any() or comp.comparative_disadvantage.any())
    b=bool(comp.scorecard_flag.any() or warnings.loc[warnings.model==REF,"calibration_warning"].any())
    disposition="C" if c else "B" if b else "A"
    preliminary={"provisional_CR5a_screen_outcome":disposition,"final_disposition":"PENDING_CR5b",
        "scorecard_absolute_flags":int(comp.scorecard_flag.sum()),"xgboost_absolute_flags":int(comp.xgboost_flag.sum()),
        "unshared_scorecard_flags":int(comp.unshared_scorecard_flag.sum()),"comparative_disadvantages":int(comp.comparative_disadvantage.sum()),
        "inconclusive_primary_contrasts":int(comp.inconclusive.sum()),"scorecard_calibration_warnings":int(warnings.loc[warnings.model==REF,"calibration_warning"].sum()),
        "xgboost_promotion":"PROHIBITED","deployment_ready":False}
    with tempfile.TemporaryDirectory(prefix=".CR5a_",dir=s5) as tmp:
        dest=Path(tmp)/"report";dest.mkdir()
        for name,df in [("demographic_fairness_metrics",a),("fairness_bootstrap_intervals",ci),("fairness_gap_comparison",gaps),("paired_model_gap_comparison",comp),("group_calibration_warnings",warnings),("frozen_score_proxy_audit",score),("auxiliary_proxy_signal_audit",aux),("auxiliary_proxy_confusion_matrices",cm)]:
            df.to_csv(dest/(name+".csv"),index=False)
        (dest/"preliminary_fairness_disposition.json").write_text(json.dumps(preliminary,indent=2)+"\n")
        make_figure(gaps,dest)
        need(protected==snapshot([r/"stage4",r/"stage4_1",r/"stage3_final",r/"stage2_4",root/"models"]),"Protected evidence changed")
        checked(pp,POLICY_SHA);checked(s4,f4["portable_source_sha256"])
        freeze={"status":"COMPLETE","policy_sha256":POLICY_SHA,"cr4_freeze_sha256":CR4_SHA,"cr3_freeze_sha256":CR3_SHA,"source_sha256":sha(Path(__file__).resolve()),
            "evaluation_records":len(ids),"defaults":int(y.sum()),"financial_profile_groups":len(set(groups)),"bootstrap_repetitions":NBOOT,
            "proxy_training_records":len(X),"auxiliary_only_training":True,"credit_model_retraining":False,"threshold_retuning":False,"calibration_refitting":False,"mitigation":False,"holdout_evaluated":False,"row_level_export":False,"preliminary_disposition":preliminary,
            "output_sha256":{p.name:sha(p) for p in sorted(dest.iterdir())}}
        (dest/"CR5a_fairness_freeze.json").write_text(json.dumps(freeze,indent=2)+"\n")
        need(not out.exists(),"Output appeared during execution");dest.rename(out)
    print("\nPRIMARY FAIRNESS METRICS")
    print(a[a.dimension.ne("intersection")][["model","dimension","group","records","defaults","approval_rate","adverse_impact_ratio","observed_default_rate","FPR","TPR","calibration_gap_mean_PD_minus_observed_rate"]].to_string(index=False))
    print("\nPAIRED FAIRNESS CONTRASTS")
    print(comp.to_string(index=False))
    print("\nAUXILIARY PROXY AUDIT — TRAIN OOF")
    print(aux.to_string(index=False))
    print("\nFROZEN PD PROXY SEPARATION — DECISION VALIDATION")
    print(score.to_string(index=False))
    print("\nPRELIMINARY FAIRNESS DISPOSITION (NOT FINAL)")
    print(json.dumps(preliminary,indent=2))
    print("PASS: Prior protected evidence unchanged.")
    print(f"CR5a freeze SHA-256: {sha(out/'CR5a_fairness_freeze.json')}")
    print("NEXT: CR5b — Explainability. Holdout remains locked.")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",required=True,type=Path)
    main(parser.parse_args().root.resolve())

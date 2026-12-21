"""CR5b.1: reporting-only reason materiality, semantics and coverage."""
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

CR5B_SHA="3ae71449d69cdf4c180131fc7362aa8788eaf0bac3a8d3547d32eb61a33cb966"
CR5B_SOURCE_SHA="6b6cf005416a9408bc04bb93fac7ede27315ddf36941d02078c5354867029c34"
POLICY_SHA="86f79c39b312f8d63a4bcf21fbe43310069ba920720d741c7e9d841585658aa5"
MIN_LOSS=5.0
POLICY={
    "policy_id":"CR5b.1-v1.0","scope":"Presentation only; historical research; never an operational decline notice.",
    "minimum_exact_points_lost":5.0,"materiality_basis":"PDO 20; 2^(5/20) = 1.1892 model odds ratio relative to favorable bin, holding other score contributions fixed. Heuristic reporting choice, not a causal or regulatory threshold.",
    "semantics":"Suppress latest_repayment_status -1 and -2. Never infer revolving balance, payment in full, or exact months late from ambiguous codes. Code 1 possible delay, code 2 recorded delay code, pooled 3–8 extended-delay category.",
    "deduplication":"One reason per concept, using largest exact individual loss, not the sum; exact ties alphabetical feature identifier. At most three concepts; never pad. Low maximum bill, low mean bill/limit ratio, zero bills in all six months and missing positive-bill denominator share limited_recorded_activity; zero-payment count shares that concept only if all six recorded bills are zero. Otherwise report months with no recorded payment separately.",
    "ranges":"Use exact archived numeric edges and interval inclusion verified against frozen binning on synthetic boundary probes and all authorised decision-validation observations. No new cutpoints. Machine-readable precise bounds retained.",
    "selection_order":"Count positive losses, apply semantic suppression, then minimum materiality, then deduplicate, then top-three cap.",
    "credit_limit":"Label lender-set characteristic; possible connection to age disparity is untested.",
    "original_cr5b_freeze_sha256":CR5B_SHA,"original_fairness_policy_sha256":POLICY_SHA,
    "final_disposition":"C","model_change":False,"holdout_access":False,"row_level_export":False
}

def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def checked(p,d):
    need(p.is_file(),f"Missing: {p}");need(sha(p)==d,f"Fingerprint mismatch: {p}");return p
def read(p):return json.loads(p.read_text(encoding="utf-8"))

def edge_candidates(spec):
    """Find candidate frozen cut sequences; never fit/re-estimate edges."""
    found={}
    def visit(obj,path="spec"):
        if isinstance(obj,dict):
            for k,v in obj.items():visit(v,f"{path}.{k}")
        elif isinstance(obj,(list,tuple)):
            if len(obj) in (4,6):
                try: a=np.array([(-np.inf if i==0 else np.inf) if x is None and len(obj)==6 and i in (0,5) else float(x) for i,x in enumerate(obj)])
                except (ValueError,TypeError):a=None
                if a is not None and np.all(np.diff(a)>0):
                    if len(a)==4 and np.isfinite(a).all(): cuts=a
                    elif len(a)==6 and np.isfinite(a[1:-1]).all():cuts=a[1:-1]
                    else:cuts=None
                    if cuts is not None:found[tuple(cuts.tolist())]=path
            for i,v in enumerate(obj):
                if isinstance(v,dict):visit(v,f"{path}[{i}]")
    visit(spec)
    return found

def predict_bin(values,cuts,side):
    values=np.asarray(values,dtype=float)
    result=np.array(["MISSING"]*len(values),dtype=object)
    active=~np.isnan(values)
    result[active]=["BIN_"+str(i) for i in np.searchsorted(cuts,values[active],side=side)]
    return result

def probe_values(cuts):
    cuts=np.asarray(cuts,dtype=float)
    step=max(1.,float(np.max(np.abs(cuts))))
    return np.array([cuts[0]-step] + [x for c in cuts for x in (np.nextafter(c,-np.inf),c,np.nextafter(c,np.inf))] + [cuts[-1]+step])

def find_ranges(X,bins,table,original,coarse,root,helper):
    numbered=[f for f in table.feature.unique() if table.loc[table.feature.eq(f),"bin"].astype(str).str.fullmatch(r"BIN_\d+").any()]
    candidates={};records=[]
    # Build one bundled synthetic probe set (binning only; no prediction or scoring).
    template={c:0. for c in X.columns}
    for f in numbered:
        options=edge_candidates(original[f])
        need(bool(options),f"No frozen numeric boundary candidates in {f}: {list(original[f]) if isinstance(original[f],dict) else type(original[f])}")
        candidates[f]=options
        for cuts in options:
            for v in probe_values(cuts):
                row=template.copy();row[f]=v;records.append((f,cuts,v,row))
    probes=pd.DataFrame([x[3] for x in records],columns=X.columns)
    _,probe_bins=helper["make_w"](probes,coarse,root)
    result={}
    for f,options in candidates.items():
        matched=[]
        observed=bins[f].astype(str).to_numpy()
        for cuts,source in options.items():
            positions=[i for i,z in enumerate(records) if z[0]==f and z[1]==cuts]
            val=np.array([records[i][2] for i in positions])
            truth=probe_bins.iloc[positions][f].astype(str).to_numpy()
            for side in ("left","right"):
                if np.array_equal(predict_bin(val,cuts,side),truth) and np.array_equal(predict_bin(X[f].to_numpy(),cuts,side),observed):
                    matched.append((cuts,side,source))
        need(len(matched)==1,f"Frozen numeric interval not uniquely verified for {f}; matches: {matched}")
        result[f]=matched[0]
        print(f"PASS: {f} frozen cutpoints and inclusion verified: {matched[0][0]} ({matched[0][1]})")
    return result

def readable_num(x,currency=False):
    # Numeric display preserves the stored float's shortest round-trip decimal.
    s=repr(float(x))
    if s.endswith(".0"):s=s[:-2]
    return ("NT$ " if currency else "")+s

def interval(f,k,ranges):
    cuts,side,source=ranges[f];i=int(k.split("_")[1]);need(0<=i<=len(cuts),"Unexpected bin index")
    lo=None if i==0 else cuts[i-1];hi=None if i==len(cuts) else cuts[i]
    lc=lo is not None and side=="right";uc=hi is not None and side=="left"
    currency=f in ("credit_limit","mean_payment_amount","max_bill_amount","bill_change_six_month")
    left=readable_num(lo,currency) if lo is not None else None
    right=readable_num(hi,currency) if hi is not None else None
    if lo is None:desc=("At most " if uc else "Below ")+right
    elif hi is None:desc=("At least " if lc else "Above ")+left
    else:desc=("At least " if lc else "Above ")+left+" and "+("at most " if uc else "below ")+right
    if not currency:desc+=" (ratio units)"
    return dict(range_text=desc,lower_edge_exact=lo,upper_edge_exact=hi,lower_inclusive=lc,upper_inclusive=uc,edge_source=source)

def norm_bin(x):
    s=str(x)
    try:
        n=float(s)
        if np.isfinite(n) and n.is_integer():return str(int(n))
    except ValueError:pass
    return s

def wording(f,b,ranges):
    b=norm_bin(b)
    semantics=False
    info=dict(range_text="",lower_edge_exact=None,upper_edge_exact=None,lower_inclusive=None,upper_inclusive=None,edge_source="frozen categorical bin")
    if b.startswith("BIN_"):info=interval(f,b,ranges)
    elif b=="MISSING":info["range_text"]="Undefined: no positive bill amount available for the denominator" if f=="payment_to_positive_bill_ratio" else "Missing recorded value"
    elif "_to_" in b:info["range_text"]=b.replace("_to_"," to ")
    else:info["range_text"]=b
    if f=="latest_repayment_status":
        concept="recent_repayment_status"
        texts={"-1":"Recorded repayment status code −1; not reported as an adverse repayment reason.",
               "-2":"Recorded repayment status code −2 (undocumented); not reported as an adverse repayment reason.",
               "0":"Recorded repayment status code 0 (undocumented).",
               "1":"Most recent recorded repayment status indicates possible delay (code 1; interpretation uncertain).",
               "2":"Most recent recorded repayment status corresponds to delay code 2.",
               "3_to_8":"Most recent repayment status falls within the pooled extended-delay category (codes 3–8)."}
        text=texts[b];semantics=b in ("-1","-2")
    elif f=="prior_positive_delay_count":
        concept="historical_repayment_delay";text=f"Recorded positive repayment-delay statuses in {info['range_text']} of the five prior months."
    elif f=="zero_payment_count":
        concept="months_without_recorded_payment";text=f"No payment recorded in {info['range_text']} of six observed months."
    elif f=="zero_bill_count":
        concept="limited_recorded_activity" if b=="6" else "months_with_zero_bill"
        text=f"Recorded zero bill amount in {info['range_text']} of six observed months."
    elif f=="max_bill_amount":
        concept="limited_recorded_activity" if b=="BIN_0" else "maximum_bill_amount"
        text=f"Maximum recorded bill amount: {info['range_text']}."
    elif f=="mean_bill_limit_ratio":
        concept="limited_recorded_activity" if b=="BIN_0" else "mean_bill_to_limit_ratio"
        text=f"{'Low recorded' if b=='BIN_0' else 'High recorded' if b in ('BIN_3','BIN_4') else 'Recorded'} mean bill-to-limit ratio: {info['range_text']}."
    elif f=="latest_bill_limit_ratio":
        concept="latest_bill_to_limit_ratio";text=f"Latest recorded bill-to-limit ratio: {info['range_text']}."
    elif f=="payment_to_positive_bill_ratio":
        concept="limited_recorded_activity" if b=="MISSING" else "aggregate_payment_to_bill_ratio"
        text=info["range_text"]+"." if b=="MISSING" else f"Six-month aggregate payment-to-positive-bill ratio: {info['range_text']}."
    elif f=="mean_payment_amount":
        concept="mean_payment_amount";text=f"Mean recorded payment amount across six months: {info['range_text']}."
    elif f=="credit_limit":
        concept="lender_set_credit_limit";text=f"Recorded credit limit (lender-set account characteristic): {info['range_text']}."
    elif f=="bill_change_six_month":
        concept="bill_amount_change";text=f"Recorded six-month bill amount change: {info['range_text']}."
    else:raise RuntimeError(f"Unmapped reason feature: {f}")
    return dict(concept=concept,plain_language_reason=text,semantic_suppressed=semantics,**info)

def select_reasons(items,all_zero_bills):
    """items: feature, normalized bin, exact positive loss, concept, semantic_suppressed."""
    retained={};counts=dict(positive_candidates=0,semantic_suppressed=0,below_materiality=0,deduplicated=0,truncated=0,reported=0)
    for f,b,loss,concept,suppress in items:
        if loss<=0:continue
        counts["positive_candidates"]+=1
        if suppress:counts["semantic_suppressed"]+=1;continue
        if loss<MIN_LOSS:counts["below_materiality"]+=1;continue
        if f=="zero_payment_count" and all_zero_bills:concept="limited_recorded_activity"
        candidate=(f,b,loss,concept)
        if concept in retained:
            counts["deduplicated"]+=1
            old=retained[concept]
            if (-loss,f)<(-old[2],old[0]):retained[concept]=candidate
        else:retained[concept]=candidate
    ordered=sorted(retained.values(),key=lambda x:(-x[2],x[0]))
    counts["truncated"]=max(0,len(ordered)-3)
    ranks=ordered[:3];counts["reported"]=len(ranks)
    need(counts["positive_candidates"]==sum(counts[k] for k in ("semantic_suppressed","below_materiality","deduplicated","truncated","reported")),"Reason flow does not reconcile")
    return ranks,counts

def main(root):
    r=root/"reports";s=r/"stage5";b=s/"CR5b";out=s/"CR5b_1"
    need(not out.exists(),f"Preserved existing output: {out}")
    checked(s/"preregistered_fairness_policy.json",POLICY_SHA)
    freeze=read(checked(b/"CR5b_explainability_freeze.json",CR5B_SHA))
    need(freeze["final_disposition"]=="C" and freeze["policy_sha256"]==POLICY_SHA,"CR5b lineage/disposition mismatch")
    for f,digest in freeze["output_sha256"].items():checked(b/f,digest)
    orig_final=read(b/"final_model_selection.json")
    need(orig_final["outcome"]=="C" and orig_final["deployment_ready"] is False,"Unexpected final disposition")
    source=checked(root/"pipeline/stage5b_explainability.py",CR5B_SOURCE_SHA)
    helper=runpy.run_path(str(source))
    util=helper["checked"];f4=read(util(r/"stage4/decision_policy_freeze.json",helper["CR4_SHA"]))
    coarse=read(util(r/"stage2_4/coarse_scorecard_freeze.json",helper["COARSE_SHA"]))
    source4=checked(root/"pipeline/stage4_decision_analysis.py",f4["portable_source_sha256"])
    protected=helper["snapshot"]([s/"CR5a",b,r/"stage4",r/"stage3_final",r/"stage2_4",root/"models"])
    # Freeze this supplemental presentation policy BEFORE inference/coverage.
    pp=s/"CR5b_1_reporting_policy.json";payload=(json.dumps(POLICY,indent=2,ensure_ascii=False)+"\n").encode("utf-8")
    if pp.exists():need(pp.read_bytes()==payload,"Different reporting policy already exists")
    else:
        with pp.open("xb") as stream:stream.write(payload)
    psha=sha(pp)
    print(f"PASS: Reporting policy frozen before coverage: {psha}",flush=True)
    # Reuse verified CR4 decision-validation inference only.
    dev=runpy.run_path(str(source4));ids,y,groups,probs,_=dev["frozen_decision_predictions"](root)
    ids=np.asarray(ids).reshape(-1);y=np.asarray(y,dtype=int).reshape(-1)
    p=np.asarray(probs[helper["REF"]],dtype=float).reshape(-1)
    mask=p>=helper["T"]
    need(len(ids)==2985 and len(set(ids))==2985 and y.sum()==654 and int(mask.sum())==1113,"Decision-validation counts changed")
    part=pd.read_csv(checked(root/"data/partitions/frozen_partition_assignments.csv",helper["PART_SHA"])).set_index("ID",verify_integrity=True)
    need(part.loc[ids,"partition"].eq("decision_validation").all(),"Unexpected partition")
    features=coarse["original_feature_order"];retained=coarse["retained_feature_order"]
    fp=checked(root/"data/features/F1_sql_engineered_features_v2.parquet",helper["F1_SHA"])
    X=pd.read_parquet(fp,columns=["ID"]+features,filters=[("ID","in",ids.tolist())]).set_index("ID",verify_integrity=True).loc[ids,features]
    W,bins=helper["make_w"](X,coarse,root)
    model=joblib.load(checked(root/coarse["model_path"],coarse["model_sha256"]))
    table=pd.read_csv(checked(r/"stage2_4/coarse_points_table.csv",coarse["points_table_sha256"]))
    actual,lost,base,points,point_pd,tb,lookup_error=helper["exact_points"](W,bins,model,table,retained)
    pd_error=helper["err"](point_pd,p);need(pd_error<=1e-10 and lookup_error<=1e-8,"Frozen scorecard reconstruction changed")
    original_freq,_=helper["reason_summary"](lost,mask)
    prev=pd.read_csv(b/"scorecard_reason_frequency.csv").set_index("feature").sort_index()
    now=original_freq.set_index("feature").sort_index()
    cols=["rank1_count","rank2_count","rank3_count","any_top3_count"]
    need(np.array_equal(prev[cols].to_numpy(),now[cols].to_numpy()),"Original reason frequencies changed")
    print("PASS: Original decisions, exact points and original reason frequencies reproduced.",flush=True)
    original=helper["unwrap_specs"](read(checked(root/coarse["original_woe_path"],coarse["original_woe_sha256"])),features)
    ranges=find_ranges(X,bins,tb,original,coarse,root,helper)
    audit=pd.read_csv(b/"scorecard_reason_wording_audit.csv",dtype={"bin":str})
    mapped=[]
    for row in audit.itertuples(index=False):
        z=wording(row.feature,row.bin,ranges)
        z.update(feature=row.feature,bin=norm_bin(row.bin),points_loss_exact=row.points_lost,
            technical_reason_text=row.neutral_reason_text,
            materiality_eligible=bool(row.points_lost>=MIN_LOSS),
            display_eligible=bool(row.points_lost>=MIN_LOSS and not z["semantic_suppressed"]),
            conditional_concept_override="limited_recorded_activity if all six bills recorded as zero" if row.feature=="zero_payment_count" else "",
            wording_scope="Research model contribution only; not a factual causal explanation or lending advice.")
        mapped.append(z)
    mapping=pd.DataFrame(mapped)
    need(len(mapping)==61 and not mapping.duplicated(["feature","bin"]).any(),"Unexpected mapping inventory")
    by={(x.feature,x.bin):x for x in mapping.itertuples(index=False)}
    summary={k:0 for k in ["positive_candidates","semantic_suppressed","below_materiality","deduplicated","truncated","reported"]}
    coverage={0:0,1:0,2:0,3:0};concept_ct={};rank_ct={}
    for i in np.flatnonzero(mask):
        items=[]
        for f in retained:
            bin_=norm_bin(bins.iloc[i][f]);entry=by.get((f,bin_))
            need(entry is not None,f"Missing wording mapping: {f}, {bin_}")
            items.append((f,bin_,float(lost.iloc[i][f]),entry.concept,entry.semantic_suppressed))
        ranks,cts=select_reasons(items,norm_bin(bins.iloc[i]["zero_bill_count"])=="6")
        for k,v in cts.items():summary[k]+=v
        coverage[len(ranks)]+=1
        for j,(f,bn,ls,concept) in enumerate(ranks,1):
            concept_ct[concept]=concept_ct.get(concept,0)+1
            rank_ct[(f,bn,concept,j)]=rank_ct.get((f,bn,concept,j),0)+1
    need(sum(coverage.values())==1113 and sum(k*v for k,v in coverage.items())==summary["reported"],"Coverage does not reconcile")
    need(summary["positive_candidates"]==sum(summary[k] for k in ["semantic_suppressed","below_materiality","deduplicated","truncated","reported"]),"Aggregate reason flow mismatch")
    cov=pd.DataFrame([dict(material_concepts=k,declines=v,share=v/1113) for k,v in coverage.items()])
    concepts=pd.DataFrame([dict(concept=k,declines_with_reported_concept=v,share=v/1113) for k,v in concept_ct.items()]).sort_values("declines_with_reported_concept",ascending=False)
    # Report frequencies only at concept level; no real-client or tiny feature-bin cells exported.
    with tempfile.TemporaryDirectory(prefix=".CR5b_1_",dir=s) as tmp:
        dest=Path(tmp)/"report";dest.mkdir()
        mapping.to_csv(dest/"dashboard_reason_mapping.csv",index=False)
        cov.to_csv(dest/"material_reason_coverage.csv",index=False)
        concepts.to_csv(dest/"material_concept_frequency.csv",index=False)
        (dest/"reason_filter_flow.json").write_text(json.dumps(summary,indent=2)+"\n")
        (dest/"reporting_notes.md").write_text(
            "# CR5b.1 — Presentation-only enhancement\n\n"
            "The exact scorecard, calibration, threshold, original CR5b explanation statistics and Outcome C are unchanged. "
            "Plain-language wording is separate from technical wording. The 5-point cutoff is a reporting heuristic. "
            "Related activity descriptors are deduplicated; a missing payment-to-positive-bill ratio is not proof of inactivity. "
            "Zero-payment counts are not proof of missed payments. Lender-set credit limit is an account characteristic, not an established cause of the fairness disparity. "
            "If fewer than three material concepts survive, show only the available reasons. If none survive, state that no material display reason meets the reporting policy; do not imply legitimacy. "
            "Historical research only; no operational lending or causal interpretation.\n")
        fig,ax=plt.subplots(figsize=(7,4.2))
        bars=ax.bar(cov.material_concepts.astype(str),cov.declines,color="#007FA3")
        ax.bar_label(bars,fmt="%d",padding=3);ax.set_ylim(0,max(cov.declines)*1.15+1)
        ax.set_xlabel("Distinct material concepts displayed (maximum 3)");ax.set_ylabel("Hypothetical declines")
        ax.set_title("Reporting-layer explanation coverage")
        ax.grid(axis="y",alpha=.2);fig.tight_layout()
        for ext in ("png","svg","pdf"):fig.savefig(dest/f"Figure_01_Material_Reason_Coverage.{ext}",dpi=240,bbox_inches="tight")
        plt.close(fig)
        need(protected==helper["snapshot"]([s/"CR5a",b,r/"stage4",r/"stage3_final",r/"stage2_4",root/"models"]),"Protected evidence changed")
        checked(pp,psha);checked(source,CR5B_SOURCE_SHA);checked(b/"CR5b_explainability_freeze.json",CR5B_SHA)
        manifest={"status":"COMPLETE","original_cr5b_freeze_sha256":CR5B_SHA,"reporting_policy_sha256":psha,"portable_source_sha256":sha(Path(__file__).resolve()),
            "decision_validation_records":len(ids),"hypothetical_declines":1113,"reporting_bin_count":len(mapping),
            "numeric_range_features_verified":len(ranges),"coverage":coverage,"reason_filter_flow":summary,
            "original_explanations_reproduced":True,"pd_reconstruction_error":pd_error,"final_disposition":"C","deployment_ready":False,
            "classifier_retraining":False,"threshold_retuning":False,"holdout_evaluated":False,"row_level_export":False,
            "output_sha256":{p.name:sha(p) for p in sorted(dest.iterdir())}}
        (dest/"CR5b_1_reporting_freeze.json").write_text(json.dumps(manifest,indent=2)+"\n")
        need(not out.exists(),"Output destination appeared during run");dest.rename(out)
    print("\nMATERIAL REASON COVERAGE");print(cov.to_string(index=False))
    print("\nREASON FILTER FLOW");print(json.dumps(summary,indent=2))
    print("\nREPORTED CONCEPT FREQUENCIES");print(concepts.to_string(index=False))
    print("\nELIGIBLE DASHBOARD WORDING");print(mapping[mapping.display_eligible][["feature","bin","range_text","plain_language_reason","concept"]].to_string(index=False))
    print("\nPASS: Original evidence preserved. Outcome C unchanged. Holdout locked.")
    print("CR5b.1 freeze SHA-256:",sha(out/"CR5b_1_reporting_freeze.json"))
    print("NEXT: CR6 — Final independent holdout evaluation.")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True)
    main(p.parse_args().root.resolve())

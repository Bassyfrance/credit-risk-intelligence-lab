"""Credit Risk Intelligence Lab: historical research dashboard."""
from pathlib import Path
import json
import math
import re
from reporting_ui import fairness_summary, readable_range, reason_text, DISPLAY_METRICS, SHORT_FEATURES, age_calibration, age_context, format_difference
import altair as alt
import pandas as pd
import streamlit as st
from dashboard_core import (ROOT,REF,CHALL,LABELS,FEATURE_LABELS,verify,csv,load_scorecard,
                            pd_from_score,threshold,preset,score_synthetic)

st.set_page_config(page_title="Credit Risk Intelligence Lab",page_icon="📊",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
.stApp {background:#F1F5F9;color:#142C46;}
[data-testid="stSidebar"] {background:#0B1728;border-right:1px solid #24384F;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [role="radiogroup"] {color:#E2E8F0!important;}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 {color:#FFFFFF!important;}
[data-testid="stSidebar"] a {color:#8CE4DB!important;}
[data-testid="stSidebar"] hr {border-color:#34475C;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:.30rem .45rem;border-radius:6px;min-height:2rem;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#273F58;}
.block-container {padding-top:3.5rem;max-width:1550px;padding-bottom:3rem;}
[data-testid="stMetric"] {background:#FFFFFF;border:1px solid #D7E1EB;border-radius:12px;padding:.85rem 1rem;min-height:112px;box-shadow:0 3px 10px rgba(11,23,40,.045);}
[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;color:#142C46;font-size:1.85rem;}
[data-testid="stMetricLabel"] {color:#334155;}
.hero {background:#142C46;color:#FFFFFF;padding:1.5rem 1.7rem;border-radius:12px;margin-bottom:1rem;border-left:5px solid #008F87;}
.hero h1 {font-size:1.95rem;color:white;margin:0 0 .35rem;letter-spacing:-.025em;}
.hero p {color:#D5E2F0;margin:0;font-size:.95rem;}
.research {background:#FFF4D9;border:1px solid #E5C98C;color:#69450C;padding:.75rem 1rem;border-radius:8px;margin-bottom:1rem;font-size:.9rem;}
[data-testid="stCaptionContainer"] {color:#526277;}
div[data-testid="stVerticalBlockBorderWrapper"] {background:white;border-color:#D7E1EB;border-radius:12px;}
[data-testid="stDataFrame"] {border-radius:8px;}
</style>
""",unsafe_allow_html=True)

try:
    checked=verify()
except Exception as exc:
    st.error(f"Evidence unavailable: {exc}")
    st.stop()

@st.cache_data(show_spinner=False)
def data(name):
    return csv(name)
@st.cache_data(show_spinner=False)
def scoring():
    return load_scorecard()

def named(df):
    z=df.copy()
    if "model" in z:z["model"]=z.model.map(LABELS).fillna(z.model)
    return z
def get(df,**where):
    z=df
    for k,v in where.items():z=z[z[k].eq(v)]
    return z.iloc[0]
def pct(x,d=1):return f"{100*float(x):.{d}f}%"
def pp(x,d=1):return f"{100*float(x):+.{d}f} pp"
def f(x,d=3):return f"{float(x):.{d}f}"
def heading(title,sub):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>',unsafe_allow_html=True)
def graph(chart):
    st.altair_chart(chart.configure_view(strokeOpacity=0).configure_axis(gridColor="#e3e9eb",labelColor="#4c6571",titleColor="#17364a").configure_legend(labelColor="#17364a"),width="stretch")
def cards(entries):
    for col,(label,val,helptext) in zip(st.columns(len(entries)),entries):
        col.metric(label,val,help=helptext)
def table(df):
    st.dataframe(df,width="stretch",hide_index=True)
def notice():
    st.markdown('<div class="research"><b>Historical research only.</b> The pre-specified fairness review did not endorse either model. No operational lending, real-account assessment or monetary loss prediction.</div>',unsafe_allow_html=True)

colors=alt.Scale(domain=["Scorecard","XGBoost"],range=["#008F87","#4169C1"])
cost_colors=alt.Scale(domain=["Scorecard","XGBoost","Best trivial reference"],range=["#008F87","#4169C1","#94A3B8"])
met=data("holdout_metrics.csv")
cost=data("decision_costs.csv")
with st.sidebar:
    st.markdown("## Credit Risk\n**Intelligence Lab**")
    st.caption("Historical research workspace")
    st.caption("Basil Nwozaku · independent portfolio")
    page=st.radio("Explore",["Overview","Synthetic scorecard","Model performance","Decision economics","Fairness audit","Explanation analysis","Evidence & limitations"],label_visibility="collapsed")
    st.divider()
    st.caption("Historical Taiwan cohort • 2005")
    st.caption(f"Package check: {checked} files verified")
    st.markdown("[Fraud Intelligence Lab](https://fraud-intelligence-lab.streamlit.app/)")
    st.caption("Related independent portfolio project")

if page=="Overview":
    heading("Credit risk overview","Independent holdout · 3,058 accounts · frozen scorecard and XGBoost")
    notice()
    cards([("Historical accounts","30,000","Dataset size; not current applicants"),("Holdout accounts","3,058","711 observed defaults"),("Scorecard AUC",f(get(met,model=REF,metric="roc_auc").estimate),"ROC-AUC"),("XGBoost AUC",f(get(met,model=CHALL,metric="roc_auc").estimate),"ROC-AUC")])
    cards([("Scorecard saving",pct(get(cost,model=REF,cost_ratio=5).relative_saving_vs_best_trivial),"At 5:1 vs decline-all"),("XGBoost saving",pct(get(cost,model=CHALL,cost_ratio=5).relative_saving_vs_best_trivial),"At 5:1 vs decline-all")])
    st.caption("Hypothetical cost savings at 5:1, relative to decline-all; not monetary profit.")
    left,right=st.columns([1.4,1])
    with left:
        with st.container(border=True):
            st.subheader("Paired model differences")
            z=data("paired_predictive_differences.csv").copy()
            order=["roc_auc","average_precision","gini","ks","brier_score","log_loss"]
            z=z[z.metric.isin(order)].copy()
            z["Measure"]=z.metric.map(DISPLAY_METRICS)
            z["Interval"]=z.apply(lambda r:"Excludes zero" if r.ci_lower>0 or r.ci_upper<0 else "Includes zero",axis=1)
            enc=alt.Chart(z).encode(y=alt.Y("Measure:N",sort=[DISPLAY_METRICS[k] for k in order],title=None,axis=alt.Axis(labelLimit=190,labelOverlap=False)))
            rules=enc.mark_rule(strokeWidth=2).encode(x=alt.X("ci_lower:Q",title="XGBoost − scorecard"),x2="ci_upper:Q",color=alt.Color("Interval:N",scale=alt.Scale(domain=["Includes zero","Excludes zero"],range=["#4169C1","#008F87"]),legend=alt.Legend(orient="bottom",title="Pointwise 95% CI")))
            dots=enc.mark_point(filled=True,size=85).encode(x="estimate:Q",color="Interval:N",tooltip=["Measure",alt.Tooltip("estimate:Q",format="+.6f"),alt.Tooltip("ci_lower:Q",format="+.6f"),alt.Tooltip("ci_upper:Q",format="+.6f")])
            zero=alt.Chart(pd.DataFrame({"zero":[0]})).mark_rule(color="#64748B",strokeDash=[4,3]).encode(x="zero:Q")
            graph((zero+rules+dots).properties(height=240))
            st.caption("Higher is preferred for ranking metrics; lower for Brier and log loss. Pointwise intervals; no multiplicity adjustment or equivalence test.")
    with right:
        with st.container(border=True):
            st.subheader("Screening outcome")
            st.warning("Neither model is endorsed for lending decisions.")
            st.markdown(fairness_summary(data("fairness_flag_replication.csv"),"holdout"))
            st.caption("Both models overpredict under-30 mean PD despite lower observed holdout prevalence than ages 30–39. See Fairness audit for subgroup calibration.")
            st.caption("Pointwise demographic comparisons. Not a legal or causal finding.")
    st.subheader("Independent holdout calibration")
    st.image(str(ROOT/"figures/calibration_support.png"),width="stretch")
    st.caption("Bins with fewer than 30 records are shown as hollow points for transparency, not interpreted.")

elif page=="Synthetic scorecard":
    heading("Scorecard Explorer","Synthetic scenarios · frozen points and default probabilities")
    notice()
    st.info("Only illustrative bin combinations are available. They are not client records and may not form a physically consistent financial profile. Do not enter or use real account information.")
    cfg,points=scoring()
    col1,col2=st.columns([1,1])
    scenario=col1.selectbox("Illustrative scenario",["Middle-points bins","Higher-points bins","Lower-points bins"])
    ratio=col2.selectbox("Hypothetical cost ratio",[3,5,10],index=1,format_func=lambda v:f"{v}:1")
    selected=preset(points,cfg,scenario)
    with st.expander("Explore individual recorded-bin contributions",expanded=False):
        st.caption("Scorecard bins are categorical research inputs, not raw financial amounts.")
        cols=st.columns(2)
        for i,feat in enumerate(cfg["feature_order"]):
            z=points[points.feature.eq(feat)].sort_values(["points_exact","bin"])
            levels=z.bin.tolist()
            labels={str(row.bin):readable_range(str(row.range_text),feat) for row in z.itertuples()}
            selected[feat]=cols[i%2].selectbox(FEATURE_LABELS.get(feat,feat),levels,index=levels.index(selected[feat]),format_func=lambda b,lab=labels:f"{lab[b]}  [{b}]",key=f"{scenario}_{feat}")
    out=score_synthetic(cfg,points,selected)
    t=threshold(ratio)
    cards([("Illustrative score",f(out["score"],0),"Displayed rounded; calculation uses exact bin contributions"),("Estimated PD",pct(out["pd"],1),"Historical score-to-PD mapping, not an individual risk assessment"),("Research cut-off",pct(t,1),"1/(1+cost ratio)")])
    st.info(f"Estimated PD {pct(out['pd'])} is "+("at or above" if out["pd"]>=t else "below")+f" the {pct(t)} research cut-off: "+("hypothetical decline" if out["pd"]>=t else "hypothetical approval")+". No lending action is recommended.")
    a,b=st.columns([1.65,1])
    with a:
        with st.container(border=True):
            st.subheader("Points by characteristic")
            z=pd.DataFrame(out["rows"]);z["Characteristic"]=z.feature.map(SHORT_FEATURES)
            z["Direction"]=z.points_exact.ge(0).map({True:"Positive points",False:"Negative points"})
            graph(alt.Chart(z).mark_bar(cornerRadiusEnd=3).encode(x=alt.X("points_exact:Q",title="Exact-model point contribution"),y=alt.Y("Characteristic:N",sort="-x",title=None,axis=alt.Axis(labelLimit=200,labelOverlap=False,labelFontSize=12)),color=alt.Color("Direction:N",scale=alt.Scale(domain=["Positive points","Negative points"],range=["#008F87","#B94A48"]),title=None,legend=alt.Legend(orient="bottom")),tooltip=["Characteristic","range_text",alt.Tooltip("points_exact:Q",format=".4f"),alt.Tooltip("points_lost:Q",format=".4f")]).properties(height=440))
            st.caption(f"Base points: {cfg['base_points']:.1f} (rounded for display); all 11 exact bin contributions are summed before PD conversion.")
    with b:
        with st.container(border=True):
            st.subheader("Main reasons (research illustration)")
            if out["pd"]<t:
                st.caption("Reporting reasons are displayed only for synthetic scores meeting the hypothetical decline threshold.")
            elif not out["reasons"]:
                st.caption("No reason met the archived five-point materiality and wording rules.")
            else:
                for i,reason_item in enumerate(out["reasons"],1):
                    st.markdown(f"**{i}. {reason_text(reason_item)}**")
                    st.caption(f"{reason_item['points_lost']:.0f} fewer points than the characteristic’s most favourable category.")
                st.caption("At most three distinct concepts, each losing at least five points; not causal, regulatory or customer advice.")
    with st.expander("Exact bin contributions table"):
        table(z[["Characteristic","bin","range_text","points_exact","points_lost"]])

elif page=="Model performance":
    heading("Model performance","Discrimination, calibration, uncertainty and partition comparison")
    notice()
    tab,cal,compare=st.tabs(["Holdout metrics","Calibration","Partition comparison"])
    with tab:
        st.image(str(ROOT/"figures/holdout_performance.png"),width="stretch")
        st.subheader("Paired differences: XGBoost − scorecard")
        z=data("paired_predictive_differences.csv")
        z=z[~z.metric.isin(["observed_default_rate","mean_pd"])][["metric","estimate","ci_lower","ci_upper"]].copy()
        for c in ["estimate","ci_lower","ci_upper"]:z[c]=[format_difference(v,m) for v,m in zip(z[c],z.metric)]
        z["metric"]=z.metric.map(DISPLAY_METRICS).fillna(z.metric)
        table(z.rename(columns={"metric":"Metric","estimate":"Difference","ci_lower":"95% CI lower","ci_upper":"95% CI upper"}))
        st.caption("2,000 paired financial-profile cluster bootstrap draws; pointwise intervals. Mean PD difference omitted because the calibration-gap difference is identical in this shared cohort. Small nonzero values retain precision.")
        st.caption("AP and Brier pointwise intervals favour XGBoost; AUC, log loss and ECE intervals include zero. No multiplicity adjustment or equivalence test.")
    with cal:
        st.image(str(ROOT/"figures/calibration_support.png"),width="stretch")
        st.caption("The highest XGBoost bin has one record. Bins below 30 shown for transparency, not interpreted.")
        table(named(data("calibration_diagnostics.csv")))
        z=named(data("reliability_bins.csv"));z["interpretation"]=z.records.ge(30).map({True:"Descriptive",False:"Sparse; not interpreted"})
        table(z)
    with compare:
        z=named(data("partition_comparison.csv"))
        metric=st.selectbox("Metric",z.metric.unique().tolist())
        table(z[z.metric.eq(metric)])
        st.caption("Model selection remained closed after the final holdout.")

elif page=="Decision economics":
    heading("Decision economics","Independent holdout · frozen cost scenarios · dimensionless cost units")
    notice()
    r=st.selectbox("Hypothetical wrong-approval to wrong-decline cost ratio",[3,5,10],index=1,format_func=lambda v:f"{v}:1")
    sc=get(cost,model=REF,cost_ratio=r);x=get(cost,model=CHALL,cost_ratio=r)
    cards([("Frozen PD cut-off",pct(threshold(r),2),"No empirical threshold tuning"),("Scorecard cost / 1k",f(sc.observed_cost_per_1000,1),"Dimensionless cost units"),("XGBoost cost / 1k",f(x.observed_cost_per_1000,1),"Dimensionless cost units"),("Best trivial reference",f(sc.best_trivial_cost_per_1000,1),"Retrospective minimum of approve-all and decline-all")])
    z=pd.DataFrame({"policy":["Scorecard","XGBoost","Best trivial reference"],"cost":[sc.observed_cost_per_1000,x.observed_cost_per_1000,sc.best_trivial_cost_per_1000],"relative saving":[sc.relative_saving_vs_best_trivial,x.relative_saving_vs_best_trivial,0]})
    z["label"]=[f"{v:.1f}  ({s:.1%} lower)" if i<2 else f"{v:.1f}" for i,(v,s) in enumerate(zip(z.cost,z["relative saving"]))]
    base=alt.Chart(z).encode(y=alt.Y("policy:N",sort=z.policy.tolist(),title=None))
    graph((base.mark_bar(cornerRadiusEnd=4).encode(x=alt.X("cost:Q",title="Observed hypothetical cost per 1,000",scale=alt.Scale(domain=[0,float(z.cost.max())*1.45])),color=alt.Color("policy:N",scale=cost_colors,legend=None),tooltip=["policy","cost",alt.Tooltip("relative saving:Q",format=".1%")])+base.mark_text(align="left",dx=6,color="#17364a").encode(x="cost:Q",text="label:N")).properties(height=210))
    cols=["model","approval_rate","default_rate_among_approved","observed_cost_per_1000","model_expected_cost_per_1000","relative_saving_vs_best_trivial"]
    z=named(cost[cost.cost_ratio.eq(r)])[cols].copy()
    for c in ["approval_rate","default_rate_among_approved","relative_saving_vs_best_trivial"]:z[c]=z[c].map(pct)
    for c in ["observed_cost_per_1000","model_expected_cost_per_1000"]:z[c]=z[c].map(lambda v:f(v,1))
    table(z.rename(columns={"model":"Model","approval_rate":"Approval rate","default_rate_among_approved":"Default among approved","observed_cost_per_1000":"Observed cost / 1k","model_expected_cost_per_1000":"Model-expected cost / 1k","relative_saving_vs_best_trivial":"Saving vs best trivial"}))
    if r==10:st.caption("At 10:1, savings over decline-all are small; the cost rule is hypothetical.")
    d=get(data("paired_cost_differences.csv"),cost_ratio=r)
    st.info(f"Relative cost reduction (scorecard minus XGBoost): {pct(d.relative_estimate)}; paired 95% interval {pct(d.relative_ci_lower)} to {pct(d.relative_ci_upper)}. This is not monetary profit or expected loss.")
    st.image(str(ROOT/"figures/decision_costs.png"),width="stretch")

elif page=="Fairness audit":
    heading("Fairness audit","Primary demographic contrasts at the frozen 5:1 research cut-off")
    notice()
    period=st.radio("Partition",["Independent holdout","Decision validation"],horizontal=True)
    z=data("fairness_flag_replication.csv");suffix="holdout" if period=="Independent holdout" else "decision_validation"
    measure=st.radio("Metric",["FPR","TPR"],horizontal=True,format_func=lambda v:"Wrong-decline rate (FPR)" if v=="FPR" else "Default detection (TPR)")
    st.caption(f"Selected population: {period}")
    z=named(z[z.metric.eq(measure)]).copy()
    z["label"]=z.group+" vs "+z.reference
    z["Gap"]=z["estimate_"+suffix]*100;z["Lower"]=z["ci_lower_"+suffix]*100;z["Upper"]=z["ci_upper_"+suffix]*100
    b=alt.Chart(z).encode(y=alt.Y("label:N",title=None),yOffset="model:N",color=alt.Color("model:N",scale=colors,title=None))
    ci=b.mark_rule(strokeWidth=2).encode(x=alt.X("Lower:Q",title="Group minus reference (percentage points)"),x2="Upper:Q")
    dot=b.mark_point(filled=True,size=95).encode(x="Gap:Q",tooltip=["model","label",alt.Tooltip("Gap:Q",format=".2f"),alt.Tooltip("Lower:Q",format=".2f"),alt.Tooltip("Upper:Q",format=".2f")])
    lines=alt.Chart(pd.DataFrame({"v":[-5,0,5]})).mark_rule(strokeDash=[5,4],color="#a78c58").encode(x="v:Q")
    graph((lines+ci+dot).properties(height=290))
    st.caption("Pointwise 95% paired cluster intervals. ±5 pp are screening references, not legal standards.")
    st.warning(fairness_summary(data("fairness_flag_replication.csv"),suffix))
    st.subheader("Group context")
    gm=data("holdout_group_metrics.csv" if suffix=="holdout" else "validation_group_metrics.csv")
    gp=named(gm)[["model","group","records","defaults","observed_default_rate","approval_rate","FPR","TPR"]].copy()
    for c in ["observed_default_rate","approval_rate","FPR","TPR"]:gp[c]=gp[c].map(lambda v:pct(v) if pd.notna(v) else "Not reported")
    table(gp.rename(columns={"model":"Model","group":"Group","records":"Accounts","defaults":"Defaults","observed_default_rate":"Observed default rate","approval_rate":"Approval rate","FPR":"Wrong-decline rate","TPR":"Default detection"}))
    st.caption("Observed group prevalence provides context, not a causal explanation. Pointwise flags require replication; neither model is endorsed.")
    st.subheader("Calibration by age")
    ag=age_calibration(gm)
    ag["Model"]=ag.model.map(LABELS)
    ag["Gap (pp)"]=100*ag["calibration_gap_mean_PD_minus_observed_rate"]
    cb=alt.Chart(ag).mark_bar(cornerRadiusEnd=2).encode(y=alt.Y("group:N",sort=["Under 30","30–39","40–49","50+"],title=None,axis=alt.Axis(labelOverlap=False)),yOffset="Model:N",x=alt.X("Gap (pp):Q",title="Mean predicted PD minus observed rate (pp)"),color=alt.Color("Model:N",scale=colors,title=None),tooltip=["Model","group","records",alt.Tooltip("mean_PD:Q",format=".2%"),alt.Tooltip("observed_default_rate:Q",format=".2%"),alt.Tooltip("Gap (pp):Q",format="+.2f")])
    zero=alt.Chart(pd.DataFrame({"zero":[0]})).mark_rule(color="#64748B",strokeDash=[4,3]).encode(x="zero:Q")
    graph((cb+zero).properties(height=260))
    aa=ag[["Model","group","records","observed_default_rate","mean_PD","Gap (pp)"]].copy()
    for c in ["observed_default_rate","mean_PD"]:aa[c]=aa[c].map(lambda v:pct(v,2))
    aa["Gap (pp)"]=aa["Gap (pp)"].map(lambda v:f"{v:+.2f}")
    table(aa.rename(columns={"group":"Age band","records":"Accounts","observed_default_rate":"Observed default rate","mean_PD":"Mean predicted PD"}))
    st.caption("Descriptive subgroup mean gaps, not confidence intervals. Positive indicates overprediction on average; negative indicates underprediction.")
    st.info(age_context(data("holdout_group_metrics.csv"),data("validation_group_metrics.csv")))
    with st.expander("Complete primary-group metrics"):
        table(named(data("holdout_group_metrics.csv" if suffix=="holdout" else "validation_group_metrics.csv")))
    with st.expander("Auxiliary proxy audit (training out-of-fold)"):
        table(data("auxiliary_proxy_audit.csv"))
        st.caption("Demographic predictability does not establish discriminatory causation.")

elif page=="Explanation analysis":
    heading("Explanation analysis","Archived decision-validation explanations; no individual account records")
    notice()
    c=data("reason_coverage.csv")
    cards([("Hypothetical scorecard declines",f"{int(c.declines.sum()):,}","Decision validation"),("At least one concept",pct(1-get(c,material_concepts=0).share),"Materiality ≥5 points; wording screen"),("Three concepts",pct(get(c,material_concepts=3).share),"Maximum three distinct concepts")])
    graph(alt.Chart(c).mark_bar(color="#007f83",cornerRadiusTopLeft=4,cornerRadiusTopRight=4).encode(x=alt.X("material_concepts:O",title="Distinct concepts",axis=alt.Axis(labelAngle=0)),y=alt.Y("declines:Q",title="Hypothetical declines"),tooltip=["material_concepts","declines",alt.Tooltip("share:Q",format=".1%")]).properties(height=230))
    st.subheader("Original family comparison (archived)")
    st.image(str(ROOT/"figures/explanation_families.png"),width="stretch")
    st.caption("Different reference baselines and units; magnitude comparisons across models are not valid. The original family totals sum differing numbers of features. The absolute family SHAP panel includes the magnitude of risk-reducing net family contributions.")
    e=data("explanation_agreement.csv").iloc[0]
    cards([("Joint declines",f"{int(e.jointly_declined):,}","Decision validation"),("Same top family",pct(e.top1_agreement_rate),"Among nonempty pairs"),("Mean top-3 overlap",f(e.mean_top3_overlap,2),"Original family-sum analysis"),("Mean Jaccard",f(e.mean_top3_jaccard,2),"Original ranked sets")])
    st.caption("Uniform illustrative chance benchmark: expected overlap 1.8 for two independent sets of exactly three distinct families selected uniformly from five. Actual frequencies and set sizes can differ; this is not an empirical permutation result.")
    if (ROOT/"evidence/supplementary_explanation_agreement.csv").exists():
        st.subheader("Supplementary adverse-family comparison (preferred)")
        st.caption("Post-hoc decision-validation analysis; original explanation results retained.")
        families=data("supplementary_explanation_families.csv").copy()
        families["Family"]=families.family.map({"current_status":"Current status","delay_history":"Delay history","bills":"Bills","payments":"Payments","limit":"Credit limit"})
        order=["Current status","Delay history","Bills","Payments","Credit limit"]
        cols=st.columns(2)
        for col,metric,model,title,color in [
            (cols[0],"scorecard_mean_max_adverse_points","Scorecard","Mean largest adverse points loss","#008F87"),
            (cols[1],"xgboost_mean_max_positive_log_odds","XGBoost","Mean largest positive log-odds","#4169C1")]:
            with col:
                st.markdown(f"**{model}**")
                graph(alt.Chart(families).mark_bar(color=color,cornerRadiusEnd=3).encode(
                    y=alt.Y("Family:N",sort=order,title=None,axis=alt.Axis(labelLimit=160,labelOverlap=False)),
                    x=alt.X(metric+":Q",title=title,scale=alt.Scale(zero=True)),
                    tooltip=["Family",alt.Tooltip(metric+":Q",format=".3f")]).properties(height=230))
        st.caption("Separate axes and units. Family labels are presentation-only; values come from the archived supplementary aggregate table.")
        q=data("supplementary_explanation_agreement.csv").iloc[0]
        cards([("Observed overlap",f(q.mean_top3_overlap,2),"Up to three positive families per model"),("Chance overlap",f(q.chance_overlap_expected_from_marginals,2),"Expected from observed marginal frequencies"),("Random-pairing mean",f(q.chance_overlap_mean,2),"5,000 random pairings")])
        cards([("Same top family",pct(q.top1_agreement_rate),"Among nonempty pairs"),("Mean Jaccard",f(q.mean_top3_jaccard,2),"Across nonempty unions"),("Joint declines",f(q.jointly_declined,0),"Decision validation")])
        st.caption(f"Random-pairing 2.5th–97.5th percentiles: {q.chance_overlap_2_5:.3f} to {q.chance_overlap_97_5:.3f}. Descriptive benchmark, not an inferential confidence interval or significance test. Largest adverse points loss and largest positive original-feature SHAP per family; different units and baselines.")
    else:
        st.caption("Supplementary adverse-family analysis not included in this release.")

else:
    heading("Evidence & limitations","Traceable freeze, reproducible package checks and explicit research scope")
    notice()
    cards([("Verified package files",str(checked),"SHA-256 checks at app startup"),("Approved raw inputs","19","Four demographic fields excluded from inputs"),("Holdout population","3,058","Group-disjoint historical split")])
    st.markdown("### Evaluation partitions")
    table(pd.DataFrame({"Partition":["Train","Model selection","Calibration","Decision validation","Independent holdout"],"Records":[17959,2984,3014,2985,3058],"Defaults":[3967,623,681,654,711]}))
    st.markdown("### Restrictions")
    st.markdown("- Historical next-month default labels; no real EAD, LGD or monetary loan-loss estimates.\n- No current external cohort or time-based client split.\n- Repayment-code meanings are not fully documented.\n- No actual application assessment, personal data upload, automated decisions or group-specific thresholds.\n- No classifier retraining, recalibration or holdout reselection.\n- Demographic wrong-decline disparities; neither model is suitable for operational lending.")
    st.markdown("### Reports")
    for name in ["DATA_CARD.md","MODEL_CARD.md","VALIDATION_REPORT.md","FAIRNESS_REPORT.md","SCORECARD_GUIDE.md","DECISION_POLICY.md","REPRODUCIBILITY.md"]:
        p=ROOT/"docs"/name
        with st.expander(name.replace("_"," ").replace(".md","").title()):
            st.markdown(p.read_text(encoding="utf-8"))
            st.download_button("Download Markdown report",p.read_bytes(),file_name=name,mime="text/markdown",key=name)
    with st.expander("Source fingerprint"):
        st.code(json.loads((ROOT/"PROJECT_MANIFEST.json").read_text())["source_holdout_freeze_sha256"])
    st.markdown("[Original UCI dataset](https://doi.org/10.24432/C55S3H) · CC BY 4.0")

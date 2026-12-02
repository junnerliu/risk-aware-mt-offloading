"""Build the English CSV, PNG and SVG research tables from existing and final evidence."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from setup7b import FREEZE, HY, PAPER, S, read

ROOT_STATS=S.parent
FILES={
 1:"Table_01_Model_quality_and_compute",
 2:"Table_02_Frozen_prediction_performance",
 3:"Table_03_Fixed_safety_margin_results",
 4:"Table_04_Development_queue_policy_performance",
 5:"Table_05_Development_service_time_stress",
 6:"Table_06_Development_ablation",
 7:"Table_07_Final_independent_validation",
 8:"Figure_08_Final_quality_latency_compute_pareto",
}
POLICY_LABELS=dict(all_edge="All OPUS-MT",all_cloud="All HY-MT1.5",random="Random offloading",
    gain="Quality gain only",queue_cost="Queue + cost, no margin",fixed80="Fixed P80",fixed85="Fixed P85",
    fixed90="Fixed P90",fixed95="Fixed P95",adaptive="Adaptive",no_queue="No queue pressure",
    no_deadline="No deadline pressure",no_budget="No budget pressure",no_history="No online history",
    no_dynamic="Fixed q, retain history",adaptive_source="Source text only")
SHIFTS=dict(original="Original",plus15="+15%",plus30="+30%",step="Clock step")
SCHEDULE_METRICS=dict(mean_comet="Mean COMET",timely_comet="On-time COMET",
    conditional_ontime_comet="Conditional on-time COMET",mean_response_ms="Mean response (ms)",
    mean_replay_p95_response_ms="Mean replay P95 (ms)",late_rate="Late rate",
    budget_satisfaction_rate="Budget satisfaction",actual_cloud_service_s="Mean cloud compute (s)",
    budget_utilization="Budget utilization",cloud_share="Cloud-call rate",
    cumulative_overrun_s="Cumulative overrun (s)",decision_overhead_mean_ms="Mean decision cost (ms)")
CONTRAST_LABELS=dict(budget_satisfied="Budget satisfaction (pp)",cumulative_overrun_s="Cumulative overrun (s)",
                     timely_comet="On-time COMET",late_rate="Late rate (pp)",actual_cloud_service_s="Mean cloud compute (s)",
                     mean_comet="Mean COMET",p95_response_ms="Mean replay P95 (ms)")


def phase(phase_name,file):
    return pd.read_csv(ROOT_STATS/phase_name/file,low_memory=False)


def model_label(x):
    if x.startswith("Helsinki"):
        return "OPUS-MT"
    if x==HY:
        return "HY-MT1.5"
    if x.startswith("facebook"):
        return "NLLB-200 600M"
    return x


def save_fig(fig,key):
    for suffix in ("png","svg"):
        fig.savefig(PAPER/f"{key}.{suffix}",dpi=200,facecolor="white")
    plt.close(fig)


def cell(x,digits=3):
    if isinstance(x,(float,np.floating)) and not np.isfinite(x):
        return "—"
    if isinstance(x,(float,np.floating)):
        return f"{x:,.{digits}f}"
    return str(x)


def render_table(image,index,title,context,displays=None,footnote=None):
    if displays is None:
        displays={}
    columns=list(image)
    mapped=[[displays.get(k,cell)(v) for k,v in row.items()] for row in image.to_dict("records")]
    leaders=[max(8,len(k),max(len(row[i]) for row in mapped)) for i,k in enumerate(columns)]
    weights=np.array(leaders)+4
    width=max(10,sum(weights)*.088)
    height=max(3.6,1.65+.305*(len(image)+1))
    fig=plt.figure(figsize=(width,height),facecolor="#ffffff")
    fig.text(.04,.965,title,va="top",fontsize=16,fontweight="bold",color="#162838")
    fig.text(.04,.91,context,va="top",fontsize=9,color="#526475")
    bottom=.12 if footnote else .068
    ax=fig.add_axes([.04,bottom,.93,.79-bottom])
    ax.set_axis_off()
    table=ax.table(cellText=mapped,colLabels=columns,cellLoc="right",colWidths=weights/weights.sum(),
                   bbox=[0,0,1,1])
    table.auto_set_font_size(False)
    table.set_fontsize(8.9)
    for (r,c),source in table.get_celld().items():
        source.set_linewidth(.27)
        source.set_edgecolor("#d8e2e7")
        text=source.get_text()
        if r==0:
            source.set_facecolor("#24445d")
            text.set_color("white")
            text.set_weight("bold")
        else:
            source.set_facecolor("#edf4f7" if r%2==0 else "#ffffff")
            text.set_color("#203744")
        text.set_ha("left" if c==0 or (r and isinstance(image.iloc[r-1,c],str)) else "right")
    if footnote:
        fig.text(.04,.035,footnote,ha="left",va="bottom",fontsize=8,color="#526475")
    save_fig(fig,FILES[index])


def translation():
    rows=[]
    path=ROOT_STATS/"04_统计分析结果.csv"
    a=pd.read_csv(path)
    keep={"sentence_chrfpp_mean":"chrfpp","corpus_bleu":"bleu","end_to_end_ms_mean":"mean_core",
          "end_to_end_ms_median":"median_core","end_to_end_ms_p95":"p95_core"}
    x=a[a.metric.isin(keep)].pivot(index=["direction","model","n"],columns="metric",values="value").reset_index()
    rows.append(x.rename(columns=keep).assign(data_scope="Stage 1: dev pilot",bleu_basis="Recorded corpus BLEU"))
    b=phase("第二阶段","09_三模型性能对比结果.csv")
    ren={"chrfpp_mean":"chrfpp","comet_mean":"comet","corpus_bleu":"bleu","end_to_end_ms_mean":"mean_core",
         "end_to_end_ms_median":"median_core","end_to_end_ms_p95":"p95_core"}
    rows.append(b.rename(columns=ren).assign(data_scope="Stage 2: new dev subset",bleu_basis="Recorded corpus BLEU"))
    d=phase("第三阶段","13_全量翻译质量与耗时数据.csv")
    agg=d.groupby(["direction","model"]).agg(n=("id","size"),comet=("comet_mean","mean"),chrfpp=("chrfpp_mean","mean"),
        mean_core=("end_to_end_ms_median","mean"),median_core=("end_to_end_ms_median","median"),
        p95_core=("end_to_end_ms_median",lambda x:x.quantile(.95))).reset_index()
    bleu=phase("第三阶段","语料级BLEU_分重复.csv").query("repeat == 1")[["model","direction","bleu"]]
    rows.append(agg.merge(bleu,on=["direction","model"],validate="one_to_one").assign(
        data_scope="Stage 3: full dev",bleu_basis="First repeat"))
    for stage,source in (("Stage 5: devtest development",phase("第五阶段","23_独立样本模型性能结果.csv")),
                         ("Stage 7B: final held-out test",pd.read_csv(S/"最终独立翻译模型实测性能.csv"))):
        rows.append(source.rename(columns={"comet_mean_avg":"comet","chrfpp_mean_avg":"chrfpp","bleu_repeat1":"bleu",
            "end_to_end_median_ms_avg":"mean_core","end_to_end_median_ms_p50":"median_core",
            "end_to_end_median_ms_p95":"p95_core"}).assign(data_scope=stage,bleu_basis="First repeat"))
    headers=dict(data_scope="Evidence scope",direction="Direction",model="Model",n="Sources",comet="Mean COMET",
        chrfpp="Mean sentence chrF++",bleu="Corpus BLEU",mean_core="Mean local processing (ms)",
        median_core="Median local processing (ms)",p95_core="P95 local processing (ms)",bleu_basis="BLEU basis")
    data=pd.concat([x.reindex(columns=headers) for x in rows],ignore_index=True)
    data["model"]=data.model.map(model_label)
    data=data.rename(columns=headers)
    data.to_csv(PAPER/(FILES[1]+".csv"),index=False)
    image=data.drop(columns=["BLEU basis","Median local processing (ms)"])
    render_table(image,1,"Table 1. Translation quality and local processing time",
        "Development and final datasets by translation direction",
        footnote="Latency is summarized from per-source repeat medians. Corpus BLEU basis is identified in the CSV.")


def prediction():
    rows=[]
    old=phase("第三阶段","14_质量增益预测模型性能.csv")
    a=old[old.candidate.eq(HY)&old.target.eq("gain_mean")&old.cv_selected&~old.direction.eq("pooled")].copy()
    a["scope_name"]="Stage 3: dev diagnostic"
    a["kind"]="COMET gain"
    a["feature"]="Source text"
    rows.append(a)
    for k,n in ((18,"18_质量增益预测对比结果.csv"),(19,"19_推理耗时预测结果.csv")):
        dd=phase("第四阶段",n)
        mask=dd.method.eq("selected")&dd.scope.eq("oof")&dd.feature.isin(["A","C"])
        dd=dd[mask & (dd.model.eq("HY")&dd.metric.eq("comet_mean") if k==18 else dd.model.isin(["HY","OPUS"]))].copy()
        dd["kind"]="COMET gain" if k==18 else dd.model.map({"OPUS":"OPUS-MT time","HY":"HY-MT1.5 time"})
        dd["scope_name"]="Stage 4: dev out-of-fold"
        rows.append(dd)
    sources=(("Stage 5: devtest development",phase("第五阶段","24_独立质量与耗时预测结果.csv")),
             ("Stage 7B: final held-out test",pd.read_csv(S/"39_最终独立质量与耗时预测结果.csv")))
    for scope,data in sources:
        x=data[data.method.isin(["A","C"])&~data.scope.eq("quality_first")].copy()
        x["feature"]=x.method
        x["scope_name"]=scope
        x["kind"]=x.target.map(dict(gain="COMET gain",OPUS="OPUS-MT time",HY="HY-MT1.5 time"))
        rows.append(x)
    headers=dict(scope_name="Evidence scope",direction="Direction",kind="Target",feature="Feature set",n="Sources",
                 mae="MAE",rmse="RMSE",r2="R²",spearman="Spearman rho",auroc="AUROC",average_precision="Average precision")
    data=pd.concat([x.reindex(columns=headers) for x in rows],ignore_index=True)
    data["feature"]=data.feature.replace({"A":"Source text","C":"Source + encoder"})
    data=data.rename(columns=headers)
    data.to_csv(PAPER/(FILES[2]+".csv"),index=False)
    image=data[data["Feature set"].eq("Source + encoder")|data["Evidence scope"].str.startswith("Stage 3")]
    render_table(image,2,"Table 2. Frozen prediction performance",
        "Development estimates and held-out English-to-Chinese validation",
        footnote="The CSV gives both feature sets. The visual table shows combined features where available. Timing errors are in ms.")


def static():
    data=phase("第五阶段","25_计算预算安全余量实验结果.csv")
    data=data[data.strategy.isin(["joint_0","joint_80","joint_90","joint_95"])].copy()
    data["margin"]=data.strategy.map({"joint_0":"No margin","joint_80":"P80","joint_90":"P90","joint_95":"P95"})
    data["overrun_s"]=data.overrun_ms/1000
    data["scope_name"]="Stage 5: devtest development"
    headers=dict(scope_name="Evidence scope",direction="Direction",budget_pct="Extra compute budget (%)",margin="Fixed margin",
        mean_comet_gain="COMET gain",mean_comet="Mean COMET",satisfaction_rate="Budget satisfaction",
        overrun_s="Recorded overrun (s)",call_share="Cloud-call rate")
    full=data[list(headers)].rename(columns=headers)
    full.to_csv(PAPER/(FILES[3]+".csv"),index=False)
    img=full[full["Extra compute budget (%)"].eq(20)].drop(columns="Evidence scope")
    render_table(img,3,"Table 3. Fixed budget safety margins",
        "Stage 5 development evidence at the preselected 20% extra-processing budget",
        {"Budget satisfaction":percent,"Cloud-call rate":percent,"COMET gain":lambda x:cell(x,4)},
        "These static budgets apply to additional processing over the edge baseline. Queue experiments use total cloud service seconds.")


def percent(x):
    return "—" if pd.isna(x) else f"{100*x:.1f}%"


def schedule(settings):
    raw=phase("第六阶段","31_调度算法对照实验结果.csv")
    anchor=raw[raw.scenario.eq(settings["originals"]["original_main"])].copy()
    anchor["policy"]=anchor.policy.map(POLICY_LABELS)
    selected=dict(policy="Policy",**SCHEDULE_METRICS)
    cols=[c for c in selected if c in anchor]
    data=anchor[cols].rename(columns=selected)
    data.insert(0,"Evidence scope","Stage 6: development replay")
    data.to_csv(PAPER/(FILES[4]+".csv"),index=False)
    image=data[["Policy","Mean COMET","On-time COMET","Mean response (ms)","Mean replay P95 (ms)",
                "Late rate","Budget satisfaction","Mean cloud compute (s)","Mean decision cost (ms)"]]
    render_table(image,4,"Table 4. Network and queue policy comparison",
        "Stage 6 development replay | original main scenario | 20% budget",
        {"Mean COMET":lambda x:cell(x,5),"On-time COMET":lambda x:cell(x,5),
         "Late rate":percent,"Budget satisfaction":percent},
        "Processing time was measured locally. Network and queue time were simulated; all policies share the same capacity.")


def stress():
    raw=phase("第七阶段A","34_压力测试结果.csv")
    narrowed=raw[raw.scenario.eq("ALL_SCENES")&raw.budget_pct.ne(0)].copy()
    narrowed["shift"]=narrowed["shift"].map(SHIFTS)
    narrowed["policy"]=narrowed.policy.map(POLICY_LABELS)
    selected=dict(budget_pct="Budget (%)",shift="Service-time condition",policy="Policy",**SCHEDULE_METRICS)
    table=narrowed[[c for c in selected if c in narrowed]].rename(columns=selected)
    table.insert(0,"Evidence scope","Stage 7A: development stress")
    table.to_csv(PAPER/(FILES[5]+".csv"),index=False)
    image=[]
    for (budget,condition),part in table.groupby(["Budget (%)","Service-time condition"],sort=False):
        q=part.set_index("Policy")
        row={"Budget (%)":budget,"Service-time condition":condition}
        for p,key in (("Adaptive","Adaptive"),("Fixed P80","P80"),("Fixed P85","P85"),("Fixed P95","P95")):
            row[key+" on-time COMET"]=q.at[p,"On-time COMET"]
            row[key+" within budget"]=percent(q.at[p,"Budget satisfaction"])
        image.append(row)
    render_table(pd.DataFrame(image),5,"Table 5. Development stress tests by budget and service-time condition",
        "Stage 7A | 12 equally weighted traffic and network scenarios per condition",
        footnote="The companion CSV retains the full policy set for the 12 budget and service-time combinations.")


def ablation():
    d=phase("第七阶段A","35_算法消融实验结果.csv")
    d=d[d.scenario.eq("ALL_SCENES")&d.budget_pct.eq(0)&d.metric.isin(
        ["timely_comet","mean_comet","budget_satisfied","late_rate","actual_cloud_service_s","decision_overhead_mean_ms"])].copy()
    d["immediate_flip"]=d.apply(lambda row:row.get(row.comparator+"_tier_flips_rate",np.nan),axis=1)
    d["comparator"]=d.comparator.map(POLICY_LABELS)
    d["metric"]=d.metric.map(dict(timely_comet="On-time COMET",mean_comet="Mean COMET",budget_satisfied="Budget satisfaction",
                late_rate="Late rate",actual_cloud_service_s="Mean cloud compute (s)",decision_overhead_mean_ms="Mean decision cost (ms)"))
    cols=dict(comparator="Removed module or feature",metric="Metric",delta="Adaptive minus ablation",
              ci_lower="95% CI lower",ci_upper="95% CI upper",immediate_flip="Immediate route-change rate")
    raw=d[list(cols)].rename(columns=cols)
    raw.insert(0,"Evidence scope","Stage 7A: development stress")
    raw.to_csv(PAPER/(FILES[6]+".csv"),index=False)
    image=[]
    for label,g in raw.groupby("Removed module or feature",sort=False):
        q=g.set_index("Metric")
        row={"Removed module or feature":label}
        row["Immediate route changes"]=percent(q["Immediate route-change rate"].iat[0])
        for k in ("On-time COMET","Budget satisfaction","Late rate"):
            v=q.loc[k]; scale=1 if k=="On-time COMET" else 100
            delta=v["Adaptive minus ablation"]*scale
            lo=v["95% CI lower"]*scale
            hi=v["95% CI upper"]*scale
            digits=5 if scale==1 else 2
            row[k+(" (pp)" if scale==100 else "")]=f"{delta:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"
        image.append(row)
    render_table(pd.DataFrame(image),6,"Table 6. Adaptive risk ablations",
        "Stage 7A development stress grid | paired 95% intervals, adaptive minus each variant",
        footnote="Immediate route changes are measured in the full adaptive state. The text-only comparison changes the predictor feature set.")


def primary():
    raw=pd.read_csv(S/"事前锁定比较与置信区间.csv")
    name_map={"P1":"5% budget, +30% time","P2":"20% budget, clock step","P3":"Original main scenario"}
    out=[]
    for r in raw.itertuples():
        scale=100 if r.metric in ("budget_satisfied","late_rate") else 1
        out.append({"Evidence scope":"Stage 7B: final held-out test","Locked contrast":name_map[r.contrast],
             "Comparator":POLICY_LABELS[r.reference_policy],"Metric":CONTRAST_LABELS[r.metric].replace("(pp)","(%)"),
            "Adaptive":r.adaptive*scale,"Comparator result":r.reference*scale,"Difference":r.delta*scale,
            "95% CI lower":r.ci_lower*scale,"95% CI upper":r.ci_upper*scale,"Common replay pairs":r.paired_replays})
    table=pd.DataFrame(out)
    table.to_csv(PAPER/(FILES[7]+".csv"),index=False)
    data=table.drop(columns="Evidence scope").copy()
    for k in ("Adaptive","Comparator result","Difference","95% CI lower","95% CI upper"):
        data[k]=[cell(v,5 if "COMET" in m else 2) for v,m in zip(data[k],data.Metric,strict=True)]
    render_table(data,7,"Table 7. Final held-out strategy contrasts",
        "Stage 7B | 414 sources | adaptive minus each prespecified comparator",
        footnote="The first two blocks aggregate 12 scenarios. For rates, differences and confidence intervals are in percentage points.")


def pareto(settings):
    d=pd.read_csv(S/"41_最终独立策略差异与Pareto分析.csv",low_memory=False)
    d=d[d.record_type.eq("pareto")&d.scenario.eq("ALL_SCENES")].copy()
    d=d[(d.budget_pct.eq(5)&d["shift"].eq("plus30"))|(d.budget_pct.eq(20)&d["shift"].eq("step"))]
    labels=dict(budget_pct="Budget (%)",shift="Service-time condition",policy="Policy",
                pareto_all="Three-objective frontier",pareto_budget_feasible="Budget-feasible frontier",
                all_runs_budget_feasible="Within budget in all replays",**SCHEDULE_METRICS)
    export=d[list(labels)].copy()
    export.policy=export.policy.map(POLICY_LABELS)
    export["shift"]=export["shift"].map(SHIFTS)
    export=export.rename(columns=labels)
    export.to_csv(PAPER/(FILES[8]+".csv"),index=False)
    fig,axes=plt.subplots(2,2,figsize=(12.3,8.2),layout="constrained")
    selected=["adaptive","fixed80","fixed85","fixed90","fixed95","queue_cost","all_edge"]
    shapes=("o","s","^","D","X","v","P")
    colors=("#b04c29","#3c638c","#51968e","#7c71ae","#62676a","#91783f","#2d4050")
    by=[(5,"plus30","5% budget, +30% service time"),(20,"step","20% budget, clock step")]
    for col,(budget,profile,title) in enumerate(by):
        g=d[d.budget_pct.eq(budget)&d["shift"].eq(profile)].set_index("policy")
        axes[0,col].set_title(title)
        for row,(metric,yl,scale) in enumerate((("mean_comet","Mean COMET",1),("late_rate","Late rate (%)",100))):
            ax=axes[row,col]
            for policy,color,marker in zip(selected,colors,shapes,strict=True):
                a=g.loc[policy]
                ax.scatter(a.actual_cloud_service_s,a[metric]*scale,label=POLICY_LABELS[policy],marker=marker,
                           s=65,c=[color],alpha=1 if a.all_runs_budget_feasible else .64,
                           linewidths=1.1,edgecolors="#ffffff",zorder=4 if policy=="adaptive" else 3)
            ax.axvline(settings["final"]["budget_s"][str(budget)],ls=":",color="#324355",lw=1.)
            ax.set_ylabel(yl)
            ax.grid(axis="y",alpha=.22)
            ax.xaxis.set_major_locator(MaxNLocator(6))
        axes[1,col].set_xlabel("Actual mean cloud compute (s)")
    handles,labels=axes[0,1].get_legend_handles_labels()
    fig.legend(handles,labels,ncols=4,loc="outside lower center",frameon=False)
    fig.suptitle("Figure 8. Final held-out quality, lateness and cloud compute")
    save_fig(fig,FILES[8])


def main():
    settings=read(FREEZE)
    plt.rcParams.update({"font.family":"DejaVu Sans","svg.fonttype":"none","axes.spines.top":False,
                         "axes.spines.right":False,"axes.labelsize":11,"figure.titlesize":16})
    translation()
    prediction()
    static()
    schedule(settings)
    stress()
    ablation()
    primary()
    pareto(settings)
    print("Exported 8 English items in CSV, PNG and SVG.",flush=True)


if __name__=="__main__":
    main()

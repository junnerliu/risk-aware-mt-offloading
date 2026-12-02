"""Paired seed bootstrap, realized-spend comparison, Pareto analysis and figures."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from design7 import ABLATIONS, BUDGETS, DESIGN, F, R, S, SHIFTS

METRICS = ("mean_comet", "timely_comet", "mean_response_ms", "p95_response_ms", "late_rate",
           "budget_satisfied", "overrun_s", "actual_cloud_service_s", "budget_utilization",
           "cloud_share", "decision_overhead_mean_ms", "decision_overhead_p95_ms", "mean_risk_q")
UNIT = ["scenario","budget_pct","shift","seed"]
SCOPE = ["scenario","budget_pct","shift"]
COMP = ("fixed80","fixed85","fixed90","fixed95","queue_cost",*ABLATIONS,"adaptive_source")
LABEL = dict(all_edge="All edge", all_cloud="All cloud", random="Random", gain="Gain only",
             queue_cost="Queue / cost", fixed80="Fixed P80", fixed85="Fixed P85",fixed90="Fixed P90",
             fixed95="Fixed P95", adaptive="Adaptive", no_queue="No queue pressure",
             no_deadline="No deadline pressure", no_budget="No budget pressure", no_history="No history",
             no_dynamic="Fixed q + history", adaptive_source="Adaptive, text only")
SHIFT_NAMES = dict(original="Original",plus15="+15%",plus30="+30%",step="Clock step")


def scopes(frame):
    for key,g in frame.groupby(SCOPE,sort=False,observed=True):
        yield dict(zip(SCOPE,key,strict=True)),g
    for key,g in frame.groupby(SCOPE[1:],sort=False,observed=True):
        yield dict(scenario="ALL_SCENES",budget_pct=key[0],shift=key[1]),g
    yield dict(scenario="ALL_SCENES",budget_pct=0,shift="ALL_SHIFTS"),frame


def aggregate(frame):
    records=[]
    cols=list(METRICS)
    for loc,g in scopes(frame):
        for policy,x in g.groupby("policy",sort=False,observed=True):
            row=dict(loc,policy=policy,replays=len(x),tasks_per_replay=int(x.n.iloc[0]),
                     budget_s=x.budget_s.iloc[0] if x.budget_s.nunique()==1 else np.nan,
                     budget_satisfied_replays=int(x.budget_satisfied.sum()),cumulative_overrun_s=x.overrun_s.sum())
            row.update(x[cols].mean().to_dict())
            records.append(row)
    stats=pd.DataFrame(records).rename(columns={
        "p95_response_ms":"mean_replay_p95_response_ms",
        "budget_satisfied":"budget_satisfaction_rate",
        "overrun_s":"mean_overrun_s",
        "decision_overhead_p95_ms":"mean_replay_decision_overhead_p95_ms"})
    base=stats[stats.policy.eq("all_edge")].set_index(SCOPE)
    stats["mean_comet_gain_vs_all_edge"]=stats.mean_comet-base.mean_comet.reindex(
        pd.MultiIndex.from_frame(stats[SCOPE])).to_numpy()
    stats["timely_comet_gain_vs_all_edge"]=stats.timely_comet-base.timely_comet.reindex(
        pd.MultiIndex.from_frame(stats[SCOPE])).to_numpy()
    return stats


class Bootstrap:
    def __init__(self,config):
        self.cfg=config
        rng=np.random.default_rng(config["seed"])
        self.draws={i:rng.integers(0,i,size=(config["replicates"],i)) for i in range(1,11)}

    def effects(self, values, minimum=1):
        units=values.groupby(level="seed").mean()
        length=len(units)
        if not length:
            return np.full((3,values.shape[1]),np.nan),length
        vector=units.to_numpy()
        effect=vector.mean(axis=0)
        if length<minimum:
            return np.vstack([effect,np.full((2,len(effect)),np.nan)]),length
        replicates=vector[self.draws[length]].mean(axis=1)
        return np.vstack((effect,np.quantile(replicates,[.025,.975],axis=0))),length


def pairs(frame,design,bootstrap):
    allrows=[]
    matchrows=[]
    cols=list(METRICS)
    primary=design["near_actual_spend"]
    for loc,g in scopes(frame):
        a=g[g.policy.eq("adaptive")].set_index(UNIT).sort_index()
        for policy in COMP:
            b=g[g.policy.eq(policy)].set_index(UNIT).reindex(a.index)
            assert not b.n.isna().any()
            diff=a[cols].astype(float)-b[cols].astype(float)
            effects,seeds=bootstrap.effects(diff)
            for metric,(point,lo,hi) in zip(cols,effects.T,strict=True):
                allrows.append(dict(loc,method="adaptive",comparator=policy,metric=metric,
                                    delta=point,ci_lower=lo,ci_upper=hi,seed_units=seeds,paired_replays=len(diff)))
            if policy not in primary["strong_baselines"]:
                continue
            for cap_fraction in (primary["primary_abs_gap_fraction_cap"],primary["sensitivity_abs_gap_fraction_cap"]):
                gap=diff.actual_cloud_service_s.abs()
                midpoint=(a.actual_cloud_service_s+b.actual_cloud_service_s)/2
                limit=np.minimum(a.budget_s*cap_fraction,midpoint*primary["max_gap_fraction_mean_spend"])
                matches=(gap<=limit+1e-10)&a.budget_satisfied&b.budget_satisfied
                selected=diff[matches]
                fields=["mean_comet","timely_comet","late_rate","p95_response_ms","actual_cloud_service_s",
                        "budget_utilization","cloud_share"]
                effects,seeds=bootstrap.effects(selected[fields],primary["min_matched_units_for_ci"])
                for metric,(point,lo,hi) in zip(fields,effects.T,strict=True):
                    matchrows.append(dict(loc,record_type="near_realized_spend",policy="adaptive",
                        comparator=policy,metric=metric,delta=point,ci_lower=lo,ci_upper=hi,
                        seed_units=seeds,paired_replays=len(selected),available_pairs=len(g)//g.policy.nunique(),
                        cap_gap_fraction=cap_fraction,mean_abs_gap_s=gap[matches].mean(),
                        adaptive_mean_spend_s=a.actual_cloud_service_s[matches].mean(),
                        comparator_mean_spend_s=b.actual_cloud_service_s[matches].mean()))
    return pd.DataFrame(allrows),pd.DataFrame(matchrows)


def dominates(a,b):
    tol=1e-10
    return np.all(a<=b+tol) and np.any(a<b-tol)


def frontier(stats):
    out=[]
    for _,frame in stats[stats.budget_pct.ne(0)].groupby(SCOPE,sort=False,observed=True):
        objective=frame[["mean_comet","actual_cloud_service_s","late_rate"]].to_numpy()*[-1,1,1]
        feasible=frame.budget_satisfaction_rate.to_numpy()==1.
        for i,row in enumerate(frame.to_dict("records")):
            all_dom=[j for j,candidate in enumerate(objective) if j!=i and dominates(candidate,objective[i])]
            row.update(record_type="pareto",all_runs_budget_feasible=bool(feasible[i]),pareto_all=not all_dom,
                       pareto_budget_feasible=bool(feasible[i] and not any(feasible[j] for j in all_dom)),
                       dominators=" ".join(frame.iloc[j].policy for j in all_dom),
                       feasible_dominators=" ".join(frame.iloc[j].policy for j in all_dom if feasible[j]))
            out.append(row)
    return pd.DataFrame(out)


def diagnostics(design):
    raw=pd.read_csv(R/"同状态反事实与风险触发统计.csv")
    rows=[]
    for loc,g in scopes(raw):
        denominator=len(g)*598
        row=dict(loc,requests=denominator,replays=len(g))
        for metric in raw.columns.difference([*UNIT,"policy"]):
            value=g[metric].sum()
            row[metric]=int(value)
            row[metric+"_rate"]=value/denominator
        rows.append(row)
    frame=pd.DataFrame(rows)
    frame.to_csv(S/"模块即时决策影响统计.csv",index=False)
    return frame


def save(fig,name):
    for ext in ("png","svg"):
        fig.savefig(F/f"{name}.{ext}",dpi=190)
    plt.close(fig)


def draw(stats,paired,front,diag,design):
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none",
                         "font.size":10,"figure.titlesize":14,"axes.labelsize":10})
    strong=["adaptive","fixed80","fixed85","fixed90","fixed95","queue_cost"]
    colors=["#b14626","#385c83","#4d8d92","#7e75a7","#666269","#8a7450"]
    styles=["o","s","^","D","x","v"]

    fig,axes=plt.subplots(2,3,figsize=(12,6.5),sharex=True,layout="constrained")
    data=stats[stats.scenario.eq("ALL_SCENES")]
    for j,(b,axcol) in enumerate(zip(BUDGETS,axes.T,strict=True)):
        for p,color,marker in zip(strong,colors,styles,strict=True):
            pick=data[data.budget_pct.eq(b)&data.policy.eq(p)].set_index("shift").loc[list(SHIFTS)]
            axes[0,j].plot(range(len(SHIFTS)),pick.timely_comet,label=LABEL[p],color=color,marker=marker,lw=1.25,ms=4)
            axes[1,j].plot(range(len(SHIFTS)),100*pick.budget_satisfaction_rate,color=color,marker=marker,lw=1.25,ms=4)
        axcol[0].set_title(f"{b}% cloud budget")
        axcol[1].set_xticks(range(len(SHIFTS)),list(SHIFT_NAMES.values()),rotation=15)
        for ax in axcol:
            ax.grid(axis="y",alpha=.2)
    axes[0,0].set_ylabel("Mean on-time COMET")
    axes[1,0].set_ylabel("Budget satisfaction (%)")
    axes[0,0].legend(ncols=2,fontsize=8,loc="best")
    fig.suptitle("Service-time stress with identical scenario and seed weights")
    save(fig,"01_压力条件与按时质量")

    fig,axes=plt.subplots(1,3,figsize=(12.5,4.6),sharey=True,layout="constrained")
    subset=paired[paired.scenario.eq("ALL_SCENES")&paired.budget_pct.eq(0)&paired.comparator.isin(ABLATIONS)]
    order=list(ABLATIONS)[::-1]
    for ax,metric,label,scale in zip(axes,("mean_comet","timely_comet","late_rate"),
        ("Mean COMET","On-time COMET","Late rate (pp)"),(1.,1.,100.),strict=True):
        g=subset[subset.metric.eq(metric)].set_index("comparator").loc[order]
        ys=np.arange(len(g))
        ax.hlines(ys,g.ci_lower*scale,g.ci_upper*scale,color="#486b84")
        ax.scatter(g.delta*scale,ys,color="#b14626",zorder=3)
        ax.axvline(0,color="#333333",ls=":",lw=1)
        ax.set_yticks(ys,[LABEL[p] for p in order])
        ax.set_xlabel(label)
    fig.suptitle("Adaptive minus each ablation, paired 95% intervals by common seed")
    save(fig,"02_消融配对差值")

    fig=plt.figure(figsize=(12,7.6),layout="constrained")
    grid=fig.add_gridspec(3,2,height_ratios=(1,1,.14))
    axes=np.array([[fig.add_subplot(grid[i,j]) for j in range(2)] for i in range(2)])
    legend=fig.add_subplot(grid[2,:])
    legend.set_axis_off()
    graph=[*strong,"all_edge","random","gain"]
    colors_extended=[*colors,"#3d494d","#596f54","#585990"]
    styles_extended=[*styles,"P","h","*"]
    for col,shift in enumerate(("original","step")):
        data=front[front.scenario.eq(design["phase6_main"])&front.budget_pct.eq(20)&
                   front["shift"].eq(shift)].set_index("policy")
        axes[0,col].set_title(SHIFT_NAMES[shift])
        for ax,metric,ylabel,scale in zip(axes[:,col],("late_rate","mean_comet"),
                ("Late rate (%)","Mean COMET"),(100,1),strict=True):
            for policy,color,marker in zip(graph,colors_extended,styles_extended,strict=True):
                row=data.loc[policy]
                ax.scatter(row.actual_cloud_service_s,scale*row[metric],c=[color],marker=marker,
                           s=55,alpha=1 if row.all_runs_budget_feasible else .52,label=LABEL[policy])
            ax.axvline(design["budget_s"]["20"],lw=1,ls=":",color="#666666")
            ax.grid(axis="y",alpha=.19)
            ax.set_xlim(-6,139)
            ax.set_ylabel(ylabel)
        axes[1,col].set_xlabel("Actual cloud compute (s)")
    for row_axes in axes:
        lo=min(x.get_ylim()[0] for x in row_axes)
        hi=max(x.get_ylim()[1] for x in row_axes)
        for ax in row_axes:
            ax.set_ylim(lo,hi)
    handles,labels=axes[0,0].get_legend_handles_labels()
    legend.legend(handles,labels,loc="center",ncols=5,fontsize=9,frameon=False)
    fig.suptitle("Cloud cost, quality and lateness in the main scenario at 20% budget")
    save(fig,"03_真实资源消耗与三目标比较")

    scope=diag[(diag.scenario.eq("ALL_SCENES"))&diag.budget_pct.eq(0)].iloc[0]
    change=np.array([100*scope[p+"_tier_flips_rate"] for p in ABLATIONS])
    q=np.array([100*scope[p+"_q_changes_rate"] for p in ABLATIONS])
    margin=np.array([100*scope[p+"_margin_changes_rate"] for p in ABLATIONS])
    fig,ax=plt.subplots(figsize=(8.2,4.5),layout="constrained")
    y=np.arange(len(change))
    for off,series,label,col,marker in [(-.18,q,"Quantile","#466b8b","o"),
         (0,margin,"Cloud margin","#4a8a88","s"),(.18,change,"Routing tier","#b14626","^")]:
        ax.scatter(series,y+off,label=label,color=col,marker=marker)
    ax.set_yticks(y,[LABEL[p] for p in ABLATIONS])
    ax.invert_yaxis()
    ax.set_xlabel("Requests with immediate counterfactual change (%)")
    ax.legend(loc="best")
    ax.grid(axis="x",alpha=.2)
    ax.set_title("Ablation on the same adaptive decision state")
    save(fig,"04_模块触发与即时改派")


def main():
    design=json.loads(DESIGN.read_text())
    raw=pd.read_csv(R/"逐场景条件种子策略指标.csv")
    assert len(raw)==23040 and len(raw.drop_duplicates([*UNIT,"policy"]))==len(raw)
    stats=aggregate(raw)
    stats.to_csv(S/"34_压力测试结果.csv",index=False)
    allpairs,matches=pairs(raw,design,Bootstrap(design["bootstrap"]))
    allpairs.to_csv(S/"压力测试配对差值与置信区间.csv",index=False)
    diag=diagnostics(design)
    modes=[*ABLATIONS,"adaptive_source"]
    selected=allpairs[allpairs.comparator.isin(modes)].merge(
        stats,how="left",left_on=[*SCOPE,"comparator"],right_on=[*SCOPE,"policy"],validate="many_to_one")
    selected.merge(diag,on=SCOPE,how="left",validate="many_to_one",suffixes=("","_adaptive")).to_csv(
        S/"35_算法消融实验结果.csv",index=False)
    front=frontier(stats)
    pd.concat([front,matches],ignore_index=True).to_csv(S/"36_实际资源消耗与Pareto分析.csv",index=False)
    draw(stats,allpairs,front,diag,design)
    print("complete",len(stats),len(allpairs),len(selected),len(front),len(matches),flush=True)


if __name__=="__main__":
    main()

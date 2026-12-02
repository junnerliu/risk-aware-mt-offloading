"""Plot locked contrasts and the complete budget/shift scope summary."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from setup7b import F, S
from paper7b import CONTRAST_LABELS, POLICY_LABELS, SHIFTS


def save(fig,name):
    for kind in ("svg","png"):
        fig.savefig(F/f"{name}.{kind}",dpi=190)
    plt.close(fig)


def contrasts():
    d=pd.read_csv(S/"事前锁定比较与置信区间.csv")
    main=d[d.contrast.isin(["P1","P2"])]
    fig=plt.figure(figsize=(12,6),layout="constrained")
    gs=fig.add_gridspec(2,6)
    axes=[fig.add_subplot(gs[0,0:3]),fig.add_subplot(gs[0,3:6]),
          fig.add_subplot(gs[1,0:2]),fig.add_subplot(gs[1,2:4]),fig.add_subplot(gs[1,4:6])]
    for row,ax in zip(main.itertuples(),axes,strict=True):
        scale=100 if row.metric in ("budget_satisfied","late_rate") else 1
        ax.axvline(0,lw=.9,ls=":",color="#566b7b")
        ax.hlines(0,row.ci_lower*scale,row.ci_upper*scale,color="#526b8d",lw=2)
        ax.scatter(row.delta*scale,0,color="#b04c29",s=48,zorder=3)
        ax.set_yticks([])
        ax.set_ylim(-.7,.7)
        if row.ci_lower==row.ci_upper==0.0:
            ax.set_xlim(-1.,1.)
        row_label="5% / +30%, vs. Fixed P95" if row.contrast=="P1" else "20% / clock step, vs. Fixed P85"
        ax.set_title(row_label,fontsize=10,color="#3b5265")
        ax.set_xlabel(CONTRAST_LABELS[row.metric])
        ax.spines["left"].set_visible(False)
    fig.suptitle("Final independent validation: prespecified paired contrasts",fontsize=15)
    save(fig,"01_Final_prespecified_contrasts")


def stress():
    d=pd.read_csv(S/"40_最终独立调度实验结果.csv")
    d=d[d.scenario.eq("ALL_SCENES")&d.budget_pct.ne(0)]
    policies=["adaptive","fixed80","fixed85","fixed90","fixed95","queue_cost"]
    colors=["#b04c29","#3c638c","#51968e","#7c71ae","#62676a","#91783f"]
    markers=["o","s","^","D","X","v"]
    fig,axes=plt.subplots(2,3,figsize=(12.8,6.9),layout="constrained",sharey="row")
    for j,budget in enumerate((5,10,20)):
        axes[0,j].set_title(f"{budget}% of reference cloud time")
        for p,color,m in zip(policies,colors,markers,strict=True):
            rows=d[d.budget_pct.eq(budget)&d.policy.eq(p)].set_index("shift").loc[list(SHIFTS)]
            for k,(metric,factor) in enumerate((("timely_comet",1),("budget_satisfaction_rate",100))):
                axes[k,j].plot(range(len(SHIFTS)),rows[metric]*factor,marker=m,color=color,
                    lw=1.5,ms=5,label=POLICY_LABELS[p])
        for ax in axes[:,j]:
            ax.set_xticks(range(len(SHIFTS)),list(SHIFTS.values()),rotation=13)
            ax.grid(axis="y",alpha=.2)
    axes[0,0].set_ylabel("On-time COMET")
    axes[1,0].set_ylabel("Budget satisfaction (%)")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncols=3,loc="outside lower center",frameon=False)
    fig.suptitle("Final held-out performance over all budget and service-time conditions",fontsize=15)
    save(fig,"02_Final_stress_conditions")


if __name__=="__main__":
    plt.rcParams.update({"svg.fonttype":"none","axes.spines.top":False,"axes.spines.right":False})
    contrasts()
    stress()

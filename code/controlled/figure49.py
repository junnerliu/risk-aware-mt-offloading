"""Render the manuscript's P1/P2 four-panel broken-axis layout from the primary replay."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "05_图表" / HERE.name
STYLES = {
    "all_edge": ("All OPUS-MT", "o", "#202020"),
    "queue_cost": ("Queue + cost (no margin)", "X", "#67717a"),
    "fixed80": ("Fixed P80", "^", "#346c9c"),
    "fixed85": ("Fixed P85", "s", "#86569c"),
    "fixed90": ("Fixed P90", "v", "#368a6c"),
    "fixed95": ("Fixed P95", "D", "#9e781f"),
    "adaptive": ("Adaptive", "*", "#c7512d"),
}
PROFILES = [(5, "plus30", "5% budget; +30% cloud time"), (20, "step", "20% budget; clock step")]


def draw_break(left, right):
    for ax, x in ((left, 1), (right, 0)):
        ax.plot([x], [0], marker=[(-1,-.5),(1,.5)], markersize=10,
                ls="none", color="#242424", mec="#242424", mew=1.05,
                clip_on=False, transform=ax.transAxes, zorder=7)


def draw():
    all_data = pd.read_csv(HERE/"Clean_Primary_FullGrid_Summary.csv",low_memory=False)
    d = all_data.query("record_type=='policy_summary' and scenario=='ALL_SCENES'")
    selected = []
    for budget, shift, title in PROFILES:
        view=d[d.budget_pct.eq(budget)&d["shift"].eq(shift)&d.policy.isin(STYLES)].copy()
        selected.append(view.assign(panel=title))
    fields=["panel","budget_pct","shift","policy","mean_comet","late_rate","actual_cloud_service_s",
            "budget_satisfied_replays","replays","budget_satisfaction_rate"]
    pd.concat(selected)[fields].to_csv(OUT/"Clean_Primary_Pareto_Tradeoff_Data.csv",index=False)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"svg.fonttype":"none",
                         "axes.spines.top":False,"axes.linewidth":.85,"savefig.facecolor":"white"})
    fig=plt.figure(figsize=(12.8,8.28),facecolor="white")
    outer=fig.add_gridspec(2,2,left=.095,right=.974,top=.887,bottom=.232,wspace=.35,hspace=.325)
    for col,table in enumerate(selected):
        local=table.set_index("policy")
        cloud=local.drop(index="all_edge").actual_cloud_service_s
        low,high=cloud.min(),cloud.max()
        pad=(high-low)*.15
        for row,(metric,scale,title) in enumerate((("mean_comet",1,"Mean COMET"),("late_rate",100,"Deadline-miss rate (%)"))):
            inner=outer[row,col].subgridspec(1,2,width_ratios=(1,5),wspace=.045)
            left=fig.add_subplot(inner[0])
            right=fig.add_subplot(inner[1],sharey=left)
            left.spines["right"].set_visible(False)
            right.spines["left"].set_visible(False)
            right.tick_params(axis="y",left=False,labelleft=False)
            left.set_xlim(-1,1)
            left.set_xticks([0])
            right.set_xlim(low-pad,high+pad)
            right.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
            for policy,(name,marker,color) in STYLES.items():
                point=local.loc[policy]
                target=left if policy=="all_edge" else right
                target.scatter(point.actual_cloud_service_s,point[metric]*scale,marker=marker,c=color,
                               alpha=1 if point.budget_satisfaction_rate==1 else .55,s=155 if policy=="adaptive" else 78,
                               linewidths=.6,edgecolors=color,zorder=4 if policy=="adaptive" else 3)
            values=local[metric]*scale
            extra=(values.max()-values.min())*.14
            left.set_ylim(values.min()-extra,values.max()+extra)
            left.yaxis.set_major_locator(MaxNLocator(nbins=6))
            for ax in (left,right):
                ax.grid(axis="y",color="#c8cdd1",alpha=.58,lw=.65)
                ax.set_axisbelow(True)
            left.set_ylabel(title)
            draw_break(left,right)
            box=left.get_position()
            middle=(box.x0+right.get_position().x1)/2
            label="abcd"[row*2+col]
            fig.text(box.x0-.042,box.y1+.006,f"({label})",fontsize=12,fontweight="bold",ha="left",va="bottom")
            if row==0:
                fig.text(middle,box.y1+.014,table.panel.iat[0],fontsize=13,fontweight="bold",ha="center",va="bottom")
            else:
                fig.text(middle,box.y0-.058,"Mean actual cloud compute (s)",ha="center")
    handles=[Line2D([],[],ls="none",marker=shape,color=color,label=name,markersize=11 if k=="adaptive" else 8)
             for k,(name,shape,color) in STYLES.items()]
    fig.legend(handles=handles,ncols=4,loc="lower center",bbox_to_anchor=(.5,.086),frameon=False,
               handletextpad=.5,columnspacing=1.45)
    fig.text(.5,.047,"Faded markers: at least one budget overrun in 120 replays. X-axes omit empty intervals.",
             ha="center",color="#343434",fontsize=10.5)
    basename=OUT/"Clean_Primary_Pareto_Tradeoff"
    fig.savefig(basename.with_suffix(".png"),dpi=300,metadata={"Title":"Final held-out quality–latency–compute trade-offs, clean primary"})
    fig.savefig(basename.with_suffix(".svg"),dpi=300,metadata={"Title":"Final held-out quality–latency–compute trade-offs, clean primary",
           "Description":"Four panels compare mean COMET and deadline misses with actual cloud compute for two stress conditions. "
           "Faded markers indicate at least one overrun. Nonzero policies share the right segment of each broken x axis."})
    plt.close(fig)


if __name__=="__main__":
    draw()

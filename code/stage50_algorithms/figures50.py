"""Generate 300-DPI PNG and vector SVG supplementary figures for MDPI Algorithms (Stage 50)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from protocol50 import FIG_DIR, ROOT, STAT_DIR


def _save_fig(fig, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_five_load_curves(exp_b: pd.DataFrame) -> None:
    cp_tr = exp_b[exp_b.trace.eq("Clean Primary") & exp_b.slice.eq("five_load_by_traffic")]
    cp_p1 = exp_b[exp_b.trace.eq("Clean Primary") & exp_b.slice.eq("five_load_P1_pooled_traffic")]
    loads = [0.45, 0.60, 0.80, 0.95, 1.10]
    u_means = [
        float(cp_p1.loc[cp_p1.reference_nominal_load_index.eq(r), "mean_service_offered_edge_load"].iat[0])
        for r in loads
    ]
    xlabels = [f"{r:.2f}\n({u:.2f})" for r, u in zip(loads, u_means)]

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6))
    palette = {
        "adaptive": ("#c0392b", "o", "-", "Adaptive (proposed)"),
        "aci_router": ("#2980b9", "s", "--", "ACI-based Router"),
        "rolling95": ("#16a085", "^", "-.", "Rolling P95"),
        "fixed95": ("#b7950b", "D", ":", "Fixed P95"),
        "call_ratio": ("#7f8c8d", "x", "--", "Call-Ratio Router"),
        "all_edge": ("#2c3e50", "v", ":", "All OPUS-MT (edge)"),
    }

    # (a) Deadline-miss rate across 5 loads (Poisson vs Bursty MMPP) for Adaptive & All-Edge
    ax = axes[0, 0]
    for traffic, ls, tag in (("poisson", "-", "Poisson"), ("burst", "--", "Bursty MMPP")):
        for pol, col, mk, lbl in (
            ("adaptive", "#c0392b", "o", f"Adaptive ({tag})"),
            ("all_edge", "#34495e", "s", f"All OPUS-MT ({tag})"),
        ):
            sub = cp_tr[cp_tr.traffic.eq(traffic) & cp_tr.policy.eq(pol)].sort_values("reference_nominal_load_index")
            ax.plot(range(len(loads)), sub["late_rate_pct"], color=col, marker=mk, linestyle=ls, linewidth=1.9, label=lbl)
    ax.set_xticks(range(len(loads)), xlabels)
    ax.set_ylabel("Deadline-miss rate (%)")
    ax.set_title("(a) Deadline-miss rate across 5 load regimes (Clean Primary)", fontweight="bold", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.2, frameon=True)

    # (b) Timely COMET across 5 loads (Poisson vs Bursty MMPP)
    ax = axes[0, 1]
    for traffic, ls, tag in (("poisson", "-", "Poisson"), ("burst", "--", "Bursty MMPP")):
        for pol, col, mk, lbl in (
            ("adaptive", "#c0392b", "o", f"Adaptive ({tag})"),
            ("all_edge", "#34495e", "s", f"All OPUS-MT ({tag})"),
        ):
            sub = cp_tr[cp_tr.traffic.eq(traffic) & cp_tr.policy.eq(pol)].sort_values("reference_nominal_load_index")
            ax.plot(range(len(loads)), sub["timely_comet"], color=col, marker=mk, linestyle=ls, linewidth=1.9, label=lbl)
    ax.set_xticks(range(len(loads)), xlabels)
    ax.set_ylabel("On-time COMET")
    ax.set_title("(b) On-time COMET across 5 load regimes (Clean Primary)", fontweight="bold", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.2, frameon=True)

    # (c) P1 (5% budget, +30% cloud slowdown) Budget Satisfaction across 5 loads
    ax = axes[1, 0]
    for pol in ("adaptive", "aci_router", "rolling95", "fixed95", "call_ratio"):
        col, mk, ls, lbl = palette[pol]
        sub = cp_p1[cp_p1.policy.eq(pol)].sort_values("reference_nominal_load_index")
        ax.plot(range(len(loads)), sub["budget_satisfaction_rate_pct"], color=col, marker=mk, linestyle=ls, linewidth=1.9, label=lbl)
    ax.set_xticks(range(len(loads)), xlabels)
    ax.set_xlabel("Reference nominal load index ρ (mean-service offered edge load ρ_edge^offered)")
    ax.set_ylabel("P1 budget satisfaction rate (%)")
    ax.set_title("(c) P1 (5% budget, +30% slowdown) compliance vs. load", fontweight="bold", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.0, frameon=True)

    # (d) P1 Cumulative Overrun (s) across 5 loads (zoomed on ledger-guarded policies; Call-Ratio noted)
    ax = axes[1, 1]
    palette["rolling90"] = ("#8e44ad", "v", "-.", "Rolling P90")
    for pol in ("adaptive", "aci_router", "rolling95", "rolling90", "fixed95"):
        col, mk, ls, lbl = palette[pol]
        sub = cp_p1[cp_p1.policy.eq(pol)].sort_values("reference_nominal_load_index")
        ax.plot(range(len(loads)), sub["cumulative_overrun_s"], color=col, marker=mk, linestyle=ls, linewidth=1.9, label=lbl)
    cr_sub = cp_p1[cp_p1.policy.eq("call_ratio")].sort_values("reference_nominal_load_index")
    cr_min, cr_max = float(cr_sub["cumulative_overrun_s"].min()), float(cr_sub["cumulative_overrun_s"].max())
    ax.text(
        0.03,
        0.93,
        f"Note: Call-Ratio Router incurs {cr_min:.1f}–{cr_max:.1f} s/load (omitted for scale)",
        transform=ax.transAxes,
        fontsize=7.8,
        va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8f9f9", edgecolor="#cccccc"),
    )
    ax.set_xticks(range(len(loads)), xlabels)
    ax.set_xlabel("Reference nominal load index ρ (mean-service offered edge load ρ_edge^offered)")
    ax.set_ylabel("P1 cumulative overrun across 40 replays (s)")
    ax.set_title("(d) P1 cumulative budget overrun vs. load (ledger policies)", fontweight="bold", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.0, frameon=True, loc="center left")

    for a in axes.flat:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    fig.tight_layout()
    _save_fig(fig, "Fig_S1_Five_Load_Regime_Curves")


def plot_baselines_and_pareto(contrasts: pd.DataFrame, pareto: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    pol_order = [
        ("call_ratio", "Call-Ratio"),
        ("fixed95", "Fixed P95"),
        ("rolling90", "Rolling P90"),
        ("rolling95", "Rolling P95"),
        ("feedback_only", "Feedback-Only"),
        ("aci_router", "ACI Router"),
        ("adaptive", "Adaptive"),
    ]
    traces = ["Clean Primary", "Clean Repro", "Historical Contended"]
    colors = ["#2b5c8f", "#4c9a84", "#b87333"]

    # (a) P1 Budget Satisfaction across all 3 traces
    ax = axes[0]
    p1 = contrasts[contrasts.slice.eq("P1_5pct_plus30") & contrasts.metric.eq("budget_satisfied")]
    x = np.arange(len(pol_order))
    width = 0.25
    for t_idx, tname in enumerate(traces):
        sub = p1[p1.trace.eq(tname)].set_index("comparator")
        vals = []
        for pcode, _ in pol_order:
            if pcode == "adaptive":
                vals.append(float(sub["adaptive_mean"].iat[0]))
            else:
                vals.append(float(sub.at[pcode, "comparator_mean"]))
        ax.bar(x + (t_idx - 1) * width, vals, width=width, color=colors[t_idx], label=tname, alpha=0.92)
    ax.set_xticks(x, [lbl for _, lbl in pol_order], rotation=22, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("P1 budget satisfaction rate (%)")
    ax.set_title("(a) P1 (5% budget, +30% cloud time) compliance across traces", fontweight="bold", fontsize=10.5)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5, frameon=True)

    # (b) Expanded 18-policy Budget-Feasible Pareto Frontier participation (excluding zero-cloud all_edge)
    ax = axes[1]
    exp18 = pareto[pareto.policy_pool.eq("expanded_18_policies")]
    show_pols = [
        ("call_ratio", "Call-Ratio"),
        ("call_ratio_ledger", "Call-Ratio+Ledger"),
        ("fixed90", "Fixed P90"),
        ("fixed95", "Fixed P95"),
        ("rolling90", "Rolling P90"),
        ("rolling95", "Rolling P95"),
        ("feedback_only", "Feedback-Only"),
        ("aci_router", "ACI Router"),
        ("adaptive", "Adaptive"),
    ]
    x2 = np.arange(len(show_pols))
    for t_idx, tname in enumerate(traces):
        sub = exp18[exp18.trace.eq(tname)].set_index("policy")
        vals = [int(sub.at[pcode, "pareto_feasible_conditions"]) for pcode, _ in show_pols]
        ax.bar(x2 + (t_idx - 1) * width, vals, width=width, color=colors[t_idx], label=tname, alpha=0.92)
    ax.set_xticks(x2, [lbl for _, lbl in show_pols], rotation=25, ha="right")
    ax.set_ylabel("Budget-feasible Pareto frontier conditions (of 144)")
    ax.set_title("(b) Expanded 18-policy Pareto frontier counts (cloud policies)", fontweight="bold", fontsize=10.5)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5, frameon=True)

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    fig.tight_layout()
    _save_fig(fig, "Fig_S2_Competitive_Baselines_and_Expanded_Pareto")


def plot_dev_dynamics_and_oat(traj_agg: pd.DataFrame, oat: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    # (a) Step-shift candidate cloud margin adaptation trajectory on Development L080_burst_variable (5% budget)
    ax = axes[0]
    sub_t = traj_agg[traj_agg.scenario.eq("L080_burst_variable") & traj_agg.budget_pct.eq(5) & traj_agg.time_bin.le(1.05)]
    styles = [
        ("adaptive", "#c0392b", "-", "Adaptive (proposed)"),
        ("aci_router", "#2980b9", "--", "ACI-based Router"),
        ("rolling95", "#16a085", "-.", "Rolling P95"),
        ("feedback_only", "#8e44ad", ":", "Feedback-Only"),
        ("fixed95", "#b7950b", "--", "Fixed P95"),
    ]
    for pol, col, ls, lbl in styles:
        g = sub_t[sub_t.policy.eq(pol)].sort_values("time_bin")
        ax.plot(g["time_bin"], g["mean_candidate_cloud_margin_ms"], color=col, linestyle=ls, linewidth=1.9, label=lbl)
    ax.axvline(1.0 / 3.0, color="#555555", linestyle=":", linewidth=1.1, label="Step cuts (1/3 & 2/3 of 598/λ)")
    ax.axvline(2.0 / 3.0, color="#555555", linestyle=":", linewidth=1.1)
    ax.set_xlabel("Normalized simulation arrival clock t / (598/λ)")
    ax.set_ylabel("Candidate cloud safety margin (ms)")
    ax.set_title("(a) Online candidate margin vs. step-shift clock (Dev, 5% budget)", fontweight="bold", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.0, frameon=True)

    # (b) OAT Parameter Sensitivity on Dev P1 (5% budget, +30% cloud slowdown)
    ax = axes[1]
    p1_oat = oat[oat.slice.eq("DEV_P1_5pct_plus30")].copy()
    p1_oat["label"] = p1_oat["param_name"] + "=" + p1_oat["param_value"].astype(str)
    y = np.arange(len(p1_oat))
    ax.barh(y, p1_oat["budget_satisfaction_rate_pct"], color="#3b6e8c", alpha=0.88)
    ax.axvline(99.1667, color="#c0392b", linestyle="--", linewidth=1.4, label="Default frozen (99.17%)")
    ax.set_yticks(y, p1_oat["label"], fontsize=7.6)
    ax.set_xlim(85, 101.5)
    ax.set_xlabel("Dev P1 budget satisfaction rate (%)")
    ax.set_title("(b) One-at-a-time hyperparameter sensitivity (Dev P1)", fontweight="bold", fontsize=10.5)
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.3, loc="lower left", frameon=True)

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    fig.tight_layout()
    _save_fig(fig, "Fig_S3_Dev_Step_Dynamics_and_Parameter_Sensitivity")


def main():
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 9.5})
    exp_b = pd.read_csv(STAT_DIR / "ExpB_三轨迹五档负载扫描汇总与经典利用率.csv")
    exp_c_con = pd.read_csv(STAT_DIR / "ExpC_三轨迹在线竞争基准对比与配对区间.csv")
    exp_c_par = pd.read_csv(STAT_DIR / "ExpC_扩展18策略预算可行Pareto前沿统计.csv")
    exp_d_oat = pd.read_csv(STAT_DIR / "ExpD_开发集OAT参数敏感性汇总与配对区间.csv")
    exp_d_traj = pd.read_csv(STAT_DIR / "ExpD_阶跃偏移风险状态适应轨迹汇总.csv")

    plot_five_load_curves(exp_b)
    plot_baselines_and_pareto(exp_c_con, exp_c_par)
    plot_dev_dynamics_and_oat(exp_d_traj, exp_d_oat)
    print(f"[DONE] Saved supplementary PNG (300 DPI) and SVG figures to {FIG_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

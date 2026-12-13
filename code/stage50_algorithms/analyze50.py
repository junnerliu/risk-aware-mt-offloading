"""Statistical analysis, paired seed-block Bootstrap CIs, and expanded Pareto computation (Stage 50).

Uses the exact SeedBootstrap estimator (seed=47081, 4000 replicates) from Stage 7B / Stage 49.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_实验代码" / "第六阶段"))
sys.path.insert(0, str(ROOT / "02_实验代码" / "第七阶段A"))
sys.path.insert(0, str(ROOT / "02_实验代码" / "第七阶段B"))

from analyze7 import dominates  # noqa: E402
from analyze7b import INDEX, METRICS, SCOPE, SeedBootstrap  # noqa: E402
from setup7b import POLICIES as ORIG_POLICIES  # noqa: E402

from protocol50 import PROTOCOL_PATH, RES_DIR, STAT_DIR, read_json, sha256, write_json  # noqa: E402
from run50 import SUPP_POLICIES  # noqa: E402

ALL_18_POLICIES = (*ORIG_POLICIES, *SUPP_POLICIES)


def load_combined_orig_grid() -> dict[str, pd.DataFrame]:
    """Combine archived 10-policy 14,400 replays with the 8 supplementary policies on the 144-condition grid."""
    archived_paths = {
        "Clean Primary": ROOT / "04_统计分析/第七阶段B_受控回放/Batch_1/最终逐场景条件种子策略指标.csv",
        "Clean Repro": ROOT / "04_统计分析/第七阶段B_受控回放/Batch_2/最终逐场景条件种子策略指标.csv",
        "Historical Contended": ROOT / "03_实验结果/第七阶段B/最终逐场景条件种子策略指标.csv",
    }
    supp_all = pd.read_csv(RES_DIR / "Final_三轨迹补充基准与回归逐回放指标.csv.gz")
    out = {}
    common_cols = [
        "scenario",
        "budget_pct",
        "shift",
        "seed",
        "policy",
        "n",
        "mean_comet",
        "timely_comet",
        "conditional_ontime_comet",
        "ontime_n",
        "mean_response_ms",
        "p95_response_ms",
        "late_rate",
        "budget_s",
        "actual_cloud_service_s",
        "budget_utilization",
        "budget_satisfied",
        "overrun_s",
        "cloud_share",
        "decision_overhead_mean_ms",
        "decision_overhead_p95_ms",
        "mean_risk_q",
    ]
    for tname, apath in archived_paths.items():
        arch = pd.read_csv(apath)[common_cols].copy()
        supp = supp_all[supp_all.trace.eq(tname) & supp_all.policy.isin(SUPP_POLICIES)][common_cols].copy()
        merged = pd.concat([arch, supp], ignore_index=True)
        assert len(merged) == 144 * 10 * 18, (tname, len(merged))
        assert not merged.duplicated(["scenario", "budget_pct", "shift", "seed", "policy"]).any()
        merged.insert(0, "trace", tname)
        out[tname] = merged
    return out


def compute_exp_a_disaggregation(grids: dict[str, pd.DataFrame], protocol: dict) -> pd.DataFrame:
    load_map = protocol["experiment_B_minimal_load_sweep"]["load_utilization_mapping"]
    trace_util_key = {
        "Clean Primary": "clean_primary_all_calls_mean_utilization",
        "Clean Repro": "clean_repro_all_calls_mean_utilization",
        "Historical Contended": "historical_contended_all_calls_mean_utilization",
    }
    rows = []
    for tname, df in grids.items():
        d = df.copy()
        d["load_tag"] = d["scenario"].str.split("_").str[0]
        d["load_index"] = d["load_tag"].map({"L045": 0.45, "L080": 0.80, "L110": 1.10})
        d["traffic"] = d["scenario"].str.split("_").str[1]

        # Groupings: (1) load x traffic, (2) load x budget x shift, (3) load overall
        group_specs = [
            ("by_load_and_traffic", ["load_index", "traffic"]),
            ("by_load_only", ["load_index"]),
            ("by_load_budget_shift", ["load_index", "budget_pct", "shift"]),
            ("by_load_traffic_budget_shift", ["load_index", "traffic", "budget_pct", "shift"]),
        ]
        for gtype, gcols in group_specs:
            for keys, part in d.groupby([*gcols, "policy"], sort=False):
                if not isinstance(keys, tuple):
                    keys = (keys,)
                meta = dict(zip([*gcols, "policy"], keys, strict=True))
                rho = meta["load_index"]
                u_info = load_map[f"{rho:.2f}"]
                rows.append({
                    "trace": tname,
                    "grouping": gtype,
                    "load_index": rho,
                    "lambda_per_s": u_info["lambda_per_s"],
                    "mean_service_offered_edge_load": u_info[trace_util_key[tname]],
                    "traffic": meta.get("traffic", "ALL"),
                    "budget_pct": meta.get("budget_pct", 0),
                    "shift": meta.get("shift", "ALL_SHIFTS"),
                    "policy": meta["policy"],
                    "replays": len(part),
                    "budget_satisfaction_rate_pct": float(part["budget_satisfied"].mean() * 100.0),
                    "budget_satisfied_replays": int(part["budget_satisfied"].sum()),
                    "cumulative_overrun_s": float(part["overrun_s"].sum()),
                    "mean_overrun_s": float(part["overrun_s"].mean()),
                    "mean_comet": float(part["mean_comet"].mean()),
                    "timely_comet": float(part["timely_comet"].mean()),
                    "late_rate_pct": float(part["late_rate"].mean() * 100.0),
                    "mean_response_ms": float(part["mean_response_ms"].mean()),
                    "mean_replay_p95_response_s": float(part["p95_response_ms"].mean() / 1000.0),
                    "actual_cloud_service_s": float(part["actual_cloud_service_s"].mean()),
                    "budget_utilization_pct": float(part["budget_utilization"].mean() * 100.0),
                    "cloud_share_pct": float(part["cloud_share"].mean() * 100.0),
                })
    return pd.DataFrame(rows)


def compute_exp_b_five_load_sweep(grids: dict[str, pd.DataFrame], protocol: dict) -> pd.DataFrame:
    extra = pd.read_csv(RES_DIR / "Final_三轨迹新增负载点18策略逐回放指标.csv.gz")
    common_cols = list(grids["Clean Primary"].columns)
    extra_clean = extra[common_cols].copy()
    load_map = protocol["experiment_B_minimal_load_sweep"]["load_utilization_mapping"]
    trace_util_key = {
        "Clean Primary": "clean_primary_all_calls_mean_utilization",
        "Clean Repro": "clean_repro_all_calls_mean_utilization",
        "Historical Contended": "historical_contended_all_calls_mean_utilization",
    }

    rows = []
    for tname, orig_df in grids.items():
        full5 = pd.concat([orig_df, extra_clean[extra_clean.trace.eq(tname)]], ignore_index=True)
        assert len(full5) == 20 * 3 * 4 * 10 * 18  # 20 scenarios (5 loads x 2 traffic x 2 net) = 43,200 replays per trace
        full5["load_tag"] = full5["scenario"].str.split("_").str[0]
        full5["load_index"] = full5["load_tag"].map({"L045": 0.45, "L060": 0.60, "L080": 0.80, "L095": 0.95, "L110": 1.10})
        full5["traffic"] = full5["scenario"].str.split("_").str[1]

        specs = [
            ("five_load_overall", ["load_index"]),
            ("five_load_by_traffic", ["load_index", "traffic"]),
            ("five_load_P1_5pct_plus30", ["load_index", "traffic"], (full5.budget_pct.eq(5) & full5["shift"].eq("plus30"))),
            ("five_load_P2_20pct_step", ["load_index", "traffic"], (full5.budget_pct.eq(20) & full5["shift"].eq("step"))),
            ("five_load_P1_pooled_traffic", ["load_index"], (full5.budget_pct.eq(5) & full5["shift"].eq("plus30"))),
            ("five_load_P2_pooled_traffic", ["load_index"], (full5.budget_pct.eq(20) & full5["shift"].eq("step"))),
        ]
        for item in specs:
            gname, gcols = item[0], item[1]
            sub = full5[item[2]] if len(item) == 3 else full5
            for keys, part in sub.groupby([*gcols, "policy"], sort=False):
                if not isinstance(keys, tuple):
                    keys = (keys,)
                meta = dict(zip([*gcols, "policy"], keys, strict=True))
                rho = meta["load_index"]
                u_info = load_map[f"{rho:.2f}"]
                rows.append({
                    "trace": tname,
                    "slice": gname,
                    "is_newly_added_load": rho in (0.60, 0.95),
                    "reference_nominal_load_index": rho,
                    "lambda_per_s": u_info["lambda_per_s"],
                    "mean_service_offered_edge_load": u_info[trace_util_key[tname]],
                    "traffic": meta.get("traffic", "ALL"),
                    "policy": meta["policy"],
                    "replays": len(part),
                    "budget_satisfaction_rate_pct": float(part["budget_satisfied"].mean() * 100.0),
                    "budget_satisfied_replays": int(part["budget_satisfied"].sum()),
                    "cumulative_overrun_s": float(part["overrun_s"].sum()),
                    "mean_comet": float(part["mean_comet"].mean()),
                    "timely_comet": float(part["timely_comet"].mean()),
                    "late_rate_pct": float(part["late_rate"].mean() * 100.0),
                    "mean_response_ms": float(part["mean_response_ms"].mean()),
                    "mean_replay_p95_response_s": float(part["p95_response_ms"].mean() / 1000.0),
                    "actual_cloud_service_s": float(part["actual_cloud_service_s"].mean()),
                    "cloud_share_pct": float(part["cloud_share"].mean() * 100.0),
                })
    return pd.DataFrame(rows)


def compute_exp_c_contrasts_and_pareto(grids: dict[str, pd.DataFrame], protocol: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    bstrap = SeedBootstrap(protocol["experiment_C_competitive_online_baselines"]["bootstrap"])
    contrast_slices = [
        ("P1_5pct_plus30", lambda d: d.budget_pct.eq(5) & d["shift"].eq("plus30")),
        ("P2_20pct_step", lambda d: d.budget_pct.eq(20) & d["shift"].eq("step")),
        ("P3_main_L080_burst_var_20_orig", lambda d: d.scenario.eq("L080_burst_variable") & d.budget_pct.eq(20) & d["shift"].eq("original")),
        ("B05_all_shifts", lambda d: d.budget_pct.eq(5)),
        ("B10_all_shifts", lambda d: d.budget_pct.eq(10)),
        ("B20_all_shifts", lambda d: d.budget_pct.eq(20)),
        ("ALL_144_CONDITIONS", lambda d: d.budget_pct.gt(0)),
    ]
    comparators = (
        "fixed80",
        "fixed85",
        "fixed90",
        "fixed95",
        "queue_cost",
        "rolling80",
        "rolling85",
        "rolling90",
        "rolling95",
        "feedback_only",
        "aci_router",
        "call_ratio",
        "call_ratio_ledger",
    )
    eval_metrics = (
        "budget_satisfied",
        "overrun_s",
        "timely_comet",
        "mean_comet",
        "late_rate",
        "p95_response_ms",
        "actual_cloud_service_s",
        "cloud_share",
    )

    c_rows = []
    p_rows = []
    p_detail_rows = []
    for tname, df in grids.items():
        # 1. Paired seed-block Bootstrap contrasts (adaptive minus comparator)
        for sname, mask_fn in contrast_slices:
            part = df[mask_fn(df)]
            ad = part[part.policy.eq("adaptive")].set_index(INDEX)
            assert not ad.index.duplicated().any(), f"Duplicate keys in adaptive for {tname} {sname}"
            assert ad.groupby(["scenario", "budget_pct", "shift"]).size().eq(10).all(), f"Incomplete 10 seeds in {tname} {sname}"
            ad = ad.sort_index()
            for comp in comparators:
                ref_raw = part[part.policy.eq(comp)].set_index(INDEX)
                assert not ref_raw.index.duplicated().any(), f"Duplicate keys in {comp} for {tname} {sname}"
                assert set(ref_raw.index) == set(ad.index), f"Key mismatch between adaptive and {comp} on {tname} {sname}"
                ref = ref_raw.reindex(ad.index)
                assert not ref[list(eval_metrics)].isna().any().any(), f"Unexpected NaNs in {comp} on {tname} {sname}"
                diff = ad[list(eval_metrics)].astype(float) - ref[list(eval_metrics)].astype(float)
                for m in eval_metrics:
                    pt, lo, hi, n_seeds, k_pairs = bstrap.interval(diff[m])
                    scale = 100.0 if m in ("budget_satisfied", "late_rate", "cloud_share") else (0.001 if m == "p95_response_ms" else 1.0)
                    out_metric = "p95_response_s" if m == "p95_response_ms" else m
                    unit = "%" if m in ("budget_satisfied", "late_rate", "cloud_share") else ("s" if m in ("overrun_s", "actual_cloud_service_s", "p95_response_ms") else "COMET")
                    c_rows.append({
                        "trace": tname,
                        "slice": sname,
                        "policy": "adaptive",
                        "comparator": comp,
                        "metric": out_metric,
                        "value_unit": unit,
                        "adaptive_mean": float(ad[m].astype(float).mean() * scale),
                        "comparator_mean": float(ref[m].astype(float).mean() * scale),
                        "delta": float(pt * scale),
                        "ci_lower": float(lo * scale),
                        "ci_upper": float(hi * scale),
                        "seed_units": int(n_seeds),
                        "paired_replays": int(k_pairs),
                        "adaptive_satisfied_replays": int(ad["budget_satisfied"].sum()),
                        "comparator_satisfied_replays": int(ref["budget_satisfied"].sum()),
                    })
                    if m == "overrun_s":
                        c_rows.append({
                            "trace": tname,
                            "slice": sname,
                            "policy": "adaptive",
                            "comparator": comp,
                            "metric": "cumulative_overrun_s",
                            "value_unit": "s",
                            "adaptive_mean": float(ad["overrun_s"].sum()),
                            "comparator_mean": float(ref["overrun_s"].sum()),
                            "delta": float(pt * k_pairs),
                            "ci_lower": float(lo * k_pairs),
                            "ci_upper": float(hi * k_pairs),
                            "seed_units": int(n_seeds),
                            "paired_replays": int(k_pairs),
                            "adaptive_satisfied_replays": int(ad["budget_satisfied"].sum()),
                            "comparator_satisfied_replays": int(ref["budget_satisfied"].sum()),
                        })

        # 2. Recompute 3-objective Budget-Feasible Pareto Frontier on both 10-policy (verification) and expanded 18-policy sets
        cond_agg = (
            df.groupby(["scenario", "budget_pct", "shift", "policy"], sort=False)
            .agg(
                mean_comet=("mean_comet", "mean"),
                actual_cloud_service_s=("actual_cloud_service_s", "mean"),
                late_rate=("late_rate", "mean"),
                budget_satisfaction_rate=("budget_satisfied", "mean"),
            )
            .reset_index()
        )
        for pool_label, pol_set in (("original_10_policies", ORIG_POLICIES), ("expanded_18_policies", ALL_18_POLICIES)):
            sub_c = cond_agg[cond_agg.policy.isin(pol_set)].copy()
            f_records = []
            for _, g in sub_c.groupby(["scenario", "budget_pct", "shift"], sort=False):
                obj = g[["mean_comet", "actual_cloud_service_s", "late_rate"]].to_numpy() * [-1.0, 1.0, 1.0]
                feas = g["budget_satisfaction_rate"].to_numpy() == 1.0
                recs = g.to_dict("records")
                for i, r in enumerate(recs):
                    dom_all = [j for j, cand in enumerate(obj) if j != i and dominates(cand, obj[i])]
                    dom_feas = [j for j in dom_all if feas[j]]
                    f_records.append({
                        "policy": r["policy"],
                        "feasible_10_of_10": bool(feas[i]),
                        "pareto_budget_feasible": bool(feas[i] and not dom_feas),
                        "pareto_unrestricted": bool(not dom_all),
                    })
                    if pool_label == "expanded_18_policies":
                        p_detail_rows.append({
                            "trace": tname,
                            "scenario": r["scenario"],
                            "budget_pct": int(r["budget_pct"]),
                            "shift": r["shift"],
                            "policy": r["policy"],
                            "mean_comet": float(r["mean_comet"]),
                            "actual_cloud_service_s": float(r["actual_cloud_service_s"]),
                            "late_rate": float(r["late_rate"]),
                            "budget_satisfaction_rate": float(r["budget_satisfaction_rate"]),
                            "feasible_10_of_10": bool(feas[i]),
                            "pareto_budget_feasible": bool(feas[i] and not dom_feas),
                            "pareto_unrestricted": bool(not dom_all),
                            "feasible_dominators": " ".join(recs[j]["policy"] for j in dom_feas),
                        })
            fdf = pd.DataFrame(f_records)
            cnt = (
                fdf.groupby("policy")
                .agg(
                    conditions=("feasible_10_of_10", "size"),
                    feasible_conditions=("feasible_10_of_10", "sum"),
                    pareto_feasible_conditions=("pareto_budget_feasible", "sum"),
                    pareto_unrestricted_conditions=("pareto_unrestricted", "sum"),
                )
                .reindex(pol_set)
                .reset_index()
            )
            if pool_label == "original_10_policies":
                expected_ad = {"Clean Primary": 117, "Clean Repro": 118, "Historical Contended": 105}[tname]
                actual_ad = int(cnt.loc[cnt.policy.eq("adaptive"), "pareto_feasible_conditions"].iat[0])
                assert actual_ad == expected_ad, f"Original Pareto verification failed on {tname}: {actual_ad} != {expected_ad}"
            for row in cnt.to_dict("records"):
                p_rows.append({"trace": tname, "policy_pool": pool_label, **row})

    return pd.DataFrame(c_rows), pd.DataFrame(p_rows), pd.DataFrame(p_detail_rows)


def compute_exp_d_sensitivity_and_reasons(protocol: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    bstrap = SeedBootstrap(protocol["experiment_C_competitive_online_baselines"]["bootstrap"])
    dev_base = pd.read_csv(RES_DIR / "Dev_补充基准逐回放指标.csv.gz")
    dev_oat = pd.read_csv(RES_DIR / "Dev_OAT参数敏感性逐回放指标.csv.gz")
    traj = pd.read_csv(RES_DIR / "Dev_阶跃响应逐任务轨迹.csv.gz")
    final_orig = pd.read_csv(RES_DIR / "Final_三轨迹补充基准与回归逐回放指标.csv.gz")

    # 1. OAT parameter sensitivity summary on 598-sentence Development set (Full 144 grid + P1 5% plus30)
    ad_ref_full = dev_base[dev_base.policy.eq("adaptive")].set_index(INDEX).sort_index()
    oat_rows = []
    for (pname, pval), g in dev_oat.groupby(["param_name", "param_value"], sort=False):
        cand_full = g.set_index(INDEX).reindex(ad_ref_full.index)
        for slice_label, mask in (
            ("ALL_144_DEV_CONDITIONS", pd.Series(True, index=ad_ref_full.index)),
            ("DEV_P1_5pct_plus30", (ad_ref_full.index.get_level_values("budget_pct") == 5) & (ad_ref_full.index.get_level_values("shift") == "plus30")),
            ("DEV_P2_20pct_step", (ad_ref_full.index.get_level_values("budget_pct") == 20) & (ad_ref_full.index.get_level_values("shift") == "step")),
        ):
            c_sub = cand_full[mask]
            r_sub = ad_ref_full[mask]
            d_sat, lo_sat, hi_sat, _, _ = bstrap.interval(c_sub["budget_satisfied"].astype(float) - r_sub["budget_satisfied"].astype(float))
            d_tc, lo_tc, hi_tc, _, _ = bstrap.interval(c_sub["timely_comet"].astype(float) - r_sub["timely_comet"].astype(float))
            oat_rows.append({
                "slice": slice_label,
                "param_name": pname,
                "param_value": pval,
                "replays": len(c_sub),
                "budget_satisfaction_rate_pct": float(c_sub["budget_satisfied"].mean() * 100.0),
                "budget_satisfied_replays": int(c_sub["budget_satisfied"].sum()),
                "cumulative_overrun_s": float(c_sub["overrun_s"].sum()),
                "timely_comet": float(c_sub["timely_comet"].mean()),
                "mean_comet": float(c_sub["mean_comet"].mean()),
                "late_rate_pct": float(c_sub["late_rate"].mean() * 100.0),
                "actual_cloud_service_s": float(c_sub["actual_cloud_service_s"].mean()),
                "delta_vs_default_budget_sat_pp": float(d_sat * 100.0),
                "ci_lower_budget_sat_pp": float(lo_sat * 100.0),
                "ci_upper_budget_sat_pp": float(hi_sat * 100.0),
                "delta_vs_default_timely_comet": float(d_tc),
                "ci_lower_timely_comet": float(lo_tc),
                "ci_upper_timely_comet": float(hi_tc),
            })

    # 2. Step-shift trajectory summary binned by actual simulation arrival time relative to cut1_s and cut2_s
    #    (horizon_s = 598 / lambda_per_s = 3 * cut1_s; normalized clock t_norm = arrival_s / horizon_s, cuts at 1/3 and 2/3)
    traj["horizon_s"] = 3.0 * traj["cut1_s"]
    traj["norm_time"] = traj["arrival_s"] / traj["horizon_s"]
    # Bin into 0.025-width normalized time bins (40 bins across [0, 1], plus >1 if any tail)
    traj["time_bin"] = np.floor(traj["norm_time"] / 0.025) * 0.025 + 0.0125
    traj_agg = (
        traj.groupby(["scenario", "budget_pct", "policy", "time_bin"], sort=False)
        .agg(
            n_decisions=("order", "size"),
            mean_arrival_s=("arrival_s", "mean"),
            cut1_s=("cut1_s", "first"),
            cut2_s=("cut2_s", "first"),
            mean_q=("q", "mean"),
            mean_candidate_cloud_margin_ms=("cloud_margin_s", lambda x: float(np.mean(x) * 1000.0)),
            mean_ewma_cloud=("ewma_cloud", "mean"),
            mean_p_budget=("p_budget", "mean"),
            mean_p_queue=("p_queue", "mean"),
            mean_committed_ratio=("committed_ratio_before", "mean"),
            cloud_route_rate=("tier", lambda s: float((s == "cloud").mean())),
            late_rate=("late", "mean"),
        )
        .reset_index()
    )

    # 3. Cloud rejection reason decomposition across budgets on Dev & Final traces
    reason_rows = []
    for cohort_name, src in [("Development (598)", dev_base.assign(trace="Development")), *[
        (f"Final - {t}", final_orig[final_orig.trace.eq(t)]) for t in ("Clean Primary", "Clean Repro", "Historical Contended")
    ]]:
        for (bpct, pol), g in src[src.policy.isin(["adaptive", "rolling90", "aci_router", "call_ratio", "fixed85", "fixed95"])].groupby(
            ["budget_pct", "policy"], sort=False
        ):
            tot = float(g["n"].sum())
            reason_rows.append({
                "cohort": cohort_name,
                "budget_pct": int(bpct),
                "policy": pol,
                "total_decisions": int(tot),
                "cloud_admitted_pct": float(g["reason_cloud_admitted"].sum() / tot * 100.0),
                "rejected_budget_pct": float(g["reason_budget"].sum() / tot * 100.0),
                "rejected_deadline_pct": float(g["reason_deadline"].sum() / tot * 100.0),
                "rejected_quality_per_s_pct": float(g["reason_quality_per_s"].sum() / tot * 100.0),
                "rejected_call_quota_pct": float(g["reason_call_quota"].sum() / tot * 100.0),
                "rejected_quality_threshold_pct": float(g["reason_quality_threshold"].sum() / tot * 100.0),
                "mean_budget_utilization_pct": float(g["budget_utilization"].mean() * 100.0),
            })

    return pd.DataFrame(oat_rows), traj_agg, pd.DataFrame(reason_rows)


def main():
    STAT_DIR.mkdir(parents=True, exist_ok=True)
    protocol = read_json(PROTOCOL_PATH)
    grids = load_combined_orig_grid()

    exp_a = compute_exp_a_disaggregation(grids, protocol)
    exp_a.to_csv(STAT_DIR / "ExpA_三轨迹原网格负载与流量分层汇总.csv", index=False)

    exp_b = compute_exp_b_five_load_sweep(grids, protocol)
    exp_b.to_csv(STAT_DIR / "ExpB_三轨迹五档负载扫描汇总与经典利用率.csv", index=False)

    exp_c_contrasts, exp_c_pareto, exp_c_pareto_detail = compute_exp_c_contrasts_and_pareto(grids, protocol)
    exp_c_contrasts.to_csv(STAT_DIR / "ExpC_三轨迹在线竞争基准对比与配对区间.csv", index=False)
    exp_c_pareto.to_csv(STAT_DIR / "ExpC_扩展18策略预算可行Pareto前沿统计.csv", index=False)
    exp_c_pareto_detail.to_csv(STAT_DIR / "ExpC_扩展18策略逐工况Pareto支配明细.csv", index=False)

    exp_d_oat, exp_d_traj, exp_d_reasons = compute_exp_d_sensitivity_and_reasons(protocol)
    exp_d_oat.to_csv(STAT_DIR / "ExpD_开发集OAT参数敏感性汇总与配对区间.csv", index=False)
    exp_d_traj.to_csv(STAT_DIR / "ExpD_阶跃偏移风险状态适应轨迹汇总.csv", index=False)
    exp_d_reasons.to_csv(STAT_DIR / "ExpD_各预算云端拒收原因分解.csv", index=False)

    print(
        f"[DONE] Saved statistical tables to {STAT_DIR.relative_to(ROOT)}: "
        f"ExpA={len(exp_a)}, ExpB={len(exp_b)}, ExpC_contrasts={len(exp_c_contrasts)}, "
        f"ExpC_pareto={len(exp_c_pareto)}, ExpD_oat={len(exp_d_oat)}, ExpD_traj={len(exp_d_traj)}, ExpD_reasons={len(exp_d_reasons)}"
    )


if __name__ == "__main__":
    main()

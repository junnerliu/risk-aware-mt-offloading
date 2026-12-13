"""Execute Stage 50 supplementary simulations (Dev tuning/sensitivity + Final 3-trace baselines & load sweep).

Strict data-isolation enforcement:
1. Hyperparameters gamma_aci and eta_call are selected strictly on the 598-sentence Development set
   before any 414-sentence Final trace data is loaded.
2. OAT parameter sensitivity and step-shift internal trajectories run strictly on the 598-sentence Development set.
3. All historical frozen inputs and outputs remain untouched; outputs write exclusively to 03_实验结果/Algorithms补充实验/.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_实验代码" / "第六阶段"))
sys.path.insert(0, str(ROOT / "02_实验代码" / "第七阶段A"))
sys.path.insert(0, str(ROOT / "02_实验代码" / "第七阶段B"))

from inputs6 import TIERS, common, validation_inputs  # noqa: E402
from replay7 import adjust_features  # noqa: E402
from setup7b import FREEZE, HY, OPUS, POLICIES as ORIG_FINAL_POLICIES  # noqa: E402
from sim6 import trace  # noqa: E402

from baselines50 import run_replay  # noqa: E402
from protocol50 import PROTOCOL_PATH, RES_DIR, read_json, sha256, verify_upstream, write_json  # noqa: E402

SUPP_POLICIES = (
    "rolling80",
    "rolling85",
    "rolling90",
    "rolling95",
    "feedback_only",
    "aci_router",
    "call_ratio",
    "call_ratio_ledger",
)

_DEV_CTX = None
_FINAL_CTX = None


def _init_dev_worker():
    global _DEV_CTX
    protocol = read_json(PROTOCOL_PATH)
    design7a = read_json(ROOT / "03_实验结果/第七阶段A/冻结压力测试设计.json")
    df, actual, cfg = validation_inputs()
    c_prior = common(ROOT / "03_实验结果/第六阶段/dev折外动态风险校准.csv")
    prior = {t: c_prior[t + "_residual_s"].to_numpy() for t in TIERS}
    cpu_map = protocol["reconciled_frozen_parameters"]["simulated_policy_cpu_seconds"]
    thetas = protocol["experiment_C_competitive_online_baselines"]["dev_only_hyperparameter_selection"][
        "call_ratio_initial_thresholds_dev_oof"
    ]
    _DEV_CTX = (protocol, design7a, df, actual, cfg, prior, cpu_map, thetas)


def _run_dev_tuning_scene(scene_name: str) -> list[dict]:
    protocol, design7a, df, actual, cfg, prior, cpu_map, thetas = _DEV_CTX
    scene = next(s for s in cfg["scenarios"] if s["name"] == scene_name)
    cuts = [f * cfg["tasks_per_replay"] / scene["lambda_per_s"] for f in design7a["nonstationary"]["change_fractions"]]
    sel_cfg = protocol["experiment_C_competitive_online_baselines"]["dev_only_hyperparameter_selection"]
    rows = []
    for seed in design7a["seeds"]:
        arr = trace(df, actual, scene, cfg, seed)
        prof = adjust_features(df, arr)
        for bpct, shift in product(design7a["budgets_pct"], design7a["shifts"]):
            b_s = design7a["budget_s"][str(bpct)]
            sh_prof = design7a["shifts"][shift]
            for g_aci in sel_cfg["aci_gamma_candidates"]:
                res, _ = run_replay(
                    arr, prof, scene, cfg, prior, "aci_router", cpu_map["aci_router"], b_s, bpct, sh_prof, cuts, gamma_aci=g_aci
                )
                rows.append(dict(family="aci_router", param_value=g_aci, scenario=scene_name, budget_pct=bpct, shift=shift, seed=seed, **res))
            for eta in sel_cfg["call_ratio_eta_candidates"]:
                res, _ = run_replay(
                    arr,
                    prof,
                    scene,
                    cfg,
                    prior,
                    "call_ratio",
                    cpu_map["call_ratio"],
                    b_s,
                    bpct,
                    sh_prof,
                    cuts,
                    eta_call=eta,
                    call_theta_init=thetas[str(bpct)],
                )
                rows.append(dict(family="call_ratio", param_value=eta, scenario=scene_name, budget_pct=bpct, shift=shift, seed=seed, **res))
    return rows


def _run_dev_baselines_and_oat_scene(args) -> tuple[list[dict], list[dict]]:
    scene_name, gamma_star, eta_star = args
    protocol, design7a, df, actual, cfg, prior, cpu_map, thetas = _DEV_CTX
    scene = next(s for s in cfg["scenarios"] if s["name"] == scene_name)
    cuts = [f * cfg["tasks_per_replay"] / scene["lambda_per_s"] for f in design7a["nonstationary"]["change_fractions"]]
    oat_grid = protocol["experiment_D_development_sensitivity_and_dynamics"]["oat_parameter_grid"]

    # Build OAT configs (skipping duplicate evaluations carefully or labeling all points cleanly)
    oat_specs = []
    for pname, values in oat_grid.items():
        for val in values:
            cfg_mod = deepcopy(cfg)
            if pname == "window":
                cfg_mod["risk"]["window"] = int(val)
            elif pname == "shrink":
                cfg_mod["risk"]["shrink"] = int(val)
            elif pname == "ewma_historical_lambda":
                cfg_mod["risk"]["ewma"] = round(1.0 - float(val), 10)
            elif pname == "pressure_range":
                cfg_mod["risk"]["pressure_range"] = float(val)
            elif pname == "base_and_min_q":
                cfg_mod["risk"]["base_q"] = float(val)
                cfg_mod["risk"]["min_q"] = float(val)
            elif pname == "budget_floor":
                cfg_mod["risk"]["budget_floor"] = float(val)
            else:
                raise ValueError(pname)
            oat_specs.append((pname, val, cfg_mod))

    base_rows = []
    oat_rows = []
    eval_pols = ("adaptive", "fixed85", "fixed90", "fixed95", "queue_cost", *SUPP_POLICIES)
    for seed in design7a["seeds"]:
        arr = trace(df, actual, scene, cfg, seed)
        prof = adjust_features(df, arr)
        for bpct, shift in product(design7a["budgets_pct"], design7a["shifts"]):
            b_s = design7a["budget_s"][str(bpct)]
            sh_prof = design7a["shifts"][shift]
            theta0 = thetas[str(bpct)]
            for pol in eval_pols:
                res, _ = run_replay(
                    arr,
                    prof,
                    scene,
                    cfg,
                    prior,
                    pol,
                    cpu_map[pol],
                    b_s,
                    bpct,
                    sh_prof,
                    cuts,
                    gamma_aci=gamma_star,
                    eta_call=eta_star,
                    call_theta_init=theta0,
                )
                base_rows.append(dict(scenario=scene_name, budget_pct=bpct, shift=shift, seed=seed, policy=pol, **res))
            for pname, val, cfg_mod in oat_specs:
                res, _ = run_replay(
                    arr, prof, scene, cfg_mod, prior, "adaptive", cpu_map["adaptive"], b_s, bpct, sh_prof, cuts
                )
                oat_rows.append(
                    dict(param_name=pname, param_value=val, scenario=scene_name, budget_pct=bpct, shift=shift, seed=seed, **res)
                )
    return base_rows, oat_rows


def collect_dev_step_trajectories(gamma_star: float, eta_star: float) -> pd.DataFrame:
    _init_dev_worker()
    protocol, design7a, df, actual, cfg, prior, cpu_map, thetas = _DEV_CTX
    traj_policies = ("adaptive", "rolling90", "rolling95", "feedback_only", "aci_router", "fixed95")
    traj_scenes = ("L080_burst_variable", "L080_poisson_near")
    records = []
    for sname in traj_scenes:
        scene = next(s for s in cfg["scenarios"] if s["name"] == sname)
        cuts = [f * cfg["tasks_per_replay"] / scene["lambda_per_s"] for f in design7a["nonstationary"]["change_fractions"]]
        for bpct in (5, 20):
            b_s = design7a["budget_s"][str(bpct)]
            for seed in design7a["seeds"]:
                arr = trace(df, actual, scene, cfg, seed)
                prof = adjust_features(df, arr)
                for pol in traj_policies:
                    _, t_rows = run_replay(
                        arr,
                        prof,
                        scene,
                        cfg,
                        prior,
                        pol,
                        cpu_map[pol],
                        b_s,
                        bpct,
                        design7a["shifts"]["step"],
                        cuts,
                        gamma_aci=gamma_star,
                        eta_call=eta_star,
                        call_theta_init=thetas[str(bpct)],
                        record_trajectory=True,
                    )
                    for r in t_rows:
                        records.append(dict(scenario=sname, budget_pct=bpct, seed=seed, policy=pol, cut1_s=cuts[0], cut2_s=cuts[1], **r))
    return pd.DataFrame(records)


def _load_final_traces():
    freeze = read_json(FREEZE)
    design = freeze["final"]
    cfg = read_json(ROOT / "03_实验结果/第六阶段/预定仿真配置.json")
    forecasts = pd.read_csv(ROOT / "03_实验结果/第七阶段B/冻结模型事前预测.csv", dtype={"id": str}).set_index("id").sort_index()
    scored = pd.read_csv(ROOT / "04_统计分析/第七阶段B/逐重复真实评价.csv", dtype={"id": str})
    hist_outcomes = {}
    for tier, model in (("edge", OPUS), ("cloud", HY)):
        sub = scored[scored.model.eq(model)]
        for metric in ("end_to_end_ns", "comet"):
            arr = sub.pivot(index="id", columns="repeat", values=metric).reindex(forecasts.index)[[1, 2, 3]].to_numpy()
            hist_outcomes[tier, metric] = arr

    traces_outcomes = {"Historical Contended": hist_outcomes}
    for batch, label in ((1, "Clean Primary"), (2, "Clean Repro")):
        raw = pd.read_csv(ROOT / f"03_实验结果/OPUS-MT全量受控计时/批次{batch}/原始同步推理记录.csv", dtype={"id": str}, keep_default_na=False)
        raw = raw.loc[raw.cohort.eq("Final")].copy()
        edge_arr = raw.pivot(index="id", columns="repeat", values="end_to_end_ns").reindex(forecasts.index)[[1, 2, 3]].to_numpy()
        assert edge_arr.shape == (414, 3) and np.isfinite(edge_arr).all()
        out_copy = hist_outcomes.copy()
        out_copy["edge", "end_to_end_ns"] = edge_arr
        traces_outcomes[label] = out_copy

    c_prior = pd.read_csv(ROOT / "03_实验结果/第六阶段/dev折外动态风险校准.csv")
    prior = {t: c_prior[t + "_residual_s"].to_numpy() for t in TIERS}
    return freeze, design, cfg, forecasts, traces_outcomes, prior


def _init_final_worker(gamma_star: float, eta_star: float):
    global _FINAL_CTX
    protocol = read_json(PROTOCOL_PATH)
    freeze, design, cfg, forecasts, traces_outcomes, prior = _load_final_traces()
    cpu_map = protocol["reconciled_frozen_parameters"]["simulated_policy_cpu_seconds"]
    thetas = protocol["experiment_C_competitive_online_baselines"]["dev_only_hyperparameter_selection"][
        "call_ratio_initial_thresholds_dev_oof"
    ]
    _FINAL_CTX = (protocol, freeze, design, cfg, forecasts, traces_outcomes, prior, cpu_map, thetas, gamma_star, eta_star)


def _run_final_orig_scene(args) -> list[dict]:
    trace_name, scene = args
    protocol, freeze, design, cfg, forecasts, traces_outcomes, prior, cpu_map, thetas, gamma_star, eta_star = _FINAL_CTX
    actual = traces_outcomes[trace_name]
    cuts = [part * cfg["tasks_per_replay"] / scene["lambda_per_s"] for part in design["nonstationary"]["change_fractions"]]
    # Run adaptive, no_deadline (for Prop 1 100% 3-trace verification), fixed85/90/95/queue_cost (for reason audit), + 8 new policies
    pols = ("adaptive", "no_deadline", "fixed80", "fixed85", "fixed90", "fixed95", "queue_cost", *SUPP_POLICIES)
    rows = []
    for seed in design["seeds"]:
        task = trace(forecasts, actual, scene, cfg, seed)
        feats = adjust_features(forecasts, task)
        for bpct, shift in product(design["budget_pct"], design["shifts"]):
            b_s = design["budget_s"][str(bpct)]
            sh_prof = design["shifts"][shift]
            theta0 = thetas[str(bpct)]
            for pol in pols:
                cpu = cpu_map.get(pol, cpu_map["adaptive"])
                res, _ = run_replay(
                    task,
                    feats,
                    scene,
                    cfg,
                    prior,
                    pol,
                    cpu,
                    b_s,
                    bpct,
                    sh_prof,
                    cuts,
                    gamma_aci=gamma_star,
                    eta_call=eta_star,
                    call_theta_init=theta0,
                )
                rows.append(dict(trace=trace_name, scenario=scene["name"], budget_pct=bpct, shift=shift, seed=seed, policy=pol, **res))
    return rows


def _run_final_extra_load_scene(args) -> list[dict]:
    trace_name, scene = args
    protocol, freeze, design, cfg, forecasts, traces_outcomes, prior, cpu_map, thetas, gamma_star, eta_star = _FINAL_CTX
    actual = traces_outcomes[trace_name]
    cuts = [part * cfg["tasks_per_replay"] / scene["lambda_per_s"] for part in design["nonstationary"]["change_fractions"]]
    all_18_pols = (*ORIG_FINAL_POLICIES, *SUPP_POLICIES)
    rows = []
    for seed in design["seeds"]:
        task = trace(forecasts, actual, scene, cfg, seed)
        feats = adjust_features(forecasts, task)
        for bpct, shift in product(design["budget_pct"], design["shifts"]):
            b_s = design["budget_s"][str(bpct)]
            sh_prof = design["shifts"][shift]
            theta0 = thetas[str(bpct)]
            for pol in all_18_pols:
                res, _ = run_replay(
                    task,
                    feats,
                    scene,
                    cfg,
                    prior,
                    pol,
                    cpu_map[pol],
                    b_s,
                    bpct,
                    sh_prof,
                    cuts,
                    gamma_aci=gamma_star,
                    eta_call=eta_star,
                    call_theta_init=theta0,
                )
                rows.append(dict(trace=trace_name, scenario=scene["name"], budget_pct=bpct, shift=shift, seed=seed, policy=pol, **res))
    return rows


def select_dev_hyperparameters(tuning_df: pd.DataFrame) -> dict:
    # 1. ACI step size selection rule (locked in protocol50.py)
    aci = tuning_df[tuning_df.family.eq("aci_router")]
    aci_agg = (
        aci.groupby("param_value")
        .agg(
            replays=("n", "size"),
            budget_satisfaction_rate=("budget_satisfied", "mean"),
            budget_satisfied_replays=("budget_satisfied", "sum"),
            cumulative_overrun_s=("overrun_s", "sum"),
            timely_comet=("timely_comet", "mean"),
            mean_comet=("mean_comet", "mean"),
            late_rate=("late_rate", "mean"),
            actual_cloud_service_s=("actual_cloud_service_s", "mean"),
        )
        .reset_index()
    )
    max_sat = aci_agg["budget_satisfaction_rate"].max()
    eligible_aci = aci_agg[aci_agg["budget_satisfaction_rate"] >= max_sat - 0.005 + 1e-12].sort_values(
        by=["timely_comet", "cumulative_overrun_s"], ascending=[False, True]
    )
    gamma_star = float(eligible_aci.iloc[0]["param_value"])

    # 2. Call-ratio online step size selection rule (locked in protocol50.py)
    cr = tuning_df[tuning_df.family.eq("call_ratio")]
    cr_agg = (
        cr.groupby("param_value")
        .agg(
            replays=("n", "size"),
            budget_satisfaction_rate=("budget_satisfied", "mean"),
            budget_satisfied_replays=("budget_satisfied", "sum"),
            cumulative_overrun_s=("overrun_s", "sum"),
            timely_comet=("timely_comet", "mean"),
            mean_comet=("mean_comet", "mean"),
            late_rate=("late_rate", "mean"),
            cloud_share=("cloud_share", "mean"),
            actual_cloud_service_s=("actual_cloud_service_s", "mean"),
        )
        .reset_index()
    )
    best_cr = cr_agg.sort_values(by=["timely_comet", "mean_comet"], ascending=[False, False]).iloc[0]
    eta_star = float(best_cr["param_value"])

    return {
        "selected_gamma_aci": gamma_star,
        "selected_eta_call": eta_star,
        "aci_candidates_dev_summary": aci_agg.to_dict(orient="records"),
        "call_ratio_candidates_dev_summary": cr_agg.to_dict(orient="records"),
    }


def verify_prop1_and_historical_identity(final_orig_df: pd.DataFrame) -> dict:
    archived_paths = {
        "Clean Primary": ROOT / "04_统计分析/第七阶段B_受控回放/Batch_1/最终逐场景条件种子策略指标.csv",
        "Clean Repro": ROOT / "04_统计分析/第七阶段B_受控回放/Batch_2/最终逐场景条件种子策略指标.csv",
        "Historical Contended": ROOT / "03_实验结果/第七阶段B/最终逐场景条件种子策略指标.csv",
    }
    keys = ["scenario", "budget_pct", "shift", "seed"]
    check_cols = [
        "mean_comet",
        "timely_comet",
        "mean_response_ms",
        "p95_response_ms",
        "late_rate",
        "actual_cloud_service_s",
        "overrun_s",
        "cloud_share",
        "decision_overhead_mean_ms",
    ]
    report = {}
    for tname, apath in archived_paths.items():
        arch = pd.read_csv(apath)
        sub = final_orig_df[final_orig_df.trace.eq(tname)]
        # Verify exact reproduction of archived policies
        for pol in ("adaptive", "fixed80", "fixed85", "fixed90", "fixed95", "queue_cost"):
            a_p = arch[arch.policy.eq(pol)].set_index(keys).sort_index()
            s_p = sub[sub.policy.eq(pol)].set_index(keys).sort_index()
            assert a_p.index.equals(s_p.index) and len(a_p) == 1440
            diff = float(np.max(np.abs(a_p[check_cols].to_numpy() - s_p[check_cols].to_numpy())))
            assert diff < 1e-11, f"{tname} {pol} diff {diff}"
            assert a_p.budget_satisfied.equals(s_p.budget_satisfied)

        # Verify Proposition 1 (Hard-Deadline Screening Invariance) across all 1,440 replays = 596,160 decisions per trace!
        ad = sub[sub.policy.eq("adaptive")].set_index(keys).sort_index()
        nd = sub[sub.policy.eq("no_deadline")].set_index(keys).sort_index()
        prop1_diff = float(np.max(np.abs(ad[check_cols].to_numpy() - nd[check_cols].to_numpy())))
        assert prop1_diff == 0.0, f"Prop 1 non-zero diff on {tname}: {prop1_diff}"
        assert ad.budget_satisfied.equals(nd.budget_satisfied)
        assert ad.cloud_calls.equals(nd.cloud_calls)

        # Verify Proposition 2 on all ledger-guarded policies
        ledger_sub = sub[~sub.policy.isin(["all_cloud", "call_ratio", "all_edge"])]
        prop2_margin = float(np.min(ledger_sub["prop2_upper_bound_s"] - ledger_sub["overrun_s"]))
        assert prop2_margin >= -1e-10
        report[tname] = {
            "replays_checked_per_policy": 1440,
            "decisions_checked_prop1": int(ad["n"].sum()),
            "prop1_adaptive_vs_no_deadline_max_diff": prop1_diff,
            "prop2_min_slack_ub_minus_overrun_s": prop2_margin,
            "archived_reproduction_verified": True,
        }
    return report


def main(workers: int = 8):
    t0 = perf_counter()
    verify_upstream()
    protocol = read_json(PROTOCOL_PATH)
    design7a = read_json(ROOT / "03_实验结果/第七阶段A/冻结压力测试设计.json")
    cfg6 = read_json(ROOT / "03_实验结果/第六阶段/预定仿真配置.json")

    print("[1/4] Running Development-set hyperparameter selection for ACI-based Router and Call-Ratio Router...", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_dev_worker) as pool:
        tuning_chunks = list(pool.map(_run_dev_tuning_scene, design7a["scenes"]))
    tuning_df = pd.DataFrame([r for chunk in tuning_chunks for r in chunk])
    tuning_df.to_csv(RES_DIR / "Dev_ACI与CallRatio选参逐回放.csv.gz", index=False, compression="gzip")
    selection = select_dev_hyperparameters(tuning_df)
    gamma_star = selection["selected_gamma_aci"]
    eta_star = selection["selected_eta_call"]
    write_json(RES_DIR / "Dev_选定基准超参数审计.json", selection)
    print(f"      Locked on Dev (598 sentences): gamma_aci* = {gamma_star}, eta_call* = {eta_star}", flush=True)

    print("[2/4] Running Development-set supplementary baselines, OAT parameter sensitivity, and step trajectories...", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_dev_worker) as pool:
        dev_args = [(sname, gamma_star, eta_star) for sname in design7a["scenes"]]
        dev_pairs = list(pool.map(_run_dev_baselines_and_oat_scene, dev_args))
    dev_base_df = pd.DataFrame([r for b, _ in dev_pairs for r in b])
    dev_oat_df = pd.DataFrame([r for _, o in dev_pairs for r in o])
    dev_base_df.to_csv(RES_DIR / "Dev_补充基准逐回放指标.csv.gz", index=False, compression="gzip")
    dev_oat_df.to_csv(RES_DIR / "Dev_OAT参数敏感性逐回放指标.csv.gz", index=False, compression="gzip")

    traj_df = collect_dev_step_trajectories(gamma_star, eta_star)
    traj_df.to_csv(RES_DIR / "Dev_阶跃响应逐任务轨迹.csv.gz", index=False, compression="gzip")
    print(f"      Completed Dev baselines ({len(dev_base_df)} replays), OAT ({len(dev_oat_df)} replays), trajectories ({len(traj_df)} tasks).", flush=True)

    print("[3/4] Running Final Held-Out 3-trace supplementary baselines & Prop 1/2 full regression...", flush=True)
    trace_names = ("Clean Primary", "Clean Repro", "Historical Contended")
    orig_tasks = [(tname, scene) for tname in trace_names for scene in cfg6["scenarios"]]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_final_worker, initargs=(gamma_star, eta_star)) as pool:
        final_orig_chunks = list(pool.map(_run_final_orig_scene, orig_tasks))
    final_orig_df = pd.DataFrame([r for chunk in final_orig_chunks for r in chunk])
    prop_report = verify_prop1_and_historical_identity(final_orig_df)
    final_orig_df.to_csv(RES_DIR / "Final_三轨迹补充基准与回归逐回放指标.csv.gz", index=False, compression="gzip")
    print(f"      Verified Prop 1 & Prop 2 across all 3 traces ({len(final_orig_df)} replays).", flush=True)

    print("[4/4] Running Final Held-Out 3-trace intermediate load sweep (rho in {0.60, 0.95}, all 18 policies)...", flush=True)
    extra_scenarios = protocol["experiment_B_minimal_load_sweep"]["added_scenarios"]
    extra_tasks = [(tname, scene) for tname in trace_names for scene in extra_scenarios]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_final_worker, initargs=(gamma_star, eta_star)) as pool:
        final_extra_chunks = list(pool.map(_run_final_extra_load_scene, extra_tasks))
    final_extra_df = pd.DataFrame([r for chunk in final_extra_chunks for r in chunk])
    assert len(final_extra_df) == 3 * 8 * 3 * 4 * 10 * 18  # 51,840 replays
    final_extra_df.to_csv(RES_DIR / "Final_三轨迹新增负载点18策略逐回放指标.csv.gz", index=False, compression="gzip")

    elapsed_s = perf_counter() - t0
    run_audit = {
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "elapsed_seconds": elapsed_s,
        "selected_gamma_aci": gamma_star,
        "selected_eta_call": eta_star,
        "dev_tuning_replays": len(tuning_df),
        "dev_baseline_replays": len(dev_base_df),
        "dev_oat_sensitivity_replays": len(dev_oat_df),
        "dev_step_trajectory_rows": len(traj_df),
        "final_orig_grid_replays": len(final_orig_df),
        "final_extra_loads_replays": len(final_extra_df),
        "prop1_and_prop2_full_trace_verification": prop_report,
    }
    write_json(RES_DIR / "补充仿真运行审计.json", run_audit)
    print(f"[DONE] All Stage 50 supplementary simulations completed and verified in {elapsed_s:.1f}s.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    main(parser.parse_args().workers)

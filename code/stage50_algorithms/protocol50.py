"""Lock the pre-specified supplementary protocol for the MDPI Algorithms revision (Stage 50).

All upstream frozen files (Stages 5, 6, 7A, 7B, 48, 49) are verified read-only via SHA-256
before writing the supplementary protocol to 03_实验结果/Algorithms补充实验/.
"""
from datetime import datetime
import hashlib
from importlib.metadata import version
import itertools
import json
from pathlib import Path
import platform
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STAGE_NAME = "Algorithms补充实验"
CODE_DIR = ROOT / "02_实验代码" / STAGE_NAME
RES_DIR = ROOT / "03_实验结果" / STAGE_NAME
STAT_DIR = ROOT / "04_统计分析" / STAGE_NAME
FIG_DIR = ROOT / "05_图表" / STAGE_NAME
PROTOCOL_PATH = RES_DIR / "补充实验冻结协议.json"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def now_iso() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def verify_upstream() -> dict:
    manifests = {
        "stage5_freeze": ROOT / "03_实验结果/第五阶段/冻结SHA256.json",
        "stage6_main": ROOT / "03_实验结果/第六阶段/第六阶段SHA256清单.json",
        "stage7a_stress": ROOT / "03_实验结果/第七阶段A/第七阶段A_SHA256.json",
        "stage7b_prefreeze": ROOT / "03_实验结果/第七阶段B/事前冻结SHA256.json",
        "stage7b_final": ROOT / "03_实验结果/第七阶段B/最终实验交付SHA256.json",
        "stage48_controlled": ROOT / "03_实验结果/OPUS-MT全量受控计时/SHA256校验记录.json",
        "stage49_controlled_replay": ROOT / "04_统计分析/第七阶段B_受控回放/SHA256_Manifest.json",
    }
    verified_counts = {}
    manifest_hashes = {}
    for key, mpath in manifests.items():
        raw = read_json(mpath)
        manifest_hashes[str(mpath.relative_to(ROOT))] = sha256(mpath)
        if key == "stage48_controlled":
            mapping = raw["stage48_artifacts"]
        elif key == "stage49_controlled_replay":
            mapping = {**raw["outputs_sha256"], **raw["sources_sha256"]}
        else:
            mapping = raw
        for rel, expected in mapping.items():
            target = ROOT / rel
            actual = sha256(target)
            if actual != expected:
                raise ValueError(f"Upstream SHA-256 mismatch in {key} -> {rel}: {actual} != {expected}")
        verified_counts[key] = len(mapping)
    return {"manifest_sha256": manifest_hashes, "verified_entry_counts": verified_counts}


def build_load_sweep_scenarios(cfg6: dict, extra_loads=(0.60, 0.95)) -> list[dict]:
    edge_med = float(cfg6["profiles"]["edge"]["median"])
    scenarios = []
    for load, traffic, network in itertools.product(extra_loads, ("poisson", "burst"), ("near", "variable")):
        scenarios.append({
            "name": f"L{round(load * 100):03d}_{traffic}_{network}",
            "load_index": load,
            "lambda_per_s": load / edge_med,
            "traffic": traffic,
            "network": network,
            "rtt_low_s": edge_med * (0.18 if network == "near" else 0.45),
            "rtt_high_s": edge_med * (0.32 if network == "near" else 1.55),
            "rtt_jitter_s": edge_med * (0.055 if network == "near" else 0.24),
        })
    return scenarios


def compute_trace_edge_means() -> dict:
    # 1. Dev train (917 sentences)
    cfg6 = read_json(ROOT / "03_实验结果/第六阶段/预定仿真配置.json")
    # 2. Dev evaluation (598 sentences)
    split5 = pd.read_csv(ROOT / "03_实验结果/第五阶段/devtest划分清单.csv", dtype={"id": str})
    val_ids = set(split5.loc[split5.split.eq("validation"), "id"])
    raw5 = pd.read_csv(ROOT / "04_统计分析/第五阶段/逐重复真实评价.csv", dtype={"id": str})
    opus5 = raw5[raw5.direction.eq("en-zh") & raw5.model.str.startswith("Helsinki") & raw5.id.isin(val_ids)]
    opus5_sent_med = opus5.groupby("id")["end_to_end_ns"].median() / 1e9
    # 3. Final held-out (414 sentences) across three traces
    b1 = pd.read_csv(ROOT / "04_统计分析/第七阶段B_受控回放/Batch_1/Aligned_414x3_Service_and_COMET.csv", dtype={"id": str})
    b2 = pd.read_csv(ROOT / "04_统计分析/第七阶段B_受控回放/Batch_2/Aligned_414x3_Service_and_COMET.csv", dtype={"id": str})
    c1_med = b1.groupby("id")["controlled_opus_end_to_end_ns"].median() / 1e9
    c2_med = b2.groupby("id")["controlled_opus_end_to_end_ns"].median() / 1e9
    hist_med = b1.groupby("id")["historical_opus_end_to_end_ns"].median() / 1e9
    return {
        "dev_train_917": {
            "mean_s": float(cfg6["profiles"]["edge"]["mean"]),
            "median_s": float(cfg6["profiles"]["edge"]["median"]),
            "p90_s": float(cfg6["profiles"]["edge"]["p90"]),
        },
        "dev_eval_598": {
            "mean_s": float(opus5_sent_med.mean()),
            "median_s": float(opus5_sent_med.median()),
            "all_calls_mean_s": float((opus5["end_to_end_ns"] / 1e9).mean()),
        },
        "final_clean_primary_414": {
            "sentence_median_mean_s": float(c1_med.mean()),
            "sentence_median_median_s": float(c1_med.median()),
            "all_calls_mean_s": float((b1["controlled_opus_end_to_end_ns"] / 1e9).mean()),
        },
        "final_clean_repro_414": {
            "sentence_median_mean_s": float(c2_med.mean()),
            "sentence_median_median_s": float(c2_med.median()),
            "all_calls_mean_s": float((b2["controlled_opus_end_to_end_ns"] / 1e9).mean()),
        },
        "final_historical_contended_414": {
            "sentence_median_mean_s": float(hist_med.mean()),
            "sentence_median_median_s": float(hist_med.median()),
            "all_calls_mean_s": float((b1["historical_opus_end_to_end_ns"] / 1e9).mean()),
        },
    }


def lock_protocol() -> None:
    if PROTOCOL_PATH.exists():
        raise FileExistsError(f"Protocol already locked at {PROTOCOL_PATH}")
    upstream = verify_upstream()
    cfg6 = read_json(ROOT / "03_实验结果/第六阶段/预定仿真配置.json")
    design7a = read_json(ROOT / "03_实验结果/第七阶段A/冻结压力测试设计.json")
    freeze7b = read_json(ROOT / "03_实验结果/第七阶段B/最终独立验证冻结方案.json")
    cpu_cfg = read_json(ROOT / "03_实验结果/第六阶段/冻结决策开销.json")
    dev_cal = pd.read_csv(ROOT / "03_实验结果/第六阶段/dev折外动态风险校准.csv")

    gain_oof = dev_cal["gain"].to_numpy(dtype=float)
    call_ratio_init_thresholds = {
        "5": float(np.quantile(gain_oof, 0.95)),
        "10": float(np.quantile(gain_oof, 0.90)),
        "20": float(np.quantile(gain_oof, 0.80)),
    }
    assert abs(call_ratio_init_thresholds["20"] - cfg6["gain_cutoff"]) < 1e-15

    edge_stats = compute_trace_edge_means()
    edge_ref_median_s = float(cfg6["profiles"]["edge"]["median"])
    five_loads = [0.45, 0.60, 0.80, 0.95, 1.10]
    load_table = {}
    for rho in five_loads:
        lam = rho / edge_ref_median_s
        load_table[f"{rho:.2f}"] = {
            "reference_nominal_load_index": rho,
            "lambda_per_s": lam,
            "dev_train_mean_utilization": lam * edge_stats["dev_train_917"]["mean_s"],
            "dev_eval_all_calls_mean_utilization": lam * edge_stats["dev_eval_598"]["all_calls_mean_s"],
            "clean_primary_all_calls_mean_utilization": lam * edge_stats["final_clean_primary_414"]["all_calls_mean_s"],
            "clean_repro_all_calls_mean_utilization": lam * edge_stats["final_clean_repro_414"]["all_calls_mean_s"],
            "historical_contended_all_calls_mean_utilization": lam * edge_stats["final_historical_contended_414"]["all_calls_mean_s"],
        }

    protocol = {
        "locked_at": now_iso(),
        "target_journal": "Algorithms (MDPI, ISSN 1999-4893)",
        "manuscript_title": (
            "An Adaptive Online Offloading Algorithm with Risk-Aware Budget Reservation "
            "for Cloud–Edge Machine Translation under Compute-Time Uncertainty"
        ),
        "core_algorithm_freeze_policy": {
            "modify_primary_algorithm": False,
            "retain_deadline_pressure_in_code": True,
            "retain_queue_pressure_in_code": True,
            "retain_coupled_node_quantile_in_code": True,
            "retain_static_quality_cost_floor_in_code": True,
            "preserve_all_historical_43200_replays": True,
            "disclosure_label": (
                "All newly added baselines and intermediate load points reuse frozen predictors and "
                "previously collected timing traces as pre-specified Supplementary Comparative & "
                "Sensitivity Analyses, distinct from the original single-shot pre-locked blind validation."
            ),
        },
        "upstream_verification": upstream,
        "reconciled_frozen_parameters": {
            "deadline_s": float(cfg6["deadline_s"]),
            "deadline_formula": "dev_train_cloud_p90_s (1.3747265418) + dev_train_edge_median_s (0.105698666)",
            "reference_edge_median_s": edge_ref_median_s,
            "dev_mean_cloud_s": float(cfg6["profiles"]["cloud"]["mean"]),
            "quality_cost_ratio_floor": float(cfg6["ratio_floor"]),
            "edge_latency_reconciliation": edge_stats,
            "simulated_policy_cpu_seconds": {
                **cpu_cfg["median_seconds"],
                "fixed85": cpu_cfg["median_seconds"]["fixed90"],
                "rolling80": cpu_cfg["median_seconds"]["adaptive"],
                "rolling85": cpu_cfg["median_seconds"]["adaptive"],
                "rolling90": cpu_cfg["median_seconds"]["adaptive"],
                "rolling95": cpu_cfg["median_seconds"]["adaptive"],
                "feedback_only": cpu_cfg["median_seconds"]["adaptive"],
                "aci_router": cpu_cfg["median_seconds"]["adaptive"],
                "call_ratio": cpu_cfg["median_seconds"]["queue_cost"],
                "call_ratio_ledger": cpu_cfg["median_seconds"]["queue_cost"],
            },
        },
        "mathematical_properties_audit": [
            "Prop1_Hard_Deadline_Screening_Invariance: sample-path dispatch equivalence of adaptive vs no_deadline across all Dev (1440) and Final 3-trace (4320) replays",
            "Prop2_Residual_Dependent_Overrun_Upper_Bound: exact ledger induction S(t)=U(t)+R(t) verified across every replay with reservation ledger",
            "Prop3_InFlight_Budget_Blindness_Without_Reservation: deterministic multi-in-flight zero-error counterexample and unit test",
            "Prop4_Guarded_Queue_Monotonicity_Sensitivity_and_Bounded_States: exact piecewise-linear slope bound 0 <= dW/dm <= M_ahead(t) on Node.predicted_wait and state bounds ewma in [0,1], q in [0.80,0.98], omega_h in [0, 2/3]",
        ],
        "experiment_A_load_disaggregation": {
            "source_traces": ["Clean Primary", "Clean Repro", "Historical Contended"],
            "stratification_axes": ["load_index (0.45, 0.80, 1.10)", "traffic (poisson, burst)", "budget_pct (5, 10, 20)", "shift (original, plus15, plus30, step)"],
            "new_simulation_required": False,
        },
        "experiment_B_minimal_load_sweep": {
            "existing_loads": [0.45, 0.80, 1.10],
            "added_loads": [0.60, 0.95],
            "combined_five_loads": five_loads,
            "load_utilization_mapping": load_table,
            "added_scenarios": build_load_sweep_scenarios(cfg6, (0.60, 0.95)),
            "step_cut_formula": "cuts = [1/3 * 598 / lambda_per_s, 2/3 * 598 / lambda_per_s] (identical to Stage 7A/7B/49)",
            "final_seeds": freeze7b["final"]["seeds"],
            "budgets_pct": [5, 10, 20],
            "shifts": freeze7b["final"]["shifts"],
            "traces_evaluated": ["Clean Primary", "Clean Repro", "Historical Contended"],
        },
        "experiment_C_competitive_online_baselines": {
            "new_policies": {
                "rolling80": "Fixed risk quantile q=0.80 + online 48-sample residual window with n0=24 dev OOF shrinkage + Reserve-and-Settle ledger (equivalent to Stage 7A no_dynamic)",
                "rolling85": "Fixed risk quantile q=0.85 + online 48-sample residual window with n0=24 dev OOF shrinkage + Reserve-and-Settle ledger",
                "rolling90": "Fixed risk quantile q=0.90 + online 48-sample residual window with n0=24 dev OOF shrinkage + Reserve-and-Settle ledger",
                "rolling95": "Fixed risk quantile q=0.95 + online 48-sample residual window with n0=24 dev OOF shrinkage + Reserve-and-Settle ledger",
                "feedback_only": "Mechanism ablation of proposed algorithm: p_deadline=p_queue=p_budget=0, q_t = clip(0.80 + 0.12*max(0, ewma_cloud - 0.10), 0.80, 0.98) + online residual window + Reserve-and-Settle ledger (zero new parameters)",
                "aci_router": "Literature baseline adapted from Gibbs & Candes (2021) Adaptive Conformal Inference: miscoverage alpha_tilde_0=0.10 (q_0=0.90), updated on cloud return via alpha_tilde <- clip(alpha_tilde + gamma_aci*(0.10 - 1{eps_cloud > m_cloud}), 0.02, 0.20), q_t = 1 - alpha_tilde, with online residual window + Reserve-and-Settle ledger",
                "call_ratio": "Online non-anticipating call-ratio router (Farinhas et al. 2025 / RouteLMT style): hard batch call-count cap K_max = floor(beta * N + 1e-9), online threshold theta_0 = Q_{1-beta}(dev OOF gain_C), updated per request via theta <- theta + eta_call*(1{z_i=1} - beta), admitting when gain_C > 0, gain_C >= theta_t, zero-margin cloud response <= D, and K_cloud + 1 <= K_max (no compute-time ledger)",
                "call_ratio_ledger": "Hybrid control: identical to call_ratio plus zero-margin cloud compute-time reservation U_t + R_t^0 + pred_cloud_s <= B, isolating budget accounting unit from adaptive residual risk margins",
            },
            "dev_only_hyperparameter_selection": {
                "selection_dataset": "598-sentence Development evaluation set across all 144 conditions x 10 seeds (1440 replays per candidate)",
                "aci_gamma_candidates": [0.005, 0.01, 0.02, 0.05],
                "aci_selection_rule": (
                    "Among candidates achieving full-grid budget_satisfaction_rate within 0.5 percentage points "
                    "of the maximum candidate budget_satisfaction_rate on Dev (1440 replays), select the candidate "
                    "with highest full-grid mean timely_comet (tie-breaker: lowest cumulative_overrun_s)."
                ),
                "call_ratio_eta_candidates": [0.0, 0.005, 0.01, 0.02],
                "call_ratio_initial_thresholds_dev_oof": call_ratio_init_thresholds,
                "call_ratio_selection_rule": (
                    "Pure call-ratio routers optimize translation quality under a call-share constraint (without "
                    "observing compute-time budget B). Select eta_call on Dev (1440 replays) maximizing full-grid "
                    "mean timely_comet (tie-breaker: highest mean_comet). Apply the same selected eta_call to call_ratio_ledger."
                ),
                "prohibit_test_set_tuning": True,
            },
            "pareto_recomputation_rule": (
                "Keep original 10-policy Pareto table intact for pre-locked validation; recompute 3-objective "
                "budget-feasible Pareto frontier (10/10 replays satisfied per condition) across the expanded "
                "18-policy set (10 original + 8 supplementary policies) across all 144 conditions on each trace."
            ),
            "bootstrap": freeze7b["comparisons"],
        },
        "experiment_D_development_sensitivity_and_dynamics": {
            "dataset": "598-sentence Development set ONLY (seeds 46061-46070, 144 conditions = 1440 replays per configuration)",
            "oat_parameter_grid": {
                "window": [16, 32, 48, 64, 96],
                "shrink": [12, 24, 48],
                "ewma_historical_lambda": [0.80, 0.88, 0.95],
                "pressure_range": [0.05, 0.10, 0.15, 0.20],
                "base_and_min_q": [0.75, 0.80, 0.85, 0.90],
                "budget_floor": [0.05, 0.10, 0.15, 0.20],
            },
            "step_shift_trajectory_audit": (
                "Extract per-decision risk quantile q_t, cloud safety margin m_t, EWMA exceedance, and cumulative "
                "budget utilization across step-shift transitions (1.00 -> 1.15 -> 1.30) on Development main scenario "
                "L080_burst_variable (5% and 20% budgets) and L080_poisson_near."
            ),
            "rejection_reason_breakdown": (
                "Tabulate cloud rejection reasons (budget, deadline, quality per second) on Development and Final "
                "traces across 5%, 10%, and 20% budgets to explain loose-budget utilization objectively."
            ),
        },
        "environment": {
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "packages": {pkg: version(pkg) for pkg in ("numpy", "pandas", "scipy", "matplotlib", "Pillow")},
            "stage7a_design_sha256": sha256(ROOT / "03_实验结果/第七阶段A/冻结压力测试设计.json"),
            "stage7b_freeze_sha256": sha256(ROOT / "03_实验结果/第七阶段B/最终独立验证冻结方案.json"),
        },
    }
    write_json(PROTOCOL_PATH, protocol)
    print(f"Locked Stage 50 supplementary protocol at {PROTOCOL_PATH.relative_to(ROOT)}")
    print(f"Protocol SHA-256: {sha256(PROTOCOL_PATH)}")


if __name__ == "__main__":
    lock_protocol()

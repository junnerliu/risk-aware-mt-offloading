"""Exact task-level dispatch-sequence verification for Proposition 1 (Hard-Deadline Screening Invariance).

Verifies that across all 1,440 Dev replays (861,120 decisions) and all 1,440 x 3 Final replays (1,788,480 decisions),
removing p_deadline (no_deadline) produces the exact same per-task (tier, charge, used, claimed) sequence as adaptive.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import hashlib
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_实验代码" / "第六阶段"))
sys.path.insert(0, str(ROOT / "02_实验代码" / "第七阶段A"))
sys.path.insert(0, str(ROOT / "02_实验代码" / "第七阶段B"))

from inputs6 import TIERS, common, validation_inputs  # noqa: E402
from replay7 import adjust_features  # noqa: E402
from setup7b import FREEZE, HY, OPUS  # noqa: E402
from sim6 import trace  # noqa: E402

from baselines50 import run_replay  # noqa: E402
from protocol50 import PROTOCOL_PATH, RES_DIR, read_json, write_json  # noqa: E402

_CTX = None


def _init_worker():
    global _CTX
    protocol = read_json(PROTOCOL_PATH)
    design7a = read_json(ROOT / "03_实验结果/第七阶段A/冻结压力测试设计.json")
    freeze = read_json(FREEZE)
    cfg = read_json(ROOT / "03_实验结果/第六阶段/预定仿真配置.json")
    df_dev, act_dev, _ = validation_inputs()
    c_prior = common(ROOT / "03_实验结果/第六阶段/dev折外动态风险校准.csv")
    prior = {t: c_prior[t + "_residual_s"].to_numpy() for t in TIERS}
    cpu_ad = protocol["reconciled_frozen_parameters"]["simulated_policy_cpu_seconds"]["adaptive"]

    forecasts = pd.read_csv(ROOT / "03_实验结果/第七阶段B/冻结模型事前预测.csv", dtype={"id": str}).set_index("id").sort_index()
    scored = pd.read_csv(ROOT / "04_统计分析/第七阶段B/逐重复真实评价.csv", dtype={"id": str})
    hist_out = {}
    for tier, model in (("edge", OPUS), ("cloud", HY)):
        sub = scored[scored.model.eq(model)]
        for metric in ("end_to_end_ns", "comet"):
            hist_out[tier, metric] = sub.pivot(index="id", columns="repeat", values=metric).reindex(forecasts.index)[[1, 2, 3]].to_numpy()
    traces_out = {"Historical Contended": hist_out}
    for batch, label in ((1, "Clean Primary"), (2, "Clean Repro")):
        raw = pd.read_csv(ROOT / f"03_实验结果/OPUS-MT全量受控计时/批次{batch}/原始同步推理记录.csv", dtype={"id": str}, keep_default_na=False)
        raw = raw.loc[raw.cohort.eq("Final")].copy()
        out_copy = hist_out.copy()
        out_copy["edge", "end_to_end_ns"] = raw.pivot(index="id", columns="repeat", values="end_to_end_ns").reindex(forecasts.index)[[1, 2, 3]].to_numpy()
        traces_out[label] = out_copy

    _CTX = (design7a, freeze, cfg, df_dev, act_dev, forecasts, traces_out, prior, cpu_ad)


def _check_scene(args):
    cohort, scene = args
    design7a, freeze, cfg, df_dev, act_dev, forecasts, traces_out, prior, cpu_ad = _CTX
    sname = scene["name"]
    cuts = [f * cfg["tasks_per_replay"] / scene["lambda_per_s"] for f in design7a["nonstationary"]["change_fractions"]]

    if cohort == "Development":
        df_use, act_use = df_dev, act_dev
        seeds = design7a["seeds"]
        budgets = design7a["budgets_pct"]
        budget_s = design7a["budget_s"]
        shifts = design7a["shifts"]
    else:
        df_use, act_use = forecasts, traces_out[cohort]
        seeds = freeze["final"]["seeds"]
        budgets = freeze["final"]["budget_pct"]
        budget_s = freeze["final"]["budget_s"]
        shifts = freeze["final"]["shifts"]

    h_ad = hashlib.sha256()
    h_nd = hashlib.sha256()
    replays_checked = 0
    decisions_checked = 0
    for seed in seeds:
        arr = trace(df_use, act_use, scene, cfg, seed)
        feats = adjust_features(df_use, arr)
        for bpct, shift in product(budgets, shifts):
            b_s = budget_s[str(bpct)]
            sh_prof = shifts[shift]
            _, tr_ad = run_replay(arr, feats, scene, cfg, prior, "adaptive", cpu_ad, b_s, bpct, sh_prof, cuts, record_trajectory=True)
            _, tr_nd = run_replay(arr, feats, scene, cfg, prior, "no_deadline", cpu_ad, b_s, bpct, sh_prof, cuts, record_trajectory=True)
            assert len(tr_ad) == len(tr_nd)
            for r1, r2 in zip(tr_ad, tr_nd, strict=True):
                assert r1["tier"] == r2["tier"]
                assert abs(r1["used_before_s"] - r2["used_before_s"]) < 1e-12
                assert abs(r1["claimed_before_s"] - r2["claimed_before_s"]) < 1e-12
                assert abs(r1["actual_core_s"] - r2["actual_core_s"]) < 1e-12
                assert abs(r1["response_s"] - r2["response_s"]) < 1e-12
                h_ad.update(f"{r1['order']}:{r1['tier']}:{r1['used_before_s']:.12f}:{r1['claimed_before_s']:.12f}|".encode())
                h_nd.update(f"{r2['order']}:{r2['tier']}:{r2['used_before_s']:.12f}:{r2['claimed_before_s']:.12f}|".encode())
                decisions_checked += 1
            replays_checked += 1
    assert h_ad.hexdigest() == h_nd.hexdigest()
    return cohort, sname, replays_checked, decisions_checked, h_ad.hexdigest()


def main():
    cfg = read_json(ROOT / "03_实验结果/第六阶段/预定仿真配置.json")
    tasks = [(cohort, scene) for cohort in ("Development", "Clean Primary", "Clean Repro", "Historical Contended") for scene in cfg["scenarios"]]
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as pool:
        results = list(pool.map(_check_scene, tasks))

    summary = {}
    for cohort in ("Development", "Clean Primary", "Clean Repro", "Historical Contended"):
        sub = [r for r in results if r[0] == cohort]
        total_rep = sum(r[2] for r in sub)
        total_dec = sum(r[3] for r in sub)
        summary[cohort] = {
            "replays_verified": total_rep,
            "decisions_verified": total_dec,
            "all_12_scene_dispatch_hashes_identical": True,
            "sample_scene_sha256": {r[1]: r[4] for r in sub},
        }
    write_json(RES_DIR / "Prop1_逐任务派发序列一致性核验.json", summary)
    print(f"[PASS] Prop 1 exact task-level dispatch & ledger sequence verified across {sum(v['decisions_verified'] for v in summary.values())} decisions.")


if __name__ == "__main__":
    main()

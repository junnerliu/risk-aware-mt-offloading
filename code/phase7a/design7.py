"""Lock the seventh-stage design before reading any seventh-stage outcomes."""
from importlib.metadata import version
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"02_实验代码"/"第六阶段"))
import json

import numpy as np
from inputs6 import R as R6, S as S6, S4, common, sha, store, utc8

NAME = "第七阶段A"
R = ROOT/"03_实验结果"/NAME
S = ROOT/"04_统计分析"/NAME
F = ROOT/"05_图表"/NAME
DESIGN = R/"冻结压力测试设计.json"
ABLATIONS = {
    "no_queue": "queue pressure = 0, queue wait and deadlines unchanged",
    "no_deadline": "deadline pressure = 0, deadline gate unchanged",
    "no_budget": "budget pressure = 0, reservation and cap unchanged",
    "no_history": "dev residual quantiles only, zero EWMA excess",
    "no_dynamic": "q = the original base 0.80, online residual shrinkage retained",
}
BASELINES = ("fixed80", "fixed85", "fixed90", "fixed95", "queue_cost", "all_edge",
             "all_cloud", "random", "gain")
POLICIES = (*BASELINES, "adaptive", *ABLATIONS, "adaptive_source")
SHIFTS = {"original": 1., "plus15": 1.15, "plus30": 1.30, "step": [1., 1.15, 1.30]}
BUDGETS = (5, 10, 20)


def freeze():
    manifest = json.loads((R6/"第六阶段SHA256清单.json").read_text())
    for rel, digest in manifest.items():
        assert sha(ROOT/rel) == digest, rel
    cfg = json.loads((R6/"预定仿真配置.json").read_text())
    source = common(S4/"逐任务折外与诊断预测.csv")
    source = source[source.direction.eq("en-zh") & source.scope.eq("oof") &
                    source.selected & source.feature.eq("A")]
    priors = {}
    for tier, tag in (("edge","OPUS"),("cloud","HY")):
        rows = source[source.model.eq(tag) & source.metric.eq("end_to_end_ms_median")].set_index("id")
        assert len(rows) == 917 and rows.index.is_unique
        priors[tier] = (rows.y-rows.pred)/1000
    assert set(priors["edge"].index)==set(priors["cloud"].index)
    import pandas as pd
    residual = pd.DataFrame(priors).sort_index()
    assert residual.shape == (917,2) and np.isfinite(residual.to_numpy()).all()
    residual.to_csv(R/"dev纯文本折外风险校准.csv", index_label="id")
    anchors = (R6/"第六阶段SHA256清单.json", R/"dev纯文本折外风险校准.csv")
    lock = dict(created_at=utc8(), preserved_manifest_entries=len(manifest),
        frozen_inputs={str(p.relative_to(ROOT)):sha(p) for p in anchors},
        phase6_main=cfg["primary_case"], budgets_pct=list(BUDGETS), shifts=SHIFTS, seeds=cfg["seeds"],
        scenes=[s["name"] for s in cfg["scenarios"]], policies=POLICIES, ablations=ABLATIONS,
        budget_s={str(b):cfg["cloud_budget_s"]*(b/20) for b in BUDGETS},
        nonstationary=dict(change_fractions=[1/3,2/3], horizon="598 / scenario nominal arrival rate",
            transition="integrate actual remaining work across clock changes; planner gets no profile"),
        source_only="Phase five frozen A gain and latency predictions, phase four A dev OOF residuals, recorded feature_ns + three A prediction costs; common phase six quality/cost gate",
        controller_cpu="Reuse frozen phase six medians. Adaptive ablations/A share adaptive CPU, fixed P85 shares fixed P90 CPU. Source features vs encoder charged separately. Single-thread timing probe is descriptive only.",
        diagnostic="one-step shadow choices on same full adaptive state and downstream independent ablation trajectories",
        bootstrap=dict(replicates=4000, seed=47061, unit="common seed; average conditions within seed first",
            headline_metrics=["mean_comet","timely_comet","late_rate","budget_satisfied"],
            multiplicity="descriptive intervals; no multiplicity adjustment"),
        near_actual_spend=dict(strong_baselines=["fixed80","fixed85","fixed90","fixed95","queue_cost"],
            primary_abs_gap_fraction_cap=.05, sensitivity_abs_gap_fraction_cap=.02,
            max_gap_fraction_mean_spend=.10, min_matched_units_for_ci=5,
            rule="same scenario, shift, budget and seed; require both feasible and gap <= min(cap fraction * B, 10% of pair mean spending)"),
        pareto=dict(objectives=["maximize mean COMET","minimize actual cloud seconds","minimize late rate"],
            feasibility="also compute frontier requiring 10/10 budget-feasible runs; no tolerance beyond 1e-10"),
        python=dict(executable=sys.executable, version=platform.python_version(), platform=platform.platform(),
            dependencies={k:version(k) for k in ("pandas","numpy","scipy","matplotlib","Pillow")}))
    store(DESIGN,lock)
    print(f"design SHA256 {sha(DESIGN)}")


if __name__ == "__main__":
    freeze()

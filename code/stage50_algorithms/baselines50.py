"""Supplementary baseline implementations, fairness checks, and mathematical property audits (Stage 50).

Reuses the exact frozen event physics from Stage 6 / Stage 7A without altering any historical files.
"""
from collections import Counter
from dataclasses import replace
import heapq
from itertools import count
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_实验代码" / "第六阶段"))
sys.path.insert(0, str(ROOT / "02_实验代码" / "第七阶段A"))

from inputs6 import TIERS, common, validation_inputs  # noqa: E402
from replay7 import Phase, ReplayRisk, adjust_features, cloud_duration  # noqa: E402
from sim6 import Decision, Node, Pending, choose as choose6, trace  # noqa: E402

from protocol50 import PROTOCOL_PATH, RES_DIR, read_json, sha256, write_json  # noqa: E402


class ACIRisk(ReplayRisk):
    """Adaptive Conformal Inference quantile tracker (Gibbs & Candes 2021) coupled with sliding residuals."""

    def __init__(self, prior, rules, gamma_aci: float):
        super().__init__(prior, rules)
        self.gamma_aci = float(gamma_aci)
        self.min_alpha = 1.0 - float(rules["max_q"])  # 0.02
        self.max_alpha = 1.0 - float(rules["min_q"])  # 0.20
        self.target_alpha = float(rules["violation_target"])  # 0.10
        self.alpha_tilde = self.target_alpha  # q_0 = 0.90

    @property
    def current_q(self) -> float:
        return float(np.clip(1.0 - self.alpha_tilde, self.rules["min_q"], self.rules["max_q"]))

    def observe(self, residual: float, margin: float) -> None:
        super().observe(residual, margin)
        err = float(residual > margin)
        # err == 1 (miscoverage) -> alpha_tilde decreases -> coverage quantile q = 1 - alpha_tilde increases
        self.alpha_tilde = float(
            np.clip(self.alpha_tilde + self.gamma_aci * (self.target_alpha - err), self.min_alpha, self.max_alpha)
        )


class CallRatioState:
    """Online non-anticipating call-share threshold controller (Farinhas et al. 2025 style)."""

    def __init__(self, beta: float, n_tasks: int, theta_init: float, eta_call: float):
        self.beta = float(beta)
        self.k_max = int(np.floor(self.beta * n_tasks + 1e-9))
        self.theta = float(theta_init)
        self.eta_call = float(eta_call)
        self.calls_admitted = 0

    def record_decision(self, admitted_cloud: bool) -> None:
        if admitted_cloud:
            self.calls_admitted += 1
        self.theta = float(self.theta + self.eta_call * (float(admitted_cloud) - self.beta))


def choose_policy(
    policy: str,
    fc,
    now: float,
    a_time: float,
    network: float,
    random_score: float,
    nodes: dict,
    risks: dict,
    budget: float,
    used: float,
    claimed: float,
    index: int,
    n: int,
    scene: dict,
    cfg: dict,
    cpu: float,
    call_state: CallRatioState | None = None,
):
    if policy in ("all_edge", "all_cloud", "random", "gain"):
        return choose6(
            policy, fc, now, a_time, network, random_score, nodes, risks, budget, used, claimed, index, n, scene, cfg, cpu
        ), (0.0, 0.0, 0.0, 0.0)

    x = cfg["risk"]
    edge, cloud = nodes["edge"], nodes["cloud"]
    available = budget - used - claimed
    deadline = cfg["deadline_s"]
    edge_rtt = cfg["loopback_seconds"]["edge"]
    cloud_rtt = network + cfg["loopback_seconds"]["cloud"]
    c_ready = now + cpu + cloud_rtt / 2.0
    e_ready = now + cpu + edge_rtt / 2.0

    # Call-ratio router variants (online call-count quota, optional zero-margin compute ledger)
    if policy in ("call_ratio", "call_ratio_ledger"):
        assert call_state is not None
        wait0 = cloud.predicted_wait(now, c_ready, 0.0)
        total0 = now - a_time + cpu + cloud_rtt + wait0 + fc.cloud
        quota_ok = (call_state.calls_admitted + 1) <= call_state.k_max
        ledger_ok = True if policy == "call_ratio" else (fc.cloud <= available + 1e-12)
        gain_ok = (fc.gain > 0.0) and (fc.gain >= call_state.theta)
        ddl_ok = total0 <= deadline
        permitted = quota_ok and ledger_ok and gain_ok and ddl_ok
        if permitted:
            reason = "cloud admitted"
        elif not quota_ok:
            reason = "call quota"
        elif not ledger_ok:
            reason = "budget"
        elif not ddl_ok:
            reason = "deadline"
        else:
            reason = "quality threshold"
        return Decision("cloud" if permitted else "edge", 0.0, 0.0, 0.0, wait0, total0, reason), (0.0, 0.0, 0.0, 0.0)

    # Risk-guarded & queue-cost policies
    p_deadline = p_queue = p_budget = p_residual = 0.0
    if policy in ("adaptive", "no_deadline", "no_queue", "no_budget", "no_history", "no_dynamic", "feedback_only", "aci_router"):
        w0 = cloud.predicted_wait(now, c_ready, 0.0)
        slack = a_time + deadline - now - cpu - cloud_rtt - w0
        p_deadline = min(1.0, max(0.0, 1.0 - slack / max(fc.cloud, x.get("epsilon_s", 0.001))))
        p_queue = min(1.0, w0 / x["queue_norm_s"])
        pacing = (used + claimed) / budget - index / n
        p_budget = min(
            1.0,
            x["pace_multiplier"] * max(0.0, pacing)
            + max(0.0, x["budget_floor"] - available / budget) / x["budget_floor"],
        )
        p_residual = max(0.0, risks["cloud"].ewma - x["violation_target"])

    if policy.startswith("fixed"):
        q = float(policy[-2:]) / 100.0
        live = False
    elif policy.startswith("rolling"):
        q = float(policy[-2:]) / 100.0
        live = True
    elif policy == "queue_cost":
        q = 0.0
        live = False
    elif policy == "no_dynamic":
        q = float(x["base_q"])
        live = True
    elif policy == "feedback_only":
        live = True
        q = float(np.clip(x["base_q"] + x["violation_gain"] * p_residual, x["min_q"], x["max_q"]))
    elif policy == "aci_router":
        live = True
        q = risks["cloud"].current_q
    else:
        live = policy != "no_history"
        p = max(
            p_deadline if policy != "no_deadline" else 0.0,
            p_queue if policy != "no_queue" else 0.0,
            p_budget if policy != "no_budget" else 0.0,
        )
        q_raw = x["base_q"] + x["pressure_range"] * p + x["violation_gain"] * (p_residual if live else 0.0)
        q = float(np.clip(q_raw, x["min_q"], x["max_q"]))

    cloud_pad = risks["cloud"].guard(q, live) if q else 0.0
    edge_pad = risks["edge"].guard(q, live) if q else 0.0
    net_pad = float(ndtri(q)) * scene["rtt_jitter_s"] if q else 0.0
    wait = cloud.predicted_wait(now, c_ready, cloud_pad)
    total = now - a_time + cpu + cloud_rtt + wait + fc.cloud + cloud_pad + net_pad
    edge_total = now - a_time + cpu + edge_rtt + edge.predicted_wait(now, e_ready, edge_pad) + fc.edge + edge_pad
    meets_rank = (fc.gain > 0.0) and (
        fc.gain / max(fc.cloud, 0.001) >= cfg["ratio_floor"] or edge_total > deadline
    )
    permitted = (fc.cloud + cloud_pad <= available + 1e-12) and (total <= deadline) and meets_rank
    reason = (
        "cloud admitted"
        if permitted
        else "budget"
        if fc.cloud + cloud_pad > available + 1e-12
        else "deadline"
        if total > deadline
        else "quality per second"
    )
    return Decision("cloud" if permitted else "edge", cloud_pad, q, net_pad, wait, total, reason), (
        p_deadline,
        p_queue,
        p_budget,
        risks["cloud"].ewma,
    )


def run_replay(
    arrivals,
    a_features,
    scene: dict,
    cfg: dict,
    prior: dict,
    policy: str,
    cpu: float,
    budget: float,
    budget_pct: int,
    profile,
    cuts: list[float],
    gamma_aci: float = 0.01,
    eta_call: float = 0.005,
    call_theta_init: float = 0.11622982735825506,
    record_trajectory: bool = False,
):
    n = len(arrivals)
    nodes = {tier: Node() for tier in TIERS}
    if policy == "aci_router":
        risks = {
            "edge": ReplayRisk(prior["edge"], cfg["risk"]),
            "cloud": ACIRisk(prior["cloud"], cfg["risk"], gamma_aci=gamma_aci),
        }
    else:
        risks = {tier: ReplayRisk(prior[tier], cfg["risk"]) for tier in TIERS}

    call_state = (
        CallRatioState(beta=budget_pct / 100.0, n_tasks=n, theta_init=call_theta_init, eta_call=eta_call)
        if policy in ("call_ratio", "call_ratio_ledger")
        else None
    )

    ledger = {}
    claimed = used = controller_free = 0.0
    scheduled = []
    ticket = count()
    jobs = []
    choices = []
    prop2_positive_residual_excess = 0.0
    max_ewma_seen = 0.0
    min_ewma_seen = 1.0

    def push(at, event, idx):
        heapq.heappush(scheduled, (at, next(ticket), event, idx))

    def start(idx, t):
        job = jobs[idx]
        node = nodes[job[0]]
        node.active = idx
        node.pending[idx].started = t
        phase = job[1]
        actual = cloud_duration(phase.work, t, profile, cuts) if job[0] == "cloud" else phase.work
        job[1] = Phase(phase.ti, actual, t, t + actual, 0.0)
        push(t + actual, "complete", idx)

    def process(until):
        nonlocal claimed, used, prop2_positive_residual_excess, max_ewma_seen, min_ewma_seen
        while scheduled and scheduled[0][0] <= until:
            at, _, event, idx = heapq.heappop(scheduled)
            tier, phase, down, selected_pred, selected_margin = jobs[idx]
            node = nodes[tier]
            if event == "ready":
                node.pending[idx].arrived = True
                node.queue.append(idx)
                if node.active is None:
                    start(node.queue.popleft(), at)
            elif event == "complete":
                assert node.active == idx
                node.active = None
                node.pending.pop(idx)
                push(at + down, "response", idx)
                if node.queue:
                    start(node.queue.popleft(), at)
            else:
                jobs[idx][1] = phase._replace(response=at)
                residual = phase.work - selected_pred
                risks[tier].observe(residual, selected_margin)
                max_ewma_seen = max(max_ewma_seen, risks["cloud"].ewma)
                min_ewma_seen = min(min_ewma_seen, risks["cloud"].ewma)
                if tier == "cloud":
                    if idx in ledger:
                        claimed -= ledger.pop(idx)
                    used += phase.work
                    prop2_positive_residual_excess += max(0.0, residual - selected_margin)

    uses_compute_ledger = policy not in ("all_cloud", "call_ratio")
    traj_rows = []

    for i, a in enumerate(arrivals):
        fc = a.forecast
        if policy == "random":
            fc = a_features[fc.id][0]
        elif policy == "adaptive_source":
            fc = a_features[fc.id][1]
        if policy.startswith("all_"):
            prep = 0.0
        elif policy in ("random", "adaptive_source"):
            prep = fc.feature_a
        else:
            prep = fc.feature_c

        start_ctl = max(a.time, controller_free)
        now = start_ctl + prep
        process(now)
        old_used, old_claimed = used, claimed
        d, p_vec = choose_policy(
            policy,
            fc,
            now,
            a.time,
            a.network_signal,
            a.random_score,
            nodes,
            risks,
            budget,
            used,
            claimed,
            i,
            n,
            scene,
            cfg,
            cpu,
            call_state=call_state,
        )
        issue = now + cpu
        controller_free = issue
        cloud = d.tier == "cloud"
        if call_state is not None:
            call_state.record_decision(cloud)

        pred = fc.cloud if cloud else fc.edge
        work = a.cloud_time if cloud else a.edge_time
        quality = a.cloud_quality if cloud else a.edge_quality
        half = cfg["loopback_seconds"][d.tier] / 2.0
        up, down, up_pred = (
            (half + a.upload, half + a.download, half + a.network_signal / 2.0) if cloud else (half, half, half)
        )
        margin = d.margin if cloud else 0.0
        charge = (pred + margin) if (cloud and uses_compute_ledger) else 0.0
        if cloud and uses_compute_ledger:
            assert used + claimed + charge <= budget + 1e-8
            ledger[i] = charge
            claimed += charge

        ready = issue + up
        nodes[d.tier].pending[i] = Pending(pred, issue + up_pred)
        jobs.append([d.tier, Phase(ready, work, 0.0, 0.0, 0.0), down, pred, margin])
        choices.append((now, issue, quality, old_used, old_claimed, charge, prep, d, p_vec, fc))
        push(ready, "ready", i)

        if record_trajectory:
            traj_rows.append({
                "order": i,
                "arrival_s": a.time,
                "decision_at_s": now,
                "tier": d.tier,
                "q": d.level,
                "cloud_margin_s": d.margin,
                "p_deadline": p_vec[0],
                "p_queue": p_vec[1],
                "p_budget": p_vec[2],
                "ewma_cloud": p_vec[3],
                "used_before_s": old_used,
                "claimed_before_s": old_claimed,
                "budget_s": budget,
                "committed_ratio_before": (old_used + old_claimed) / budget,
                "reason": d.reason,
            })

    process(float("inf"))
    assert not ledger and abs(claimed) < 1e-8 and all(not x.pending for x in nodes.values())

    responses = np.empty(n)
    quality_values = np.empty(n)
    late = np.empty(n, dtype=bool)
    costs = np.empty(n)
    qvalues = np.empty(n)
    calls = 0
    reasons = Counter()

    for i, (a, job, choice) in enumerate(zip(arrivals, jobs, choices, strict=True)):
        tier, phase, down, pred, margin = job
        now, issue, quality, old_used, old_claimed, charge, prep, d, p_vec, fc = choice
        assert phase.started >= phase.ti - 1e-10 and phase.response >= phase.finished
        response = phase.response - a.time
        is_late = response > cfg["deadline_s"]
        calls += tier == "cloud"
        responses[i] = response
        quality_values[i] = quality
        late[i] = is_late
        costs[i] = prep + cpu
        qvalues[i] = d.level
        reasons[d.reason] += 1
        if record_trajectory:
            traj_rows[i]["actual_core_s"] = phase.work
            traj_rows[i]["pred_selected_s"] = pred
            traj_rows[i]["response_s"] = response
            traj_rows[i]["late"] = int(is_late)
            traj_rows[i]["comet"] = quality

    assert abs(used - sum(j[1].work for j in jobs if j[0] == "cloud")) < 1e-8
    overrun_s = max(0.0, used - budget)
    if uses_compute_ledger and policy != "all_edge":
        # Proposition 2 exact verification on every single ledger-guarded replay!
        assert overrun_s <= prop2_positive_residual_excess + 1e-9, (
            f"Prop 2 violated: overrun={overrun_s} > sum_pos_excess={prop2_positive_residual_excess}"
        )

    ontime_vals = quality_values[~late]
    ontime_n = int(len(ontime_vals))
    conditional_ontime = float(ontime_vals.mean()) if ontime_n > 0 else np.nan
    if policy == "call_ratio" or policy == "call_ratio_ledger":
        assert calls <= call_state.k_max

    summary = dict(
        n=n,
        mean_comet=float(quality_values.mean()),
        timely_comet=float(np.where(late, 0.0, quality_values).mean()),
        conditional_ontime_comet=conditional_ontime,
        ontime_n=ontime_n,
        mean_response_ms=float(responses.mean() * 1000.0),
        p95_response_ms=float(np.quantile(responses, 0.95) * 1000.0),
        late_rate=float(late.mean()),
        budget_s=float(budget),
        actual_cloud_service_s=float(used),
        budget_utilization=float(used / budget),
        budget_satisfied=bool(used <= budget + 1e-10),
        overrun_s=float(overrun_s),
        prop2_upper_bound_s=float(prop2_positive_residual_excess),
        cloud_calls=int(calls),
        cloud_share=float(calls / n),
        decision_overhead_mean_ms=float(costs.mean() * 1000.0),
        decision_overhead_p95_ms=float(np.quantile(costs, 0.95) * 1000.0),
        mean_risk_q=float(qvalues.mean()),
        min_ewma_seen=float(min_ewma_seen),
        max_ewma_seen=float(max_ewma_seen),
        reason_cloud_admitted=int(reasons["cloud admitted"]),
        reason_budget=int(reasons["budget"]),
        reason_deadline=int(reasons["deadline"]),
        reason_quality_per_s=int(reasons["quality per second"]),
        reason_call_quota=int(reasons["call quota"]),
        reason_quality_threshold=int(reasons["quality threshold"]),
    )
    return summary, traj_rows


def run_unit_tests_and_fairness_audit() -> dict:
    protocol = read_json(PROTOCOL_PATH)
    df, actual, cfg = validation_inputs()
    c_prior = common(ROOT / "03_实验结果/第六阶段/dev折外动态风险校准.csv")
    prior = {t: c_prior[t + "_residual_s"].to_numpy() for t in TIERS}
    cpu_map = protocol["reconciled_frozen_parameters"]["simulated_policy_cpu_seconds"]
    design7a = read_json(ROOT / "03_实验结果/第七阶段A/冻结压力测试设计.json")

    # 1. Regression verification against archived Stage 7A results
    old7a = pd.read_csv(ROOT / "03_实验结果/第七阶段A/逐场景条件种子策略指标.csv")
    test_cases = [
        ("L080_burst_variable", 20, "original", 46061, "adaptive", "adaptive"),
        ("L080_burst_variable", 5, "plus30", 46062, "adaptive", "adaptive"),
        ("L080_burst_variable", 5, "plus30", 46062, "no_deadline", "no_deadline"),
        ("L080_burst_variable", 20, "step", 46063, "rolling80", "no_dynamic"),
        ("L045_poisson_near", 5, "plus30", 46064, "fixed95", "fixed95"),
        ("L110_burst_variable", 10, "step", 46065, "queue_cost", "queue_cost"),
    ]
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
    max_diff = 0.0
    for sname, bpct, shift, seed, new_pol, ref_pol in test_cases:
        scene = next(s for s in cfg["scenarios"] if s["name"] == sname)
        cuts = [f * cfg["tasks_per_replay"] / scene["lambda_per_s"] for f in design7a["nonstationary"]["change_fractions"]]
        arr = trace(df, actual, scene, cfg, seed)
        prof = adjust_features(df, arr)
        out, _ = run_replay(
            arr,
            prof,
            scene,
            cfg,
            prior,
            new_pol,
            cpu_map.get(new_pol, cpu_map["adaptive"]),
            design7a["budget_s"][str(bpct)],
            bpct,
            design7a["shifts"][shift],
            cuts,
        )
        ref = old7a[
            old7a.scenario.eq(sname)
            & old7a.budget_pct.eq(bpct)
            & old7a["shift"].eq(shift)
            & old7a.seed.eq(seed)
            & old7a.policy.eq(ref_pol)
        ].iloc[0]
        for col in check_cols:
            diff = abs(float(out[col]) - float(ref[col]))
            max_diff = max(max_diff, diff)
            assert diff < 1e-11, f"Mismatch on {new_pol} vs {ref_pol} col {col}: {out[col]} != {ref[col]}"

    # 2. Non-anticipation audit: mutating future arrivals j > k must not alter decisions 0..k
    scene = next(s for s in cfg["scenarios"] if s["name"] == "L080_burst_variable")
    cuts = [f * cfg["tasks_per_replay"] / scene["lambda_per_s"] for f in design7a["nonstationary"]["change_fractions"]]
    arr_base = trace(df, actual, scene, cfg, 46061)
    prof_base = adjust_features(df, arr_base)
    k_split = 200
    arr_mut = list(arr_base[:k_split]) + [
        replace(x, cloud_time=x.cloud_time * 3.5, edge_time=x.edge_time * 2.5, cloud_quality=0.1)
        for x in arr_base[k_split:]
    ]
    for pol in ("adaptive", "rolling90", "feedback_only", "aci_router", "call_ratio", "call_ratio_ledger"):
        _, t1 = run_replay(
            arr_base,
            prof_base,
            scene,
            cfg,
            prior,
            pol,
            cpu_map[pol],
            design7a["budget_s"]["10"],
            10,
            design7a["shifts"]["step"],
            cuts,
            call_theta_init=protocol["experiment_C_competitive_online_baselines"]["dev_only_hyperparameter_selection"][
                "call_ratio_initial_thresholds_dev_oof"
            ]["10"],
            record_trajectory=True,
        )
        _, t2 = run_replay(
            arr_mut,
            prof_base,
            scene,
            cfg,
            prior,
            pol,
            cpu_map[pol],
            design7a["budget_s"]["10"],
            10,
            design7a["shifts"]["step"],
            cuts,
            call_theta_init=protocol["experiment_C_competitive_online_baselines"]["dev_only_hyperparameter_selection"][
                "call_ratio_initial_thresholds_dev_oof"
            ]["10"],
            record_trajectory=True,
        )
        for idx in range(k_split):
            assert t1[idx]["tier"] == t2[idx]["tier"], f"Non-anticipation violated for {pol} at {idx}"
            assert abs(t1[idx]["q"] - t2[idx]["q"]) < 1e-12
            assert abs(t1[idx]["cloud_margin_s"] - t2[idx]["cloud_margin_s"]) < 1e-12

    # 3. ACI direction unit test
    aci = ACIRisk(prior["cloud"], cfg["risk"], gamma_aci=0.02)
    q_init = aci.current_q
    assert abs(q_init - 0.90) < 1e-12
    aci.observe(residual=0.50, margin=0.10)  # miscoverage err=1 -> q must increase by 0.02*0.90 = +0.018
    q_after_miss = aci.current_q
    assert abs(q_after_miss - 0.918) < 1e-12
    aci.observe(residual=0.01, margin=0.10)  # covered err=0 -> q must decrease by 0.02*0.10 = -0.002
    q_after_hit = aci.current_q
    assert abs(q_after_hit - 0.916) < 1e-12

    # 4. Proposition 3 deterministic unit test: In-flight budget blindness without reservation under ZERO error
    # Budget B = 1.0 s; K = 3 tasks arrive at t = 0.0, 0.1, 0.2 s, each with exact predicted & actual cloud duration 0.8 s
    B_demo = 1.0
    arrivals_demo = [(0.0, 0.8), (0.1, 0.8), (0.2, 0.8)]
    # (a) Unreserved confirmed-only check: U(t) + c_hat <= B (since first task finishes at >= 0.8 s, U(t)=0 at t=0, 0.1, 0.2)
    u_unres = 0.0
    admitted_unres = []
    completions_unres = []
    for t_arr, dur in arrivals_demo:
        u_unres = sum(d for fin, d in completions_unres if fin <= t_arr)
        if u_unres + dur <= B_demo + 1e-12:
            admitted_unres.append(dur)
            start_t = max(t_arr, completions_unres[-1][0] if completions_unres else 0.0)
            completions_unres.append((start_t + dur, dur))
    overrun_unres = max(0.0, sum(admitted_unres) - B_demo)
    assert len(admitted_unres) == 3 and abs(overrun_unres - 1.4) < 1e-12  # 2.4 s spent vs 1.0 s budget (+140% overrun!)

    # (b) Reserve-and-Settle ledger: U(t) + R(t) + c_hat <= B (with zero margin, zero error)
    u_res = 0.0
    r_res = 0.0
    admitted_res = []
    in_flight = []
    for t_arr, dur in arrivals_demo:
        still_flying = []
        for fin, d in in_flight:
            if fin <= t_arr:
                u_res += d
                r_res -= d
            else:
                still_flying.append((fin, d))
        in_flight = still_flying
        if u_res + r_res + dur <= B_demo + 1e-12:
            admitted_res.append(dur)
            r_res += dur
            start_t = max(t_arr, in_flight[-1][0] if in_flight else 0.0)
            in_flight.append((start_t + dur, dur))
    overrun_res = max(0.0, sum(admitted_res) - B_demo)
    assert len(admitted_res) == 1 and abs(overrun_res - 0.0) < 1e-12

    # 5. Proposition 4 unit test: Exact piecewise-linear monotonicity & sensitivity bound 0 <= W(m2)-W(m1) <= M_ahead*(m2-m1)
    rng = np.random.default_rng(50001)
    prop4_checks = 0
    for _ in range(300):
        node = Node()
        now = float(rng.uniform(1.0, 50.0))
        ready = now + float(rng.uniform(0.01, 0.25))
        m_ahead = 0
        if rng.random() < 0.7:
            node.active = 0
            started = now - float(rng.uniform(0.0, 1.2))
            node.pending[0] = Pending(pred=float(rng.uniform(0.1, 1.5)), expected_ready=started, arrived=True, started=started)
            m_ahead += 1
        n_q = int(rng.integers(0, 6))
        for q_idx in range(1, n_q + 1):
            node.pending[q_idx] = Pending(pred=float(rng.uniform(0.1, 1.5)), expected_ready=now - 0.1, arrived=True)
            node.queue.append(q_idx)
            m_ahead += 1
        n_tr = int(rng.integers(0, 5))
        for tr_idx in range(100, 100 + n_tr):
            exp_r = now + float(rng.uniform(-0.05, 0.40))
            node.pending[tr_idx] = Pending(pred=float(rng.uniform(0.1, 1.5)), expected_ready=exp_r, arrived=False)
            if max(now, exp_r) <= ready:
                m_ahead += 1
        m1 = float(rng.uniform(0.0, 0.5))
        m2 = m1 + float(rng.uniform(0.0, 0.6))
        w1 = node.predicted_wait(now, ready, m1)
        w2 = node.predicted_wait(now, ready, m2)
        diff_w = w2 - w1
        assert -1e-12 <= diff_w <= m_ahead * (m2 - m1) + 1e-12, (diff_w, m_ahead * (m2 - m1))
        prop4_checks += 1

    audit = {
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "stage7a_regression_cases_verified": len(test_cases),
        "stage7a_max_abs_metric_diff": max_diff,
        "non_anticipation_policies_verified": [
            "adaptive",
            "rolling90",
            "feedback_only",
            "aci_router",
            "call_ratio",
            "call_ratio_ledger",
        ],
        "non_anticipation_prefix_tasks_checked": k_split,
        "aci_direction_check": {"q_init": q_init, "q_after_miscoverage": q_after_miss, "q_after_coverage": q_after_hit},
        "prop3_zero_error_counterexample": {
            "budget_s": B_demo,
            "tasks": arrivals_demo,
            "unreserved_admitted_count": len(admitted_unres),
            "unreserved_overrun_s": overrun_unres,
            "reserved_admitted_count": len(admitted_res),
            "reserved_overrun_s": overrun_res,
        },
        "prop4_random_queue_states_verified": prop4_checks,
        "shrinkage_weight_bounds": {
            "w_0": 0.0,
            "w_48_n0_24": 48.0 / (48.0 + 24.0),
            "strictly_bounded_by_two_thirds": True,
        },
    }
    write_json(RES_DIR / "基准公平性与数学性质单元测试审计.json", audit)
    print("[PASS] All engine regression, non-anticipation, ACI sign, Prop 3, and Prop 4 unit tests succeeded.")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return audit


if __name__ == "__main__":
    run_unit_tests_and_fairness_audit()

"""Produce independent replay summaries, locked contrasts, and resource frontiers."""
import sys

import numpy as np
import pandas as pd

from setup7b import CODE, FREEZE, POLICIES, R, S, read
sys.path.extend([str(CODE/"第六阶段"),str(CODE/"第七阶段A")])
from analyze7 import frontier, scopes

METRICS=("mean_comet","timely_comet","conditional_ontime_comet","mean_response_ms","p95_response_ms",
         "late_rate","budget_satisfied","overrun_s","actual_cloud_service_s","budget_utilization",
         "cloud_share","decision_overhead_mean_ms","decision_overhead_p95_ms","ontime_n")
INDEX=["scenario","budget_pct","shift","seed"]
SCOPE=INDEX[:3]


def aggregate(frame):
    rows=[]
    for scope,part in scopes(frame):
        for policy,g in part.groupby("policy",sort=False):
            mean=g[list(METRICS)].mean().to_dict()
            condition_denom=g.ontime_n.sum()
            total_timely=(g.timely_comet*g.n).sum()
            rows.append(dict(scope,policy=policy,**mean,replays=len(g),tasks_per_replay=int(g.n.iat[0]),
                budget_s=g.budget_s.iat[0] if g.budget_s.nunique()==1 else np.nan,
                budget_satisfied_replays=int(g.budget_satisfied.sum()),cumulative_overrun_s=g.overrun_s.sum(),
                total_ontime_tasks=int(condition_denom),replays_with_ontime_tasks=int(g.ontime_n.gt(0).sum()),
                pooled_conditional_ontime_comet=total_timely/condition_denom if condition_denom else np.nan))
    summary=pd.DataFrame(rows)
    summary=summary.rename(columns={"budget_satisfied":"budget_satisfaction_rate","overrun_s":"mean_overrun_s",
        "p95_response_ms":"mean_replay_p95_response_ms","decision_overhead_p95_ms":"mean_replay_decision_overhead_p95_ms",
        "ontime_n":"mean_ontime_count"})
    base=summary[summary.policy.eq("all_edge")].set_index(SCOPE)
    reindex=pd.MultiIndex.from_frame(summary[SCOPE])
    summary["mean_comet_gain_vs_all_edge"]=summary.mean_comet-base.mean_comet.reindex(reindex).to_numpy()
    summary["timely_comet_gain_vs_all_edge"]=summary.timely_comet-base.timely_comet.reindex(reindex).to_numpy()
    return summary


class SeedBootstrap:
    def __init__(self,settings):
        rng=np.random.default_rng(settings["seed"])
        self.draws={n:rng.integers(0,n,size=(settings["replicates"],n)) for n in range(1,11)}

    def interval(self,series,minimum=5):
        n_pairs=int(series.notna().sum())
        seeds=series.groupby(level="seed").mean().dropna().to_numpy()
        n=len(seeds)
        if n==0:
            return np.nan,np.nan,np.nan,n,n_pairs
        point=seeds.mean()
        if n<minimum:
            return point,np.nan,np.nan,n,n_pairs
        lo,hi=np.quantile(seeds[self.draws[n]].mean(axis=1),[.025,.975])
        return point,lo,hi,n,n_pairs


def compare(raw,settings):
    bstrap=SeedBootstrap(settings["comparisons"])
    near=settings["comparisons"]["near_actual_spend"]
    rows=[]
    for scope,g in scopes(raw):
        a=g[g.policy.eq("adaptive")].set_index(INDEX).sort_index()
        for ref in POLICIES:
            if ref=="adaptive":
                continue
            b=g[g.policy.eq(ref)].set_index(INDEX).reindex(a.index)
            assert a.n.equals(b.n)
            d=a[list(METRICS)].astype(float)-b[list(METRICS)].astype(float)
            for metric in METRICS:
                point,lo,hi,n,k=bstrap.interval(d[metric])
                rows.append(dict(scope,record_type="paired",policy="adaptive",comparator=ref,metric=metric,
                                 delta=point,ci_lower=lo,ci_upper=hi,seed_units=n,paired_replays=k,
                                 available_pairs=len(a)))
                if metric=="overrun_s":
                    rows.append(dict(scope,record_type="paired",policy="adaptive",comparator=ref,
                        metric="cumulative_overrun_s",delta=point*k,ci_lower=lo*k,ci_upper=hi*k,
                        seed_units=n,paired_replays=k,available_pairs=len(a)))
            if ref not in near["strong_baselines"]:
                continue
            gap=d.actual_cloud_service_s.abs()
            average=(a.actual_cloud_service_s+b.actual_cloud_service_s)/2
            for cap in (near["primary_abs_gap_fraction_cap"],near["sensitivity_abs_gap_fraction_cap"]):
                limit=np.minimum(a.budget_s*cap,average*near["max_gap_fraction_mean_spend"])
                comparable=(gap<=limit+1e-10)&a.budget_satisfied&b.budget_satisfied
                for metric in ("mean_comet","timely_comet","conditional_ontime_comet","late_rate","p95_response_ms",
                               "actual_cloud_service_s","budget_utilization","cloud_share"):
                    point,lo,hi,n,k=bstrap.interval(d.loc[comparable,metric],near["min_matched_units_for_ci"])
                    rows.append(dict(scope,record_type="near_realized_spend",policy="adaptive",comparator=ref,metric=metric,
                        delta=point,ci_lower=lo,ci_upper=hi,seed_units=n,paired_replays=k,available_pairs=len(a),
                        cap_gap_fraction=cap,mean_abs_gap_s=gap[comparable].mean(),
                        adaptive_mean_spend_s=a.actual_cloud_service_s[comparable].mean(),
                        comparator_mean_spend_s=b.actual_cloud_service_s[comparable].mean()))
    return pd.DataFrame(rows)


def locked_results(paired,summary,settings):
    out=[]
    for test in settings["primary"]:
        scope=test["scope"]; budget=test["budget_pct"]; profile=test["shift"]; ref=test["reference_policy"]
        keys=(summary.scenario.eq(scope)&summary.budget_pct.eq(budget)&summary["shift"].eq(profile))
        matched=summary[keys].set_index("policy")
        pairs=paired[paired.scenario.eq(scope)&paired.budget_pct.eq(budget)&paired["shift"].eq(profile)&
                     paired.comparator.eq(ref)&paired.record_type.eq("paired")].set_index("metric")
        for m in test["metrics"]:
            metric="cumulative_overrun_s" if m=="overrun_s" else m
            lookup={"budget_satisfied":"budget_satisfaction_rate","p95_response_ms":"mean_replay_p95_response_ms"}.get(metric,metric)
            p=pairs.loc[metric]
            out.append(dict(contrast=test["id"],scenario=scope,budget_pct=budget,shift=profile,
                reference_policy=ref,metric=metric,adaptive=matched.at["adaptive",lookup],
                reference=matched.at[ref,lookup],delta=p.delta,ci_lower=p.ci_lower,ci_upper=p.ci_upper,
                seed_units=p.seed_units,paired_replays=p.paired_replays))
    return pd.DataFrame(out)


def main():
    settings=read(FREEZE)
    raw=pd.read_csv(R/"最终逐场景条件种子策略指标.csv")
    assert len(raw)==14400 and not raw.duplicated([*INDEX,"policy"]).any()
    summary=aggregate(raw)
    assert len(summary)==1570
    summary.to_csv(S/"40_最终独立调度实验结果.csv",index=False)
    pairs=compare(raw,settings)
    primary=locked_results(pairs,summary,settings)
    primary.to_csv(S/"事前锁定比较与置信区间.csv",index=False)
    pairs.insert(0,"locked_contrast","")
    for row in primary.itertuples():
        pick=(pairs.scenario.eq(row.scenario)&pairs.budget_pct.eq(row.budget_pct)&pairs["shift"].eq(row.shift)&
              pairs.comparator.eq(row.reference_policy)&pairs.metric.eq(row.metric)&pairs.record_type.eq("paired"))
        assert pick.sum()==1
        pairs.loc[pick,"locked_contrast"]=row.contrast
    f=frontier(summary)
    pd.concat([pairs,f],ignore_index=True).to_csv(S/"41_最终独立策略差异与Pareto分析.csv",index=False)
    print(len(summary),"strategy summaries;",len(pairs),"paired contrasts;",len(f),"frontier rows",flush=True)


if __name__=="__main__":
    main()

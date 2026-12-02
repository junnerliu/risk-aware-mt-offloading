"""Apply the original Table 11 and Section 5.8 estimators to three replay traces."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from replay49 import HERE, ROOT, RUNS
from setup7b import FREEZE, R, S, read, POLICIES
from analyze7b import INDEX, METRICS, SCOPE, SeedBootstrap, aggregate, compare, frontier, locked_results

TRACES = {"Clean Primary":HERE/"Batch_1"/RUNS, "Clean Repro":HERE/"Batch_2"/RUNS, "Historical Contended":R/RUNS}
KEYS = [*INDEX,"policy"]
ALL_METRICS = [*METRICS,"cumulative_overrun_s"]
LOOKUP = {"budget_satisfied":"budget_satisfaction_rate","overrun_s":"mean_overrun_s",
          "p95_response_ms":"mean_replay_p95_response_ms","decision_overhead_p95_ms":"mean_replay_decision_overhead_p95_ms",
          "ontime_n":"mean_ontime_count"}
RATES = {"late_rate","budget_satisfied","budget_utilization","cloud_share"}
UNIT = {"mean_comet":"COMET","timely_comet":"COMET","conditional_ontime_comet":"COMET",
        "p95_response_ms":"s","mean_response_ms":"ms","decision_overhead_mean_ms":"ms","decision_overhead_p95_ms":"ms",
        "overrun_s":"s","cumulative_overrun_s":"s","actual_cloud_service_s":"s","ontime_n":"tasks/replay"}


def save(frame, name):
    frame.to_csv(HERE/name,index=False)


def at(frame, rule):
    return frame[frame.scenario.eq(rule["scope"])&frame.budget_pct.eq(rule["budget_pct"])&frame["shift"].eq(rule["shift"])]


def main_table(paired, summary, settings):
    rows = []
    locked = locked_results(paired,summary,settings)
    for test in settings["primary"]:
        ref = test["reference_policy"]
        loc = at(summary,test).set_index("policy")
        pair = at(paired,test)
        pair = pair[pair.comparator.eq(ref)&pair.record_type.eq("paired")].set_index("metric")
        locked_order = ["cumulative_overrun_s" if m=="overrun_s" else m for m in test["metrics"]]
        for m in locked_order+[m for m in ALL_METRICS if m not in locked_order]:
            p = pair.loc[m]
            a = loc.at["adaptive", LOOKUP.get(m,m)]
            b = loc.at[ref, LOOKUP.get(m,m)]
            if m in locked_order:
                original = locked[locked.contrast.eq(test["id"])&locked.metric.eq(m)].iloc[0]
                np.testing.assert_allclose([a,b,p.delta,p.ci_lower,p.ci_upper],
                                           original[["adaptive","reference","delta","ci_lower","ci_upper"]].to_numpy(float))
            rate = m in RATES
            scale = 100 if rate else .001 if m=="p95_response_ms" else 1
            rows.append(dict(contrast=test["id"],scenario=test["scope"],budget_pct=test["budget_pct"],shift=test["shift"],
                policy="adaptive",comparator=ref,metric=m,locked_table11_endpoint=m in locked_order,
                value_unit="%" if rate else UNIT[m],difference_unit="percentage points" if rate else UNIT[m],
                adaptive=a*scale,comparator_value=b*scale,delta=p.delta*scale,
                ci_lower=p.ci_lower*scale,ci_upper=p.ci_upper*scale,seed_units=p.seed_units,paired_replays=p.paired_replays,
                available_pairs=p.available_pairs,adaptive_budget_satisfied_replays=loc.at["adaptive","budget_satisfied_replays"],
                comparator_budget_satisfied_replays=loc.at[ref,"budget_satisfied_replays"],
                adaptive_ontime_tasks=loc.at["adaptive","total_ontime_tasks"],comparator_ontime_tasks=loc.at[ref,"total_ontime_tasks"]))
    return pd.DataFrame(rows)


def pareto_counts(f):
    cond = f[f.scenario.ne("ALL_SCENES")]
    assert len(cond)==1440 and cond.groupby("policy").size().eq(144).all()
    result = cond.groupby("policy").agg(conditions=("scenario","size"),
        feasible_conditions=("all_runs_budget_feasible","sum"),pareto_feasible_conditions=("pareto_budget_feasible","sum"),
        pareto_unrestricted_conditions=("pareto_all","sum")).reindex(POLICIES).reset_index()
    return result


def load_trace(name, path, settings):
    raw = pd.read_csv(path)
    assert len(raw)==14400 and raw.n.eq(414).all() and not raw.duplicated(KEYS).any()
    assert raw.groupby(SCOPE).size().eq(100).all()
    assert set(raw.seed)==set(range(47061,47071)) and set(raw.policy)==set(POLICIES)
    assert raw.budget_satisfied.eq(raw.overrun_s.le(1e-10)).all()
    assert raw.conditional_ontime_comet.notna().eq(raw.ontime_n.gt(0)).all()
    summary = aggregate(raw)
    pairs = compare(raw,settings)
    f = frontier(summary)
    table = main_table(pairs,summary,settings)
    return dict(raw=raw,summary=summary,pairs=pairs,frontier=f,counts=pareto_counts(f),table=table)


def verify_historical(archive, settings):
    expected = pd.read_csv(S/"事前锁定比较与置信区间.csv")
    direct = locked_results(archive["pairs"],archive["summary"],settings)
    pd.testing.assert_frame_equal(direct,expected,rtol=0,atol=1e-11)
    compar = pd.read_csv(S/"41_最终独立策略差异与Pareto分析.csv",low_memory=False)
    for name,k,columns in [
        ("near_realized_spend",archive["pairs"],["delta","ci_lower","ci_upper","paired_replays","seed_units"]),
        ("pareto",archive["frontier"],["all_runs_budget_feasible","pareto_budget_feasible","pareto_all"])
    ]:
        other = compar[compar.record_type.eq(name)]
        local = k[k.record_type.eq(name)]
        assert len(other)==len(local)
        for c in columns:
            if name=="pareto":
                np.testing.assert_array_equal(other[c].astype(bool),local[c].astype(bool))
            else:
                np.testing.assert_allclose(other[c].astype(float),local[c].astype(float),rtol=0,atol=1e-11)
    expected_counts = {"adaptive":105,"fixed80":43,"fixed85":62,"fixed90":74,"fixed95":101,"all_edge":144}
    actual = archive["counts"].set_index("policy").pareto_feasible_conditions
    assert all(actual[k]==v for k,v in expected_counts.items())


def matched_tests(artefacts, settings):
    rows = []
    for test in settings["primary"]:
        q = at(artefacts["pairs"],test)
        q = q[q.record_type.eq("near_realized_spend")&q.comparator.eq(test["reference_policy"])].copy()
        q.insert(0,"contrast",test["id"])
        rows.append(q)
    return pd.concat(rows,ignore_index=True)


def build_dual(all_data, settings):
    parts = []
    for trace, a in all_data.items():
        tab=a["table"].assign(record_type="table11")
        match=matched_tests(a,settings).rename(columns={"adaptive_mean_spend_s":"matched_adaptive_spend_s"})
        counts=a["counts"].assign(record_type="pareto_frontier_count",metric="pareto_feasible_conditions")
        parts.append(pd.concat([tab,match,counts],ignore_index=True).assign(trace=trace))
    tidy=pd.concat(parts,ignore_index=True)
    keys=["record_type","contrast","scenario","budget_pct","shift","policy","comparator","metric","cap_gap_fraction"]
    data=["adaptive","comparator_value","delta","ci_lower","ci_upper","seed_units","paired_replays",
          "matched_adaptive_spend_s","comparator_mean_spend_s","mean_abs_gap_s","pareto_feasible_conditions","feasible_conditions",
          "pareto_unrestricted_conditions","conditions","adaptive_budget_satisfied_replays",
          "comparator_budget_satisfied_replays","adaptive_ontime_tasks","comparator_ontime_tasks"]
    assert not tidy.duplicated([*keys,"trace"]).any()
    tables = []
    for trace,g in tidy.groupby("trace",sort=False):
        set_columns=g.set_index(keys)[data]
        set_columns.columns=[trace+" | "+k for k in set_columns.columns]
        tables.append(set_columns)
    joined=pd.concat(tables,axis=1).reset_index()
    metadata=tidy[tidy.trace.eq("Clean Primary")][keys+["value_unit","difference_unit","locked_table11_endpoint"]]
    return joined.merge(metadata,on=keys,how="left",validate="one_to_one")


def interval_direction(lo,hi):
    if not np.isfinite(lo) or not np.isfinite(hi):
        return "not_available"
    if lo>0:
        return "positive"
    if hi<0:
        return "negative"
    return "includes_zero"


def compare_repeats(primary, repro, settings):
    bootstrap=SeedBootstrap(settings["comparisons"])
    rows=[]
    for test in settings["primary"]:
        ref=test["reference_policy"]
        key=test["id"]
        first=primary["table"].query("contrast==@key").set_index("metric")
        second=repro["table"].query("contrast==@key").set_index("metric")
        d=[]
        for x in (primary,repro):
            raw=x["raw"]
            raw=raw[raw.budget_pct.eq(test["budget_pct"])&raw["shift"].eq(test["shift"])] if test["scope"]=="ALL_SCENES" else at(raw,test)
            ad=raw[raw.policy.eq("adaptive")].set_index(INDEX).sort_index()
            base=raw[raw.policy.eq(ref)].set_index(INDEX).reindex(ad.index)
            d.append(ad[list(METRICS)].astype(float)-base[list(METRICS)].astype(float))
        assert d[0].index.equals(d[1].index) and len(d[0])==int(first.available_pairs.iat[0])
        delta=d[1]-d[0]
        for m,m1 in first.iterrows():
            m2=second.loc[m]
            var="overrun_s" if m=="cumulative_overrun_s" else m
            value,lo,hi,n,k=bootstrap.interval(delta[var])
            scale=100 if m in RATES else .001 if m=="p95_response_ms" else 1
            if m=="cumulative_overrun_s":
                scale*=len(delta)
            # Conditional on-time COMET can have different nonmissing pairs in each trace.
            if m!="conditional_ontime_comet":
                np.testing.assert_allclose(value*scale,m2.delta-m1.delta,rtol=0,atol=1e-10)
            flag1=interval_direction(m1.ci_lower,m1.ci_upper)
            flag2=interval_direction(m2.ci_lower,m2.ci_upper)
            rows.append(dict(record_type="table11_repeatability",contrast=key,policy="adaptive",comparator=ref,
                metric=m,unit=m1.difference_unit,locked_table11_endpoint=m1.locked_table11_endpoint,primary_delta=m1.delta,
                primary_ci_lower=m1.ci_lower,primary_ci_upper=m1.ci_upper,repro_delta=m2.delta,repro_ci_lower=m2.ci_lower,
                repro_ci_upper=m2.ci_upper,repro_minus_primary_effect=m2.delta-m1.delta,
                shared_pair_difference_of_effects=value*scale,paired_effect_difference_ci_lower=lo*scale,
                paired_effect_difference_ci_upper=hi*scale,common_seed_units=n,common_pairs=k,
                primary_ci_direction=flag1,repro_ci_direction=flag2,same_ci_direction=flag1==flag2))
    a=matched_tests(primary,settings)
    b=matched_tests(repro,settings)
    ids=["contrast","scenario","budget_pct","shift","comparator","metric","cap_gap_fraction"]
    for x in a.merge(b,on=ids,validate="one_to_one",suffixes=("_p","_r")).itertuples():
        rows.append(dict(record_type="matched_spend_repeatability",contrast=x.contrast,policy="adaptive",
            comparator=x.comparator,metric=x.metric,cap_gap_fraction=x.cap_gap_fraction,primary_delta=x.delta_p,
            primary_ci_lower=x.ci_lower_p,primary_ci_upper=x.ci_upper_p,repro_delta=x.delta_r,repro_ci_lower=x.ci_lower_r,
            repro_ci_upper=x.ci_upper_r,repro_minus_primary_effect=x.delta_r-x.delta_p,
            primary_pairs=x.paired_replays_p,repro_pairs=x.paired_replays_r))
    return rows


def compare_frontiers(primary,repro):
    keys=[*SCOPE,"policy"]
    a=primary["frontier"].query("scenario!='ALL_SCENES'").set_index(keys).pareto_budget_feasible.sort_index()
    b=repro["frontier"].query("scenario!='ALL_SCENES'").set_index(keys).pareto_budget_feasible.sort_index()
    assert a.index.equals(b.index)
    by=pd.DataFrame(dict(primary=a,repro=b,both=a&b,primary_only=a&~b,repro_only=b&~a,same=a.eq(b)))
    rows=[]
    for policy,g in by.groupby(level="policy"):
        count=g.sum()
        rows.append(dict(record_type="pareto_repeatability",policy=policy,metric="pareto_feasible_conditions",
            primary_delta=count["primary"],repro_delta=count["repro"],repro_minus_primary_effect=count["repro"]-count["primary"],
            in_both=int(count.both),only_primary=int(count.primary_only),only_repro=int(count.repro_only),
            unchanged_membership=int(count.same),conditions=len(g)))
    return rows


def main():
    design=read(FREEZE)
    data={name:load_trace(name,path,design) for name,path in TRACES.items()}
    primary,repro,historical=data.values()
    verify_historical(historical,design)
    save(primary["table"],"Clean_Primary_Table11.csv")
    stress=primary["pairs"].query("record_type=='paired' and scenario=='ALL_SCENES' and budget_pct != 0")
    full=pd.concat([primary["summary"].assign(record_type="policy_summary"),stress.assign(record_type="pooled_stress_paired")],
                   ignore_index=True)
    save(full,"Clean_Primary_FullGrid_Summary.csv")
    matched=primary["pairs"].query("record_type=='near_realized_spend'")
    f=primary["frontier"]
    save(pd.concat([matched,f,primary["counts"].assign(record_type="frontier_counts")],ignore_index=True),
         "Clean_Primary_Matched_Spend_and_Pareto.csv")
    save(build_dual(data,design),"Dual_Trace_Summary.csv")
    rows=compare_repeats(primary,repro,design)+compare_frontiers(primary,repro)
    save(pd.DataFrame(rows),"Clean_Repeatability_Check.csv")
    print("Verified manuscript reference. Per trace:",[(k,len(v["raw"]),len(v["summary"]),len(v["pairs"])) for k,v in data.items()],
          "Table11",len(primary["table"]),"matched and frontiers",len(matched),len(f),flush=True)


if __name__=="__main__":
    main()

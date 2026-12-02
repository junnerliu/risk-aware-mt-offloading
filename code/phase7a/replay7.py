"""Extend the phase-six causal replay with risk ablations and controlled service shifts."""
import argparse
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import gzip
import heapq
from itertools import count, product
import json
from time import perf_counter_ns

import numpy as np
import pandas as pd
from scipy.special import ndtri

from design7 import ABLATIONS, BUDGETS, DESIGN, POLICIES, R, ROOT, SHIFTS
from inputs6 import R as R6, S as S6, TIERS, common, sha, store, validation_inputs
from sim6 import Decision, Node, Pending, Risk, choose as choose6, trace

Shadow = namedtuple("Shadow", "deadline queue budget ewma naked_cloud_response flip_mask margin_mask q_mask")
Phase = namedtuple("Phase", "ti work started finished response")
LOG_FIELDS = ("budget_pct","shift","seed","policy","order","id","repeat","tier","comet",
    "decision_at_s","issue_s","arrived_at_node_s","service_start_s","service_finish_s","response_at_s",
    "response_s","actual_core_s","cloud_pred_s","selected_pred_s","q","cloud_margin_s",
    "budget_charged_s","budget_reserved_s","new_reservation_s","estimated_cloud_s","reason","late",
    "prep_s","cpu_s","p_deadline","p_queue","p_budget","ewma_excess","naked_cloud_response_s",
    "shadow_flip_mask","shadow_margin_mask","shadow_q_mask")
SHADOW_BITS = {name:1 << bit for bit,name in enumerate(ABLATIONS)}
DUMMY = Shadow(0.,0.,0.,0.,0.,0,0,0)
ENV = None


class ReplayRisk(Risk):
    """Cache the sorted observed window until its contents change."""
    def __init__(self, prior, rules):
        super().__init__(prior, rules)
        self.sorted_history = ()

    def observe(self, residual, margin):
        super().observe(residual, margin)
        self.sorted_history = None

    def guard(self, q, adaptive):
        base = self.quantile(self.dev, q)
        if not adaptive or not self.history:
            return max(0., base)
        if self.sorted_history is None:
            self.sorted_history = sorted(self.history)
        weight = len(self.history)/(len(self.history)+self.rules["shrink"])
        return max(0., (1-weight)*base+weight*self.quantile(self.sorted_history,q))


def cloud_duration(base, start, profile, cuts):
    """Integrate normalized work at the load multiplier prevailing on the service clock."""
    if not isinstance(profile, list):
        return base * profile
    now = start
    seconds = 0.
    for until, multiplier in zip(cuts, profile, strict=False):
        if now >= until:
            continue
        part = (until-now)/multiplier
        if base <= part:
            return seconds + base*multiplier
        base -= part
        seconds += until-now
        now = until
    return seconds+base*profile[-1]


def variant_choice(policy,fc,now,a_time,network,random_score,nodes,risks,budget,used,claimed,
                   index,n,scene,cfg,cpu,shadow):
    if policy in ("all_edge","all_cloud","random","gain"):
        return choose6(policy,fc,now,a_time,network,random_score,nodes,risks,budget,used,claimed,
                       index,n,scene,cfg,cpu), DUMMY

    x=cfg["risk"]
    edge,cloud=nodes["edge"],nodes["cloud"]
    available=budget-used-claimed
    deadline=cfg["deadline_s"]
    edge_rtt=cfg["loopback_seconds"]["edge"]
    cloud_rtt=network+cfg["loopback_seconds"]["cloud"]
    c_ready=now+cpu+cloud_rtt/2
    e_ready=now+cpu+edge_rtt/2
    naked=now-a_time+cpu+cloud_rtt+fc.cloud
    if policy in ABLATIONS or policy.startswith("adaptive"):
        w0=cloud.predicted_wait(now,c_ready,0.)
        slack=a_time+deadline-now-cpu-cloud_rtt-w0
        p_deadline=min(1.,max(0.,1-slack/max(fc.cloud,.001)))
        p_queue=min(1.,w0/x["queue_norm_s"])
        pacing=(used+claimed)/budget-index/n
        p_budget=min(1.,x["pace_multiplier"]*max(0.,pacing)+
                     max(0.,x["budget_floor"]-available/budget)/x["budget_floor"])
        p_residual=max(0.,risks["cloud"].ewma-x["violation_target"])
        diag=Shadow(p_deadline,p_queue,p_budget,p_residual,naked+w0,0,0,0)
    else:
        diag=DUMMY

    def settings(mode):
        if mode.startswith("fixed"):
            return float(mode[-2:])/100, False
        if mode=="queue_cost":
            return 0., False
        live=mode!="no_history"
        if mode=="no_dynamic":
            return x["base_q"],live
        p=max(diag.deadline if mode!="no_deadline" else 0.,
              diag.queue if mode!="no_queue" else 0.,
              diag.budget if mode!="no_budget" else 0.)
        q=x["base_q"]+x["pressure_range"]*p+x["violation_gain"]*(diag.ewma if live else 0.)
        return min(x["max_q"],max(x["min_q"],q)),live

    def gate(q,live):
        cloud_pad=risks["cloud"].guard(q,live) if q else 0.
        edge_pad=risks["edge"].guard(q,live) if q else 0.
        net_pad=float(ndtri(q))*scene["rtt_jitter_s"] if q else 0.
        wait=cloud.predicted_wait(now,c_ready,cloud_pad)
        total=now-a_time+cpu+cloud_rtt+wait+fc.cloud+cloud_pad+net_pad
        edge_total=now-a_time+cpu+edge_rtt+edge.predicted_wait(now,e_ready,edge_pad)+fc.edge+edge_pad
        meets_rank=fc.gain>0 and (fc.gain/max(fc.cloud,.001)>=cfg["ratio_floor"] or edge_total>deadline)
        permitted=(fc.cloud+cloud_pad<=available+1e-12 and total<=deadline and meets_rank)
        reason=("cloud admitted" if permitted else "budget" if fc.cloud+cloud_pad>available+1e-12
                else "deadline" if total>deadline else "quality per second")
        return Decision("cloud" if permitted else "edge",cloud_pad,q,net_pad,wait,total,reason)

    setting=settings(policy)
    chosen=gate(*setting)
    if shadow and policy=="adaptive":
        flip=margin=level=0
        for mode,bit in SHADOW_BITS.items():
            candidate=settings(mode)
            if candidate==setting:
                continue
            alt=gate(*candidate)
            if alt.tier!=chosen.tier:
                flip |= bit
            if abs(alt.margin-chosen.margin)>1e-12:
                margin |= bit
            if abs(alt.level-chosen.level)>1e-12:
                level |= bit
        diag=diag._replace(flip_mask=flip,margin_mask=margin,q_mask=level)
    return chosen,diag


def replay(arrivals,a_features,scene,cfg,prior,policy,cpu,budget,profile,cuts,log=True,
           shadows=True,profile_cpu=False):
    n=len(arrivals)
    nodes={tier:Node() for tier in TIERS}
    risks={tier:ReplayRisk(prior[tier],cfg["risk"]) for tier in TIERS}
    ledger={}
    claimed=used=controller_free=0.
    scheduled=[]
    ticket=count()
    jobs=[]
    choices=[]
    times=[]

    def push(at,event,i):
        heapq.heappush(scheduled,(at,next(ticket),event,i))

    def start(i,t):
        job=jobs[i]
        node=nodes[job[0]]
        node.active=i
        node.pending[i].started=t
        phase=job[1]
        actual=cloud_duration(phase.work,t,profile,cuts) if job[0]=="cloud" else phase.work
        job[1]=Phase(phase.ti,actual,t,t+actual,0.)
        push(t+actual,"complete",i)

    def process(until):
        nonlocal claimed,used
        while scheduled and scheduled[0][0]<=until:
            at,_,event,i=heapq.heappop(scheduled)
            tier,phase,down,selected_pred,selected_margin=jobs[i]
            node=nodes[tier]
            if event=="ready":
                node.pending[i].arrived=True
                node.queue.append(i)
                if node.active is None:
                    start(node.queue.popleft(),at)
            elif event=="complete":
                assert node.active==i
                node.active=None
                node.pending.pop(i)
                push(at+down,"response",i)
                if node.queue:
                    start(node.queue.popleft(),at)
            else:
                jobs[i][1]=phase._replace(response=at)
                risks[tier].observe(phase.work-selected_pred,selected_margin)
                if tier=="cloud":
                    claimed-=ledger.pop(i)
                    used+=phase.work

    for i,a in enumerate(arrivals):
        fc=a.forecast
        if policy=="random":
            fc=a_features[fc.id][0]
        elif policy=="adaptive_source":
            fc=a_features[fc.id][1]
        if policy.startswith("all_"):
            prep=0.
        elif policy in ("random","adaptive_source"):
            prep=fc.feature_a
        else:
            prep=fc.feature_c
        start_ctl=max(a.time,controller_free)
        now=start_ctl+prep
        process(now)
        old_used,old_claimed=used,claimed
        if profile_cpu:
            t0=perf_counter_ns()
        d,diag=variant_choice(policy,fc,now,a.time,a.network_signal,a.random_score,nodes,risks,
                  budget,used,claimed,i,n,scene,cfg,cpu,shadows)
        if profile_cpu:
            times.append(perf_counter_ns()-t0)
        issue=now+cpu
        controller_free=issue
        cloud=d.tier=="cloud"
        pred=fc.cloud if cloud else fc.edge
        work=a.cloud_time if cloud else a.edge_time
        quality=a.cloud_quality if cloud else a.edge_quality
        half=cfg["loopback_seconds"][d.tier]/2
        up,down,up_pred=(half+a.upload,half+a.download,half+a.network_signal/2) if cloud else (half,half,half)
        margin=d.margin if cloud else 0.
        charge=pred+margin if cloud else 0.
        if cloud:
            if policy!="all_cloud":
                assert used+claimed+charge<=budget+1e-8
            ledger[i]=charge
            claimed+=charge
        ready=issue+up
        nodes[d.tier].pending[i]=Pending(pred,issue+up_pred)
        jobs.append([d.tier,Phase(ready,work,0.,0.,0.),down,pred,margin])
        choices.append((now,issue,quality,old_used,old_claimed,charge,prep,d,diag,fc))
        push(ready,"ready",i)
    process(float("inf"))
    assert not ledger and abs(claimed)<1e-8 and all(not x.pending for x in nodes.values())

    rows=[]
    responses=np.empty(n)
    quality_values=np.empty(n)
    late=np.empty(n,dtype=bool)
    costs=np.empty(n)
    qvalues=np.empty(n)
    calls=0
    diagnostics={"accepted_deadline_pressure_positive":0}
    for mode in SHADOW_BITS:
        for observation in ("q_changes","margin_changes","tier_flips","cloud_to_edge","edge_to_cloud"):
            diagnostics[mode+"_"+observation]=0
    for i,(a,job,choice) in enumerate(zip(arrivals,jobs,choices,strict=True)):
        tier,phase,down,pred,margin=job
        now,issue,quality,old_used,old_claimed,charge,prep,d,diag,fc=choice
        assert phase.started>=phase.ti-1e-10 and phase.response>=phase.finished
        response=phase.response-a.time
        close=(issue-a.time)+(phase.ti-issue)+(phase.started-phase.ti)+phase.work+down
        assert abs(close-response)<1e-8
        is_late=response>cfg["deadline_s"]
        cloud=tier=="cloud"
        calls+=cloud
        responses[i]=response
        quality_values[i]=quality
        late[i]=is_late
        costs[i]=prep+cpu
        qvalues[i]=d.level
        if policy=="adaptive":
            diagnostics["accepted_deadline_pressure_positive"]+=bool(cloud and diag.deadline>1e-12)
            for mode,bit in SHADOW_BITS.items():
                diagnostics[mode+"_q_changes"]+=bool(diag.q_mask & bit)
                diagnostics[mode+"_margin_changes"]+=bool(diag.margin_mask & bit)
                if diag.flip_mask & bit:
                    diagnostics[mode+"_tier_flips"]+=1
                    diagnostics[mode+("_cloud_to_edge" if cloud else "_edge_to_cloud")]+=1
        if log:
            rows.append((i,fc.id,a.repeat,tier,quality,now,issue,phase.ti,phase.started,phase.finished,
                         phase.response,response,phase.work,fc.cloud,pred,d.level,d.margin,old_used,old_claimed,
                         charge,d.estimated_response,d.reason,int(is_late),prep,cpu,diag.deadline,diag.queue,
                         diag.budget,diag.ewma,diag.naked_cloud_response,diag.flip_mask,diag.margin_mask,diag.q_mask))
    assert abs(used-sum(j[1].work for j in jobs if j[0]=="cloud"))<1e-8
    summary=dict(n=n,mean_comet=quality_values.mean(),timely_comet=np.where(late,0,quality_values).mean(),
        mean_response_ms=responses.mean()*1000,p95_response_ms=np.quantile(responses,.95)*1000,
        late_rate=late.mean(),budget_s=budget,actual_cloud_service_s=used,budget_utilization=used/budget,
        budget_satisfied=used<=budget+1e-10,overrun_s=max(0.,used-budget),cloud_share=calls/n,
        decision_overhead_mean_ms=costs.mean()*1000,decision_overhead_p95_ms=np.quantile(costs,.95)*1000,
        mean_risk_q=qvalues.mean())
    if profile_cpu:
        summary.update(compute_median_us=np.median(times)/1000,compute_p95_us=np.quantile(times,.95)/1000)
    return summary,rows,diagnostics


def adjust_features(frame, arrivals):
    output={}
    for a in arrivals:
        fc=a.forecast
        row=frame.loc[fc.id]
        non_generative=(row.feature_ns+row.over_HY_A_ns+row.over_OPUS_A_ns)/1e9
        random=replace(fc,edge=max(.001,row.OPUS_A/1000),cloud=max(.001,row.HY_A/1000),feature_a=non_generative)
        source=replace(random,gain=row.gain_A,feature_a=non_generative+row.over_gain_A_ns/1e9)
        output[fc.id]=(random,source)
    assert len(output)==len(arrivals)
    return output


def init():
    global ENV
    design=json.loads(DESIGN.read_text())
    for rel,digest in design["frozen_inputs"].items():
        assert sha(ROOT/rel)==digest,rel
    df,actual,cfg=validation_inputs()
    s_prior=common(R/"dev纯文本折外风险校准.csv")
    c_prior=common(R6/"dev折外动态风险校准.csv")
    priors={"A":{t:s_prior[t].to_numpy() for t in TIERS},
            "C":{t:c_prior[t+"_residual_s"].to_numpy() for t in TIERS}}
    cpu=json.loads((R6/"冻结决策开销.json").read_text())["median_seconds"]
    cpu={**cpu,"fixed85":cpu["fixed90"],**dict.fromkeys((*ABLATIONS,"adaptive_source"),cpu["adaptive"])}
    ENV=(design,df,actual,cfg,priors,cpu)


def run_scene(scene_name):
    design,df,actual,cfg,priors,cpu=ENV
    scene=next(s for s in cfg["scenarios"] if s["name"]==scene_name)
    cuts=[f*cfg["tasks_per_replay"]/scene["lambda_per_s"] for f in design["nonstationary"]["change_fractions"]]
    target=R/"逐任务"/(scene_name+".csv.gz")
    partial=target.with_suffix(".partial")
    result=[]
    diagnostics=[]
    with gzip.open(partial,"wt",encoding="utf-8",compresslevel=2,newline="") as out:
        writer=csv.writer(out)
        writer.writerow(LOG_FIELDS)
        for seed in design["seeds"]:
            arrivals=trace(df,actual,scene,cfg,seed)
            profiles=adjust_features(df,arrivals)
            for pct,shift,policy in product(BUDGETS,SHIFTS,POLICIES):
                scope=dict(scenario=scene_name,budget_pct=pct,shift=shift,seed=seed,policy=policy)
                prior=priors["A" if policy=="adaptive_source" else "C"]
                summary,rows,diag=replay(arrivals,profiles,scene,cfg,prior,policy,cpu[policy],
                                         design["budget_s"][str(pct)],SHIFTS[shift],cuts)
                fields=(pct,shift,seed,policy)
                writer.writerows((*fields,*row) for row in rows)
                result.append(dict(scope,**summary))
                if policy=="adaptive":
                    diagnostics.append(dict(scope,**diag))
    partial.replace(target)
    return result,diagnostics


def check_old(result,cfg):
    old=pd.read_csv(S6/"逐场景逐种子策略指标.csv").set_index(["scenario","seed","policy"]).sort_index()
    same=result[result.budget_pct.eq(20)&result["shift"].eq("original")&result.policy.isin(cfg["policies"])]
    same=same.set_index(["scenario","seed","policy"]).sort_index()
    assert old.index.equals(same.index) and len(same)==1080
    metrics=["mean_comet","timely_comet","mean_response_ms","p95_response_ms","late_rate","budget_s",
             "actual_cloud_service_s","overrun_s","cloud_share","decision_overhead_mean_ms","mean_risk_q"]
    delta=np.max(np.abs(old[metrics].to_numpy()-same[metrics].to_numpy()),axis=0)
    np.testing.assert_allclose(delta,0,rtol=0,atol=1e-8)
    assert old.budget_satisfied.equals(same.budget_satisfied)
    return dict(rows=len(same),max_abs_metric_diff=dict(zip(metrics,delta,strict=True)),
                budget_satisfaction_identical=True)


def check_stress(result,diagnostics,design):
    index=["scenario","budget_pct","shift","seed"]
    a=result[result.policy.eq("adaptive")].set_index(index).sort_index()
    d=result[result.policy.eq("no_deadline")].set_index(index).sort_index()
    metrics=["mean_comet","timely_comet","mean_response_ms","p95_response_ms","late_rate",
             "actual_cloud_service_s","cloud_share","decision_overhead_mean_ms"]
    np.testing.assert_array_equal(a[metrics].to_numpy(),d[metrics].to_numpy())
    assert (diagnostics.accepted_deadline_pressure_positive==0).all()
    assert (diagnostics.no_deadline_tier_flips==0).all()
    test_cloud_work()
    return dict(deadline_ablation_identical_replay_outcomes=len(a),
                deadline_shadow_decisions=int(diagnostics.n.sum()) if "n" in diagnostics else len(diagnostics)*598,
                deadline_pressure_on_admitted=0,deadline_shadow_flips=0,
                scenario_conditions=len(design["scenes"])*len(BUDGETS)*len(SHIFTS),worker_policy_replays=len(result),
                task_decisions=int(result.n.sum()))


def test_cloud_work():
    assert cloud_duration(4.,0.,1.30,[])==5.2
    stages=[1.,2.,4.]
    cuts=[10.,20.]
    assert cloud_duration(5.,0.,stages,cuts)==5.
    assert cloud_duration(5.,8.,stages,cuts)==8.
    assert cloud_duration(10.,8.,stages,cuts)==24.
    assert cloud_duration(4.,20.,stages,cuts)==16.


def write_trace(design,df,actual,cfg):
    rows=[]
    for scene in cfg["scenarios"]:
        for seed in design["seeds"]:
            for order,a in enumerate(trace(df,actual,scene,cfg,seed)):
                rows.append((scene["name"],seed,order,a.forecast.id,a.repeat,a.time,a.network_signal,a.upload,
                             a.download,a.random_score,a.edge_time,a.cloud_time,a.edge_quality,a.cloud_quality))
    columns=("scenario","seed","order","id","repeat","arrival_s","signal_s","cloud_upload_s","cloud_download_s",
             "random_score","base_edge_s","base_cloud_s","edge_comet","cloud_comet")
    pd.DataFrame(rows,columns=columns).to_csv(R/"共同任务网络与真实推理底表.csv.gz",index=False)


def main(workers):
    init()
    design,df,actual,cfg,priors,cpu=ENV
    test_cloud_work()
    write_trace(design,df,actual,cfg)
    results=[]
    diagnostics=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=init) as pool:
        for name,(entries,diag) in zip(design["scenes"],pool.map(run_scene,design["scenes"]),strict=True):
            results.extend(entries)
            diagnostics.extend(diag)
            print(name,len(entries),"replays completed",flush=True)
    frame=pd.DataFrame(results)
    checks=check_old(frame,cfg)
    diagframe=pd.DataFrame(diagnostics)
    stress=check_stress(frame,diagframe,design)
    frame.to_csv(R/"逐场景条件种子策略指标.csv",index=False)
    diagframe.to_csv(R/"同状态反事实与风险触发统计.csv",index=False)
    store(R/"回放审计.json",dict(stage6=checks,stage7=stress,design_sha256=sha(DESIGN)))
    print("verified",stress,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=6)
    main(parser.parse_args().workers)

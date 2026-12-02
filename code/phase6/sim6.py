"""Causal two-FIFO replay. Policy inputs contain no unobserved service or quality outcomes."""
import argparse
from collections import deque
from dataclasses import dataclass
import gzip
import csv
import heapq
from itertools import count
import json
from time import perf_counter_ns

import numpy as np
import pandas as pd
from scipy.special import ndtri

from inputs6 import R,S,SEEDS,TIERS,POLICIES,common,store,sha,validation_inputs

@dataclass(frozen=True,slots=True)
class Forecast:
    id:str
    gain:float
    edge:float
    cloud:float
    feature_a:float
    feature_c:float
    url:str

@dataclass(frozen=True,slots=True)
class Arrival:
    time:float
    network_signal:float
    upload:float
    download:float
    random_score:float
    repeat:int
    edge_time:float
    cloud_time:float
    edge_quality:float
    cloud_quality:float
    forecast:Forecast

class Risk:
    def __init__(self,dev,rules):
        self.dev=np.sort(dev)
        self.history=deque(maxlen=rules["window"])
        self.rules=rules
        self.ewma=rules["violation_target"]
    @staticmethod
    def quantile(sorted_values,q):
        return float(sorted_values[min(len(sorted_values)-1,int(np.ceil(q*len(sorted_values)))-1)])
    def guard(self,q,adaptive):
        base=self.quantile(self.dev,q)
        if not adaptive or not self.history:
            return max(0.,base)
        recent=sorted(self.history)
        w=len(recent)/(len(recent)+self.rules["shrink"])
        return max(0.,(1-w)*base+w*self.quantile(recent,q))
    def observe(self,residual,original_margin):
        self.history.append(residual)
        a=self.rules["ewma"]
        self.ewma=(1-a)*self.ewma+a*float(residual>original_margin)

@dataclass(slots=True)
class Pending:
    pred:float
    expected_ready:float
    arrived:bool=False
    started:float|None=None

class Node:
    def __init__(self):
        self.pending={}
        self.queue=deque()
        self.active=None
    def predicted_wait(self,now,ready,margin):
        avail=now
        if self.active is not None:
            x=self.pending[self.active]
            avail=now+max(.001,x.pred+margin-(now-x.started))
        for i in self.queue:
            avail+=self.pending[i].pred+margin
        future=sorted((max(now,p.expected_ready),i) for i,p in self.pending.items() if not p.arrived)
        for estimated,i in future:
            if estimated<=ready:
                avail=max(avail,estimated)+self.pending[i].pred+margin
        return max(0.,avail-ready)

@dataclass(frozen=True,slots=True)
class Decision:
    tier:str
    margin:float=0.
    level:float=0.
    net_guard:float=0.
    queue_wait:float=0.
    estimated_response:float=0.
    reason:str=""

def choose(policy,req,now,arrival_time,network,score,observed_nodes,risks,
           budget,used,claimed,index,n,scenario,config,compute_s):
    """Read only acknowledged queue state, forecasts, declared budget and past residual summaries."""
    available=budget-used-claimed
    if policy=="all_edge":
        return Decision("edge",reason="fixed edge")
    if policy=="all_cloud":
        return Decision("cloud",reason="fixed cloud")
    if policy in ("random","gain"):
        allowed=score<config["random_probability"] if policy=="random" else req.gain>=config["gain_cutoff"]
        if allowed and req.cloud<=available:
            return Decision("cloud",reason="simple policy")
        return Decision("edge",reason="priority or reservation")
    adaptation=(policy=="adaptive")
    q=float(policy[-2:])/100 if policy.startswith("fixed") else 0.
    x=config["risk"]
    e,c=observed_nodes["edge"],observed_nodes["cloud"]
    edge_rtt=config["loopback_seconds"]["edge"]
    cloud_rtt=network+config["loopback_seconds"]["cloud"]
    c_ready=now+compute_s+cloud_rtt/2
    e_ready=now+compute_s+edge_rtt/2
    if adaptation:
        wait=c.predicted_wait(now,c_ready,0.)
        slack=arrival_time+config["deadline_s"]-now-compute_s-cloud_rtt-wait
        deadline_pressure=float(np.clip(1-slack/max(req.cloud,.001),0,1))
        queue_pressure=min(1.,wait/x["queue_norm_s"])
        pacing=(used+claimed)/budget-index/n
        budget_pressure=min(1.,x["pace_multiplier"]*max(0.,pacing)+
                            max(0.,x["budget_floor"]-available/budget)/x["budget_floor"])
        recent=max(0.,risks["cloud"].ewma-x["violation_target"])
        q=float(np.clip(x["base_q"]+x["pressure_range"]*max(deadline_pressure,queue_pressure,budget_pressure)
                        +x["violation_gain"]*recent,x["min_q"],x["max_q"]))
    cloud_pad=risks["cloud"].guard(q,adaptation) if q else 0.
    edge_pad=risks["edge"].guard(q,adaptation) if q else 0.
    net_pad=float(ndtri(q))*scenario["rtt_jitter_s"] if q else 0.
    wait=c.predicted_wait(now,c_ready,cloud_pad)
    total=now-arrival_time+compute_s+cloud_rtt+wait+req.cloud+cloud_pad+net_pad
    edge_total=now-arrival_time+compute_s+edge_rtt+e.predicted_wait(now,e_ready,edge_pad)+req.edge+edge_pad
    meets_rank=req.gain>0 and (req.gain/max(req.cloud,.001)>=config["ratio_floor"] or
                                edge_total>config["deadline_s"])
    permitted=(req.cloud+cloud_pad<=available+1e-12 and total<=config["deadline_s"] and meets_rank)
    reason="cloud admitted" if permitted else ("budget" if req.cloud+cloud_pad>available+1e-12 else
                        "deadline" if total>config["deadline_s"] else "quality per second")
    return Decision("cloud" if permitted else "edge",cloud_pad,q,net_pad,wait,total,reason)

def generate_times(n,scenario,config,rng):
    lam=scenario["lambda_per_s"]
    if scenario["traffic"]=="poisson":
        return np.cumsum(rng.exponential(1/lam,n))
    high=bool(rng.random()<config["burst_high_fraction"])
    def duration(state):
        return rng.exponential(config[f"burst_{'high' if state else 'low'}_mean_s"])
    now=0; transition=duration(high); out=[]
    while len(out)<n:
        multiplier=config[f"burst_{'high' if high else 'low'}_multiplier"]
        candidate=now+rng.exponential(1/(lam*multiplier))
        if candidate>=transition:
            now=transition
            high=not high
            transition=now+duration(high)
        else:
            out.append(candidate)
            now=candidate
    return np.array(out)

def trace(df,actual,scenario,cfg,seed,scope="eval"):
    # Separate RNG streams keep task order and realized repeats invariant across paired policies.
    perm,clock,net,choice,repeat=[np.random.default_rng(x) for x in np.random.SeedSequence(seed).spawn(5)]
    n=len(df)
    idx=perm.permutation(n)
    times=generate_times(n,scenario,cfg,clock)
    reps=repeat.integers(0,3,n)
    jitter=net.normal(size=(n,2))
    random_scores=choice.random(n)
    high=bool(net.integers(2))
    change=net.uniform(cfg["network_dwell_lower_s"],cfg["network_dwell_upper_s"])
    output=[]
    for order,k in enumerate(idx):
        time=float(times[order])
        while time>=change:
            high=not high
            change+=net.uniform(cfg["network_dwell_lower_s"],cfg["network_dwell_upper_s"])
        center=scenario["rtt_high_s" if high else "rtt_low_s"]
        hidden=np.maximum(.0001,center/2+jitter[order]*scenario["rtt_jitter_s"]/np.sqrt(2))
        row=df.iloc[k]
        feature_a=(row.feature_ns+row.over_HY_A_ns+row.over_OPUS_A_ns)/1e9
        feature_c=(row.feature_ns+row.encoder_ns+row.over_gain_C_ns+row.over_HY_C_ns+row.over_OPUS_C_ns)/1e9
        fc=Forecast(str(row.name),float(row.gain_C),max(.001,float(row.OPUS_C)/1000),
                    max(.001,float(row.HY_C)/1000),float(feature_a),float(feature_c),str(row.url))
        r=int(reps[order])
        output.append(Arrival(time,center,float(hidden[0]),float(hidden[1]),float(random_scores[order]),r+1,
                    actual[("edge","end_to_end_ns")][k,r]/1e9,actual[("cloud","end_to_end_ns")][k,r]/1e9,
                    actual[("edge","comet")][k,r],actual[("cloud","comet")][k,r],fc))
    return output

def simulate(arrivals,df,scenario,config,priors,policy,cpu_table,record=False):
    nodes={t:Node() for t in TIERS}
    risks={t:Risk(priors[t],config["risk"]) for t in TIERS}
    budget=config["cloud_budget_s"]*len(arrivals)/config["tasks_per_replay"]
    ledger={}; claimed=0.; used=0.; controller_free=0.
    queue=[]; next_event=count()
    active={}; elapsed=[]
    n=len(arrivals)

    def push(t,event,i,tier):
        heapq.heappush(queue,(t,next(next_event),event,i,tier))

    def start_service(driver,i,tier,t):
        node=nodes[tier]; node.active=i
        pending=node.pending[i]; pending.started=t
        job=active[i]
        job["server_started_s"]=t
        push(t+job["actual_core_s"],"complete",i,tier)

    def process(until):
        nonlocal claimed,used
        while queue and queue[0][0]<=until:
            t,_,event,i,tier=heapq.heappop(queue)
            node=nodes[tier]
            job=active[i]
            if event=="ready":
                node.pending[i].arrived=True
                node.queue.append(i)
                if node.active is None:
                    start_service(node,node.queue.popleft(),tier,t)
            elif event=="complete":
                assert node.active==i
                node.active=None
                node.pending.pop(i)
                job["server_finished_s"]=t
                push(t+job["return_s"],"response",i,tier)
                if node.queue:
                    start_service(node,node.queue.popleft(),tier,t)
            else:
                job["response_at_s"]=t
                actual=job["actual_core_s"]
                risks[tier].observe(actual-job["tier_pred_s"],job["tier_margin_s"])
                if tier=="cloud":
                    claimed-=ledger.pop(i)
                    used+=actual
    for i,a in enumerate(arrivals):
        fc=a.forecast
        if policy=="random":
            row=df.loc[fc.id]
            fc=Forecast(fc.id,fc.gain,max(.001,row.OPUS_A/1000),max(.001,row.HY_A/1000),fc.feature_a,fc.feature_c,fc.url)
        prep=0. if policy.startswith("all_") else (fc.feature_a if policy=="random" else fc.feature_c)
        decision_start=max(a.time,controller_free)
        now=decision_start+prep
        process(now)
        cpu=cpu_table.get(policy,0.)
        t0=perf_counter_ns()
        d=choose(policy,fc,now,a.time,a.network_signal,a.random_score,nodes,risks,
                 budget,used,claimed,i,n,scenario,config,cpu)
        duration=perf_counter_ns()-t0
        elapsed.append(duration)
        issue=now+cpu
        controller_free=issue
        tier=d.tier
        pred=fc.cloud if tier=="cloud" else fc.edge
        actual=a.cloud_time if tier=="cloud" else a.edge_time
        quality=a.cloud_quality if tier=="cloud" else a.edge_quality
        half=config["loopback_seconds"][tier]/2
        up,down,forecast_up=(half+a.upload,half+a.download,half+a.network_signal/2) if tier=="cloud" else (half,half,half)
        # Budget state here is the state seen by choose; this reservation becomes visible before the next decision.
        charge=pred+d.margin if tier=="cloud" else 0.
        active[i]=dict(order=i,id=fc.id,url=fc.url,arrival_s=a.time,decision_start_s=decision_start,
             decision_at_s=now,issue_s=issue,tier=tier,repeat=a.repeat,comet=quality,pred_gain=fc.gain,
             actual_core_s=actual,tier_pred_s=pred,tier_margin_s=d.margin if tier=="cloud" else 0.,
             risk_q=d.level,network_pad_s=d.net_guard,scenario_rtt_signal_s=a.network_signal,
             upload_s=up,return_s=down,controller_wait_s=decision_start-a.time,
             feature_s=prep,decision_cpu_simulated_s=cpu,decision_cpu_measured_ns=duration,
             budget_charged_before_s=used,budget_reserved_before_s=claimed,new_reservation_s=charge,
             estimated_cloud_wait_s=d.queue_wait,estimated_cloud_response_s=d.estimated_response,
             decision_reason=d.reason,deadline_s=config["deadline_s"])
        if tier=="cloud":
            ledger[i]=charge
            claimed+=charge
        node=nodes[tier]
        ready=issue+up
        node.pending[i]=Pending(pred,issue+forecast_up)
        push(ready,"ready",i,tier)
    process(float("inf"))
    assert not ledger and abs(claimed)<1e-8 and all(not node.pending for node in nodes.values())
    rates={k:[] for k in ("response","quality","timely_quality","queue","decision")}
    for job in active.values():
        response=job["response_at_s"]-job["arrival_s"]
        qwait=job["server_started_s"]-job["issue_s"]-job["upload_s"]
        pieces=job["controller_wait_s"]+job["feature_s"]+job["decision_cpu_simulated_s"]+job["upload_s"]+qwait+job["actual_core_s"]+job["return_s"]
        assert abs(response-pieces)<1e-9 and qwait>=-1e-10
        late=response>config["deadline_s"]
        job.update(response_s=response,queue_wait_s=max(0.,qwait),late=late)
        rates["response"].append(response)
        rates["quality"].append(job["comet"])
        rates["timely_quality"].append(job["comet"] if not late else 0.)
        rates["queue"].append(max(0.,qwait))
        rates["decision"].append(job["feature_s"]+job["decision_cpu_simulated_s"])
    assert abs(used-sum(j["actual_core_s"] for j in active.values() if j["tier"]=="cloud"))<1e-8
    summary=dict(n=n,mean_comet=float(np.mean(rates["quality"])),mean_response_ms=float(np.mean(rates["response"])*1000),
        p95_response_ms=float(np.quantile(rates["response"],.95)*1000),late_rate=float(np.mean(np.asarray(rates["response"])>config["deadline_s"])),
        timely_comet=float(np.mean(rates["timely_quality"])),mean_queue_ms=float(np.mean(rates["queue"])*1000),
        budget_s=budget,actual_cloud_service_s=used,budget_satisfied=used<=budget+1e-10,
        overrun_s=max(0.,used-budget),cloud_share=sum(j["tier"]=="cloud" for j in active.values())/n,
        decision_overhead_mean_ms=float(np.mean(rates["decision"])*1000),
        algorithm_measured_p50_us=float(np.median(elapsed)/1e3),algorithm_measured_p95_us=float(np.quantile(elapsed,.95)/1e3),
        mean_risk_q=float(np.mean([j["risk_q"] for j in active.values()])),
        mean_cloud_margin_ms=float(np.mean([j["tier_margin_s"] for j in active.values() if j["tier"]=="cloud"])*1000)
        if any(j["tier"]=="cloud" for j in active.values()) else 0.)
    return summary,active,elapsed

def calibrate(cfg,priors):
    """Measure policy CPU on dev, using OOF predictions and real dev medians."""
    dev=common(S.parent/"第三阶段"/"13_全量翻译质量与耗时数据.csv")
    dev=dev[dev.direction.eq("en-zh")&dev.split.eq("train")]
    c=common(R/"dev折外动态风险校准.csv").set_index("id")
    measured=common(S.parent/"第四阶段"/"逐任务折外与诊断预测.csv")
    measured=measured[measured.direction.eq("en-zh")&measured.scope.eq("oof")&
                      measured.selected&measured.feature.eq("C")]
    a=measured[measured.model.eq("HY")&measured.metric.eq("comet_mean")].set_index("id")
    ids=np.random.default_rng(46060).choice(c.index.to_numpy(),size=180,replace=False)
    c=c.loc[ids]
    df=pd.DataFrame(index=ids)
    df["gain_C"]=c.gain
    for dest,kind in (("OPUS","edge"),("HY","cloud")):
        df[dest+"_C"]=c[kind]
        df[dest+"_A"]=c[kind]  # timing probe only; not used in evaluation
    df["url"]=a.url.reindex(df.index)
    for col in ("feature_ns","encoder_ns"):
        df[col]=a[col].reindex(df.index)
    df["over_gain_C_ns"]=a.predict_ns.reindex(df.index)
    for dest in ("OPUS","HY"):
        r=measured[measured.model.eq(dest)&measured.metric.eq("end_to_end_ms_median")].set_index("id")
        df[f"over_{dest}_C_ns"]=r.predict_ns.reindex(df.index)
        df[f"over_{dest}_A_ns"]=df[f"over_{dest}_C_ns"]
    actual={}
    for tier,prefix in (("edge","Helsinki"),("cloud","tencent")):
        g=dev[dev.model.str.startswith(prefix)].set_index("id").loc[ids]
        actual[(tier,"end_to_end_ns")]=np.repeat(g.end_to_end_ms_median.to_numpy()[:,None]*1e6,3,axis=1)
        actual[(tier,"comet")]=np.repeat(g.comet_mean.to_numpy()[:,None],3,axis=1)
    scene=next(s for s in cfg["scenarios"] if s["name"]==cfg["primary_case"])
    arr=trace(df,actual,scene,cfg,46060,scope="dev")
    clock={}
    rows=[]
    for name in POLICIES:
        for _ in range(2):
            _,_,out=simulate(arr,df,scene,cfg,priors,name,{})
        cpu=float(np.median(out))/1e9
        clock[name]=cpu
        rows.extend(dict(policy=name,call=i,measured_ns=x) for i,x in enumerate(out))
    pd.DataFrame(rows).to_csv(R/"dev决策开销逐调用.csv",index=False)
    store(R/"冻结决策开销.json",dict(probe_seed=46060,n=len(ids),source_ids=ids.tolist(),
        median_seconds=clock,scope="dev OOF timing probe, second traversal",config_sha256=sha(R/"预定仿真配置.json")))
    return clock

def run(reuse_clock=False):
    cfg=json.loads((R/"预定仿真配置.json").read_text())
    residual=common(R/"dev折外动态风险校准.csv")
    priors={t:residual[t+"_residual_s"].to_numpy() for t in TIERS}
    if reuse_clock:
        saved=json.loads((R/"冻结决策开销.json").read_text())
        assert saved["config_sha256"]==sha(R/"预定仿真配置.json")
        clock=saved["median_seconds"]
    else:
        clock=calibrate(cfg,priors)
    df,actual,cfg=validation_inputs()
    summary=[]
    traces=[]
    with gzip.open(R/"逐任务仿真决策与结果.csv.gz","wt",encoding="utf-8",newline="",compresslevel=3) as out:
        writer=None
        for scene in cfg["scenarios"]:
            for seed in SEEDS:
                arrivals=trace(df,actual,scene,cfg,seed)
                traces.extend(dict(scenario=scene["name"],seed=seed,order=i,id=x.forecast.id,
                   arrival_s=x.time,repeat=x.repeat,network_signal_s=x.network_signal,
                   network_upload_s=x.upload,network_return_s=x.download,random_priority=x.random_score)
                    for i,x in enumerate(arrivals))
                for policy in POLICIES:
                    r,decisions,_=simulate(arrivals,df,scene,cfg,priors,policy,clock)
                    fields=dict(scenario=scene["name"],seed=seed,policy=policy)
                    summary.append(dict(fields,**r))
                    for d in decisions.values():
                        row=dict(fields,**d)
                        if writer is None:
                            writer=csv.DictWriter(out,fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
            print(scene["name"],"complete",flush=True)
    pd.DataFrame(traces).to_csv(R/"共同外生任务与网络轨迹.csv.gz",index=False,compression="gzip")
    pd.DataFrame(summary).to_csv(S/"逐场景逐种子策略指标.csv",index=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-clock",action="store_true",help="Reuse frozen dev decision timings")
    run(reuse_clock=parser.parse_args().reuse_clock)

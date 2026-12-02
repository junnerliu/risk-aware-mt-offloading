"""Verify historical inputs and freeze the development-scaled scenario grid."""
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
R=ROOT/"03_实验结果"/"第六阶段"
S=ROOT/"04_统计分析"/"第六阶段"
F=ROOT/"05_图表"/"第六阶段"
R3=R.parent/"第三阶段"
R4=R.parent/"第四阶段"
R5=R.parent/"第五阶段"
S3=S.parent/"第三阶段"
S4=S.parent/"第四阶段"
S5=S.parent/"第五阶段"
SEEDS=list(range(46061,46071))
TIERS=("edge","cloud")
POLICIES=("all_edge","all_cloud","random","gain","queue_cost","fixed80","fixed90","fixed95","adaptive")

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def store(p,val):
    p.write_text(json.dumps(val,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def utc8():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")

def files():
    inputs={}
    def accept(p,history):
        digest=sha(p)
        assert digest==history[str(p.relative_to(ROOT))],p
        inputs[str(p.relative_to(ROOT))]=digest
        return p
    a3=json.loads((R3/"文件SHA256清单.json").read_text())
    a4=json.loads((R4/"交付SHA256.json").read_text())
    a5=json.loads((R5/"原始数据与交付SHA256.json").read_text())
    for line in (R4/"本地PDF_SHA256.txt").read_text().splitlines():
        expected,rel=line.split(maxsplit=1)
        p=ROOT/rel
        assert sha(p)==expected,p
        inputs[rel]=expected
    devfile=accept(S3/"13_全量翻译质量与耗时数据.csv",a3)
    pred4file=accept(S4/"逐任务折外与诊断预测.csv",a4)
    splitfile=accept(R5/"devtest划分清单.csv",a5)
    forecasts=accept(R5/"冻结模型事前预测.csv",a5)
    observed=accept(S5/"逐重复真实评价.csv",a5)
    accept(R5/"冻结模型与校准.json",a5)
    accept(R5/"编码器语义向量.npy",a5)
    for p in (R/"回环HTTP逐请求实测.csv",R/"回环HTTP运行审计.json"):
        inputs[str(p.relative_to(ROOT))]=sha(p)
    return devfile,pred4file,splitfile,forecasts,observed,inputs

def common(columns):
    return pd.read_csv(columns,dtype={"id":str},low_memory=False)

def make():
    devfile,pred4file,splitfile,_,_,inputs=files()
    dev=common(devfile)
    dev=dev[dev.direction.eq("en-zh")&dev.split.eq("train")]
    profiles={}
    for tier,prefix in (("edge","Helsinki"),("cloud","tencent")):
        t=dev[dev.model.str.startswith(prefix)].end_to_end_ms_median/1000
        assert len(t)==917
        profiles[tier]={k:float(v) for k,v in dict(mean=t.mean(),median=t.median(),p90=t.quantile(.9)).items()}
    oof=common(pred4file)
    c=oof[oof.direction.eq("en-zh") & oof.scope.eq("oof") & oof.selected & oof.feature.eq("C")]
    known={}
    for label,tag,metric in (("gain","HY","comet_mean"),("edge","OPUS","end_to_end_ms_median"),
                             ("cloud","HY","end_to_end_ms_median")):
        frame=c[c.model.eq(tag)&c.metric.eq(metric)].set_index("id").sort_index()
        assert len(frame)==917 and frame.index.is_unique
        known[label]=frame
    paired=pd.DataFrame({label:frame.pred for label,frame in known.items()})
    for tier in TIERS:
        paired[tier+"_residual_s"]=(known[tier].y-known[tier].pred)/1000
    paired["fold"]=known["edge"].fold
    paired.to_csv(R/"dev折外动态风险校准.csv")
    gain=paired.gain.to_numpy()
    gain_cutoff=float(np.quantile(gain,.80))
    ratio_floor=float(np.quantile(gain[gain>0]/(paired.cloud.to_numpy()[gain>0]/1000),.40))
    http=pd.read_csv(R/"回环HTTP逐请求实测.csv")
    core=http[http.endpoint.eq("/translate")]
    assert len(core)==54 and not core.output_truncated.eq(True).any()
    loopback=core.groupby("tier").noncore_ns.median().div(1e9).to_dict()
    edge=profiles["edge"]["median"]
    cloud=profiles["cloud"]["median"]
    scenarios=[]
    for load,traffic,network in itertools.product((.45,.80,1.10),("poisson","burst"),("near","variable")):
        scenarios.append(dict(name=f"L{round(load*100):03d}_{traffic}_{network}",load_index=load,
                              lambda_per_s=load/edge,traffic=traffic,network=network,
                              rtt_low_s=edge*(.18 if network=="near" else .45),
                              rtt_high_s=edge*(.32 if network=="near" else 1.55),
                              rtt_jitter_s=edge*(.055 if network=="near" else .24)))
    dates=pd.read_csv(splitfile)
    total=int(dates.split.eq("validation").sum())
    assert total==598 and dates.split.eq("reserved").sum()==414
    # A fixed cloud service quota, separate from network or counterfactual edge cost.
    config=dict(created_at=utc8(),source="Phase-three dev, phase-four dev grouped OOF and loopback HTTP",
        tasks_per_replay=total,seeds=SEEDS,scenarios=scenarios,policies=POLICIES,
        primary_case="L080_burst_variable",primary_comparator="fixed90",
        primary_metrics=["mean_comet","p95_response_ms","late_rate","budget_satisfied"],
        profiles=profiles,loopback_seconds=loopback,deadline_s=profiles["cloud"]["p90"]+edge,
        cloud_budget_s=total*.20*profiles["cloud"]["mean"],cloud_budget_fraction=.20,
        gain_cutoff=gain_cutoff,ratio_floor=ratio_floor,random_probability=.20,
        near_fraction_upload=.5,network_dwell_lower_s=20*edge,network_dwell_upper_s=55*edge,
        burst_low_multiplier=.40,burst_high_multiplier=2.20,burst_high_fraction=1/3,
        burst_low_mean_s=32*edge,burst_high_mean_s=16*edge,
        risk=dict(base_q=.80,pressure_range=.15,min_q=.80,max_q=.98,violation_gain=.12,
                  violation_target=.10,ewma=.12,window=48,shrink=24,pace_multiplier=5.0,
                  budget_floor=.15,queue_norm_s=2*cloud,epsilon_s=.001),
        procedure=dict(service_draw="Each request uses one shared repeat index for the two potential outcomes",
            arrive="Stationary Poisson or two-state Markov-modulated Poisson process, independent of task content",
            network="Synthetic switching RTT center, request-time measured proxy; independent hidden up/down noise",
            bootstrap="4000 paired bootstrap replicates of common replay seeds; scenario grid weighted equally"),
        hashes=inputs)
    store(R/"预定仿真配置.json",config)
    print(json.dumps(dict(profiles=profiles,loopback=loopback,budget_s=config["cloud_budget_s"],deadline_s=config["deadline_s"])))

def validation_inputs():
    cfg=json.loads((R/"预定仿真配置.json").read_text())
    for rel,digest in cfg["hashes"].items():
        assert sha(ROOT/rel)==digest,rel
    split=common(R5/"devtest划分清单.csv")
    ids=set(split[split.split.eq("validation")].id)
    reserved=set(split[split.split.eq("reserved")].id)
    p=common(R5/"冻结模型事前预测.csv")
    p=p[p.direction.eq("en-zh")].set_index("id").sort_index()
    raw=common(S5/"逐重复真实评价.csv")
    raw=raw[raw.direction.eq("en-zh")]
    assert set(raw.id)==set(p.index)==ids and not (ids&reserved)
    assert len(raw)==598*2*3 and raw.status.eq("ok").all()
    values={}
    for tier,prefix in (("edge","Helsinki"),("cloud","tencent")):
        x=raw[raw.model.str.startswith(prefix)]
        assert not x.duplicated(["id","repeat"]).any()
        for k in ("end_to_end_ns","comet"):
            values[(tier,k)]=x.pivot(index="id",columns="repeat",values=k).reindex(p.index).loc[:,[1,2,3]].to_numpy()
        assert np.isfinite(values[(tier,"end_to_end_ns")]).all() and np.isfinite(values[(tier,"comet")]).all()
    return p,values,cfg

if __name__=="__main__":
    make()

"""Run the unmodified phase-seven-A scheduler on the held-out measurements."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from itertools import product
import sys

import numpy as np
import pandas as pd

from setup7b import CODE, FREEZE, HY, MANIFEST, OPUS, POLICIES, R, R6, S, SAMPLE, ROOT, read, sha, store, verify_files
sys.path.extend([str(CODE/"第六阶段"),str(CODE/"第七阶段A")])
from replay7 import LOG_FIELDS, adjust_features, replay, test_cloud_work
from sim6 import trace

STATE=None
FEATURES=("edge","cloud")


def init():
    global STATE
    verify_files(read(MANIFEST))
    freeze=read(FREEZE)
    design=freeze["final"]
    base=read(R6/"预定仿真配置.json")
    lock=read(R/"事前预测SHA256.json")
    assert sha(FREEZE)==lock["freeze_sha256"]
    for name,d in lock["files"].items():
        assert sha(R/name)==d
    assert freeze["originals"]["scenario_names"]==[x["name"] for x in base["scenarios"]]
    assert freeze["originals"]["risk"]==base["risk"] and freeze["originals"]["deadline_s"]==base["deadline_s"]
    assert tuple(design["policies"])==POLICIES
    forecasts=pd.read_csv(R/"冻结模型事前预测.csv",dtype={"id":str}).set_index("id").sort_index()
    f=set(forecasts.index)
    assert len(forecasts)==len(f)==design["n"] and f=={s["id"] for s in read(SAMPLE)}
    scored_path=S/"逐重复真实评价.csv"
    assert sha(scored_path)==read(R/"质量评分审计.json")["score_sha256"]
    scored=pd.read_csv(scored_path,dtype={"id":str})
    assert len(scored)==design["n"]*6 and set(scored.id)==f
    assert scored.phase.eq("devtest_final").all() and scored.status.eq("ok").all()
    outcomes={}
    for tier,model in zip(FEATURES,(OPUS,HY),strict=True):
        sub=scored[scored.model.eq(model)]
        assert len(sub)==design["n"]*3 and not sub.duplicated(["id","repeat"]).any()
        for metric in ("end_to_end_ns","comet"):
            a=sub.pivot(index="id",columns="repeat",values=metric).reindex(forecasts.index)
            arr=a[[1,2,3]].to_numpy()
            assert np.isfinite(arr).all()
            outcomes[tier,metric]=arr
    prior=pd.read_csv(R6/"dev折外动态风险校准.csv")
    residuals={tier:prior[tier+"_residual_s"].to_numpy() for tier in FEATURES}
    assert len(prior)==917
    clock=read(ROOT/design["cpu_file"])
    assert clock["config_sha256"]==sha(R6/"预定仿真配置.json")
    cpu=clock["median_seconds"]
    cpu["fixed85"]=cpu[design["fixed85_cpu_from"]]
    STATE=(freeze,design,base,forecasts,outcomes,residuals,cpu)


def run_scene(scene):
    _,design,config,forecast,actual,residuals,cpu=STATE
    # Stage A froze absolute clock cuts using its 598-request design horizon. Retain those seconds.
    cuts=[part*config["tasks_per_replay"]/scene["lambda_per_s"] for part in design["nonstationary"]["change_fractions"]]
    common=[]
    summaries=[]
    traces=R/"逐任务"
    traces.mkdir(exist_ok=True)
    target=traces/(scene["name"]+".csv.gz")
    temp=target.with_suffix(".partial")
    i_late=LOG_FIELDS.index("late")-4
    i_quality=LOG_FIELDS.index("comet")-4
    with gzip.open(temp,"wt",encoding="utf-8",newline="",compresslevel=2) as out:
        writer=csv.writer(out)
        writer.writerow(LOG_FIELDS)
        for seed in design["seeds"]:
            task=trace(forecast,actual,scene,config,seed)
            features=adjust_features(forecast,task)
            for order,a in enumerate(task):
                common.append(dict(scenario=scene["name"],seed=seed,order=order,id=a.forecast.id,repeat=a.repeat,
                    arrival_s=a.time,signal_s=a.network_signal,cloud_upload_s=a.upload,cloud_download_s=a.download,
                    random_score=a.random_score,base_edge_s=a.edge_time,base_cloud_s=a.cloud_time,
                    edge_comet=a.edge_quality,cloud_comet=a.cloud_quality,step_cut1_s=cuts[0],step_cut2_s=cuts[1]))
            for pct,shift,policy in product(design["budget_pct"],design["shifts"],POLICIES):
                scope=dict(scenario=scene["name"],seed=seed,budget_pct=pct,shift=shift,policy=policy)
                budget=design["budget_s"][str(pct)]
                result,rows,_=replay(task,features,scene,config,residuals,policy,cpu[policy],budget,
                                     design["shifts"][shift],cuts,shadows=False)
                ontime=[r[i_quality] for r in rows if not r[i_late]]
                conditional=float(np.mean(ontime)) if ontime else np.nan
                np.testing.assert_allclose(sum(ontime)/len(rows),result["timely_comet"],atol=1e-12,rtol=0)
                summaries.append(dict(scope,**result,ontime_n=len(ontime),conditional_ontime_comet=conditional))
                fields=(pct,shift,seed,policy)
                writer.writerows((*fields,*row) for row in rows)
    temp.replace(target)
    return summaries,common


def run(workers):
    init()
    _,design,base,*_=STATE
    test_cloud_work()
    output=[]
    common=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=init) as pool:
        for scene,(summary,traces) in zip(base["scenarios"],pool.map(run_scene,base["scenarios"]),strict=True):
            output.extend(summary)
            common.extend(traces)
            print(scene["name"],"completed",len(summary),"replays",flush=True)
    summary=pd.DataFrame(output)
    assert len(summary)==design["conditions"]*len(design["policies"])*len(design["seeds"])==14400
    assert not summary.duplicated(["scenario","seed","budget_pct","shift","policy"]).any()
    trace_table=pd.DataFrame(common)
    assert len(trace_table)==12*10*414
    assert summary.n.sum()==5961600
    summary.to_csv(R/"最终逐场景条件种子策略指标.csv",index=False)
    trace_table.to_csv(R/"最终共同任务网络与真实推理底表.csv.gz",index=False,compression="gzip")
    store(R/"最终回放审计.json",dict(freeze_sha256=sha(FREEZE),n=design["n"],seeds=design["seeds"],
        conditions=design["conditions"],policies=len(design["policies"]),replays=len(summary),
        task_decisions=int(summary.n.sum()),common_tasks=len(trace_table),algorithm_sha256=sha(ROOT/read(FREEZE)["originals"]["algorithm"]),
        cells_with_no_ontime_requests=int(summary.ontime_n.eq(0).sum())))
    print("Verified final dispatch coverage.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    run(parser.parse_args().workers)

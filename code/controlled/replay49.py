"""Run original Stage 7B workload and engine with just edge service times replaced."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_实验代码" / "第七阶段B"))
import dispatch7b as engine
from setup7b import FREEZE, MANIFEST, OPUS, POLICIES, R, S, read, relative, sha, stamp, store, verify_files

MEAS = R.parent / "OPUS-MT全量受控计时"
OLD = R / "最终实验交付SHA256.json"
B48 = MEAS / "SHA256校验记录.json"
COMMON = "最终共同任务网络与真实推理底表.csv.gz"
RUNS = "最终逐场景条件种子策略指标.csv"
PID = {1: 4678, 2: 4603}


def checks():
    old = read(OLD)
    new = read(B48)
    verify_files(old)
    verify_files(new["stage48_artifacts"])
    verify_files(read(MANIFEST))
    freeze = read(FREEZE)
    verify_files({model["path"]:model["sha256"] for model in freeze["predictors"].values()})
    design = freeze["final"]
    assert design["n"] == 414 and design["seeds"] == list(range(47061, 47071))
    assert tuple(design["policies"]) == POLICIES and design["conditions"] == 144
    assert design["budget_pct"] == [5, 10, 20] and set(design["shifts"]) == {"original","plus15","plus30","step"}
    assert read(MEAS / "全量复测冻结协议.json")["primary_batch"] == 1
    return len(old), len(new["stage48_artifacts"])


def substitute(batch, forecasts, outcomes, save=None):
    path = MEAS / f"批次{batch}" / "原始同步推理记录.csv"
    measurement = read(path.with_name("运行审计.json"))
    assert measurement["status"] == "complete" and measurement["pid"] == PID[batch]
    assert measurement["raw_sha256"] == sha(path)
    raw = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    raw = raw.loc[raw.cohort.eq("Final")].copy()
    past = pd.read_csv(S / "逐重复真实评价.csv", dtype={"id": str}, keep_default_na=False)
    past = past.loc[past.model.eq(OPUS)].copy()
    assert len(raw) == len(past) == 1242 and raw.batch.eq(batch).all() and raw.pid.eq(PID[batch]).all()
    assert raw.status.eq("ok").all() and raw.model.eq(OPUS).all()
    assert (raw.end_to_end_ns >= raw.generation_ns).all() and raw.generation_ns.gt(0).all()
    keys = ["id", "repeat"]
    revised = raw.set_index(keys).sort_index()
    history = past.set_index(keys).sort_index()
    assert revised.index.is_unique and revised.index.equals(history.index)
    fields = ["source_en", "reference", "source_url", "translation", "input_tokens", "output_tokens", "revision", "device", "dtype"]
    for field in fields:
        assert revised[field].eq(history[field]).all(), field
    assert raw.same_translation.all() and raw.same_output_tokens.all() and raw.same_input_tokens.all()
    d = history[["end_to_end_ns", "comet"]].rename(columns={"end_to_end_ns":"historical_opus_end_to_end_ns","comet":"opus_comet"})
    d["controlled_opus_end_to_end_ns"] = revised.end_to_end_ns
    assert np.array_equal(d.historical_opus_end_to_end_ns.unstack().loc[forecasts.index, [1, 2, 3]], outcomes["edge","end_to_end_ns"])
    assert np.array_equal(d.opus_comet.unstack().loc[forecasts.index, [1, 2, 3]], outcomes["edge","comet"])
    adjusted = outcomes.copy()
    adjusted["edge","end_to_end_ns"] = d.controlled_opus_end_to_end_ns.unstack().loc[forecasts.index, [1, 2, 3]].to_numpy()
    assert adjusted["edge","end_to_end_ns"].shape == (414, 3)
    assert all(adjusted[key] is outcomes[key] for key in outcomes if key != ("edge", "end_to_end_ns"))
    if save is not None:
        d["hy_end_to_end_ns"] = outcomes["cloud","end_to_end_ns"].reshape(-1)
        d["hy_comet"] = outcomes["cloud","comet"].reshape(-1)
        assert d.index.get_level_values("id").unique().equals(forecasts.index)
        d.to_csv(save / "Aligned_414x3_Service_and_COMET.csv")
    return adjusted


def initialize(batch, output):
    engine.init()
    freeze, design, base, forecasts, actual, residuals, cpu = engine.STATE
    adjusted = substitute(batch, forecasts, actual)
    engine.STATE = (freeze, design, base, forecasts, adjusted, residuals, cpu)
    assert output.is_relative_to(HERE) and output != R
    # Redirect only the scene writer. The original initializer above reads and verifies original paths.
    engine.R = output


def check_common(frame, aligned):
    old = pd.read_csv(R / COMMON, dtype={"id": str})
    assert set(frame.columns) == set(old.columns)
    assert len(frame) == len(old) == 12 * 10 * 414
    numeric = [k for k in frame.columns if k not in ("base_edge_s", "scenario", "id", "seed", "order", "repeat")]
    keys = ["scenario", "seed", "order", "id", "repeat"]
    pd.testing.assert_frame_equal(frame[keys], old[keys])
    np.testing.assert_allclose(frame[numeric], old[numeric], rtol=0, atol=1e-12)
    table = pd.read_csv(aligned, dtype={"id": str})
    joined = frame[keys+["base_edge_s"]].merge(table, on=["id","repeat"], how="left", validate="many_to_one")
    np.testing.assert_array_equal(np.rint(joined.base_edge_s*1e9), joined.controlled_opus_end_to_end_ns)
    np.testing.assert_array_equal(np.rint(old.base_edge_s*1e9), joined.historical_opus_end_to_end_ns)


def run(batch, workers):
    counts = checks()
    begin = stamp()
    output = HERE / f"Batch_{batch}"
    output.mkdir(exist_ok=False)
    engine.init()
    _, design, base, forecasts, actual, *_ = engine.STATE
    substitute(batch, forecasts, actual, save=output)
    engine.test_cloud_work()
    summaries, common = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(batch, output)) as pool:
        for scene, (rows, traces) in zip(base["scenarios"], pool.map(engine.run_scene, base["scenarios"]), strict=True):
            print("Batch", batch, scene["name"], "completed", len(rows), "replays", flush=True)
            summaries.extend(rows)
            common.extend(traces)
    summary = pd.DataFrame(summaries)
    assert len(summary) == 14400 and summary.n.sum() == 5961600
    keys = ["scenario", "budget_pct", "shift", "seed", "policy"]
    old = pd.read_csv(R / RUNS)
    assert not summary.duplicated(keys).any()
    pd.testing.assert_frame_equal(summary[keys+["n","budget_s"]].sort_values(keys).reset_index(drop=True),
                                  old[keys+["n","budget_s"]].sort_values(keys).reset_index(drop=True),
                                  atol=1e-12, rtol=0)
    frame = pd.DataFrame(common)
    check_common(frame, output / "Aligned_414x3_Service_and_COMET.csv")
    summary.to_csv(output / RUNS, index=False)
    frame.to_csv(output / COMMON, index=False, compression="gzip")
    store(output / "Replay_Audit.json", dict(batch=batch,measurement_pid=PID[batch],started_at=begin,finished_at=stamp(),
        conditions=design["conditions"],seeds=design["seeds"],policies=design["policies"],replays=len(summary),
        tasks=int(summary.n.sum()),common_rows=len(frame),no_ontime_replays=int(summary.ontime_n.eq(0).sum()),
        freeze_sha256=sha(FREEZE),engine_sha256=sha(Path(engine.__file__)),
        algorithm_sha256=sha(ROOT/read(FREEZE)["originals"]["algorithm"]),common_keys_weather_cloud_quality_verified=True,
        changed_field="base_edge_s",budget_unchanged=True,
        previous_manifest_files_verified={"stage7b":counts[0],"stage48":counts[1]},
        python=sys.executable,packages={name:version(name) for name in ("numpy","pandas")}))
    print("Verified",len(summary),"completed replays in Batch",batch,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=int, choices=(1, 2))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.batch, args.workers)

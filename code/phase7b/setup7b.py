"""Freeze the independent evaluation before opening the final sample."""
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import unicodedata
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
CODE=ROOT/"02_实验代码"
R=ROOT/"03_实验结果"/"第七阶段B"
S=ROOT/"04_统计分析"/"第七阶段B"
F=ROOT/"05_图表"/"第七阶段B"
PAPER=ROOT/"09_论文正式图表"
R5=R.parent/"第五阶段"
R6=R.parent/"第六阶段"
RA=R.parent/"第七阶段A"
RAW=ROOT/"01_原始数据"/"FLORES_plus"
FREEZE=R/"最终独立验证冻结方案.json"
MANIFEST=R/"事前冻结SHA256.json"
SAMPLE=R/"最终测试样本.json"
SOURCE=R/"最终测试源文.json"
HISTORY_SPLIT=R5/"devtest划分清单.csv"
OPUS="Helsinki-NLP/opus-mt-en-zh"
HY="tencent/HY-MT1.5-1.8B"
MODELS=(OPUS,HY)
DIRS={OPUS:"opus-mt-en-zh",HY:"HY-MT1.5-1.8B"}
POLICIES=("all_edge","all_cloud","random","gain","queue_cost","fixed80","fixed85","fixed90","fixed95","adaptive")

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read(path):
    return json.loads(path.read_text())

def store(path,data):
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)

def stamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")

def verify_files(items):
    for name,digest in items.items():
        if sha(ROOT/name)!=digest:
            raise ValueError(f"Hash mismatch: {name}")

def relative(path):
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)

def freeze():
    if FREEZE.exists() or MANIFEST.exists():
        raise ValueError("The final protocol already exists. Reuse and verify its original checksum.")
    history=[R5/"冻结SHA256.json",R6/"第六阶段SHA256清单.json",RA/"第七阶段A_SHA256.json"]
    for file in history:
        verify_files(read(file))
    design=read(RA/"冻结压力测试设计.json")
    settings=read(R6/"预定仿真配置.json")
    previous=read(R5/"数据审计.json")
    assert sha(HISTORY_SPLIT)==previous["split_sha256"]
    models=read(R5/"冻结模型与校准.json")
    assert len(models["models"])==12
    for details in models["models"].values():
        assert sha(ROOT/details["path"])==details["sha256"]
    generation={}
    for model in MODELS:
        recorded=read(R5/DIRS[model]/"运行审计.json")
        model_run=recorded["model_runs"][model]
        opts=model_run["directions"]["en-zh"].copy()
        del opts["warmup_ids"],opts["warmup_seconds"]
        generation[model]=dict(dtype=model_run["dtype"],parameters=model_run["parameters"],**opts)
    assets=read(R.parent/"第二阶段"/"新增模型文件审计.json")
    weight_files={}
    for repo,asset in assets.items():
        if repo not in (HY,"Unbabel/wmt22-comet-da","FacebookAI/xlm-roberta-large"):
            continue
        assert asset["verified"]
        for meta in asset["files"].values():
            path=ROOT/meta["local"]
            d=sha(path)
            assert d==meta["sha256"],path
            weight_files[relative(path)]=d
    # The French model's existing tokenizer is the frozen source-text feature extractor.
    default=Path(os.environ.get("HF_HOME",Path(os.environ.get("XDG_CACHE_HOME",Path.home()/".cache"))/"huggingface"))
    hub=Path(os.environ.get("HF_HUB_CACHE",default/"hub"))
    for model,revision in [(OPUS,"408d9bc410a388e1d9aef112a2daba955b945255"),
                           ("Helsinki-NLP/opus-mt-en-fr","dd7f6540a7a48a7f4db59e5c0b9c42c8eea67f18")]:
        snap=hub/("models--"+model.replace("/","--"))/"snapshots"/revision
        wanted=["config.json","generation_config.json","pytorch_model.bin","source.spm","target.spm","tokenizer_config.json","vocab.json"] if model==OPUS else ["source.spm","target.spm","tokenizer_config.json","vocab.json"]
        for name in wanted:
            p=snap/name
            weight_files[str(p)]=sha(p)
        if model==OPUS:
            generation[model]["revision"]=revision
    generation[HY]["revision"]=assets[HY]["revision"]
    result=dict(frozen_at=stamp(),target_journal="Network",direction="en-zh",final_partition="reserved",
        samples_expected=414,articles_expected=112,development_source_count=598,
        source_files_previously_audited=previous["files"],flores_revision=previous["revision"],
        historical_split_sha256=previous["split_sha256"],sampling_seed=previous["split_seed"],
        predictors_file=relative(R5/"冻结模型与校准.json"),predictors=models["models"],
        generation=generation,translation_seed="430000 + numeric ID * 10 + repeat (1,2,3); HY only",
        evaluation=dict(comet="Unbabel/wmt22-comet-da",revision=assets["Unbabel/wmt22-comet-da"]["revision"],
            comet_batch=8,comet_dtype="FP32",device="MPS",chrf_order=[0,2],bleu_tokenizer="zh",
            timings="batch 1, synchronized MPS, three repeats; generation and local end-to-end retained"),
        originals=dict(from_phase7a=relative(RA/"冻结压力测试设计.json"),
            from_phase6=relative(R6/"预定仿真配置.json"),algorithm=relative(CODE/"第七阶段A"/"replay7.py"),
            scenario_names=design["scenes"],risk=settings["risk"],deadline_s=settings["deadline_s"],
            profiles=settings["profiles"],original_main=design["phase6_main"],
            decisions_use="source-only frozen forecasts and observed queue, ledger and returned timing residuals"),
        final=dict(n=414,policies=POLICIES,seeds=list(range(47061,47071)),shifts=design["shifts"],
            budget_pct=design["budgets_pct"],budget_s={str(p):414*p/100*settings["profiles"]["cloud"]["mean"] for p in design["budgets_pct"]},
            nonstationary=design["nonstationary"],conditions=144,
            cpu_file=relative(R6/"冻结决策开销.json"),fixed85_cpu_from="fixed90"),
        primary=[
          dict(id="P1",scope="ALL_SCENES",budget_pct=5,shift="plus30",reference_policy="fixed95",
               metrics=["budget_satisfied","overrun_s"],delta="adaptive minus reference; report cumulative seconds and paired interval for sum over the 120 common scope replays"),
          dict(id="P2",scope="ALL_SCENES",budget_pct=20,shift="step",reference_policy="fixed85",
               metrics=["timely_comet","late_rate","actual_cloud_service_s"],delta="adaptive minus reference"),
          dict(id="P3",scope=design["phase6_main"],budget_pct=20,shift="original",reference_policy="fixed90",
               metrics=["mean_comet","timely_comet","p95_response_ms","late_rate","budget_satisfied","actual_cloud_service_s"],delta="legacy anchor; report the full grid")],
        comparisons=dict(seed=47081,replicates=4000,replay_bootstrap="common seed blocks, equal condition weights",
            prediction_seed=47082,predictor_bootstrap="article block resampling for C minus A",
            near_actual_spend=design["near_actual_spend"],pareto=design["pareto"],
            conditional_ontime_comet="per replay sum of COMET for on-time requests divided by on-time count; undefined if no request on time; report denominator"),
        local_assets=weight_files)
    store(FREEZE,result)
    sources=[FREEZE,HISTORY_SPLIT,*history,R5/"数据审计.json",R5/"冻结模型与校准.json",
             R6/"预定仿真配置.json",R6/"冻结决策开销.json",R6/"dev折外动态风险校准.csv",
             RA/"冻结压力测试设计.json",R.parent/"第二阶段"/"新增模型文件审计.json",
             CODE/"第七阶段A"/"replay7.py",CODE/"第七阶段A"/"design7.py",CODE/"第七阶段A"/"analyze7.py",
             CODE/"第六阶段"/"sim6.py",CODE/"第六阶段"/"inputs6.py",
             CODE/"第五阶段"/"resume5.py",CODE/"第五阶段"/"features5.py",CODE/"第五阶段"/"encoder5.py",
             CODE/"第五阶段"/"predict5.py",CODE/"第二阶段"/"quality2.py",CODE/"第二阶段"/"benchmark2.py",
             Path(__file__)]
    store(MANIFEST,{relative(p):sha(p) for p in sources})
    print("Frozen",sha(FREEZE),"manifest",sha(MANIFEST),flush=True)

def key(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())

def text_sha(text):
    return hashlib.sha256(key(text).encode()).hexdigest()

def audit():
    verify_files(read(MANIFEST))
    cfg=read(FREEZE)
    history=read(R5/"数据审计.json")
    with HISTORY_SPLIT.open() as f:
        splits={r["id"]:r for r in csv.DictReader(f)}
    if SAMPLE.exists() or SOURCE.exists():
        raise ValueError("Existing audited sample must be reused")
    assert set(splits)=={str(i) for i in range(1012)}
    chosen={i:r for i,r in splits.items() if r["split"]=="reserved"}
    previous={i:r for i,r in splits.items() if r["split"]=="validation"}
    assert len(chosen)==414 and len(previous)==598
    for field in ("url","source_sha256"):
        assert not ({r[field] for r in chosen.values()} & {r[field] for r in previous.values()})
    tested={}
    checks={}
    for lang,expected in history["files"].items():
        p=RAW/"devtest"/(lang+".jsonl")
        raw=p.read_bytes()
        size=len(raw)
        git=hashlib.sha1(f"blob {size}\0".encode()+raw).hexdigest()
        assert size==expected["bytes"] and git==expected["git_blob"] and sha(p)==expected["sha256"]
        records=[json.loads(line) for line in raw.splitlines()]
        assert len(records)==1012
        lang_code,script=lang.split("_")
        records={str(r["id"]):r for r in records if r["split"]=="devtest" and r["iso_639_3"]==lang_code
                 and r["iso_15924"]==script and r["text"].strip() and r["url"].strip() and r["domain"].strip()}
        assert records.keys()==splits.keys()
        tested[lang]=records
        checks[lang]=dict(rows=len(records),bytes=size,git_blob=git,sha256=expected["sha256"])
    en=tested["eng_Latn"]
    zh=tested["cmn_Hans"]
    for i,r in en.items():
        assert (r["url"],text_sha(r["text"]))==(splits[i]["url"],splits[i]["source_sha256"])
        for lang in ("cmn_Hans","fra_Latn"):
            q=tested[lang][i]
            assert (r["url"],r["domain"])==(q["url"],q["domain"])
    oldfile=RAW/"dev"/"eng_Latn.jsonl"
    devaudit=read(RAW.parent/"FLORES_dev_审计.json")
    assert sha(oldfile)==next(r["sha256"] for r in devaudit["files"] if r["language"]=="eng_Latn")
    old=[json.loads(line) for line in oldfile.read_bytes().splitlines()]
    assert len(old)==997
    assert not ({r["url"] for r in old}&{r["url"] for r in chosen.values()})
    assert not ({text_sha(r["text"]) for r in old}&{r["source_sha256"] for r in chosen.values()})
    rows=[dict(id=i,en=en[i]["text"],zh=zh[i]["text"],url=en[i]["url"],domain=en[i]["domain"])
          for i in sorted(chosen,key=int)]
    assert len(set(r["url"] for r in rows))==cfg["articles_expected"]
    store(SAMPLE,rows)
    store(SOURCE,[{key:v for key,v in r.items() if key!="zh"} for r in rows])
    alias=R/"第五阶段验证样本.json"
    alias.symlink_to(SAMPLE.name)
    store(R/"数据审计.json",dict(checked_at=stamp(),freeze_sha256=sha(FREEZE),manifest_sha256=sha(MANIFEST),
        revision=history["revision"],files=checks,split_sha256=sha(HISTORY_SPLIT),n=414,articles=112,
        prior_development_n=598,dev_urls_overlap=0,dev_normalized_sources_overlap=0,prior_development_urls_overlap=0,
        prior_development_normalized_sources_overlap=0,output_language="en-zh",
        validation_sample_sha256=sha(SAMPLE),source_only_sha256=sha(SOURCE),
        alias_for_original_inference_engine=alias.name))
    print("Opened 414 final test sources; 112 articles; isolation verified",flush=True)

if __name__=="__main__":
    if sys.argv[1:] == ["freeze"]:
        freeze()
    elif sys.argv[1:] == ["audit"]:
        audit()
    else:
        raise SystemExit("usage: setup7b.py freeze|audit")

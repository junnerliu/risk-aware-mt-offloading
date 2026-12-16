# Risk-Aware Online Task Offloading With Adaptive Budget Reservation for Cloud–Edge Collaborative Machine Translation Under Compute-Time Uncertainty

Public code, numeric experimental artifacts, and SHA-256 verification manifests accompanying the manuscript:

> **Risk-Aware Online Task Offloading With Adaptive Budget Reservation for Cloud–Edge Collaborative Machine Translation Under Compute-Time Uncertainty**
> Jinguang Liu and Yue Xiao (submitted to **IEEE Access**).

---

## 1. Repository Structure & Paper Mapping

- `data/`
  - `final_test/`: 414 held-out English–Chinese sentence metadata and text SHA-256 checksums (`最终测试样本.json`), frozen pre-decoding predictor outputs (`冻结模型事前预测.csv`), per-repeat timing and COMET/chrF++ evaluation metrics (`逐重复真实评价.csv`), the common simulated arrival and network trace (`最终共同任务网络与真实推理底表.csv.gz`), and the pre-locked independent evaluation protocol (`最终独立验证冻结方案.json`).
  - `frozen_config/`: pre-locked simulation parameters (`预定仿真配置.json`), out-of-fold development residual bank (`dev折外动态风险校准.csv`), controller micro-benchmark timings (`冻结决策开销.json`), stress-test design (`冻结压力测试设计.json`), and the 12 frozen `.joblib` ridge/logistic predictors (`predictors/`).
  - `controlled_measurement/`: environment-gated OPUS-MT full-corpus timing logs (`batch1/` = `Clean Primary`, `batch2/` = `Clean Repro`) and predeclared protocol (`全量复测冻结协议.json`).
- `code/`
  - `reproduce_analysis.py`: **Tier 1** standalone script that recomputes the held-out `Historical Contended` summary tables, paired intervals, and 10-policy Pareto dominance from archived seed-level replay records.
  - `fetch_flores_texts.py`: **Tier 3** helper that restores verbatim FLORES+ `eng_Latn`/`cmn_Hans` sentences from the official Hugging Face release (`openlanguagedata/flores_plus`, revision `286d1e920e5ad8cf3a5bbbb5baac111d13d082de`) and verifies per-sentence SHA-256 checksums.
  - `phase6/`, `phase7a/`, `phase7b/`, `controlled/`: discrete-event queue/network engine (`sim6.py`, `inputs6.py`), frozen adaptive risk-aware controller (`replay7.py`), held-out evaluator (`dispatch7b.py`, `analyze7b.py`), and controlled-trace substitution/comparison scripts (`replay49.py`, `analyze49.py`).
  - `stage50_algorithms/`: supplementary protocol & 351-file upstream hash verifier (`protocol50.py`), online competitive baselines (`baselines50.py`: `Rolling P80–P95`, `Feedback-Only`, `ACI-based Router`, `Call-Ratio Router`, `Call-Ratio + Ledger`), five-load sweep & dev OAT runner (`run50.py`), Proposition 1 exact 2,649,600-decision dispatch-hash audit (`prop1_exact_verify.py`), seed-block Bootstrap & 18-policy Pareto analyzer (`analyze50.py`), figure generator (`figures50.py`), SHA-256 auditor (`verify50.py`), and IEEE Access package builder (`build_ieee_access_package.py`).
- `results/`
  - `development/`: Stage 7A development stress-test, mechanism ablation (**Tables VIII–IX**), paired intervals, and resource logs.
  - `final_historical/` & `controlled/`: 43,200 pre-locked held-out replay outputs (**Tables X–XII** across `Clean Primary`, `Clean Repro`, and `Historical Contended`).
  - `paper_figures/`: CSV sources and 300-DPI artwork for main **Figs. 1–5** and **Tables IV–XII** (**Supplementary Table S1**).
  - `stage50_algorithms/`:
    - `raw_replays/`: frozen supplementary protocol, unit-test & dev-tuning JSON audits (**Supplementary Table S2**), `Prop1_逐任务派发序列一致性核验.json`, `SHA256_Manifest.json`, and compressed replay outputs (`.csv.gz`).
    - `statistical_tables/`: load/traffic disaggregation & five-load sweep (**Fig. 6**, **Supplementary Table S3**), online competitive baselines & 18-policy Pareto frontier (**Table XIII**, **Supplementary Tables S4–S5**), development OAT sensitivity, step-shift trajectories, and cloud rejection breakdown (**Supplementary Table S7**), plus the five post-hoc upper-quantile (`P98`), 20%-budget four-shift, and full-horizon sensitivity tables (`Posthoc_*.csv`, **Supplementary Table S8**).
    - `figures/`: 300-DPI PNG and vector SVG files for **Fig. 6** and **Supplementary Figs. S1–S3**.
- `MANIFEST.csv`: complete inventory recording `package_path`, `source_project_path`, `size_bytes`, and `sha256` for every file in this repository.

---

## 2. Three-Tier Reproducibility Guide

### Tier 1 — Immediate Statistical & Table Verification (Seconds, CPU-Only, Offline)
Install Python 3.12 dependencies (`pip install -r requirements.txt`) and run:

```sh
python code/reproduce_analysis.py
```

This writes recomputed held-out statistical tables into `results/recomputed/` without altering archived files. All main-paper **Tables XI–XIII** and **Supplementary Tables S1–S8** can be cross-checked directly against the CSVs in `results/controlled/`, `results/paper_figures/`, and `results/stage50_algorithms/statistical_tables/`.

### Tier 2 — Discrete-Event Simulation & Exact Dispatch-Hash Audit (Minutes, CPU-Only)
All trace-driven discrete-event replays (`43,200` pre-locked replays + five-load sweeps + online competitive baselines + `2,649,600`-decision Proposition 1 dispatch-hash verification) operate solely on numeric service-time and forecast tables (`最终共同任务网络与真实推理底表.csv.gz`, `冻结模型事前预测.csv`, `dev折外动态风险校准.csv`) via the `code/phase6/`, `code/phase7a/`, and `code/stage50_algorithms/` modules.

### Tier 3 — Optional FLORES+ Plaintext Restoration & Neural MT Re-Measurement
In original model-measurement stages, `Helsinki-NLP/opus-mt-en-zh` (`revision 408d9bc4`, FP32) and `tencent/HY-MT1.5-1.8B` (`revision dbad0378`, BF16) were timed locally on Apple M4 MPS with `Unbabel/wmt22-comet-da` evaluation. To restore verbatim FLORES+ source/reference sentences locally (verified against stored SHA-256 hashes), accept the FLORES+ dataset terms on Hugging Face and run:

```sh
python code/fetch_flores_texts.py
```

Note: only load `.joblib` predictor artifacts from trusted sources.

---

## 3. Dataset Attribution & License Compliance (FLORES+ CC BY-SA 4.0)

Source English (`eng_Latn`) and reference Simplified Chinese (`cmn_Hans`) / French (`fra_Latn`) benchmark sentences originate from **FLORES+** (`https://huggingface.co/datasets/openlanguagedata/flores_plus`, revision `286d1e920e5ad8cf3a5bbbb5baac111d13d082de`), curated by the **Open Language Data Initiative** building on FLORES-200 by the **NLLB Team** (*Nature*, vol. 630, pp. 841–846, 2024) and licensed under **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)** (`https://creativecommons.org/licenses/by-sa/4.0/`).

Following the FLORES+ dataset card's anti-crawler policy (preventing automated scraping of plaintext evaluation corpora into future LLM pretraining sets), verbatim sentence and translation strings in `data/final_test/最终测试样本.json`, `data/final_test/逐重复真实评价.csv`, and `data/controlled_measurement/batch{1,2}/原始同步推理记录.csv` are redacted in this public repository while preserving per-sentence SHA-256 hashes and all numeric timing, token-length, and quality measurements. Any adapted metadata derived from FLORES+ remains distributed under CC BY-SA 4.0.

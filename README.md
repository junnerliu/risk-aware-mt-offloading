# Risk-Aware MT Offloading

Reproducibility files for *An Adaptive Online Offloading Algorithm with Risk-Aware Budget Reservation for Cloud–Edge Machine Translation under Compute-Time Uncertainty*, prepared for MDPI **Algorithms**.

## Contents

- `data/final_test/` contains the 414 English–Chinese held-out source and reference pairs, frozen advance predictions, per-repeat translation scores and timing, the common simulated arrival and network trace, and the final frozen configuration.
- `data/frozen_config/` contains the original simulation configuration, risk residuals, decision-cost measurements, stress design, and frozen prediction models.
- `data/controlled_measurement/` contains the two full OPUS-MT controlled timing batches and their predeclared measurement protocol.
- `code/phase6/` contains the queue and arrival simulation. `code/phase7a/` contains the frozen risk-aware scheduler, baselines, ablations, and Pareto analysis. `code/phase7b/` contains the original final dispatch and analysis code. `code/controlled/` contains the controlled-trace replay and comparison code.
- `code/stage50_algorithms/` contains the Stage 50 supplementary evaluation, online competitive baselines (`Rolling P80–P95`, `Feedback-Only`, `ACI-based Router`, `Call-Ratio Router`, `Call-Ratio + Ledger`), five-load operating-regime sweep, Proposition 1 exact per-task dispatch-hash verification (`prop1_exact_verify.py`), seed-block Bootstrap & 18-policy Pareto dominance (`analyze50.py`), figure generation (`figures50.py`), SHA-256 verification (`verify50.py`), and manuscript/supplementary-material builders.
- `results/development/` contains development stress, ablation, paired-interval, and resource results. `results/final_historical/` contains the original held-out seed-level simulation output, Table 11 comparisons, prediction results, and Pareto analysis. `results/controlled/` contains both controlled-trace seed-level outputs and their paired comparisons. `results/paper_figures/` contains the official figure/table CSVs and main plots.
- `results/stage50_algorithms/` contains all Stage 50 outputs:
  - `raw_replays/`: frozen supplementary protocol (`补充实验冻结协议.json`), unit-test & dev-tuning audits, Proposition 1 exact 2,649,600-decision dispatch-hash verification (`Prop1_逐任务派发序列一致性核验.json`), `SHA256_Manifest.json`, and compressed replay archives (`.csv.gz`).
  - `statistical_tables/`: load/traffic disaggregation (`ExpA`), five-load sweep (`ExpB`), online competitive baselines with paired seed-block Bootstrap CIs (`ExpC`), expanded 18-policy feasibility & 7,776-row per-condition Pareto dominance records (`ExpC`), development OAT sensitivity, step-shift trajectories, rejection-reason breakdown (`ExpD`), and the 64-row evidence mapping table.
  - `figures/`: 300-DPI PNG and SVG files for main `Figure 6` and supplementary `Figures S1–S3`.
- `MANIFEST.csv` records the package path, original project path, file size, and SHA-256 checksum for every file in this repository.

## Basic use

Use Python 3.12 and install `requirements.txt` in a fresh environment. To recompute the *historical* final held-out Table 11, strategy summaries, paired intervals, and Pareto table from the archived 14,400 seed-level replay records, run:

```sh
python code/reproduce_analysis.py
```

The script writes `results/recomputed/` and leaves archived outputs untouched. For Stage 50 supplementary analyses, the execution order in the original project workspace is:

1. `protocol50.py` (locks supplementary protocol and verifies 351 immutable upstream SHA-256 hashes)
2. `baselines50.py` (runs non-anticipation, ACI sign, Stage 7A identity, Proposition 3, and Proposition 4 unit tests)
3. `run50.py` (runs dev-only tuning, OAT sensitivity, step dynamics, 3-trace supplementary baselines, and 5-load sweeps)
4. `prop1_exact_verify.py` (verifies exact per-task dispatch SHA-256 identity across 2,649,600 decisions)
5. `analyze50.py` (computes seed-block Bootstrap intervals and 18-policy Pareto dominance)
6. `figures50.py` (generates Figure 6 and Figures S1–S3)
7. `verify50.py` (audits all hashes and writes `SHA256_Manifest.json`)

Full neural-model inference and COMET rescoring require the external model weights and original MPS/COMET environments, which are outside this package. The included frozen predictor `.joblib` files should only be loaded from a trusted source.

# Risk-Aware MT Offloading

Reproducibility files for *Risk-Aware, Quality-Driven Task Offloading for Cloud–Edge Collaborative Machine Translation under Compute-Time Uncertainty*, prepared for MDPI **Network**.

## Contents

- `data/final_test/` contains the 414 English–Chinese held-out source and reference pairs, frozen advance predictions, per-repeat translation scores and timing, the common simulated arrival and network trace, and the final frozen configuration.
- `data/frozen_config/` contains the original simulation configuration, risk residuals, decision-cost measurements, stress design, and frozen prediction models.
- `data/controlled_measurement/` contains the two full OPUS-MT controlled timing batches and their predeclared measurement protocol.
- `code/phase6/` contains the queue and arrival simulation. `code/phase7a/` contains the frozen risk-aware scheduler, baselines, ablations, and Pareto analysis. `code/phase7b/` contains the original final dispatch and analysis code. `code/controlled/` contains the controlled-trace replay and comparison code. These source files are preserved as used in the research project.
- `results/development/` contains development stress, ablation, paired-interval, and resource results. `results/final_historical/` contains the original held-out seed-level simulation output, Table 11 comparisons, prediction results, and Pareto analysis. `results/controlled/` contains both controlled-trace seed-level outputs and their paired comparisons. `results/paper_figures/` contains the eight official figure/table data CSVs and the controlled P1/P2 trade-off plot.
- `MANIFEST.csv` records the source path, copy path, file size, and SHA-256 for every copied file.

## Basic use

Use Python 3.12 and install `requirements.txt` in a fresh environment. To recompute the *historical* final held-out Table 11, strategy summaries, paired intervals, and Pareto table from the archived 14,400 seed-level replay records, run:

```sh
python code/reproduce_analysis.py
```

The script writes `results/recomputed/` and leaves archived outputs untouched. The same frozen `analyze7b.py` routines compute the tables, including 4,000 paired bootstrap draws over the ten common seeds. Compare new CSVs against `results/final_historical/`. The seed-level CSV in `results/development/` and the two seed-level CSVs in `results/controlled/` allow analogous checks of the development and controlled analyses.

The archived scheduler and dispatch source files document the algorithm and its original execution. They retain project-relative paths and historical integrity checks. A full simulation rerun requires adapting those paths to this package and retaining the exact frozen inputs. This release supplies seed-level replay outcomes for statistical reproduction. It excludes the much larger per-decision simulation journals. Full neural-model inference and COMET rescoring require the external model weights and the original MPS/COMET environments, which are outside this package. The included frozen predictor `.joblib` files should only be loaded from a trusted source.

The original final workload showed unusually slow OPUS-MT inference. The two controlled timing batches and their replay summaries are provided as separate traces. The manuscript's original historical analysis remains identifiable. Network delays and queues are simulated from frozen configurations. The two virtual nodes ran on one Mac.

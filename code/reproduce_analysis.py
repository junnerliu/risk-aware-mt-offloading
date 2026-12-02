"""Recompute the archived final held-out tables from seed-level replay summaries.

This script writes a new directory. It does not execute translation or simulation.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for section in ("phase6", "phase7a", "phase7b"):
    sys.path.insert(0, str(ROOT / "code" / section))

import analyze7b
import setup7b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "recomputed")
    args = parser.parse_args()
    output = args.output.resolve()
    assert not output.exists(), f"Choose a new output directory: {output}"
    output.mkdir(parents=True)
    archive = ROOT / "results" / "final_historical"
    assert (archive / "最终逐场景条件种子策略指标.csv").is_file()
    setup7b.R = archive
    setup7b.S = output
    setup7b.FREEZE = ROOT / "data" / "final_test" / "最终独立验证冻结方案.json"
    analyze7b.R = archive
    analyze7b.S = output
    analyze7b.FREEZE = setup7b.FREEZE
    analyze7b.main()


if __name__ == "__main__":
    main()

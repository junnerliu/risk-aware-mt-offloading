"""Restore FLORES+ English/Chinese sentences locally from the official Hugging Face dataset.

In compliance with the FLORES+ dataset card's anti-crawler guidance (which asks researchers
not to publish raw FLORES+ sentences in plaintext on public web repositories) and its
Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0) license, verbatim
sentence strings are redacted in the public GitHub archive while all numeric timing, token,
quality, forecast, and SHA-256 checksum fields are preserved.

Note: All discrete-event simulation replays and statistical analyses (including
`python code/reproduce_analysis.py`) operate strictly on numeric measurements and run
offline without requiring this script.

Usage (requires `pip install datasets` and an authenticated Hugging Face token after
accepting the FLORES+ terms at https://huggingface.co/datasets/openlanguagedata/flores_plus):

    python code/fetch_flores_texts.py
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FLORES_REPO = "openlanguagedata/flores_plus"
FLORES_REVISION = "286d1e920e5ad8cf3a5bbbb5baac111d13d082de"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_flores_devtest_pair() -> tuple[dict[str, str], dict[str, str]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Missing `datasets` package. Install it with `pip install datasets huggingface_hub` "
            "and authenticate via `huggingface-cli login` after accepting FLORES+ dataset terms."
        ) from exc

    ds_en = load_dataset(FLORES_REPO, "eng_Latn", split="devtest", revision=FLORES_REVISION)
    ds_zh = load_dataset(FLORES_REPO, "cmn_Hans", split="devtest", revision=FLORES_REVISION)
    en_by_id = {str(row["id"]): str(row["text"]) for row in ds_en}
    zh_by_id = {str(row["id"]): str(row["text"]) for row in ds_zh}
    return en_by_id, zh_by_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Verify IDs and SHA-256 hashes without writing files.")
    args = parser.parse_args()

    en_by_id, zh_by_id = load_flores_devtest_pair()

    sample_path = ROOT / "data" / "final_test" / "最终测试样本.json"
    samples = json.loads(sample_path.read_text(encoding="utf-8"))
    for item in samples:
        sid = str(item["id"])
        en_txt = en_by_id[sid]
        zh_txt = zh_by_id[sid]
        if "en_sha256" in item:
            assert sha256_text(en_txt) == item["en_sha256"], f"English SHA-256 mismatch for id={sid}"
        if "zh_sha256" in item:
            assert sha256_text(zh_txt) == item["zh_sha256"], f"Chinese SHA-256 mismatch for id={sid}"
        item["en"] = en_txt
        item["zh"] = zh_txt

    if not args.dry_run:
        sample_path.write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    csv_targets = [
        ROOT / "data" / "final_test" / "逐重复真实评价.csv",
        ROOT / "data" / "controlled_measurement" / "batch1" / "原始同步推理记录.csv",
        ROOT / "data" / "controlled_measurement" / "batch2" / "原始同步推理记录.csv",
    ]
    for csv_path in csv_targets:
        df = pd.read_csv(csv_path, dtype={"id": str}, keep_default_na=False)
        if "source_en" in df.columns:
            df["source_en"] = df["id"].map(en_by_id)
        if "reference" in df.columns:
            df["reference"] = df["id"].map(zh_by_id)
        if not args.dry_run:
            df.to_csv(csv_path, index=False)

    mode = "Verified (dry-run)" if args.dry_run else "Restored and verified"
    print(f"[PASS] {mode} FLORES+ eng_Latn/cmn_Hans texts (revision {FLORES_REVISION[:8]}) across {len(samples)} held-out IDs.")


if __name__ == "__main__":
    main()

"""End-to-end verification and SHA-256 manifest generation for Stage 50 (Algorithms补充实验)."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from protocol50 import (
    CODE_DIR,
    FIG_DIR,
    PROTOCOL_PATH,
    RES_DIR,
    ROOT,
    STAT_DIR,
    now_iso,
    read_json,
    sha256,
    verify_upstream,
    write_json,
)

MANIFEST_PATH = RES_DIR / "SHA256_Manifest.json"
REPORT_PATH = ROOT / "06_研究报告/50_Algorithms转投补充实验与数学性质审计报告.md"


def verify_tables_and_audits() -> dict:
    run_audit = read_json(RES_DIR / "补充仿真运行审计.json")
    unit_audit = read_json(RES_DIR / "基准公平性与数学性质单元测试审计.json")
    sel_audit = read_json(RES_DIR / "Dev_选定基准超参数审计.json")

    assert unit_audit["stage7a_max_abs_metric_diff"] == 0.0
    assert unit_audit["prop4_random_queue_states_verified"] == 300
    assert sel_audit["selected_gamma_aci"] == 0.01 and sel_audit["selected_eta_call"] == 0.02

    for tname, info in run_audit["prop1_and_prop2_full_trace_verification"].items():
        assert info["prop1_adaptive_vs_no_deadline_max_diff"] == 0.0, tname
        assert info["prop2_min_slack_ub_minus_overrun_s"] >= -1e-10, tname
        assert info["archived_reproduction_verified"] is True, tname

    prop1 = read_json(RES_DIR / "Prop1_逐任务派发序列一致性核验.json")
    for cohort in ("Development", "Clean Primary", "Clean Repro", "Historical Contended"):
        assert prop1[cohort]["all_12_scene_dispatch_hashes_identical"] is True

    exp_a = pd.read_csv(STAT_DIR / "ExpA_三轨迹原网格负载与流量分层汇总.csv")
    exp_b = pd.read_csv(STAT_DIR / "ExpB_三轨迹五档负载扫描汇总与经典利用率.csv")
    exp_c = pd.read_csv(STAT_DIR / "ExpC_三轨迹在线竞争基准对比与配对区间.csv")
    exp_p = pd.read_csv(STAT_DIR / "ExpC_扩展18策略预算可行Pareto前沿统计.csv")
    exp_pd = pd.read_csv(STAT_DIR / "ExpC_扩展18策略逐工况Pareto支配明细.csv")
    exp_oat = pd.read_csv(STAT_DIR / "ExpD_开发集OAT参数敏感性汇总与配对区间.csv")
    exp_traj = pd.read_csv(STAT_DIR / "ExpD_阶跃偏移风险状态适应轨迹汇总.csv")
    exp_rea = pd.read_csv(STAT_DIR / "ExpD_各预算云端拒收原因分解.csv")
    evid = pd.read_csv(STAT_DIR / "50_补充实验核心发现与证据对应表.csv")

    assert set(exp_b["reference_nominal_load_index"].unique()) == {0.45, 0.60, 0.80, 0.95, 1.10}
    assert len(exp_p) == 3 * (10 + 18) and len(exp_pd) == 3 * 144 * 18
    assert "p95_response_s" in set(exp_c["metric"].unique()) and "p95_response_ms" not in set(exp_c["metric"].unique())
    assert len(exp_oat) == 23 * 3
    assert len(evid) >= 60
    assert not exp_c[["delta", "adaptive_mean", "comparator_mean"]].isna().any().any()

    return {
        "exp_a_rows": len(exp_a),
        "exp_b_rows": len(exp_b),
        "exp_c_contrast_rows": len(exp_c),
        "exp_c_pareto_rows": len(exp_p),
        "exp_d_oat_rows": len(exp_oat),
        "exp_d_traj_rows": len(exp_traj),
        "exp_d_reason_rows": len(exp_rea),
        "evidence_rows": len(evid),
    }


def verify_figures_and_report_links() -> list[str]:
    stems = [
        "Fig_S1_Five_Load_Regime_Curves",
        "Fig_S2_Competitive_Baselines_and_Expanded_Pareto",
        "Fig_S3_Dev_Step_Dynamics_and_Parameter_Sensitivity",
    ]
    for stem in stems:
        png_p = FIG_DIR / f"{stem}.png"
        svg_p = FIG_DIR / f"{stem}.svg"
        with Image.open(png_p) as img:
            dpi = img.info.get("dpi", (0, 0))
            assert all(abs(d - 300) < 0.1 for d in dpi), (stem, dpi)
            assert img.size[0] >= 3000 and img.size[1] >= 1200, (stem, img.size)
            img.verify()
        assert ET.parse(svg_p).getroot().tag.endswith("}svg")

    assert REPORT_PATH.exists()
    links = re.findall(r"\]\(([^)]+)\)", REPORT_PATH.read_text(encoding="utf-8"))
    for rel in links:
        target = (REPORT_PATH.parent / rel).resolve()
        if target != MANIFEST_PATH.resolve():
            assert target.exists(), f"Broken link in Report 50: {rel} -> {target}"
    return stems


def main():
    upstream = verify_upstream()
    table_counts = verify_tables_and_audits()
    figures = verify_figures_and_report_links()

    tracked_files = sorted(
        p
        for folder in (CODE_DIR, RES_DIR, STAT_DIR, FIG_DIR)
        for p in folder.rglob("*")
        if p.is_file() and p != MANIFEST_PATH and not p.name.startswith(".") and "__pycache__" not in p.parts
    )
    tracked_files.append(REPORT_PATH)
    tracked_files = sorted(tracked_files)

    file_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in tracked_files}
    manifest = {
        "verified_at": now_iso(),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "upstream_immutability_verification": upstream,
        "table_row_counts": table_counts,
        "verified_300dpi_figures": figures,
        "n_stage50_deliverables": len(file_hashes),
        "excludes_self": True,
        "deliverables_sha256": file_hashes,
    }
    write_json(MANIFEST_PATH, manifest)

    # Re-verify all links including SHA256_Manifest.json now that it exists
    links = re.findall(r"\]\(([^)]+)\)", REPORT_PATH.read_text(encoding="utf-8"))
    for rel in links:
        assert (REPORT_PATH.parent / rel).resolve().exists(), rel

    print(f"[PASS] Verified upstream immutability + {len(file_hashes)} Stage 50 deliverables -> {MANIFEST_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

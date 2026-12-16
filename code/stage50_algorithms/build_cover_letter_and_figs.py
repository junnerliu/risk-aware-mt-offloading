"""Rewrite 投稿/Algorithms/Cover Letter .docx preserving original Word styles,
and bundle 投稿/Algorithms/03_Figures_1_to_6.zip from Figures 1–5 plus Figure 6.
"""
from copy import deepcopy
from pathlib import Path
import shutil
import zipfile

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
BACKUP_CL = ROOT / "投稿/Future Internet/Cover Letter .docx"
TARGET_CL = ROOT / "投稿/Algorithms/Cover Letter .docx"
ORIG_FIG_ZIP = ROOT / "投稿/Algorithms/03_Figures_1_to_5.zip"
FIG6_PNG = ROOT / "投稿/Algorithms/Figure_6.png"
NEW_FIG_ZIP = ROOT / "投稿/Algorithms/03_Figures_1_to_6.zip"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML_NS = "http://www.w3.org/XML/1998/namespace"


def w_tag(name: str) -> str:
    return f"{{{W_NS}}}{name}"


def set_p_text_preserve_style(p_elem, text: str):
    ppr = p_elem.find(w_tag("pPr"))
    base_rpr = None
    for r in p_elem.findall(w_tag("r")):
        rpr = r.find(w_tag("rPr"))
        if rpr is not None:
            base_rpr = deepcopy(rpr)
            break
    for child in list(p_elem):
        if child is not ppr:
            p_elem.remove(child)
    r = etree.SubElement(p_elem, w_tag("r"))
    if base_rpr is not None:
        r.append(base_rpr)
    t = etree.SubElement(r, w_tag("t"))
    if text.startswith(" ") or text.endswith(" "):
        t.set(f"{{{XML_NS}}}space", "preserve")
    t.text = text


def rewrite_cover_letter():
    assert BACKUP_CL.exists(), f"Missing backup: {BACKUP_CL}"
    with zipfile.ZipFile(BACKUP_CL, "r") as zin:
        doc_xml = zin.read("word/document.xml")
        all_entries = {name: zin.read(name) for name in zin.namelist()}

    root = etree.fromstring(doc_xml)
    body = root.find(w_tag("body"))

    new_paragraphs = {
        0: "Dear Editor-in-Chief and Editorial Office of Algorithms,",
        1: (
            "We are pleased to submit our manuscript entitled “An Adaptive Online Offloading Algorithm with Risk-Aware "
            "Budget Reservation for Cloud–Edge Machine Translation under Compute-Time Uncertainty” for consideration as "
            "a research Article in Algorithms (Special Issue: “AI-Driven Optimization for Sustainable Edge-Cloud Continuum”)."
        ),
        2: (
            "This study investigates non-anticipating online task offloading under heterogeneous task utility, per-task "
            "service deadlines, and finite cumulative cloud computation budgets when execution times are uncertain and "
            "nonstationary, using cloud–edge collaborative machine translation as a concrete application workload. Existing "
            "quality-aware model routing strategies primarily constrain cloud call ratios rather than continuous compute "
            "time, which can lead to severe compute-budget overruns when processing durations vary across inputs or drift "
            "over time. We propose an O(1 + P log(1 + P) + H log(1 + H)) adaptive online offloading algorithm that integrates "
            "pre-decoding quality-gain and latency prediction, guarded FIFO queue projection, offline–online residual "
            "shrinkage, state-dependent risk quantiles driven by budget pacing and exceedance feedback, and an explicit "
            "reserve-and-settle budget ledger. We further establish four formal analytical properties characterizing "
            "hard-deadline screening invariance, a deterministic residual-dependent upper bound on cumulative budget "
            "overrun, in-flight budget blindness without reservation, and guarded queue-estimate sensitivity and risk-state "
            "boundedness."
        ),
        3: (
            "Using real inference profiling of OPUS-MT and HY-MT1.5-1.8B on FLORES+ and trace-driven discrete-event "
            "simulation under common random numbers, we evaluate 414 held-out English-to-Chinese sentences across 144 "
            "operating conditions (43,200 pre-locked replays across two controlled edge-timing traces, Clean Primary and "
            "Clean Repro, and a host-contended trace, Historical Contended), complemented by supplementary five-load "
            "operating-regime scans and eight online adaptive baselines (Rolling P80–P95, Feedback-Only, an ACI-based "
            "Router, Call-Ratio Router, and Call-Ratio + Ledger). Under a 5% compute budget with a 30% cloud slowdown, "
            "the proposed algorithm improves budget satisfaction over Fixed P95 from 88.33% to 99.17% in Clean Primary "
            "(89.17% to 98.33% in Clean Repro; 80.00% to 98.33% under host contention) and reduces cumulative overrun by "
            "96.0% to 98.0%. Across the expanded 18-policy pool, it achieves the widest 10/10 budget-feasible operating "
            "coverage among all cloud-offloading policies (131, 131, and 129 of 144 conditions), while explicitly reporting "
            "timeliness and compute-spend trade-offs relative to conservative rolling quantiles and ACI-based routing under "
            "less restrictive budgets."
        ),
        4: (
            "In accordance with MDPI submission guidelines, we note that an earlier, architecture-focused version of this "
            "manuscript was previously submitted to MDPI Network and Future Internet. For submission to Algorithms, the "
            "manuscript has been substantively reframed around online scheduling and risk-control algorithms, with four "
            "newly established analytical properties, five-load regime analysis, eight additional online adaptive baselines, "
            "and formal Supplementary Materials. We believe this revised algorithmic focus aligns well with the scope "
            "and readership of Algorithms."
        ),
        5: (
            "We confirm that this manuscript is original, is not currently under consideration for publication elsewhere, "
            "and has been approved by all authors for submission to Algorithms. All generative-AI assistance used for "
            "English translation and language editing is transparently disclosed in the manuscript, while all simulations, "
            "statistical analyses, and cryptographic integrity checks were executed via deterministic local Python scripts "
            "verified by the authors."
        ),
        6: (
            "Thank you very much for your time and consideration. We hope that our manuscript will be found suitable for "
            "peer review in Algorithms and look forward to your response."
        ),
    }

    for idx, text in new_paragraphs.items():
        set_p_text_preserve_style(body[idx], text)

    all_entries["word/document.xml"] = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone="yes")
    tmp_out = TARGET_CL.with_name(TARGET_CL.name + ".tmp")
    with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in all_entries.items():
            zout.writestr(name, data)
    shutil.move(str(tmp_out), str(TARGET_CL))
    print(f"[PASS] Rewrote {TARGET_CL.relative_to(ROOT)} ({TARGET_CL.stat().st_size:,} bytes) preserving original format.")


def bundle_figures_1_to_6():
    assert ORIG_FIG_ZIP.exists(), f"Missing {ORIG_FIG_ZIP}"
    assert FIG6_PNG.exists(), f"Missing {FIG6_PNG}"
    tmp_zip = NEW_FIG_ZIP.with_name(NEW_FIG_ZIP.name + ".tmp")
    with zipfile.ZipFile(ORIG_FIG_ZIP, "r") as zin, zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        copied = []
        for info in zin.infolist():
            if info.filename.startswith("__MACOSX") or info.filename.endswith(".DS_Store"):
                continue
            zout.writestr(info.filename, zin.read(info.filename))
            copied.append(info.filename)
        # Match naming convention inside orig zip
        fig6_arcname = "Figure_6.png"
        if copied and "/" in copied[0]:
            prefix = copied[0].rsplit("/", 1)[0]
            fig6_arcname = f"{prefix}/Figure_6.png"
        zout.write(FIG6_PNG, arcname=fig6_arcname)
        copied.append(fig6_arcname)
    shutil.move(str(tmp_zip), str(NEW_FIG_ZIP))
    print(f"[PASS] Created {NEW_FIG_ZIP.relative_to(ROOT)} ({NEW_FIG_ZIP.stat().st_size:,} bytes) with {len(copied)} entries: {copied}")


if __name__ == "__main__":
    rewrite_cover_letter()
    bundle_figures_1_to_6()

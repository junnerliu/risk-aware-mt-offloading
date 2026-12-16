"""Surgically rewrite 投稿/Algorithms/Manuscript with author details.docx for MDPI Algorithms.

Preserves 100% of existing Word styles, fonts, margins, OMML math objects, Tables 1-12, Figures 1-5,
and MDPI reference formatting by editing XML nodes in-place from the clean backup copy.
"""
from copy import deepcopy
from pathlib import Path
import re
import shutil
import zipfile

from lxml import etree
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BACKUP_DOCX = ROOT / "投稿/Future Internet/Manuscript with author details.docx"
TARGET_DOCX = ROOT / "投稿/Algorithms/Manuscript with author details.docx"
FIG6_PATH = ROOT / "投稿/Algorithms/Figure_6.png"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
XML_NS = "http://www.w3.org/XML/1998/namespace"
NS = {"w": W_NS, "m": M_NS, "r": R_NS, "wp": WP_NS, "a": A_NS, "pic": PIC_NS}


def w_tag(name: str) -> str:
    return f"{{{W_NS}}}{name}"


def get_first_rpr(p_elem):
    for r in p_elem.findall(w_tag("r")):
        rpr = r.find(w_tag("rPr"))
        if rpr is not None:
            return deepcopy(rpr)
    return None


_MATH_SCRIPT_RE = re.compile(r"(_\{[^}]+\}|_[A-Za-z0-9π]+|\^\{[^}]+\}|\^[A-Za-z0-9+]+)")


def _append_run(p_elem, text: str, base_rpr, bold: bool, italic: bool, vert_align: str | None = None):
    if not text:
        return
    r = etree.SubElement(p_elem, w_tag("r"))
    rpr = deepcopy(base_rpr) if base_rpr is not None else etree.Element(w_tag("rPr"))
    for tag_name in ("b", "bCs", "i", "iCs", "vertAlign"):
        existing = rpr.find(w_tag(tag_name))
        if existing is not None:
            rpr.remove(existing)
    if bold:
        etree.SubElement(rpr, w_tag("b"))
    if italic:
        etree.SubElement(rpr, w_tag("i"))
    if vert_align is not None:
        va = etree.SubElement(rpr, w_tag("vertAlign"))
        va.set(w_tag("val"), vert_align)
    if len(rpr) > 0:
        r.append(rpr)
    t = etree.SubElement(r, w_tag("t"))
    if text.startswith(" ") or text.endswith(" "):
        t.set(f"{{{XML_NS}}}space", "preserve")
    t.text = text


def set_paragraph_runs(p_elem, segments: list[tuple[str, bool, bool]]):
    """Replace all content in p_elem while preserving its exact <w:pPr> and base <w:rPr>.
    Automatically converts _{...}/_x and ^{...}/^x tokens into native Word subscript/superscript runs.
    segments: list of (text, bold, italic)
    """
    ppr = p_elem.find(w_tag("pPr"))
    base_rpr = get_first_rpr(p_elem)
    for child in list(p_elem):
        if child is not ppr:
            p_elem.remove(child)
    for text, bold, italic in segments:
        pos = 0
        for m in _MATH_SCRIPT_RE.finditer(text):
            if m.start() > pos:
                _append_run(p_elem, text[pos : m.start()], base_rpr, bold, italic, None)
            tok = m.group(0)
            va = "subscript" if tok.startswith("_") else "superscript"
            val = tok[2:-1] if tok[1] == "{" else tok[1:]
            _append_run(p_elem, val, base_rpr, bold, italic, va)
            pos = m.end()
        if pos < len(text):
            _append_run(p_elem, text[pos:], base_rpr, bold, italic, None)


def set_plain_text(p_elem, text: str, bold: bool = False, italic: bool = False):
    set_paragraph_runs(p_elem, [(text, bold, italic)])


def clone_paragraph(template_p, segments: list[tuple[str, bool, bool]]):
    new_p = deepcopy(template_p)
    set_paragraph_runs(new_p, segments)
    return new_p


def update_equation_15(eq15_tbl, eq16_tbl):
    """Update Eq (15) OMML natively:
    1. Append 1{T_i <= D} (cloned from Eq 16) inside Row 0's sum after (Q_{e,i} + z_i g_i).
    2. Delete Row 2 (1/N sum 1{T_i > D} <= epsilon).
    3. Change trailing comma in Row 3 to period.
    """
    mrs = eq15_tbl.xpath(".//m:mr", namespaces=NS)
    assert len(mrs) == 4, f"Expected 4 matrix rows in Eq 15, found {len(mrs)}"
    # Extract indicator 1{T_i <= D} nodes from Eq 16: direct siblings of <m:nary> in <m:oMath>
    om16 = eq16_tbl.xpath(".//m:oMath", namespaces=NS)[0]
    ind_nodes = []
    seen_nary = False
    for child in list(om16):
        if not seen_nary:
            if child.tag.endswith("}nary"):
                seen_nary = True
            continue
        node = deepcopy(child)
        # Strip trailing punctuation like ',' from '},'
        t_els = [el for el in node.iter() if el.tag.endswith("}t") and el.text]
        if t_els and t_els[-1].text.endswith(","):
            t_els[-1].text = t_els[-1].text[:-1]
        ind_nodes.append(node)
    assert len(ind_nodes) >= 5, f"Failed to extract indicator OMML from Eq 16 (got {len(ind_nodes)} nodes)"

    # Insert cloned indicator nodes at the end of Row 0's <m:nary>/<m:e>
    nary15_e = mrs[0].xpath(".//m:nary/m:e", namespaces=NS)[0]
    for node in ind_nodes:
        nary15_e.append(node)

    # Remove Row 2 (deadline-miss rate <= epsilon constraint)
    row2 = mrs[2]
    row2.getparent().remove(row2)

    # Change trailing comma in Row 3 to period
    row3_texts = [el for el in mrs[3].iter() if el.tag.endswith("}t") and el.text]
    if row3_texts and row3_texts[-1].text.endswith(","):
        row3_texts[-1].text = row3_texts[-1].text[:-1] + "."


def fix_omml_script_runs(root):
    """Fix latent OMML bug where <m:scr m:val='script'/> wrapped non-letter symbols (e.g., '∈I={' and '∈I.'),
    which causes PDF converters like LibreOffice to render red missing-glyph boxes.
    Splits any such <m:r> so <m:scr m:val='script'/> applies strictly to ASCII letters only.
    """
    m_rpr_tag = f"{{{M_NS}}}rPr"
    m_scr_tag = f"{{{M_NS}}}scr"
    m_t_tag = f"{{{M_NS}}}t"
    fixed_count = 0
    for mr in list(root.xpath(".//m:r[m:rPr/m:scr[@m:val='script']]", namespaces=NS)):
        t_el = mr.find(m_t_tag)
        if t_el is None or not t_el.text:
            continue
        txt = t_el.text
        if all(ch.isascii() and ch.isalpha() for ch in txt):
            continue
        parts = re.findall(r"[A-Za-z]+|[^A-Za-z]+", txt)
        if len(parts) <= 1:
            continue
        parent = mr.getparent()
        idx = list(parent).index(mr)
        parent.remove(mr)
        for off, part in enumerate(parts):
            new_r = deepcopy(mr)
            new_t = new_r.find(m_t_tag)
            new_t.text = part
            if not (part.isascii() and part.isalpha()):
                rpr = new_r.find(m_rpr_tag)
                if rpr is not None:
                    scr = rpr.find(m_scr_tag)
                    if scr is not None:
                        rpr.remove(scr)
            parent.insert(idx + off, new_r)
        fixed_count += 1
    return fixed_count


def update_complexity_omml(eq_tbl):
    """Update O(P log(1+P) + H log(1+H)) -> O(1 + P log(1+P) + H log(1+H)) natively in OMML."""
    om = eq_tbl.xpath(".//m:oMath", namespaces=NS)[0]
    ds = om.xpath(".//m:d", namespaces=NS)
    assert len(ds) >= 2, "Expected nested m:d delimiters in complexity equation"
    outer_e = ds[0].find(f"{{{M_NS}}}e")
    inner_e = ds[1].find(f"{{{M_NS}}}e")
    inner_runs = list(inner_e)
    outer_e.insert(0, deepcopy(inner_runs[0]))
    outer_e.insert(1, deepcopy(inner_runs[1]))


def split_wide_equations_omml(eq8_tbl, eq15_tbl, eq28_tbl, eq30_tbl):
    """Split wide single-line display equations (8), (28), and (30) natively in OMML and tighten (15)
    so they never overflow a 3.5-inch IEEE two-column layout in Word or any PDF renderer.
    """
    # 1. Equation (8): split into 3 stacked lines: u_{c,i} (0..6), v_{c,i} (8..14), noise distribution (16..23)
    tc_mid8 = eq8_tbl.findall(w_tag("tr"))[0].findall(w_tag("tc"))[1]
    p1 = tc_mid8.find(w_tag("p"))
    om1 = p1.xpath(".//m:oMath", namespaces=NS)[0]
    if len(list(om1)) == 24:
        p2 = deepcopy(p1)
        p3 = deepcopy(p1)
        om2 = p2.xpath(".//m:oMath", namespaces=NS)[0]
        om3 = p3.xpath(".//m:oMath", namespaces=NS)[0]
        for c in list(om1)[7:]:
            om1.remove(c)
        for c in list(om2)[15:]:
            om2.remove(c)
        for c in list(om2)[:8]:
            om2.remove(c)
        for c in list(om3)[:16]:
            om3.remove(c)
        tc_mid8.append(p2)
        tc_mid8.append(p3)

    # 2. Equation (15): replace wide quad spaces (\u2001) with compact spaces (\u2004) so row 0 fits 3.5 in cleanly
    for t_el in eq15_tbl.xpath(".//m:t", namespaces=NS):
        if t_el.text and "\u2001" in t_el.text:
            t_el.text = t_el.text.replace("\u2001", "\u2004")

    # 3. Equation (28): split T_{c,i} = (t-a_i) + tau_pi + r_i (0..6) and + W_{c,i}(m_{c,i}) + c_{c,i} + m_{c,i} + m_{n,i} (7..16)
    tc_mid28 = eq28_tbl.findall(w_tag("tr"))[0].findall(w_tag("tc"))[1]
    p28_1 = tc_mid28.find(w_tag("p"))
    om28_1 = p28_1.xpath(".//m:oMath", namespaces=NS)[0]
    if len(list(om28_1)) == 17:
        p28_2 = deepcopy(p28_1)
        om28_2 = p28_2.xpath(".//m:oMath", namespaces=NS)[0]
        for c in list(om28_1)[7:]:
            om28_1.remove(c)
        for c in list(om28_2)[:7]:
            om28_2.remove(c)
        tc_mid28.append(p28_2)

    # 4. Equation (30): split long 'if ...' conjunction in mr[0] into 4 ordered rows inside <m:m>
    # IMPORTANT: parent <m:m> has <m:mPr> at index 0, so always insert relative to list(parent).index(mr0)!
    mrs30 = eq30_tbl.xpath(".//m:mr", namespaces=NS)
    if len(mrs30) == 2:
        mr0 = mrs30[0]
        parent_m = mr0.getparent()
        mr0_idx = list(parent_m).index(mr0)
        es0 = mr0.findall(f"{{{M_NS}}}e")
        e_cond = es0[1]
        if len(list(e_cond)) == 22:
            # Row slices: [0:4] "if g_i > 0 ", [4:8] "∧ (Γ_i ≥ θ_g ∨ T_{e,i} > D) ",
            #             [8:13] "∧ T_{c,i} ≤ D ", [13:22] "∧ c_{c,i} + m_{c,i} ≤ B_rem(t),"
            slices = [(4, 8), (8, 13), (13, 22)]
            cont_rows = []
            for lo, hi in slices:
                mr_c = deepcopy(mr0)
                es_c = mr_c.findall(f"{{{M_NS}}}e")
                for c in list(es_c[0]):
                    es_c[0].remove(c)
                ch_c = list(es_c[1])
                for c in ch_c[hi:]:
                    es_c[1].remove(c)
                for c in ch_c[:lo]:
                    es_c[1].remove(c)
                cont_rows.append(mr_c)
            for c in list(e_cond)[4:]:
                e_cond.remove(c)
            for offset, mr_c in enumerate(cont_rows, start=1):
                parent_m.insert(mr0_idx + offset, mr_c)


def add_panda_to_table_1(tbl1):
    """Insert already-cited Panda et al. [7] into Table 1 right after RouteLMT [4] for sharper positioning."""
    rows = tbl1.findall(w_tag("tr"))
    assert len(rows) == 10, f"Expected 10 rows in Table 1, got {len(rows)}"
    new_tr = deepcopy(rows[2])
    panda_cells = [
        "Panda et al. [7]",
        "Online budget-aware LLM routing",
        "Task utility under cost cap",
        "Cumulative query cost (known pre-call or discrete)",
        "Online threshold adaptation; no in-flight time reservation",
    ]
    for tc, txt in zip(new_tr.findall(w_tag("tc")), panda_cells, strict=True):
        set_plain_text(tc.find(w_tag("p")), txt)
    tbl1.insert(list(tbl1).index(rows[2]) + 1, new_tr)


def build_table_13(template_tbl12):
    """Clone Table 12 styling to build Table 13 (Panel A: Online Baselines; Panel B: Expanded 18-Policy Pareto)."""
    tbl = deepcopy(template_tbl12)
    orig_rows = tbl.findall(w_tag("tr"))
    header_tr = deepcopy(orig_rows[0])
    body_tr = deepcopy(orig_rows[1])
    for tr in orig_rows:
        tbl.remove(tr)

    # Adjust tblGrid for 5 columns (matching total width of Table 12)
    grid = tbl.find(w_tag("tblGrid"))
    orig_cols = grid.findall(w_tag("gridCol"))
    total_w = sum(int(c.get(w_tag("w"), "2000")) for c in orig_cols)
    col_widths = [int(total_w * f) for f in (0.28, 0.18, 0.18, 0.18, 0.18)]
    col_widths[-1] = total_w - sum(col_widths[:-1])
    for c in orig_cols:
        grid.remove(c)
    for w_val in col_widths:
        gc = etree.SubElement(grid, w_tag("gridCol"))
        gc.set(w_tag("w"), str(w_val))

    def make_row(cells_text: list[str], is_header: bool = False, bold_row: bool = False, span_all: bool = False):
        tr = deepcopy(header_tr if is_header else body_tr)
        tcs = tr.findall(w_tag("tc"))
        # Ensure we have 5 cells by cloning/trimming
        while len(tcs) < 5:
            tr.append(deepcopy(tcs[-1]))
            tcs = tr.findall(w_tag("tc"))
        while len(tcs) > 5:
            tr.remove(tcs[-1])
            tcs = tr.findall(w_tag("tc"))

        if span_all:
            # Merge all 5 cells into 1 banner cell for Panel A / Panel B headers
            for extra_tc in tcs[1:]:
                tr.remove(extra_tc)
            tc0 = tcs[0]
            tcpr = tc0.find(w_tag("tcPr"))
            if tcpr is None:
                tcpr = etree.Element(w_tag("tcPr"))
                tc0.insert(0, tcpr)
            tcw = tcpr.find(w_tag("tcW"))
            if tcw is not None:
                tcw.set(w_tag("w"), str(total_w))
            gs = tcpr.find(w_tag("gridSpan"))
            if gs is None:
                gs = etree.SubElement(tcpr, w_tag("gridSpan"))
            gs.set(w_tag("val"), "5")
            p0 = tc0.find(w_tag("p"))
            set_plain_text(p0, cells_text[0], bold=True, italic=True)
            return tr

        for idx, (tc, txt) in enumerate(zip(tcs, cells_text, strict=True)):
            tcpr = tc.find(w_tag("tcPr"))
            if tcpr is not None:
                tcw = tcpr.find(w_tag("tcW"))
                if tcw is not None:
                    tcw.set(w_tag("w"), str(col_widths[idx]))
            p = tc.find(w_tag("p"))
            set_plain_text(p, txt, bold=(is_header or bold_row))
        return tr

    # Header row
    tbl.append(
        make_row(
            [
                "Policy / Comparison",
                "Clean Primary",
                "Clean Repro",
                "Hist. Contended",
                "Key Notes",
            ],
            is_header=True,
        )
    )

    # Panel A: Online Competitive Baselines — 100% programmatically read from verified ExpC CSV!
    df_c = pd.read_csv(ROOT / "04_统计分析/Algorithms补充实验/ExpC_三轨迹在线竞争基准对比与配对区间.csv")
    df_p = pd.read_csv(ROOT / "04_统计分析/Algorithms补充实验/ExpC_扩展18策略预算可行Pareto前沿统计.csv")
    df_p18 = df_p[df_p["policy_pool"] == "expanded_18_policies"]
    traces3 = ["Clean Primary", "Clean Repro", "Historical Contended"]
    assert set(traces3).issubset(set(df_c["trace"].unique()))
    assert len(df_p18) == 54, f"Expected 54 rows (18 policies x 3 traces) in expanded Pareto CSV, got {len(df_p18)}"

    def fmt_p1_and_grid(pol_key: str) -> tuple[list[str], str]:
        p1_cells = []
        grid_vals = []
        for tr_name in traces3:
            if pol_key == "adaptive":
                r_bs = df_c[(df_c["trace"] == tr_name) & (df_c["slice"] == "P1_5pct_plus30") & (df_c["comparator"] == "fixed95") & (df_c["metric"] == "budget_satisfied")].iloc[0]
                r_ov = df_c[(df_c["trace"] == tr_name) & (df_c["slice"] == "P1_5pct_plus30") & (df_c["comparator"] == "fixed95") & (df_c["metric"] == "cumulative_overrun_s")].iloc[0]
                r_gr = df_c[(df_c["trace"] == tr_name) & (df_c["slice"] == "ALL_144_CONDITIONS") & (df_c["comparator"] == "fixed95") & (df_c["metric"] == "budget_satisfied")].iloc[0]
                bs_v, ov_v, gr_v = float(r_bs["adaptive_mean"]), float(r_ov["adaptive_mean"]), float(r_gr["adaptive_mean"])
            else:
                r_bs = df_c[(df_c["trace"] == tr_name) & (df_c["slice"] == "P1_5pct_plus30") & (df_c["comparator"] == pol_key) & (df_c["metric"] == "budget_satisfied")].iloc[0]
                r_ov = df_c[(df_c["trace"] == tr_name) & (df_c["slice"] == "P1_5pct_plus30") & (df_c["comparator"] == pol_key) & (df_c["metric"] == "cumulative_overrun_s")].iloc[0]
                r_gr = df_c[(df_c["trace"] == tr_name) & (df_c["slice"] == "ALL_144_CONDITIONS") & (df_c["comparator"] == pol_key) & (df_c["metric"] == "budget_satisfied")].iloc[0]
                bs_v, ov_v, gr_v = float(r_bs["comparator_mean"]), float(r_ov["comparator_mean"]), float(r_gr["comparator_mean"])
            p1_cells.append(f"{bs_v:.2f}% ({ov_v:.3f} s)")
            grid_vals.append(f"{gr_v:.2f}%")
        return p1_cells, f"Full-grid sat: {' / '.join(grid_vals)}"

    tbl.append(
        make_row(
            ["Panel A: P1 (5% budget, +30% cloud time; 120 replays) & Full-Grid (1,440 replays) Compliance / Overrun"],
            span_all=True,
        )
    )
    panel_a_specs = [
        ("adaptive", "Adaptive (proposed)", None, True),
        ("aci_router", "ACI-based Router (γ = 0.01)", None, False),
        ("rolling95", "Rolling P95", None, False),
        ("rolling90", "Rolling P90", None, False),
        ("rolling85", "Rolling P85", None, False),
        ("feedback_only", "Feedback-Only (no pressure)", None, False),
        ("fixed95", "Fixed P95 (offline margin)", None, False),
        ("call_ratio_ledger", "Call-Ratio + Ledger (η = 0.02)", "Zero-margin compute ledger added", False),
        ("call_ratio", "Call-Ratio Router (η = 0.02)", None, False),
    ]
    for p_key, p_lbl, custom_note, is_bold in panel_a_specs:
        c3, gnote = fmt_p1_and_grid(p_key)
        if p_key == "call_ratio":
            r_p2 = df_c[(df_c["trace"] == "Clean Primary") & (df_c["slice"] == "P2_20pct_step") & (df_c["comparator"] == "call_ratio") & (df_c["metric"] == "budget_satisfied")].iloc[0]
            r_gr = df_c[(df_c["trace"] == "Clean Primary") & (df_c["slice"] == "ALL_144_CONDITIONS") & (df_c["comparator"] == "call_ratio") & (df_c["metric"] == "budget_satisfied")].iloc[0]
            gnote = f"{float(r_p2['comparator_mean']):.2f}% sat in P2; {float(r_gr['comparator_mean']):.2f}% full-grid"
        note_str = custom_note if custom_note is not None else gnote
        tbl.append(make_row([p_lbl, *c3, note_str], bold_row=is_bold))

    # Automated sanity check on the 5 previously-corrected Panel A numbers!
    r85_hist = df_c[(df_c["trace"] == "Historical Contended") & (df_c["slice"] == "P1_5pct_plus30") & (df_c["comparator"] == "rolling85") & (df_c["metric"] == "budget_satisfied")].iloc[0]
    assert abs(float(r85_hist["comparator_mean"]) - 85.833333) < 1e-3

    # Panel B: Expanded 18-Policy Budget Feasibility & 3-Objective Pareto Frontier (read directly from CSV!)
    tbl.append(
        make_row(
            ["Panel B: Expanded 18-Policy 10/10 Budget-Feasible Coverage & 3-Objective Pareto Frontier (of 144 conditions)"],
            span_all=True,
        )
    )
    panel_b_specs = [
        ("adaptive", "Adaptive (proposed)", "Widest 10/10 coverage in 18-policy pool", True),
        ("rolling95", "Rolling P95", "Highest 3-obj. Pareto count (lower spend)", False),
        ("fixed95", "Fixed P95", "Static high-quantile baseline", False),
        ("aci_router", "ACI-based Router", "Higher P2 timely COMET (+0.0030)", False),
        ("rolling90", "Rolling P90", "Fixed-quantile online window", False),
        ("feedback_only", "Feedback-Only", "Mechanism ablation (no pressure)", False),
        ("call_ratio_ledger", "Call-Ratio + Ledger", "Call quota + zero-margin ledger", False),
        ("call_ratio", "Call-Ratio Router", "Call-count quota only", False),
    ]
    for p_key, p_lbl, b_note, is_bold in panel_b_specs:
        b_cells = []
        for tr_name in traces3:
            rp = df_p18[(df_p18["trace"] == tr_name) & (df_p18["policy"] == p_key)].iloc[0]
            b_cells.append(f"{int(rp['feasible_conditions'])} feas. / {int(rp['pareto_feasible_conditions'])} Pareto")
        tbl.append(make_row([p_lbl, *b_cells, b_note], bold_row=is_bold))

    return tbl


def clone_figure_6_paragraph(fig5_p, new_rid: str, caption_text: str):
    """Clone Figure 5 paragraph (drawing + caption), swap image rId to new_rid, scale height cleanly, update caption."""
    fig6_p = deepcopy(fig5_p)
    with Image.open(FIG6_PATH) as im:
        w_px, h_px = im.size
    aspect = h_px / w_px

    # Update drawing blip r:embed and extents cx/cy
    for blip in fig6_p.xpath(".//a:blip", namespaces=NS):
        blip.set(f"{{{R_NS}}}embed", new_rid)
    for ext in fig6_p.xpath(".//wp:extent | .//a:ext", namespaces=NS):
        cx = int(ext.get("cx", "5400000"))
        cy = int(round(cx * aspect))
        ext.set("cy", str(cy))
    for docpr in fig6_p.xpath(".//wp:docPr", namespaces=NS):
        docpr.set("id", "606")
        docpr.set("name", "Figure 6")

    # Replace text runs after the drawing run with the new caption (rendering subscripts/superscripts natively)
    drawing_seen = False
    runs = fig6_p.findall(w_tag("r"))
    base_cap_rpr = None
    removed_any = False
    for r in runs:
        if r.find(w_tag("drawing")) is not None:
            drawing_seen = True
            continue
        if drawing_seen:
            if r.find(w_tag("t")) is not None:
                if base_cap_rpr is None:
                    rpr = r.find(w_tag("rPr"))
                    base_cap_rpr = deepcopy(rpr) if rpr is not None else None
                fig6_p.remove(r)
                removed_any = True
            elif removed_any:
                fig6_p.remove(r)
    pos = 0
    for m in _MATH_SCRIPT_RE.finditer(caption_text):
        if m.start() > pos:
            _append_run(fig6_p, caption_text[pos : m.start()], base_cap_rpr, False, False, None)
        tok = m.group(0)
        va = "subscript" if tok.startswith("_") else "superscript"
        val = tok[2:-1] if tok[1] == "{" else tok[1:]
        _append_run(fig6_p, val, base_cap_rpr, False, False, va)
        pos = m.end()
    if pos < len(caption_text):
        _append_run(fig6_p, caption_text[pos:], base_cap_rpr, False, False, None)
    return fig6_p


def rewrite_manuscript():
    assert BACKUP_DOCX.exists(), f"Missing backup: {BACKUP_DOCX}"
    with zipfile.ZipFile(BACKUP_DOCX, "r") as zin:
        doc_xml = zin.read("word/document.xml")
        rels_xml = zin.read("word/_rels/document.xml.rels")
        all_entries = {name: zin.read(name) for name in zin.namelist()}

    root = etree.fromstring(doc_xml)
    body = root.find(w_tag("body"))

    # Templates cloned from original document so every new paragraph matches 100% of original formatting
    h2_tpl = body[38]    # "3.1. Cloud–Edge System Architecture"
    body_tpl = body[39]  # Standard body paragraph
    cap_tpl = body[209]  # "Table 12. ..." caption paragraph
    note_tpl = body[205] # "Note. ..." table footnote paragraph

    # =========================================================================
    # STEP 1: Section 3.5 & 3.6 + Eq. (15) + Table 2 (indices 79, 85-92)
    # =========================================================================
    # Clean 9-decimal 0.940155537 s in [079] -> 0.9402 s (keeping exact notation)
    for t_el in body[79].iter():
        if t_el.tag.endswith("}t") and t_el.text and "0.940155537" in t_el.text:
            t_el.text = t_el.text.replace("0.940155537", "0.9402")
    # [083] Section 3.5: soften "to prevent budget overruns" -> "to reduce budget-overrun risk" (preserving inline OMML)
    for t_el in body[83].iter():
        if t_el.tag.endswith("}t") and t_el.text and "to prevent budget overruns" in t_el.text:
            t_el.text = t_el.text.replace("to prevent budget overruns", "to reduce budget-overrun risk")

    # Eq (15) OMML update
    update_equation_15(body[86], body[89])

    # [085] Section 3.6 intro paragraph
    set_plain_text(
        body[85],
        "Let Π_online denote the class of non-anticipating online offloading policies whose decisions depend strictly on "
        "runtime information available at decision time t (pre-decoding predictions, observed queue states, network-state "
        "signals, completed service-time residuals, and the cloud budget ledger). The online offloading problem is formulated "
        "as the maximization of expected timely delivered translation quality subject to a cumulative cloud computation budget:",
    )

    # [087] Section 3.6 post-Eq (15) explanation (3-layer distinction per consensus)
    set_plain_text(
        body[87],
        "where 1{·} is the indicator function and the expectation is taken over exogenous task arrivals, network delays, and "
        "realized service times under the FIFO queue dynamics of Equations (8)–(11). Three distinct layers must be separated: "
        "(i) Equation (15) specifies the ideal optimization objective and cumulative actual compute budget constraint; (ii) because "
        "realized quality gains g_i, computation times c_{j,i}, and future queue states are unknown at admission, Section 4 "
        "addresses this problem heuristically through prediction-based deadline screening and risk-aware budget reservation rather "
        "than exact optimization with complete information; and (iii) realized budget compliance and overrun are evaluated ex post "
        "from actual cloud service times. Accordingly, the online reservation rule mitigates overrun risk without guaranteeing "
        "budget satisfaction on every sample path.",
    )

    # [092] Table 2: update row with π, Π_online, ϵ -> remove unused ϵ
    t2_rows = body[92].findall(w_tag("tr"))
    for tr in t2_rows:
        row_txt = "".join(el.text for el in tr.iter() if el.text and el.tag.endswith("}t"))
        if "target deadline-miss rate" in row_txt:
            tcs = tr.findall(w_tag("tc"))
            set_plain_text(tcs[0].find(w_tag("p")), "π, Π_online")
            set_plain_text(tcs[1].find(w_tag("p")), "Online policy and non-anticipating admissible policy class")

    # Also update Section 3.1 [041] to replace "causal" / clarify trace-driven DES
    set_plain_text(
        body[41],
        "To enable controlled paired algorithm evaluation under common random numbers (CRN) across 144 operating conditions "
        "and nonstationary compute-time shifts, the evaluation testbed combines real local model inference profiling and "
        "loopback HTTP measurements with trace-driven discrete-event simulation of task arrivals, wide-area network delays, "
        "FIFO node queueing, and cloud compute-time shifts.",
    )

    # =========================================================================
    # STEP 2: Chapter 4 + New Section 4.7 Analytical Properties
    # =========================================================================
    set_plain_text(body[93], "4. Proposed Adaptive Online Offloading Algorithm", bold=True)
    set_plain_text(body[94], "4.1. Overview of the Proposed Algorithm", bold=True)

    # Update [149], [150] OMML, and [151] complexity clarification per final consensus
    set_plain_text(
        body[149],
        "Let P denote the total number of active, queued, and in-transit tasks across both nodes (including completed cloud "
        "tasks whose responses have not yet returned and whose reservations remain unsettled), and let H = max(H_e, H_c) ≤ H_max "
        "be the current size of the online residual window. Queue-delay estimation sorts in-transit requests by estimated upload "
        "completion time and scans the FIFO service sequence, while empirical quantile estimation sorts the recent residual "
        "window. After processing pending state-update events and excluding feature extraction and predictor inference, the "
        "admission calculation has time complexity:",
    )
    update_complexity_omml(body[150])
    set_plain_text(
        body[151],
        "The pressure calculation, budget ledger update, and admission checks require O(1) operations. Because the offline "
        "development residual array is pre-sorted once and cached at initialization (supporting O(1) order-statistic lookup) and "
        "the online window satisfies H ≤ 48, the per-decision residual-quantile overhead is strictly bounded. Storing active, "
        "queued, and in-transit task states (including unsettled cloud reservations awaiting response return) and bounded "
        "residual histories requires O(P + H) online controller working memory (excluding fixed read-only calibration data; full "
        "batch logging in the discrete-event simulator additionally scales as O(N)). Feature extraction, predictor inference, "
        "and translation decoding overheads are measured and accounted for separately in Section 5.",
    )

    # Prepare new Section 4.7 paragraphs (to insert right after [151])
    sec47_elems = [
        clone_paragraph(h2_tpl, [("4.7. Analytical Properties", True, False)]),
        clone_paragraph(
            body_tpl,
            [
                (
                    "To clarify the structural behavior of Algorithm 1 without modifying the frozen admission rules, we establish "
                    "four analytical properties directly from Equations (18)–(30) and the implemented queue and ledger transitions.",
                    False,
                    False,
                )
            ],
        ),
        clone_paragraph(
            body_tpl,
            [
                ("Proposition 1 (Hard-Deadline Screening Invariance). ", True, False),
                (
                    "Assume that (i) deadline pressure p_d in Equation (21) enters the controller solely through the dynamic risk "
                    "quantile q_i in Equation (24); (ii) computed safety margins are nonnegative (m_{c,i} ≥ 0, m_{n,i} ≥ 0); "
                    "(iii) guarded cloud waiting-time estimation is monotonically non-decreasing in the cloud safety margin "
                    "(W_{c,i}(m_{c,i}) ≥ W_{c,i}^0); (iv) edge fallback records zero edge safety margin in the residual tracker "
                    "and does not propagate q_i into subsequent residual or ledger states; and (v) the two controllers share the "
                    "same realization of all exogenous inputs, including task arrivals, per-task service times, network delays, "
                    "and any exogenous random draws, as well as identical prediction outputs and controller decision overhead τ_π. "
                    "Then removing p_d from Equation (24) leaves the entire batch dispatch sequence {z_i}_{i=1}^N, budget ledger "
                    "trajectory, and all end-to-end performance metrics sample-path identical.",
                    False,
                    True,
                ),
            ],
        ),
        clone_paragraph(
            body_tpl,
            [
                ("Proof. ", True, True),
                (
                    "Let T_i^0 = t − a_i + τ_π + r_i + W_{c,i}^0 + ĉ_{c,i} denote the zero-margin cloud response-time estimate. "
                    "Because ĉ_{c,i} ≥ c_min > 0, Equation (21) yields p_d > 0 if and only if T_i^0 > D. Under conditions (ii) and "
                    "(iii), the guarded response-time estimate satisfies T̂_{c,i} = t − a_i + τ_π + r_i + W_{c,i}(m_{c,i}) + "
                    "ĉ_{c,i} + m_{c,i} + m_{n,i} ≥ T_i^0 > D whenever p_d > 0. Thus every task with p_d > 0 is already rejected "
                    "by the hard cloud deadline gate T̂_{c,i} ≤ D in Equation (30), regardless of whether p_d inflates q_i. "
                    "For tasks with p_d = 0, removing p_d leaves q_i unchanged. By conditions (iv)–(v), rejected tasks route to "
                    "the edge with identical queue, ledger, and residual transitions, so induction over i = 1, ..., N establishes "
                    "sample-path dispatch invariance. This property demonstrates that p_d is structurally redundant under hard "
                    "deadline screening (verified to zero task-level dispatch divergence across all 2,649,600 development and "
                    "held-out decisions in Supplementary Table S2), rather than claiming an independent routing benefit for p_d. □",
                    False,
                    False,
                ),
            ],
        ),
        clone_paragraph(
            body_tpl,
            [
                ("Proposition 2 (Residual-Dependent Upper Bound on Budget Overrun). ", True, False),
                (
                    "Let S(t) = U(t) + R(t) denote total committed cloud compute at time t under exact arithmetic, where every "
                    "cloud admission satisfies S(t^+) ≤ B and no task bypasses the admission gate. Let C = {i ∈ I : z_i = 1} be "
                    "the realized set of cloud-admitted tasks. Then the final batch budget overrun O = max(0, U_end − B) satisfies "
                    "the deterministic residual-dependent inequality O ≤ ∑_{i ∈ C} max(0, ξ_{c,i} − m_{c,i}).",
                    False,
                    True,
                ),
            ],
        ),
        clone_paragraph(
            body_tpl,
            [
                ("Proof. ", True, True),
                (
                    "Track the positive excess E(t) = max(0, S(t) − B) across the ordered sequence of admission and settlement "
                    "events, starting from S(0) = 0 and E(0) = 0. At any cloud admission event for task i, Equation (30) requires "
                    "U(t) + R(t) + ĉ_{c,i} + m_{c,i} ≤ B, so S(t^+) ≤ B and E(t^+) = 0 ≤ E(t^-). At any cloud settlement event "
                    "for task i ∈ C, reservation ĉ_{c,i} + m_{c,i} is released from R(t) and actual service time c_{c,i} is added "
                    "to U(t), changing total commitment by ΔS_i = c_{c,i} − (ĉ_{c,i} + m_{c,i}) = ξ_{c,i} − m_{c,i}. Using the "
                    "subadditivity of the positive-part operator (x + y)^+ ≤ x^+ + y^+, each settlement increases E(t) by at most "
                    "max(0, ξ_{c,i} − m_{c,i}). When all admitted tasks have settled, R(t_end) = 0 and S(t_end) = U_end, yielding "
                    "O = E(t_end) ≤ ∑_{i ∈ C} max(0, ξ_{c,i} − m_{c,i}). In particular, if ξ_{c,i} ≤ m_{c,i} for all i ∈ C, then "
                    "O = 0 regardless of in-flight concurrency. Note that this is a residual-dependent deterministic inequality "
                    "rather than a constant worst-case bound or probabilistic coverage guarantee; numerical simulations apply a "
                    "floating-point tolerance of 10^{-10} s when checking feasibility. □",
                    False,
                    False,
                ),
            ],
        ),
        clone_paragraph(
            body_tpl,
            [
                ("Proposition 3 (In-Flight Budget Blindness without Reservation). ", True, False),
                (
                    "Under an admission check that verifies only settled cloud consumption U(t) + ĉ_{c,i} ≤ B (i.e., R(t) ≡ 0) "
                    "without accounting for concurrent in-flight tasks, strictly positive budget overrun can occur even when "
                    "computation-time predictions are exact (ξ_{c,i} ≡ 0).",
                    False,
                    True,
                ),
            ],
        ),
        clone_paragraph(
            body_tpl,
            [
                ("Constructive Counterexample. ", True, True),
                (
                    "Consider budget B = 1.0 s and three tasks arriving at t = 0.0, 0.1, and 0.2 s, each with exact predicted and "
                    "actual cloud duration ĉ_{c,i} = c_{c,i} = 0.8 s (ξ_{c,i} = 0) and zero transmission delay. Because the first "
                    "task does not complete until t = 0.8 s, settled consumption remains U(t) = 0 at t = 0.0, 0.1, and 0.2 s. "
                    "A confirmed-only budget gate admits all three tasks (consuming 2.4 s and incurring a 1.4 s overrun), whereas "
                    "the reserve-and-settle ledger commits R(0^+) = 0.8 s after the first admission, rejects the second and third "
                    "tasks, and incurs 0.0 s overrun. This counterexample shows that exact service-time prediction alone does not "
                    "protect a confirmed-consumption-only gate from overlapping in-flight commitments, and illustrates how "
                    "explicit reservation closes this accounting gap. □",
                    False,
                    False,
                ),
            ],
        ),
        clone_paragraph(
            body_tpl,
            [
                ("Proposition 4 (Monotonicity, Sensitivity of Guarded Queue Estimates, and Bounded Risk States). ", True, False),
                (
                    "For any decision state at time t and any two safety margins m_2 ≥ m_1 ≥ 0, the guarded FIFO waiting-time "
                    "estimator W_j(m) satisfies 0 ≤ W_j(m_2) − W_j(m_1) ≤ M_ahead(t)(m_2 − m_1), where M_ahead(t) is the number "
                    "of active, queued, and earlier-arriving in-transit tasks ahead of the arriving request at node j. Moreover, "
                    "under Table 3 parameters, the EWMA exceedance state satisfies v_c ∈ [0, 1], the dynamic risk quantile "
                    "satisfies q_i ∈ [0.80, 0.98], and the finite-window shrinkage weight satisfies w_j = n_j/(n_j + 24) ∈ [0, 2/3].",
                    False,
                    True,
                ),
            ],
        ),
        clone_paragraph(
            body_tpl,
            [
                ("Proof. ", True, True),
                (
                    "In the FIFO projection, the projected upload completion time of every in-transit task and the arriving task's "
                    "ready time t_ready do not depend on m. Starting from the active task's remaining duration "
                    "max(c_min, ĉ_act + m − Δt_act) (piecewise-linear, non-decreasing in m with slope in {0, 1}), each queued "
                    "task adds ĉ_k + m (slope +1), and each earlier in-transit task updates availability via "
                    "a_new(m) = max(a_prev(m), t̂_k) + ĉ_k + m. Taking the maximum with a constant preserves continuity and "
                    "monotonicity and does not increase the Lipschitz constant of the varying argument; adding ĉ_k + m increases "
                    "that constant by at most one, yielding 0 ≤ W_j(m_2) − W_j(m_1) ≤ M_ahead(t)(m_2 − m_1) (verified across 300 "
                    "states; this characterizes estimator sensitivity rather than implying queue stability). Finally, since "
                    "v_0 = 0.10 ∈ [0, 1] and Equation (20) is a convex combination of v_c and an indicator in {0, 1}, v_c ∈ [0, 1] "
                    "by induction; Equation (24) explicitly clips q_i to [0.80, 0.98]; and for 0 ≤ n_j ≤ H_max = 48, "
                    "w_j = n_j/(n_j + 24) increases monotonically from 0 to 48/72 = 2/3 (inclusive; finite-window shrinkage "
                    "bounds the online weight without claiming asymptotic statistical consistency). □",
                    False,
                    False,
                ),
            ],
        ),
    ]

    # =========================================================================
    # STEP 3: Chapter 5 edits + New Section 5.9 + Figure 6 + Table 13
    # =========================================================================
    # Split wide display equations (8), (15), (28), and (30) natively in OMML and insert Panda et al. [7] into Table 1
    split_wide_equations_omml(body[67], body[86], body[134], body[139])
    add_panda_to_table_1(body[36])
    # Expand first-use acronyms cleanly: SLO in [031], COMET in [049], RTT in [068], MAE in [103], HY-MT1.5 repo & FLORES+ isolation in [103]/[155]
    for t_el in body[31].iter():
        if t_el.tag.endswith("}t") and t_el.text and "SLO" in t_el.text:
            t_el.text = t_el.text.replace("SLO", "service-level objective (SLO)", 1)
            break
    for t_el in body[49].iter():
        if t_el.tag.endswith("}t") and t_el.text and "COMET-DA" in t_el.text:
            t_el.text = t_el.text.replace(
                "COMET-DA", "Cross-lingual Optimized Metric for Evaluation of Translation (COMET-DA)", 1
            )
            break
    for t_el in body[68].iter():
        if t_el.tag.endswith("}t") and t_el.text and "RTT" in t_el.text:
            t_el.text = t_el.text.replace("RTT", "round-trip time (RTT)", 1)
            break
    for t_el in body[103].iter():
        if t_el.tag.endswith("}t") and t_el.text and "based on MAE" in t_el.text:
            t_el.text = t_el.text.replace("based on MAE", "based on mean absolute error (MAE)", 1)
            break
    set_plain_text(
        body[155],
        "Initial model profiling compares frozen checkpoints of OPUS-MT (Helsinki-NLP/opus-mt-en-zh [26], revision 408d9bc4, "
        "FP32 greedy decoding), NLLB-200-distilled-600M (facebook/nllb-200-distilled-600M [30], revision f8d333a0), and "
        "HY-MT1.5-1.8B (tencent/HY-MT1.5-1.8B, revision dbad0378, BF16 official sampling configuration: top-k = 20, "
        "top-p = 0.6, temperature = 0.7, repetition penalty = 1.05), from which OPUS-MT and HY-MT1.5 are selected as the "
        "edge–cloud pair. All inference measurements run locally using Metal Performance Shaders (MPS) with batch size 1, "
        "a maximum generation length of 256 new tokens, and three repetitions per sentence. Translation quality is evaluated "
        "using COMET-DA [27], sentence-level chrF++ [31], and corpus BLEU [32], with the latter two metrics computed using "
        "SacreBLEU [33]. No translation model weights are pretrained or fine-tuned on FLORES+ [29]; external scalar routing "
        "regressors are fitted strictly on 917 article-grouped dev sentences, isolated at the source-article level from the "
        "598-sentence devtest development cohort and the 414-sentence final held-out cohort.",
    )
    # Clarify offline Table 7 20%-additional-over-edge budget vs online Table 4/8+ 20%-of-nominal-cloud budget
    for t_el in body[178].iter():
        if t_el.tag.endswith("}t") and t_el.text and "all-OPUS-MT execution" in t_el.text:
            t_el.text = t_el.text.replace(
                "all-OPUS-MT execution",
                "all-OPUS-MT execution (distinct from the online budget B defined in Equation (12) as β of nominal all-cloud compute)",
                1,
            )
            break

    # [156] Section 5.1: clarify step cuts come from 598-task dev horizon & clean terminology
    set_plain_text(
        body[156],
        "In the trace-driven discrete-event simulation, each simulated request uses paired computation-time and quality "
        "observations from the same measured repetition, together with loopback HTTP/1.1 overheads (median 0.285 ms for "
        "OPUS-MT and 0.487 ms for HY-MT1.5) and calibrated controller prediction and decision times (mean end-to-end "
        "controller latency ~16.06 ms on Development and ~24.60 ms in Clean Primary P1 including feature extraction and "
        "predictor inference, versus 7.125 μs assigned policy-rule overhead). The experimental grid "
        "covers three reference nominal load indices (ρ ∈ {0.45, 0.80, 1.10}, corresponding to 4.26, 7.57, and 10.41 requests/s "
        "relative to the development median edge time of 0.1057 s), two arrival processes (Poisson and two-state "
        "Markov-modulated Poisson process [MMPP]), two "
        "cloud network scenarios (near and variable RTT), three cloud budgets (5%, 10%, and 20% of nominal all-cloud compute), "
        "and four cloud service-time conditions: original (1.00×), constant slowdowns (+15% and +30%), and nonstationary step "
        "slowdowns (1.00 → 1.15 → 1.30 transitioning at fixed absolute clock thresholds 598/(3λ) and 1196/(3λ) inherited from "
        "the 598-task development horizon, with remaining in-flight work scaled proportionally across transitions). The relative "
        "deadline is fixed at D = 1.480425 s (equal to the development 90th-percentile cloud time plus median edge time).",
    )

    # [157] Section 5.1: objective description of Historical Contended trace (without unverified root-cause assertion)
    set_plain_text(
        body[157],
        "Combining these factors yields 144 operating conditions across 10 common random number (CRN) seeds. Development "
        "evaluation covers 23,040 replays across 16 policies (13,777,920 decisions). Pre-locked final held-out evaluation "
        "runs 14,400 replays per trace across 10 policies (5,961,600 decisions) under two complementary edge-timing "
        "regimes sharing identical frozen predictors, translations, quality scores, HY-MT1.5 timings, and seeds: two "
        "environment-gated low-contention runs (Clean Primary and Clean Repro, each interleaving 30 Development controls "
        "under AC power and zero swap) and the archived high-latency initial host trace (Historical Contended, 301.1 ms "
        "OPUS-MT median). Table 4 summarizes all settings.",
    )

    # Clean 9-decimal 0.940155537 s in Table 4 [159] -> 0.9402 s
    for t_el in body[159].iter():
        if t_el.tag.endswith("}t") and t_el.text and "0.940155537" in t_el.text:
            t_el.text = t_el.text.replace("0.940155537", "0.9402")

    # [161] Section 5.2: expand RMSE/AUROC/MAPE on first appearance & point to Supplementary Table S1
    set_plain_text(
        body[161],
        "The evaluation covers four aspects: task-level prediction accuracy, translation quality, service latency, and cloud "
        "resource compliance. Prediction accuracy is measured by MAE, root-mean-square error (RMSE), R^2, and Spearman's ρ, "
        "along with area under the receiver operating characteristic curve (AUROC) and average precision (AP) for positive-gain "
        "detection and mean absolute percentage error (MAPE), 95th-percentile (P95) absolute error, and severe-underestimation "
        "rate (predicted time <80% of actual) for latency prediction (Supplementary Table S1).",
    )
    # [163] Section 5.2: clarify 4000 bootstrap resamples of the 10 CRN seed blocks (preserving inline OMML)
    for t_el in body[163].iter():
        if t_el.tag.endswith("}t") and t_el.text and "4000 common-seed blocks" in t_el.text:
            t_el.text = t_el.text.replace(
                "4000 common-seed blocks (equally weighted across scenarios within each seed)",
                "4000 bootstrap resamples of the 10 CRN seed blocks (with conditions equally weighted within each seed)",
            )
    # [193] Section 5.6: update stale "the analytical property in Section 4.5" -> "Proposition 1 in Section 4.7" (no extra "the")
    for t_el in body[193].iter():
        if t_el.tag.endswith("}t") and t_el.text and "analytical property in Section 4.5" in t_el.text:
            t_el.text = t_el.text.replace("the analytical property in Section 4.5", "Proposition 1 in Section 4.7")
            t_el.text = t_el.text.replace("analytical property in Section 4.5", "Proposition 1 in Section 4.7")
    # [199] Section 5.7 heading: Dual-Trace -> Multi-Trace (3 traces reported)
    set_plain_text(body[199], "5.7. Final Held-Out Multi-Trace Performance Evaluation", bold=True)

    # [165] Section 5.3: cautious explanation of en-fr BLEU/chrF++ vs COMET discrepancy (keep [166] Fig 3 text intact!)
    set_plain_text(
        body[165],
        "Table 5 summarizes model quality (three-run mean COMET and chrF++; first-run corpus BLEU) and local latency. On "
        "English-to-Chinese dev, HY-MT1.5 achieves the highest COMET (0.89755, median 893.2 ms), whereas OPUS-MT reaches "
        "0.81010 COMET in 105.7 ms (nearly 8.5× faster). NLLB-200-distilled-600M yields lower COMET (0.75552) at 413.1 ms, "
        "confirming OPUS-MT and HY-MT1.5 as the edge–cloud pair. On English-to-French dev, HY-MT1.5 exhibits a smaller COMET "
        "gain (+0.0186) alongside lower lexical-overlap chrF++ and BLEU than OPUS-MT; differences between sampling-based "
        "decoding in HY-MT1.5 and greedy decoding in OPUS-MT represent a plausible contributing factor, though decoding "
        "ablations were not conducted and English-to-French was not carried into final held-out offloading evaluation.",
    )
    # [171] Figure 3 caption: remove raw engineering PID numbers
    set_plain_text(
        body[171],
        "Figure 3. Environment-gated 414-sentence OPUS-MT timing across two independent runs (Batch 1 and Batch 2) with 30 Development controls.",
    )

    # [202] Section 5.7: accurate 302 timely responses wording without "at matched spend" ambiguity
    set_plain_text(
        body[202],
        "P2 and P3 highlight how load conditions shape timeliness gains. In controlled P2, low-contention edge timing (~111 ms) "
        "lowers late rates to 29.33% with 65.3% budget utilization and 120/120 compliance for both policies; observed differences "
        "between Adaptive and Fixed P85 are small with confidence intervals including zero (+0.000076 [−0.000883, 0.001057] "
        "on-time COMET; Clean Repro: +0.000465 [−0.000385, 0.001340]). Controlled P3 likewise shows small non-significant "
        "differences relative to Fixed P90 in quality and P95 latency alongside +1.553 s higher cloud compute. On the "
        "Historical Contended trace, where high edge latency pushes offered edge load well above unity, adaptive residual "
        "feedback delivers gains in both P2 (+0.005133 on-time COMET, delivering 302 additional responses on time across all "
        "120 paired replays with a mean cloud service-time difference of −0.102 s per replay, 95% CI [−0.303, 0.092]) and P3 "
        "(+0.008984 on-time COMET; −1.095 s P95 latency).",
    )
    # [208] & [209] Section 5.8: explicitly scope Table 12 to pre-locked 10-policy comparison & harmonize parentheses
    set_plain_text(
        body[208],
        "Figure 5 shows the quality, latency, and compute trade-offs in Clean Primary P1 and P2. Across all 144 conditions, we "
        "evaluate the three-objective Pareto frontier (maximizing mean COMET while minimizing late rate and cloud compute among "
        "policies with 10/10 budget compliance per condition). Within the pre-locked 10-policy comparison in Table 12, Adaptive "
        "has the highest number of budget-feasible Pareto-frontier appearances among cloud-offloading policies across all three "
        "traces, appearing on the frontier in 117/144 conditions in Clean Primary (131 feasible), 118/144 in Clean Repro "
        "(131 feasible), and 105/144 in Historical Contended (129 feasible), outperforming Fixed P95 (111, 112, and 101) and "
        "all lower fixed quantiles. The expanded 18-policy comparison is reported separately in Section 5.9.",
    )
    set_plain_text(
        body[209],
        "Table 12. Budget-feasible Pareto frontier counts across 144 held-out conditions in the pre-locked 10-policy "
        "comparison (feasible counts in parentheses).",
    )

    # Clarify Figure 5 caption to accurately match the actual 4-panel scatter plot in Fig5.png
    for r in body[211].findall(w_tag("r")):
        t_el = r.find(w_tag("t"))
        if t_el is not None and t_el.text and t_el.text.startswith("Figure 5."):
            t_el.text = (
                "Figure 5. Quality–latency–compute trade-offs in Clean Primary. Panels (a) and (c) show P1 (5% budget, "
                "+30% cloud time), and panels (b) and (d) show P2 (20% budget, step change). Broken horizontal axes omit "
                "empty intervals between the zero-cloud All OPUS-MT baseline and cloud-offloading policies. Faded markers "
                "indicate at least one budget overrun across 120 replays."
            )
            break

    # Prepare new Section 5.9 + Figure 6 + Table 13 (inserted right after [211] Figure 5, before [212] 6. Discussion)
    new_rid = "rId14"
    fig6_p = clone_figure_6_paragraph(
        body[211],
        new_rid,
        "Figure 6. Supplementary five-load operating-regime curves on Clean Primary (mean across budgets and shifts; "
        "parentheses show mean-service-based offered edge load ρ_edge^offered = λ E[c_edge]): (a) deadline-miss rate; "
        "(b) on-time COMET.",
    )
    tbl13 = build_table_13(body[210])

    sec59_elems = [
        clone_paragraph(h2_tpl, [("5.9. Supplementary Comparative and Operating-Regime Analysis", True, False)]),
        clone_paragraph(
            body_tpl,
            [
                (
                    "To examine operating-regime boundaries, online adaptive baselines, and hyperparameter robustness without "
                    "modifying the frozen algorithm or pre-locked primary evaluation (Tables 11–12), we conducted a pre-specified "
                    "supplementary analysis reusing the frozen predictors and 414-sentence timing traces under identical CRN seeds. "
                    "Because these comparisons reuse previously observed test traces and apply no multiplicity correction across "
                    "nominal 95% seed-block Bootstrap intervals (10 seed blocks), they are reported explicitly as exploratory "
                    "supplementary evidence rather than a new blind confirmation. To characterize queueing intensity accurately, "
                    "each reference nominal load index ρ (calibrated to the 0.1057 s dev median edge time) is paired with the "
                    "mean-service-based offered edge load ρ_edge^offered = λ E[c_edge] (assuming all traffic were served locally). "
                    "Newly added online baselines use assigned simulated controller-overhead settings matching their structural "
                    "counterparts (7.125 μs for Rolling, Feedback-Only, and ACI-based routers; 1.625 μs for Call-Ratio routers), "
                    "distinct from the standalone single-thread timing probe (5.08 μs median for Adaptive; Supplementary Table S2).",
                    False,
                    False,
                )
            ],
        ),
        clone_paragraph(
            body_tpl,
            [
                (
                    "First, disaggregating the 144-condition grid and adding two intermediate nominal loads (ρ ∈ {0.60, 0.95}) "
                    "yields a five-load curve (Figure 6; Supplementary Table S3 and Figure S1). Under steady Poisson arrivals on "
                    "Clean Primary, Adaptive maintains low deadline-miss rates of 0.69%, 0.69%, and 1.25% at ρ = 0.45, 0.60, and "
                    "0.80 (ρ_edge^offered = 0.50, 0.67, and 0.89), with on-time COMET above 0.806 and budget compliance of "
                    "97.08%–100.00%. At the near-saturation threshold ρ = 0.95 (ρ_edge^offered = 1.05), All OPUS-MT degrades to "
                    "60.00% deadline misses (0.3256 on-time COMET), whereas Adaptive reduces misses to 19.72% and preserves 0.6574 "
                    "on-time COMET. The 29.33% deadline-miss rate for Clean Primary P2 in Table 11 therefore reflects equal pooling "
                    "of these uncongested regimes with bursty MMPP spikes (2.20λ high-state arrivals) and supercritical overload "
                    "(ρ = 1.10), whereas the P3 results correspond to the fixed main scenario.",
                    False,
                    False,
                )
            ],
        ),
        fig6_p,
        clone_paragraph(
            body_tpl,
            [
                (
                    "Second, we evaluated eight supplementary online policies whose tunable parameters were locked strictly on the "
                    "598-sentence development set (Supplementary Tables S2, S4, and S5; Figure S2); Table 13 summarizes selected "
                    "comparisons covering Rolling Quantile (P80–P95), Feedback-Only Adaptive Quantile (removing pressure terms), an ACI-based Router adapted "
                    "from Gibbs and Candès [24] (γ = 0.01, updating miscoverage α̃ ∈ [0.02, 0.20] on cloud return with "
                    "q = 1 − α̃), a non-anticipating Call-Ratio Router (η = 0.02, tuned for timely quality under a call-count "
                    "quota rather than compute-time compliance), and a hybrid Call-Ratio + Ledger control. Under P1 (5% budget, "
                    "+30% cloud time), Call-Ratio obeys its ≤4.83% call cap yet incurs 0.00% compute compliance (528.19 s overrun) "
                    "because high-gain sentences decode longer and slowdowns inflate service time (though it achieves 100.00% "
                    "compliance under loose 20% P2 budgets); adding a zero-margin ledger improves P1 compliance to 42.50% (18.62 s "
                    "overrun). Adaptive (99.17%, 0.061 s) significantly outperforms Feedback-Only (91.67%, +7.50 pp [2.50, 13.33]), "
                    "Rolling P90 (92.50%, +6.67 pp [0.83, 12.50]), and Rolling P95 (94.17%, +5.00 pp [0.83, 9.17]). Crucially, in "
                    "Clean Primary P1, Adaptive operates at virtually the same mean realized risk quantile as Rolling P95 (0.9519 "
                    "vs. 0.9500) and slightly lower mean cloud compute (19.006 vs. 19.022 s), demonstrating that dynamically "
                    "concentrating safety margins when budget headroom and residual risk peak yields +5.00 pp higher compliance "
                    "without increasing average conservatism. Relative to "
                    "ACI-based Router (96.67%, 0.291 s), Adaptive yields a non-significant point-estimate compliance gain in P1 "
                    "(+2.50 pp [−0.83, 5.83]) alongside higher P1 on-time COMET (+0.0016 [0.0004, 0.0026]) and significantly "
                    "higher full-grid compliance across all 144 conditions (+1.46 pp [0.69, 2.08] in Clean Primary; +1.67 pp "
                    "[0.63, 2.71] in Historical Contended). Conversely, under loose-budget controlled P2, ACI-based Router uses "
                    "less cloud compute (48.04 vs. 50.85 s) and achieves higher on-time COMET (0.5869 vs. 0.5839; Adaptive minus "
                    "ACI = −0.0030 [−0.0044, −0.0017]) and lower late rate (28.92% vs. 29.33%; +0.41 pp [0.27, 0.56]), whereas "
                    "Adaptive achieves higher all-task mean COMET (0.8205 vs. 0.8198). Across the 18-policy benchmark pool (Table 13, "
                    "Panel B, where fixed and rolling baselines span P80–P95), Adaptive achieves the widest 10/10 budget-feasible "
                    "operating coverage among cloud-offloading policies (131, 131, and 129 of 144 conditions), whereas Rolling P95 "
                    "participates in the three-objective budget-feasible Pareto frontier more frequently (108, 107, and 106 vs. "
                    "88, 90, and 86 for Adaptive).",
                    False,
                    False,
                )
            ],
        ),
        clone_paragraph(
            cap_tpl,
            [
                (
                    "Table 13. Supplementary online-baseline comparisons (Panel A) and expanded 18-policy budget feasibility and "
                    "Pareto frontier counts (Panel B) across three held-out traces (414 sentences).",
                    False,
                    False,
                )
            ],
        ),
        tbl13,
        clone_paragraph(
            note_tpl,
            [
                (
                    "Note. Panel A reports P1 (5% budget, +30% cloud time; 120 replays) budget satisfaction rate and cumulative "
                    "overrun in parentheses, plus full-grid (1,440 replays) satisfaction in Key Notes. Panel B excludes the "
                    "zero-cloud All OPUS-MT baseline (144/144) for cloud-policy comparison. Selected cloud-offloading policies are "
                    "shown; complete 18-policy and paired CI tables are provided in Supplementary Tables S4–S5.",
                    False,
                    True,
                )
            ],
        ),
        clone_paragraph(
            body_tpl,
            [
                (
                    "Third, one-at-a-time hyperparameter sensitivity across 23 configurations on the 598-sentence development set "
                    "(Supplementary Table S7 and Figure S3) shows stable full-grid budget compliance (96.67%–99.72%) and on-time "
                    "COMET (0.5669–0.5682; range 0.0013), with P1 compliance degrading noticeably only when pressure gain α_p is "
                    "reduced to 0.05 (93.33%). Time-aligned step-shift trajectories (Figure S3a) confirm that Adaptive ramps its "
                    "candidate cloud safety margin above static and rolling P95 baselines as budget pacing tightens during cloud "
                    "slowdowns. Finally, under 20% loose budgets on Clean Primary (64.82% mean budget utilization; 198,720 "
                    "decisions), priority-ordered first-failing gate logs record 14.55% cloud admissions, 78.89% deadline-gate "
                    "rejections, 6.51% quality/ratio-gate rejections (including non-positive predicted gain), and 0.05% budget "
                    "rejections (Supplementary Table S7), indicating that single-slot cloud deadline screening is the primary "
                    "first-triggered constraint under loose budgets. Finally, two post-hoc sensitivity checks (Supplementary "
                    "Table S8) further clarify operating boundaries: (i) aligning the rolling baseline to the controller's "
                    "upper ceiling (Rolling P98) raises 10/10 feasible coverage to 140, 140, and 135 conditions via more "
                    "conservative resource allocation and matches Adaptive's 99.17% (119/120) compliance in P1, whereas under "
                    "20% budgets Adaptive delivers higher on-time COMET than Rolling P98 across nominal (+0.0095), +15% "
                    "(+0.0011), and step (+0.0037 [0.0018, 0.0061]; +11.05 s cloud spend) regimes while Rolling P98 leads under "
                    "permanent +30% slowdown (−0.0036 [−0.0045, −0.0026]); and (ii) rescaling P2 step transitions to 414/(3λ) "
                    "and 828/(3λ) (increasing phase-3 arrivals from 6.67% to 32.77%) widens Adaptive's on-time COMET gain over "
                    "Fixed P85 from +0.0001 to +0.0044 [0.0029, 0.0057], while ACI-based Router retains its loose-budget lead (−0.0039).",
                    False,
                    False,
                )
            ],
        ),
    ]

    # =========================================================================
    # STEP 4: Chapter 6 (Discussion) & Chapter 7 (Conclusions) [212..225]
    # =========================================================================
    set_plain_text(
        body[214],
        "The analytical properties, development ablations, and supplementary baseline comparisons clarify how risk-aware "
        "budget reservation differs from call-ratio routing, static quantiles, and pure error-feedback calibration. Call-ratio "
        "routers [3,4] constrain invocation counts rather than continuous service time; while compliant under loose budgets "
        "where deadline screening limits cloud calls, our Call-Ratio baseline incurs severe compute overruns under tight "
        "budgets when high-gain sentences decode longer or cloud execution slows down. The Call-Ratio + Ledger policy "
        "eliminates most raw overrun by closing in-flight budget blindness (Proposition 3), yet still exceeds the budget in "
        "69 of 120 tight-budget slow-cloud (P1) replays because positive residuals accumulate unguarded (Proposition 2). Note "
        "also that while combined encoder features yield modest point-regression R^2 on quality gain (0.1673; positive gain "
        "predicted on 413 of 414 test sentences), improving ranking correlation (Spearman's ρ from 0.3104 to 0.4153) directly "
        "sharpens priority ordering under the gain-to-cost ratio Γ_i and finite budget gates.",
    )
    set_plain_text(
        body[215],
        "Among online-calibrating baselines, the mechanism comparison highlights distinct roles and clear engineering "
        "boundaries. In P1, Adaptive matches Rolling P95's mean realized risk quantile (~0.952 vs. 0.950) and cloud spend "
        "(~19.01 s) yet achieves +5.00 pp higher budget compliance, showing that budget-pacing pressure allocates protection "
        "more effectively across time than a flat quantile. Relative to an extreme upper-ceiling rule (Rolling P98, which "
        "maximizes feasible coverage via permanently conservative resource allocation), dynamic adaptation in [0.80, 0.98] "
        "matches 99.17% P1 compliance while unlocking higher timely translation quality under nominal (+0.0095) and "
        "stepwise-degrading (+0.0037) 20%-budget regimes; permanent P98 conservatism becomes preferable on timeliness only "
        "under sustained severe (+30%) slowdowns approaching D, while ACI-based Router offers strong loose-budget "
        "timeliness–spend efficiency in P2. Differences in baseline conservatism (q_0 = 0.90 in ACI and fixed 0.95/0.98 in "
        "Rolling vs. q_min = 0.80 in Adaptive) partially explain these regime-dependent trade-offs. In addition, development "
        "ablations show negligible aggregate gain from queue pressure p_q (−0.49 pp compliance) and coupled node quantiles, "
        "identifying decoupled node-specific risk states as a clean direction for future refinement.",
    )
    set_plain_text(
        body[217],
        "Evaluating the frozen algorithm across two environment-gated low-contention traces (Clean Primary and Clean Repro, "
        "~111 ms OPUS-MT median), the archived high-latency host trace (Historical Contended, 301.1 ms median), and five "
        "load regimes (ρ ∈ {0.45, 0.60, 0.80, 0.95, 1.10}) establishes clear operating-regime boundaries.",
    )
    set_plain_text(
        body[218],
        "First, under tight budgets and sustained cloud slowdowns (P1 and full-grid feasibility), static quantiles and "
        "online quantile calibrators without budget-pressure feedback systematically under-reserve. Adaptive risk control "
        "increases P1 compliance over "
        "Fixed P95 by +9.17 to +18.33 pp (96.0%–98.0% overrun reduction) across all three traces, outperforms Rolling P95 and "
        "Feedback-Only in P1, and achieves the broadest 10/10 budget-feasible operating coverage across the 18-policy "
        "benchmark pool spanning P80–P95 fixed and rolling baselines (131, 131, and 129 of 144 conditions). Second, under "
        "steady Poisson traffic at uncongested loads (ρ ≤ 0.80, "
        "ρ_edge^offered ≤ 0.89), deadline-miss rates remain at 0.69%–1.25%, and at near-saturation (ρ = 0.95) cloud "
        "offloading cuts deadline misses from 60.00% to 19.72%.",
    )
    set_plain_text(
        body[219],
        "Third, under less restrictive 20% budgets and low-contention edge timing (Clean P2 and P3, ~55%–65% budget "
        "utilization), observed performance differences relative to tuned static quantiles (Fixed P85/P90) are limited, "
        "while more conservative online rules (ACI-based Router and Rolling P95) offer favorable latency–spend trade-offs at "
        "slightly lower all-task COMET. Under severe edge host contention (Historical Contended P2 and P3), online residual "
        "feedback compensates for edge underestimation and improves timely delivery (+0.005133 on-time COMET vs. Fixed P85 "
        "in P2; +0.008984 on-time COMET and −1.095 s P95 vs. Fixed P90 in P3). Collectively, these regimes confirm that the "
        "proposed algorithm provides its primary practical value in budget-risk protection under nonstationary compute times "
        "and resource stress.",
    )
    set_plain_text(
        body[221],
        "Several practical and methodological boundaries should be noted. First, while combining real local inference "
        "profiling with trace-driven discrete-event simulation enables strictly paired CRN comparisons across 144 conditions "
        "and controlled slowdowns, physical deployment across separated edge gateways and cloud GPU servers will introduce "
        "multi-hop transport dynamics and cross-tenant interference not captured here. Second, extending the single-slot FIFO "
        "reservation ledger to continuous batching and prefill–decode disaggregated LLM serving [19,22] requires modeling "
        "shared memory and compute contention among co-running requests. Third, the three held-out traces represent distinct "
        "timing environments over the same 414-sentence corpus rather than independent corpora, and supplementary comparisons "
        "reuse those traces for exploratory mechanism analysis.",
    )
    set_plain_text(
        body[224],
        "This paper presented an adaptive online offloading algorithm with risk-aware budget reservation for cloud–edge "
        "machine translation under computation-time uncertainty. By integrating pre-decoding quality-gain and latency "
        "prediction with online residual calibration, state-dependent risk quantiles, guarded FIFO queue projection, and "
        "reserve-and-settle budget accounting, the algorithm addresses heterogeneous translation benefits, per-task deadlines, "
        "and finite cumulative cloud compute budgets within an O(1 + P log(1 + P) + H log(1 + H)) non-anticipating admission "
        "calculation. Four analytical properties establish hard-deadline screening invariance of the deadline pressure term, "
        "a deterministic residual-dependent upper bound on cumulative budget overrun, in-flight budget blindness without "
        "reservation, and monotonicity and bounded sensitivity of guarded queue estimates, together with bounded controller "
        "risk states.",
    )
    set_plain_text(
        body[225],
        "Pre-locked held-out evaluations across 43,200 replays on three timing traces and supplementary comparative analyses "
        "yield three main conclusions. First, incorporating frozen encoder features improves English-to-Chinese pre-decoding "
        "prediction, raising held-out quality-gain Spearman's ρ from 0.3104 to 0.4153 and controlled edge latency R² from "
        "0.5866 to 0.6732. Second, under a 5% budget with a 30% cloud slowdown (P1), the proposed algorithm improves budget "
        "satisfaction over Fixed P95 from 88.33% to 99.17% in Clean Primary (89.17% to 98.33% in Clean Repro; 80.00% to "
        "98.33% in Historical Contended), reduces cumulative overrun by 96.0% to 98.0%, outperforms Rolling P95 by +5.00 pp "
        "at matched (~0.95) mean quantile and cloud spend, and achieves the highest pre-locked 10-policy Pareto participation "
        "(117, 118, and 105 of 144 conditions). Across the 18-policy benchmark pool (with fixed and rolling baselines up to "
        "P95), Adaptive achieves the widest 10/10 budget-feasible operating coverage among cloud-offloading policies (131, "
        "131, and 129 of 144 conditions), while Rolling P95 has more budget-feasible Pareto-frontier appearances (108, 107, "
        "and 106 versus 88, 90, and 86) and ceiling sensitivity with Rolling P98 delineates when dynamic adaptation improves "
        "timely quality (+0.0095 nominal; +0.0037 stepwise) versus when permanent maximum conservatism is preferable "
        "(sustained +30% slowdown). Third, five-load scans confirm low deadline-miss rates (0.69%–1.25%) under uncongested "
        "Poisson traffic and clarify loose-budget trade-offs with ACI-based routing. Future work will investigate "
        "decoupled node-specific risk states, batched GPU serving, and physical cloud–edge clusters.",
    )

    # =========================================================================
    # STEP 5: Chapter 1 (Introduction) & Chapter 2 (Related Work) [006..035]
    # =========================================================================
    set_plain_text(
        body[7],
        "Online task offloading in cloud–edge computing requires non-anticipating resource allocation decisions when task "
        "service times are uncertain and remote compute capacity is finite [1]. Executing neural inference at the edge avoids "
        "wide-area transmission delay but is constrained by local model capacity, whereas offloading to higher-capacity cloud "
        "models improves output quality at the expense of network latency, queueing delay, and cumulative remote compute "
        "consumption [2]. Designing lightweight online scheduling algorithms that jointly manage heterogeneous output utility, "
        "per-task service deadlines, and finite cumulative compute budgets under nonstationary execution times remains a "
        "challenging algorithmic problem.",
    )
    set_plain_text(
        body[12],
        "To address this problem, we propose an adaptive online offloading algorithm with risk-aware budget reservation, "
        "evaluated on cloud–edge collaborative machine translation as a representative workload exhibiting both input-dependent "
        "marginal quality gains and substantial compute-time uncertainty. Specifically, we investigate three algorithmic "
        "questions: (1) how to predict task-level quality gains and computation times before decoding, (2) how to reduce "
        "cumulative budget-overrun risk under prediction residuals, in-flight concurrency, and nonstationary service-time "
        "shifts, and (3) how adaptive risk control performs across operating loads and relative to online-calibrating baselines. "
        "The controller couples pre-decoding predictions with guarded FIFO queue projection, updates a state-dependent risk "
        "quantile from system pressure and residual exceedance feedback, and maintains an explicit reserve-and-settle budget "
        "ledger that commits predicted cloud time plus an adaptive safety margin at dispatch and settles actual usage upon return.",
    )
    set_plain_text(
        body[13],
        "Our empirical evaluation combines real local inference profiling of OPUS-MT (edge) and HY-MT1.5-1.8B (cloud) and "
        "loopback HTTP measurements with trace-driven discrete-event simulation under common random numbers across 144 "
        "operating conditions, supplemented by five-load sensitivity scans and online adaptive baselines. Independent held-out "
        "testing uses 414 English-to-Chinese sentences from 112 FLORES+ devtest articles, held out until all predictors and "
        "controller parameters were frozen, evaluated across two environment-gated controlled traces (Clean Primary and Clean "
        "Repro) and an archived host-contention trace (Historical Contended).",
    )
    set_plain_text(
        body[16],
        "(2) Adaptive online offloading algorithm with risk-aware budget reservation and formal analytical properties. We "
        "design an O(1 + P log(1 + P) + H log(1 + H)) non-anticipating admission controller integrating state-dependent risk "
        "quantiles, offline–online residual shrinkage, budget-pacing pressure, and reserve-and-settle accounting, accompanied "
        "by four formal analytical properties covering deadline-pressure invariance, a residual-dependent budget-overrun upper "
        "bound, in-flight budget blindness without reservation, and guarded queue-estimate sensitivity. Under a 5% cloud "
        "compute budget with a 30% cloud slowdown, the proposed algorithm improves budget satisfaction over Fixed P95 from "
        "88.33% to 99.17% in Clean Primary (89.17% to 98.33% in Clean Repro; 80.00% to 98.33% under host contention) and "
        "reduces cumulative overrun by 98.0%, 97.4%, and 96.0%, respectively.",
    )
    set_plain_text(
        body[17],
        "(3) Multi-trace held-out validation and operating-regime boundary analysis. Across 43,200 pre-locked held-out "
        "replays and supplementary five-load and online-baseline evaluations, we characterize performance boundaries across "
        "uncongested, near-saturation, and overloaded regimes. Adaptive achieves the highest pre-locked 10-policy Pareto "
        "participation (117, 118, and 105), +5.00 pp higher P1 compliance than Rolling P95 at matched (~0.95) mean risk "
        "quantile and cloud spend, and the widest 10/10 budget-feasible coverage across the 18-policy benchmark pool "
        "spanning P80–P95 baselines (131, 131, and 129 of 144 conditions), while comparisons with ACI-based routing and "
        "upper-ceiling P98 sensitivity explicitly delineate tight-budget protection versus loose-budget and sustained-slowdown trade-offs.",
    )
    set_plain_text(
        body[18],
        "The remainder of this paper is organized as follows. Section 2 reviews related work. Section 3 introduces the system "
        "model and problem formulation. Section 4 describes the proposed adaptive online offloading algorithm, its complexity, "
        "and four formal analytical properties. Section 5 presents the experimental setup, pre-locked held-out evaluation, "
        "and supplementary operating-regime and online-baseline analyses. Section 6 discusses the operating mechanisms, "
        "practical deployment scope, and extensions. Section 7 concludes the paper.",
    )
    set_plain_text(
        body[95],
        "To make non-anticipating online offloading decisions under uncertain quality gains and computation times, we propose "
        "an adaptive online offloading algorithm that integrates pre-decoding prediction, online residual feedback, dynamic "
        "risk-quantile control, and reserve-and-settle budget accounting.",
    )
    set_plain_text(
        body[268],
        "The source translation benchmark is publicly available through FLORES+ [29] under CC BY-SA 4.0. Detailed prediction, "
        "load-regime, online-baseline, Pareto, sensitivity, and post-hoc boundary tables and figures are provided in the "
        "accompanying Supplementary Materials (Tables S1–S8 and Figures S1–S3). The experimental data, SHA-256 verification "
        "manifests, and source code supporting the findings of this study are publicly available at "
        "https://github.com/junnerliu/risk-aware-mt-offloading.",
    )
    set_plain_text(
        body[32],
        "When multiple offloaded requests overlap in flight, accounting only for settled tasks underestimates committed cloud "
        "resources. Reserving predicted service time before dispatch mitigates this blindness, but static historical quantiles "
        "degrade when service times drift. Online calibration methods such as adaptive conformal inference (ACI) [23,24] "
        "adjust miscoverage levels from observed errors to handle distribution shifts, while Rif'an et al. [25] applied "
        "split-conformal bounds with fixed residual offsets under stale telemetry and observed coverage drops at high load. "
        "However, standard ACI targets a constant long-run miscoverage rate independent of finite-horizon resource depletion "
        "and overlapping in-flight commitments. In contrast, our algorithm couples offline–online residual shrinkage and "
        "exceedance feedback with endogenous budget-pacing pressure and a reserve-and-settle ledger tied directly to a finite "
        "cumulative cloud compute budget.",
    )

    # =========================================================================
    # STEP 6: Title [000], Abstract [004], Keywords [005], AI Disclosure [270]
    # =========================================================================
    set_plain_text(
        body[0],
        "An Adaptive Online Offloading Algorithm with Risk-Aware Budget Reservation for Cloud–Edge Machine Translation "
        "under Compute-Time Uncertainty",
        bold=True,
    )
    set_paragraph_runs(
        body[4],
        [
            ("Abstract: ", True, False),
            (
                "In cloud–edge collaborative machine translation (MT), non-anticipating online offloading must balance "
                "heterogeneous quality gains, per-task deadlines, and finite cumulative cloud computation budgets under "
                "nonstationary execution times. Unlike call-ratio routers that cap invocation counts rather than continuous "
                "service time, we propose an O(1 + P log(1 + P) + H log(1 + H)) adaptive online offloading algorithm with "
                "risk-aware budget reservation. The controller integrates pre-decoding quality-gain and latency prediction, "
                "guarded FIFO queue projection, offline–online residual shrinkage, budget-pacing dynamic risk quantiles, and "
                "reserve-and-settle accounting. Four analytical properties characterize deadline-pressure invariance, a "
                "residual-dependent budget-overrun bound, in-flight budget blindness without reservation, and guarded "
                "queue-estimate sensitivity. Using real OPUS-MT and HY-MT1.5 profiling with trace-driven discrete-event "
                "simulation on 414 held-out English-to-Chinese FLORES+ sentences across 144 conditions (43,200 replays across "
                "Clean Primary, Clean Repro, and Historical Contended traces), the algorithm raises budget satisfaction over "
                "Fixed P95 under a 5% budget with a 30% cloud slowdown from 88.33% to 99.17%, 89.17% to 98.33%, and 80.00% "
                "to 98.33% (96.0%–98.0% overrun reduction). Across an expanded 18-policy comparison, it achieves the widest "
                "10/10 budget-feasible cloud coverage (131, 131, and 129 conditions), whereas ACI-based routing and Rolling "
                "P95 remain competitive on timeliness and spend under less restrictive budgets.",
                False,
                False,
            ),
        ],
    )
    set_paragraph_runs(
        body[5],
        [
            ("Keywords: ", True, False),
            (
                "online scheduling; budget reservation; adaptive risk control; computation-time uncertainty; cloud–edge "
                "computing; machine translation; discrete-event simulation",
                False,
                False,
            ),
        ],
    )
    set_plain_text(
        body[270],
        "During the preparation of this manuscript, the authors used Google Gemini and ChatGPT to assist with English "
        "translation and language editing. All conceptualization, algorithmic design, mathematical proofs, simulation "
        "experiments, statistical analyses, and final conclusions were independently conducted and verified by the "
        "authors, who take full responsibility for the content of this publication.",
    )

    # =========================================================================
    # INSERT NEW SECTIONS IN REVERSE BODY-INDEX ORDER SO INDICES STAY EXACT
    # =========================================================================
    # 1. Insert Section 5.9 (including Figure 6 and Table 13) right after [211] (Figure 5)
    insert_pos_59 = list(body).index(body[211]) + 1
    for offset, elem in enumerate(sec59_elems):
        body.insert(insert_pos_59 + offset, elem)

    # 2. Insert Section 4.7 right after [151] (end of Section 4.6)
    insert_pos_47 = list(body).index(body[151]) + 1
    for offset, elem in enumerate(sec47_elems):
        body.insert(insert_pos_47 + offset, elem)

    # Update word/_rels/document.xml.rels to register media/image6.png as rId14
    rels_root = etree.fromstring(rels_xml)
    rel_ns = rels_root.nsmap[None]
    new_rel = etree.SubElement(rels_root, f"{{{rel_ns}}}Relationship")
    new_rel.set("Id", new_rid)
    new_rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
    new_rel.set("Target", "media/image6.png")

    # Fix latent OMML <m:scr m:val="script"/> runs spanning non-letter symbols (Sec 3.2 & Eq 15 Row 2)
    n_script_fixed = fix_omml_script_runs(root)
    print(f"[INFO] Split {n_script_fixed} mixed OMML script run(s) for clean PDF rendering.")

    # Write updated docx
    all_entries["word/document.xml"] = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone="yes")
    all_entries["word/_rels/document.xml.rels"] = etree.tostring(
        rels_root, xml_declaration=True, encoding="UTF-8", standalone="yes"
    )
    all_entries["word/media/image6.png"] = FIG6_PATH.read_bytes()

    tmp_out = TARGET_DOCX.with_name(TARGET_DOCX.name + ".tmp")
    with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in all_entries.items():
            zout.writestr(name, data)
    shutil.move(str(tmp_out), str(TARGET_DOCX))
    print(f"[PASS] Rewrote {TARGET_DOCX.relative_to(ROOT)} ({TARGET_DOCX.stat().st_size:,} bytes) preserving original Word template.")


if __name__ == "__main__":
    rewrite_manuscript()

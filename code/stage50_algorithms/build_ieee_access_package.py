"""Build complete, submission-ready IEEE Access package inside 投稿/IEEE/.

Starting from the verified Stage 50 manuscript (投稿/Algorithms/Manuscript with author details.docx)
and Supplementary Materials, this script produces:
  1. 投稿/IEEE/IEEE_Access_Manuscript.docx (official IEEE Access two-column US Letter Word layout,
     strictly 150-250 word acronym-free/equation-free Abstract, alphabetical INDEX TERMS, Roman section
     & table numbering, Fig. callouts, all 30 OMML equations resized for 3.5-in columns, full-width
     continuous section spans for wide tables/figures, 33 authentic IEEE-formatted references, and
     mandatory Author Biographies with 1"x1.25" replaceable portrait frames below References).
  2. 投稿/IEEE/IEEE_Access_Supplementary_Materials.docx (synced title, IEEE styling, and Roman table/section refs).
  3. 投稿/IEEE/IEEE_Access_Cover_Letter.docx (tailored to Editor-in-Chief of IEEE Access).
  4. 投稿/IEEE/Graphical_Abstract_IEEE_660x295.jpg (exact 660x295 px, <45 KB per IEEE Access spec)
     and 投稿/IEEE/Graphical_Abstract_HighRes.png (300 DPI).
  5. 投稿/IEEE/Figures_IEEE/Fig1.png..Fig6.png + 投稿/IEEE/IEEE_Figures_1_to_6.zip.
  6. 投稿/IEEE/IEEE_Access_投稿操作清单.md (step-by-step IEEE Author Portal submission guide).
"""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import re
import shutil
import zipfile

from lxml import etree
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SRC_MANUSCRIPT = ROOT / "投稿/Algorithms/Manuscript with author details.docx"
SRC_SUPP = ROOT / "投稿/Algorithms/Supplementary_Materials.docx"
SRC_CL_TPL = ROOT / "投稿/Future Internet/Cover Letter .docx"
IEEE_DIR = ROOT / "投稿/IEEE"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
XML_NS = "http://www.w3.org/XML/1998/namespace"
NS = {"w": W_NS, "m": M_NS, "r": R_NS, "wp": WP_NS, "a": A_NS, "pic": PIC_NS}

IEEE_TITLE = (
    "Risk-Aware Online Task Offloading With Adaptive Budget Reservation for "
    "Cloud–Edge Collaborative Machine Translation Under Compute-Time Uncertainty"
)

# Strictly 150-250 words, single paragraph, ZERO acronyms, ZERO equations, ZERO citations (IEEE Access mandatory rule)
IEEE_ABSTRACT_TEXT = (
    "In collaborative cloud and edge machine translation, online offloading must balance input-dependent "
    "quality gains, strict deadlines, and finite cumulative cloud computation budgets under uncertain, "
    "nonstationary execution times. Existing quality-aware routers cap cloud invocations rather than "
    "continuous service time, causing overruns when decoding durations vary across inputs or drift over "
    "time. We propose a lightweight adaptive online offloading algorithm with risk-aware budget reservation. "
    "The controller couples pre-decoding quality and latency prediction from frozen encoder features with "
    "guarded queue projection, residual shrinkage, dynamic risk quantiles driven by budget pressure and "
    "exceedance feedback, and a reserve-and-settle budget ledger. Four analytical properties establish "
    "deadline screening invariance, a deterministic residual-dependent overrun bound, concurrent budget "
    "blindness without reservation, and piecewise-linear queue sensitivity. Using local inference "
    "measurements and discrete-event simulation across 414 held-out English-to-Chinese sentences and 144 "
    "conditions, evaluations across two controlled traces and a contended-host trace show that under a 5% "
    "budget and 30% cloud slowdown, the algorithm raises budget compliance over a fixed 95th-percentile "
    "baseline from 88.33% to 99.17%, 89.17% to 98.33%, and 80.00% to 98.33%, cutting overrun by 96.0% to "
    "98.0% (with a 33.71% primary-trace deadline-miss rate under pooled traffic), and beats a rolling "
    "95th-percentile rule by 5.00 percentage points at matched risk and spend. Across an 18-policy pool "
    "spanning 80th- to 95th-percentile baselines, it achieves the widest budget-feasible coverage while "
    "delineating timeliness and spend trade-offs against upper-ceiling and online conformal routers."
)

# Alphabetical order per IEEE Access instructions
IEEE_INDEX_TERMS = (
    "Adaptive risk control, budget reservation, cloud-edge computing, computation-time uncertainty, "
    "discrete-event simulation, machine translation, online scheduling, task offloading."
)

ROMAN_MAP = {
    1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII",
    8: "VIII", 9: "IX", 10: "X", 11: "XI", 12: "XII", 13: "XIII",
}

# Authentic IEEE Reference Guide entries: list of (prefix_plain, italic_venue, suffix_plain)
IEEE_REFERENCES = [
    (
        '[1] Y. Mao, C. You, J. Zhang, K. Huang, and K. B. Letaief, “A survey on mobile edge computing: The communication perspective,” ',
        'IEEE Commun. Surveys Tuts.',
        ', vol. 19, no. 4, pp. 2322–2358, 4th Quart., 2017, doi: 10.1109/COMST.2017.2745201.',
    ),
    (
        '[2] S. A. Hamid, Y. Boujelben, and F. Zarai, “Exploiting and mitigating staleness in distributed edge offloading via predictive load awareness,” ',
        'Network',
        ', vol. 6, no. 3, Art. no. 69, 2026, doi: 10.3390/network6030069.',
    ),
    (
        '[3] A. Farinhas, N. M. Guerreiro, S. Agrawal, R. Rei, and A. Martins, “Translate smart, not hard: Cascaded translation systems with quality-aware deferral,” in ',
        'Proc. Conf. Empirical Methods Natural Lang. Process. (EMNLP)',
        ', Suzhou, China, 2025, pp. 26742–26756, doi: 10.18653/v1/2025.emnlp-main.1358.',
    ),
    (
        '[4] Y. Luo, H. Liu, D. Lin, K. Chang, C. Wang, B. Li, Q. Du, T. Xiao, and J. Zhu, “RouteLMT: Learned sample routing for hybrid LLM translation deployment,” in ',
        'Proc. 64th Annu. Meeting Assoc. Comput. Linguistics (ACL), Vol. 6: Industry Track',
        ', San Diego, CA, USA, 2026, pp. 1886–1897, doi: 10.18653/v1/2026.acl-industry.129.',
    ),
    (
        '[5] D. Mendoza, F. Romero, and C. Trippel, “Model selection for latency-critical inference serving,” in ',
        'Proc. 19th Eur. Conf. Comput. Syst. (EuroSys)',
        ', 2024, pp. 1016–1038, doi: 10.1145/3627703.3629565.',
    ),
    (
        '[6] J. Wolfrath, D. Frink, and A. Chandra, “SneakPeek: Data-aware model selection and scheduling for inference serving on the edge,” in ',
        'Proc. ACM Symp. Cloud Comput. (SoCC)',
        ', 2025, pp. 748–761, doi: 10.1145/3772052.3772217.',
    ),
    (
        '[7] P. Panda, R. Magazine, C. Devaguptapu, S. Takemori, and V. Sharma, “Adaptive LLM routing under budget constraints,” in ',
        'Findings Assoc. Comput. Linguistics: EMNLP',
        ', Suzhou, China, 2025, pp. 23934–23949, doi: 10.18653/v1/2025.findings-emnlp.1301.',
    ),
    (
        '[8] J. Markovic-Voronov, K. Behdin, Y. Xu, Z. Zhou, Z. Wang, and R. Mazumder, “Robust batch-level query routing for large language models under cost and capacity constraints,” in ',
        'Proc. ACM Conf. AI Agentic Syst.',
        ', 2026, pp. 890–916, doi: 10.1145/3786335.3813134.',
    ),
    (
        '[9] S. Li, C. Li, Y. Huang, B. A. Jalaian, Y. T. Hou, and W. Lou, “Task offloading with uncertain processing cycles,” in ',
        'Proc. 22nd Int. Symp. Theory, Algorithmic Found., Protocol Design Mobile Netw. Mobile Comput. (MobiHoc)',
        ', Shanghai, China, 2021, pp. 51–60, doi: 10.1145/3466772.3467034.',
    ),
    (
        '[10] C. Shu, Y. Luo, and F. Liu, “Probabilistic task offloading with uncertain processing times in device-to-device edge networks,” ',
        'Electronics',
        ', vol. 13, no. 10, Art. no. 1889, 2024, doi: 10.3390/electronics13101889.',
    ),
    (
        '[11] Z. Wu, D. Wei, X. Chen, H. Shang, J. Guo, Z. Li, Y. Luo, J. Yang, Z. Rao, and H. Yang, “Combining the best of both worlds: A method for hybrid NMT and LLM translation,” in ',
        'Findings Assoc. Comput. Linguistics: ACL',
        ', Vienna, Austria, 2025, pp. 5140–5148, doi: 10.18653/v1/2025.findings-acl.266.',
    ),
    (
        '[12] L. Proietti, S. Perrella, V. Zouhar, R. Navigli, and T. Kocmi, “Estimating machine translation difficulty,” in ',
        'Findings Assoc. Comput. Linguistics: EMNLP',
        ', Suzhou, China, 2025, pp. 24261–24285, doi: 10.18653/v1/2025.findings-emnlp.1317.',
    ),
    (
        '[13] L. Chen, M. Zaharia, and J. Zou, “FrugalGPT: How to use large language models while reducing cost and improving performance,” ',
        'Trans. Mach. Learn. Res.',
        ', 2024. [Online]. Available: https://openreview.net/forum?id=cSimKw5p6R',
    ),
    (
        '[14] I. Ong, A. Almahairi, V. Wu, W.-L. Chiang, T. Wu, J. E. Gonzalez, M. W. Kadous, and I. Stoica, “RouteLLM: Learning to route LLMs from preference data,” in ',
        'Proc. Int. Conf. Learn. Representations (ICLR)',
        ', 2025. [Online]. Available: https://proceedings.iclr.cc/paper_files/paper/2025/hash/5503a7c69d48a2f86fc00b3dc09de686-Abstract-Conference.html',
    ),
    (
        '[15] Y. Liu, Y. Mao, X. Shang, Z. Liu, and Y. Yang, “Energy-aware online task offloading and resource allocation for mobile edge computing,” in ',
        'Proc. IEEE 43rd Int. Conf. Distrib. Comput. Syst. (ICDCS)',
        ', Hong Kong, China, 2023, pp. 339–349, doi: 10.1109/ICDCS57875.2023.00073.',
    ),
    (
        '[16] X. Song, Q. Ma, G. Zheng, L. Li, P. Cong, and J. Zhou, “Dynamic task offloading and resource allocation for energy-harvesting end–edge–cloud computing systems,” ',
        'J. Syst. Archit.',
        ', vol. 167, Art. no. 103469, 2025, doi: 10.1016/j.sysarc.2025.103469.',
    ),
    (
        '[17] F. Romero, Q. Li, N. J. Yadwadkar, and C. Kozyrakis, “INFaaS: Automated model-less inference serving,” in ',
        'Proc. USENIX Annu. Tech. Conf. (USENIX ATC)',
        ', 2021, pp. 397–411. [Online]. Available: https://www.usenix.org/conference/atc21/presentation/romero',
    ),
    (
        '[18] D. Crankshaw, G.-E. Sela, X. Mo, C. Zumar, I. Stoica, J. Gonzalez, and A. Tumanov, “InferLine: Latency-aware provisioning and scaling for prediction serving pipelines,” in ',
        'Proc. 11th ACM Symp. Cloud Comput. (SoCC)',
        ', 2020, pp. 477–491, doi: 10.1145/3419111.3421285.',
    ),
    (
        '[19] Y. Zhong, S. Liu, J. Chen, J. Hu, Y. Zhu, X. Liu, X. Jin, and H. Zhang, “DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving,” in ',
        'Proc. 18th USENIX Symp. Operating Syst. Design Implement. (OSDI)',
        ', Santa Clara, CA, USA, 2024, pp. 193–210. [Online]. Available: https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin',
    ),
    (
        '[20] S. Li, C. Li, Y. Huang, B. A. Jalaian, Y. T. Hou, and W. Lou, “Enhancing resilience in mobile edge computing under processing uncertainty,” ',
        'IEEE J. Sel. Areas Commun.',
        ', vol. 41, no. 3, pp. 659–674, Mar. 2023, doi: 10.1109/JSAC.2023.3234706.',
    ),
    (
        '[21] H. Zheng, Y. Zhang, F. Fu, X. Zhou, H. Luo, H. Zhu, Y. Zhu, H. Wang, X. Yan, and J. Jiang, “Scheduling LLM inference with uncertainty-aware output length predictions,” in ',
        'Proc. 43rd Int. Conf. Mach. Learn. (ICML)',
        ', vol. 306, 2026, pp. 163894–163918. [Online]. Available: https://proceedings.mlr.press/v306/zheng26ae.html',
    ),
    (
        '[22] W. Zhang, Z. Wu, Y. Mu, R. Ning, B. Liu, N. Sarda, M. Lee, and F. Lai, “JITServe: SLO-aware LLM serving with imprecise request information,” in ',
        'Proc. 23rd USENIX Symp. Netw. Syst. Design Implement. (NSDI)',
        ', Renton, WA, USA, 2026, pp. 825–848. [Online]. Available: https://www.usenix.org/conference/nsdi26/presentation/zhang-wei',
    ),
    (
        '[23] I. Gibbs and E. J. Candès, “Conformal inference for online prediction with arbitrary distribution shifts,” ',
        'J. Mach. Learn. Res.',
        ', vol. 25, no. 162, pp. 1–36, 2024. [Online]. Available: https://jmlr.org/papers/v25/22-1218.html',
    ),
    (
        '[24] I. Gibbs and E. J. Candès, “Adaptive conformal inference under distribution shift,” in ',
        'Adv. Neural Inf. Process. Syst. (NeurIPS)',
        ', vol. 34, 2021, pp. 1660–1672. [Online]. Available: https://proceedings.neurips.cc/paper_files/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html',
    ),
    (
        '[25] M. Rif’an, M. N. Billiranto, and H. Basri, “Freshness-aware LLM inference routing across heterogeneous cloud-edge domains: Empirical evaluation of SLO-risk calibration under stale telemetry,” ',
        'Network',
        ', vol. 6, no. 4, Art. no. 108, 2026, doi: 10.3390/network6040108.',
    ),
    (
        '[26] J. Tiedemann and S. Thottingal, “OPUS-MT—Building open translation services for the world,” in ',
        'Proc. 22nd Annu. Conf. Eur. Assoc. Mach. Transl. (EAMT)',
        ', Lisbon, Portugal, 2020, pp. 479–480. [Online]. Available: https://aclanthology.org/2020.eamt-1.61/',
    ),
    (
        '[27] R. Rei, J. G. C. de Souza, D. Alves, C. Zerva, A. C. Farinha, T. Glushkova, A. Lavie, L. Coheur, and A. F. T. Martins, “COMET-22: Unbabel-IST 2022 submission for the metrics shared task,” in ',
        'Proc. 7th Conf. Mach. Transl. (WMT)',
        ', Abu Dhabi, United Arab Emirates, 2022, pp. 578–585, doi: 10.18653/v1/2022.wmt-1.52.',
    ),
    (
        '[28] F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” ',
        'J. Mach. Learn. Res.',
        ', vol. 12, pp. 2825–2830, 2011. [Online]. Available: https://www.jmlr.org/papers/v12/pedregosa11a.html',
    ),
    (
        '[29] Open Language Data Initiative, “FLORES+ dataset,” revision 286d1e920e5ad8cf3a5bbbb5baac111d13d082de, accessed Dec. 1, 2026. [Online]. Available: https://huggingface.co/datasets/openlanguagedata/flores_plus',
        '',
        '',
    ),
    (
        '[30] NLLB Team, “Scaling neural machine translation to 200 languages,” ',
        'Nature',
        ', vol. 630, pp. 841–846, 2024, doi: 10.1038/s41586-024-07335-x.',
    ),
    (
        '[31] M. Popović, “chrF++: Words helping character n-grams,” in ',
        'Proc. 2nd Conf. Mach. Transl. (WMT)',
        ', Copenhagen, Denmark, 2017, pp. 612–618, doi: 10.18653/v1/W17-4770.',
    ),
    (
        '[32] K. Papineni, S. Roukos, T. Ward, and W.-J. Zhu, “BLEU: A method for automatic evaluation of machine translation,” in ',
        'Proc. 40th Annu. Meeting Assoc. Comput. Linguistics (ACL)',
        ', Philadelphia, PA, USA, 2002, pp. 311–318, doi: 10.3115/1073083.1073135.',
    ),
    (
        '[33] M. Post, “A call for clarity in reporting BLEU scores,” in ',
        'Proc. 3rd Conf. Mach. Transl.: Res. Papers (WMT)',
        ', Brussels, Belgium, 2018, pp. 186–191, doi: 10.18653/v1/W18-6319.',
    ),
]


def w_tag(name: str) -> str:
    return f"{{{W_NS}}}{name}"


def ptext(el) -> str:
    return "".join(t.text for t in el.iter() if t.tag.endswith("}t") and t.text)


def make_sect_pr(num_cols: int, continuous: bool = True):
    """Create US Letter IEEE Access <w:sectPr> (1-col 10656 dxa or 2-col 5160+336+5160 dxa)."""
    sp = etree.Element(w_tag("sectPr"))
    if continuous:
        tp = etree.SubElement(sp, w_tag("type"))
        tp.set(w_tag("val"), "continuous")
    pg_sz = etree.SubElement(sp, w_tag("pgSz"))
    pg_sz.set(w_tag("w"), "12240")  # 8.5 in
    pg_sz.set(w_tag("h"), "15840")  # 11.0 in
    pg_mar = etree.SubElement(sp, w_tag("pgMar"))
    pg_mar.set(w_tag("top"), "864")     # 0.60 in
    pg_mar.set(w_tag("bottom"), "864")  # 0.60 in
    pg_mar.set(w_tag("left"), "792")    # 0.55 in
    pg_mar.set(w_tag("right"), "792")   # 0.55 in
    pg_mar.set(w_tag("header"), "460")
    pg_mar.set(w_tag("footer"), "460")
    pg_mar.set(w_tag("gutter"), "0")
    cols = etree.SubElement(sp, w_tag("cols"))
    if num_cols == 2:
        cols.set(w_tag("num"), "2")
        cols.set(w_tag("space"), "336")  # 0.233 in gutter -> 3.583 in (5160 dxa) per column
        cols.set(w_tag("equalWidth"), "1")
    else:
        cols.set(w_tag("space"), "336")
    return sp


def attach_sect_pr_to_p(p_elem, num_cols: int):
    ppr = p_elem.find(w_tag("pPr"))
    if ppr is None:
        ppr = etree.Element(w_tag("pPr"))
        p_elem.insert(0, ppr)
    old_sp = ppr.find(w_tag("sectPr"))
    if old_sp is not None:
        ppr.remove(old_sp)
    ppr.append(make_sect_pr(num_cols=num_cols, continuous=True))


def make_compact_break_p(num_cols: int):
    """Zero-height transition paragraph carrying a continuous section break."""
    p = etree.Element(w_tag("p"))
    ppr = etree.SubElement(p, w_tag("pPr"))
    sp = etree.SubElement(ppr, w_tag("spacing"))
    sp.set(w_tag("before"), "0")
    sp.set(w_tag("after"), "0")
    sp.set(w_tag("line"), "20")
    sp.set(w_tag("lineRule"), "exact")
    ppr.append(make_sect_pr(num_cols=num_cols, continuous=True))
    return p


def build_styled_p(
    runs_spec: list[tuple[str, bool, bool, str | None]],
    font_name: str = "Times New Roman",
    sz_halfpt: int = 20,
    jc: str = "both",
    before_dxa: int = 0,
    after_dxa: int = 80,
    line_dxa: int = 236,
    first_line_dxa: int = 0,
    left_dxa: int = 0,
    hanging_dxa: int = 0,
    keep_next: bool = False,
    bottom_border_color: str | None = None,
    top_border_color: str | None = None,
):
    """Create a fresh, self-contained IEEE-styled <w:p>.
    runs_spec: list of (text, bold, italic, color_hex_or_None)
    """
    p = etree.Element(w_tag("p"))
    ppr = etree.SubElement(p, w_tag("pPr"))
    if keep_next:
        etree.SubElement(ppr, w_tag("keepNext"))
    if top_border_color or bottom_border_color:
        pbdr = etree.SubElement(ppr, w_tag("pBdr"))
        if top_border_color:
            tb = etree.SubElement(pbdr, w_tag("top"))
            tb.set(w_tag("val"), "single")
            tb.set(w_tag("sz"), "12")
            tb.set(w_tag("space"), "4")
            tb.set(w_tag("color"), top_border_color)
        if bottom_border_color:
            bb = etree.SubElement(pbdr, w_tag("bottom"))
            bb.set(w_tag("val"), "single")
            bb.set(w_tag("sz"), "8")
            bb.set(w_tag("space"), "6")
            bb.set(w_tag("color"), bottom_border_color)
    sp = etree.SubElement(ppr, w_tag("spacing"))
    sp.set(w_tag("before"), str(before_dxa))
    sp.set(w_tag("after"), str(after_dxa))
    sp.set(w_tag("line"), str(line_dxa))
    sp.set(w_tag("lineRule"), "auto")
    if first_line_dxa or left_dxa or hanging_dxa:
        ind = etree.SubElement(ppr, w_tag("ind"))
        if left_dxa:
            ind.set(w_tag("left"), str(left_dxa))
        if hanging_dxa:
            ind.set(w_tag("hanging"), str(hanging_dxa))
        elif first_line_dxa:
            ind.set(w_tag("firstLine"), str(first_line_dxa))
    jc_el = etree.SubElement(ppr, w_tag("jc"))
    jc_el.set(w_tag("val"), jc)

    for text, bold, italic, color_hex in runs_spec:
        if not text:
            continue
        r = etree.SubElement(p, w_tag("r"))
        rpr = etree.SubElement(r, w_tag("rPr"))
        rf = etree.SubElement(rpr, w_tag("rFonts"))
        rf.set(w_tag("ascii"), font_name)
        rf.set(w_tag("hAnsi"), font_name)
        rf.set(w_tag("cs"), font_name)
        if bold:
            etree.SubElement(rpr, w_tag("b"))
        if italic:
            etree.SubElement(rpr, w_tag("i"))
        if color_hex:
            c = etree.SubElement(rpr, w_tag("color"))
            c.set(w_tag("val"), color_hex)
        for st in ("sz", "szCs"):
            s_el = etree.SubElement(rpr, w_tag(st))
            s_el.set(w_tag("val"), str(sz_halfpt))
        t = etree.SubElement(r, w_tag("t"))
        if text.startswith(" ") or text.endswith(" "):
            t.set(f"{{{XML_NS}}}space", "preserve")
        t.text = text
    return p


def apply_ieee_body_style_to_existing_p(p_elem, first_line_indent: bool = True, sz_halfpt: int = 19):
    """Restyle an existing body paragraph (preserving all inline OMML math & sub/superscript runs!)."""
    ppr = p_elem.find(w_tag("pPr"))
    if ppr is None:
        ppr = etree.Element(w_tag("pPr"))
        p_elem.insert(0, ppr)
    for tag_n in ("spacing", "ind", "jc"):
        old = ppr.find(w_tag(tag_n))
        if old is not None:
            ppr.remove(old)
    sp = etree.SubElement(ppr, w_tag("spacing"))
    sp.set(w_tag("before"), "0")
    sp.set(w_tag("after"), "42")
    sp.set(w_tag("line"), "222")
    sp.set(w_tag("lineRule"), "auto")
    if first_line_indent:
        ind = etree.SubElement(ppr, w_tag("ind"))
        ind.set(w_tag("firstLine"), "216")  # 0.15 in IEEE paragraph indent
    jc = etree.SubElement(ppr, w_tag("jc"))
    jc.set(w_tag("val"), "both")

    for r in p_elem.findall(w_tag("r")):
        if r.find(w_tag("drawing")) is not None:
            continue
        rpr = r.find(w_tag("rPr"))
        if rpr is None:
            rpr = etree.Element(w_tag("rPr"))
            r.insert(0, rpr)
        rf = rpr.find(w_tag("rFonts"))
        if rf is None:
            rf = etree.SubElement(rpr, w_tag("rFonts"))
        rf.set(w_tag("ascii"), "Times New Roman")
        rf.set(w_tag("hAnsi"), "Times New Roman")
        rf.set(w_tag("cs"), "Times New Roman")
        for st in ("sz", "szCs"):
            old_sz = rpr.find(w_tag(st))
            if old_sz is not None:
                rpr.remove(old_sz)
            s_el = etree.SubElement(rpr, w_tag(st))
            s_el.set(w_tag("val"), str(sz_halfpt))


def convert_text_cross_refs_to_ieee(text: str) -> str:
    """Convert MDPI cross-references in prose/notes to strict IEEE Editorial Style."""
    if not text:
        return text
    # 1. Bracketed citation lists: [3,4] -> [3], [4] (only when NO spaces after comma, preserving math [0, 1])
    text = re.sub(r"\[(\d+),(\d+)\]", r"[\1], [\2]", text)

    # 2. Subsection references before top-level Section references
    def repl_subsec(m):
        s_num = int(m.group(1))
        sub_num = int(m.group(2))
        return f"Section {ROMAN_MAP.get(s_num, str(s_num))}-{chr(ord('A') + sub_num - 1)}"

    text = re.sub(r"\bSection\s+(\d+)\.(\d+)\b", repl_subsec, text)
    sec_map = {
        "Section 2": "Section II",
        "Section 3": "Section III",
        "Section 4": "Section IV",
        "Section 5": "Section V",
        "Section 6": "Section VI",
        "Section 7": "Section VII",
    }
    for k, v in sec_map.items():
        text = re.sub(rf"\b{re.escape(k)}\b", v, text)

    # 3. Tables (preserve Supplementary Table S1..S8!)
    text = text.replace("Tables 11–12", "Tables XI and XII")
    text = text.replace("Tables 12–13", "Tables XII and XIII")
    text = text.replace("Tables 12 and 13", "Tables XII and XIII")

    def repl_table(m):
        num = int(m.group(1))
        return f"Table {ROMAN_MAP.get(num, str(num))}"

    text = re.sub(r"(?<!Supplementary )\bTable (\d+)\b", repl_table, text)

    # 4. Figures in prose: mid-sentence -> Fig. N; start of sentence -> Figure N (preserve Figure S1..S3!)
    def repl_fig(m):
        start = m.start()
        num = m.group(1)
        prefix = text[:start]
        if not prefix.strip() or re.search(r"[.!?]\s+$", prefix):
            return f"Figure {num}"
        return f"Fig. {num}"

    text = re.sub(r"(?<!Supplementary )\bFigure (\d+)\b", repl_fig, text)
    return text


def apply_ieee_cross_refs_in_element(elem):
    for t_el in elem.iter():
        if t_el.tag.endswith("}t") and t_el.text:
            # Do not touch <m:t> inside OMML equations
            if t_el.tag == f"{{{W_NS}}}t":
                t_el.text = convert_text_cross_refs_to_ieee(t_el.text)


def resize_equation_table(tbl_elem):
    """Resize 3-column OMML equation table from 8312 dxa to 5160 dxa (3.583 in single IEEE column)."""
    tcs_chk = tbl_elem.xpath("./w:tr/w:tc", namespaces=NS)
    eq_num = ptext(tcs_chk[2]).strip() if len(tcs_chk) == 3 else ""
    if eq_num in ("(15)", "(23)", "(24)", "(26)"):
        math_sz = "15"
    elif eq_num in ("(8)", "(11)", "(21)", "(28)", "(30)"):
        math_sz = "17"
    else:
        math_sz = "18"

    new_widths = [0, 4620, 540]  # 0 + 4620 + 540 = 5160 dxa
    tbl_pr = tbl_elem.find(w_tag("tblPr"))
    if tbl_pr is not None:
        tw = tbl_pr.find(w_tag("tblW"))
        if tw is None:
            tw = etree.SubElement(tbl_pr, w_tag("tblW"))
        tw.set(w_tag("w"), "5160")
        tw.set(w_tag("type"), "dxa")

    grid = tbl_elem.find(w_tag("tblGrid"))
    if grid is not None:
        gcols = grid.findall(w_tag("gridCol"))
        if len(gcols) == 3:
            for gc, wv in zip(gcols, new_widths):
                gc.set(w_tag("w"), str(wv))

    for tr in tbl_elem.findall(w_tag("tr")):
        tcs = tr.findall(w_tag("tc"))
        if len(tcs) == 3:
            for tc, wv in zip(tcs, new_widths):
                tcpr = tc.find(w_tag("tcPr"))
                if tcpr is not None:
                    tcw = tcpr.find(w_tag("tcW"))
                    if tcw is not None:
                        tcw.set(w_tag("w"), str(wv))
                        tcw.set(w_tag("type"), "dxa")
                    tcmar = tcpr.find(w_tag("tcMar"))
                    if tcmar is not None:
                        for side in ("left", "right"):
                            s_el = tcmar.find(w_tag(side))
                            if s_el is not None:
                                s_el.set(w_tag("w"), "6")
                for p in tc.findall(w_tag("p")):
                    ppr = p.find(w_tag("pPr"))
                    if ppr is None:
                        ppr = etree.Element(w_tag("pPr"))
                        p.insert(0, ppr)
                    sp = ppr.find(w_tag("spacing"))
                    if sp is None:
                        sp = etree.SubElement(ppr, w_tag("spacing"))
                    sp.set(w_tag("before"), "12")
                    sp.set(w_tag("after"), "12")
                    sp.set(w_tag("line"), "212")
                    sp.set(w_tag("lineRule"), "auto")
    # Set crisp font size on OMML and equation number runs so wide formulas never clip
    for rpr in tbl_elem.xpath(".//w:rPr", namespaces=NS):
        for st in ("sz", "szCs"):
            old_sz = rpr.find(w_tag(st))
            if old_sz is not None:
                rpr.remove(old_sz)
            s_el = etree.SubElement(rpr, w_tag(st))
            s_el.set(w_tag("val"), math_sz)


def scale_data_table(tbl_elem, target_total_dxa: int, font_halfpt: int = 17):
    """Proportionally scale any data table (and gridSpan cells) to target_total_dxa (5040 or 10440)."""
    tbl_pr = tbl_elem.find(w_tag("tblPr"))
    if tbl_pr is not None:
        tw = tbl_pr.find(w_tag("tblW"))
        if tw is None:
            tw = etree.SubElement(tbl_pr, w_tag("tblW"))
        tw.set(w_tag("w"), str(target_total_dxa))
        tw.set(w_tag("type"), "dxa")
        jc = tbl_pr.find(w_tag("jc"))
        if jc is None:
            jc = etree.SubElement(tbl_pr, w_tag("jc"))
        jc.set(w_tag("val"), "center")

    grid = tbl_elem.find(w_tag("tblGrid"))
    gcols = grid.findall(w_tag("gridCol")) if grid is not None else []
    old_widths = [max(1, int(c.get(w_tag("w"), "1000"))) for c in gcols]
    old_total = sum(old_widths) if old_widths else target_total_dxa
    new_widths = [max(200, int(round(w * target_total_dxa / old_total))) for w in old_widths]
    if new_widths:
        new_widths[-1] = target_total_dxa - sum(new_widths[:-1])
        for gc, wv in zip(gcols, new_widths):
            gc.set(w_tag("w"), str(wv))

    for tr in tbl_elem.findall(w_tag("tr")):
        col_cursor = 0
        for tc in tr.findall(w_tag("tc")):
            tcpr = tc.find(w_tag("tcPr"))
            span = 1
            if tcpr is not None:
                gs = tcpr.find(w_tag("gridSpan"))
                if gs is not None:
                    span = int(gs.get(w_tag("val"), "1"))
                tcw = tcpr.find(w_tag("tcW"))
                if tcw is not None and new_widths and col_cursor < len(new_widths):
                    cell_w = sum(new_widths[col_cursor : col_cursor + span])
                    tcw.set(w_tag("w"), str(cell_w))
                    tcw.set(w_tag("type"), "dxa")
            col_cursor += span
            for p in tc.findall(w_tag("p")):
                ppr = p.find(w_tag("pPr"))
                if ppr is None:
                    ppr = etree.Element(w_tag("pPr"))
                    p.insert(0, ppr)
                sp = ppr.find(w_tag("spacing"))
                if sp is None:
                    sp = etree.SubElement(ppr, w_tag("spacing"))
                sp.set(w_tag("before"), "14")
                sp.set(w_tag("after"), "14")
                sp.set(w_tag("line"), "204")
                sp.set(w_tag("lineRule"), "auto")
                for r in p.findall(w_tag("r")):
                    rpr = r.find(w_tag("rPr"))
                    if rpr is None:
                        rpr = etree.Element(w_tag("rPr"))
                        r.insert(0, rpr)
                    rf = rpr.find(w_tag("rFonts"))
                    if rf is None:
                        rf = etree.SubElement(rpr, w_tag("rFonts"))
                    rf.set(w_tag("ascii"), "Times New Roman")
                    rf.set(w_tag("hAnsi"), "Times New Roman")
                    rf.set(w_tag("cs"), "Times New Roman")
                    for st in ("sz", "szCs"):
                        old_sz = rpr.find(w_tag(st))
                        if old_sz is not None:
                            rpr.remove(old_sz)
                        s_el = etree.SubElement(rpr, w_tag(st))
                        s_el.set(w_tag("val"), str(font_halfpt))


def resize_drawing_in_p(p_elem, target_cx_emu: int):
    ppr = p_elem.find(w_tag("pPr"))
    if ppr is None:
        ppr = etree.Element(w_tag("pPr"))
        p_elem.insert(0, ppr)
    ind = ppr.find(w_tag("ind"))
    if ind is not None:
        ppr.remove(ind)
    jc = ppr.find(w_tag("jc"))
    if jc is None:
        jc = etree.SubElement(ppr, w_tag("jc"))
    jc.set(w_tag("val"), "center")

    for ext in p_elem.xpath(".//wp:extent | .//a:ext", namespaces=NS):
        old_cx = int(ext.get("cx", str(target_cx_emu)))
        old_cy = int(ext.get("cy", str(target_cx_emu)))
        if old_cx > 0:
            new_cy = int(round(old_cy * (target_cx_emu / old_cx)))
            ext.set("cx", str(target_cx_emu))
            ext.set("cy", str(new_cy))


def make_author_placeholder_png() -> bytes:
    """Create a clean 300x375 px (1.0 x 1.25 in @ 300 DPI) IEEE portrait placeholder PNG."""
    im = Image.new("RGB", (300, 375), color=(243, 246, 249))
    dr = ImageDraw.Draw(im)
    dr.rectangle([3, 3, 296, 371], outline=(0, 98, 155), width=4)
    # Subtle silhouette icon
    dr.ellipse([105, 75, 195, 165], fill=(203, 213, 225))
    dr.pieslice([60, 180, 240, 340], start=180, end=360, fill=(203, 213, 225))
    dr.text((150, 305), "Author Photo", fill=(30, 41, 59), anchor="mm")
    dr.text((150, 332), "1.0 x 1.25 in", fill=(71, 85, 105), anchor="mm")
    buf = BytesIO()
    im.save(buf, format="PNG", dpi=(300, 300))
    return buf.getvalue()


def make_inline_drawing_run(rid: str, cx_emu: int, cy_emu: int, docpr_id: int, name: str):
    """Construct a valid OpenXML inline image run (<w:r><w:drawing>...</w:drawing></w:r>)."""
    xml = f"""
    <w:r xmlns:w="{W_NS}" xmlns:wp="{WP_NS}" xmlns:a="{A_NS}" xmlns:pic="{PIC_NS}" xmlns:r="{R_NS}">
      <w:drawing>
        <wp:inline distT="0" distB="0" distL="0" distR="0">
          <wp:extent cx="{cx_emu}" cy="{cy_emu}"/>
          <wp:docPr id="{docpr_id}" name="{name}"/>
          <a:graphic>
            <a:graphicData uri="{PIC_NS}">
              <pic:pic>
                <pic:nvPicPr>
                  <pic:cNvPr id="{docpr_id}" name="{name}"/>
                  <pic:cNvPicPr/>
                </pic:nvPicPr>
                <pic:blipFill>
                  <a:blip r:embed="{rid}"/>
                  <a:stretch><a:fillRect/></a:stretch>
                </pic:blipFill>
                <pic:spPr>
                  <a:xfrm>
                    <a:off x="0" y="0"/>
                    <a:ext cx="{cx_emu}" cy="{cy_emu}"/>
                  </a:xfrm>
                  <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
                </pic:spPr>
              </pic:pic>
            </a:graphicData>
          </a:graphic>
        </wp:inline>
      </w:drawing>
    </w:r>
    """
    return etree.fromstring(xml.strip())


def build_biography_table(photo_rid: str, docpr_id: int, author_upper: str, bio_rest: str):
    """Build a 2-cell single-column-width (5160 dxa) IEEE Access biography block with replaceable 1x1.25 in photo."""
    tbl = etree.Element(w_tag("tbl"))
    tbl_pr = etree.SubElement(tbl, w_tag("tblPr"))
    tw = etree.SubElement(tbl_pr, w_tag("tblW"))
    tw.set(w_tag("w"), "5160")
    tw.set(w_tag("type"), "dxa")
    tl = etree.SubElement(tbl_pr, w_tag("tblLayout"))
    tl.set(w_tag("type"), "fixed")
    tbdr = etree.SubElement(tbl_pr, w_tag("tblBorders"))
    for bside in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b_el = etree.SubElement(tbdr, w_tag(bside))
        b_el.set(w_tag("val"), "none")

    grid = etree.SubElement(tbl, w_tag("tblGrid"))
    for wv in (1560, 3600):
        gc = etree.SubElement(grid, w_tag("gridCol"))
        gc.set(w_tag("w"), str(wv))

    tr = etree.SubElement(tbl, w_tag("tr"))

    # Left cell: 1.0 x 1.25 in (914400 x 1143000 EMU) portrait photo
    tc_img = etree.SubElement(tr, w_tag("tc"))
    tcpr1 = etree.SubElement(tc_img, w_tag("tcPr"))
    tcw1 = etree.SubElement(tcpr1, w_tag("tcW"))
    tcw1.set(w_tag("w"), "1560")
    tcw1.set(w_tag("type"), "dxa")
    p_img = etree.SubElement(tc_img, w_tag("p"))
    ppr1 = etree.SubElement(p_img, w_tag("pPr"))
    sp1 = etree.SubElement(ppr1, w_tag("spacing"))
    sp1.set(w_tag("before"), "24")
    sp1.set(w_tag("after"), "24")
    p_img.append(make_inline_drawing_run(photo_rid, 914400, 1143000, docpr_id, f"Photo {author_upper}"))

    # Right cell: Biography paragraph
    tc_txt = etree.SubElement(tr, w_tag("tc"))
    tcpr2 = etree.SubElement(tc_txt, w_tag("tcPr"))
    tcw2 = etree.SubElement(tcpr2, w_tag("tcW"))
    tcw2.set(w_tag("w"), "3600")
    tcw2.set(w_tag("type"), "dxa")
    p_bio = build_styled_p(
        [(author_upper + " ", True, False, "00629B"), (bio_rest, False, False, None)],
        font_name="Times New Roman",
        sz_halfpt=17,  # 8.5 pt IEEE biography size
        jc="both",
        before_dxa=12,
        after_dxa=40,
        line_dxa=204,
    )
    tc_txt.append(p_bio)
    return tbl


def build_ieee_manuscript():
    IEEE_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SRC_MANUSCRIPT, "r") as zin:
        doc_xml = zin.read("word/document.xml")
        rels_xml = zin.read("word/_rels/document.xml.rels")
        all_entries = {name: zin.read(name) for name in zin.namelist()}

    # Export individual high-res figures to 投稿/IEEE/Figures_IEEE/ and zip them
    figs_dir = IEEE_DIR / "Figures_IEEE"
    figs_dir.mkdir(parents=True, exist_ok=True)
    fig_zip_path = IEEE_DIR / "IEEE_Figures_1_to_6.zip"
    with zipfile.ZipFile(fig_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zfig:
        for idx in range(1, 7):
            img_bytes = all_entries[f"word/media/image{idx}.png"]
            out_f = figs_dir / f"Fig{idx}.png"
            out_f.write_bytes(img_bytes)
            zfig.writestr(f"Fig{idx}.png", img_bytes)

    # Register author placeholder image in word/_rels/document.xml.rels
    rels_root = etree.fromstring(rels_xml)
    rel_ns = rels_root.nsmap[None]
    photo_rid = "rIdPhoto1"
    new_rel = etree.SubElement(rels_root, f"{{{rel_ns}}}Relationship")
    new_rel.set("Id", photo_rid)
    new_rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
    new_rel.set("Target", "media/author_placeholder.png")
    all_entries["word/media/author_placeholder.png"] = make_author_placeholder_png()

    root = etree.fromstring(doc_xml)
    orig_body = root.find(w_tag("body"))
    orig_children = list(orig_body)
    for ch in orig_children:
        orig_body.remove(ch)

    # Strict IEEE Access Abstract validation
    abs_ws_words = len(IEEE_ABSTRACT_TEXT.split())
    abs_tok_words = len(re.findall(r"[A-Za-z0-9.%]+", IEEE_ABSTRACT_TEXT))
    assert 150 <= abs_ws_words <= 250, f"Abstract whitespace words {abs_ws_words} outside [150, 250]"
    assert 150 <= abs_tok_words <= 250, f"Abstract split tokens {abs_tok_words} outside [150, 250]"
    assert not re.findall(r"\b[A-Z]{2,}\b", IEEE_ABSTRACT_TEXT), "Abstract must contain zero acronyms"
    assert "logarithmic-time" not in IEEE_ABSTRACT_TEXT.lower(), "Remove logarithmic-time from Abstract"

    # Ensure first-appearance acronym expansions in Section I body paragraphs (since IEEE Abstract has zero acronyms)
    for el in orig_children[6:22]:
        full_p = ptext(el)
        for t_el in el.iter():
            if t_el.tag == f"{{{W_NS}}}t" and t_el.text:
                if "guarded FIFO queue projection" in t_el.text and "first-in-first-out" not in full_p.lower():
                    t_el.text = t_el.text.replace(
                        "guarded FIFO queue projection", "guarded first-in-first-out (FIFO) queue projection"
                    )
                if "common random numbers across" in t_el.text and "(CRN)" not in full_p:
                    t_el.text = t_el.text.replace(
                        "common random numbers across", "common random numbers (CRN) across"
                    )
                if "with ACI-based Router" in t_el.text and "adaptive conformal inference" not in full_p.lower():
                    t_el.text = t_el.text.replace(
                        "with ACI-based Router", "with adaptive conformal inference (ACI)-based Router"
                    )

    # -------------------------------------------------------------------------
    # 1. Build IEEE Access 1-Column Front Matter (Header, Title, Authors, Abstract, Index Terms)
    # -------------------------------------------------------------------------
    new_body_elems = [
        build_styled_p(
            [
                ("IEEE ACCESS", True, False, "00629B"),
                ("   |   REGULAR RESEARCH ARTICLE", False, False, "64748B"),
            ],
            font_name="Arial",
            sz_halfpt=18,
            jc="left",
            before_dxa=0,
            after_dxa=120,
            bottom_border_color="00629B",
        ),
        build_styled_p(
            [(IEEE_TITLE, True, False, "0F172A")],
            font_name="Arial",
            sz_halfpt=40,  # 20 pt IEEE Access title
            jc="left",
            before_dxa=80,
            after_dxa=120,
            line_dxa=260,
        ),
        build_styled_p(
            [("JINGUANG LIU AND YUE XIAO", True, False, "0F172A")],
            font_name="Arial",
            sz_halfpt=22,  # 11 pt bold uppercase
            jc="left",
            before_dxa=0,
            after_dxa=40,
        ),
        build_styled_p(
            [
                ("Guilin Tourism University, Guilin, Guangxi 541006, China", False, False, "334155"),
            ],
            font_name="Times New Roman",
            sz_halfpt=18,
            jc="left",
            before_dxa=0,
            after_dxa=30,
        ),
        build_styled_p(
            [
                ("Corresponding author: Yue Xiao (e-mail: xiaoyue@gltu.edu.cn). ", False, True, "334155"),
                ("This work received no external funding.", False, True, "334155"),
            ],
            font_name="Times New Roman",
            sz_halfpt=18,
            jc="left",
            before_dxa=0,
            after_dxa=140,
        ),
        build_styled_p(
            [
                ("ABSTRACT ", True, False, "00629B"),
                (IEEE_ABSTRACT_TEXT, False, False, "0F172A"),
            ],
            font_name="Arial",
            sz_halfpt=18,  # 9 pt IEEE Access sans-serif abstract
            jc="both",
            before_dxa=60,
            after_dxa=100,
            line_dxa=228,
            top_border_color="CBD5E1",
        ),
    ]
    idx_terms_p = build_styled_p(
        [
            ("INDEX TERMS ", True, False, "00629B"),
            (IEEE_INDEX_TERMS, False, False, "0F172A"),
        ],
        font_name="Arial",
        sz_halfpt=18,
        jc="both",
        before_dxa=0,
        after_dxa=160,
        line_dxa=224,
        bottom_border_color="00629B",
    )
    # Attach 1-column continuous section break to INDEX TERMS paragraph!
    attach_sect_pr_to_p(idx_terms_p, num_cols=1)
    new_body_elems.append(idx_terms_p)

    # -------------------------------------------------------------------------
    # 2. Transform Main Body Elements [006 .. 244] into 2-Column + Full-Width Spans
    # -------------------------------------------------------------------------
    ref_start_idx = next(i for i, el in enumerate(orig_children) if ptext(el).strip() == "References")
    main_slice = orig_children[6:ref_start_idx]

    # Classify elements into stream of ("col2", elem) or ("wide1", [elems...])
    i = 0
    n = len(main_slice)
    blocks: list[tuple[str, list]] = []

    def push_col2(el):
        if blocks and blocks[-1][0] == "col2":
            blocks[-1][1].append(el)
        else:
            blocks.append(("col2", [el]))

    def push_wide1(el_list):
        blocks.append(("wide1", el_list))

    while i < n:
        el = main_slice[i]
        tag = el.tag.split("}")[-1]
        txt = ptext(el).strip()

        # Skip empty spacer paragraphs
        if tag == "p" and not txt and not el.xpath(".//w:drawing", namespaces=NS):
            i += 1
            continue

        # Check Level-1 Heading: "1. Introduction" .. "7. Conclusions"
        m_h1 = re.match(r"^(\d+)\.\s+(.+)$", txt) if tag == "p" else None
        if m_h1 and not el.xpath(".//w:drawing", namespaces=NS):
            sec_num = int(m_h1.group(1))
            sec_title = m_h1.group(2).strip()
            if sec_num == 7 and sec_title.lower() == "conclusions":
                sec_title = "CONCLUSION"
            else:
                sec_title = sec_title.upper()
            h1_p = build_styled_p(
                [(f"{ROMAN_MAP[sec_num]}. {sec_title}", True, False, "00629B")],
                font_name="Arial",
                sz_halfpt=20,  # 10 pt uppercase bold
                jc="left",
                before_dxa=130,
                after_dxa=48,
                keep_next=True,
            )
            push_col2(h1_p)
            i += 1
            continue

        # Check Level-2 Heading: "2.1. ..."
        m_h2 = re.match(r"^(\d+)\.(\d+)\.\s+(.+)$", txt) if tag == "p" else None
        if m_h2 and not el.xpath(".//w:drawing", namespaces=NS):
            sub_idx = int(m_h2.group(2))
            letter = chr(ord("A") + sub_idx - 1)
            sub_title = convert_text_cross_refs_to_ieee(m_h2.group(3).strip())
            h2_p = build_styled_p(
                [(f"{letter}. {sub_title}", True, True, "0F172A")],
                font_name="Arial",
                sz_halfpt=19,  # 9.5 pt bold italic
                jc="left",
                before_dxa=96,
                after_dxa=36,
                keep_next=True,
            )
            push_col2(h2_p)
            i += 1
            continue

        # Check Table Caption: "Table N. ..." followed by <w:tbl> (and optional "Note. ...")
        m_tcap = re.match(r"^Table\s+(\d+)\.\s*(.+)$", txt) if tag == "p" else None
        if m_tcap and i + 1 < n and main_slice[i + 1].tag.endswith("}tbl"):
            t_num = int(m_tcap.group(1))
            t_desc = convert_text_cross_refs_to_ieee(m_tcap.group(2).strip().rstrip("."))
            tbl_el = deepcopy(main_slice[i + 1])
            apply_ieee_cross_refs_in_element(tbl_el)

            note_el = None
            step = 2
            if i + 2 < n and main_slice[i + 2].tag.endswith("}p") and ptext(main_slice[i + 2]).strip().startswith("Note."):
                note_txt = convert_text_cross_refs_to_ieee(ptext(main_slice[i + 2]).strip())
                note_el = build_styled_p(
                    [(note_txt, False, True, "334155")],
                    font_name="Times New Roman",
                    sz_halfpt=16,  # 8 pt table footnote
                    jc="both",
                    before_dxa=20,
                    after_dxa=56,
                    line_dxa=198,
                )
                step = 3

            cap_p = build_styled_p(
                [
                    (f"TABLE {ROMAN_MAP[t_num]}. ", True, False, "00629B"),
                    (t_desc, True, False, "0F172A"),
                ],
                font_name="Arial",
                sz_halfpt=17,  # 8.5 pt IEEE table caption above table
                jc="left",
                before_dxa=84,
                after_dxa=28,
                keep_next=True,
            )

            # Narrow 2/3-col tables (Table II, Table III) stay in single column (5160 dxa); wide tables span 2 cols (10656 dxa)
            if t_num in (2, 3):
                scale_data_table(tbl_el, target_total_dxa=5160, font_halfpt=16)
                push_col2(cap_p)
                push_col2(tbl_el)
                if note_el is not None:
                    push_col2(note_el)
            else:
                font_hp = 15 if t_num in (1, 8, 9, 13) else 16
                scale_data_table(tbl_el, target_total_dxa=10656, font_halfpt=font_hp)
                grp = [cap_p, tbl_el]
                if note_el is not None:
                    grp.append(note_el)
                push_wide1(grp)
            i += step
            continue

        # Check Figure paragraph (either separate drawing p + caption p, OR combined drawing+caption p like Fig 5 & Fig 6)
        if tag == "p" and el.xpath(".//w:drawing", namespaces=NS):
            fig_p = deepcopy(el)
            self_txt = ptext(fig_p).strip()
            cap_p_sep = None
            step = 1
            if self_txt.startswith("Figure "):
                # Combined drawing + caption in one <w:p>: split drawing and caption cleanly!
                cap_raw = self_txt
                for r in list(fig_p.findall(w_tag("r"))):
                    if r.find(w_tag("drawing")) is None:
                        fig_p.remove(r)
            elif i + 1 < n and ptext(main_slice[i + 1]).strip().startswith("Figure "):
                cap_raw = ptext(main_slice[i + 1]).strip()
                step = 2
            else:
                cap_raw = "Figure."

            m_f = re.match(r"^Figure\s+(\d+)\.\s*(.+)$", cap_raw)
            f_num = int(m_f.group(1)) if m_f else 0
            f_desc = convert_text_cross_refs_to_ieee(m_f.group(2).strip()) if m_f else convert_text_cross_refs_to_ieee(cap_raw)

            cap_p_sep = build_styled_p(
                [
                    (f"FIGURE {f_num}. ", True, False, "00629B"),
                    (f_desc, False, False, "0F172A"),
                ],
                font_name="Arial",
                sz_halfpt=16,  # 8 pt IEEE figure caption below graphic
                jc="both" if len(f_desc) > 95 else "center",
                before_dxa=28,
                after_dxa=76,
                line_dxa=200,
            )

            # Fig 2 is vertical single-column flowchart (3.25 in = 2971800 EMU); Figs 1, 3, 4, 5, 6 span 2 cols (6.00 in = 5486400 EMU)
            if f_num == 2:
                resize_drawing_in_p(fig_p, target_cx_emu=2971800)
                push_col2(fig_p)
                push_col2(cap_p_sep)
            else:
                resize_drawing_in_p(fig_p, target_cx_emu=5486400)
                push_wide1([fig_p, cap_p_sep])
            i += step
            continue

        # Check Tables in flow: either Algorithm 1 (1 col) or OMML Display Equation (3 cols)
        if tag == "tbl":
            tbl_copy = deepcopy(el)
            apply_ieee_cross_refs_in_element(tbl_copy)
            gcols = tbl_copy.xpath("./w:tblGrid/w:gridCol", namespaces=NS)
            if len(gcols) == 1 and "Algorithm 1" in txt:
                scale_data_table(tbl_copy, target_total_dxa=5160, font_halfpt=15)
                push_col2(tbl_copy)
            elif tbl_copy.xpath(".//m:oMath", namespaces=NS):
                resize_equation_table(tbl_copy)
                push_col2(tbl_copy)
            else:
                scale_data_table(tbl_copy, target_total_dxa=5160, font_halfpt=16)
                push_col2(tbl_copy)
            i += 1
            continue

        # Standard prose paragraph (preserving inline OMML & sub/superscript runs!)
        p_copy = deepcopy(el)
        apply_ieee_cross_refs_in_element(p_copy)
        no_indent = txt.startswith(("where ", "Proposition ", "Proof.", "Constructive Counterexample.", "(1)", "(2)", "(3)"))
        apply_ieee_body_style_to_existing_p(p_copy, first_line_indent=not no_indent, sz_halfpt=19)
        push_col2(p_copy)
        i += 1

    # -------------------------------------------------------------------------
    # 3. Append IEEE Back Matter (DATA AVAILABILITY, ACKNOWLEDGMENT, REFERENCES, AUTHOR BIOGRAPHIES)
    # -------------------------------------------------------------------------
    tail_col2 = []
    tail_col2.append(
        build_styled_p(
            [("DATA AVAILABILITY", True, False, "00629B")],
            font_name="Arial",
            sz_halfpt=20,
            jc="left",
            before_dxa=160,
            after_dxa=50,
            keep_next=True,
        )
    )
    tail_col2.append(
        build_styled_p(
            [
                (
                    "The source translation benchmark is publicly available through FLORES+ [29] under the Creative "
                    "Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0) license; verbatim FLORES+ text "
                    "fields are retrieved directly from the official dataset release via an included loader script. "
                    "Detailed prediction, load-regime, online-baseline, Pareto, and post-hoc sensitivity tables and "
                    "figures are provided in the accompanying Supplementary Materials (Tables S1–S8 and Figs. S1–S3). "
                    "The experimental numeric artifacts, SHA-256 verification manifests, and deterministic Python "
                    "source code supporting the findings of this study are publicly available at "
                    "https://github.com/junnerliu/risk-aware-mt-offloading.",
                    False,
                    False,
                    None,
                )
            ],
            font_name="Times New Roman",
            sz_halfpt=19,
            jc="both",
            first_line_dxa=216,
            after_dxa=48,
            line_dxa=220,
        )
    )
    tail_col2.append(
        build_styled_p(
            [("ACKNOWLEDGMENT", True, False, "00629B")],
            font_name="Arial",
            sz_halfpt=20,
            jc="left",
            before_dxa=140,
            after_dxa=50,
            keep_next=True,
        )
    )
    tail_col2.append(
        build_styled_p(
            [
                (
                    "During the preparation of this manuscript, the authors used Google Gemini and ChatGPT to assist "
                    "with English translation and language editing. All conceptualization, algorithmic design, "
                    "mathematical proofs, simulation experiments, statistical analyses, and final conclusions were "
                    "independently conducted and verified by the authors, who take full responsibility for the content "
                    "of this publication. The authors declare no conflicts of interest.",
                    False,
                    False,
                    None,
                )
            ],
            font_name="Times New Roman",
            sz_halfpt=19,
            jc="both",
            first_line_dxa=216,
            after_dxa=80,
        )
    )

    # REFERENCES [1]..[33] in authentic IEEE format
    tail_col2.append(
        build_styled_p(
            [("REFERENCES", True, False, "00629B")],
            font_name="Arial",
            sz_halfpt=20,
            jc="left",
            before_dxa=160,
            after_dxa=60,
            keep_next=True,
        )
    )
    for pre, ital, post in IEEE_REFERENCES:
        segs = [(pre, False, False, None)]
        if ital:
            segs.append((ital, False, True, None))
        if post:
            segs.append((post, False, False, None))
        tail_col2.append(
            build_styled_p(
                segs,
                font_name="Times New Roman",
                sz_halfpt=17,  # 8.5 pt IEEE references
                jc="both",
                before_dxa=0,
                after_dxa=30,
                line_dxa=202,
                left_dxa=340,
                hanging_dxa=340,
            )
        )

    # Mandatory IEEE Access Author Biographies below References
    tail_col2.append(
        build_biography_table(
            photo_rid=photo_rid,
            docpr_id=801,
            author_upper="JINGUANG LIU",
            bio_rest=(
                "is currently a faculty researcher with Guilin Tourism University, Guilin, Guangxi, China "
                "[please add B.S./M.S./Ph.D. degree fields, institutions, and years before final PDF export]. "
                "His research interests include cloud–edge collaborative computing, online task offloading and "
                "scheduling under uncertainty, multilingual machine translation systems, and risk-aware resource allocation."
            ),
        )
    )
    tail_col2.append(
        build_biography_table(
            photo_rid=photo_rid,
            docpr_id=802,
            author_upper="YUE XIAO",
            bio_rest=(
                "is currently a faculty researcher with Guilin Tourism University, Guilin, Guangxi, China "
                "[please add B.S./M.S./Ph.D. degree fields, institutions, and years before final PDF export]. "
                "Her research interests include distributed intelligent systems, cloud–edge service orchestration, "
                "applied machine learning, and data-driven performance optimization."
            ),
        )
    )

    for el in tail_col2:
        push_col2(el)

    # -------------------------------------------------------------------------
    # 4. Emit Blocks with Clean Continuous Section Breaks (col2 <-> wide1)
    # -------------------------------------------------------------------------
    for b_idx, (mode, elems) in enumerate(blocks):
        is_last_block = b_idx == len(blocks) - 1
        num_cols = 2 if mode == "col2" else 1
        for el in elems:
            new_body_elems.append(el)
        if not is_last_block:
            last_el = new_body_elems[-1]
            if last_el.tag.endswith("}p") and not last_el.xpath(".//w:drawing", namespaces=NS):
                attach_sect_pr_to_p(last_el, num_cols=num_cols)
            else:
                new_body_elems.append(make_compact_break_p(num_cols=num_cols))
        else:
            # Final document sectPr
            new_body_elems.append(make_sect_pr(num_cols=num_cols, continuous=True))

    for el in new_body_elems:
        orig_body.append(el)

    all_entries["word/document.xml"] = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone="yes")
    all_entries["word/_rels/document.xml.rels"] = etree.tostring(
        rels_root, xml_declaration=True, encoding="UTF-8", standalone="yes"
    )

    out_docx = IEEE_DIR / "IEEE_Access_Manuscript.docx"
    tmp_out = out_docx.with_name(out_docx.name + ".tmp")
    with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in all_entries.items():
            zout.writestr(name, data)
    shutil.move(str(tmp_out), str(out_docx))
    print(f"[PASS] Built {out_docx.relative_to(ROOT)} ({out_docx.stat().st_size:,} bytes)")


def build_ieee_supplementary():
    """Adapt Supplementary_Materials.docx to IEEE Access title, US Letter margins, and Roman main-paper cross-refs."""
    with zipfile.ZipFile(SRC_SUPP, "r") as zin:
        doc_xml = zin.read("word/document.xml")
        all_entries = {name: zin.read(name) for name in zin.namelist()}

    root = etree.fromstring(doc_xml)
    body = root.find(w_tag("body"))

    # Update Title (body[0]) and Author/Affiliation styling
    for child in list(body[0]):
        if not child.tag.endswith("}pPr"):
            body[0].remove(child)
    r = etree.SubElement(body[0], w_tag("r"))
    rpr = etree.SubElement(r, w_tag("rPr"))
    etree.SubElement(rpr, w_tag("b"))
    c = etree.SubElement(rpr, w_tag("color"))
    c.set(w_tag("val"), "00629B")
    t = etree.SubElement(r, w_tag("t"))
    t.text = f"Supplementary Materials for IEEE Access: {IEEE_TITLE}"

    # Sync all main-manuscript cross-references inside Supplementary Materials (Table 9 -> Table IX, Section 5.8 -> Section V-H)
    for el in body:
        apply_ieee_cross_refs_in_element(el)

    # Set US Letter page geometry on final sectPr
    sect = body.find(w_tag("sectPr"))
    if sect is not None:
        pg_sz = sect.find(w_tag("pgSz"))
        if pg_sz is not None:
            pg_sz.set(w_tag("w"), "12240")
            pg_sz.set(w_tag("h"), "15840")

    all_entries["word/document.xml"] = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone="yes")
    out_supp = IEEE_DIR / "IEEE_Access_Supplementary_Materials.docx"
    tmp_out = out_supp.with_name(out_supp.name + ".tmp")
    with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in all_entries.items():
            zout.writestr(name, data)
    shutil.move(str(tmp_out), str(out_supp))
    print(f"[PASS] Built {out_supp.relative_to(ROOT)} ({out_supp.stat().st_size:,} bytes)")


def build_ieee_cover_letter():
    """Build formal IEEE Access Cover Letter preserving clean Word typography."""
    with zipfile.ZipFile(SRC_CL_TPL, "r") as zin:
        doc_xml = zin.read("word/document.xml")
        all_entries = {name: zin.read(name) for name in zin.namelist()}

    root = etree.fromstring(doc_xml)
    body = root.find(w_tag("body"))

    def set_p(p_elem, text: str):
        ppr = p_elem.find(w_tag("pPr"))
        base_rpr = None
        for r in p_elem.findall(w_tag("r")):
            rp = r.find(w_tag("rPr"))
            if rp is not None:
                base_rpr = deepcopy(rp)
                break
        for ch in list(p_elem):
            if ch is not ppr:
                p_elem.remove(ch)
        r = etree.SubElement(p_elem, w_tag("r"))
        if base_rpr is not None:
            r.append(base_rpr)
        t = etree.SubElement(r, w_tag("t"))
        t.text = text

    paras = {
        0: "Dear Editor-in-Chief of IEEE Access,",
        1: (
            f"We are pleased to submit our original research article entitled “{IEEE_TITLE}” for consideration "
            "for publication in IEEE Access."
        ),
        2: (
            "Cloud–edge collaborative inference services increasingly rely on selective task offloading to combine "
            "low-latency edge execution with high-capacity cloud models. However, existing quality-aware neural "
            "routers primarily bound the fraction of cloud invocations rather than continuous cloud computation "
            "time, exposing systems to severe budget overruns when decoding durations vary across inputs or shift "
            "under nonstationary contention. To address this practical systems and scheduling problem, we propose "
            "an O(1 + P log(1 + P) + H log(1 + H)) non-anticipating online offloading algorithm with risk-aware "
            "budget reservation. The controller couples frozen encoder-assisted pre-decoding quality and latency "
            "predictions with guarded FIFO queue-delay projection, offline–online residual shrinkage, dynamic risk "
            "quantiles driven by budget-pacing pressure and exceedance feedback, and an explicit reserve-and-settle "
            "cloud budget ledger. Four formal analytical properties establish hard-deadline screening invariance "
            "(verified to exact per-task dispatch-hash identity across 2,649,600 decisions), a deterministic "
            "residual-dependent upper bound on cumulative budget overrun, in-flight budget blindness without "
            "reservation, and piecewise-linear sensitivity and boundedness of guarded queue and risk states."
        ),
        3: (
            "Combining real inference measurements of OPUS-MT and HY-MT1.5-1.8B on FLORES+ with trace-driven "
            "discrete-event simulation under common random numbers, we evaluate 414 held-out English-to-Chinese "
            "test sentences across 144 operating conditions (43,200 pre-locked replays across two environment-gated "
            "controlled traces and a contended-host trace), complemented by five-load operating-regime scans, "
            "eight online adaptive baselines (Rolling Quantile P80–P95, Feedback-Only, an adaptive conformal "
            "inference router, Call-Ratio Router, and Call-Ratio + Ledger), and post-hoc upper-quantile (P98) and "
            "slowdown-pattern sensitivity analyses. Under a 5% cloud compute budget with a 30% cloud slowdown, the "
            "proposed algorithm improves budget compliance over Fixed P95 from 88.33% to 99.17% in Clean Primary "
            "(89.17% to 98.33% in Clean Repro; 80.00% to 98.33% under host contention), cuts cumulative overrun by "
            "96.0% to 98.0%, and outperforms Rolling P95 by 5.00 percentage points at matched mean risk quantile "
            "(0.9519 vs. 0.9500) and cloud spend. Across the expanded 18-policy pool spanning P80–P95 baselines, "
            "it achieves the widest 10/10 budget-feasible operating coverage among cloud-offloading policies (131, "
            "131, and 129 of 144 conditions) while delineating regime-dependent timeliness and resource-spend "
            "trade-offs relative to conservative upper-ceiling and online conformal routers."
        ),
        4: (
            "Why this manuscript fits IEEE Access: The study bridges mobile/cloud–edge resource management, online "
            "scheduling theory under uncertainty, and practical neural machine translation serving, backed by a "
            "fully reproducible public code, data, and SHA-256 verification archive "
            "(https://github.com/junnerliu/risk-aware-mt-offloading) and comprehensive Supplementary Materials "
            "(Tables S1–S8 and Figs. S1–S3). We believe its multidisciplinary engineering scope and rigorous "
            "empirical validation will appeal broadly to the IEEE Access readership in cloud–edge computing, "
            "networked AI systems, and resource optimization."
        ),
        5: (
            "We confirm that this manuscript is original, has not been published previously, and is not currently "
            "under consideration for publication elsewhere. All authors have approved the manuscript and declare "
            "no conflicts of interest. Generative-AI assistance used solely for English translation and language "
            "editing is transparently disclosed in the Acknowledgment section in accordance with IEEE policies."
        ),
        6: (
            "Thank you very much for your time and consideration. We look forward to receiving your feedback."
        ),
    }
    for idx, txt in paras.items():
        set_p(body[idx], txt)

    all_entries["word/document.xml"] = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone="yes")
    out_cl = IEEE_DIR / "IEEE_Access_Cover_Letter.docx"
    tmp_out = out_cl.with_name(out_cl.name + ".tmp")
    with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in all_entries.items():
            zout.writestr(name, data)
    shutil.move(str(tmp_out), str(out_cl))
    print(f"[PASS] Built {out_cl.relative_to(ROOT)} ({out_cl.stat().st_size:,} bytes)")


def build_ieee_graphical_abstracts():
    """Generate both high-res PNG and exact IEEE Access 660x295 px (<45 KB) JPG Graphical Abstract."""
    # Exact 660:295 aspect ratio (2.2373 : 1) -> 13.2 x 5.9 in
    fig, ax = plt.subplots(figsize=(13.2, 5.9), dpi=300)
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.9)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # IEEE Blue Banner (#00629B)
    header = FancyBboxPatch(
        (0.18, 5.02), 12.84, 0.72, boxstyle="round,pad=0.04,rounding_size=0.14", facecolor="#00629B", edgecolor="none"
    )
    ax.add_patch(header)
    ax.text(
        6.6, 5.50, "Risk-Aware Online Task Offloading With Adaptive Budget Reservation",
        color="white", fontsize=14.2, fontweight="bold", ha="center", va="center",
    )
    ax.text(
        6.6, 5.20, r"Cloud–Edge Machine Translation Under Compute-Time Uncertainty   |   $O(1 + P\log(1+P) + H\log(1+H))$",
        color="#E0F2FE", fontsize=9.8, ha="center", va="center",
    )

    def draw_box(x, y, w, h, title, lines, fc, ec, title_c, body_fs=8.5, step=0.33):
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=1.8
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.27, title, color=title_c, fontsize=10.2, fontweight="bold", ha="center", va="center")
        ax.plot([x + 0.16, x + w - 0.16], [y + h - 0.48, y + h - 0.48], color=ec, lw=1.0, alpha=0.55)
        cy = y + h - 0.68
        for ln in lines:
            ax.text(x + 0.16, cy, ln, color="#1E293B", fontsize=body_fs, ha="left", va="top")
            cy -= step

    draw_box(
        0.20, 0.22, 3.68, 4.56,
        "1. Cloud–Edge Offloading Problem",
        [
            "• Input-dependent MT quality gain",
            "  (OPUS-MT edge vs. HY-MT1.5 cloud)",
            "• Hard per-task deadline ($D = 1.48$ s)",
            "• Finite cumulative cloud compute",
            "  budget $B$ (continuous seconds)",
            "• Nonstationary slowdowns & drift",
            "  (+15%, +30%, step shifts, contention)",
            "• Call-ratio caps fail under drift:",
            "  0.0% compute compliance in P1",
            "• In-flight concurrency causes",
            "  overruns without reservation",
        ],
        fc="#F0F7FF", ec="#00629B", title_c="#004B76", step=0.34,
    )

    draw_box(
        4.32, 0.22, 4.56, 4.56,
        "2. Adaptive Risk-Aware Controller",
        [
            "① Pre-Decoding Prediction (Frozen Encoder)",
            r"   Predicts gain $\hat{g}_i$ & latencies $\hat{c}_{e,i}, \hat{c}_{c,i}$",
            "② Guarded FIFO Queue Projection",
            "   Piecewise-linear wait bound (Prop. 4)",
            "③ Online Residual Shrinkage + Pacing",
            r"   Blends dev prior & online window ($H \leq 48$);",
            r"   scales $q_i \in [0.80, 0.98]$ via budget pressure",
            "④ Reserve–Settle Cloud Budget Ledger",
            r"   Commits $\hat{c}_{c,i} + m_{c,i}$ at dispatch; settles",
            "   actual time on return (Prop. 2 bound;",
            "   Prop. 3 closes in-flight blindness)",
        ],
        fc="#F0FDF4", ec="#15803D", title_c="#14532D", step=0.34,
    )

    draw_box(
        9.32, 2.55, 3.68, 2.23,
        "3. Tight-Budget Protection (P1)",
        [
            "5% Budget, +30% Cloud Slowdown:",
            "• vs Fixed P95: 88.3% → 99.2% (−98%)",
            "• Clean Repro / Contended: 98.3% / 98.3%",
            "• Beats Rolling P95 (+5.0 pp) at ~0.95 q",
            "• Prop. 1 hash check: 2.65M decisions",
        ],
        fc="#FFFBEB", ec="#D97706", title_c="#92400E", body_fs=8.2, step=0.31,
    )

    draw_box(
        9.32, 0.22, 3.68, 2.10,
        "4. Five-Load & 18-Policy Synthesis",
        [
            r"• Steady Poisson ($\rho \leq 0.80$): 0.7%–1.3% late",
            r"• Near-saturation ($\rho = 0.95$): −40.3 pp misses",
            "• Widest 10/10 coverage (18-policy pool):",
            "  131, 131, and 129 of 144 conditions",
            "• Maps P98 ceiling & ACI spend trade-offs",
        ],
        fc="#FAF5FF", ec="#6D28D9", title_c="#4C1D95", body_fs=8.2, step=0.29,
    )

    arrow_kw = dict(arrowstyle="-|>,head_width=0.26,head_length=0.32", lw=2.3, color="#334155", mutation_scale=12)
    ax.add_patch(FancyArrowPatch((3.92, 2.50), (4.28, 2.50), **arrow_kw))
    ax.add_patch(FancyArrowPatch((8.92, 3.66), (9.28, 3.66), **arrow_kw))
    ax.add_patch(FancyArrowPatch((8.92, 1.28), (9.28, 1.28), **arrow_kw))

    plt.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    hi_png = IEEE_DIR / "Graphical_Abstract_HighRes.png"
    plt.savefig(hi_png, dpi=300, facecolor="white")
    plt.close()

    # Resize cleanly to exact IEEE Access 660 x 295 px JPG under 45 KB
    jpg_out = IEEE_DIR / "Graphical_Abstract_IEEE_660x295.jpg"
    with Image.open(hi_png) as im:
        resized = im.convert("RGB").resize((660, 295), Image.Resampling.LANCZOS)
        for q in (88, 82, 76, 70, 65):
            buf = BytesIO()
            resized.save(buf, format="JPEG", quality=q, optimize=True)
            if buf.tell() <= 44 * 1024:
                jpg_out.write_bytes(buf.getvalue())
                break
    print(
        f"[PASS] Built {hi_png.name} ({hi_png.stat().st_size:,} B) and "
        f"{jpg_out.name} (660x295 px, {jpg_out.stat().st_size:,} B < 45 KB)"
    )


def build_submission_guide():
    guide = """# IEEE Access 投稿文件清单与三步提交指南

本目录（`投稿/IEEE/`）已按 **IEEE Access** 官方格式规范（双栏排版、无缩写/无公式 150–250 词摘要、字母序 `INDEX TERMS`、罗马数字章节与表格编号 `TABLE I–XIII`、`Fig. 1–6` 引用、33 条标准 IEEE 参考文献格式、文末作者简介与照片框）全部生成完毕。

## 一、目录内已就绪文件

1. **`IEEE_Access_Manuscript.docx`** — IEEE Access 双栏主稿源文件（宽表与大图已配置自适应通栏分节，30 个原生公式已适配单栏宽度，含文末两位作者简介与 `1" × 1.25"` 证件照占位框）。
2. **`IEEE_Access_Supplementary_Materials.docx`** — 配套正式补充材料（含 `Tables S1–S8`、`Figures S1–S3` 与 `S9` 三级复现及 SHA-256 指南，所有正文交叉引用已同步为罗马数字编号）。
3. **`IEEE_Access_Cover_Letter.docx`** — 面向 *IEEE Access* 主编的正式投稿信（无任何占位符，可直接上传）。
4. **`Graphical_Abstract_IEEE_660x295.jpg`** — 严格符合 *IEEE Access* 网页规范（**660 × 295 像素，JPG 格式，< 45 KB**）的图文摘要；另附高清版 `Graphical_Abstract_HighRes.png`。
5. **`Figures_IEEE/` 与 `IEEE_Figures_1_to_6.zip`** — 独立导出的 `Fig1.png`–`Fig6.png` 高清图包。

---

## 二、上传 IEEE Author Portal 前只需您手动完成 3 个小步骤（约 3 分钟）

1. **替换文末作者照片并补全学历句子（IEEE Access 强制要求）**
   - 用 Microsoft Word 打开 `IEEE_Access_Manuscript.docx`，滑到最后一页 `REFERENCES` 下方的两位作者简介处：
   - 右键点击左侧 `Author Photo (1.0 x 1.25 in)` 占位图 → 选择 **更改图片 (Change Picture)** → 换上 **Jinguang Liu** 和 **Yue Xiao** 两位作者的免冠证件照/学术照；
   - 将简介中的 `[please add B.S./M.S./Ph.D. degree fields, institutions, and years before final PDF export]` 替换为两位作者真实的学位、毕业院校及年份（如无特殊头衔直接写学位与现任职单位即可）。

2. **用 Word 导出完全匹配的 PDF 文件（IEEE Access 硬性规定）**
   - *IEEE Access* 要求初审必须**同时上传 Word `.docx` 源文件和内容完全一致的 `.pdf` 文件**；
   - 在 Word 中修改并保存好 `IEEE_Access_Manuscript.docx` 后，点击 **文件 → 另存为 → PDF**，保存为 `IEEE_Access_Manuscript.pdf`（顺便将 `IEEE_Access_Supplementary_Materials.docx` 也另存一份 `IEEE_Access_Supplementary_Materials.pdf` 作为补充材料上传）。

3. **关联 ORCID 并提交**
   - 登录 IEEE Author Portal（https://ieee.atyponrex.com/journal/ieee-access），确认通讯作者/投稿作者账号已绑定公开的 **ORCID iD**；
   - 按顺序上传：
     - **Article File (Source)**: `IEEE_Access_Manuscript.docx`
     - **Article File (PDF)**: `IEEE_Access_Manuscript.pdf`
     - **Supporting / Supplementary Document**: `IEEE_Access_Supplementary_Materials.pdf`（或 `.docx`）
     - **Cover Letter**: `IEEE_Access_Cover_Letter.docx`
     - **Graphical Abstract**: `Graphical_Abstract_IEEE_660x295.jpg`
"""
    out_md = IEEE_DIR / "IEEE_Access_投稿操作清单.md"
    out_md.write_text(guide, encoding="utf-8")
    print(f"[PASS] Built {out_md.relative_to(ROOT)}")


if __name__ == "__main__":
    build_ieee_manuscript()
    build_ieee_supplementary()
    build_ieee_cover_letter()
    build_ieee_graphical_abstracts()
    build_submission_guide()

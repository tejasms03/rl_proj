# Build the report draft: figure, report.tex (IEEEtran, upload to Overleaf) and report_draft.pdf (preview).
# Run: <venv with reportlab + matplotlib>/bin/python docs/report_final/build.py
import os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from content import TITLE, AUTHORS, ABSTRACT, BODY, REFERENCES

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, GREY, INK = "#1F5FA8", "#9AA3AD", "#222222"

# ---------- figure (numbers: runs/vs_plain_ai_test/summary.md, n = 200 each) ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Times New Roman"
fig, ax = plt.subplots(figsize=(3.4, 2.1), dpi=300)
names, means, ses = ["Unchanged AI", "Gegenpress", "Gegen2"], [1.26, 1.93, 2.04], [0.08, 0.08, 0.08]
bars = ax.bar(names, means, yerr=ses, capsize=3, color=[GREY, BLUE, BLUE], width=0.6,
              edgecolor="white", linewidth=1.5, error_kw={"elinewidth": 1, "ecolor": INK})
for b, m in zip(bars, means):
    ax.text(b.get_x() + b.get_width() / 2, m + 0.12, f"{m:.2f}", ha="center", fontsize=8, color=INK)
ax.set_ylabel("Points per match", fontsize=8)
ax.set_ylim(0, 2.5)
ax.tick_params(labelsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.yaxis.grid(True, color="#E3E6EA", linewidth=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_vs_hard_ai.png"))

# action-space test (runs/action_space/summary.md, n = 40 paired)
fig, ax = plt.subplots(figsize=(3.4, 2.1), dpi=300)
names, means, ses = ["Compact\n(round 1)", "Push-up dials\n(round 1)", "Gegenpress V2\n(demo)"], [1.22, 0.74, 0.74], [0.17, 0.16, 0.19]
bars = ax.bar(names, means, yerr=ses, capsize=3, color=[BLUE, GREY, GREY], width=0.6,
              edgecolor="white", linewidth=1.5, error_kw={"elinewidth": 1, "ecolor": INK})
for b_, m in zip(bars, means):
    ax.text(b_.get_x() + b_.get_width() / 2, m + 0.22, f"+{m:.2f}", ha="center", fontsize=8, color=INK)
ax.set_ylabel("Goal difference per match", fontsize=8); ax.set_ylim(0, 1.7); ax.tick_params(labelsize=7.5)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax.yaxis.grid(True, color="#E3E6EA", linewidth=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_action_space.png"))

# system diagram
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(3.4, 1.45), dpi=300); ax.set_xlim(0, 10); ax.set_ylim(0, 4.3); ax.axis("off")
boxes = [(0.1, "Match state\n13-15 numbers"), (2.6, "Manager\n(PPO)"), (5.1, "Style\nset of levers"), (7.6, "Game AI\n11 players")]
for x, t in boxes:
    ax.add_patch(FancyBboxPatch((x, 1.6), 2.2, 1.6, boxstyle="round,pad=0.05,rounding_size=0.25",
                 fc="#EAF1FA" if "Manager" in t else "white", ec=BLUE, lw=1))
    ax.text(x + 1.1, 2.4, t, ha="center", va="center", fontsize=7, color=INK)
for x in (2.3, 4.8, 7.3):
    ax.annotate("", (x + 0.3, 2.4), (x, 2.4), arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
ax.annotate("", (1.2, 1.55), (8.7, 1.55), arrowprops=dict(arrowstyle="->", color=GREY, lw=0.8,
            connectionstyle="arc3,rad=-0.25"))
ax.text(5.0, 0.25, "play changes the match state; event-triggered, about 18 decisions per match", ha="center", fontsize=6.5, color="#555")
fig.savefig(os.path.join(HERE, "fig_system.png"), bbox_inches="tight")

# ---------- LaTeX ----------
def tex(s):
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    for a, b in (("±", r"$\pm$"), ("−", r"$-$"), ("×", r"$\times$"), ("≈", r"$\approx$"),
                 ("≤", r"$\leq$"), ("→", r"$\rightarrow$"), ("É", r"\'E"), ("á", r"\'a"), ("–", "--")):
        s = s.replace(a, b)
    s = re.sub(r"\[(\d)\]", r"\\cite{r\1}", s)
    s = re.sub(r'"([^"]*)"', r"``\1''", s)
    return s

L = [r"\documentclass[conference]{IEEEtran}", r"\usepackage{graphicx,xcolor,booktabs,tabularx,url}",
     r"\newcommand{\todo}[1]{\colorbox{yellow}{\parbox{0.95\linewidth}{\small\textbf{TODO:} #1}}}",
     r"\begin{document}", rf"\title{{{tex(TITLE)}}}", rf"\author{{\IEEEauthorblockN{{{tex(AUTHORS)}}}}}",
     r"\maketitle", rf"\begin{{abstract}}{tex(ABSTRACT)}\end{{abstract}}"]
for blk in BODY:
    k = blk[0]
    if k == "h": L.append(rf"\section{{{tex(blk[1])}}}")
    elif k == "h2": L.append(rf"\subsection{{{tex(blk[1])}}}")
    elif k == "p": L.append(tex(blk[1]) + "\n")
    elif k == "todo": L.append(rf"\todo{{{tex(blk[1])}}}" + "\n")
    elif k == "table":
        _, cap, head, rows, widths = blk
        cols = "".join(rf">{{\raggedright\arraybackslash}}p{{{w*0.92:.2f}\linewidth}}" for w in widths)
        L += [r"\begin{table}[t]", r"\centering", rf"\caption{{{tex(cap)}}}", r"\small",
              rf"\begin{{tabular}}{{{cols}}}", r"\toprule", " & ".join(rf"\textbf{{{tex(h)}}}" for h in head) + r" \\",
              r"\midrule"] + [" & ".join(tex(c) for c in r) + r" \\" for r in rows] + \
             [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    elif k == "fig":
        L += [r"\begin{figure}[t]", r"\centering", rf"\includegraphics[width=\linewidth]{{{blk[1]}}}",
              rf"\caption{{{tex(blk[3])}}}", r"\end{figure}"]
L.append(r"\begin{thebibliography}{9}")
L += [rf"\bibitem{{r{i}}} {tex(r)}" for i, r in enumerate(REFERENCES, 1)]
L += [r"\end{thebibliography}", r"\end{document}"]
open(os.path.join(HERE, "report.tex"), "w").write("\n".join(L) + "\n")

# ---------- PDF preview (two columns, Times, letter) ----------
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Image, Table,
                                TableStyle, NextPageTemplate, FrameBreak, KeepTogether)
F = "/System/Library/Fonts/Supplemental/"
pdfmetrics.registerFont(TTFont("T", F + "Times New Roman.ttf"))
pdfmetrics.registerFont(TTFont("TB", F + "Times New Roman Bold.ttf"))
pdfmetrics.registerFont(TTFont("TI", F + "Times New Roman Italic.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("T", normal="T", bold="TB", italic="TI", boldItalic="TB")

W, H = letter
ml, mr, mt, mb, gap = 0.625 * inch, 0.625 * inch, 0.75 * inch, 1.0 * inch, 0.25 * inch
cw = (W - ml - mr - gap) / 2
st = {
    "title": ParagraphStyle("t", fontName="T", fontSize=22, leading=26, alignment=TA_CENTER),
    "auth": ParagraphStyle("a", fontName="T", fontSize=10, leading=12, alignment=TA_CENTER, spaceAfter=10),
    "p": ParagraphStyle("p", fontName="T", fontSize=10, leading=11.6, alignment=TA_JUSTIFY, firstLineIndent=10),
    "abs": ParagraphStyle("ab", fontName="TB", fontSize=9, leading=10.4, alignment=TA_JUSTIFY),
    "h": ParagraphStyle("h", fontName="T", fontSize=10, leading=12, alignment=TA_CENTER, spaceBefore=8, spaceAfter=4, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="TI", fontSize=10, leading=12, spaceBefore=5, spaceAfter=2, keepWithNext=1),
    "cap": ParagraphStyle("c", fontName="T", fontSize=8, leading=9.4, alignment=TA_JUSTIFY, spaceBefore=3, spaceAfter=6),
    "cell": ParagraphStyle("ce", fontName="T", fontSize=8, leading=9.2),
    "cellb": ParagraphStyle("cb", fontName="TB", fontSize=8, leading=9.2),
    "ref": ParagraphStyle("r", fontName="T", fontSize=8, leading=9.4, leftIndent=14, firstLineIndent=-14),
}
todo_st = ParagraphStyle("todo", parent=st["p"], firstLineIndent=0, backColor=colors.HexColor("#FFF3A6"),
                         borderPadding=3, spaceBefore=4, spaceAfter=6, fontSize=9, leading=10.6)
esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]

story, sec, sub, ntab, nfig = [], 0, 0, 0, 0
story += [Paragraph(esc(TITLE), st["title"]), Spacer(1, 6), Paragraph(esc(AUTHORS), st["auth"]),
          NextPageTemplate("body"), FrameBreak(),
          Paragraph("<i>Abstract</i>—" + esc(ABSTRACT), st["abs"]), Spacer(1, 4)]
for blk in BODY:
    k = blk[0]
    if k == "h":
        sub = 0; story.append(Paragraph(f"{ROMAN[sec]}. {esc(blk[1]).upper()}", st["h"])); sec += 1
    elif k == "h2":
        story.append(Paragraph(f"{chr(65 + sub)}. {esc(blk[1])}", st["h2"])); sub += 1
    elif k == "p": story.append(Paragraph(esc(blk[1]), st["p"]))
    elif k == "todo": story.append(Paragraph("<b>TODO:</b> " + esc(blk[1]), todo_st))
    elif k == "table":
        _, cap, head, rows, widths = blk
        data = [[Paragraph(esc(h), st["cellb"]) for h in head]] + [[Paragraph(esc(c), st["cell"]) for c in r] for r in rows]
        t = Table(data, colWidths=[w * cw for w in widths], repeatRows=1)
        t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                               ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                               ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
        ntab += 1
        story += [Paragraph(f"TABLE {ROMAN[ntab-1]}<br/>" + esc(cap).upper(), ParagraphStyle(
            "tc", parent=st["cap"], alignment=TA_CENTER, keepWithNext=1)), t, Spacer(1, 6)]
    elif k == "fig":
        nfig += 1
        from reportlab.lib.utils import ImageReader as IR
        iw, ih = IR(os.path.join(HERE, blk[1])).getSize()
        img = Image(os.path.join(HERE, blk[1]), width=cw, height=cw * ih / iw)
        story.append(KeepTogether([img, Paragraph(f"Fig. {nfig}. " + esc(blk[3]), st["cap"])]))
story.append(Paragraph("REFERENCES", st["h"]))
story += [Paragraph(f"[{i}] " + esc(r), st["ref"]) for i, r in enumerate(REFERENCES, 1)]

def page_no(c, d):
    c.setFont("T", 8); c.drawCentredString(W / 2, 0.5 * inch, f"DRAFT {d.page}")

doc = BaseDocTemplate(os.path.join(HERE, "report_draft.pdf"), pagesize=letter, title=TITLE)
head_h = 0.95 * inch
first = [Frame(ml, H - mt - head_h, W - ml - mr, head_h, id="head", showBoundary=0),
         Frame(ml, mb, cw, H - mt - mb - head_h, id="c1"), Frame(ml + cw + gap, mb, cw, H - mt - mb - head_h, id="c2")]
body = [Frame(ml, mb, cw, H - mt - mb, id="b1"), Frame(ml + cw + gap, mb, cw, H - mt - mb, id="b2")]
doc.addPageTemplates([PageTemplate("first", first, onPage=page_no), PageTemplate("body", body, onPage=page_no)])
doc.build(story)
from reportlab.lib.utils import ImageReader
import subprocess
print("pages:", subprocess.run(["mdls", "-raw", "-name", "kMDItemNumberOfPages", os.path.join(HERE, "report_draft.pdf")],
                                capture_output=True, text=True).stdout)

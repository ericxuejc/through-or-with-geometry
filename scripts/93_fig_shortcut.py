"""
Figure 2 and appendix Figure 4: decision sectors of the original and geometry-balanced options and the image-free
accuracies.

Usage:  python3 scripts/93_fig_shortcut.py   -> figures/fig_shortcut.tex, figures/fig_shortcut.pdf (and .png)
"""

import importlib.util
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

spec = importlib.util.spec_from_file_location("s91_93", module_path("91_fig_results.py"))
S91 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S91)
spec = importlib.util.spec_from_file_location("s64_93", module_path("factorisation.py"))
S64 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S64)

OUT = ROOT / "figures"
W, H = 13.97, 4.15
TOP = H - 0.04
CASES = [("Original options", ["front", "front-right", "right", "back"], "back"),
         ("Balanced options", ["front", "right", "back", "left"], "back")]

PREAMBLE = r"""\documentclass[border=1pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{amsmath}
\usepackage{tikz}
\usetikzlibrary{arrows.meta}
\definecolor{ink}{HTML}{262626}
\definecolor{mute}{HTML}{666666}
\definecolor{hair}{HTML}{C4C4C4}
\definecolor{sectorfill}{HTML}{E4E4DE}
\definecolor{base}{HTML}{999999}
\tikzset{
  >={Stealth[length=1.7mm,width=1.2mm]},
  every node/.style={font=\fontsize{8.5}{10}\selectfont, text=ink, inner sep=1pt},
  note/.style={font=\fontsize{7.5}{9}\selectfont, text=mute},
  ttl/.style={font=\fontsize{9}{10.5}\selectfont, anchor=north west, inner sep=0pt},
}
\begin{document}
\begin{tikzpicture}[x=1cm, y=1cm, line cap=round, line join=round]
"""


def mang(compass):
    return 90.0 - compass


def pt(c, r, compass):
    a = math.radians(mang(compass))
    return c[0] + r * math.cos(a), c[1] + r * math.sin(a)


def xy(p):
    return f"({p[0]:.3f},{p[1]:.3f})"


def sector(options, gold):
    """the gold's decision sector (start, end, width; compass degrees) under nearest-option assignment, checked against
    step 64's 16-bin sectors."""
    angs = sorted(S64.D8[o] for o in options)
    g = S64.D8[gold]
    i = angs.index(g)
    prev, nxt = angs[i - 1] - (360 if i == 0 else 0), angs[(i + 1) % len(angs)] + (360 if i == len(angs) - 1 else 0)
    a0, a1 = (prev + g) / 2, (g + nxt) / 2
    Wt = S64.sectors(options)
    share = sum(Wt[options.index(gold)]) / S64.K
    assert abs(share - (a1 - a0) / 360) < 1e-9, f"GATE FAILED: sector {a1 - a0} vs step 64's {360 * share}"
    return a0, a1, a1 - a0


def dial(L, c, R, options, gold, title):
    a0, a1, w = sector(options, gold)
    L.append(f"\\node[anchor=south] at {xy((c[0], c[1] + R + 0.42))} {{{title}}};")
    L.append(f"\\fill[sectorfill] {xy(c)} -- {xy(pt(c, R, a0))} arc[start angle={mang(a0):.2f}, end angle={mang(a1):.2f}, "
             f"radius={R}] -- cycle;")
    L.append(f"\\draw[hair, line width=0.5pt] {xy(c)} circle[radius={R}];")
    angs = sorted(S64.D8[o] for o in options)
    for i, a in enumerate(angs):                                       # decision boundaries
        b = (a + (angs[(i + 1) % len(angs)] + (360 if i == len(angs) - 1 else 0))) / 2
        L.append(f"\\draw[mute, line width=0.45pt, dash pattern=on 1.6pt off 1.3pt] {xy(c)} -- {xy(pt(c, R, b))};")
    for o in options:                                                   # option arrows and names
        a = S64.D8[o]
        gl = o == gold
        L.append(f"\\draw[{'ink' if gl else 'mute'}, line width={1.15 if gl else 0.6}pt, ->] {xy(c)} -- "
                 f"{xy(pt(c, 0.86 * R, a))};")
        anchor = {0: "south", 45: "south west", 90: "west", 135: "north west", 180: "north", 225: "north east",
                  270: "east", 315: "south east"}[a]
        name = f"\\textbf{{{o}}}" if gl else o
        L.append(f"\\node[anchor={anchor}, inner sep=1.5pt] at {xy(pt(c, R + 0.04, a))} {{{name}}};")
    L.append(f"\\fill[ink] {xy(c)} circle[radius=0.035];")
    L.append(f"\\node[note, anchor=north] at {xy((c[0], c[1] - R - 0.32))} "
             f"{{sector ${w:.0f}^\\circ$ ({100 * w / 360:.1f}\\% of circle)}};")
    return w


def bars(L, x0, x1, y0, y1, rows, groups, ymax):
    """vertical bars on one axis (0..ymax %): the value on top, a short label below, group labels (original / debiased)
    under those, chance as a dashed line labelled at the right end, clear of the bars."""
    k = (y1 - y0) / ymax
    xb1 = x1 - 0.8                                     # the bars' region; the last 0.8 cm carries the chance label
    slot = (xb1 - x0) / len(rows)
    bw = 0.52 * slot
    for t in (0, 25, 50):
        L.append(f"\\draw[hair, line width=0.35pt] ({x0:.3f},{y0 + k * t:.3f}) -- ({x1:.3f},{y0 + k * t:.3f});")
        L.append(f"\\node[note, anchor=east] at ({x0 - 0.05:.3f},{y0 + k * t:.3f}) {{{t}}};")
    L.append(f"\\draw[ink, line width=0.5pt] ({x0:.3f},{y0:.3f}) -- ({x0:.3f},{y1:.3f});")
    L.append(f"\\node[note, rotate=90, anchor=south] at ({x0 - 0.4:.3f},{(y0 + y1) / 2:.3f}) {{accuracy (\\%)}};")
    for i, (label, v, col) in enumerate(rows):
        xc = x0 + slot * (i + 0.5)
        L.append(f"\\fill[{col}] ({xc - bw / 2:.3f},{y0:.3f}) rectangle ({xc + bw / 2:.3f},{y0 + k * v:.3f});")
        L.append(f"\\node[anchor=south] at ({xc:.3f},{y0 + k * v + 0.02:.3f}) {{{v:.1f}}};")
        L.append(f"\\node[anchor=north, align=center, font=\\fontsize{{7.5}}{{8.6}}\\selectfont] at ({xc:.3f},{y0 - 0.05:.3f}) "
                 f"{{{label}}};")
    for name, i0, i1 in groups:                        # original / debiased, under their bars
        xa, xb = x0 + slot * (i0 + 0.12), x0 + slot * (i1 + 0.88)
        yg = y0 - 0.66
        L.append(f"\\draw[mute, line width=0.4pt] ({xa:.3f},{yg:.3f}) -- ({xb:.3f},{yg:.3f});")
        L.append(f"\\node[note, anchor=north] at ({(xa + xb) / 2:.3f},{yg - 0.02:.3f}) {{{name}}};")
    L.append(f"\\draw[ink, line width=0.5pt] ({x0:.3f},{y0:.3f}) -- ({x1:.3f},{y0:.3f});")
    L.append(f"\\draw[mute, line width=0.6pt, dash pattern=on 2.2pt off 1.6pt] ({x0:.3f},{y0 + k * 25:.3f}) -- "
             f"({x1:.3f},{y0 + k * 25:.3f});")
    L.append(f"\\node[note, anchor=south east] at ({x1:.3f},{y0 + k * 25 + 0.01:.3f}) {{chance}};")


def numbers():
    ln = [x for x in S91.lines("viewspatial_shortcut.md") if x.startswith("Text-only baselines")][0]
    orig = float(re.search(r"uniform among those options (\d+\.\d) \(all 669", ln).group(1))
    only = S91.num(S91.row("debiased_prior.md", "options only (uniform)")[3])
    prior = S91.num(S91.row("debiased_prior.md", "benchmark label prior, fitted on the other half")[3])
    assert only == 25.0 and abs(orig - 62.1) < 0.05 and abs(prior - 37.2) < 0.05, "GATE FAILED: the reported numbers moved"
    return orig, only, prior


def figure(sectors_only=False):
    """both panels (appendix), or the two dials alone (the main text's compact Figure 2)."""
    orig, only, prior = numbers()
    if sectors_only:
        L = [PREAMBLE, f"\\useasboundingbox (0.35,0.05) rectangle (7.55,{H - 0.25});"]
        ws = [dial(L, c, 1.08, opts, gold, title) for c, (title, opts, gold) in zip(((1.85, 1.75), (5.55, 1.75)), CASES)]
        assert ws == [135.0, 90.0], f"GATE FAILED: sectors {ws}"
        L += [r"\end{tikzpicture}", r"\end{document}"]
        return "\n".join(L) + "\n"
    L = [PREAMBLE, f"\\useasboundingbox (0,0) rectangle ({W},{H});"]
    L.append(f"\\node[ttl] at (0,{TOP}) {{\\textbf{{(a)}} Option geometry}};")
    R = 1.08
    ws = [dial(L, c, R, opts, gold, title) for c, (title, opts, gold) in zip(((1.85, 1.75), (5.55, 1.75)), CASES)]
    assert ws == [135.0, 90.0], f"GATE FAILED: sectors {ws}"
    x0 = 7.55
    L.append(f"\\node[ttl] at ({x0},{TOP}) {{\\textbf{{(b)}} Accuracy without the image}};")
    bars(L, x0 + 0.8, W - 0.05, 1.05, TOP - 0.62, [
        ("geometry\\\\heuristic", orig, "ink"),
        ("geometry\\\\heuristic", only, "base"),
        ("label prior\\\\(cross-fitted)", prior, "base")],
        [("original options", 0, 0), ("balanced options", 1, 2)], 70)
    L += [r"\end{tikzpicture}", r"\end{document}"]
    return "\n".join(L) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, tex in (("fig_shortcut", figure()), ("fig_shortcut_sectors", figure(sectors_only=True))):
        (OUT / f"{name}.tex").write_text(tex)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "fig.tex").write_text(tex)
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig.tex"], cwd=tmp,
                               capture_output=True, text=True)
            assert r.returncode == 0, "GATE FAILED: pdflatex\n" + r.stdout[-3000:]
            shutil.copy(Path(tmp) / "fig.pdf", OUT / f"{name}.pdf")
        if shutil.which("pdftoppm"):
            subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(OUT / f"{name}.pdf"),
                            str(OUT / name)], check=True)
    print("saved", sorted(p.name for p in OUT.glob("fig_shortcut*.*")))


if __name__ == "__main__":
    main()

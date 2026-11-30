"""
Figure (appendix): the general top-view geometry of visual perspective taking for a reference person off the optical
axis, drawn in TikZ in the visual language of Figure 1 (same fonts, palette, line widths and arrow heads).

(a) Camera frame: camera at the origin with +x (right) and +z (optical axis); reference P_r = (x_r, z_r) off the axis by
alpha (the angle of the viewing ray); through P_r, the direction parallel to the optical axis is the reference of the
camera frame, from which the bearing theta (to P_t = (x_t, z_t)) and the camera-frame facing phi_cam are measured;
phi_ray is the facing measured from the viewing ray; theta_rel is the angle from the facing to the bearing.
(b) The transformations that compose facing and bearing in one frame. Angles are illustrative (clockwise from +z, seen
from above). The figure states only the geometry; whether appearance-based estimates follow the ray-relative
convention is an empirical question (step 102 / 101), discussed in the caption and the appendix text.
Usage:  python3 scripts/94_fig_geometry.py   -> figures/fig_geometry.{tex,pdf,png}
"""

import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402

OUT = ROOT / "figures"
ALPHA, PHI, THETA = 24.0, 62.0, 132.0          # compass degrees, clockwise from +z
CAM = (1.25, 0.32)
DIST = 3.0
W, H = 11.9, 4.95

PREAMBLE = r"""\documentclass[border=1pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{amsmath,amssymb}
\usepackage{tikz}
\usetikzlibrary{arrows.meta}
\definecolor{ink}{HTML}{262626}
\definecolor{mute}{HTML}{666666}
\definecolor{hair}{HTML}{C4C4C4}
\definecolor{shade}{HTML}{ECECE8}
\definecolor{grad}{HTML}{2F62A3}
\definecolor{sup}{HTML}{2E8C66}
\definecolor{int}{HTML}{BD7C36}
\definecolor{relc}{HTML}{7A5A9E}
\tikzset{
  >={Stealth[length=1.6mm,width=1.15mm]},
  every node/.style={font=\fontsize{8.5}{10}\selectfont, text=ink, inner sep=1pt},
  note/.style={font=\fontsize{7.5}{9}\selectfont, text=mute},
  ttl/.style={font=\fontsize{9}{10.5}\selectfont, anchor=north west, inner sep=0pt},
}
\begin{document}
\hyphenpenalty=10000\exhyphenpenalty=10000
\begin{tikzpicture}[x=1cm, y=1cm, line cap=round, line join=round]
"""


def pt(c, r, compass):
    a = math.radians(90.0 - compass)
    return c[0] + r * math.cos(a), c[1] + r * math.sin(a)


def f(p):
    return f"({p[0]:.3f},{p[1]:.3f})"


def arc(c, r, a0, a1, style, label, lr, lw="0.6pt", la=None):
    s0, s1 = 90.0 - a0, 90.0 - a1
    m = pt(c, lr, (a0 + a1) / 2 if la is None else la)
    return [f"\\draw[{style}, line width={lw}, ->] {f(pt(c, r, a0))} arc[start angle={s0:.2f}, end angle={s1:.2f}, radius={r}];",
            f"\\node at {f(m)} {{{label}}};"]


def figure():
    P = pt(CAM, DIST, ALPHA)
    T = pt(P, 2.0, THETA)
    L = [PREAMBLE, f"\\useasboundingbox (0,0) rectangle ({W},{H});",
         f"\\node[ttl] at (0,{H - 0.05}) {{\\textbf{{(a)}} Camera frame and viewing ray}};",
         f"\\node[ttl] at (6.6,{H - 0.05}) {{\\textbf{{(b)}} One common frame}};"]
    # optical axis, camera axes
    L.append(f"\\draw[mute, line width=0.45pt, dash pattern=on 1.3pt off 1.3pt] {f(CAM)} -- ({CAM[0]:.3f},{H - 0.5:.3f});")
    L.append(f"\\node[note, rotate=90, anchor=south] at ({CAM[0] - 0.02:.3f},{CAM[1] + 2.35:.3f}) {{optical axis}};")
    L.append(f"\\draw[ink, line width=0.5pt, ->] {f(CAM)} -- ({CAM[0] + 0.55:.3f},{CAM[1]:.3f}) node[right, note] {{$+x$}};")
    L.append(f"\\draw[ink, line width=0.5pt, ->] {f(CAM)} -- ({CAM[0]:.3f},{CAM[1] + 0.55:.3f});")
    L.append(f"\\node[note, anchor=east] at ({CAM[0] - 0.04:.3f},{CAM[1] + 0.5:.3f}) {{$+z$}};")
    L.append(f"\\filldraw[fill=ink, draw=ink, line width=0.4pt] ({CAM[0] - 0.16:.3f},{CAM[1] - 0.2:.3f}) rectangle "
             f"({CAM[0] + 0.16:.3f},{CAM[1] - 0.07:.3f});")
    L.append(f"\\filldraw[fill=ink, draw=ink, line width=0.4pt] ({CAM[0] - 0.07:.3f},{CAM[1] - 0.07:.3f}) -- "
             f"({CAM[0] - 0.045:.3f},{CAM[1] - 0.01:.3f}) -- ({CAM[0] + 0.045:.3f},{CAM[1] - 0.01:.3f}) -- "
             f"({CAM[0] + 0.07:.3f},{CAM[1] - 0.07:.3f}) -- cycle;")
    L.append(f"\\node[note, anchor=east] at ({CAM[0] - 0.22:.3f},{CAM[1] - 0.13:.3f}) {{camera}};")
    # viewing ray and the parallel reference direction through P_r
    L.append(f"\\draw[int, line width=0.6pt, dash pattern=on 2pt off 1.3pt] {f(CAM)} -- {f(pt(CAM, DIST + 0.9, ALPHA))};")
    L.append(f"\\node[note, text=int, rotate={90 - ALPHA:.1f}, anchor=north] at {f(pt(CAM, 1.75, ALPHA + 1.5))} {{viewing ray}};")
    L.append(f"\\draw[hair, line width=0.5pt, dash pattern=on 1.3pt off 1.3pt] {f(P)} -- ({P[0]:.3f},{H - 0.5:.3f});")
    L += arc(CAM, 1.05, 0.0, ALPHA, "int", "$\\alpha$", 1.27)
    # facing, bearing, target
    L.append(f"\\draw[sup, line width=1.1pt, ->] {f(P)} -- {f(pt(P, 1.6, PHI))};")
    L.append(f"\\node[text=sup, anchor=south west] at {f(pt(P, 1.62, PHI))} {{facing}};")
    L.append(f"\\draw[grad, line width=1.1pt, ->] {f(P)} -- {f(T)};")
    L.append(f"\\filldraw[fill=grad, draw=grad] {f(T)} circle (1.5pt);")
    L.append(f"\\node[anchor=north west] at ({T[0] + 0.02:.3f},{T[1] - 0.02:.3f}) {{$P_t$}};")
    L += arc(P, 0.5, 0.0, PHI, "sup", "$\\phi_{\\mathrm{cam}}$", 0.76, la=22)
    L += arc(P, 1.08, ALPHA, PHI, "mute", "$\\phi_{\\mathrm{ray}}$", 1.34, lw="0.5pt", la=40)
    L += arc(P, 0.8, PHI, THETA, "relc", "$\\theta_{\\mathrm{rel}}$", 1.07)
    L += arc(P, 1.45, 0.0, THETA, "grad", "$\\theta$", 1.66, la=112)
    L.append(f"\\filldraw[fill=shade, draw=ink, line width=0.6pt] {f(P)} circle (2.4pt);")
    L.append(f"\\node[anchor=east] at ({P[0] - 0.1:.3f},{P[1] + 0.02:.3f}) {{$P_r$}};")
    # (b) the transformations, equals signs aligned
    eq = (r"\begin{aligned} P_r &= (x_r, z_r), \quad P_t = (x_t, z_t) \\[5pt] "
          r"\alpha &= \mathrm{atan2}(x_r,\, z_r) \\[5pt] "
          r"\theta &= \mathrm{atan2}(x_t - x_r,\; z_t - z_r) \\[5pt] "
          r"\phi_{\mathrm{cam}} &= (\phi_{\mathrm{ray}} + \alpha) \bmod 360^\circ \\[5pt] "
          r"\theta_{\mathrm{rel}} &= (\theta - \phi_{\mathrm{cam}}) \bmod 360^\circ \end{aligned}")
    L.append(f"\\node[anchor=north west] at (6.6,{H - 0.55:.2f}) {{${eq}$}};")
    L.append(f"\\node[note, anchor=north west] at (6.6,{H - 3.75:.2f}) {{Clockwise angles in the camera-aligned $x$--$z$ plane.}};")
    L.append("\\end{tikzpicture}\n\\end{document}")
    return "\n".join(L) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tex = figure()
    (OUT / "fig_geometry.tex").write_text(tex)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "fig.tex").write_text(tex)
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig.tex"], cwd=tmp,
                           capture_output=True, text=True)
        assert r.returncode == 0, "GATE FAILED: pdflatex\n" + r.stdout[-3000:]
        shutil.copy(Path(tmp) / "fig.pdf", OUT / "fig_geometry.pdf")
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-png", "-r", "250", "-singlefile", str(OUT / "fig_geometry.pdf"), str(OUT / "fig_geometry")],
                       check=True)
    print("saved figures/fig_geometry.{tex,pdf,png}")


if __name__ == "__main__":
    main()

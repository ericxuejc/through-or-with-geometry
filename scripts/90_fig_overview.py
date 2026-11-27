"""
Figure 1: the overview figure (benchmark example and the three uses of the geometric map).

Usage:  python3 scripts/90_fig_overview.py   -> figures/fig_overview.tex, figures/fig_overview.pdf
                                               (and figures/fig_overview.png when pdftoppm is installed)
"""

import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

OUT = ROOT / "figures"
ITEM = "vs3903"
PHOTO = "fig_overview_photo.jpg"                # written next to the TikZ source at build time only
CROP = (0.21, 0.11, 0.94, 0.90)                 # normalised crop of the photo (x0, y0, x1, y1)
KAPPA_F, KAPPA_B, W_FLIP = 5.0, 7.0, 0.30       # illustrative von Mises concentrations, weight of the facing flip


def load_example():
    """the item, its tool geometry and its licence, from the same sources as step 74's report."""
    spec = importlib.util.spec_from_file_location("s74_90", module_path("74_human_facing.py"))
    S74 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S74)
    vs, P = S74.context()
    r, p = vs[ITEM], P[ITEM]
    tbox = S74.S68.S67.context()[0].get(f"box|{p['file']}|{p['tgt']}")
    coco = json.load(open(ROOT / "data" / "coco" / "annotations" / "instances_val2017.json"))
    im = [x for x in coco["images"] if x["file_name"] == p["file"]][0]
    lic = [x for x in coco["licenses"] if x["id"] == im["license"]][0]
    assert lic["url"].rstrip("/").endswith("licenses/by/2.0"), f"GATE FAILED: licence {lic}"
    ex = dict(question=r["question"], options=r["options"], gold=r["options"][r["answer"]], phi=p["jb"],
              theta=p["tb"], rbox=p["box"], tbox=tbox, file=p["file"], flickr=im["flickr_url"], S64=S74.S64)
    assert all(0 <= v <= 1 for v in ex["rbox"] + ex["tbox"]), "GATE FAILED: boxes are not normalised"
    for b in (ex["rbox"], ex["tbox"]):
        assert CROP[0] < b[0] < b[2] < CROP[2] and CROP[1] < b[1] < b[3] < CROP[3], "GATE FAILED: box outside the crop"
    return ex


def adist(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def vonmises(mu, kappa, K, BIN):
    w = [math.exp(kappa * math.cos(math.radians(k * BIN - mu))) for k in range(K)]
    s = sum(w)
    return [v / s for v in w]


def mang(compass):
    """compass degrees (clockwise from up) -> TikZ degrees (counter-clockwise from +x)."""
    return 90.0 - compass


def pt(c, r, compass):
    a = math.radians(mang(compass))
    return c[0] + r * math.cos(a), c[1] + r * math.sin(a)


def xy(p):
    return f"({p[0]:.3f},{p[1]:.3f})"


def tex_escape(s):
    return "".join("\\" + c if c in "&%$#_{}" else c for c in s)


def rose(c, R, p, BIN):
    """a polar bar chart: one bar per bin, length proportional to the probability; a tick marks 0 (the camera axis)."""
    m = max(p)
    out = [f"\\draw[hair, line width=0.35pt] {xy(c)} circle[radius={R:.3f}];",
           f"\\draw[ink, line width=0.5pt] {xy((c[0], c[1] + R))} -- {xy((c[0], c[1] + R + 0.08))};"]
    half = 0.40 * BIN
    for k, v in enumerate(p):
        r = R * v / m
        if r < 0.02:
            continue
        a1, a2 = mang(k * BIN - half), mang(k * BIN + half)
        out.append(f"\\fill[rose] {xy(c)} -- ++({a1:.2f}:{r:.3f}) arc[start angle={a1:.2f}, end angle={a2:.2f}, "
                   f"radius={r:.3f}] -- cycle;")
    return out


def toward(a, b, r):
    """the point at distance r from a, on the way to b."""
    d = math.hypot(b[0] - a[0], b[1] - a[1])
    return a[0] + r * (b[0] - a[0]) / d, a[1] + r * (b[1] - a[1]) / d


PREAMBLE = r"""\documentclass[border=1pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{tikz}
\usetikzlibrary{arrows.meta}
\definecolor{ink}{HTML}{262626}
\definecolor{mute}{HTML}{666666}
\definecolor{hair}{HTML}{C4C4C4}
\definecolor{shade}{HTML}{ECECE8}
\definecolor{rose}{HTML}{474747}
\definecolor{train}{HTML}{E6DFCF}
\definecolor{grad}{HTML}{2F62A3}
\definecolor{sup}{HTML}{2E8C66}
\definecolor{int}{HTML}{BD7C36}
\tikzset{
  >={Stealth[length=1.6mm,width=1.15mm]},
  every node/.style={font=\fontsize{8.5}{10}\selectfont, text=ink, inner sep=1pt},
  note/.style={font=\fontsize{7.5}{9}\selectfont, text=mute},
  ttl/.style={font=\fontsize{9}{10.5}\selectfont, anchor=north west, inner sep=0pt},
  flow/.style={draw=ink, line width=0.6pt, ->},
  gradP/.style={draw=grad, line width=0.75pt, dash pattern=on 2pt off 1.3pt, ->},
  supP/.style={draw=sup, line width=0.8pt, ->},
  intP/.style={draw=int, line width=0.85pt, ->},
}
\begin{document}
\hyphenpenalty=10000\exhyphenpenalty=10000
\begin{tikzpicture}[x=1cm, y=1cm, line cap=round, line join=round]
"""

W, H = 13.97, 6.45                               # 5.5 in, the NeurIPS text width
TOP = H - 0.06                                   # panel titles
PH_TOP, PH_H = 5.98, 3.40                        # the photo's top edge and height
X0B, YC = 5.1, 3.78                              # panel (b): left edge, the graph's centre line
VX0 = X0B + 0.22                                 # the VLM's left edge
YIN = 4.05                                       # the input arrow: the photo, with the question on it, into the VLM


# ------------------------------------------------------------------ panel (a)
def crop_photo(ex, dst):
    im = Image.open(ROOT / "data" / "raw" / "coco_val2017" / ex["file"]).convert("RGB")
    w, h = im.size
    im.crop((round(CROP[0] * w), round(CROP[1] * h), round(CROP[2] * w), round(CROP[3] * h))).save(dst, quality=95)
    return (CROP[2] - CROP[0]) * w / ((CROP[3] - CROP[1]) * h)


def topview(L, P, cam_y, phi, theta):
    """the item from above: camera axis, the man (shoulders, head, nose) and his facing, the dog's bearing, theta_rel."""
    C = (P[0], cam_y)
    dog = pt(P, 0.98, theta)
    L.append(f"\\draw[mute, line width=0.45pt, dash pattern=on 1.3pt off 1.3pt] {xy((C[0], C[1] + 0.14))} -- "
             f"{xy((C[0], P[1] + 0.58))};")
    L.append(f"\\filldraw[fill=ink, draw=ink, line width=0.4pt] {xy((C[0] - 0.16, C[1] - 0.07))} rectangle "
             f"{xy((C[0] + 0.16, C[1] + 0.06))};")
    L.append(f"\\filldraw[fill=ink, draw=ink, line width=0.4pt] {xy((C[0] - 0.07, C[1] + 0.06))} -- "
             f"{xy((C[0] - 0.045, C[1] + 0.12))} -- {xy((C[0] + 0.045, C[1] + 0.12))} -- {xy((C[0] + 0.07, C[1] + 0.06))} -- cycle;")
    L.append(f"\\node[note, anchor=east] at {xy((C[0] - 0.2, C[1]))} {{camera}};")
    # theta_rel: from the facing to the bearing, the short way round
    r = 0.5
    a0 = mang(phi)
    a1 = a0 + ((mang(theta) - a0 + 180) % 360 - 180)
    L.append(f"\\draw[ink, line width=0.6pt, ->] {xy(pt(P, r, phi))} arc[start angle={a0:.1f}, end angle={a1:.1f}, "
             f"radius={r}];")
    mid = 90.0 - (a0 + a1) / 2
    L.append(f"\\node[anchor=north east, inner sep=0pt] at {xy(pt(P, 0.56, mid))} {{$\\theta_{{\\mathrm{{rel}}}}$}};")
    # the bearing to the dog, and the dog from above
    L.append(f"\\draw[ink!75, line width=0.6pt, ->] {xy(pt(P, 0.27, theta))} -- {xy(pt(P, 0.98 - 0.12, theta))};")
    L.append(f"\\node[anchor=west] at {xy(pt(P, 0.6, theta - 16))} {{$\\theta$}};")
    L.append(f"\\filldraw[fill=shade, draw=ink, line width=0.5pt, rotate around={{{mang(phi):.1f}:{xy(dog)}}}] "
             f"{xy(dog)} ellipse[x radius=0.15, y radius=0.07];")
    L.append(f"\\filldraw[fill=shade, draw=ink, line width=0.5pt] {xy(pt(dog, 0.17, phi))} circle[radius=0.05];")
    L.append(f"\\node[note, anchor=west] at {xy((dog[0] + 0.2, dog[1] - 0.02))} {{dog}};")
    # the man: facing arrow, shoulders, nose, head
    L.append(f"\\draw[ink, line width=1.1pt, ->] {xy(pt(P, 0.26, phi))} -- {xy(pt(P, 0.98, phi))};")
    L.append(f"\\node at {xy(pt(P, 0.84, phi + 20))} {{$\\phi$}};")
    L.append(f"\\filldraw[fill=shade, draw=ink, line width=0.5pt, rotate around={{{mang(phi) + 90:.1f}:{xy(P)}}}] "
             f"{xy(P)} ellipse[x radius=0.27, y radius=0.11];")
    n1, n2, n3 = pt(P, 0.19, phi), pt(P, 0.105, phi + 42), pt(P, 0.105, phi - 42)
    L.append(f"\\filldraw[fill=ink, draw=ink, line width=0.3pt] {xy(n1)} -- {xy(n2)} -- {xy(n3)} -- cycle;")
    L.append(f"\\filldraw[fill=white, draw=ink, line width=0.55pt] {xy(P)} circle[radius=0.12];")
    L.append(f"\\node[note, anchor=south west] at {xy((P[0] + 0.1, P[1] + 0.2))} {{man}};")


def panel_a(L, ex, aspect):
    L.append(f"\\node[ttl] at (0,{TOP}) {{\\textbf{{(a)}} Visual perspective taking}};")
    # the input: the photo with thin reference / target boxes, and the question
    pw, y0 = PH_H * aspect, PH_TOP - PH_H
    L.append(f"\\node[anchor=north west, inner sep=0pt] at (0,{PH_TOP}) "
             f"{{\\includegraphics[width={pw:.3f}cm, height={PH_H:.3f}cm]{{{PHOTO}}}}};")

    def M(u, v):
        return (u - CROP[0]) / (CROP[2] - CROP[0]) * pw, PH_TOP - (v - CROP[1]) / (CROP[3] - CROP[1]) * PH_H
    halo = "\\draw[white, line width=1.6pt] {} rectangle {};"
    for b, dash in ((ex["rbox"], ""), (ex["tbox"], ", dash pattern=on 1.8pt off 1.1pt")):
        L.append(halo.format(xy(M(b[0], b[3])), xy(M(b[2], b[1]))))
        L.append(f"\\draw[ink, line width=0.65pt{dash}] {xy(M(b[0], b[3]))} rectangle {xy(M(b[2], b[1]))};")
    L.append(f"\\draw[ink, line width=0.4pt] (0,{y0:.3f}) rectangle ({pw:.3f},{PH_TOP});")
    # one input: the photo's arrow into the VLM carries the question (and its options)
    qx = pw + 0.16
    L.append(f"\\draw[flow] ({pw:.3f},{YIN}) -- ({VX0},{YIN});")
    opts = ", ".join(ex["options"])
    L.append(f"\\node[anchor=south west, align=left, text width={VX0 - qx - 0.35:.2f}cm, inner sep=0pt, "
             f"font=\\fontsize{{7.3}}{{8.6}}\\selectfont] at ({qx:.3f},{YIN + 0.12}) "
             f"{{\\textbf{{Q:}} {tex_escape(ex['question'])}\\\\[1.5pt]\\textcolor{{mute}}{{{opts}}}}};")
    # what the boxes mark (a visualisation: no student receives them)
    for i, (dash, name) in enumerate((("", "reference (the man)"), (", dash pattern=on 1.8pt off 1.1pt", "target (the dog)"))):
        yy = y0 + 0.42 - 0.3 * i
        L.append(f"\\draw[ink, line width=0.65pt{dash}, line cap=butt] ({qx:.3f},{yy:.3f}) -- ({qx + 0.36:.3f},{yy:.3f});")
        L.append(f"\\node[note, anchor=west, inner sep=0pt] at ({qx + 0.44:.3f},{yy:.3f}) {{{name}}};")
    # the geometry from above (the item's tool estimates), and the task in symbols
    L.append(f"\\node[note, anchor=north west, inner sep=0pt] at (0,{y0 - 0.16:.3f}) {{top view}};")
    P = (1.2, 1.78)
    topview(L, P, 0.22, ex["phi"], ex["theta"])
    L.append(f"\\node[anchor=west, align=left] at (2.08,1.3) {{"
             f"$\\theta_{{\\mathrm{{rel}}}} = \\theta - \\phi \\ (\\mathrm{{mod}}\\ 360^\\circ)$\\\\[4pt]"
             f"$a_{{\\mathrm{{geom}}}} = \\arg\\min_{{a}}\\, d(\\theta_{{\\mathrm{{rel}}}}, \\theta_{{a}})$\\\\[3pt]"
             f"$\\phantom{{a_{{\\mathrm{{geom}}}}}} = $ \\textit{{{ex['gold']}}}}};")
    L.append(r"\node[note, anchor=north west, align=left, inner sep=0pt, font=\fontsize{6.5}{7.6}\selectfont] "
             r"at (2.08,0.5) {$\theta_a$: direction of option $a$\\$d$: angular distance};")


# ------------------------------------------------------------------ panel (b)
def panel_b(L, ex, pb, pf, pr, BIN):
    x0, yc = X0B, YC
    L.append(f"\\node[ttl] at ({x0},{TOP}) {{\\textbf{{(b)}} One geometric map, three uses}};")
    # the VLM: frozen backbone, trainable LoRA adapter
    vx0, vx1, vy0, vy1 = VX0, x0 + 1.92, yc - 1.0, yc + 1.0
    L.append(f"\\filldraw[fill=white, draw=ink, line width=0.55pt] {xy((vx0, vy0))} rectangle {xy((vx1, vy1))};")
    L.append(f"\\filldraw[fill=train, draw=ink, line width=0.55pt] {xy((vx0, vy0))} rectangle {xy((vx1, vy0 + 0.42))};")
    L.append(f"\\node[font=\\fontsize{{7.5}}{{9}}\\selectfont] at {xy(((vx0 + vx1) / 2, vy0 + 0.21))} {{LoRA adapter}};")
    L.append(f"\\node[align=center] at {xy(((vx0 + vx1) / 2, yc + 0.2))} {{\\textbf{{Qwen3-VL}}\\\\[1pt]"
             f"\\textcolor{{mute}}{{\\fontsize{{7}}{{8}}\\selectfont frozen $W$}}}};")
    # the shared state h
    hx = vx1 + 0.28
    for i in range(5):
        yy = yc - 0.3 + i * 0.12
        L.append(f"\\filldraw[fill=shade, draw=ink, line width=0.4pt] {xy((hx - 0.06, yy))} rectangle {xy((hx + 0.06, yy + 0.12))};")
    L.append(f"\\draw[ink, line width=0.6pt] {xy((vx1, yc))} -- {xy((hx - 0.06, yc))};")
    L.append(f"\\node[anchor=south] at {xy((hx, yc + 0.32))} {{$h$}};")
    # trainable heads
    yB, yF = yc + 0.95, yc - 0.95
    sx, hx0, hx1 = hx + 0.26, hx + 0.46, hx + 1.42
    L.append(f"\\draw[ink, line width=0.6pt] {xy((hx + 0.06, yc))} -- {xy((sx, yc))};")
    for y, lab in ((yB, "bearing"), (yF, "facing")):
        L.append(f"\\draw[flow] {xy((sx, yc))} |- {xy((hx0, y))};")
        L.append(f"\\filldraw[fill=train, draw=ink, line width=0.55pt] {xy((hx0, y - 0.34))} rectangle {xy((hx1, y + 0.34))};")
        L.append(f"\\node[align=center] at {xy(((hx0 + hx1) / 2, y))} {{{lab}\\\\[-1pt]head}};")
    R, cx = 0.42, hx1 + 1.1
    cB, cF = (cx, yB), (cx, yF)
    L.append(f"\\draw[flow] {xy((hx1, yB))} -- {xy((cB[0] - R - 0.05, yB))};")
    # the facing path passes a switch: the head's p_phi, or the expert's at test time
    sL, sO, sD = (hx1 + 0.22, yF), (hx1 + 0.5, yF), (hx1 + 0.22, yF - 0.24)
    L.append(f"\\draw[ink, line width=0.6pt] {xy((hx1, yF))} -- {xy(sL)};")
    L.append(f"\\draw[ink, line width=0.7pt] {xy(sO)} -- {xy(sL)};")
    L.append(f"\\draw[int, line width=0.7pt, dash pattern=on 1.2pt off 0.9pt] {xy(sO)} -- {xy(sD)};")
    for q, col in ((sL, "ink"), (sO, "ink"), (sD, "int")):
        L.append(f"\\filldraw[fill=white, draw={col}, line width=0.5pt] {xy(q)} circle[radius=0.035];")
    L.append(f"\\draw[flow] {xy((sO[0] + 0.04, yF))} -- {xy((cF[0] - R - 0.05, yF))};")
    L += rose(cB, R, pb, BIN)
    L += rose(cF, R, pf, BIN)
    L.append(f"\\node[anchor=south] at {xy((cx, yB + R + 0.1))} {{$p_\\theta$}};")
    # the bearing head is also trained directly on the bearing label theta*
    lt = (cx + 0.9, yB)
    L.append(f"\\node at {xy(lt)} {{$\\mathcal{{L}}_\\theta$}};")
    L.append(f"\\draw[ink!60, line width=0.5pt, ->] {xy((cx + R + 0.05, yB))} -- {xy((lt[0] - 0.2, yB))};")
    L.append(f"\\node[text=mute] at {xy((lt[0] + 0.62, yB))} {{$\\theta^{{*}}$}};")
    L.append(f"\\draw[ink!60, line width=0.5pt, ->] {xy((lt[0] + 0.48, yB))} -- {xy((lt[0] + 0.2, yB))};")
    L.append(f"\\node[anchor=north west] at {xy(pt(cF, R - 0.02, 140))} {{$p_\\phi$}};")
    # the fixed operator and the answer frame
    O = (cx + 1.2, yc)
    L.append(f"\\node[circle, draw=ink, double=white, double distance=0.7pt, line width=0.45pt, fill=white, "
             f"minimum size=5.8mm, inner sep=0pt, font=\\fontsize{{9.5}}{{9.5}}\\selectfont] at {xy(O)} {{$\\circledast$}};")
    L.append(f"\\node[note, anchor=south west] at {xy((O[0] + 0.14, O[1] + 0.22))} {{fixed}};")
    for c in (cB, cF):
        L.append(f"\\draw[flow] {xy(toward(c, O, R + 0.06))} -- {xy(toward(O, c, 0.33))};")
    Rp, cR = 0.5, (O[0] + 1.3, yc)
    L.append(f"\\draw[flow] {xy((O[0] + 0.33, yc + 0.06))} -- {xy((cR[0] - Rp - 0.05, yc + 0.06))};")
    L += rose(cR, Rp, pr, BIN)
    L.append(f"\\node[anchor=south] at {xy((cR[0], yc + Rp + 0.1))} {{$p_{{\\mathrm{{rel}}}}$}};")
    L.append(f"\\draw[flow] {xy((cR[0] + Rp + 0.05, yc))} -- {xy((cR[0] + Rp + 0.38, yc))};")
    L.append(f"\\node[anchor=west] at {xy((cR[0] + Rp + 0.4, yc))} {{\\textit{{{ex['gold']}}}}};")
    # training labels, the answer loss and its gradient (learn through)
    gx0, gx1, gy0, gy1 = cR[0] - 0.1, W - 0.04, 0.92, 1.62
    L.append(f"\\draw[ink, line width=0.55pt] {xy((gx0, gy0))} rectangle {xy((gx1, gy1))};")
    L.append(f"\\node[align=center] at {xy(((gx0 + gx1) / 2, (gy0 + gy1) / 2))} "
             f"{{\\textcolor{{mute}}{{\\fontsize{{7}}{{8}}\\selectfont training labels}}\\\\[-1pt]$a^{{*}}$, $\\theta^{{*}}$}};")
    Lr = (cR[0], 2.28)
    L.append(f"\\node (lrel) at {xy(Lr)} {{$\\mathcal{{L}}_{{\\mathrm{{rel}}}}$}};")
    L.append(f"\\draw[ink!60, line width=0.5pt, ->] {xy((cR[0] - 0.06, yc - Rp - 0.04))} -- {xy((cR[0] - 0.06, Lr[1] + 0.2))};")
    L.append(f"\\draw[ink!60, line width=0.5pt, ->] {xy((cR[0] + 0.3, gy1))} -- {xy((Lr[0] + 0.24, Lr[1] - 0.12))};")
    L.append(f"\\node[text=mute, anchor=west] at {xy((cR[0] + 0.33, (gy1 + Lr[1] - 0.12) / 2))} {{$a^{{*}}$}};")
    L.append(f"\\draw[gradP] {xy((cR[0] + 0.1, Lr[1] + 0.2))} -- {xy((cR[0] + 0.1, yc - Rp - 0.04))};")
    L.append(f"\\draw[gradP] {xy((cR[0] - Rp - 0.07, yc - 0.1))} -- {xy((O[0] + 0.33, yc - 0.1))};")
    for c, sg in ((cB, -1), (cF, 1)):
        a, b = toward(O, c, 0.33), toward(c, O, R + 0.06)
        nx, ny = -(b[1] - a[1]), (b[0] - a[0])
        d = math.hypot(nx, ny)
        nx, ny = sg * 0.12 * nx / d, sg * 0.12 * ny / d
        L.append(f"\\draw[gradP] {xy((a[0] + nx, a[1] + ny))} -- {xy((b[0] + nx, b[1] + ny))};")
    # supervise with: a facing label derived from the training labels (a label, not an inverse of the composition)
    yi = (gy0 + gy1) / 2
    ix0, ix1 = O[0] - 1.06, O[0] + 1.06
    L.append(f"\\draw[sup, line width=0.6pt] {xy((ix0, gy0))} rectangle {xy((ix1, gy1))};")
    L.append(f"\\node[align=center, text=sup] at {xy(((ix0 + ix1) / 2, yi))} {{inverse-derived\\\\[-1pt]facing label}};")
    L.append(f"\\draw[supP] {xy((gx0, yi))} -- {xy((ix1, yi))};")
    L.append(f"\\draw[supP] {xy((ix0, yi))} -| {xy((cx, yF - R - 0.06))};")
    L.append(f"\\node[text=sup, anchor=north] at {xy(((ix0 + ix1) / 2, gy0 - 0.02))} "
             f"{{$\\hat{{\\phi}} = \\theta^{{*}} - \\theta_{{a^{{*}}}}\\ (\\mathrm{{mod}}\\ 360^\\circ)$}};")
    L.append(f"\\node[text=sup, anchor=west] at {xy((cx + 0.03, yF - R - 0.42))} {{$\\mathcal{{L}}_\\phi$}};")
    # intervene with: an expert's facing at test time
    ex0, ex1 = sD[0] - 0.95, sD[0] + 0.55
    L.append(f"\\draw[int, line width=0.6pt] {xy((ex0, gy0))} rectangle {xy((ex1, gy1))};")
    L.append(f"\\node[align=center] at {xy(((ex0 + ex1) / 2, (gy0 + gy1) / 2))} "
             f"{{expert's $p_\\phi$\\\\[-1pt]\\textcolor{{mute}}{{\\fontsize{{7}}{{8}}\\selectfont test time}}}};")
    L.append(f"\\draw[intP] {xy((sD[0], gy1))} -- {xy((sD[0], sD[1] - 0.05))};")
    L.append(f"\\node[text=int, anchor=east, font=\\fontsize{{7}}{{8}}\\selectfont] at {xy((sD[0] - 0.06, (gy1 + sD[1]) / 2))} "
             f"{{replace where uncertain}};")
    # legends: what is trained (top right) and the three uses (bottom)
    x = 10.75
    for fill, name in (("train", "trainable"), ("white", "fixed")):
        L.append(f"\\filldraw[fill={fill}, draw=ink, line width=0.45pt] {xy((x, TOP - 0.24))} rectangle "
                 f"{xy((x + 0.26, TOP - 0.06))};")
        L.append(f"\\node[note, anchor=west, inner sep=0pt] at {xy((x + 0.33, TOP - 0.15))} {{{name}}};")
        x += 0.55 + 0.11 * len(name)
    x, ly = x0, 0.28
    for style, name in (("gradP", "learn through"), ("supP", "supervise with"), ("intP", "intervene with")):
        L.append(f"\\draw[{style}, -] {xy((x, ly))} -- {xy((x + 0.42, ly))};")
        L.append(f"\\node[note, anchor=west, inner sep=0pt] at {xy((x + 0.5, ly))} {{{name}}};")
        x += 0.95 + 0.11 * len(name)


def figure(ex, aspect):
    S64 = ex["S64"]
    K, BIN, D8 = S64.K, S64.BIN, S64.D8
    phi, theta, gold, options = ex["phi"], ex["theta"], ex["gold"], ex["options"]
    pf = [(1 - W_FLIP) * a + W_FLIP * b for a, b in zip(vonmises(phi, KAPPA_F, K, BIN),
                                                        vonmises(phi + 180, KAPPA_F, K, BIN))]
    pb = vonmises(theta, KAPPA_B, K, BIN)
    pr = S64.compose_py(pf, pb)
    probs = dict(zip(options, S64.readout(pr, options)))
    # the example must agree with the task's definitions
    assert max(options, key=probs.get) == gold, f"GATE FAILED: the illustrative readout {probs} is not the gold"
    assert min(options, key=lambda o: adist(D8[o], theta - phi)) == gold, "GATE FAILED: the geometry is not the gold"
    assert adist((theta - D8[gold]) % 360, phi) < BIN, "GATE FAILED: the inverse-derived label is far from phi"
    assert {D8[o] % 90 for o in options} == {D8[gold] % 90} and len(set(options)) == 4, "options are not a cross"
    L = [PREAMBLE, f"\\useasboundingbox (0,0) rectangle ({W},{H});"]
    panel_a(L, ex, aspect)
    panel_b(L, ex, pb, pf, pr, BIN)
    L += [r"\end{tikzpicture}", r"\end{document}"]
    return "\n".join(L) + "\n", probs


def main():
    ex = load_example()
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        aspect = crop_photo(ex, Path(tmp) / PHOTO)
        tex, probs = figure(ex, aspect)
        (OUT / "fig_overview.tex").write_text(f"% {PHOTO}: COCO val2017 {ex['file']} cropped to {CROP} by "
                                              f"scripts/90_fig_overview.py at build time (not kept)\n" + tex)
        (Path(tmp) / "fig.tex").write_text(tex)
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig.tex"], cwd=tmp,
                           capture_output=True, text=True)
        assert r.returncode == 0, "GATE FAILED: pdflatex\n" + r.stdout[-3000:]
        shutil.copy(Path(tmp) / "fig.pdf", OUT / "fig_overview.pdf")
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(OUT / "fig_overview.pdf"),
                        str(OUT / "fig_overview")], check=True)
    print(f"{ITEM}: {ex['question']} {ex['options']} gold {ex['gold']}; phi {ex['phi']:.1f}, theta {ex['theta']:.1f}, "
          f"theta_rel {(ex['theta'] - ex['phi']) % 360:.1f}; photo {ex['file']} ({ex['flickr']})")
    print("illustrative readout:", {o: round(p, 3) for o, p in probs.items()})
    print("saved", sorted(p.name for p in OUT.glob("fig_overview.*")))


if __name__ == "__main__":
    main()

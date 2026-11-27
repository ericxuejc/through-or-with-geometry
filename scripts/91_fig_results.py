"""
Figure 3 and appendix Figure 5: facing recovery (exact vs learned map) and budgeted expert intervention.

Usage:  python3 scripts/91_fig_results.py   -> figures/fig_results.pdf (and .png when pdftoppm is installed)
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402

RES = ROOT / "results" / "validation"
FIG = ROOT / "figures"
INK, MUTE = "#262626", "#666666"
BLUE, GREEN, GREY = "#2F62A3", "#2E8C66", "#999999"   # the palette of Figure 1 (checked for colour-vision deficiencies)
NUM = r"[+\-−]?\d+\.\d"


def lines(fname):
    return (RES / fname).read_text().replace("−", "-").splitlines()


def row(fname, *first):
    """the cells of the table row whose leading cells are `first`."""
    for ln in lines(fname):
        cells = [c.strip() for c in ln.split("|")][1:-1]
        if len(cells) >= len(first) and tuple(cells[:len(first)]) == first:
            return cells
    raise AssertionError(f"GATE FAILED: no row {first} in {fname}")


def test(fname, start, pattern=None):
    """(estimate, lo, hi) from the line that starts with `start` (optionally the part matching `pattern`)."""
    for ln in lines(fname):
        if ln.startswith(start):
            part = re.search(pattern, ln).group(0) if pattern else ln
            m = re.search(rf"({NUM}) (?:points )?\(95% CI ({NUM}) to ({NUM})", part)
            assert m, f"GATE FAILED: no estimate and CI in: {ln}"
            return tuple(float(x) for x in m.groups())
    raise AssertionError(f"GATE FAILED: no line '{start}' in {fname}")


def num(cell):
    return float(re.match(NUM, cell).group(0))


def data():
    d = {}
    # (a) step 70
    d["Dd"] = num(row("aux_readout.md", "direct (step 68)")[2])
    d["A1"] = num(row("aux_readout.md", "aux (this step)")[2])
    d["B"] = num(row("aux_readout.md", "aux (this step)")[3])
    d["D"] = num(row("aux_readout.md", "ptf (step 68)")[3])
    d["Q4"], d["Q2"], d["Q3"] = (test("aux_readout.md", q) for q in ("Q4 ", "Q2 ", "Q3 "))
    steps = [d["A1"] - d["Dd"], d["B"] - d["A1"], d["D"] - d["B"]]
    for s, q in zip(steps, ("Q4", "Q2", "Q3")):
        assert abs(s - d[q][0]) < 0.06, f"GATE FAILED: {q} {d[q][0]} vs table difference {s:.2f}"
    # (b) steps 81-82, B2
    for m in ("4B", "2B"):
        for arm in ("ptf", "mlp"):
            d[f"face_{m}_{arm}"] = num(row("second_backbone.md", m, arm, "0%")[8])
        d[f"B2_{m}"] = test("second_backbone.md", "B2 ", rf"{m} {NUM} points \(95% CI {NUM} to {NUM}")
        assert abs(d[f"face_{m}_ptf"] - d[f"face_{m}_mlp"] - d[f"B2_{m}"][0]) < 0.06, f"GATE FAILED: B2 {m}"
    d["face_r30_ptf"] = num(row("human_facing.md", "ptf 0% (step 72)")[1])
    d["face_r30_mlp"] = num(row("human_facing.md", "mlp 0% (step 72)")[1])
    bstar = [ln for ln in lines("second_backbone.md") if ln.startswith("B* = ")][0]
    d["Bstar"] = float(re.search(r"(\d+\.\d)%", bstar).group(1))
    # (c) steps 81-82, S2 and S3 for psd-ptf
    for name, key in (("ptf 0% (r32)", "ptf0"), ("psd-ptf", "psd")):
        c = row("pseudo_facing.md", name)
        d[f"qa_{key}"], d[f"face_{key}"] = num(c[3]), num(c[6])
    d["S3"] = test("pseudo_facing.md", "S3 QA (readout, 669), psd-ptf - ptf 0%")
    d["S2"] = test("pseudo_facing.md", "S2 ")
    assert abs(d["face_psd"] - d["face_ptf0"] - d["S2"][0]) < 0.15, "GATE FAILED: S2"   # rounding of seed means
    assert abs(d["qa_psd"] - d["qa_ptf0"] - d["S3"][0]) < 0.15, "GATE FAILED: S3"
    # (d) step 88
    budgets = [0, 10, 20, 25, 30, 50, 75, 100]
    for model in ("ptf 0%", "psd-aux"):
        for pol in ("U", "R"):
            d[f"curve_{model}_{pol}"] = [num(x) for x in row("intervention_psd.md", model, pol)[2:2 + len(budgets)]]
    d["budgets"] = budgets
    d["P1"], d["P3"] = test("intervention_psd.md", "P1 "), test("intervention_psd.md", "P3 ")
    i25 = budgets.index(25)
    adv = [d[f"curve_{m}_U"][i25] - d[f"curve_{m}_R"][i25] for m in ("psd-aux", "ptf 0%")]
    assert abs(adv[0] - adv[1] - d["P1"][0]) < 0.25, "GATE FAILED: P1"
    assert abs(d["curve_psd-aux_U"][i25] - d["curve_ptf 0%_U"][i25] - d["P3"][0]) < 0.15, "GATE FAILED: P3"
    return d


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=9, pad=4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
        ax.spines[side].set_color(INK)
    ax.tick_params(length=2.5, width=0.6, labelsize=7.5, colors=INK, pad=2)


def grid(ax, axis):
    ax.grid(axis=axis, color="#ECECEC", linewidth=0.5)
    ax.set_axisbelow(True)


def panel_exact(ax, d):
    """dumbbells: the learned and the exact composition, no facing labels."""
    rows = [("4B", d["face_4B_mlp"], d["face_4B_ptf"]), ("2B", d["face_2B_mlp"], d["face_2B_ptf"])]
    grid(ax, "x")
    ax.axvline(d["Bstar"], color=MUTE, linewidth=0.7, linestyle=(0, (2.5, 1.8)), zorder=1)
    ax.text(d["Bstar"] + 1.5, 2.62, f"bearing-only\nprior ({d['Bstar']:.1f}\\%)", fontsize=7, color=MUTE,
            va="top", linespacing=0.95)
    for i, (name, lv, ev) in enumerate(rows):
        y = 1 - i
        ax.plot([lv, ev], [y, y], color="#B9B9B9", linewidth=1.1, zorder=2)
        for v, c in ((lv, GREY), (ev, BLUE)):
            ax.plot(v, y, "o", ms=4.2, color=c, mec="white", mew=0.6, zorder=3)
        ax.text(lv - 2.5, y, f"{lv:.1f}", ha="right", va="center", fontsize=7.4)
        ax.text(ev + 2.5, y, f"{ev:.1f}", ha="left", va="center", fontsize=7.4)
    ax.set_yticks([1, 0])
    ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    ax.set_ylim(-0.5, 2.65)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("facing within 45\\textdegree{} of the human label (\\%)", fontsize=8.5)
    ax.plot([], [], "o", ms=4.2, color=GREY, label="MLP (learned)")
    ax.plot([], [], "o", ms=4.2, color=BLUE, label="PTF (exact)")
    leg = ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.04), frameon=False, fontsize=7.2, handletextpad=0.2,
                    borderaxespad=0.1, labelspacing=0.2, title="0\\% explicit facing labels", title_fontsize=7.2)
    leg._legend_box.align = "left"
    leg.get_title().set_color(MUTE)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def panel_intervention(ax, d):
    b = d["budgets"]
    grid(ax, "y")
    ax.axvline(25, color="#BDBDBD", linewidth=0.6, linestyle=(0, (1, 1.5)), zorder=1)
    for model, col, mk in (("ptf 0%", BLUE, "o"), ("psd-aux", GREEN, "s")):
        ax.plot(b, d[f"curve_{model}_U"], color=col, linewidth=1.0, marker=mk, ms=2.6, zorder=3)
        ax.plot(b, d[f"curve_{model}_R"], color=col, linewidth=0.8, linestyle=(0, (3, 1.8)), marker=mk, ms=2.4,
                mfc="white", mew=0.6, zorder=2)
    # P3: the pre-specified gap between the two models at the 25% budget, policy U
    i25 = b.index(25)
    lo, hi = d["curve_ptf 0%_U"][i25], d["curve_psd-aux_U"][i25]
    xb = 25 - 3.5
    ax.plot([xb + 1.2, xb, xb, xb + 1.2], [lo, lo, hi, hi], color=INK, linewidth=0.6, zorder=4)
    ax.text(xb + 0.6, hi + 0.5, f"{d['P3'][0]:+.1f}", ha="right", va="bottom", fontsize=7.4)
    handles = [plt.Line2D([], [], color=BLUE, linewidth=1.0, marker="o", ms=2.6),
               plt.Line2D([], [], color=GREEN, linewidth=1.0, marker="s", ms=2.6),
               plt.Line2D([], [], color=INK, linewidth=1.0),
               plt.Line2D([], [], color=INK, linewidth=0.8, linestyle=(0, (3, 1.8)))]
    ax.legend(handles, ["PTF 0\\%", "PSD-Aux", "uncertainty first", "random"], loc="lower right", ncol=2,
              frameon=False, fontsize=7.2, handlelength=1.7, columnspacing=0.9, borderaxespad=0.1, labelspacing=0.2)
    ax.set_xlim(-3, 103)
    ax.set_ylim(56, 76)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Expert intervention budget (\\%)", fontsize=8.5)
    ax.set_ylabel("answer accuracy (\\%)", fontsize=8.5)


def main():
    d = data()
    plt.rcParams.update({
        "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif", "font.size": 7.5,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "pgf.preamble": "\n".join([r"\usepackage[T1]{fontenc}", r"\usepackage{mathptmx}"]),
    })
    fig = plt.figure(figsize=(5.5, 2.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.12], wspace=0.3, left=0.055, right=0.985, bottom=0.215, top=0.885)
    for k, (f_, t) in enumerate(((panel_exact, r"\textbf{(a)} Exact vs.\ learned composition"),
                                 (panel_intervention, r"\textbf{(b)} Budgeted expert intervention"))):
        ax = fig.add_subplot(gs[0, k])
        style(ax, t)
        f_(ax, d)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_results.pdf")
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(FIG / "fig_results.pdf"),
                        str(FIG / "fig_results")], check=True)
    # the main text's compact Figure 3: the intervention panel alone (panel (a) moves to the appendix with the full figure)
    fig2 = plt.figure(figsize=(2.75, 1.8))
    ax = fig2.add_axes([0.16, 0.22, 0.81, 0.75])
    ax.spines[["top", "right"]].set_visible(False)
    panel_intervention(ax, d)
    fig2.savefig(FIG / "fig_intervention.pdf")
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(FIG / "fig_intervention.pdf"),
                        str(FIG / "fig_intervention")], check=True)
    print({k: v for k, v in d.items() if not k.startswith("curve")})
    print("saved", sorted(p.name for p in FIG.glob("fig_results.*")))


if __name__ == "__main__":
    main()

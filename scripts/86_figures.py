"""
Appendix Figure 6 (seed collapse of the facing head) and the figure data file read by the table script.

Usage:  python3 scripts/86_figures.py            (needs matplotlib)  -> figures/
"""

import importlib.util
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.eval_utils import ROOT  # noqa: E402
from gcb.paths import module_path  # noqa: E402

FIG = ROOT / "figures"
ARMS = ("ptf", "pfx", "ent")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEEDS = (0, 1)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S81 = _load("s81_86", "81_derived_facing.py")
S75, S74, S72, S68, S64 = S81.S75, S81.S74, S81.S72, S81.S68, S81.S64
S80_OUT = ROOT / "runs" / "orient80"


def run_path(arm, frac, seed):
    base = S80_OUT if arm == "ent" else S75.OUT
    return base / f"f{frac}" / f"train_{arm}" / f"s{seed}_{arm}.json"


def style(plt):
    # the paper's typeface: STIX (a Times design shipped with matplotlib, TrueType, so it embeds as Type 42), as the
    # CVPR / NeurIPS kits ask figure fonts to match the body text (Times)
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
                         "axes.titlesize": 9, "axes.labelsize": 8.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "ps.fonttype": 42})


def clean(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")


def pct(d):
    return 100 * sum(d.values()) / max(1, len(d))


def collect():
    PR = S75.load_probes()
    vs, P = S74.context()
    persons = [i for i in PR["persons"] if i in P]
    D = sorted(i for i, r in vs.items() if r["kind"] == "direction")
    _, HUM = S81.human_labels(None, P)
    R = {}
    for arm in ARMS:
        for frac in (0, 100):
            for s in (0, 1, 2):
                R[(f"{arm} {frac}%", s)] = S75._run(run_path(arm, frac, s))
    for cond, (sub, arm) in S81.CONDS.items():
        for s in SEEDS:
            R[(cond, s)] = S75._run(S81.OUT / sub / f"train_{arm}" / f"s{s}_{arm}.json")
    for arm in ("aux", "mlp"):
        for s in SEEDS:
            R[(f"{arm} 0% (r30)", s)] = S75._run(S72.OUT / "f0" / f"train_{arm}" / f"s{s}_{arm}.json")
    X = S81.Runs(R, persons, D)
    data = {"n_human": len(HUM), "n_qa": len(D), "readout": {}, "human": {}, "collapse": {}}
    # ---- readout positions
    for arm in ARMS:
        for frac in (0, 100):
            n = f"{arm} {frac}%"
            if not X.have(n):
                continue
            data["readout"][n] = {
                "facing_human": round(pct(X.facing(n, HUM)), 1), "qa": round(pct(X.qa(n)), 1),
                "facing_human_seeds": {s: round(pct(X.facing(n, HUM, (s,))), 1) for s in (0, 1, 2) if R.get((n, s))},
                "qa_seeds": {s: round(pct(X.qa(n, seeds=(s,))), 1) for s in (0, 1, 2) if R.get((n, s))}}
    # ---- agreement with human labels, every source
    H = data["human"]
    H["JointBDOE (test-time tool; teacher)"] = round(100 * sum(S64.adist(P[i]["jb"], HUM[i]) <= 45 for i in HUM) / len(HUM), 1)
    txt = (ROOT / "results" / "validation" / "human_facing.md").read_text()
    for label, pat in (("keypoint facing rule (tool)", r"\| keypoint facing \(step 54 rule; the compiler\) \| ([0-9.]+) \|"),
                       ("ViewSpatial's own orientation label", r"\| ViewSpatial camera-orientation label[^|]*\| ([0-9.]+) \|")):
        m = re.search(pat, txt)
        if m:
            H[label] = float(m.group(1))
    for arm in ARMS:
        for frac in (100, 0):
            n = f"{arm} {frac}%"
            if X.have(n):
                H[f"{arm}, {frac}% facing labels"] = round(pct(X.facing(n, HUM)), 1)
    for cond in ("psd-aux", "psd-ptf"):
        if X.have(cond):
            H[f"{cond}, implied facing labels"] = round(pct(X.facing(cond, HUM)), 1)
    for arm in ("aux", "mlp"):
        n = f"{arm} 0% (r30)"
        if X.have(n):
            H[f"{arm}, 0% facing labels"] = round(pct(X.facing(n, HUM)), 1)
    bname, bag = S81.body_blind_star(P, HUM)
    H["best body-blind prior (B*)"] = round(pct(bag), 1)
    H["always 'facing the camera'"] = round(100 * sum(S64.adist(180, a) <= 45 for a in HUM.values()) / len(HUM), 1)
    data["bstar_name"] = bname
    # ---- collapse audit
    dirs = list(range(0, 360, 45))
    data["collapse"]["n_per_direction"] = {d: sum(v == d for v in HUM.values()) for d in dirs}
    for arm in ARMS:
        for s in (0, 1, 2):
            Rr = R.get((f"{arm} 0%", s))
            if not Rr:
                continue
            rec = {}
            for d in dirs:
                ids = [i for i in HUM if HUM[i] == d and "face_p" in Rr["items"].get(f"dx_{i}", {})]
                hit = [S64.adist(S64.angle_of(Rr["items"][f"dx_{i}"]["face_p"]), d) <= 45 for i in ids]
                rec[d] = round(100 * sum(hit) / max(1, len(hit)), 1)
            data["collapse"][f"{arm} seed {s}"] = rec
    data["collapse"]["prior"] = {d: 100.0 * (S64.adist(180, d) <= 45) for d in dirs}
    return data


def collect_3dsr():
    """step 83's runs on the person-reference questions: seeds pooled per question (as step 83's report does) and per
    seed. Letters are rotation-averaged, in the phrasing that scores higher pooled (step 83's rule)."""
    S83 = _load("s83_86", "83_3dsr_transfer.py")
    its, _, _ = S83.items3d()
    persons = [it["id"] for it in its if it["kind"] == "person"]

    def load(name):
        p = S83.OUT / name
        if not p.exists():
            return None
        d = json.load(open(p))
        return None if d.get("smoke") else {(r["id"], r["ph"]): r for r in d["items"]}

    def acc(runs, ph, field):
        o = []
        for i in persons:
            v = []
            for Rr in runs:
                r = Rr.get((i, ph)) if Rr else None
                if r is None:
                    continue
                if field == "rot":
                    if "rot_correct" in r:
                        v.append(sum(r["rot_correct"]) / len(r["rot_correct"]))
                elif field in r:
                    v.append(float(r[field] == r["answer"]))
            if v:
                o.append(sum(v) / len(v))
        return round(100 * sum(o) / len(o), 1) if o else None

    out = {"n_persons": len(persons)}
    for model in ("4B", "2B"):
        m = model.lower()
        base = load(f"base{m}.json")
        ptf = [load(f"{m}_ptf_f0_s{s}.json") for s in S83.SEEDS]
        aux = [load(f"{m}_aux_f0_s{s}.json") for s in S83.SEEDS]
        if base is None or not all(ptf) or not all(aux):
            continue
        bph = max(("orig", "ours"), key=lambda ph: acc([base], ph, "rot"))
        aph = max(("orig", "ours"), key=lambda ph: acc(aux, ph, "rot"))
        out[model] = {
            "untrained, letters": {"pooled": acc([base], bph, "rot"), "phrasing": bph},
            "aux 0%, letters": {"pooled": acc(aux, aph, "rot"), "phrasing": aph,
                                "seeds": {s: acc([R], aph, "rot") for s, R in zip(S83.SEEDS, aux)}},
            "ptf 0%, constant facing": {"pooled": acc(ptf, "ours", "const"),
                                        "seeds": {s: acc([R], "ours", "const") for s, R in zip(S83.SEEDS, ptf)}},
            "ptf 0%, factor readout": {"pooled": acc(ptf, "ours", "readout"),
                                       "seeds": {s: acc([R], "ours", "readout") for s, R in zip(S83.SEEDS, ptf)}}}
    return out


def check_3dsr(T):
    """the plotted pooled values against step 83's report table; returns the mismatches."""
    rows = {}
    for ln in (ROOT / "results" / "validation" / "transfer_3dsr.md").read_text().splitlines():
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 9 and c[0] in ("base4b", "base2b", "4b_ptf_f0", "2b_ptf_f0", "4b_aux_f0", "2b_aux_f0"):
            rows[c[0]] = c
    bad = []
    for model in ("4B", "2B"):
        if model not in T:
            continue
        m = model.lower()
        want = {"untrained, letters": rows[f"base{m}"][7], "aux 0%, letters": rows[f"{m}_aux_f0"][7],
                "ptf 0%, constant facing": rows[f"{m}_ptf_f0"][4], "ptf 0%, factor readout": rows[f"{m}_ptf_f0"][2]}
        for k, w in want.items():
            if abs(T[model][k]["pooled"] - float(w.split()[0])) > 0.051:
                bad.append(f"{model} {k}: plotted {T[model][k]['pooled']} vs report {w}")
    return bad


READOUT_NAME = {"ptf": "question state", "pfx": "clause state", "ent": "entity state"}   # the paper's names


def fig_collapse(plt, data):
    """x: the human label's facing direction as an arrow seen from above with the camera at the bottom
    (0 = facing away from the camera = up, 90 = facing the image's right, 180 = facing the camera = down);
    the number under each arrow is how many of the 300 persons have that label."""
    from matplotlib.lines import Line2D
    C = data["collapse"]
    dirs = list(range(0, 360, 45))
    arrow = {0: "↑", 45: "↗", 90: "→", 135: "↘", 180: "↓", 225: "↙", 270: "←", 315: "↖"}
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.15), sharey=True)
    seeds_seen = set()
    for ax, arm, letter in zip(axes, ARMS, "abc"):
        clean(ax)
        ax.bar(range(8), [C["prior"][d] for d in dirs], width=0.78, color="#e3e3e3", edgecolor="white", linewidth=0.8)
        for s, mk in ((0, "o"), (1, "s"), (2, "D")):
            rec = C.get(f"{arm} seed {s}")
            if not rec:
                continue
            seeds_seen.add(s)
            ax.plot(range(8), [rec[d] for d in dirs], marker=mk, ms=3.6, lw=1.0, color=INK2,      # one ink: seeds by
                    mfc=INK2 if s == 0 else "white", mec=INK2, mew=0.9, zorder=3, clip_on=False)  # marker, not colour
        ax.set_xticks(range(8))
        ax.set_xticklabels([f"{arrow[d]}\n{C['n_per_direction'][d]}" for d in dirs], fontsize=6.8, linespacing=1.15)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_xlim(-0.6, 7.6)
        ax.set_ylim(0, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.spines["left"].set_bounds(0, 100)
        ax.set_title(f"({letter}) {READOUT_NAME[arm]}")
    axes[0].set_ylabel("facing within 45° (%)", labelpad=2)
    fig.tight_layout(w_pad=0.6)
    fig.text(0.5, 0.0, "human-labelled facing direction (top view, camera below); number of persons", ha="center",
             va="top", fontsize=7, color=INK2)
    shape = {0: ("o", INK2), 1: ("s", "white"), 2: ("D", "white")}
    handles = [Line2D([], [], color=INK2, lw=1.0, marker=shape[s][0], ms=3.6, mfc=shape[s][1], mec=INK2, mew=0.9)
               for s in sorted(seeds_seen)]
    names = [f"seed {s}" for s in sorted(seeds_seen)]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#e3e3e3"))
    names.append("prior: always 'facing the camera'")
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=len(names), frameon=False,
               fontsize=6.8, handlelength=1.8, columnspacing=1.4)
    save(fig, "fig_collapse")
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    S72.mac_copies()
    data = collect()
    data["transfer_3dsr"] = collect_3dsr()
    bad = check_3dsr(data["transfer_3dsr"])
    print("3DSRBench values vs step 83's report:", "all match" if not bad else "MISMATCH: " + "; ".join(bad))
    FIG.mkdir(exist_ok=True)
    json.dump(data, open(FIG / "fig_data.json", "w"), indent=1, default=str)
    fig_collapse(plt, data)
    print(json.dumps({k: v for k, v in data.items() if k != "collapse"}, indent=1, default=str))
    print("saved", sorted(p.name for p in FIG.glob("fig_*")))


if __name__ == "__main__":
    main()

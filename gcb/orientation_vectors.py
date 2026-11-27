"""
Facing vectors and simple geometric scores for referenced persons.
"""

import importlib.util
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcb.paths import module_path  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, module_path(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R36 = _load("r36", "scene_parsing.py")


# ------------------------------------------------------------------------------------------------------- answer
def facing_vec(img, name, cache, oa, conv, use_oa=True):
    """(unit facing vector, 'oa'|'vlm', side flag) or None."""
    v = oa.get(f"oa|{img}|{name.lower()}") if use_oa else None
    if v and v["conf"] >= 0.5:
        sl, sd = conv
        p = math.radians(v["az"])
        return (-sl * math.sin(p), -sd * math.cos(p)), "oa", abs(math.sin(p)) > 0.7
    lp = cache.get(f"face|{img}|{name.lower()}")
    if lp is None:
        return None
    b = max(range(len(lp)), key=lambda k: lp[k])
    return R36.FACING[b][1], "vlm", b in R36.SIDE_BINS


def geo(it, cache, oa, conv, use_oa=True):
    t = it["task"]
    objs = R36.parse(it["question"], t)
    if not objs:
        return None, "unparsed", False, None
    need_f, need_p = R36.roles(t, objs)
    F, P = {}, {}
    for name in need_f:
        r = facing_vec(it["image"], name, cache, oa, conv, use_oa)
        if r is None:
            return None, "no facing", False, None
        F[name] = r
    for name in need_p:
        p = cache.get(f"pos|{it['image']}|{name.lower()}")
        if p is None or p.get("box") is None:
            return None, "no box", False, None
        P[name] = (p["x"], p["z"])
    sub = lambda a, b: (a[0] - b[0], a[1] - b[1])
    src = F[objs[0]][1]
    if t in ("multi_object_parallel", "multi_object_same_direction"):
        fa, fb = F[objs[0]][0], F[objs[1]][0]
        c = R36.dot(fa, fb)
        if t == "multi_object_parallel":
            return ("parallel" if abs(c) >= math.cos(math.radians(45)) - 1e-6 else "perpendicular"), "", F[objs[0]][2], src
        return ("same" if c > 1e-6 else "different"), "", F[objs[0]][2], src
    f, _, side = F[objs[0]]
    r = (f[1], -f[0])
    if t == "orientation_on_the_left":
        d = R36.unit(sub(P[objs[1]], P[objs[0]]))
        return (None, "degenerate", side, src) if d is None else (("right" if R36.dot(d, r) > 0 else "left"), "", side, src)
    if t == "orientation_in_front_of":
        d = R36.unit(sub(P[objs[1]], P[objs[0]]))
        return (None, "degenerate", side, src) if d is None else (("front" if R36.dot(d, f) > 0 else "behind"), "", side, src)
    if t in ("orientation_viewpoint", "multi_object_viewpoint_towards_object"):
        v = R36.unit(sub((0.0, 0.0), P[objs[0]])) if t == "orientation_viewpoint" else R36.unit(sub(P[objs[1]], P[objs[0]]))
        if v is None:
            return None, "degenerate", side, src
        sides = {"front": f, "back": (-f[0], -f[1]), "right": r, "left": (-r[0], -r[1])}
        return max(sides, key=lambda s: R36.dot(v, sides[s])), "", side, src
    if t == "multi_object_facing":
        ca = R36.dot(f, R36.unit(sub(P[objs[1]], P[objs[0]])) or (0, 0))
        cb = R36.dot(f, R36.unit(sub(P[objs[2]], P[objs[0]])) or (0, 0))
        return ("A" if ca >= cb else "B"), "", side, src
    return None, "task", False, None


def score(items, cache, oa, conv, use_oa=True):
    rows, why = [], Counter()
    for it in items:
        v, reason, side, src = geo(it, cache, oa, conv, use_oa)
        if v is None:
            why[(it["task"], reason)] += 1
            continue
        k = R36.to_option(it, v)
        if k is None:
            why[(it["task"], "option mapping")] += 1
            continue
        rows.append({"id": it["id"], "task": it["task"], "geo": k == it["answer"], "side": side, "src": src,
                     "image": it["image"]})
    return rows, why

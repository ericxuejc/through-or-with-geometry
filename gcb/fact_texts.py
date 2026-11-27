"""
Textual geometric facts (positions and facings rendered as sentences) used when building question inputs.
"""

import math


def where(box):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    h = "left" if cx < 1 / 3 else ("right" if cx > 2 / 3 else "center")
    v = "top" if cy < 1 / 3 else ("bottom" if cy > 2 / 3 else "middle")
    return f"{v} {h}", 100 * (box[2] - box[0]) * (box[3] - box[1])


def texts(it, f):
    """Context strings for facing f (true or counterfactual)."""
    ref, P, B = it["objs"][0], it["P"], it["B"]
    pr = P[ref]
    rx, rz = f[1], -f[0]
    tg = [("camera", (0.0, 0.0))] if it["task"] == "orientation_viewpoint" else [(n, P[n]) for n in it["objs"][1:]]
    num, words = [], []
    for name, (x, z) in tg:
        a = (x - pr[0]) * rx + (z - pr[1]) * rz
        b = (x - pr[0]) * f[0] + (z - pr[1]) * f[1]
        num.append(f"the {name} is {abs(a):.1f} m to its {'right' if a > 0 else 'left'} and {abs(b):.1f} m "
                   f"{'in front of' if b > 0 else 'behind'} it")
        words.append(f"the {name} is to its {'right' if a > 0 else 'left'} and {'in front of' if b > 0 else 'behind'} it")
    head = f"Estimated geometry in the {ref}'s own frame (facing direction = front): "
    rel = head + "; ".join(num) + "."
    relw = head + "; ".join(words) + "."
    cam_parts = [f"the {ref} is at (x={pr[0]:+.1f}, z={pr[1]:.1f}) and its front points along the direction "
                 f"(x={f[0]:+.2f}, z={f[1]:+.2f})"]
    for name, (x, z) in tg:
        cam_parts.append("the camera is at (x=+0.0, z=0.0)" if name == "camera" else f"the {name} is at (x={x:+.1f}, z={z:.1f})")
    cam = ("Estimated geometry in the camera's frame (x = metres to the right of the camera, z = metres in front of the "
           "camera, seen from above): " + "; ".join(cam_parts) + ".")
    dist = []
    for name in it["objs"]:
        loc, area = where(B[name])
        dist.append(f"the {name} is about {math.hypot(*P[name]):.1f} m from the camera, appears in the {loc} of the image "
                    f"and covers about {area:.0f}% of it")
    dist = "Other facts: " + "; ".join(dist) + "."
    return {"rel": rel, "relw": relw, "cam": cam, "rel_dist": rel + " " + dist, "cam_dist": cam + " " + dist}

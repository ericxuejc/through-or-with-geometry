"""
Parsing of perspective questions into reference and target roles, vector helpers and the mapping of a relative
angle to an answer option.
"""

import math
import re


O = r"(?:the |a |an )?(.+?)"
PATTERNS = {
    "orientation_on_the_left": [rf"stand at {O}'s? (?:position|location),? facing where (?:it|he|she|they) (?:is|are) "
                                rf"facing,? is {O} (?:on )?(?:the )?left"],
    "orientation_in_front_of": [rf"stand at {O}'s? (?:position|location),? facing where (?:it|he|she|they) (?:is|are) "
                                rf"facing,? is {O} in front"],
    "orientation_viewpoint": [rf"which side of {O} is facing (?:the )?camera"],
    "multi_object_viewpoint_towards_object": [rf"which side of {O} is facing (?:towards |toward )?{O}[\?\.]"],
    "multi_object_facing": [rf"is {O} facing (?:towards|toward)?,? {O},? or {O}[\?\.]"],
    "multi_object_parallel": [rf"orientations of {O} and {O},? (?:parallel|perpendicular|are they|\?)",
                              rf"orientations of {O} and {O}[\?\.]",
                              rf"is {O} parallel or perpendicular (?:with|to) {O}[\?\.]"],
    "multi_object_same_direction": [rf"are {O} and {O} facing (?:the )?same",
                                    rf"is {O} facing the same direction as {O}[\?\.]"],
}
# facing bins (camera frame, horizontal plane): unit vector (x, z)
FACING = [("toward the camera", (0, -1)), ("away from the camera", (0, 1)), ("to the left of the image", (-1, 0)),
          ("to the right of the image", (1, 0)), ("toward the camera and to the left", (-0.7071, -0.7071)),
          ("toward the camera and to the right", (0.7071, -0.7071)),
          ("away from the camera and to the left", (-0.7071, 0.7071)),
          ("away from the camera and to the right", (0.7071, 0.7071))]
SIDE_BINS = {2, 3}
LET = "ABCDEFGH"


def parse(q, task):
    s = " ".join(q.strip().split())
    s = re.sub(r"^consider the real-world[^.?]*[.?]\s*", "", s, flags=re.I)    # drop the shared preamble
    for p in PATTERNS[task]:
        m = re.search(p, s, flags=re.I)
        if m:
            return [g.strip(" ,.") for g in m.groups()]
    return None


def roles(task, objs):
    """(objects whose facing is needed, objects whose 3D position is needed)."""
    if task == "orientation_on_the_left":
        return [objs[0]], objs[:2]
    if task == "orientation_in_front_of":
        return [objs[0]], objs[:2]
    if task == "orientation_viewpoint":
        return [objs[0]], objs[:1]
    if task == "multi_object_viewpoint_towards_object":
        return [objs[0]], objs[:2]
    if task == "multi_object_facing":
        return [objs[0]], objs[:3]
    return objs[:2], []           # parallel, same_direction: facings only


# --------------------------------------------------------------------------------------------------------- answer
def unit(v):
    n = math.hypot(*v)
    return (v[0] / n, v[1] / n) if n > 1e-9 else None


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def to_option(it, verdict):
    """Map the geometric verdict onto the option index by keywords; None if ambiguous."""
    ops = [str(o).lower() for o in it["options"]]
    t = it["task"]
    if t == "multi_object_facing":
        objs = parse(it["question"], t)
        name = objs[1] if verdict == "A" else objs[2]
        hits = [k for k, o in enumerate(ops) if name.lower() in o]
        other = objs[2] if verdict == "A" else objs[1]
        hits = [k for k in hits if other.lower() not in ops[k] or name.lower() in other.lower()]
        return hits[0] if len(hits) == 1 else None
    if t == "multi_object_same_direction":
        keys = ["same", "yes"] if verdict == "same" else ["different", "opposite", "no"]
        for key in keys:
            hits = [k for k, o in enumerate(ops) if re.search(rf"\b{key}\b", o)]
            if len(hits) == 1:
                return hits[0]
        return None
    words = {"behind": ["behind"], "front": ["front"], "back": ["back"], "left": ["left"], "right": ["right"],
             "parallel": ["parallel"], "perpendicular": ["perpendicular"]}[verdict]
    hits = [k for k, o in enumerate(ops) if any(re.search(rf"\b{w}\b", o) for w in words)]
    if verdict == "front" and len(hits) > 1:
        hits = [k for k in hits if not re.search(r"\bbehind\b", ops[k])]
    return hits[0] if len(hits) == 1 else None

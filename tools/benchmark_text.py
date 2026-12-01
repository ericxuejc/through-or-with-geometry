"""Benchmark text in the artifact archive: the public archive carries no ViewSpatial-Bench question text.

  python3 tools/benchmark_text.py redact <development root> <out dir>   (author: writes the public copies)
  python3 tools/benchmark_text.py restore                               (user: after tools/prepare_benchmarks.py)

redact replaces every ViewSpatial-Bench question that occurs verbatim in an artifact file (as stored in JSON, escaped,
or as plain text) by a placeholder @@VSBQ:<id>:<form>@@, and leaves out runs/orient75/probes.json, which step 75
rebuilds on CPU from the benchmark. restore puts the questions back from the official benchmark file, rebuilds the
probe set (`scripts/75_readout_position.py probes`), and checks every file of tools/artifacts_manifest.txt against
the md5 in tools/artifacts_md5.txt, so the restored files are byte-identical to the ones the reports were computed from.
"""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tools" / "artifacts_manifest.txt"
MD5S = ROOT / "tools" / "artifacts_md5.txt"
VSB_JSON = Path("data/raw/viewspatial/eval/ViewSpatial-Bench.json")
REBUILT = {"runs/orient75/probes.json"}
TOKEN = re.compile(r"@@VSBQ:(vs\d+):([jr])@@")


def forms(q):
    return {"j": json.dumps(q)[1:-1], "r": q}


def questions(bench_root):
    out = {}
    for i, r in enumerate(json.load(open(bench_root / VSB_JSON))):
        for q in {r["question"], r["question"].strip()}:
            if len(q) >= 20:
                out.setdefault(q, f"vs{i}")
    return out                                    # question text -> first item id with that text


def md5(b):
    return hashlib.md5(b).hexdigest()


def index(Q):
    """prefix (12 chars) -> [(form text, token)], longest first."""
    idx = {}
    for q, i in Q.items():
        for k, s in forms(q).items():
            idx.setdefault(s[:12], []).append((s, f"@@VSBQ:{i}:{k}@@"))
    for v in idx.values():
        v.sort(key=lambda x: -len(x[0]))
    return idx


def substitute(t, idx):
    hits = []
    for pre, cands in idx.items():
        k = t.find(pre)
        while k >= 0:
            for s, tok in cands:
                if t.startswith(s, k):
                    hits.append((k, k + len(s), tok))
                    break
            k = t.find(pre, k + 1)
    hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
    out, pos, n = [], 0, 0
    for a, b, tok in hits:
        if a < pos:
            continue
        out += [t[pos:a], tok]
        pos, n = b, n + 1
    out.append(t[pos:])
    return "".join(out), n


def redact(dev, out):
    files = [l.strip() for l in open(MANIFEST) if l.strip()]
    Q = questions(dev)
    idx, inv = index(Q), Q_inv(Q)
    pre60 = {s[:60] for q in Q for s in forms(q).values() if len(s) >= 60}
    sums, n_tok, left = [], 0, []
    for f in files:
        raw = (dev / f).read_bytes()
        sums.append(f"{md5(raw)}  {f}")
        if f in REBUILT:
            continue
        t0 = raw.decode("utf-8")
        t, n = substitute(t0, idx)
        n_tok += n
        if restore_text(t, inv) != t0:
            raise SystemExit(f"round trip failed: {f}")
        if any(p in t for p in pre60):
            left.append(f)
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        (out / f).write_text(t, encoding="utf-8")
    MD5S.write_text("\n".join(sums) + "\n")
    print(f"redacted {n_tok} question occurrences; left out {sorted(REBUILT)}; files with a remaining question prefix: {left}")


def Q_inv(Q):
    inv = {}
    for q, i in Q.items():
        inv.setdefault(i, q)
    return inv


def restore_text(t, inv):
    return TOKEN.sub(lambda m: forms(inv[m.group(1)])[m.group(2)], t)


def restore():
    inv = Q_inv(questions(ROOT))
    files = [l.strip() for l in open(MANIFEST) if l.strip()]
    for f in files:
        p = ROOT / f
        if f in REBUILT or not p.exists():
            continue
        t = p.read_text(encoding="utf-8")
        if "@@VSBQ:" in t:
            p.write_bytes(restore_text(t, inv).encode("utf-8"))
    if not (ROOT / "runs/orient75/probes.json").exists():
        subprocess.run([sys.executable, "scripts/75_readout_position.py", "probes"], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
    want = dict(reversed(l.split("  ", 1)) for l in MD5S.read_text().splitlines())
    bad = [f for f in files if md5((ROOT / f).read_bytes()) != want[f]]
    assert not bad, f"GATE FAILED: {len(bad)} restored files differ from the originals: {bad[:5]}"
    print(f"restored: all {len(files)} artifact files match their original md5")


if __name__ == "__main__":
    if sys.argv[1] == "redact":
        redact(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        restore()

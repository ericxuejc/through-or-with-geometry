"""Pack the saved predictions, caches and human labels that the CPU reproduction reads (tools/artifacts_manifest.txt)
into one archive for distribution with the repository: python3 tools/make_artifacts.py <development root> <out.tar.gz>."""

import hashlib
import sys
import tarfile
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
files = [l.strip() for l in open(Path(__file__).with_name("artifacts_manifest.txt")) if l.strip()]
missing = [f for f in files if not (root / f).is_file()]
assert not missing, f"missing: {missing[:5]}"
with tarfile.open(out, "w:gz") as tar:
    for f in files:
        tar.add(root / f, arcname=f)
print(f"{out}: {len(files)} files, md5 {hashlib.md5(out.read_bytes()).hexdigest()}")

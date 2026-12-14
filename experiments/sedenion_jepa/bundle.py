"""Package the study and validate an isolated extraction with the NumPy audit."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from sed11.common import ROOT, digest, sha

OUT = ROOT / "deliverables/Sed14"
REPO = ROOT / "jcube"
SCRATCH = ROOT / "scratch/sed14"


def main():
    files = {}

    def add(path, name=None):
        path = Path(path)
        key = name or str(path.relative_to(ROOT))
        if key in files:
            raise ValueError(f"duplicate archive path {key}")
        files[key] = path.read_bytes()

    for name in subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO).decode().split("\0"):
        if name:
            add(REPO / name)
    for path in (REPO / "experiments/sedenion_jepa").iterdir():
        if path.is_file() and path.suffix in {".py", ".sh", ".json", ".lean", ".md", ".patch"}:
            add(path)
    for path in (
        REPO / "docs/research/sedenion-jepa-spike.md",
        REPO / "docs/benchmarks/sedenion-jepa-sed14.json",
        REPO / "docs/benchmarks/sedenion-jepa-sed14.png",
    ):
        add(path)
    for folder in ("sed8", "sed11", "sed13"):
        for path in (ROOT / folder).iterdir():
            if path.is_file() and path.suffix in {".py", ".json", ".sh", ".md", ".cpp"}:
                add(path)
    for folder in ("fits", "temporal", "E-scores", "wiki-scores"):
        for path in (SCRATCH / folder).iterdir():
            if path.is_file() and path.suffix in {".json", ".npy", ".npz"}:
                add(path)
    for name in (
        "E.json",
        "decision.json",
        "temporal-decision.json",
        "temporal-scores.json",
        "E-scores.json",
        "wiki-scores.json",
        "regularizer-heads.json",
        "language.json",
        "language.npz",
        "logits.npz",
        "witness.npz",
        "parent-E.json",
        "teacher-E.json",
    ):
        add(SCRATCH / name)
    for name in ("fit-parent.json", "dev-parent.json"):
        add(ROOT / "scratch/sed13" / name)
    for name in ("teacher-fit.json", "teacher-dev.json", "gamma.npy"):
        add(ROOT / "scratch/sed11" / name)
    for name in (
        "results.json",
        "comparison.png",
        "comparison.pdf",
        "benchmark.json",
        "representation-health.json",
        "arrow-validation.json",
        "keyed-latents.arrow",
        "temporal-regularizer-fix.patch",
    ):
        add(OUT / name)
    files["EVIDENCE.md"] = b"""# Sed14 evidence package

The source revision, experiment code, predeclared protocol, 54 fitted
checkpoints and histories, per-position score arrays, a keyed Arrow artifact,
sample hashes and token IDs, results, and selected numerical witnesses are
included. This archive does not include the teacher model, full latent
captures, source datasets, or Sed10 parent archive. Repeating the full study
requires those inputs and the earlier Sed13 pipeline.

From this directory, with Python 3.12 and NumPy installed, run:

    sha256sum --quiet -c MANIFEST.sha256
    PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python jcube/experiments/sedenion_jepa/audit.py

The audit checks source and checkpoint hashes, all state-score means, selected
bootstrap intervals, eight full-vocabulary logit witnesses per head and four
independent recursive operator witnesses. It cannot independently recreate the
omitted model captures or establish that local protocol locks were timestamped
by a third party. The complete study description is in
jcube/docs/research/sedenion-jepa-spike.md.
"""
    files["MANIFEST.sha256"] = "".join(
        digest(value) + "  " + name + "\n" for name, value in sorted(files.items())
    ).encode()
    temp = OUT / "Sed14-evidence.part"
    with ZipFile(temp, "w") as archive:
        for name, value in sorted(files.items()):
            info = ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            archive.writestr(info, value, compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(temp) as archive, TemporaryDirectory() as directory:
        assert archive.testzip() is None
        archive.extractall(directory)
        env = dict(os.environ, PYTHONPATH=directory, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        subprocess.run(["sha256sum", "--quiet", "-c", "MANIFEST.sha256"], cwd=directory, env=env, check=True)
        subprocess.run([sys.executable, "jcube/experiments/sedenion_jepa/audit.py"], cwd=directory, env=env, check=True)
    path = OUT / "Sed14-evidence.zip"
    temp.replace(path)
    (OUT / "SHA256SUMS").write_text(
        "".join(sha(p) + "  " + p.name + "\n" for p in sorted(OUT.iterdir()) if p.name != "SHA256SUMS" and p.is_file())
    )
    print("Evidence verified in clean extraction", len(files), "files", path.stat().st_size, flush=True)


if __name__ == "__main__":
    main()

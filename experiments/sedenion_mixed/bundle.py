"""Archive the mixed-domain research and verify a clean extraction."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from sed11.common import PARENT, ROOT, digest, sha

REPO = ROOT / "jcube"
S = ROOT / "scratch/sed15"
OUT = ROOT / "deliverables/Sed15"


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
    for folder in ("sedenion_jepa", "sedenion_mixed"):
        for path in (REPO / "experiments" / folder).iterdir():
            if path.is_file() and path.suffix in {".py", ".sh", ".json", ".lean", ".md", ".patch"}:
                add(path)
    for name in (
        "docs/research/sedenion-jepa-spike.md",
        "docs/research/sedenion-mixed-sed15.md",
        "docs/benchmarks/sedenion-jepa-sed14.json",
        "docs/benchmarks/sedenion-jepa-sed14.png",
        "docs/benchmarks/sedenion-mixed-sed15.json",
        "docs/benchmarks/sedenion-mlp-sed15.json",
        "docs/benchmarks/sedenion-mixed-sed15.png",
    ):
        add(REPO / name)
    for folder in ("sed8", "sed11", "sed13"):
        for path in (ROOT / folder).iterdir():
            if path.is_file() and path.suffix in {".py", ".json", ".sh", ".md", ".cpp"}:
                add(path)
    for folder in ("fits", "mlp-fits", "chat_F-scores", "wiki_test-scores"):
        for path in (S / folder).iterdir():
            if path.is_file() and path.suffix in {".json", ".npy", ".npz"}:
                add(path)
    for path in S.iterdir():
        if path.is_file() and (
            path.suffix == ".json"
            or path.name
            in {
                "covariance.npz",
                "witness.npz",
                "chat_F-language.npz",
                "wiki_test-language.npz",
                "chat_F-logits.npz",
                "wiki_test-logits.npz",
                "chat_F-mlp-scores.npz",
                "wiki_test-mlp-scores.npz",
                "chat_F-mlp-language.npz",
                "wiki_test-mlp-language.npz",
            }
        ):
            add(path)
    for name in ("teacher-fit.json", "teacher-dev.json", "gamma.npy", "sample.json", "confirm-sample.json"):
        add(ROOT / "scratch/sed11" / name)
    add(ROOT / "scratch/sed12/fresh-sample.json")
    for name in ("fit-parent.json", "dev-parent.json", "D.json"):
        add(ROOT / "scratch/sed13" / name)
    add(ROOT / "scratch/sed14/E.json")
    for name in (
        "results.json",
        "mlp-exploratory.json",
        "comparison.png",
        "comparison.pdf",
        "arrow-validation.json",
        "arrow-training-validation.json",
        "keyed-latents.arrow",
    ):
        add(OUT / name)
    with ZipFile(PARENT) as parent:
        files["teacher-card.md"] = parent.read("teacher-card.md")
        files["parent-LICENSE"] = parent.read("LICENSE")
    files["EVIDENCE.md"] = b"""# Sed15 evidence package

This archive contains the protocol, source, 80 fitted parameter files and
histories, locked selections, all per-position scores, saved language
diagnostics, eight logit witnesses per head and domain, generation traces,
recursive numerical witnesses, the keyed Arrow artifact, and the ten-fit
post-hoc MLP control. The latter was added after initial test inspection.

The full teacher model, frozen Sed10 parent archive, source datasets and
captured hidden-state arrays are omitted. Repeating the complete study requires
those inputs and the earlier Sed11 and Sed13 captures. The prose title split
uses a heuristic. Local experiment locks have no external timestamp.

From this directory, with Python 3.12 and NumPy installed:

    sha256sum --quiet -c MANIFEST.sha256
    PYTHONPATH=.:./jcube OPENBLAS_NUM_THREADS=1 python jcube/experiments/sedenion_mixed/audit.py
    PYTHONPATH=.:./jcube OPENBLAS_NUM_THREADS=1 python jcube/experiments/sedenion_mixed/mlp_audit.py

The audit checks source and checkpoint hashes, development selection, score
means, selected paired intervals, vocabulary-logit witnesses, generation
summaries, recursive operator witnesses and the Arrow artifact hash. It does
not independently recapture hidden states or rerun the model.
"""
    files["MANIFEST.sha256"] = "".join(
        digest(value) + "  " + name + "\n" for name, value in sorted(files.items())
    ).encode()
    temp = OUT / "Sed15-evidence.part"
    with ZipFile(temp, "w") as archive:
        for name, value in sorted(files.items()):
            info = ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            archive.writestr(info, value, compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(temp) as archive, TemporaryDirectory() as directory:
        assert archive.testzip() is None
        archive.extractall(directory)
        env = dict(
            os.environ, PYTHONPATH=directory + ":" + directory + "/jcube", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
        )
        subprocess.run(["sha256sum", "--quiet", "-c", "MANIFEST.sha256"], cwd=directory, env=env, check=True)
        subprocess.run(
            [sys.executable, "jcube/experiments/sedenion_mixed/audit.py"], cwd=directory, env=env, check=True
        )
        subprocess.run(
            [sys.executable, "jcube/experiments/sedenion_mixed/mlp_audit.py"], cwd=directory, env=env, check=True
        )
        subprocess.run(
            [
                os.environ.get("LEAN", "/tmp/lean-six/bin/lean"),
                "-j1",
                "-DwarningAsError=true",
                "jcube/experiments/sedenion_mixed/MixedSelection.lean",
            ],
            cwd=directory,
            env=env,
            check=True,
        )
    path = OUT / "Sed15-evidence.zip"
    temp.replace(path)
    (OUT / "SHA256SUMS").write_text(
        "".join(sha(p) + "  " + p.name + "\n" for p in sorted(OUT.iterdir()) if p.name != "SHA256SUMS" and p.is_file())
    )
    print("Validated isolated extraction", len(files), "files", path.stat().st_size, flush=True)


if __name__ == "__main__":
    main()

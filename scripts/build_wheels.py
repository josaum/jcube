#!/usr/bin/env python3
"""Build multi-target Python wheels for event-jepa-cube with bundled Rust native kernels.

Each platform wheel carries:
  - All Python modules under ``event_jepa_cube/``
  - All optional-dependency extras (including ``[all]`` covering every extra)
  - The compiled ``libjcube_arrow_ipc`` C ABI shared library for that OS/arch
  - Proper ``py3-none-<platform>`` wheel tags, ``Root-Is-Purelib: false``, and
    PEP 427 ``RECORD`` SHA-256 checksums.

Also produces the source distribution (``.tar.gz``) and pure-Python fallback
wheel (``py3-none-any.whl``).

Usage:
    python3 scripts/build_wheels.py                   # build all targets
    python3 scripts/build_wheels.py --targets host    # build host platform only
    python3 scripts/build_wheels.py --targets macos-arm64 linux-x86_64
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_MANIFEST = REPO_ROOT / "rust" / "Cargo.toml"
DIST_DIR = REPO_ROOT / "dist"


@dataclass(frozen=True)
class WheelTarget:
    name: str
    rust_target: str
    zigbuild_target: str
    wheel_platform: str
    lib_filename: str
    use_zigbuild: bool = True


TARGETS: dict[str, WheelTarget] = {
    "macos-arm64": WheelTarget(
        name="macos-arm64",
        rust_target="aarch64-apple-darwin",
        zigbuild_target="aarch64-apple-darwin",
        wheel_platform="macosx_11_0_arm64",
        lib_filename="libjcube_arrow_ipc.dylib",
        use_zigbuild=False,
    ),
    "macos-x86_64": WheelTarget(
        name="macos-x86_64",
        rust_target="x86_64-apple-darwin",
        zigbuild_target="x86_64-apple-darwin",
        wheel_platform="macosx_10_12_x86_64",
        lib_filename="libjcube_arrow_ipc.dylib",
        use_zigbuild=False,
    ),
    "linux-x86_64": WheelTarget(
        name="linux-x86_64",
        rust_target="x86_64-unknown-linux-gnu",
        zigbuild_target="x86_64-unknown-linux-gnu.2.17",
        wheel_platform="manylinux_2_17_x86_64",
        lib_filename="libjcube_arrow_ipc.so",
        use_zigbuild=True,
    ),
    "linux-arm64": WheelTarget(
        name="linux-arm64",
        rust_target="aarch64-unknown-linux-gnu",
        zigbuild_target="aarch64-unknown-linux-gnu.2.17",
        wheel_platform="manylinux_2_17_aarch64",
        lib_filename="libjcube_arrow_ipc.so",
        use_zigbuild=True,
    ),
    "win-amd64": WheelTarget(
        name="win-amd64",
        rust_target="x86_64-pc-windows-gnu",
        zigbuild_target="x86_64-pc-windows-gnu",
        wheel_platform="win_amd64",
        lib_filename="jcube_arrow_ipc.dll",
        use_zigbuild=True,
    ),
}


def host_target_name() -> str:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if sys_name == "darwin":
        return "macos-arm64" if machine in {"arm64", "aarch64"} else "macos-x86_64"
    if sys_name == "linux":
        return "linux-arm64" if machine in {"arm64", "aarch64"} else "linux-x86_64"
    if sys_name == "windows":
        return "win-amd64"
    raise RuntimeError(f"Unsupported host platform: {sys_name}/{machine}")


def run(cmd: list[str], cwd: Path = REPO_ROOT, env: dict[str, str] | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def build_base_distributions(out_dir: Path) -> Path:
    """Build sdist + pure-Python py3-none-any wheel and return the base wheel path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale native libraries inside event_jepa_cube/ so the base wheel stays pure.
    pkg_dir = REPO_ROOT / "event_jepa_cube"
    for pattern in ("*.so", "*.dylib", "*.dll"):
        for stale in pkg_dir.glob(pattern):
            stale.unlink()

    if shutil.which("uv"):
        run(["uv", "build", "--out-dir", str(out_dir)])
    else:
        run([sys.executable, "-m", "build", "--outdir", str(out_dir)])

    wheels = sorted(out_dir.glob("event_jepa_cube-*-py3-none-any.whl"))
    if not wheels:
        raise FileNotFoundError(f"No py3-none-any wheel found in {out_dir}")
    return wheels[-1]


def build_rust_lib(target: WheelTarget, *, native_only: bool = False) -> Path:
    """Compile libjcube_arrow_ipc for ``target`` and return the built artifact path."""
    is_host = target.name == host_target_name()
    use_zig = target.use_zigbuild and not is_host and not native_only
    if use_zig:
        if not shutil.which("cargo-zigbuild"):
            raise RuntimeError(
                f"Target {target.name} requires cargo-zigbuild (install via `cargo install cargo-zigbuild`)"
            )
        cmd = [
            "cargo",
            "zigbuild",
            "--release",
            "--locked",
            "--manifest-path",
            str(RUST_MANIFEST),
            "--target",
            target.zigbuild_target,
        ]
    else:
        cmd = [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            str(RUST_MANIFEST),
            "--target",
            target.rust_target,
        ]
    env = os.environ.copy()
    wrapper_dir: tempfile.TemporaryDirectory[str] | None = None
    if use_zig and target.rust_target == "aarch64-unknown-linux-gnu":
        # Rust 1.90+ passes -Wl,--fix-cortex-a53-843419 which zig cc rejects; strip it.
        wrapper_dir = tempfile.TemporaryDirectory(prefix="jcube-zigcc-")
        wrapper = Path(wrapper_dir.name) / "zigcc-aarch64.sh"
        wrapper.write_text(
            "#!/bin/sh\n"
            "args=''\n"
            "set --\n"
            'for arg in "$@"; do :; done\n',
            encoding="utf-8",
        )
        # POSIX-safe argument filter preserving spaces/quoting via python3
        wrapper.write_text(
            "#!/usr/bin/env python3\n"
            "import os, sys\n"
            "args = [a for a in sys.argv[1:] if a != '-Wl,--fix-cortex-a53-843419']\n"
            "os.execvp('zig', ['zig', 'cc', '-target', 'aarch64-linux-gnu.2.17', *args])\n",
            encoding="utf-8",
        )
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        env["CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER"] = str(wrapper)
    try:
        run(cmd, env=env)
    finally:
        if wrapper_dir is not None:
            wrapper_dir.cleanup()
    built = REPO_ROOT / "rust" / "target" / target.rust_target / "release" / target.lib_filename
    if not built.is_file():
        raise FileNotFoundError(f"Expected Rust library not found: {built}")
    return built


def _record_hash(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={encoded}"


def repack_platform_wheel(base_wheel: Path, lib_path: Path, target: WheelTarget, out_dir: Path) -> Path:
    """Inject ``lib_path`` into ``base_wheel`` and emit a platform-tagged wheel."""
    base_stem = base_wheel.name.removesuffix("-py3-none-any.whl")
    out_wheel = out_dir / f"{base_stem}-py3-none-{target.wheel_platform}.whl"

    entries: list[tuple[str, bytes, int]] = []
    dist_info_prefix: str | None = None

    with zipfile.ZipFile(base_wheel, "r") as zin:
        for info in zin.infolist():
            name = info.filename
            if name.endswith(".dist-info/WHEEL"):
                dist_info_prefix = name.rsplit("/", 1)[0]
                wheel_text = zin.read(name).decode("utf-8")
                new_lines: list[str] = []
                for line in wheel_text.splitlines():
                    if line.startswith("Root-Is-Purelib:"):
                        new_lines.append("Root-Is-Purelib: false")
                    elif line.startswith("Tag:"):
                        new_lines.append(f"Tag: py3-none-{target.wheel_platform}")
                    else:
                        new_lines.append(line)
                data = ("\n".join(new_lines) + "\n").encode("utf-8")
                entries.append((name, data, info.external_attr))
            elif name.endswith(".dist-info/RECORD"):
                continue  # Regenerated below with exact hashes
            else:
                entries.append((name, zin.read(name), info.external_attr))

    if dist_info_prefix is None:
        raise RuntimeError(f"Could not locate .dist-info/WHEEL inside {base_wheel}")

    lib_arcname = f"event_jepa_cube/{target.lib_filename}"
    lib_bytes = lib_path.read_bytes()
    entries.append((lib_arcname, lib_bytes, 0o100755 << 16))

    record_name = f"{dist_info_prefix}/RECORD"
    record_buf = io.StringIO()
    writer = csv.writer(record_buf, lineterminator="\n")
    for name, data, _ in entries:
        writer.writerow([name, _record_hash(data), str(len(data))])
    writer.writerow([record_name, "", ""])
    record_bytes = record_buf.getvalue().encode("utf-8")

    with zipfile.ZipFile(out_wheel, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data, external_attr in entries:
            zi = zipfile.ZipInfo(name)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = external_attr or (0o100644 << 16)
            zout.writestr(zi, data)
        zi_rec = zipfile.ZipInfo(record_name)
        zi_rec.compress_type = zipfile.ZIP_DEFLATED
        zi_rec.external_attr = 0o100644 << 16
        zout.writestr(zi_rec, record_bytes)

    return out_wheel


def verify_wheel(wheel_path: Path, expected_lib: str | None = None) -> None:
    """Verify PEP 427 RECORD hashes, module completeness, and native binary presence."""
    expected_py = {p.name for p in (REPO_ROOT / "event_jepa_cube").glob("*.py")}
    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = set(zf.namelist())
        wheel_py = {
            n.removeprefix("event_jepa_cube/")
            for n in names
            if n.startswith("event_jepa_cube/") and n.endswith(".py")
        }
        missing_py = expected_py - wheel_py
        if missing_py:
            raise AssertionError(f"{wheel_path.name} missing Python modules: {sorted(missing_py)}")

        if expected_lib is not None:
            lib_member = f"event_jepa_cube/{expected_lib}"
            if lib_member not in names:
                raise AssertionError(f"{wheel_path.name} missing native library {lib_member}")

        record_files = [n for n in names if n.endswith(".dist-info/RECORD")]
        assert len(record_files) == 1
        record_text = zf.read(record_files[0]).decode("utf-8")
        for row in csv.reader(io.StringIO(record_text)):
            member, digest, size_str = row
            if member == record_files[0]:
                continue
            data = zf.read(member)
            assert str(len(data)) == size_str, f"Size mismatch for {member} in {wheel_path.name}"
            assert _record_hash(data) == digest, f"Hash mismatch for {member} in {wheel_path.name}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--targets",
        nargs="+",
        default=list(TARGETS.keys()),
        help=f"Targets to build: {', '.join(TARGETS.keys())}, or 'host' (default: all)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DIST_DIR,
        help="Output directory for wheels and sdist (default: dist/)",
    )
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="Use `cargo build` instead of `cargo zigbuild` (for native CI runners)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected: list[WheelTarget] = []
    for name in args.targets:
        resolved = host_target_name() if name == "host" else name
        if resolved not in TARGETS:
            raise SystemExit(f"Unknown target {name!r}. Choose from: {', '.join(TARGETS.keys())}, host")
        if TARGETS[resolved] not in selected:
            selected.append(TARGETS[resolved])

    base_wheel = build_base_distributions(args.out_dir)
    verify_wheel(base_wheel)
    print(f"Verified base wheel: {base_wheel.name}")

    built_wheels: list[Path] = [base_wheel]
    for target in selected:
        lib_path = build_rust_lib(target, native_only=args.native_only)
        wheel = repack_platform_wheel(base_wheel, lib_path, target, args.out_dir)
        verify_wheel(wheel, expected_lib=target.lib_filename)
        size_mb = wheel.stat().st_size / (1024 * 1024)
        print(f"Verified platform wheel: {wheel.name} ({size_mb:.2f} MiB)")
        built_wheels.append(wheel)

    print("\nBuilt artifacts:")
    for item in sorted(args.out_dir.iterdir()):
        size_mb = item.stat().st_size / (1024 * 1024)
        print(f"  - {item.name} ({size_mb:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

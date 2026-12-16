#!/usr/bin/env python3
"""Build and audit multi-target Python wheels for event-jepa-cube with bundled Rust native kernels.

Each platform wheel carries:
  - All Python modules under ``event_jepa_cube/`` (strict ``INV-011`` boundary)
  - All optional-dependency extras (including ``[all]`` covering every extra)
  - The compiled ``libjcube_arrow_ipc`` C ABI shared library for that OS/arch
  - Verified native binary ABI metadata:
      * Linux ``manylinux_2_17_*``: ELF64 ``ET_DYN`` arch, PEP 599 ``DT_NEEDED`` +
        verneed library allowlist, ``GLIBC <= 2.17`` (zero ``GLIBC_PRIVATE``),
        and ``GCC <= 4.8.5``
      * macOS ``macosx_*``: Mach-O64 ``MH_DYLIB`` arch, ``PLATFORM_MACOS`` /
        ``minos <=`` wheel tag, system-only dylibs
      * Windows ``win_amd64``: PE32+ ``IMAGE_FILE_DLL`` AMD64 + Windows system /
        UCRT-only Import Directory (rejecting dynamic MinGW runtime DLLs)
  - Proper ``py3-none-<platform>`` wheel tags, ``Root-Is-Purelib: false``,
    matching ``METADATA`` version, and complete PEP 427 ``RECORD`` SHA-256 hashes.

Also produces and verifies the source distribution (``.tar.gz``) and pure-Python
fallback wheel (``py3-none-any.whl``).

Usage:
    python3 scripts/build_wheels.py                         # build all 5 native targets
    python3 scripts/build_wheels.py --targets host          # build host platform only
    python3 scripts/build_wheels.py --targets linux-x86_64  # build glibc-2.17 Linux wheel
    python3 scripts/build_wheels.py --verify-only dist/*    # audit existing artifacts
    python3 scripts/build_wheels.py --smoke-wheel dist/*.whl
    python3 scripts/build_wheels.py --extract-release-notes v0.7.1
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import os
import platform
import re
import shlex
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import venv
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
RUST_MANIFEST = REPO_ROOT / "rust" / "Cargo.toml"
DIST_DIR = REPO_ROOT / "dist"
CHANGELOG_PATH = REPO_ROOT / "CHANGELOG.md"

# ELF64 constants
ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
ET_DYN = 3
EM_X86_64 = 62
EM_AARCH64 = 183
SHT_DYNAMIC = 6
SHT_GNU_VERNEED = 0x6FFFFFFE
DT_NULL = 0
DT_NEEDED = 1

# Mach-O 64-bit little-endian constants
MH_MAGIC_64 = 0xFEEDFACF
MH_DYLIB = 6
PLATFORM_MACOS = 1
CPU_TYPE_X86_64 = 0x01000007
CPU_TYPE_ARM64 = 0x0100000C
LC_LOAD_DYLIB = 0x0C
LC_LOAD_WEAK_DYLIB = 0x80000018
LC_REEXPORT_DYLIB = 0x8000001F
LC_LAZY_LOAD_DYLIB = 0x20
LC_LOAD_UPWARD_DYLIB = 0x80000023
LC_VERSION_MIN_MACOSX = 0x24
LC_BUILD_VERSION = 0x32
MACHO_DYLIB_CMDS = frozenset(
    {
        LC_LOAD_DYLIB,
        LC_LOAD_WEAK_DYLIB,
        LC_REEXPORT_DYLIB,
        LC_LAZY_LOAD_DYLIB,
        LC_LOAD_UPWARD_DYLIB,
    }
)

# PE32+ constants
IMAGE_FILE_MACHINE_AMD64 = 0x8664
IMAGE_FILE_DLL = 0x2000
PE32_PLUS_MAGIC = 0x20B

# PEP 599 (manylinux2014 / manylinux_2_17) core runtime shared library allowlist
MANYLINUX_2_17_ALLOWED_LIBS = frozenset(
    {
        "ld-linux-aarch64.so.1",
        "ld-linux-x86-64.so.2",
        "libc.so.6",
        "libdl.so.2",
        "libgcc_s.so.1",
        "libm.so.6",
        "libnsl.so.1",
        "libpthread.so.0",
        "libresolv.so.2",
        "librt.so.1",
        "libutil.so.1",
    }
)

MANYLINUX_2_17_MAX_GCC = (4, 8, 5)
MACOS_ALLOWED_DYLIB_PREFIXES = ("/usr/lib/", "/System/Library/")

WINDOWS_ALLOWED_SYSTEM_DLLS = frozenset(
    {
        "advapi32.dll",
        "bcrypt.dll",
        "bcryptprimitives.dll",
        "crypt32.dll",
        "iphlpapi.dll",
        "kernel32.dll",
        "msvcrt.dll",
        "ntdll.dll",
        "ole32.dll",
        "powrprof.dll",
        "secur32.dll",
        "shell32.dll",
        "synchronization.dll",
        "ucrtbase.dll",
        "userenv.dll",
        "ws2_32.dll",
    }
)
WINDOWS_ALLOWED_DLL_PREFIXES = ("api-ms-win-", "ext-ms-win-")

# Canonical C-ABI exports verified in wheel smoke checks (must match rust/src/{latent_distill,tail_analytics}.rs)
REQUIRED_DISTILL_C_SYMBOLS = (
    "jcube_distill_bake_fused_f64",
    "jcube_distill_forward_fused_f64",
    "jcube_distill_arrow_forward_ipc",
    "jcube_distill_trust_region_latent_f64",
    "jcube_distill_trust_region_head_f64",
    "jcube_distill_temporal_loss_f64",
    "jcube_rolling_evt_calibrate",
)

FORBIDDEN_ARCHIVE_PREFIXES = ("reports/", ".agents/", ".git/", "experiments/", "paper/", "rust/target/")
NATIVE_LIB_SUFFIXES = (".so", ".dylib", ".dll")

_VERSION_RE = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?$")
_WHEEL_FILENAME_RE = re.compile(r"^event_jepa_cube-(?P<version>[^-]+)-py3-none-(?P<platform>[^.]+)\.whl$")
_SDIST_FILENAME_RE = re.compile(r"^event_jepa_cube-(?P<version>.+)\.tar\.gz$")
_PEP440_PRERELEASE_RE = re.compile(r"^(\d+(?:\.\d+)*)-(a|alpha|b|beta|rc|c|dev|post)(\d*)$", re.IGNORECASE)


@dataclass(frozen=True)
class WheelTarget:
    name: str
    rust_target: str
    zigbuild_target: str
    wheel_platform: str
    lib_filename: str
    binary_format: str
    expected_machine: int
    use_zigbuild: bool = True
    max_glibc: tuple[int, int] | None = None
    max_macos: tuple[int, int] | None = None
    deployment_target: str | None = None


TARGETS: dict[str, WheelTarget] = {
    "macos-arm64": WheelTarget(
        name="macos-arm64",
        rust_target="aarch64-apple-darwin",
        zigbuild_target="aarch64-apple-darwin",
        wheel_platform="macosx_11_0_arm64",
        lib_filename="libjcube_arrow_ipc.dylib",
        binary_format="macho64",
        expected_machine=CPU_TYPE_ARM64,
        use_zigbuild=False,
        max_macos=(11, 0),
        deployment_target="11.0",
    ),
    "macos-x86_64": WheelTarget(
        name="macos-x86_64",
        rust_target="x86_64-apple-darwin",
        zigbuild_target="x86_64-apple-darwin",
        wheel_platform="macosx_10_12_x86_64",
        lib_filename="libjcube_arrow_ipc.dylib",
        binary_format="macho64",
        expected_machine=CPU_TYPE_X86_64,
        use_zigbuild=False,
        max_macos=(10, 12),
        deployment_target="10.12",
    ),
    "linux-x86_64": WheelTarget(
        name="linux-x86_64",
        rust_target="x86_64-unknown-linux-gnu",
        zigbuild_target="x86_64-unknown-linux-gnu.2.17",
        wheel_platform="manylinux_2_17_x86_64",
        lib_filename="libjcube_arrow_ipc.so",
        binary_format="elf64",
        expected_machine=EM_X86_64,
        use_zigbuild=True,
        max_glibc=(2, 17),
    ),
    "linux-arm64": WheelTarget(
        name="linux-arm64",
        rust_target="aarch64-unknown-linux-gnu",
        zigbuild_target="aarch64-unknown-linux-gnu.2.17",
        wheel_platform="manylinux_2_17_aarch64",
        lib_filename="libjcube_arrow_ipc.so",
        binary_format="elf64",
        expected_machine=EM_AARCH64,
        use_zigbuild=True,
        max_glibc=(2, 17),
    ),
    "win-amd64": WheelTarget(
        name="win-amd64",
        rust_target="x86_64-pc-windows-gnu",
        zigbuild_target="x86_64-pc-windows-gnu",
        wheel_platform="win_amd64",
        lib_filename="jcube_arrow_ipc.dll",
        binary_format="pe32+",
        expected_machine=IMAGE_FILE_MACHINE_AMD64,
        use_zigbuild=True,
    ),
}

TARGETS_BY_PLATFORM: dict[str, WheelTarget] = {t.wheel_platform: t for t in TARGETS.values()}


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


def project_version(pyproject_path: Path = PYPROJECT_PATH) -> str:
    """Read ``[project].version`` from ``pyproject.toml``."""
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    ver = str(data.get("project", {}).get("version", "")).strip()
    if not ver:
        raise RuntimeError(f"Missing [project].version in {pyproject_path}")
    return ver


def normalize_expected_version(raw: str) -> str:
    """Normalize a git tag or version string (e.g. ``v0.7.1-rc1``) to PEP 440 wheel form (``0.7.1rc1``)."""
    ver = raw.strip().removeprefix("v")
    match = _PEP440_PRERELEASE_RE.match(ver)
    if match is None:
        return ver
    base, tag, num = match.groups()
    tag_norm = {"alpha": "a", "beta": "b", "c": "rc"}.get(tag.lower(), tag.lower())
    num_norm = num if num else "0"
    if tag_norm in {"dev", "post"}:
        return f"{base}.{tag_norm}{num_norm}"
    return f"{base}{tag_norm}{num_norm}"


def should_use_zigbuild(
    target: WheelTarget,
    *,
    host_target: str | None = None,
    native_only: bool = False,
) -> bool:
    """Decide whether ``target`` should compile via ``cargo zigbuild``.

    Linux ``manylinux_2_17`` targets (``target.max_glibc is not None``) MUST use
    ``cargo zigbuild`` even on native Linux hosts so they pin symbol versions to
    glibc 2.17 instead of linking against the host runner's newer glibc (TD-011).
    """
    if native_only or not target.use_zigbuild:
        return False
    current_host = host_target if host_target is not None else host_target_name()
    return target.max_glibc is not None or target.name != current_host


def resolve_zig_executable() -> str:
    """Locate the ``zig`` binary from ``PATH`` or the installed ``ziglang`` wheel."""
    found = shutil.which("zig")
    if found:
        return found
    try:
        import ziglang

        exe_name = "zig.exe" if platform.system().lower() == "windows" else "zig"
        candidate = Path(ziglang.__file__).resolve().parent / exe_name
        if candidate.is_file():
            return str(candidate)
    except ImportError:
        pass
    raise RuntimeError("zig executable not found; install `zig` on PATH or `pip install ziglang`")


def _cargo_target_dir(env: dict[str, str]) -> Path:
    raw = env.get("CARGO_TARGET_DIR")
    if raw:
        candidate = Path(raw)
        return candidate if candidate.is_absolute() else (REPO_ROOT / candidate)
    return REPO_ROOT / "rust" / "target"


def run(cmd: list[str], cwd: Path = REPO_ROOT, env: dict[str, str] | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def build_base_distributions(out_dir: Path) -> tuple[Path, Path]:
    """Build sdist + pure-Python ``py3-none-any`` wheel and return ``(wheel, sdist)``."""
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

    ver = normalize_expected_version(project_version())
    base_wheel = out_dir / f"event_jepa_cube-{ver}-py3-none-any.whl"
    sdist = out_dir / f"event_jepa_cube-{ver}.tar.gz"
    if not base_wheel.is_file():
        raise FileNotFoundError(f"Expected py3-none-any wheel not found: {base_wheel}")
    if not sdist.is_file():
        raise FileNotFoundError(f"Expected source distribution not found: {sdist}")
    return base_wheel, sdist


def build_rust_lib(target: WheelTarget, *, native_only: bool = False) -> Path:
    """Compile ``libjcube_arrow_ipc`` for ``target`` and return the built artifact path."""
    use_zig = should_use_zigbuild(target, native_only=native_only)
    env = os.environ.copy()
    wrapper_dir: tempfile.TemporaryDirectory[str] | None = None

    if target.deployment_target is not None:
        env["MACOSX_DEPLOYMENT_TARGET"] = target.deployment_target

    if use_zig:
        if not shutil.which("cargo-zigbuild"):
            raise RuntimeError(
                f"Target {target.name} requires cargo-zigbuild "
                "(install via `pip install cargo-zigbuild ziglang` or `cargo install cargo-zigbuild`)"
            )
        zig_exe = resolve_zig_executable()
        zig_dir = str(Path(zig_exe).parent)
        existing_path = env.get("PATH", "")
        if zig_dir not in existing_path.split(os.pathsep):
            env["PATH"] = f"{zig_dir}{os.pathsep}{existing_path}" if existing_path else zig_dir

        cmd = [
            "cargo",
            "zigbuild",
            "--release",
            "--locked",
            "--lib",
            "--manifest-path",
            str(RUST_MANIFEST),
            "--target",
            target.zigbuild_target,
        ]
        if target.rust_target == "aarch64-unknown-linux-gnu":
            # Rust 1.90+ passes -Wl,--fix-cortex-a53-843419 which zig cc rejects; strip it.
            # Use a POSIX #!/bin/sh trampoline so paths with spaces or long shebangs never fail.
            assert target.max_glibc is not None
            zig_target = f"aarch64-linux-gnu.{target.max_glibc[0]}.{target.max_glibc[1]}"
            wrapper_dir = tempfile.TemporaryDirectory(prefix="jcube-zigcc-")
            helper_py = Path(wrapper_dir.name) / "zigcc_filter.py"
            helper_py.write_text(
                "import os, sys\n"
                f"ZIG = {zig_exe!r}\n"
                f"TARGET = {zig_target!r}\n"
                "args = [a for a in sys.argv[1:] if a != '-Wl,--fix-cortex-a53-843419']\n"
                "os.execv(ZIG, [ZIG, 'cc', '-target', TARGET, *args])\n",
                encoding="utf-8",
            )
            wrapper = Path(wrapper_dir.name) / "zigcc-aarch64.sh"
            wrapper.write_text(
                f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(helper_py))} "$@"\n',
                encoding="utf-8",
            )
            wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            env["CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER"] = str(wrapper)
    else:
        cmd = [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--lib",
            "--manifest-path",
            str(RUST_MANIFEST),
            "--target",
            target.rust_target,
        ]

    try:
        run(cmd, env=env)
    finally:
        if wrapper_dir is not None:
            wrapper_dir.cleanup()

    built = _cargo_target_dir(env) / target.rust_target / "release" / target.lib_filename
    if not built.is_file():
        raise FileNotFoundError(f"Expected Rust library not found: {built}")
    return built


def _record_hash(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={encoded}"


def _parse_version_3tuple(raw: str) -> tuple[int, int, int] | None:
    match = _VERSION_RE.match(raw)
    if match is None:
        return None
    major, minor, patch = match.groups()
    return (int(major), int(minor), int(patch) if patch is not None else 0)


def _read_cstr(buf: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(buf):
        raise AssertionError(f"String table offset {offset} out of bounds (len={len(buf)})")
    end = buf.find(b"\x00", offset)
    if end < 0:
        raise AssertionError(f"Unterminated C string at offset {offset}")
    return buf[offset:end].decode("ascii", "replace")


def parse_elf64_abi(data: bytes) -> dict[str, Any]:
    """Parse ELF64 type, machine, ``DT_NEEDED`` libraries, and ``SHT_GNU_verneed`` symbol versions (fail-closed)."""
    if len(data) < 64 or data[:4] != ELF_MAGIC:
        raise AssertionError("Binary is not an ELF object (missing \\x7fELF header)")
    if data[4] != ELFCLASS64 or data[5] != ELFDATA2LSB:
        raise AssertionError(f"Expected ELF64 little-endian binary, got class={data[4]} data={data[5]}")

    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64:
        raise AssertionError("ELF64 binary missing section header table")
    if e_shoff + e_shnum * e_shentsize > len(data):
        raise AssertionError("ELF64 section header table exceeds binary length")

    sections: list[tuple[int, ...]] = [
        struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + idx * e_shentsize) for idx in range(e_shnum)
    ]

    def _section_slice(sh: tuple[int, ...], label: str) -> bytes:
        off, size = sh[4], sh[5]
        if off + size > len(data):
            raise AssertionError(f"ELF64 {label} section [{off}:{off + size}] exceeds binary length {len(data)}")
        return data[off : off + size]

    has_dynamic = False
    needed: list[str] = []
    verneeds: list[tuple[str, str]] = []

    for sh in sections:
        _, sh_type, _, _, sh_offset, sh_size, sh_link, sh_info, _, _ = sh
        if sh_type == SHT_DYNAMIC:
            has_dynamic = True
            _section_slice(sh, "SHT_DYNAMIC")
            if sh_link >= len(sections):
                raise AssertionError(f"ELF64 SHT_DYNAMIC invalid sh_link={sh_link}")
            strtab = _section_slice(sections[sh_link], "SHT_DYNAMIC.dynstr")
            if sh_size % 16 != 0:
                raise AssertionError(f"ELF64 SHT_DYNAMIC size {sh_size} is not a multiple of 16")
            for pos in range(sh_offset, sh_offset + sh_size, 16):
                d_tag, d_val = struct.unpack_from("<qQ", data, pos)
                if d_tag == DT_NULL:
                    break
                if d_tag == DT_NEEDED:
                    needed.append(_read_cstr(strtab, d_val))
        elif sh_type == SHT_GNU_VERNEED:
            _section_slice(sh, "SHT_GNU_verneed")
            if sh_link >= len(sections):
                raise AssertionError(f"ELF64 SHT_GNU_verneed invalid sh_link={sh_link}")
            strtab = _section_slice(sections[sh_link], "SHT_GNU_verneed.dynstr")
            pos = sh_offset
            section_end = sh_offset + sh_size
            count = sh_info
            if count == 0 and sh_size > 0:
                raise AssertionError("ELF64 SHT_GNU_verneed has non-zero size with sh_info == 0")
            for idx in range(count):
                if pos + 16 > section_end:
                    raise AssertionError(
                        f"ELF64 SHT_GNU_verneed truncated at entry {idx} (offset {pos} > {section_end})"
                    )
                _, vn_cnt, vn_file, vn_aux, vn_next = struct.unpack_from("<HHIII", data, pos)
                lib_name = _read_cstr(strtab, vn_file)
                if vn_cnt > 0 and vn_aux == 0:
                    raise AssertionError(f"ELF64 Elf64_Verneed for {lib_name!r} has vn_cnt={vn_cnt} with vn_aux=0")
                apos = pos + vn_aux
                for a_idx in range(vn_cnt):
                    if apos + 16 > section_end:
                        raise AssertionError(
                            f"ELF64 Elf64_Vernaux truncated at entry {a_idx} for {lib_name!r} "
                            f"(offset {apos} > {section_end})"
                        )
                    _, _, _, vna_name, vna_next = struct.unpack_from("<IHHII", data, apos)
                    verneeds.append((lib_name, _read_cstr(strtab, vna_name)))
                    if a_idx + 1 < vn_cnt:
                        if vna_next == 0:
                            raise AssertionError(
                                f"ELF64 Elf64_Vernaux terminated early ({a_idx + 1}/{vn_cnt}) for {lib_name!r}"
                            )
                        apos += vna_next
                if idx + 1 < count:
                    if vn_next == 0:
                        raise AssertionError(f"ELF64 Elf64_Verneed terminated early ({idx + 1}/{count})")
                    pos += vn_next

    return {
        "e_type": e_type,
        "machine": e_machine,
        "has_dynamic": has_dynamic,
        "needed": needed,
        "verneeds": verneeds,
    }


def verify_elf64_binary(
    data: bytes,
    *,
    expected_machine: int,
    max_glibc: tuple[int, int],
    max_gcc: tuple[int, int, int] = MANYLINUX_2_17_MAX_GCC,
    context: str = "libjcube_arrow_ipc.so",
) -> dict[str, Any]:
    """Verify an ELF64 shared library satisfies PEP 599 ``manylinux`` portability constraints."""
    abi = parse_elf64_abi(data)
    if abi["e_type"] != ET_DYN:
        raise AssertionError(f"{context}: ELF e_type={abi['e_type']} != ET_DYN ({ET_DYN})")
    if not abi["has_dynamic"]:
        raise AssertionError(f"{context}: ELF binary missing SHT_DYNAMIC section")
    if abi["machine"] != expected_machine:
        raise AssertionError(f"{context}: ELF e_machine={abi['machine']} != expected {expected_machine}")

    all_libs = set(abi["needed"]) | {lib_name for lib_name, _ in abi["verneeds"]}
    disallowed_libs = sorted(lib for lib in all_libs if lib not in MANYLINUX_2_17_ALLOWED_LIBS)
    if disallowed_libs:
        raise AssertionError(
            f"{context}: disallowed shared library dependencies for manylinux_{max_glibc[0]}_{max_glibc[1]}: "
            f"{disallowed_libs}"
        )

    glibc_ceiling = (max_glibc[0], max_glibc[1], 0)
    bad_versions: list[str] = []
    for lib_name, ver_label in abi["verneeds"]:
        if ver_label == "GLIBC_PRIVATE":
            bad_versions.append(f"{lib_name}:{ver_label} (private glibc symbol forbidden)")
        elif ver_label.startswith("GLIBC_"):
            parsed = _parse_version_3tuple(ver_label.removeprefix("GLIBC_"))
            if parsed is None or parsed > glibc_ceiling:
                bad_versions.append(f"{lib_name}:{ver_label} (> GLIBC_{max_glibc[0]}.{max_glibc[1]})")
        elif ver_label.startswith("GCC_"):
            parsed = _parse_version_3tuple(ver_label.removeprefix("GCC_"))
            if parsed is None or parsed > max_gcc:
                bad_versions.append(f"{lib_name}:{ver_label} (> GCC_{'.'.join(str(x) for x in max_gcc)})")

    if bad_versions:
        raise AssertionError(
            f"{context}: ELF symbol versions exceed manylinux_{max_glibc[0]}_{max_glibc[1]} ceiling: "
            f"{', '.join(sorted(set(bad_versions)))}. "
            "Build via `cargo zigbuild` (without `--native-only`) to pin glibc 2.17."
        )
    return abi


def _decode_macos_packed_version(packed: int) -> tuple[int, int, int]:
    return ((packed >> 16) & 0xFFFF, (packed >> 8) & 0xFF, packed & 0xFF)


def parse_macho64_abi(data: bytes) -> dict[str, Any]:
    """Parse Mach-O 64-bit little-endian header, minos/platform, and linked dylibs (fail-closed)."""
    if len(data) < 32:
        raise AssertionError("Binary too short to be a Mach-O 64-bit library")
    magic, cputype, _, filetype, ncmds, sizeofcmds, _, _ = struct.unpack_from("<IiiIIIII", data, 0)
    if magic != MH_MAGIC_64:
        raise AssertionError(f"Expected 64-bit little-endian Mach-O magic 0x{MH_MAGIC_64:x}, got 0x{magic:x}")
    if 32 + sizeofcmds > len(data):
        raise AssertionError("Mach-O load commands exceed binary length")

    offset = 32
    end = 32 + sizeofcmds
    minos: tuple[int, int, int] | None = None
    build_platform: int | None = None
    dylibs: list[str] = []

    for idx in range(ncmds):
        if offset + 8 > end:
            raise AssertionError(f"Mach-O load command {idx}/{ncmds} truncated at offset {offset}")
        cmd, cmdsize = struct.unpack_from("<II", data, offset)
        if cmdsize < 8 or offset + cmdsize > end:
            raise AssertionError(f"Malformed Mach-O load command size {cmdsize} at offset {offset}")
        if cmd == LC_VERSION_MIN_MACOSX:
            if cmdsize < 16:
                raise AssertionError(f"Truncated LC_VERSION_MIN_MACOSX (cmdsize={cmdsize})")
            version = struct.unpack_from("<I", data, offset + 8)[0]
            minos = _decode_macos_packed_version(version)
            build_platform = PLATFORM_MACOS
        elif cmd == LC_BUILD_VERSION:
            if cmdsize < 24:
                raise AssertionError(f"Truncated LC_BUILD_VERSION (cmdsize={cmdsize})")
            build_platform, version = struct.unpack_from("<II", data, offset + 8)
            minos = _decode_macos_packed_version(version)
        elif cmd in MACHO_DYLIB_CMDS:
            if cmdsize < 24:
                raise AssertionError(f"Truncated Mach-O dylib load command 0x{cmd:x} (cmdsize={cmdsize})")
            str_off = struct.unpack_from("<I", data, offset + 8)[0]
            if str_off < 24 or str_off >= cmdsize:
                raise AssertionError(f"Invalid Mach-O dylib name offset {str_off} (cmdsize={cmdsize})")
            raw_slice = data[offset + str_off : offset + cmdsize]
            nul = raw_slice.find(b"\x00")
            if nul < 0:
                raise AssertionError(f"Unterminated Mach-O dylib path in load command {idx}")
            dylibs.append(raw_slice[:nul].decode("utf-8", "replace"))
        offset += cmdsize

    return {
        "cputype": cputype,
        "filetype": filetype,
        "platform": build_platform,
        "minos": minos,
        "dylibs": dylibs,
    }


def verify_macho64_binary(
    data: bytes,
    *,
    expected_cputype: int,
    max_macos: tuple[int, int],
    context: str = "libjcube_arrow_ipc.dylib",
) -> dict[str, Any]:
    """Verify a Mach-O 64-bit dylib matches MH_DYLIB, CPU arch, minos ceiling, and system-only dylibs."""
    abi = parse_macho64_abi(data)
    if abi["filetype"] != MH_DYLIB:
        raise AssertionError(f"{context}: Mach-O filetype={abi['filetype']} != MH_DYLIB ({MH_DYLIB})")
    if abi["cputype"] != expected_cputype:
        raise AssertionError(f"{context}: Mach-O cputype=0x{abi['cputype']:x} != expected 0x{expected_cputype:x}")
    if abi["platform"] != PLATFORM_MACOS:
        raise AssertionError(f"{context}: Mach-O platform={abi['platform']} != PLATFORM_MACOS ({PLATFORM_MACOS})")
    minos = abi["minos"]
    if minos is None:
        raise AssertionError(f"{context}: Mach-O missing LC_BUILD_VERSION / LC_VERSION_MIN_MACOSX")
    if minos > (max_macos[0], max_macos[1], 0):
        raise AssertionError(
            f"{context}: Mach-O minos {minos[0]}.{minos[1]}.{minos[2]} exceeds "
            f"declared macosx_{max_macos[0]}_{max_macos[1]} wheel tag"
        )
    disallowed = sorted(d for d in abi["dylibs"] if not d.startswith(MACOS_ALLOWED_DYLIB_PREFIXES))
    if disallowed:
        raise AssertionError(f"{context}: non-system Mach-O dylib dependencies: {disallowed}")
    return abi


def parse_pe32plus_abi(data: bytes) -> dict[str, Any]:
    """Parse Windows PE32+ COFF header, DLL flag, optional magic, and Import Directory DLL names."""
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise AssertionError("Binary is not a Windows PE DLL (missing MZ header)")
    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    coff_off = e_lfanew + 4
    if coff_off + 20 > len(data) or data[e_lfanew:coff_off] != b"PE\x00\x00":
        raise AssertionError("Binary missing PE\\0\\0 signature")

    machine, num_sections, _, _, _, size_of_opt, characteristics = struct.unpack_from("<HHIIIHH", data, coff_off)
    opt_off = coff_off + 20
    if size_of_opt < 112 or opt_off + size_of_opt > len(data):
        raise AssertionError(f"PE32+ optional header truncated or too small (SizeOfOptionalHeader={size_of_opt})")

    opt_magic = struct.unpack_from("<H", data, opt_off)[0]
    if opt_magic != PE32_PLUS_MAGIC:
        return {
            "machine": machine,
            "characteristics": characteristics,
            "opt_magic": opt_magic,
            "imports": [],
        }

    num_rva_and_sizes = struct.unpack_from("<I", data, opt_off + 108)[0]
    sec_off = opt_off + size_of_opt
    if sec_off + num_sections * 40 > len(data):
        raise AssertionError("PE32+ section table exceeds binary length")

    sections: list[tuple[int, int, int, int]] = []
    for idx in range(num_sections):
        off = sec_off + idx * 40
        _, virt_size, virt_addr, raw_size, raw_ptr = struct.unpack_from("<8sIIII", data, off)
        sections.append((virt_addr, virt_size, raw_ptr, raw_size))

    def _rva_to_offset(rva: int) -> int:
        for virt_addr, virt_size, raw_ptr, raw_size in sections:
            span = max(virt_size, raw_size)
            if virt_addr <= rva < virt_addr + span:
                delta = rva - virt_addr
                if delta >= raw_size or raw_ptr + delta >= len(data):
                    raise AssertionError(f"PE32+ RVA 0x{rva:x} maps outside raw section data")
                return raw_ptr + delta
        raise AssertionError(f"PE32+ RVA 0x{rva:x} does not fall inside any section")

    imports: list[str] = []
    if num_rva_and_sizes >= 2 and size_of_opt >= 128:
        import_rva, import_size = struct.unpack_from("<II", data, opt_off + 120)
        if import_rva != 0 and import_size != 0:
            desc_off = _rva_to_offset(import_rva)
            max_descs = max(1, import_size // 20) + 1
            for _ in range(max_descs):
                if desc_off + 20 > len(data):
                    raise AssertionError("PE32+ Import Directory descriptor truncated")
                oft, ts, fwd, name_rva, ft = struct.unpack_from("<IIIII", data, desc_off)
                if oft == 0 and ts == 0 and fwd == 0 and name_rva == 0 and ft == 0:
                    break
                if name_rva == 0:
                    raise AssertionError("PE32+ Import Directory descriptor has null Name RVA")
                imports.append(_read_cstr(data, _rva_to_offset(name_rva)))
                desc_off += 20

    return {
        "machine": machine,
        "characteristics": characteristics,
        "opt_magic": opt_magic,
        "imports": imports,
    }


def verify_pe32plus_binary(
    data: bytes,
    *,
    expected_machine: int = IMAGE_FILE_MACHINE_AMD64,
    context: str = "jcube_arrow_ipc.dll",
) -> dict[str, Any]:
    """Verify a Windows DLL is a PE32+ AMD64 DLL importing only Windows system / UCRT DLLs."""
    abi = parse_pe32plus_abi(data)
    if abi["machine"] != expected_machine:
        raise AssertionError(f"{context}: PE machine=0x{abi['machine']:x} != expected 0x{expected_machine:x}")
    if abi["opt_magic"] != PE32_PLUS_MAGIC:
        raise AssertionError(f"{context}: PE optional header magic=0x{abi['opt_magic']:x} != 0x{PE32_PLUS_MAGIC:x}")
    if (abi["characteristics"] & IMAGE_FILE_DLL) == 0:
        raise AssertionError(f"{context}: PE missing IMAGE_FILE_DLL characteristic (0x{abi['characteristics']:x})")

    disallowed: list[str] = []
    for dll in abi["imports"]:
        low = dll.lower()
        if low in WINDOWS_ALLOWED_SYSTEM_DLLS or low.startswith(WINDOWS_ALLOWED_DLL_PREFIXES):
            continue
        disallowed.append(dll)
    if disallowed:
        raise AssertionError(
            f"{context}: non-system Windows DLL imports (e.g. dynamic MinGW runtime) forbidden: {sorted(disallowed)}"
        )
    return abi


def verify_native_binary(data: bytes, target: WheelTarget, *, context: str | None = None) -> dict[str, Any]:
    """Dispatch binary ABI verification for ``target``."""
    label = context or f"{target.name}:{target.lib_filename}"
    if target.binary_format == "elf64":
        assert target.max_glibc is not None
        return verify_elf64_binary(
            data,
            expected_machine=target.expected_machine,
            max_glibc=target.max_glibc,
            context=label,
        )
    if target.binary_format == "macho64":
        assert target.max_macos is not None
        return verify_macho64_binary(
            data,
            expected_cputype=target.expected_machine,
            max_macos=target.max_macos,
            context=label,
        )
    if target.binary_format == "pe32+":
        return verify_pe32plus_binary(data, expected_machine=target.expected_machine, context=label)
    raise AssertionError(f"Unsupported binary format {target.binary_format!r}")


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


def infer_wheel_target(wheel_path: Path) -> WheelTarget | None:
    """Infer ``WheelTarget`` from a wheel filename, or return ``None`` for ``py3-none-any``."""
    match = _WHEEL_FILENAME_RE.match(wheel_path.name)
    if match is None:
        raise AssertionError(f"Unexpected wheel filename format: {wheel_path.name}")
    plat = match.group("platform")
    if plat == "any":
        return None
    if plat not in TARGETS_BY_PLATFORM:
        raise AssertionError(f"Unknown wheel platform tag {plat!r} in {wheel_path.name}")
    return TARGETS_BY_PLATFORM[plat]


def verify_wheel(
    wheel_path: Path,
    expected_lib: str | None = None,
    *,
    target: WheelTarget | None = None,
    expected_version: str | None = None,
) -> None:
    """Verify INV-011 boundaries, PEP 427 RECORD hashes, METADATA/WHEEL tags, and native binary ABI."""
    m_ver = _WHEEL_FILENAME_RE.match(wheel_path.name)
    if m_ver is None:
        raise AssertionError(f"Unexpected wheel filename format: {wheel_path.name}")
    file_version = m_ver.group("version")

    inferred_target = target if target is not None else infer_wheel_target(wheel_path)
    if expected_lib is None and inferred_target is not None:
        expected_lib = inferred_target.lib_filename

    if expected_version is not None:
        norm_expected = normalize_expected_version(expected_version)
        if file_version != norm_expected:
            raise AssertionError(
                f"{wheel_path.name}: version {file_version!r} does not match expected {norm_expected!r}"
            )

    expected_py = {p.name for p in (REPO_ROOT / "event_jepa_cube").glob("*.py")}
    with zipfile.ZipFile(wheel_path, "r") as zf:
        raw_names = zf.namelist()
        names = set(raw_names)
        if len(raw_names) != len(names):
            raise AssertionError(f"{wheel_path.name} contains duplicate ZIP archive entries")

        # INV-011: Strict package boundary — only event_jepa_cube/* and *.dist-info/*
        bad_entries = sorted(
            n
            for n in names
            if not (n.startswith("event_jepa_cube/") or re.match(r"^event_jepa_cube-[^/]+\.dist-info/", n))
        )
        if bad_entries:
            raise AssertionError(f"{wheel_path.name} violates INV-011 package boundary: {bad_entries[:10]}")

        wheel_py = {
            n.removeprefix("event_jepa_cube/") for n in names if n.startswith("event_jepa_cube/") and n.endswith(".py")
        }
        missing_py = expected_py - wheel_py
        if missing_py:
            raise AssertionError(f"{wheel_path.name} missing Python modules: {sorted(missing_py)}")

        native_entries = sorted(n for n in names if n.endswith(NATIVE_LIB_SUFFIXES))
        if expected_lib is None:
            if native_entries:
                raise AssertionError(
                    f"Pure wheel {wheel_path.name} must not contain native libraries: {native_entries}"
                )
        else:
            lib_member = f"event_jepa_cube/{expected_lib}"
            if native_entries != [lib_member]:
                raise AssertionError(
                    f"{wheel_path.name} expected native library [{lib_member}], found {native_entries}"
                )
            if inferred_target is not None:
                verify_native_binary(
                    zf.read(lib_member),
                    inferred_target,
                    context=f"{wheel_path.name}!{lib_member}",
                )

        # Verify METADATA Version matches filename version
        meta_files = [n for n in names if n.endswith(".dist-info/METADATA")]
        if len(meta_files) != 1:
            raise AssertionError(f"{wheel_path.name} expected 1 METADATA file, found {meta_files}")
        meta_text = zf.read(meta_files[0]).decode("utf-8")
        meta_ver_match = re.search(r"^Version:\s*(.+)$", meta_text, re.MULTILINE)
        if meta_ver_match is None or meta_ver_match.group(1).strip() != file_version:
            raise AssertionError(f"{wheel_path.name} METADATA Version does not match filename version {file_version!r}")

        # Verify WHEEL metadata tags match pure vs platform contract
        wheel_meta_files = [n for n in names if n.endswith(".dist-info/WHEEL")]
        if len(wheel_meta_files) != 1:
            raise AssertionError(f"{wheel_path.name} expected 1 WHEEL file, found {wheel_meta_files}")
        wheel_meta_lines = zf.read(wheel_meta_files[0]).decode("utf-8").splitlines()
        expected_purelib = "Root-Is-Purelib: true" if inferred_target is None else "Root-Is-Purelib: false"
        expected_tag = (
            "Tag: py3-none-any" if inferred_target is None else f"Tag: py3-none-{inferred_target.wheel_platform}"
        )
        if expected_purelib not in wheel_meta_lines:
            raise AssertionError(f"{wheel_path.name} missing {expected_purelib!r} in WHEEL metadata")
        if expected_tag not in wheel_meta_lines:
            raise AssertionError(f"{wheel_path.name} missing {expected_tag!r} in WHEEL metadata")

        # Verify PEP 427 RECORD completeness, sizes, and SHA-256 digests
        record_files = [n for n in names if n.endswith(".dist-info/RECORD")]
        if len(record_files) != 1:
            raise AssertionError(f"{wheel_path.name} expected 1 RECORD file, found {record_files}")
        record_file = record_files[0]
        record_text = zf.read(record_file).decode("utf-8")
        recorded_members: set[str] = set()
        for row in csv.reader(io.StringIO(record_text)):
            if not row:
                continue
            member, digest, size_str = row
            recorded_members.add(member)
            if member == record_file:
                continue
            if member not in names:
                raise AssertionError(f"{wheel_path.name} RECORD references missing member {member}")
            data = zf.read(member)
            if str(len(data)) != size_str:
                raise AssertionError(f"Size mismatch for {member} in {wheel_path.name}")
            if _record_hash(data) != digest:
                raise AssertionError(f"Hash mismatch for {member} in {wheel_path.name}")
        unrecorded = sorted(names - recorded_members)
        if unrecorded:
            raise AssertionError(f"{wheel_path.name} has files omitted from RECORD: {unrecorded[:10]}")


def verify_sdist(sdist_path: Path, *, expected_version: str | None = None) -> None:
    """Verify source distribution (``.tar.gz``) honors ``INV-011`` and includes core sources."""
    match = _SDIST_FILENAME_RE.match(sdist_path.name)
    if match is None:
        raise AssertionError(f"Unexpected sdist filename format: {sdist_path.name}")
    if expected_version is not None:
        norm_expected = normalize_expected_version(expected_version)
        if match.group("version") != norm_expected:
            raise AssertionError(
                f"{sdist_path.name}: version {match.group('version')!r} does not match expected {norm_expected!r}"
            )

    with tarfile.open(sdist_path, "r:gz") as tf:
        members = [m.name.lstrip("./") for m in tf.getmembers() if m.isfile()]
    if not members:
        raise AssertionError(f"Empty sdist archive: {sdist_path.name}")

    rel_paths = [m.split("/", 1)[1] if "/" in m else m for m in members]
    bad = sorted(p for p in rel_paths if p.startswith(FORBIDDEN_ARCHIVE_PREFIXES) or p.endswith(NATIVE_LIB_SUFFIXES))
    if bad:
        raise AssertionError(f"{sdist_path.name} violates INV-011 sdist boundary: {bad[:10]}")
    if "pyproject.toml" not in rel_paths or "event_jepa_cube/__init__.py" not in rel_paths:
        raise AssertionError(f"{sdist_path.name} missing core package files (pyproject.toml / __init__.py)")


def write_sha256sums(paths: list[Path], out_path: Path) -> Path:
    """Write deterministic ``SHA256SUMS.txt`` sorted by filename."""
    lines: list[str] = []
    for path in sorted(paths, key=lambda p: p.name):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.name}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def extract_changelog_section(tag_or_version: str, changelog_path: Path = CHANGELOG_PATH) -> str:
    """Extract the exact Keep a Changelog section body for ``tag_or_version``."""
    version = tag_or_version.strip().removeprefix("v")
    if not version:
        raise ValueError("Version/tag must be non-empty")
    text = changelog_path.read_text(encoding="utf-8")
    header_re = re.compile(rf"^##\s+\[{re.escape(version)}\](?:\s*-\s*.*)?$", re.MULTILINE)
    match = header_re.search(text)
    if match is None:
        raise ValueError(f"Version [{version}] not found in {changelog_path}")
    rest = text[match.end() :]
    next_boundary = re.search(r"^(?:##\s+\[|\[[^\]]+\]:\s+https?://)", rest, re.MULTILINE)
    section = rest[: next_boundary.start()] if next_boundary is not None else rest
    body = section.strip()
    if not body:
        raise ValueError(f"Changelog section for [{version}] is empty in {changelog_path}")
    return body


def verify_artifacts(
    paths: list[Path],
    *,
    expected_version: str | None = None,
    checksums_out: Path | None = None,
) -> list[Path]:
    """Audit a list of ``.whl`` and ``.tar.gz`` artifacts and optionally write SHA256SUMS."""
    verified: list[Path] = []
    for path in sorted(paths, key=lambda p: p.name):
        if not path.is_file():
            raise FileNotFoundError(f"Artifact not found: {path}")
        if path.suffix == ".whl":
            verify_wheel(path, expected_version=expected_version)
            print(f"Verified wheel: {path.name}", flush=True)
            verified.append(path)
        elif path.name.endswith(".tar.gz"):
            verify_sdist(path, expected_version=expected_version)
            print(f"Verified sdist: {path.name}", flush=True)
            verified.append(path)
        else:
            raise AssertionError(f"Unsupported artifact for --verify-only: {path.name}")

    if not verified:
        raise AssertionError("No artifacts passed to --verify-only")
    if checksums_out is not None:
        write_sha256sums(verified, checksums_out)
        print(f"Wrote checksums: {checksums_out}", flush=True)
    return verified


def smoke_test_wheel(wheel_path: Path) -> None:
    """Install a built platform wheel into an isolated bare venv and verify zero-torch + Rust C ABI."""
    if not wheel_path.is_file():
        raise FileNotFoundError(f"Wheel not found for smoke test: {wheel_path}")
    wheel_abs = wheel_path.resolve()
    with tempfile.TemporaryDirectory(prefix="jcube-wheel-smoke-") as td:
        venv_dir = Path(td) / "venv"
        is_windows = platform.system().lower() == "windows"
        py_bin = venv_dir / "Scripts" / "python.exe" if is_windows else venv_dir / "bin" / "python"

        uv_bin = shutil.which("uv")
        if uv_bin is not None:
            run([uv_bin, "venv", "--python", sys.executable, str(venv_dir)], cwd=Path(td))
            run([uv_bin, "pip", "install", "--python", str(py_bin), "--quiet", str(wheel_abs)], cwd=Path(td))
        else:
            venv.create(venv_dir, with_pip=False, symlinks=not is_windows)
            run(
                [sys.executable, "-m", "pip", "--python", str(py_bin), "install", "--quiet", str(wheel_abs)],
                cwd=Path(td),
            )

        required_syms = repr(REQUIRED_DISTILL_C_SYMBOLS)
        smoke_code = (
            "import math, pathlib, sys\n"
            "import pyarrow as pa\n"
            "import event_jepa_cube as jc\n"
            "from event_jepa_cube.arrow_ipc import backend_info, has_rust_arrow_ipc\n"
            "from event_jepa_cube.native_graph import _graph_lib, column_signature\n"
            "assert 'torch' not in sys.modules, 'INV-002 violation: torch eagerly loaded'\n"
            "assert has_rust_arrow_ipc(), f'Rust Arrow IPC backend did not load: {backend_info()}'\n"
            "info = backend_info()\n"
            "raw_lib_path = info.get('rust_library_path')\n"
            "assert raw_lib_path, f'Missing rust_library_path in backend_info(): {info}'\n"
            "lib_path = pathlib.Path(raw_lib_path).resolve()\n"
            "pkg_dir = pathlib.Path(jc.__file__).resolve().parent\n"
            "assert lib_path.parent == pkg_dir, f'Expected wheel-bundled lib in {pkg_dir}, got {lib_path}'\n"
            "lib = _graph_lib()\n"
            "assert lib is not None, 'Rust graph ABI v1 library missing'\n"
            f"for sym in {required_syms}:\n"
            "    assert hasattr(lib, sym), f'Missing exported Rust C-ABI symbol {sym}'\n"
            "sig = column_signature(pa.array([1.0, 2.0, 3.0, 4.0]))\n"
            "assert isinstance(sig, list) and len(sig) == 12 and all(math.isfinite(x) for x in sig), (\n"
            "    f'Unexpected column_signature: {sig}'\n"
            ")\n"
            "print('Wheel runtime smoke OK:', jc.__version__, info, 'sig_len=', len(sig))\n"
        )
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"JCUBE_RUST_LIB_PATH", "JCUBE_NO_RUST", "JCUBE_AUTO_BUILD_RUST", "PYTHONPATH"}
        }
        run([str(py_bin), "-c", smoke_code], cwd=Path(td), env=clean_env)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
        help="Use `cargo build` instead of `cargo zigbuild` (only valid if host ABI matches wheel tag)",
    )
    parser.add_argument(
        "--verify-only",
        nargs="+",
        type=Path,
        default=None,
        help="Audit existing .whl and .tar.gz files without building",
    )
    parser.add_argument(
        "--expected-version",
        type=str,
        default=None,
        help="Assert all audited artifacts match this exact version (e.g. 0.7.1)",
    )
    parser.add_argument(
        "--write-checksums",
        type=Path,
        default=None,
        help="Write SHA256SUMS.txt for verified artifacts",
    )
    parser.add_argument(
        "--extract-release-notes",
        type=str,
        default=None,
        help="Extract CHANGELOG.md section for a version/tag (e.g. v0.7.1) and exit",
    )
    parser.add_argument(
        "--notes-out",
        type=Path,
        default=None,
        help="Optional output path when using --extract-release-notes",
    )
    parser.add_argument(
        "--smoke-wheel",
        type=Path,
        default=None,
        help="Install the given wheel into an isolated venv and verify zero-torch + Rust C-ABI loading",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.smoke_wheel is not None:
        smoke_test_wheel(args.smoke_wheel)
        return 0

    if args.extract_release_notes is not None:
        notes = extract_changelog_section(args.extract_release_notes)
        if args.notes_out is not None:
            args.notes_out.write_text(notes + "\n", encoding="utf-8")
        else:
            print(notes)
        return 0

    if args.verify_only is not None:
        verify_artifacts(
            args.verify_only,
            expected_version=args.expected_version,
            checksums_out=args.write_checksums,
        )
        return 0

    selected: list[WheelTarget] = []
    for name in args.targets:
        resolved = host_target_name() if name == "host" else name
        if resolved not in TARGETS:
            raise SystemExit(f"Unknown target {name!r}. Choose from: {', '.join(TARGETS.keys())}, host")
        if TARGETS[resolved] not in selected:
            selected.append(TARGETS[resolved])

    base_wheel, sdist = build_base_distributions(args.out_dir)
    verify_wheel(base_wheel, expected_version=args.expected_version)
    verify_sdist(sdist, expected_version=args.expected_version)
    print(f"Verified base wheel: {base_wheel.name}")
    print(f"Verified sdist: {sdist.name}")

    built_artifacts: list[Path] = [base_wheel, sdist]
    for target in selected:
        lib_path = build_rust_lib(target, native_only=args.native_only)
        wheel = repack_platform_wheel(base_wheel, lib_path, target, args.out_dir)
        verify_wheel(wheel, expected_lib=target.lib_filename, target=target, expected_version=args.expected_version)
        size_mb = wheel.stat().st_size / (1024 * 1024)
        print(f"Verified platform wheel: {wheel.name} ({size_mb:.2f} MiB)")
        built_artifacts.append(wheel)

    if args.write_checksums is not None:
        write_sha256sums(built_artifacts, args.write_checksums)
        print(f"Wrote checksums: {args.write_checksums}")

    print("\nBuilt artifacts:")
    for item in sorted(built_artifacts, key=lambda p: p.name):
        size_mb = item.stat().st_size / (1024 * 1024)
        print(f"  - {item.name} ({size_mb:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

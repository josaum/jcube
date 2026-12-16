"""Unit tests for multi-target wheel packaging, ELF/Mach-O/PE ABI checks, and release helpers (TD-011)."""

from __future__ import annotations

import csv
import importlib.util
import io
import os
import re
import struct
import sys
import tarfile
import types
import zipfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_WHEELS_PATH = REPO_ROOT / "scripts" / "build_wheels.py"
WHEELS_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "wheels.yml"


def _load_build_wheels() -> Any:
    spec = importlib.util.spec_from_file_location("jcube_build_wheels", BUILD_WHEELS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bw = _load_build_wheels()


def _build_synthetic_elf64(
    *,
    e_machine: int,
    needed: list[str],
    verneeds: list[tuple[str, list[str]]],
    e_type: int = bw.ET_DYN,
    include_dynamic: bool = True,
) -> bytes:
    """Construct a minimal valid little-endian ELF64 with .dynstr, .dynamic, and .gnu.version_r."""
    strtab = bytearray(b"\x00")
    offsets: dict[str, int] = {}

    def intern(text: str) -> int:
        if text not in offsets:
            offsets[text] = len(strtab)
            strtab.extend(text.encode("ascii") + b"\x00")
        return offsets[text]

    for lib in needed:
        intern(lib)
    for lib, vers in verneeds:
        intern(lib)
        for ver in vers:
            intern(ver)

    dyn_bytes = bytearray()
    for lib in needed:
        dyn_bytes.extend(struct.pack("<qQ", bw.DT_NEEDED, intern(lib)))
    dyn_bytes.extend(struct.pack("<qQ", bw.DT_NULL, 0))

    verneed_bytes = bytearray()
    for idx, (lib, vers) in enumerate(verneeds):
        block = bytearray()
        aux_len = 16 * len(vers)
        vn_next = (16 + aux_len) if idx + 1 < len(verneeds) else 0
        block.extend(struct.pack("<HHIII", 1, len(vers), intern(lib), 16 if vers else 0, vn_next))
        for v_idx, ver in enumerate(vers):
            vna_next = 16 if v_idx + 1 < len(vers) else 0
            block.extend(struct.pack("<IHHII", 0, 0, v_idx + 2, intern(ver), vna_next))
        verneed_bytes.extend(block)

    dynstr_off = 64
    dynamic_off = dynstr_off + len(strtab)
    verneed_off = dynamic_off + len(dyn_bytes)
    shoff = verneed_off + len(verneed_bytes)

    sh_entries = [
        struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        struct.pack("<IIQQQQIIQQ", 0, 3, 0, 0, dynstr_off, len(strtab), 0, 0, 1, 0),
    ]
    if include_dynamic:
        sh_entries.append(struct.pack("<IIQQQQIIQQ", 0, bw.SHT_DYNAMIC, 0, 0, dynamic_off, len(dyn_bytes), 1, 0, 8, 16))
    if verneeds:
        sh_entries.append(
            struct.pack(
                "<IIQQQQIIQQ",
                0,
                bw.SHT_GNU_VERNEED,
                0,
                0,
                verneed_off,
                len(verneed_bytes),
                1,
                len(verneeds),
                8,
                0,
            )
        )

    ehdr = bytearray(64)
    ehdr[0:4] = bw.ELF_MAGIC
    ehdr[4] = bw.ELFCLASS64
    ehdr[5] = bw.ELFDATA2LSB
    ehdr[6] = 1
    struct.pack_into("<HHIQQQIHHHHHH", ehdr, 16, e_type, e_machine, 1, 0, 0, shoff, 0, 64, 0, 0, 64, len(sh_entries), 0)
    return bytes(ehdr) + bytes(strtab) + bytes(dyn_bytes) + bytes(verneed_bytes) + b"".join(sh_entries)


def _pack_macos_version(major: int, minor: int, patch: int = 0) -> int:
    return ((major & 0xFFFF) << 16) | ((minor & 0xFF) << 8) | (patch & 0xFF)


def _build_synthetic_macho64(
    *,
    cputype: int,
    minos: tuple[int, int, int],
    dylibs: list[str],
    use_build_version: bool = True,
    filetype: int = bw.MH_DYLIB,
    platform_id: int = bw.PLATFORM_MACOS,
    dylib_cmd: int = bw.LC_LOAD_DYLIB,
) -> bytes:
    """Construct a minimal valid 64-bit little-endian Mach-O header with load commands."""
    cmds = bytearray()
    ncmds = 0

    if use_build_version:
        cmds.extend(struct.pack("<IIIIII", bw.LC_BUILD_VERSION, 24, platform_id, _pack_macos_version(*minos), 0, 0))
    else:
        cmds.extend(struct.pack("<IIII", bw.LC_VERSION_MIN_MACOSX, 16, _pack_macos_version(*minos), 0))
    ncmds += 1

    for path in dylibs:
        raw = path.encode("utf-8") + b"\x00"
        pad = (-len(raw)) % 8
        cmdsize = 24 + len(raw) + pad
        cmds.extend(struct.pack("<IIIIII", dylib_cmd, cmdsize, 24, 0, 0, 0))
        cmds.extend(raw + (b"\x00" * pad))
        ncmds += 1

    header = struct.pack("<IiiIIIII", bw.MH_MAGIC_64, cputype, 0, filetype, ncmds, len(cmds), 0, 0)
    return header + bytes(cmds)


def _build_synthetic_pe(
    *,
    machine: int = bw.IMAGE_FILE_MACHINE_AMD64,
    opt_magic: int = bw.PE32_PLUS_MAGIC,
    characteristics: int = bw.IMAGE_FILE_DLL | 0x0022,
    imports: list[str] | None = None,
    size_of_opt: int = 240,
) -> bytes:
    """Construct a minimal valid PE32+ DLL with optional Import Directory table."""
    e_lfanew = 0x80
    coff_off = e_lfanew + 4
    opt_off = coff_off + 20
    sec_off = opt_off + size_of_opt
    idata_raw_off = 0x400
    idata_rva = 0x2000

    import_names = imports if imports is not None else ["KERNEL32.dll", "api-ms-win-crt-runtime-l1-1-0.dll"]
    desc_table_size = 20 * (len(import_names) + 1)
    names_blob = bytearray()
    name_rvas: list[int] = []
    for dll in import_names:
        name_rvas.append(idata_rva + desc_table_size + len(names_blob))
        names_blob.extend(dll.encode("ascii") + b"\x00")

    idata = bytearray()
    for name_rva in name_rvas:
        idata.extend(struct.pack("<IIIII", 0, 0, 0, name_rva, 0))
    idata.extend(b"\x00" * 20)
    idata.extend(names_blob)

    total_len = max(idata_raw_off + len(idata) + 16, sec_off + 40)
    buf = bytearray(total_len)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, e_lfanew)
    buf[e_lfanew:coff_off] = b"PE\x00\x00"
    struct.pack_into("<HHIIIHH", buf, coff_off, machine, 1, 0, 0, 0, size_of_opt, characteristics)
    if size_of_opt >= 2:
        struct.pack_into("<H", buf, opt_off, opt_magic)
    if opt_magic == bw.PE32_PLUS_MAGIC and size_of_opt >= 128:
        struct.pack_into("<I", buf, opt_off + 108, 16)  # NumberOfRvaAndSizes
        if import_names:
            struct.pack_into("<II", buf, opt_off + 120, idata_rva, desc_table_size)
    # Single .idata section header
    struct.pack_into("<8sIIII", buf, sec_off, b".idata\x00\x00", len(idata), idata_rva, len(idata), idata_raw_off)
    buf[idata_raw_off : idata_raw_off + len(idata)] = idata
    return bytes(buf)


def _build_synthetic_pure_wheel(
    tmp_path: Path,
    version: str = "0.7.1",
    *,
    extra_entries: dict[str, bytes] | None = None,
    meta_version: str | None = None,
    wheel_tag: str = "py3-none-any",
    omit_py: set[str] | None = None,
) -> Path:
    """Create a valid minimal pure-Python wheel containing package .py modules."""
    whl = tmp_path / f"event_jepa_cube-{version}-py3-none-any.whl"
    dist_info = f"event_jepa_cube-{version}.dist-info"
    skip = omit_py or set()
    entries: list[tuple[str, bytes]] = []
    for py_file in sorted((REPO_ROOT / "event_jepa_cube").glob("*.py")):
        if py_file.name in skip:
            continue
        entries.append((f"event_jepa_cube/{py_file.name}", py_file.read_bytes()))
    entries.append(
        (
            f"{dist_info}/WHEEL",
            f"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: {wheel_tag}\n".encode(),
        )
    )
    mv = meta_version if meta_version is not None else version
    entries.append((f"{dist_info}/METADATA", f"Metadata-Version: 2.1\nName: event-jepa-cube\nVersion: {mv}\n".encode()))
    if extra_entries:
        for name, data in extra_entries.items():
            entries.append((name, data))

    record_name = f"{dist_info}/RECORD"
    rec_buf = io.StringIO()
    writer = csv.writer(rec_buf, lineterminator="\n")
    for name, data in entries:
        writer.writerow([name, bw._record_hash(data), str(len(data))])
    writer.writerow([record_name, "", ""])
    entries.append((record_name, rec_buf.getvalue().encode("utf-8")))

    with zipfile.ZipFile(whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return whl


def test_should_use_zigbuild_pins_linux_even_on_native_host() -> None:
    assert bw.should_use_zigbuild(bw.TARGETS["linux-x86_64"], host_target="linux-x86_64", native_only=False) is True
    assert bw.should_use_zigbuild(bw.TARGETS["linux-arm64"], host_target="linux-arm64", native_only=False) is True
    assert bw.should_use_zigbuild(bw.TARGETS["linux-x86_64"], host_target="linux-x86_64", native_only=True) is False
    assert bw.should_use_zigbuild(bw.TARGETS["win-amd64"], host_target="win-amd64", native_only=False) is False
    assert bw.should_use_zigbuild(bw.TARGETS["win-amd64"], host_target="macos-arm64", native_only=False) is True
    assert bw.should_use_zigbuild(bw.TARGETS["macos-arm64"], host_target="macos-arm64", native_only=False) is False
    assert bw.should_use_zigbuild(bw.TARGETS["macos-x86_64"], host_target="macos-arm64", native_only=False) is False


def test_build_rust_lib_env_wiring_and_wrapper_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[list[str], dict[str, str]]] = []
    target_root = tmp_path / "cargo-target"
    fake_zig_dir = tmp_path / "zig dir with spaces"
    fake_zig_dir.mkdir()
    fake_zig = fake_zig_dir / "zig"
    fake_zig.write_bytes(b"#!/bin/sh\n")

    def fake_run(cmd: list[str], cwd: Path = REPO_ROOT, env: dict[str, str] | None = None) -> None:
        assert env is not None
        captured.append((list(cmd), dict(env)))
        linker = env.get("CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER")
        if linker:
            p = Path(linker)
            assert p.is_file() and p.read_text(encoding="utf-8").startswith("#!/bin/sh\n")
        target_arg = cmd[cmd.index("--target") + 1].split(".")[0]
        lib_name = (
            "libjcube_arrow_ipc.dylib"
            if "apple" in target_arg
            else ("jcube_arrow_ipc.dll" if "windows" in target_arg else "libjcube_arrow_ipc.so")
        )
        out = target_root / target_arg / "release" / lib_name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"stub")

    monkeypatch.setenv("CARGO_TARGET_DIR", str(target_root))
    monkeypatch.setattr(bw, "run", fake_run)
    monkeypatch.setattr(bw, "resolve_zig_executable", lambda: str(fake_zig))
    monkeypatch.setattr(bw.shutil, "which", lambda name: f"/usr/bin/{name}")

    # macOS x86_64 pins MACOSX_DEPLOYMENT_TARGET=10.12 and passes --lib
    mac_out = bw.build_rust_lib(bw.TARGETS["macos-x86_64"])
    assert mac_out.is_file()
    mac_cmd, mac_env = captured[-1]
    assert mac_cmd[:4] == ["cargo", "build", "--release", "--locked"]
    assert "--lib" in mac_cmd
    assert mac_env["MACOSX_DEPLOYMENT_TARGET"] == "10.12"

    # Linux aarch64 uses cargo zigbuild --lib, injects zig dir into PATH, creates/cleans POSIX wrapper
    arm_out = bw.build_rust_lib(bw.TARGETS["linux-arm64"])
    assert arm_out.is_file()
    arm_cmd, arm_env = captured[-1]
    assert arm_cmd[:5] == ["cargo", "zigbuild", "--release", "--locked", "--lib"]
    assert "aarch64-unknown-linux-gnu.2.17" in arm_cmd
    assert str(fake_zig_dir) in arm_env["PATH"].split(os.pathsep)
    wrapper_path = Path(arm_env["CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER"])
    assert not wrapper_path.exists(), "temporary aarch64 linker wrapper was not cleaned up"


def test_verify_elf64_accepts_manylinux_2_17_and_rejects_drift_and_bypasses() -> None:
    good_x86 = _build_synthetic_elf64(
        e_machine=bw.EM_X86_64,
        needed=["libc.so.6", "libm.so.6", "libpthread.so.0", "libdl.so.2", "ld-linux-x86-64.so.2"],
        verneeds=[
            ("libc.so.6", ["GLIBC_2.2.5", "GLIBC_2.3.4", "GLIBC_2.14", "GLIBC_2.16", "GLIBC_2.17"]),
            ("libm.so.6", ["GLIBC_2.2.5"]),
            ("libgcc_s.so.1", ["GCC_3.0", "GCC_4.2.0"]),
        ],
    )
    abi = bw.verify_elf64_binary(good_x86, expected_machine=bw.EM_X86_64, max_glibc=(2, 17))
    assert abi["machine"] == bw.EM_X86_64

    good_arm = _build_synthetic_elf64(
        e_machine=bw.EM_AARCH64,
        needed=["libc.so.6", "libm.so.6", "libpthread.so.0", "libdl.so.2"],
        verneeds=[("libc.so.6", ["GLIBC_2.17"]), ("libm.so.6", ["GLIBC_2.17"])],
    )
    bw.verify_elf64_binary(good_arm, expected_machine=bw.EM_AARCH64, max_glibc=(2, 17))

    # TD-011 regression: Ubuntu 24.04 glibc 2.34 symbols MUST fail loudly
    bad_glibc = _build_synthetic_elf64(
        e_machine=bw.EM_X86_64,
        needed=["libc.so.6"],
        verneeds=[("libc.so.6", ["GLIBC_2.2.5", "GLIBC_2.18", "GLIBC_2.34"])],
    )
    with pytest.raises(AssertionError, match=r"GLIBC_2\.34"):
        bw.verify_elf64_binary(bad_glibc, expected_machine=bw.EM_X86_64, max_glibc=(2, 17))

    # Patch-level > 2.17.0, unparseable GLIBC_ABI_DT_RELR, GLIBC_PRIVATE, and GCC > 4.8.5 rejected
    for label, pattern in [
        ("GLIBC_2.17.1", r"GLIBC_2\.17\.1"),
        ("GLIBC_ABI_DT_RELR", r"GLIBC_ABI_DT_RELR"),
        ("GLIBC_PRIVATE", r"GLIBC_PRIVATE"),
        ("GCC_7.0.0", r"GCC_7\.0\.0"),
    ]:
        lib = "libgcc_s.so.1" if label.startswith("GCC_") else "libc.so.6"
        elf = _build_synthetic_elf64(e_machine=bw.EM_X86_64, needed=[lib], verneeds=[(lib, [label])])
        with pytest.raises(AssertionError, match=pattern):
            bw.verify_elf64_binary(elf, expected_machine=bw.EM_X86_64, max_glibc=(2, 17))

    # Non-PEP-599 DT_NEEDED and verneed library rejected
    bad_needed = _build_synthetic_elf64(
        e_machine=bw.EM_X86_64,
        needed=["libc.so.6", "libz.so.1"],
        verneeds=[("libc.so.6", ["GLIBC_2.17"])],
    )
    with pytest.raises(AssertionError, match=r"libz\.so\.1"):
        bw.verify_elf64_binary(bad_needed, expected_machine=bw.EM_X86_64, max_glibc=(2, 17))

    # Wrong e_type (ET_REL), missing SHT_DYNAMIC, and wrong e_machine rejected
    rel_elf = _build_synthetic_elf64(e_machine=bw.EM_X86_64, needed=[], verneeds=[], e_type=1)
    with pytest.raises(AssertionError, match="ET_DYN"):
        bw.verify_elf64_binary(rel_elf, expected_machine=bw.EM_X86_64, max_glibc=(2, 17))

    no_dyn = _build_synthetic_elf64(e_machine=bw.EM_X86_64, needed=[], verneeds=[], include_dynamic=False)
    with pytest.raises(AssertionError, match="SHT_DYNAMIC"):
        bw.verify_elf64_binary(no_dyn, expected_machine=bw.EM_X86_64, max_glibc=(2, 17))

    with pytest.raises(AssertionError, match="e_machine"):
        bw.verify_elf64_binary(good_x86, expected_machine=bw.EM_AARCH64, max_glibc=(2, 17))

    # Fail-closed on truncated ELF section headers / data
    with pytest.raises(AssertionError, match="exceeds binary length"):
        bw.verify_elf64_binary(good_x86[:-8], expected_machine=bw.EM_X86_64, max_glibc=(2, 17))


def test_verify_macho64_and_pe32plus_abi_and_import_guards() -> None:
    good_arm = _build_synthetic_macho64(
        cputype=bw.CPU_TYPE_ARM64,
        minos=(11, 0, 0),
        dylibs=["/usr/lib/libSystem.B.dylib", "/usr/lib/libiconv.2.dylib"],
        use_build_version=True,
    )
    bw.verify_macho64_binary(good_arm, expected_cputype=bw.CPU_TYPE_ARM64, max_macos=(11, 0))

    good_x86 = _build_synthetic_macho64(
        cputype=bw.CPU_TYPE_X86_64,
        minos=(10, 12, 0),
        dylibs=["/usr/lib/libSystem.B.dylib"],
        use_build_version=False,
    )
    bw.verify_macho64_binary(good_x86, expected_cputype=bw.CPU_TYPE_X86_64, max_macos=(10, 12))

    # Reject minos > tag, non-MH_DYLIB, wrong platform, Homebrew leak (including LC_LAZY_LOAD_DYLIB), truncated
    too_new = _build_synthetic_macho64(
        cputype=bw.CPU_TYPE_ARM64, minos=(15, 0, 0), dylibs=["/usr/lib/libSystem.B.dylib"]
    )
    with pytest.raises(AssertionError, match=r"15\.0\.0"):
        bw.verify_macho64_binary(too_new, expected_cputype=bw.CPU_TYPE_ARM64, max_macos=(11, 0))

    wrong_filetype = _build_synthetic_macho64(
        cputype=bw.CPU_TYPE_ARM64, minos=(11, 0, 0), dylibs=["/usr/lib/libSystem.B.dylib"], filetype=2
    )
    with pytest.raises(AssertionError, match="MH_DYLIB"):
        bw.verify_macho64_binary(wrong_filetype, expected_cputype=bw.CPU_TYPE_ARM64, max_macos=(11, 0))

    ios_plat = _build_synthetic_macho64(
        cputype=bw.CPU_TYPE_ARM64, minos=(11, 0, 0), dylibs=["/usr/lib/libSystem.B.dylib"], platform_id=2
    )
    with pytest.raises(AssertionError, match="PLATFORM_MACOS"):
        bw.verify_macho64_binary(ios_plat, expected_cputype=bw.CPU_TYPE_ARM64, max_macos=(11, 0))

    brew_leak = _build_synthetic_macho64(
        cputype=bw.CPU_TYPE_ARM64,
        minos=(11, 0, 0),
        dylibs=["/usr/lib/libSystem.B.dylib", "/opt/homebrew/lib/libzstd.1.dylib"],
        dylib_cmd=bw.LC_LAZY_LOAD_DYLIB,
    )
    with pytest.raises(AssertionError, match=r"/opt/homebrew/"):
        bw.verify_macho64_binary(brew_leak, expected_cputype=bw.CPU_TYPE_ARM64, max_macos=(11, 0))

    with pytest.raises(AssertionError, match="exceed binary length"):
        bw.verify_macho64_binary(good_arm[:-4], expected_cputype=bw.CPU_TYPE_ARM64, max_macos=(11, 0))

    # PE32+ valid Windows system + UCRT DLL passes
    good_pe = _build_synthetic_pe(imports=["KERNEL32.dll", "WS2_32.dll", "api-ms-win-crt-heap-l1-1-0.dll"])
    pe_abi = bw.verify_pe32plus_binary(good_pe)
    assert pe_abi["imports"] == ["KERNEL32.dll", "WS2_32.dll", "api-ms-win-crt-heap-l1-1-0.dll"]

    # Reject MinGW dynamic runtime DLLs, missing IMAGE_FILE_DLL, wrong arch, truncated optional header
    mingw_pe = _build_synthetic_pe(imports=["KERNEL32.dll", "libgcc_s_seh-1.dll", "libwinpthread-1.dll"])
    with pytest.raises(AssertionError, match=r"libgcc_s_seh-1\.dll"):
        bw.verify_pe32plus_binary(mingw_pe)

    exe_pe = _build_synthetic_pe(characteristics=0x0022)
    with pytest.raises(AssertionError, match="IMAGE_FILE_DLL"):
        bw.verify_pe32plus_binary(exe_pe)

    bad_arch = _build_synthetic_pe(machine=0x014C, opt_magic=0x10B)
    with pytest.raises(AssertionError, match="PE machine"):
        bw.verify_pe32plus_binary(bad_arch)

    tiny_opt = _build_synthetic_pe(size_of_opt=16)
    with pytest.raises(AssertionError, match="SizeOfOptionalHeader"):
        bw.verify_pe32plus_binary(tiny_opt)


def test_verify_wheel_repack_pep440_and_inv011_boundaries(tmp_path: Path) -> None:
    assert bw.normalize_expected_version("v0.7.1") == "0.7.1"
    assert bw.normalize_expected_version("v0.7.1-rc1") == "0.7.1rc1"
    assert bw.normalize_expected_version("v0.8.0-alpha2") == "0.8.0a2"

    pure_whl = _build_synthetic_pure_wheel(tmp_path, version="0.7.1")
    bw.verify_wheel(pure_whl, expected_version="v0.7.1")
    with pytest.raises(AssertionError, match="does not match expected"):
        bw.verify_wheel(pure_whl, expected_version="0.7.2")

    # Repack a valid manylinux_2_17 wheel
    good_so = tmp_path / "libjcube_arrow_ipc.so"
    good_so.write_bytes(
        _build_synthetic_elf64(
            e_machine=bw.EM_X86_64,
            needed=["libc.so.6", "libm.so.6"],
            verneeds=[("libc.so.6", ["GLIBC_2.16"]), ("libm.so.6", ["GLIBC_2.2.5"])],
        )
    )
    linux_whl = bw.repack_platform_wheel(pure_whl, good_so, bw.TARGETS["linux-x86_64"], tmp_path)
    bw.verify_wheel(linux_whl, expected_version="0.7.1")

    # Repack a glibc-2.34 library into manylinux_2_17 -> verify_wheel MUST reject
    bad_so = tmp_path / "bad.so"
    bad_so.write_bytes(
        _build_synthetic_elf64(e_machine=bw.EM_X86_64, needed=["libc.so.6"], verneeds=[("libc.so.6", ["GLIBC_2.34"])])
    )
    (tmp_path / "bad").mkdir()
    bad_linux_whl = bw.repack_platform_wheel(pure_whl, bad_so, bw.TARGETS["linux-x86_64"], tmp_path / "bad")
    with pytest.raises(AssertionError, match=r"GLIBC_2\.34"):
        bw.verify_wheel(bad_linux_whl)

    # INV-011: stray reports/ entry in wheel MUST fail
    (tmp_path / "leak").mkdir()
    leaky_whl = _build_synthetic_pure_wheel(
        tmp_path / "leak", version="0.7.1", extra_entries={"reports/secret.pdf": b"%PDF-1.7"}
    )
    with pytest.raises(AssertionError, match="INV-011"):
        bw.verify_wheel(leaky_whl)

    # Pure wheel carrying a native binary MUST fail
    (tmp_path / "polluted").mkdir()
    polluted_pure = _build_synthetic_pure_wheel(
        tmp_path / "polluted", version="0.7.1", extra_entries={"event_jepa_cube/libjcube_arrow_ipc.so": b"not-pure"}
    )
    with pytest.raises(AssertionError, match="must not contain native libraries"):
        bw.verify_wheel(polluted_pure)

    # METADATA version mismatch, WHEEL tag mismatch, missing module, tampered RECORD hash, unrecorded member
    (tmp_path / "meta").mkdir()
    with pytest.raises(AssertionError, match="METADATA Version"):
        bw.verify_wheel(_build_synthetic_pure_wheel(tmp_path / "meta", version="0.7.1", meta_version="0.7.0"))

    (tmp_path / "tag").mkdir()
    with pytest.raises(AssertionError, match="Tag: py3-none-any"):
        bw.verify_wheel(_build_synthetic_pure_wheel(tmp_path / "tag", version="0.7.1", wheel_tag="py3-none-win_amd64"))

    (tmp_path / "omit").mkdir()
    with pytest.raises(AssertionError, match="missing Python modules"):
        bw.verify_wheel(_build_synthetic_pure_wheel(tmp_path / "omit", version="0.7.1", omit_py={"identity.py"}))

    # Tamper a file byte inside wheel without updating RECORD -> hash mismatch
    (tmp_path / "tamper").mkdir()
    tamper_whl = _build_synthetic_pure_wheel(tmp_path / "tamper", version="0.7.1")
    tamper_copy = tmp_path / "tamper" / "event_jepa_cube-0.7.1-py3-none-any.whl"
    with zipfile.ZipFile(tamper_whl, "r") as zin:
        items = [(info.filename, zin.read(info.filename)) for info in zin.infolist()]
    with zipfile.ZipFile(tamper_copy, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in items:
            if name == "event_jepa_cube/identity.py":
                data = data[:-1] + (b"X" if data[-1:] != b"X" else b"Y")
            zout.writestr(name, data)
    with pytest.raises(AssertionError, match="Hash mismatch"):
        bw.verify_wheel(tamper_copy)

    # Unrecorded archive member MUST fail PEP 427 RECORD completeness check
    with zipfile.ZipFile(pure_whl, "a") as zf:
        zf.writestr("event_jepa_cube/unrecorded_extra.txt", b"surprise")
    with pytest.raises(AssertionError, match="omitted from RECORD"):
        bw.verify_wheel(pure_whl)


def test_resolve_zig_executable_falls_back_to_ziglang_wheel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pkg_dir = tmp_path / "ziglang"
    fake_pkg_dir.mkdir()
    fake_zig = fake_pkg_dir / ("zig.exe" if bw.platform.system().lower() == "windows" else "zig")
    fake_zig.write_bytes(b"#!/bin/sh\n")
    fake_mod = types.ModuleType("ziglang")
    fake_mod.__file__ = str(fake_pkg_dir / "__init__.py")

    monkeypatch.setattr(bw.shutil, "which", lambda _name: None)
    monkeypatch.setitem(sys.modules, "ziglang", fake_mod)
    assert bw.resolve_zig_executable() == str(fake_zig)


def test_smoke_test_wheel_pip_and_uv_invocation_contracts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_whl = tmp_path / "event_jepa_cube-0.7.1-py3-none-manylinux_2_17_x86_64.whl"
    fake_whl.write_bytes(b"zip")

    calls: list[tuple[list[str], dict[str, str] | None]] = []

    def fake_run(cmd: list[str], cwd: Path = REPO_ROOT, env: dict[str, str] | None = None) -> None:
        calls.append((list(cmd), dict(env) if env is not None else None))

    monkeypatch.setattr(bw, "run", fake_run)
    monkeypatch.setattr(bw.venv, "create", lambda *a, **kw: None)
    monkeypatch.setenv("JCUBE_RUST_LIB_PATH", "/tmp/should-be-stripped.so")

    # Non-uv path: `--python <py>` MUST precede `install`
    monkeypatch.setattr(bw.shutil, "which", lambda _name: None)
    bw.smoke_test_wheel(fake_whl)
    pip_cmd, _ = calls[0]
    assert pip_cmd[1:4] == ["-m", "pip", "--python"]
    assert pip_cmd[5] == "install"
    smoke_cmd, smoke_env = calls[1]
    assert smoke_env is not None and "JCUBE_RUST_LIB_PATH" not in smoke_env
    assert "rust_library_path" in smoke_cmd[-1]
    assert "native_distill" not in smoke_cmd[-1]

    # uv path: `uv venv` + `uv pip install --python <py>` + smoke execution
    calls.clear()
    monkeypatch.setattr(bw.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    bw.smoke_test_wheel(fake_whl)
    assert calls[0][0][:3] == ["/usr/bin/uv", "venv", "--python"]
    assert calls[1][0][:4] == ["/usr/bin/uv", "pip", "install", "--python"]
    assert calls[2][1] is not None and "JCUBE_RUST_LIB_PATH" not in calls[2][1]


def test_cli_verify_only_and_extract_release_notes(tmp_path: Path) -> None:
    pure_whl = _build_synthetic_pure_wheel(tmp_path, version="0.7.1")
    sums_out = tmp_path / "SHA256SUMS.txt"
    rc = bw.main(["--verify-only", str(pure_whl), "--expected-version", "0.7.1", "--write-checksums", str(sums_out)])
    assert rc == 0
    assert pure_whl.name in sums_out.read_text(encoding="utf-8")

    notes_out = tmp_path / "notes.md"
    rc2 = bw.main(["--extract-release-notes", f"v{bw.project_version()}", "--notes-out", str(notes_out)])
    assert rc2 == 0
    assert "###" in notes_out.read_text(encoding="utf-8")


def test_verify_sdist_and_release_helpers(tmp_path: Path) -> None:
    good_sdist = tmp_path / "event_jepa_cube-0.7.1.tar.gz"
    with tarfile.open(good_sdist, "w:gz") as tf:
        for rel, data in [
            ("event_jepa_cube-0.7.1/pyproject.toml", b"[project]\nname='event-jepa-cube'\n"),
            ("event_jepa_cube-0.7.1/event_jepa_cube/__init__.py", b"__version__ = '0.7.1'\n"),
            ("event_jepa_cube-0.7.1/tests/test_smoke.py", b"def test_ok(): pass\n"),
        ]:
            info = tarfile.TarInfo(rel)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    bw.verify_sdist(good_sdist, expected_version="v0.7.1")

    for bad_rel, err_pat in [
        ("event_jepa_cube-0.7.1/.agents/hooks.json", "INV-011"),
        ("event_jepa_cube-0.7.1/event_jepa_cube/libjcube_arrow_ipc.so", "INV-011"),
    ]:
        bad_sdist = tmp_path / "event_jepa_cube-0.7.1.tar.gz"
        with tarfile.open(bad_sdist, "w:gz") as tf:
            for rel, data in [
                ("event_jepa_cube-0.7.1/pyproject.toml", b""),
                ("event_jepa_cube-0.7.1/event_jepa_cube/__init__.py", b""),
                (bad_rel, b"x"),
            ]:
                info = tarfile.TarInfo(rel)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        with pytest.raises(AssertionError, match=err_pat):
            bw.verify_sdist(bad_sdist)

    f1 = tmp_path / "b.whl"
    f2 = tmp_path / "a.whl"
    f1.write_bytes(b"bbb")
    f2.write_bytes(b"aaa")
    sums_path = bw.write_sha256sums([f1, f2], tmp_path / "SHA256SUMS.txt")
    lines = sums_path.read_text(encoding="utf-8").splitlines()
    assert [ln.split("  ")[1] for ln in lines] == ["a.whl", "b.whl"]

    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "# Changelog\n\n"
        "## [Unreleased]\n\n"
        "## [0.7.1] - 2026-12-16\n\n"
        "### Fixed\n- Real manylinux_2_17 wheels.\n\n"
        "## [0.7.0] - 2026-12-15\n\n"
        "### Added\n- Distillation v2.\n\n"
        "[0.7.1]: https://github.com/josaum/jcube/compare/v0.7.0...v0.7.1\n",
        encoding="utf-8",
    )
    assert bw.extract_changelog_section("v0.7.1", changelog) == "### Fixed\n- Real manylinux_2_17 wheels."
    assert bw.extract_changelog_section("0.7.0", changelog) == "### Added\n- Distillation v2."
    with pytest.raises(ValueError, match="not found"):
        bw.extract_changelog_section("v9.9.9", changelog)


def test_workflow_and_script_c_abi_symbols_exist_in_rust_sources() -> None:
    """Every C-ABI symbol asserted in wheels.yml or build_wheels.py MUST exist in rust/src/."""
    rust_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((REPO_ROOT / "rust" / "src").glob("*.rs")))
    exported = set(re.findall(r'pub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+(jcube_[a-zA-Z0-9_]+)\s*\(', rust_src))
    assert exported, "Failed to parse Rust C-ABI exports"

    workflow_text = WHEELS_WORKFLOW_PATH.read_text(encoding="utf-8")
    workflow_syms = set(re.findall(r"\b(jcube_[a-zA-Z0-9_]+)\b", workflow_text))
    referenced = workflow_syms | set(bw.REQUIRED_DISTILL_C_SYMBOLS)
    missing = sorted(referenced - exported)
    assert not missing, f"wheels.yml / build_wheels.py reference nonexistent Rust C-ABI symbols: {missing}"


@pytest.mark.native
def test_local_host_rust_binary_passes_abi_verification_if_built() -> None:
    target = bw.TARGETS[bw.host_target_name()]
    candidates = [
        REPO_ROOT / "rust" / "target" / "release" / target.lib_filename,
        REPO_ROOT / "rust" / "target" / target.rust_target / "release" / target.lib_filename,
    ]
    built = next((p for p in candidates if p.is_file()), None)
    if built is None:
        if os.environ.get("JCUBE_REQUIRE_NATIVE") == "1":
            pytest.fail(f"JCUBE_REQUIRE_NATIVE=1 set, but {target.lib_filename} was not built")
        return
    data = built.read_bytes()
    if target.binary_format == "elf64":
        abi = bw.parse_elf64_abi(data)
        assert abi["e_type"] == bw.ET_DYN and abi["has_dynamic"] and abi["machine"] == target.expected_machine
    elif target.binary_format == "macho64":
        # Plain host cargo build may inherit host MACOSX_DEPLOYMENT_TARGET; check arch/filetype/dylibs here.
        abi = bw.parse_macho64_abi(data)
        assert abi["filetype"] == bw.MH_DYLIB and abi["cputype"] == target.expected_machine
        assert all(d.startswith(bw.MACOS_ALLOWED_DYLIB_PREFIXES) for d in abi["dylibs"])
    else:
        bw.verify_pe32plus_binary(data, expected_machine=target.expected_machine)

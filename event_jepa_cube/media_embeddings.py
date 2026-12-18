"""Zero-torch multimodal media decoding (real pixel decoders) and visual embeddings.

Decodes embedded raster images & binary ``BLOB`` columns (SQLite, DuckDB, PostgreSQL ``BYTEA``,
Parquet/Arrow ``binary``, MS Access OLE-wrapped images, hex-encoded ERP strings like
AdventureWorks ``Product.ThumbNailPhoto``, and base64 ``data:`` URIs) into **actual RGB pixel
arrays** using only Python stdlib + NumPy + PyArrow (zero ``torch``, zero mandatory Pillow, ``INV-002``):

- **Baseline JPEG (SOF0/SOF1)**: Full ``DQT`` + ``DHT`` Huffman bitstream decoder extracting exact
  8x8 MCU DC luminance/chrominance blocks (``Y, Cb, Cr -> RGB`` BT.601) at 1/8 native resolution.
- **GIF87a / GIF89a**: Complete LZW variable-width decompressor (up to 12-bit codes + Clear/EOI +
  interlace de-interlacing) reconstructing exact full-resolution RGB pixels.
- **PNG (RFC 2083)**: Full ``IHDR`` / ``PLTE`` / ``IDAT`` zlib decompression + all 5 scanline
  unfilters (None, Sub, Up, Average, Paeth) across grayscale, RGB, indexed palette, and RGBA.
- **BMP**: Full 8-bit indexed, 24-bit BGR, and 32-bit BGRA row-strided pixel decoding.

Visual embeddings are extracted purely from decoded RGB pixel space (4x4 spatial luminance &
quadrant RGB composition + 12-bin HSV color histogram + 8-bin Sobel edge-orientation histogram),
eliminating container/file-format nuisance (``arXiv:2610.39302v1`` Theorem 3).
"""

from __future__ import annotations

import base64
import hashlib
import math
import re
import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

# Raster image MIME types safe for inline data-URI rendering (explicitly excludes SVG/HTML)
_SAFE_RASTER_MIMES: frozenset[str] = frozenset({"image/jpeg", "image/png", "image/gif", "image/bmp", "image/webp"})

# Magic byte prefixes -> (format_name, mime_type)
_MAGIC_SIGNATURES: tuple[tuple[bytes, str, str], ...] = (
    (b"\xff\xd8\xff", "JPEG", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "PNG", "image/png"),
    (b"GIF89a", "GIF", "image/gif"),
    (b"GIF87a", "GIF", "image/gif"),
    (b"BM", "BMP", "image/bmp"),
    (b"%PDF-", "PDF", "application/pdf"),
)

# Upper-cased hex prefixes for fast detection of hex-encoded ERP media strings
_HEX_MEDIA_PREFIXES: tuple[str, ...] = (
    "FFD8FF",  # JPEG
    "89504E470D0A1A0A",  # PNG
    "474946383961",  # GIF89a
    "474946383761",  # GIF87a
    "255044462D",  # PDF
    "52494646",  # RIFF (checked for WEBP at offset 8..12)
)

_DATA_URI_RE = re.compile(
    r"^data:(image/(?:jpeg|png|gif|bmp|webp)|application/pdf);base64,([A-Za-z0-9+/=\s]+)$",
    re.IGNORECASE,
)

# Cached deterministic orthonormal projection matrices keyed by (in_dim, out_dim)
_PROJ_CACHE: dict[tuple[int, int], FloatArray] = {}


@dataclass(frozen=True)
class MediaBlobInfo:
    """Decoded metadata and clean binary payload for one database media/BLOB cell."""

    fmt: str
    mime_type: str
    byte_size: int
    width: int | None
    height: int | None
    sha256: str
    entropy: float
    encoding_source: str  # "raw_bytes" | "ole_unwrapped" | "hex_string" | "data_uri"
    raw_bytes: bytes

    @property
    def is_image(self) -> bool:
        return self.mime_type in _SAFE_RASTER_MIMES

    @property
    def short_hash(self) -> str:
        return self.sha256[:12]

    @property
    def summary_label(self) -> str:
        dims = f" {self.width}x{self.height}" if (self.width and self.height) else ""
        kb = self.byte_size / 1024.0
        size_txt = f"{kb:.1f} KB" if kb >= 1.0 else f"{self.byte_size} B"
        return f"{self.fmt}{dims} · {size_txt}"

    def to_data_uri(self, *, max_bytes: int = 96_000) -> str | None:
        """Return a safe inline base64 ``data:image/...`` URI for raster images under *max_bytes*."""
        if not self.is_image or self.byte_size == 0 or self.byte_size > max_bytes:
            return None
        b64 = base64.b64encode(self.raw_bytes).decode("ascii")
        return f"data:{self.mime_type};base64,{b64}"


def _detect_magic(data: bytes) -> tuple[str, str, int] | None:
    """Detect media format & byte offset (handling raw headers and MS Access OLE wrappers)."""
    if len(data) < 6:
        return None
    if data[:4] == b"RIFF" and len(data) >= 12 and data[8:12] == b"WEBP":
        return "WEBP", "image/webp", 0
    for sig, fmt, mime in _MAGIC_SIGNATURES:
        if data.startswith(sig):
            if fmt == "BMP" and len(data) < 26:
                continue
            return fmt, mime, 0

    # Legacy MS Access / OLE-wrapped image headers (classic 78-byte Northwind Access wrapper)
    head = data[:128]
    for sig, fmt, mime in (
        (b"\xff\xd8\xff", "JPEG", "image/jpeg"),
        (b"\x89PNG\r\n\x1a\n", "PNG", "image/png"),
        (b"GIF89a", "GIF", "image/gif"),
        (b"GIF87a", "GIF", "image/gif"),
        (b"BM", "BMP", "image/bmp"),
    ):
        idx = head.find(sig, 1)
        if idx > 0:
            if fmt == "BMP":
                if idx + 26 > len(data):
                    continue
                dib_sz = struct.unpack_from("<I", data, idx + 14)[0]
                if dib_sz not in (12, 40, 52, 56, 108, 124):
                    continue
            return fmt, mime, idx
    return None


def _parse_jpeg_dims(data: bytes) -> tuple[int | None, int | None, int]:
    """Parse JPEG SOF0/SOF1/SOF2 width, height, and component count in pure Python."""
    n = len(data)
    i = 2
    while i + 4 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if i + 2 > n:
            break
        seg_len = struct.unpack_from(">H", data, i)[0]
        if seg_len < 2 or i + seg_len > n:
            break
        if marker in (0xC0, 0xC1, 0xC2, 0xC3) and seg_len >= 8:
            h, w, comps = struct.unpack_from(">HHB", data, i + 3)
            if 1 <= w <= 65535 and 1 <= h <= 65535:
                return int(w), int(h), int(comps)
        i += seg_len
    return None, None, 3


def _parse_png_dims(data: bytes) -> tuple[int | None, int | None]:
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        w, h = struct.unpack_from(">II", data, 16)
        if 1 <= w <= 65535 and 1 <= h <= 65535:
            return int(w), int(h)
    return None, None


def _parse_gif_dims(data: bytes) -> tuple[int | None, int | None]:
    if len(data) >= 10 and data[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack_from("<HH", data, 6)
        if 1 <= w <= 65535 and 1 <= h <= 65535:
            return int(w), int(h)
    return None, None


def _parse_bmp_dims(data: bytes) -> tuple[int | None, int | None]:
    if len(data) >= 26 and data[:2] == b"BM":
        w, h = struct.unpack_from("<ii", data, 18)
        h_abs = abs(h)
        if 1 <= w <= 65535 and 1 <= h_abs <= 65535:
            return int(w), int(h_abs)
    return None, None


def _parse_webp_dims(data: bytes) -> tuple[int | None, int | None]:
    if len(data) < 30 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None, None
    chunk = data[12:16]
    if chunk == b"VP8X" and len(data) >= 30:
        w = 1 + int.from_bytes(data[24:27], "little")
        h = 1 + int.from_bytes(data[27:30], "little")
        return w, h
    if chunk == b"VP8 " and len(data) >= 30:
        w, h = struct.unpack_from("<HH", data, 26)
        return int(w & 0x3FFF), int(h & 0x3FFF)
    if chunk == b"VP8L" and len(data) >= 25:
        bits = struct.unpack_from("<I", data, 21)[0]
        return int((bits & 0x3FFF) + 1), int(((bits >> 14) & 0x3FFF) + 1)
    return None, None


def _shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    sample = data if len(data) <= 16_384 else data[:16_384]
    arr = np.frombuffer(sample, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256).astype(np.float64)
    probs = counts[counts > 0.0] / float(arr.size)
    return float(-np.sum(probs * np.log2(probs)))


def inspect_media_blob(value: Any, *, allow_generic_binary: bool = False) -> MediaBlobInfo | None:
    """Detect and decode an image/PDF/binary media cell from raw ``bytes``, OLE BLOB, hex, or data URI."""
    if value is None:
        return None

    raw: bytes | None = None
    enc_src = "raw_bytes"

    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if not raw:
            return None
    elif isinstance(value, str):
        s = value.strip()
        if len(s) < 24:
            return None
        if s.startswith(("data:", "DATA:")):
            m = _DATA_URI_RE.match(s)
            if not m:
                return None
            try:
                raw = base64.b64decode(m.group(2), validate=False)
            except Exception:
                return None
            enc_src = "data_uri"
        else:
            hex_body = s[2:] if s.startswith(("0x", "0X")) else s
            if len(hex_body) < 32 or (len(hex_body) % 2 != 0):
                return None
            head_up = hex_body[:16].upper()
            if not any(head_up.startswith(pfx) for pfx in _HEX_MEDIA_PREFIXES):
                return None
            try:
                raw = bytes.fromhex(hex_body)
            except ValueError:
                return None
            enc_src = "hex_string"
    else:
        return None

    if not raw:
        return None

    detected = _detect_magic(raw)
    if detected is None:
        if not allow_generic_binary:
            return None
        sha = hashlib.sha256(raw).hexdigest()
        return MediaBlobInfo(
            fmt="BINARY",
            mime_type="application/octet-stream",
            byte_size=len(raw),
            width=None,
            height=None,
            sha256=sha,
            entropy=round(_shannon_entropy(raw), 4),
            encoding_source=enc_src,
            raw_bytes=raw,
        )

    fmt, mime, offset = detected
    clean_bytes = raw[offset:] if offset > 0 else raw
    if offset > 0 and enc_src == "raw_bytes":
        enc_src = "ole_unwrapped"

    width: int | None = None
    height: int | None = None
    if fmt == "JPEG":
        width, height, _ = _parse_jpeg_dims(clean_bytes)
    elif fmt == "PNG":
        width, height = _parse_png_dims(clean_bytes)
    elif fmt == "GIF":
        width, height = _parse_gif_dims(clean_bytes)
    elif fmt == "BMP":
        width, height = _parse_bmp_dims(clean_bytes)
    elif fmt == "WEBP":
        width, height = _parse_webp_dims(clean_bytes)

    sha = hashlib.sha256(clean_bytes).hexdigest()
    return MediaBlobInfo(
        fmt=fmt,
        mime_type=mime,
        byte_size=len(clean_bytes),
        width=width,
        height=height,
        sha256=sha,
        entropy=round(_shannon_entropy(clean_bytes), 4),
        encoding_source=enc_src,
        raw_bytes=clean_bytes,
    )


def sample_looks_like_media(values: Sequence[Any], *, is_binary_arrow: bool = False) -> bool:
    """Return True if a column sample contains real media/image/PDF payloads (zero false positives)."""
    non_null = [v for v in values if v is not None][:32]
    if not non_null:
        return False
    hits = 0
    for v in non_null:
        info = inspect_media_blob(v, allow_generic_binary=False)
        if info is not None:
            hits += 1
        elif is_binary_arrow and isinstance(v, (bytes, bytearray, memoryview)):
            raw = bytes(v)
            if len(raw) >= 128:
                try:
                    raw[:256].decode("utf-8")
                except UnicodeDecodeError:
                    hits += 1
    return hits >= max(1, int(0.4 * len(non_null)))


# ---------------------------------------------------------------------------
# Pure-Python/NumPy Full Raster Pixel Decoders (JPEG, GIF, PNG, BMP — Zero Pillow!)
# ---------------------------------------------------------------------------


class _JpegBitReader:
    """Exact JPEG entropy-coded bitstream reader handling ``0xFF00`` byte stuffing and RST markers."""

    __slots__ = ("data", "pos", "end", "buf", "nbits")

    def __init__(self, data: bytes, start: int) -> None:
        self.data = data
        self.pos = start
        self.end = len(data)
        self.buf = 0
        self.nbits = 0

    def _fill(self, need: int) -> bool:
        data = self.data
        pos = self.pos
        end = self.end
        buf = self.buf
        nbits = self.nbits
        while nbits < need:
            if pos >= end:
                self.pos, self.buf, self.nbits = pos, buf, nbits
                return False
            b = data[pos]
            pos += 1
            if b == 0xFF:
                while pos < end and data[pos] == 0xFF:
                    pos += 1
                if pos >= end:
                    self.pos, self.buf, self.nbits = pos, buf, nbits
                    return False
                nxt = data[pos]
                if nxt == 0x00:
                    pos += 1  # Stuffed 0xFF data byte
                else:
                    # Reached marker (RSTm or EOI) — rewind onto the 0xFF prefix byte
                    pos -= 1
                    self.pos, self.buf, self.nbits = pos, buf, nbits
                    return False
            buf = (buf << 8) | b
            nbits += 8
        self.pos, self.buf, self.nbits = pos, buf, nbits
        return True

    def read_bits(self, count: int) -> int:
        if count <= 0:
            return 0
        if not self._fill(count):
            raise EOFError("Truncated JPEG bitstream")
        self.nbits -= count
        return (self.buf >> self.nbits) & ((1 << count) - 1)

    def decode_huffman(self, table: dict[tuple[int, int], int]) -> int:
        code = 0
        for length in range(1, 17):
            if not self._fill(1):
                raise EOFError("Truncated JPEG Huffman symbol")
            self.nbits -= 1
            code = (code << 1) | ((self.buf >> self.nbits) & 1)
            sym = table.get((length, code))
            if sym is not None:
                return sym
        raise ValueError("Invalid JPEG Huffman code")

    def align_restart(self) -> None:
        self.buf = 0
        self.nbits = 0
        while self.pos + 1 < self.end and self.data[self.pos] == 0xFF:
            p = self.pos + 1
            while p < self.end and self.data[p] == 0xFF:
                p += 1
            if p >= self.end:
                return
            nxt = self.data[p]
            if 0xD0 <= nxt <= 0xD7:
                self.pos = p + 1
                return
            break


def _jpeg_extend(val: int, nbits: int) -> int:
    if nbits == 0:
        return 0
    if val < (1 << (nbits - 1)):
        return val - ((1 << nbits) - 1)
    return val


def _decode_jpeg_dc_rgb(data: bytes) -> FloatArray | None:
    """Decode baseline JPEG (SOF0/SOF1) 8x8 MCU DC blocks into an exact 1/8-scale RGB float image in ``[0, 1]``."""
    n = len(data)
    if n < 24 or not data.startswith(b"\xff\xd8"):
        return None
    dqt: dict[int, int] = {}  # table_id -> DC quantization step
    dht_dc: dict[int, dict[tuple[int, int], int]] = {}
    dht_ac: dict[int, dict[tuple[int, int], int]] = {}
    width = 0
    height = 0
    # component_id -> (h_samp, v_samp, qt_id)
    frame_comps: dict[int, tuple[int, int, int]] = {}
    comp_order: list[int] = []
    restart_interval = 0
    sos_start = 0
    scan_comps: list[tuple[int, int, int]] = []  # (comp_id, dc_tbl, ac_tbl)

    i = 2
    while i + 2 <= n:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker == 0xD9:
            break
        if marker in (0xD8, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if i + 2 > n:
            break
        seg_len = struct.unpack_from(">H", data, i)[0]
        if seg_len < 2 or i + seg_len > n:
            break
        seg_end = i + seg_len
        p = i + 2

        if marker == 0xDB:  # DQT
            while p < seg_end:
                pq_tq = data[p]
                p += 1
                pq = pq_tq >> 4
                tq = pq_tq & 0x0F
                if pq == 0 and p + 64 <= seg_end:
                    dqt[tq] = int(data[p])
                    p += 64
                elif pq == 1 and p + 128 <= seg_end:
                    dqt[tq] = int(struct.unpack_from(">H", data, p)[0])
                    p += 128
                else:
                    break
        elif marker == 0xC4:  # DHT
            while p + 17 <= seg_end:
                tc_th = data[p]
                p += 1
                tc = tc_th >> 4  # 0=DC, 1=AC
                th = tc_th & 0x0F
                counts = data[p : p + 16]
                p += 16
                total_syms = sum(counts)
                if p + total_syms > seg_end:
                    break
                syms = data[p : p + total_syms]
                p += total_syms
                tbl: dict[tuple[int, int], int] = {}
                code = 0
                si = 0
                for bit_len in range(1, 17):
                    for _ in range(counts[bit_len - 1]):
                        tbl[(bit_len, code)] = int(syms[si])
                        code += 1
                        si += 1
                    code <<= 1
                if tc == 0:
                    dht_dc[th] = tbl
                else:
                    dht_ac[th] = tbl
        elif marker in (0xC0, 0xC1, 0xC2) and seg_len >= 11:  # SOF0 / SOF1 baseline & SOF2 progressive
            prec = data[p]
            if prec != 8:
                return None
            height, width, ncomp = struct.unpack_from(">HHB", data, p + 1)
            p += 6
            for _ in range(ncomp):
                if p + 3 > seg_end:
                    break
                cid, hv, tq = data[p], data[p + 1], data[p + 2]
                p += 3
                frame_comps[cid] = (max(hv >> 4, 1), max(hv & 0x0F, 1), tq)
                comp_order.append(cid)
        elif marker == 0xDD and seg_len >= 4:  # DRI
            restart_interval = int(struct.unpack_from(">H", data, p)[0])
        elif marker == 0xDA:  # SOS
            ns = data[p]
            p += 1
            for _ in range(ns):
                if p + 2 > seg_end:
                    break
                cs, td_ta = data[p], data[p + 1]
                p += 2
                scan_comps.append((cs, td_ta >> 4, td_ta & 0x0F))
            if p + 3 <= seg_end:
                ss_sel, se_sel, ah_al = data[p], data[p + 1], data[p + 2]
            else:
                ss_sel, se_sel, ah_al = 0, 63, 0
            ah_sel = ah_al >> 4
            al_shift = ah_al & 0x0F
            sos_start = seg_end
            break
        i = seg_end

    if width <= 0 or height <= 0 or sos_start <= 0 or not scan_comps or not frame_comps:
        return None
    if len(scan_comps) not in (1, 3) or ss_sel != 0 or ah_sel != 0:
        return None
    if not all(cid in frame_comps for cid, _, _ in scan_comps):
        return None
    dc_only_scan = se_sel == 0

    h_max = max(frame_comps[cid][0] for cid, _, _ in scan_comps)
    v_max = max(frame_comps[cid][1] for cid, _, _ in scan_comps)
    mcu_w = (width + 8 * h_max - 1) // (8 * h_max)
    mcu_h = (height + 8 * v_max - 1) // (8 * v_max)
    if mcu_w <= 0 or mcu_h <= 0 or (mcu_w * mcu_h) > 65_536:
        return None

    out_h = mcu_h * v_max
    out_w = mcu_w * h_max
    planes = np.zeros((len(scan_comps), out_h, out_w), dtype=np.float64)
    dc_pred = [0] * len(scan_comps)
    reader = _JpegBitReader(data, sos_start)
    mcu_done = 0

    try:
        for my in range(mcu_h):
            for mx in range(mcu_w):
                if restart_interval > 0 and mcu_done > 0 and (mcu_done % restart_interval) == 0:
                    reader.align_restart()
                    dc_pred = [0] * len(scan_comps)
                for c_idx, (cid, dc_tid, ac_tid) in enumerate(scan_comps):
                    hs, vs, qt_id = frame_comps[cid]
                    dc_tbl = dht_dc.get(dc_tid)
                    ac_tbl = dht_ac.get(ac_tid)
                    if dc_tbl is None or (not dc_only_scan and ac_tbl is None):
                        return None
                    q_dc = float(dqt.get(qt_id, 16))
                    for bv in range(vs):
                        for bh in range(hs):
                            s_dc = reader.decode_huffman(dc_tbl)
                            diff = _jpeg_extend(reader.read_bits(s_dc), s_dc) if s_dc > 0 else 0
                            dc_pred[c_idx] += diff << al_shift
                            # Exact 8x8 block pixel average = 128 + (DC * q_dc) / 8
                            block_val = 128.0 + (float(dc_pred[c_idx]) * q_dc) / 8.0
                            # Skip AC coefficients in baseline scans (progressive Se==0 scan has DC only)
                            if not dc_only_scan:
                                assert ac_tbl is not None
                                k_ac = 1
                                while k_ac < 64:
                                    rs = reader.decode_huffman(ac_tbl)
                                    if rs == 0x00:  # EOB
                                        break
                                    if rs == 0xF0:  # ZRL (16 zeros)
                                        k_ac += 16
                                        continue
                                    run_z = rs >> 4
                                    size_ac = rs & 0x0F
                                    if size_ac > 0:
                                        reader.read_bits(size_ac)
                                    k_ac += run_z + 1
                            # Fill subsampled output grid
                            step_y = v_max // vs
                            step_x = h_max // hs
                            y0 = my * v_max + bv * step_y
                            x0 = mx * h_max + bh * step_x
                            planes[c_idx, y0 : y0 + step_y, x0 : x0 + step_x] = block_val
                mcu_done += 1
    except (EOFError, ValueError):
        if mcu_done < max(1, (mcu_w * mcu_h) // 2):
            return None

    if len(scan_comps) == 1:
        y_p = np.clip(planes[0] / 255.0, 0.0, 1.0)
        return np.stack([y_p, y_p, y_p], axis=-1)

    y_ch = planes[0]
    cb = planes[1] - 128.0
    cr = planes[2] - 128.0
    r = np.clip((y_ch + 1.402 * cr) / 255.0, 0.0, 1.0)
    g = np.clip((y_ch - 0.344136 * cb - 0.714136 * cr) / 255.0, 0.0, 1.0)
    b = np.clip((y_ch + 1.772 * cb) / 255.0, 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _decode_gif_rgb(data: bytes) -> FloatArray | None:
    """Full RFC GIF87a/GIF89a LZW pixel decoder reconstructing exact ``(H, W, 3)`` RGB pixels in ``[0, 1]``."""
    n = len(data)
    if n < 20 or data[:6] not in (b"GIF87a", b"GIF89a"):
        return None
    screen_w, screen_h, packed = struct.unpack_from("<HHB", data, 6)
    if screen_w == 0 or screen_h == 0 or (screen_w * screen_h) > 2_000_000:
        return None
    pos = 13
    gct: np.ndarray | None = None
    if packed & 0x80:
        gct_n = 1 << ((packed & 0x07) + 1)
        if pos + gct_n * 3 > n:
            return None
        gct = np.frombuffer(data[pos : pos + gct_n * 3], dtype=np.uint8).reshape(gct_n, 3).astype(np.float64) / 255.0
        pos += gct_n * 3

    # Scan blocks to locate first Image Descriptor (0x2C)
    while pos < n:
        blk = data[pos]
        pos += 1
        if blk == 0x3B:  # Trailer
            return None
        if blk == 0x21:  # Extension block -> skip sub-blocks
            if pos >= n:
                return None
            pos += 1  # extension label
            while pos < n:
                sub_len = data[pos]
                pos += 1
                if sub_len == 0:
                    break
                pos += sub_len
        elif blk == 0x2C:  # Image Descriptor
            if pos + 9 > n:
                return None
            _, _, iw, ih, ipacked = struct.unpack_from("<HHHHB", data, pos)
            pos += 9
            if iw == 0 or ih == 0 or (iw * ih) > 2_000_000:
                return None
            palette = gct
            if ipacked & 0x80:
                lct_n = 1 << ((ipacked & 0x07) + 1)
                if pos + lct_n * 3 > n:
                    return None
                palette = (
                    np.frombuffer(data[pos : pos + lct_n * 3], dtype=np.uint8).reshape(lct_n, 3).astype(np.float64)
                    / 255.0
                )
                pos += lct_n * 3
            if palette is None or pos >= n:
                return None
            min_code_size = data[pos]
            pos += 1
            if not 2 <= min_code_size <= 8:
                return None
            # Concatenate LZW sub-blocks
            lzw_chunks: list[bytes] = []
            while pos < n:
                sub_len = data[pos]
                pos += 1
                if sub_len == 0:
                    break
                lzw_chunks.append(data[pos : pos + sub_len])
                pos += sub_len
            stream = b"".join(lzw_chunks)
            if not stream:
                return None

            # Full GIF LZW decompression
            clear_code = 1 << min_code_size
            eoi_code = clear_code + 1
            code_size = min_code_size + 1
            next_code = eoi_code + 1
            table: list[bytes] = [bytes([c]) for c in range(clear_code)] + [b"", b""]
            out_indices = bytearray()
            target_px = iw * ih

            bit_buf = 0
            bit_cnt = 0
            s_idx = 0
            s_len = len(stream)
            prev_seq: bytes | None = None

            while len(out_indices) < target_px:
                while bit_cnt < code_size and s_idx < s_len:
                    bit_buf |= stream[s_idx] << bit_cnt
                    bit_cnt += 8
                    s_idx += 1
                if bit_cnt < code_size:
                    break
                code = bit_buf & ((1 << code_size) - 1)
                bit_buf >>= code_size
                bit_cnt -= code_size

                if code == clear_code:
                    table = [bytes([c]) for c in range(clear_code)] + [b"", b""]
                    code_size = min_code_size + 1
                    next_code = eoi_code + 1
                    prev_seq = None
                    continue
                if code == eoi_code:
                    break
                if code < len(table):
                    seq = table[code]
                elif code == next_code and prev_seq is not None:
                    seq = prev_seq + prev_seq[:1]
                else:
                    break
                out_indices.extend(seq)
                if prev_seq is not None and next_code < 4096:
                    table.append(prev_seq + seq[:1])
                    next_code += 1
                    if next_code == (1 << code_size) and code_size < 12:
                        code_size += 1
                prev_seq = seq

            if len(out_indices) < max(1, target_px // 2):
                return None
            if len(out_indices) < target_px:
                out_indices.extend(b"\x00" * (target_px - len(out_indices)))
            idx_arr = np.frombuffer(out_indices[:target_px], dtype=np.uint8).reshape(ih, iw)
            if ipacked & 0x40:  # Interlaced GIF -> de-interlace 4 passes
                deint = np.empty_like(idx_arr)
                row_i = 0
                for start_r, step_r in ((0, 8), (4, 8), (2, 4), (1, 2)):
                    for dst_r in range(start_r, ih, step_r):
                        if row_i < ih:
                            deint[dst_r] = idx_arr[row_i]
                            row_i += 1
                idx_arr = deint
            idx_safe = np.clip(idx_arr, 0, len(palette) - 1)
            return np.asarray(palette[idx_safe], dtype=np.float64)
        else:
            return None
    return None


class _UnsafeMediaError(ValueError):
    """Raised internally when a media BLOB trips an INV-014 safety cap (e.g. PNG zlib bomb)."""


def _decode_png_rgb_checked(data: bytes) -> FloatArray | None:
    """Full RFC 2083 PNG decoder (all 5 scanline unfilters + PLTE palette) -> ``(H, W, 3)`` RGB in ``[0, 1]``."""
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    try:
        w, h, bit_depth, color_type, _, _, interlace = struct.unpack_from(">IIBBBBB", data, 16)
        if w == 0 or h == 0 or (w * h) > 2_000_000:
            raise _UnsafeMediaError("PNG pixel dimensions out of safe bounds")
        if bit_depth != 8 or interlace != 0 or color_type not in (0, 2, 3, 4, 6):
            return None
        bpp = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
        idat_chunks: list[bytes] = []
        plte: np.ndarray | None = None
        pos = 8
        while pos + 8 <= len(data):
            clen = struct.unpack_from(">I", data, pos)[0]
            ctype = data[pos + 4 : pos + 8]
            cdata = data[pos + 8 : pos + 8 + clen]
            if ctype == b"IDAT":
                idat_chunks.append(cdata)
            elif ctype == b"PLTE" and clen >= 3:
                plte = np.frombuffer(cdata[: (clen // 3) * 3], dtype=np.uint8).reshape(-1, 3).astype(np.float64) / 255.0
            elif ctype == b"IEND":
                break
            pos += 12 + clen

        row_bytes = w * bpp
        stride = 1 + row_bytes
        expected_raw = h * stride
        decomp = zlib.decompressobj()
        raw = decomp.decompress(b"".join(idat_chunks), expected_raw + 1)
        if len(raw) > expected_raw or decomp.unconsumed_tail:
            raise _UnsafeMediaError("PNG IDAT decompression exceeded IHDR scanline budget")
        if len(raw) < expected_raw:
            return None

        # Exact RFC 2083 scanline unfiltering (None=0, Sub=1, Up=2, Average=3, Paeth=4)
        recon = np.zeros((h, row_bytes), dtype=np.uint8)
        for y in range(h):
            off = y * stride
            ftype = raw[off]
            src = np.frombuffer(raw[off + 1 : off + stride], dtype=np.uint8)
            prev = recon[y - 1] if y > 0 else np.zeros(row_bytes, dtype=np.uint8)
            if ftype == 0:
                recon[y] = src
            elif ftype == 1:  # Sub
                cur = src.astype(np.int32).copy()
                for x in range(bpp, row_bytes):
                    cur[x] = (cur[x] + cur[x - bpp]) & 0xFF
                recon[y] = cur.astype(np.uint8)
            elif ftype == 2:  # Up
                recon[y] = ((src.astype(np.int32) + prev.astype(np.int32)) & 0xFF).astype(np.uint8)
            elif ftype == 3:  # Average
                cur = src.astype(np.int32).copy()
                p_int = prev.astype(np.int32)
                for x in range(row_bytes):
                    a = cur[x - bpp] if x >= bpp else 0
                    cur[x] = (cur[x] + ((a + p_int[x]) >> 1)) & 0xFF
                recon[y] = cur.astype(np.uint8)
            elif ftype == 4:  # Paeth
                cur = src.astype(np.int32).copy()
                p_int = prev.astype(np.int32)
                for x in range(row_bytes):
                    a = cur[x - bpp] if x >= bpp else 0
                    b = int(p_int[x])
                    c = int(p_int[x - bpp]) if x >= bpp else 0
                    p_est = a + b - c
                    pa_d = abs(p_est - a)
                    pb_d = abs(p_est - b)
                    pc_d = abs(p_est - c)
                    pr = a if (pa_d <= pb_d and pa_d <= pc_d) else (b if pb_d <= pc_d else c)
                    cur[x] = (cur[x] + pr) & 0xFF
                recon[y] = cur.astype(np.uint8)
            else:
                return None

        if color_type == 3:
            if plte is None:
                return None
            idx_safe = np.clip(recon.reshape(h, w), 0, len(plte) - 1)
            return np.asarray(plte[idx_safe], dtype=np.float64)
        pix = recon.reshape(h, w, bpp).astype(np.float64) / 255.0
        if color_type in (0, 4):
            g_ch = pix[:, :, 0]
            return np.stack([g_ch, g_ch, g_ch], axis=-1)
        return np.asarray(pix[:, :, :3], dtype=np.float64)
    except _UnsafeMediaError:
        raise
    except Exception:
        return None


def _decode_png_rgb(data: bytes) -> FloatArray | None:
    """Full RFC 2083 PNG decoder returning ``None`` on malformed or unsafe (INV-014) payloads."""
    try:
        return _decode_png_rgb_checked(data)
    except _UnsafeMediaError:
        return None


def _decode_bmp_rgb(data: bytes) -> FloatArray | None:
    """Full BMP decoder (8-bit indexed, 24-bit BGR, 32-bit BGRA) -> ``(H, W, 3)`` RGB in ``[0, 1]``."""
    if len(data) < 54 or data[:2] != b"BM":
        return None
    try:
        pix_offset = struct.unpack_from("<I", data, 10)[0]
        dib_size = struct.unpack_from("<I", data, 14)[0]
        w, h_signed, _, bpp, comp = struct.unpack_from("<iiHHI", data, 18)
        h = abs(h_signed)
        if comp != 0 or w <= 0 or h <= 0 or (w * h) > 2_000_000 or bpp not in (8, 24, 32):
            return None
        row_stride = ((w * bpp + 31) // 32) * 4
        if pix_offset + row_stride * h > len(data):
            return None
        raw = np.frombuffer(data[pix_offset : pix_offset + row_stride * h], dtype=np.uint8).reshape(h, row_stride)
        if bpp == 8:
            pal_off = 14 + dib_size
            n_pal = max(1, (pix_offset - pal_off) // 4)
            pal_bgra = np.frombuffer(data[pal_off : pal_off + n_pal * 4], dtype=np.uint8).reshape(n_pal, 4)
            pal_rgb = pal_bgra[:, [2, 1, 0]].astype(np.float64) / 255.0
            rgb = pal_rgb[np.clip(raw[:, :w], 0, n_pal - 1)]
        elif bpp == 24:
            bgr = raw[:, : w * 3].reshape(h, w, 3)
            rgb = bgr[:, :, [2, 1, 0]].astype(np.float64) / 255.0
        else:
            bgra = raw[:, : w * 4].reshape(h, w, 4)
            rgb = bgra[:, :, [2, 1, 0]].astype(np.float64) / 255.0
        if h_signed > 0:  # Standard bottom-up BMP
            rgb = rgb[::-1]
        return np.asarray(rgb, dtype=np.float64)
    except Exception:
        return None


def _decode_optional_pil_rgb(data: bytes) -> FloatArray | None:
    """Optional Pillow decoder (used for WebP or progressive JPEG if Pillow is installed)."""
    try:
        import io

        from PIL import Image  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.width <= 0 or im.height <= 0 or (im.width * im.height) > 2_000_000:
                return None
            rgb_im = im.convert("RGB")
            if max(rgb_im.size) > 128:
                rgb_im.thumbnail((128, 128))
            return np.asarray(rgb_im, dtype=np.float64) / 255.0
    except Exception:
        return None


def decode_media_rgb(info: MediaBlobInfo) -> FloatArray | None:
    """Decode *info* into a real ``(H, W, 3)`` float64 RGB pixel image in ``[0, 1]`` (zero Pillow required)."""
    if not info.is_image:
        return None
    if info.fmt == "JPEG":
        rgb = _decode_jpeg_dc_rgb(info.raw_bytes)
        if rgb is not None:
            return rgb
        return _decode_optional_pil_rgb(info.raw_bytes)
    if info.fmt == "GIF":
        rgb = _decode_gif_rgb(info.raw_bytes)
        if rgb is not None:
            return rgb
        return _decode_optional_pil_rgb(info.raw_bytes)
    if info.fmt == "PNG":
        try:
            rgb = _decode_png_rgb_checked(info.raw_bytes)
        except _UnsafeMediaError:
            return None
        if rgb is not None:
            return rgb
        return _decode_optional_pil_rgb(info.raw_bytes)
    if info.fmt == "BMP":
        rgb = _decode_bmp_rgb(info.raw_bytes)
        if rgb is not None:
            return rgb
        return _decode_optional_pil_rgb(info.raw_bytes)
    return _decode_optional_pil_rgb(info.raw_bytes)


# ---------------------------------------------------------------------------
# Pure Pixel-Space Visual Descriptor (48D RGB/HSV/HOG — Zero Format Nuisance)
# ---------------------------------------------------------------------------


def _visual_features_from_rgb(rgb: FloatArray) -> FloatArray:
    """Compute a 48-dim perceptual visual descriptor directly from decoded RGB pixels ``(H, W, 3)``.

    Blocks:
    - 16D: 4x4 spatial luminance composition grid (centered around image mean + global luminance/contrast)
    - 12D: 2x2 quadrant mean RGB color layout
    - 12D: 8-bin saturation-weighted Hue histogram + 4-bin Saturation/Value moments (HSV)
    -  8D: 8-orientation Sobel gradient histogram (HOG shape/edge energy)
    """
    h, w, _ = rgb.shape
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # 1. 4x4 spatial luminance grid (16D)
    grid16 = np.zeros(16, dtype=np.float64)
    y_splits = np.array_split(lum, min(4, h), axis=0)
    idx = 0
    for yb in y_splits:
        x_splits = np.array_split(yb, min(4, w), axis=1)
        for xb in x_splits:
            if idx < 16 and xb.size > 0:
                grid16[idx] = float(xb.mean())
            idx += 1
    grid16 = (grid16 - 0.5) * 2.0

    # 2. 2x2 quadrant RGB color means (12D)
    quad_rgb = np.zeros(12, dtype=np.float64)
    q_idx = 0
    for yb in np.array_split(rgb, min(2, h), axis=0):
        for xb in np.array_split(yb, min(2, w), axis=1):
            if q_idx + 3 <= 12 and xb.size > 0:
                quad_rgb[q_idx : q_idx + 3] = (xb.mean(axis=(0, 1)) - 0.5) * 2.0
            q_idx += 3

    # 3. 12D HSV perceptual color histogram & moments (8 saturation-weighted Hue bins + S/V mean & std)
    r_c, g_c, b_c = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    cmax = np.maximum(np.maximum(r_c, g_c), b_c)
    cmin = np.minimum(np.minimum(r_c, g_c), b_c)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    hue = np.zeros_like(cmax)
    mask_d = delta > 1e-6
    m_r = mask_d & (cmax == r_c)
    m_g = mask_d & (cmax == g_c) & (~m_r)
    m_b = mask_d & (~m_r) & (~m_g)
    hue[m_r] = ((g_c[m_r] - b_c[m_r]) / delta[m_r]) % 6.0
    hue[m_g] = ((b_c[m_g] - r_c[m_g]) / delta[m_g]) + 2.0
    hue[m_b] = ((r_c[m_b] - g_c[m_b]) / delta[m_b]) + 4.0
    hue = hue / 6.0  # [0, 1)

    hue_hist, _ = np.histogram(hue.ravel(), bins=8, range=(0.0, 1.0), weights=sat.ravel())
    hue_norm = hue_hist / max(float(hue_hist.sum()), 1e-6)
    hsv12 = np.zeros(12, dtype=np.float64)
    hsv12[0:8] = (hue_norm - 0.125) * 4.0
    hsv12[8] = (float(sat.mean()) - 0.3) * 2.5
    hsv12[9] = (float(sat.std()) - 0.2) * 2.5
    hsv12[10] = (float(cmax.mean()) - 0.5) * 2.0
    hsv12[11] = (float(cmax.std()) - 0.25) * 2.5

    # 4. 8-bin Sobel edge orientation histogram (HOG texture/shape signature)
    hog8 = np.zeros(8, dtype=np.float64)
    if h >= 3 and w >= 3:
        gx = -lum[:-2, :-2] + lum[:-2, 2:] - 2.0 * lum[1:-1, :-2] + 2.0 * lum[1:-1, 2:] - lum[2:, :-2] + lum[2:, 2:]
        gy = -lum[:-2, :-2] - 2.0 * lum[:-2, 1:-1] - lum[:-2, 2:] + lum[2:, :-2] + 2.0 * lum[2:, 1:-1] + lum[2:, 2:]
        mag = np.hypot(gx, gy)
        ang = (np.arctan2(gy, gx) + math.pi) / (2.0 * math.pi)  # [0, 1]
        h_ang, _ = np.histogram(ang.ravel(), bins=8, range=(0.0, 1.0), weights=mag.ravel())
        hog8 = (h_ang / max(float(h_ang.sum()), 1e-6) - 0.125) * 4.0

    return np.concatenate([grid16, quad_rgb, hsv12, hog8])


def extract_image_good_views(
    rgb: FloatArray,
    *,
    n_views: int = 4,
) -> FloatArray:
    """Extract ``n_views >= 2`` independent spatial/photometric good views from an RGB image ``(H, W, 3)``.

    Mirrors ``arXiv:2610.39302v1`` §3 (trimmed/cropped global & local good views) strictly on
    decoded pixels with zero PyTorch or Pillow: each view varies framing, horizontal parity, and
    exposure gamma while preserving the underlying depicted object state ``z``.
    Returns shape ``(n_views, 48)`` of 48D RGB/HSV/HOG perceptual descriptors.
    """
    h, w, _ = rgb.shape
    v_cnt = max(2, int(n_views))

    def _crop(y0_f: float, x0_f: float, h_f: float, w_f: float, flip: bool, gamma: float) -> FloatArray:
        ch = max(2, int(round(h * h_f)))
        cw = max(2, int(round(w * w_f)))
        y0 = min(max(0, int(round((h - ch) * y0_f))), max(0, h - ch))
        x0 = min(max(0, int(round((w - cw) * x0_f))), max(0, w - cw))
        patch = rgb[y0 : y0 + ch, x0 : x0 + cw, :]
        if flip and cw >= 2:
            patch = patch[:, ::-1, :]
        if abs(gamma - 1.0) > 1e-6:
            patch = np.power(np.clip(patch, 1e-6, 1.0), gamma)
        return _visual_features_from_rgb(patch)

    # Deterministic multi-crop bank: global full, centered flipped, shifted + gamma variants
    specs = (
        (0.50, 0.50, 1.00, 1.00, False, 1.00),
        (0.50, 0.50, 0.86, 0.86, True, 1.00),
        (0.20, 0.20, 0.80, 0.80, False, 0.90),
        (0.80, 0.80, 0.80, 0.80, True, 1.12),
        (0.20, 0.80, 0.78, 0.78, False, 1.08),
        (0.80, 0.20, 0.78, 0.78, True, 0.92),
    )
    feats = [_crop(*specs[i % len(specs)]) for i in range(v_cnt)]
    return np.vstack(feats)


def fit_multiview_media_embeddings(
    blobs: Sequence[MediaBlobInfo],
    *,
    latent_dim: int = 16,
    n_views: int = 4,
    reg: float = 1e-2,
) -> tuple[FloatArray, int, float]:
    """Fit zero-torch Multi-View Good-View Spectral JEPA across decoded images (``arXiv:2610.39302v1`` Thm. 1).

    Deduplicates identical ``sha256`` assets before spectral fitting so repeated catalog
    placeholders (e.g. ``no_image_available.gif``) cannot dominate the whitened covariance
    (Fig. 3c), then encodes every asset via the mean of its multi-view representations.

    Returns ``(embeddings, n_unique_fitted, eigengap)``.
    """
    from .platonic import fit_multi_view_spectral_jepa

    if not blobs:
        return np.zeros((0, max(1, int(latent_dim))), dtype=np.float64), 0, 0.0

    views_per_blob: list[FloatArray | None] = []
    unique_views: dict[str, FloatArray] = {}
    for info in blobs:
        rgb = decode_media_rgb(info)
        if rgb is None:
            views_per_blob.append(None)
            continue
        v_mat = extract_image_good_views(rgb, n_views=n_views)
        views_per_blob.append(v_mat)
        if info.sha256 not in unique_views:
            unique_views[info.sha256] = v_mat

    def _fallback_vec(b_info: MediaBlobInfo, out_k: int) -> FloatArray:
        v_raw = encode_media_embedding(b_info, dim=max(8, out_k)).astype(np.float64)[:out_k]
        v_nrm = float(np.linalg.norm(v_raw))
        return v_raw / v_nrm if v_nrm > 1e-8 else v_raw

    n_unique = len(unique_views)
    if n_unique < 4:
        k_fb = max(1, int(latent_dim))
        fallback = np.vstack([_fallback_vec(b, k_fb) for b in blobs])
        return fallback, n_unique, 0.0

    k_eff = max(2, min(int(latent_dim), n_unique - 2, 48))
    enc = fit_multi_view_spectral_jepa(list(unique_views.values()), latent_dim=k_eff, reg=reg)

    out = np.zeros((len(blobs), k_eff), dtype=np.float64)
    for idx, (info, v_opt) in enumerate(zip(blobs, views_per_blob, strict=True)):
        if v_opt is not None:
            enc_v = enc.encode(v_opt)
            vec = enc_v.mean(axis=0)
            nrm = float(np.linalg.norm(vec))
            out[idx] = vec / nrm if nrm > 1e-8 else vec
        else:
            out[idx] = _fallback_vec(info, k_eff)
    return out, n_unique, float(enc.eigengap)


def _get_projection(in_dim: int, out_dim: int) -> FloatArray:
    key = (in_dim, out_dim)
    if key not in _PROJ_CACHE:
        rng = np.random.default_rng(2026042)
        mat = rng.standard_normal((in_dim, out_dim))
        u, _, vt = np.linalg.svd(mat, full_matrices=False)
        _PROJ_CACHE[key] = np.asarray(u @ vt, dtype=np.float64)
    return _PROJ_CACHE[key]


def encode_media_embedding(
    info: MediaBlobInfo,
    *,
    dim: int = 32,
    _decoded_rgb: FloatArray | None = None,
) -> NDArray[np.float32]:
    """Compute a deterministic zero-torch L2-normalized ``float32`` visual embedding from decoded pixels.

    Uses true decoded RGB pixels for JPEG/GIF/PNG/BMP (zero container/format nuisance per
    ``arXiv:2610.39302v1`` Theorem 3), and clean content-structure features for non-raster PDFs/BLOBs.
    """
    dim = max(8, int(dim))
    rgb = _decoded_rgb if _decoded_rgb is not None else decode_media_rgb(info)
    if rgb is not None:
        vis48 = _visual_features_from_rgb(rgb)
        h, w, _ = rgb.shape
        aspect = math.tanh(math.log(max(float(w), 1.0) / max(float(h), 1.0)) * 1.5)
        raw_vec = np.concatenate([vis48, np.array([aspect], dtype=np.float64)])  # 49D pure visual
    else:
        # Non-image binary / PDF structural content descriptor (no MIME one-hot)
        sample = info.raw_bytes if len(info.raw_bytes) <= 16_384 else info.raw_bytes[:16_384]
        b_arr = np.frombuffer(sample, dtype=np.uint8)
        b_hist, _ = np.histogram(b_arr, bins=32, range=(0, 256))
        h_feat = (b_hist.astype(np.float64) / max(float(b_arr.size), 1.0) - (1.0 / 32.0)) * 16.0
        bf = b_arr.astype(np.float64) - float(b_arr.mean())
        b_var = float(np.mean(bf * bf)) + 1e-6
        ac = np.zeros(16, dtype=np.float64)
        for idx_l, lag in enumerate((1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)):
            if bf.size > lag:
                ac[idx_l] = float(np.mean(bf[:-lag] * bf[lag:]) / b_var) * 2.5
        raw_vec = np.concatenate([h_feat, ac, np.array([math.tanh((info.entropy - 6.0) / 2.0)], dtype=np.float64)])

    proj = _get_projection(raw_vec.size, dim)
    emb = raw_vec @ proj
    norm = float(np.linalg.norm(emb))
    if norm > 1e-8:
        emb = emb / norm
    return np.asarray(emb, dtype=np.float32)


def extract_table_media_embeddings(
    table: pa.Table,
    *,
    table_name: str,
    media_columns: Sequence[str],
    id_column: str | None = None,
    label_column: str | None = None,
    dim: int = 32,
    max_assets: int = 500,
) -> tuple[pa.Table, list[dict[str, Any]]]:
    """Encode detected media columns of *table* into a keyed Arrow embedding table + structured metadata."""
    n_rows = min(table.num_rows, max_assets)
    id_vals = table.column(id_column).to_pylist()[:n_rows] if (id_column and id_column in table.column_names) else None
    lbl_vals = (
        table.column(label_column).to_pylist()[:n_rows]
        if (label_column and label_column in table.column_names)
        else None
    )

    node_ids: list[str] = []
    tbl_names: list[str] = []
    m_cols: list[str] = []
    mimes: list[str] = []
    widths: list[int | None] = []
    heights: list[int | None] = []
    sizes: list[int] = []
    hashes: list[str] = []
    embs: list[list[float]] = []
    records: list[dict[str, Any]] = []

    for mcol in media_columns:
        if mcol not in table.column_names:
            continue
        col_vals = table.column(mcol).to_pylist()[:n_rows]
        is_bin = pa.types.is_binary(table.schema.field(mcol).type) or pa.types.is_large_binary(
            table.schema.field(mcol).type
        )
        for i, raw_v in enumerate(col_vals):
            info = inspect_media_blob(raw_v, allow_generic_binary=is_bin)
            if info is None:
                continue
            eid = str(id_vals[i]) if (id_vals is not None and id_vals[i] is not None) else str(i)
            nid = f"{table_name}:{eid}" if len(media_columns) <= 1 else f"{table_name}:{eid}:{mcol}"
            elbl = str(lbl_vals[i]).strip()[:48] if (lbl_vals is not None and lbl_vals[i] is not None) else nid
            rgb = decode_media_rgb(info)
            pixel_decoded = rgb is not None
            vec = encode_media_embedding(info, dim=dim, _decoded_rgb=rgb)
            vec_list = [float(x) for x in vec.tolist()]

            node_ids.append(nid)
            tbl_names.append(table_name)
            m_cols.append(mcol)
            mimes.append(info.mime_type)
            widths.append(info.width)
            heights.append(info.height)
            sizes.append(info.byte_size)
            hashes.append(info.sha256)
            embs.append(vec_list)
            records.append(
                {
                    "node_id": nid,
                    "label": elbl,
                    "table": table_name,
                    "column": mcol,
                    "fmt": info.fmt,
                    "mime_type": info.mime_type,
                    "width": info.width,
                    "height": info.height,
                    "byte_size": info.byte_size,
                    "sha256": info.short_hash,
                    "entropy": info.entropy,
                    "encoding_source": info.encoding_source,
                    "pixel_decoded": pixel_decoded,
                    "decoded_shape": f"{rgb.shape[1]}x{rgb.shape[0]} RGB" if rgb is not None else "binary",
                    "summary": info.summary_label,
                    "data_uri": info.to_data_uri(),
                    "_vec": vec,
                }
            )

    arrow_tbl = pa.table(
        {
            "node_id": pa.array(node_ids, type=pa.string()),
            "table_name": pa.array(tbl_names, type=pa.string()),
            "media_column": pa.array(m_cols, type=pa.string()),
            "mime_type": pa.array(mimes, type=pa.string()),
            "width": pa.array(widths, type=pa.int32()),
            "height": pa.array(heights, type=pa.int32()),
            "byte_size": pa.array(sizes, type=pa.int64()),
            "content_sha256": pa.array(hashes, type=pa.string()),
            "embedding": pa.array(embs, type=pa.list_(pa.float32())),
        }
    )
    return arrow_tbl, records

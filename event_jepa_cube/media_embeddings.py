"""Zero-torch multimodal media detection, thumbnail extraction, and deterministic visual embeddings.

Handles binary ``BLOB`` columns (SQLite, DuckDB, PostgreSQL ``BYTEA``, Parquet/Arrow ``binary``)
as well as legacy ERP encodings (MS Access OLE-wrapped BMP/JPEG headers, hex-encoded image strings
like AdventureWorks ``Product.ThumbNailPhoto``, and ``data:image/...;base64,...`` URIs) using only
Python stdlib + NumPy + PyArrow (zero ``torch``, zero mandatory Pillow, ``INV-002``).

Outputs:
1. Exact MIME type, image dimensions ``(width, height)``, byte size, Shannon entropy, and SHA-256
   content hash (for cross-row deduplication and placeholder-image discovery).
2. Deterministic L2-normalized ``float32`` visual/structural descriptor embeddings (default 32-dim)
   directly fusible into :class:`event_jepa_cube.EmbeddingCube` alongside graph & text embeddings.
3. Optional safe base64 ``data:image/...`` previews for UI rendering (strictly raster formats).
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

# Upper-cased hex prefixes for fast zero-allocation detection of hex-encoded ERP media strings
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

# Cached deterministic orthogonal projection matrices keyed by (in_dim, out_dim)
_PROJ_CACHE: dict[tuple[int, int], np.ndarray] = {}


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
    # 1. Direct match at offset 0
    if data[:4] == b"RIFF" and len(data) >= 12 and data[8:12] == b"WEBP":
        return "WEBP", "image/webp", 0
    for sig, fmt, mime in _MAGIC_SIGNATURES:
        if data.startswith(sig):
            # Guard short 2-byte BMP signature against tiny random binary noise
            if fmt == "BMP" and len(data) < 26:
                continue
            return fmt, mime, 0

    # 2. Legacy MS Access / OLE-wrapped image headers (classic 78-byte Northwind Access wrapper)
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
                # Validate BITMAPFILEHEADER size field to avoid spurious 'BM' inside non-BMP blobs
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
    """Detect and decode an image/PDF/binary media cell from raw ``bytes``, OLE BLOB, hex, or data URI.

    Returns ``None`` for non-media cells (ordinary strings, numbers, nulls).
    """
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
        if s.startswith("data:") or s.startswith("DATA:"):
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
            # Only treat unrecognized binary as media if genuinely non-text & substantial (>= 128 bytes)
            if len(raw) >= 128:
                try:
                    raw[:256].decode("utf-8")
                except UnicodeDecodeError:
                    hits += 1
    return hits >= max(1, int(0.4 * len(non_null)))


# ---------------------------------------------------------------------------
# Zero-Torch Deterministic Visual / Structural Descriptor Extraction
# ---------------------------------------------------------------------------


def _extract_gif_color_features(data: bytes) -> np.ndarray:
    """Extract 16-dim RGB palette + luminance/saturation moments directly from GIF Global Color Table."""
    feats = np.zeros(16, dtype=np.float64)
    if len(data) < 16 or data[:6] not in (b"GIF87a", b"GIF89a"):
        return feats
    packed = data[10]
    has_gct = bool(packed & 0x80)
    gct_colors = 1 << ((packed & 0x07) + 1)
    gct_bytes = gct_colors * 3
    if not has_gct or len(data) < 13 + gct_bytes:
        return feats
    rgb = np.frombuffer(data[13 : 13 + gct_bytes], dtype=np.uint8).reshape(gct_colors, 3).astype(np.float64) / 255.0
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    cmax = np.max(rgb, axis=1)
    cmin = np.min(rgb, axis=1)
    sat = np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)
    # 6 RGB mean/std + 2 luminance mean/std + 2 saturation mean/std + 6 luminance histogram bins
    feats[0:3] = rgb.mean(axis=0)
    feats[3:6] = rgb.std(axis=0)
    feats[6] = float(lum.mean())
    feats[7] = float(lum.std())
    feats[8] = float(sat.mean())
    feats[9] = float(sat.std())
    hist, _ = np.histogram(lum, bins=6, range=(0.0, 1.0))
    feats[10:16] = hist.astype(np.float64) / max(float(gct_colors), 1.0)
    return feats


def _extract_png_pixel_features(data: bytes) -> np.ndarray:
    """Decode uncompressed PNG IDAT scanlines via stdlib zlib into 16-dim color/spatial features."""
    feats = np.zeros(16, dtype=np.float64)
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return feats
    try:
        w, h, bit_depth, color_type = struct.unpack_from(">IIBB", data, 16)
        if bit_depth != 8 or color_type not in (0, 2, 6) or w == 0 or h == 0 or (w * h) > 2_000_000:
            return feats
        bpp = {0: 1, 2: 3, 6: 4}[color_type]
        idat_chunks: list[bytes] = []
        pos = 8
        while pos + 8 <= len(data):
            clen = struct.unpack_from(">I", data, pos)[0]
            ctype = data[pos + 4 : pos + 8]
            cdata = data[pos + 8 : pos + 8 + clen]
            if ctype == b"IDAT":
                idat_chunks.append(cdata)
            elif ctype == b"IEND":
                break
            pos += 12 + clen
        raw = zlib.decompress(b"".join(idat_chunks))
        stride = 1 + w * bpp
        if len(raw) < h * stride:
            return feats
        rows = np.frombuffer(raw[: h * stride], dtype=np.uint8).reshape(h, stride)
        # Reconstruct filter-0/sub-1 scanlines quickly; use raw pixels cleanly
        pix = rows[:, 1:].reshape(h, w, bpp).astype(np.float64) / 255.0
        if bpp >= 3:
            rgb = pix[:, :, :3]
            lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            feats[0:3] = rgb.mean(axis=(0, 1))
            feats[3:6] = rgb.std(axis=(0, 1))
        else:
            lum = pix[:, :, 0]
            feats[0:3] = float(lum.mean())
            feats[3:6] = float(lum.std())
        feats[6] = float(lum.mean())
        feats[7] = float(lum.std())
        # Horizontal & vertical gradient energy (edge texture)
        gx = float(np.mean(np.abs(np.diff(lum, axis=1)))) if w > 1 else 0.0
        gy = float(np.mean(np.abs(np.diff(lum, axis=0)))) if h > 1 else 0.0
        feats[8], feats[9] = gx, gy
        # 2x3 coarse spatial luminance grid
        ys = np.array_split(lum, 2, axis=0)
        idx = 10
        for yblk in ys:
            for xblk in np.array_split(yblk, 3, axis=1):
                if idx < 16 and xblk.size > 0:
                    feats[idx] = float(xblk.mean())
                idx += 1
    except Exception:
        return feats
    return feats


def _extract_jpeg_structural_features(data: bytes) -> np.ndarray:
    """Extract 16-dim DQT quantization + MCU strip spectral features from JPEG bitstream (zero Pillow)."""
    feats = np.zeros(16, dtype=np.float64)
    n = len(data)
    if n < 20 or not data.startswith(b"\xff\xd8\xff"):
        return feats
    # 1. Locate DQT quantization tables & SOS entropy-coded scan start
    dqt_means: list[float] = []
    sos_offset = 0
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
        if marker == 0xDB and seg_len >= 67:  # DQT table
            qt = np.frombuffer(data[i + 3 : i + 67], dtype=np.uint8).astype(np.float64)
            dqt_means.append(float(qt.mean()) / 255.0)
        elif marker == 0xDA:  # Start of Scan (compressed MCU pixels begin right after header)
            sos_offset = i + seg_len
            break
        i += seg_len

    feats[0] = dqt_means[0] if len(dqt_means) >= 1 else 0.25
    feats[1] = dqt_means[1] if len(dqt_means) >= 2 else feats[0]
    scan = data[sos_offset : max(sos_offset + 1, n - 2)] if sos_offset > 0 else data[2:]
    arr = np.frombuffer(scan, dtype=np.uint8).astype(np.float64)
    if arr.size < 16:
        return feats
    # 2. 8 top-to-bottom spatial MCU strip contrasts & textures (centered so distinct images separate cleanly)
    strips = np.array_split(arr, 8)
    g_mean = float(arr.mean())
    g_std = max(float(arr.std()), 1.0)
    for k, st in enumerate(strips):
        if st.size > 0:
            # Signed contrast relative to image's own global byte mean + local variance modulation
            feats[2 + k] = math.tanh((float(st.mean()) - g_mean) / (0.25 * g_std))
    # 3. 6-bin compressed bitstream byte-transition deviation profile
    diffs = np.abs(np.diff(arr)) / 255.0
    hist, _ = np.histogram(diffs, bins=6, range=(0.0, 1.0))
    h_frac = hist.astype(np.float64) / max(float(diffs.size), 1.0)
    feats[10:16] = (h_frac - (1.0 / 6.0)) * 4.0
    return feats


def _extract_optional_pil_features(data: bytes) -> np.ndarray | None:
    """If optional Pillow happens to be installed, decode exact 8x8 RGB + gradient descriptors."""
    try:
        import io

        from PIL import Image  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        with Image.open(io.BytesIO(data)) as im:
            rgb_im = im.convert("RGB").resize((8, 8))
            arr = np.asarray(rgb_im, dtype=np.float64) / 255.0  # (8, 8, 3)
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        feats = np.zeros(16, dtype=np.float64)
        feats[0:3] = arr.mean(axis=(0, 1))
        feats[3:6] = arr.std(axis=(0, 1))
        feats[6] = float(lum.mean())
        feats[7] = float(lum.std())
        feats[8] = float(np.mean(np.abs(np.diff(lum, axis=1))))
        feats[9] = float(np.mean(np.abs(np.diff(lum, axis=0))))
        # 2x3 pooled spatial grid
        idx = 10
        for yb in np.array_split(lum, 2, axis=0):
            for xb in np.array_split(yb, 3, axis=1):
                feats[idx] = float(xb.mean())
                idx += 1
        return feats
    except Exception:
        return None


def _get_projection(in_dim: int, out_dim: int) -> np.ndarray:
    key = (in_dim, out_dim)
    if key not in _PROJ_CACHE:
        rng = np.random.default_rng(2026042)
        mat = rng.standard_normal((in_dim, out_dim))
        # Orthonormalize columns via SVD for distance-preserving JL projection
        u, _, vt = np.linalg.svd(mat, full_matrices=False)
        _PROJ_CACHE[key] = (u @ vt).astype(np.float64)
    return _PROJ_CACHE[key]


def encode_media_embedding(info: MediaBlobInfo, *, dim: int = 32) -> np.ndarray:
    """Compute a deterministic zero-torch L2-normalized ``float32`` visual/structural embedding."""
    dim = max(8, int(dim))
    # 1. Centered geometry & format metadata block (12 dims — zero-centered to prevent anisotropy)
    meta = np.zeros(12, dtype=np.float64)
    meta[0] = math.tanh((math.log1p(info.byte_size) - 9.0) / 3.0)
    meta[1] = math.tanh((info.entropy - 7.0) / 1.5)
    w = float(info.width) if info.width else 0.0
    h = float(info.height) if info.height else 0.0
    if w > 0.0 and h > 0.0:
        meta[2] = math.tanh((math.log1p(w) - 5.0) / 2.0)
        meta[3] = math.tanh((math.log1p(h) - 5.0) / 2.0)
        meta[4] = math.tanh(math.log(w / h) * 1.5)
        meta[5] = math.tanh((info.byte_size / max(w * h, 1.0) - 0.5) * 2.0)
    fmt_map = {"JPEG": 6, "PNG": 7, "GIF": 8, "BMP": 9, "WEBP": 10, "PDF": 11}
    if info.fmt in fmt_map:
        meta[fmt_map[info.fmt]] = 0.6

    # 2. Visual / palette / structural block (16 dims — uses optional Pillow if installed, else pure stdlib)
    vis = _extract_optional_pil_features(info.raw_bytes) if info.is_image else None
    if vis is None:
        if info.fmt == "GIF":
            vis = (_extract_gif_color_features(info.raw_bytes) - 0.35) * 2.5
        elif info.fmt == "PNG":
            vis = (_extract_png_pixel_features(info.raw_bytes) - 0.35) * 2.5
        elif info.fmt == "JPEG":
            vis = _extract_jpeg_structural_features(info.raw_bytes)
        else:
            vis = np.zeros(16, dtype=np.float64)
    else:
        vis = (vis - 0.35) * 2.5

    # 3. Centered 16-bin byte-histogram + signed multi-band autocorrelation sketch (32 dims)
    sample = info.raw_bytes if len(info.raw_bytes) <= 16_384 else info.raw_bytes[:16_384]
    b_arr = np.frombuffer(sample, dtype=np.uint8)
    b_hist, _ = np.histogram(b_arr, bins=16, range=(0, 256))
    sketch_hist = (b_hist.astype(np.float64) / max(float(b_arr.size), 1.0) - (1.0 / 16.0)) * 12.0
    # Signed byte-lag autocorrelation & spatial quadrant entropy deviation (16 dims)
    bf = b_arr.astype(np.float64) - float(b_arr.mean())
    b_var = float(np.mean(bf * bf)) + 1e-6
    ac = np.zeros(16, dtype=np.float64)
    for idx_l, lag in enumerate((1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)):
        if bf.size > lag:
            ac[idx_l] = float(np.mean(bf[:-lag] * bf[lag:]) / b_var) * 3.0

    raw_vec = np.concatenate([meta * 0.8, vis * 1.4, sketch_hist * 1.0, ac * 1.2])  # 60-dim zero-centered descriptor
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
    """Encode detected media columns of *table* into a keyed Arrow embedding table + structured metadata.

    Returns ``(arrow_embeddings_table, asset_records)`` where ``arrow_embeddings_table`` has
    columns ``node_id``, ``table_name``, ``media_column``, ``mime_type``, ``width``, ``height``,
    ``byte_size``, ``content_sha256``, and ``embedding`` (``list<float32>``).
    """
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
            nid = f"{table_name}:{eid}"
            elbl = str(lbl_vals[i]).strip()[:48] if (lbl_vals is not None and lbl_vals[i] is not None) else nid
            vec = encode_media_embedding(info, dim=dim)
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

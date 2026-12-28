#!/usr/bin/env python3
"""Streaming Unsloth GGUF -> NInfer v2 (.ninfer) converter for Muse-Glimmer-1.5-30B.

Converts:
  - Text GGUF   : Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf (or UD-IQ4_XS / Q4_K_M / Q8_0 / BF16)
  - DFlash2 GGUF: dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf (optional)
  - Vision GGUF : mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf / BF16 / Q4_K_M (optional)

into a single memory-mapped NInfer v2 (.ninfer) artifact optimized for AMD Radeon
Wave32 Q4G64_F16S / W8G32_F16S RowSplit kernels and TP2 sharding (RDNA2/RDNA3/RDNA4).

Large matrices are converted in width-dependent row batches. Output is published
atomically after the complete payload has been written and checked.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import mmap
import os
import tempfile
from pathlib import Path
import struct
import sys
import time
from typing import Any, Iterator

import numpy as np


# ---- NInfer v2 Container Constants (matches src/artifact/reader.cpp) --------

NINFER_MAGIC = b"NINFER\x00\x02"
NINFER_PREFIX = struct.Struct("<8sQ")
PAYLOAD_ALIGNMENT = 4096
PLANE_ALIGNMENT = 256
K_ALIGNMENT = 128

# Limit each decoded FP32 batch, leaving room for quantization intermediates.
DECODE_BATCH_BYTES = 8 << 20


def rows_per_batch(k: int) -> int:
    if k <= 0:
        raise ValueError("matrix width must be positive")
    return max(1, DECODE_BATCH_BYTES // (align_up(k, K_ALIGNMENT) * 4))

MODEL_ID = "meta-models/Muse-Glimmer-1.5-30B"
WEIGHTS_ID = "groupwise-q4-rocm"

# ---- GGML Tensor Types ------------------------------------------------------

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_BF16 = 30

# (block_size_elements, type_size_bytes)
GGML_BLOCK_INFO: dict[int, tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q4_1: (32, 20),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
    GGML_TYPE_IQ4_XS: (256, 136),
    GGML_TYPE_BF16: (1, 2),
}

# IQ4_XS non-linear 4-bit lookup table (exact match to ggml-quants.c kvalues_iq4nl)
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


# ---- Minimal Streaming GGUF Reader (pure Python + mmap + NumPy) -------------


@dataclass(frozen=True, slots=True)
class GgufTensorInfo:
    name: str
    dims: tuple[int, ...]  # GGML order (ne[0], ne[1], ...); row-major shape is dims[::-1]
    ggml_type: int
    rel_offset: int

    @property
    def shape_rm(self) -> tuple[int, ...]:
        """Row-major shape matching PyTorch / NInfer conventions: (rows, cols) for 2D."""
        return tuple(reversed(self.dims))

    @property
    def numel(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        bs, ts = GGML_BLOCK_INFO[self.ggml_type]
        if self.numel % bs != 0:
            raise ValueError(f"Tensor {self.name}: numel {self.numel} not divisible by block {bs}")
        return (self.numel // bs) * ts


class GgufReader:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._fp = path.open("rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, GgufTensorInfo] = {}
        self.data_offset: int = 0
        self._parse_header()

    def close(self) -> None:
        self._mm.close()
        self._fp.close()

    def __enter__(self) -> "GgufReader":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _parse_header(self) -> None:
        mm = self._mm
        pos = 0
        magic = mm[pos : pos + 4]
        if magic != b"GGUF":
            raise ValueError(f"{self.path}: invalid GGUF magic {magic!r}")
        pos += 4
        version, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, pos)
        pos += 20
        if version not in (2, 3):
            raise ValueError(f"{self.path}: unsupported GGUF version {version}")

        def read_str() -> str:
            nonlocal pos
            (length,) = struct.unpack_from("<Q", mm, pos)
            pos += 8
            s = mm[pos : pos + length].decode("utf-8", errors="surrogateescape")
            pos += length
            return s

        scalar_fmts = {
            0: "<B",
            1: "<b",
            2: "<H",
            3: "<h",
            4: "<I",
            5: "<i",
            6: "<f",
            7: "<?",
            10: "<Q",
            11: "<q",
            12: "<d",
        }
        scalar_sizes = {k: struct.calcsize(v) for k, v in scalar_fmts.items()}

        def read_val(vtype: int) -> Any:
            nonlocal pos
            if vtype == 8:
                return read_str()
            if vtype == 9:
                etype, elen = struct.unpack_from("<IQ", mm, pos)
                pos += 12
                if etype in scalar_fmts:
                    nbytes = scalar_sizes[etype] * elen
                    arr = np.frombuffer(mm, dtype=np.dtype(scalar_fmts[etype]), count=elen, offset=pos)
                    pos += nbytes
                    return arr.tolist() if elen <= 256 else arr.copy()
                return [read_val(etype) for _ in range(elen)]
            fmt = scalar_fmts[vtype]
            (val,) = struct.unpack_from(fmt, mm, pos)
            pos += scalar_sizes[vtype]
            return val

        for _ in range(n_kv):
            key = read_str()
            (vtype,) = struct.unpack_from("<I", mm, pos)
            pos += 4
            self.kv[key] = read_val(vtype)

        for _ in range(n_tensors):
            name = read_str()
            (nd,) = struct.unpack_from("<I", mm, pos)
            pos += 4
            dims = struct.unpack_from(f"<{nd}Q", mm, pos)
            pos += 8 * nd
            ttype, rel_off = struct.unpack_from("<IQ", mm, pos)
            pos += 12
            self.tensors[name] = GgufTensorInfo(name, dims, ttype, rel_off)

        alignment = int(self.kv.get("general.alignment", 32))
        self.data_offset = align_up(pos, alignment)

    def raw_bytes(self, name: str) -> memoryview:
        info = self.tensors[name]
        start = self.data_offset + info.rel_offset
        return memoryview(self._mm)[start : start + info.nbytes]

    def read_f32(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        raw = np.frombuffer(self.raw_bytes(name), dtype=np.uint8)
        arr = dequantize_ggml(raw, info.ggml_type, info.numel)
        return arr.reshape(info.shape_rm)

    def read_f32_rows(self, name: str, row_start: int, row_count: int) -> np.ndarray:
        """Stream-dequantize rows [row_start, row_start + row_count) of a 2D tensor without
        allocating the full FP32 matrix."""
        info = self.tensors[name]
        assert len(info.shape_rm) == 2
        n_rows, k = info.shape_rm
        assert 0 <= row_start <= row_start + row_count <= n_rows
        bs, ts = GGML_BLOCK_INFO[info.ggml_type]
        if k % bs != 0:
            raise ValueError(f"{name}: row length {k} is not aligned to GGML block {bs}")
        row_bytes = (k // bs) * ts
        start = self.data_offset + info.rel_offset + row_start * row_bytes
        end = start + row_count * row_bytes
        raw = np.frombuffer(memoryview(self._mm)[start:end], dtype=np.uint8)
        return dequantize_ggml(raw, info.ggml_type, row_count * k).reshape(row_count, k)


# ---- Vectorized GGML Dequantizers (exact match to llama.cpp ggml-quants.c) --


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def _f32_to_bf16_u16_rne(arr: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = x.view(np.uint32)
    nan_mask = (u32 & 0x7FFFFFFF) > 0x7F800000
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = ((u32 + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)
    nan_bits = ((u32 >> 16) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(nan_mask, nan_bits, rounded)


def dequantize_q4_0(raw: np.ndarray, numel: int) -> np.ndarray:
    nb = numel // 32
    blocks = raw.reshape(nb, 18)
    d = blocks[:, 0:2].view(np.float16).astype(np.float32)  # [nb, 1]
    qs = blocks[:, 2:18]                                    # [nb, 16]
    lo = ((qs & 0x0F).astype(np.int8) - 8).astype(np.float32)
    hi = ((qs >> 4).astype(np.int8) - 8).astype(np.float32)
    out = np.empty((nb, 32), dtype=np.float32)
    out[:, 0:16] = lo * d
    out[:, 16:32] = hi * d
    return out.reshape(numel)


def dequantize_q4_1(raw: np.ndarray, numel: int) -> np.ndarray:
    nb = numel // 32
    blocks = raw.reshape(nb, 20)
    d = blocks[:, 0:2].view(np.float16).astype(np.float32)  # [nb, 1]
    m = blocks[:, 2:4].view(np.float16).astype(np.float32)  # [nb, 1]
    qs = blocks[:, 4:20]                                    # [nb, 16]
    lo = (qs & 0x0F).astype(np.float32)
    hi = (qs >> 4).astype(np.float32)
    out = np.empty((nb, 32), dtype=np.float32)
    out[:, 0:16] = lo * d + m
    out[:, 16:32] = hi * d + m
    return out.reshape(numel)


def dequantize_q8_0(raw: np.ndarray, numel: int) -> np.ndarray:
    nb = numel // 32
    blocks = raw.reshape(nb, 34)
    d = blocks[:, :2].view(np.float16).astype(np.float32)  # [nb, 1]
    qs = blocks[:, 2:].view(np.int8).astype(np.float32)    # [nb, 32]
    return (qs * d).reshape(numel)


def _unpack_k4_scales(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack 8 6-bit scales and 8 6-bit mins from 12-byte Q4_K/Q5_K scale block."""
    # scales: [nb, 12] uint8
    nb = scales.shape[0]
    sc = np.empty((nb, 8), dtype=np.uint8)
    m = np.empty((nb, 8), dtype=np.uint8)
    sc[:, 0:4] = scales[:, 0:4] & 0x3F
    m[:, 0:4] = scales[:, 4:8] & 0x3F
    sc[:, 4:8] = (scales[:, 8:12] & 0x0F) | ((scales[:, 0:4] >> 6) << 4)
    m[:, 4:8] = (scales[:, 8:12] >> 4) | ((scales[:, 4:8] >> 6) << 4)
    return sc.astype(np.float32), m.astype(np.float32)


def dequantize_q4_k(raw: np.ndarray, numel: int) -> np.ndarray:
    nb = numel // 256
    blocks = raw.reshape(nb, 144)
    d = blocks[:, 0:2].view(np.float16).astype(np.float32)      # [nb, 1]
    dmin = blocks[:, 2:4].view(np.float16).astype(np.float32)   # [nb, 1]
    sc, m = _unpack_k4_scales(blocks[:, 4:16])                  # [nb, 8], [nb, 8]
    qs = blocks[:, 16:144].reshape(nb, 4, 32)                   # 4 chunks of 64 values
    lo = (qs & 0x0F).astype(np.float32)                         # [nb, 4, 32]
    hi = (qs >> 4).astype(np.float32)                           # [nb, 4, 32]

    out = np.empty((nb, 8, 32), dtype=np.float32)
    d_sc = d * sc        # [nb, 8]
    dm_m = dmin * m      # [nb, 8]
    out[:, 0::2, :] = lo * d_sc[:, 0::2, None] - dm_m[:, 0::2, None]
    out[:, 1::2, :] = hi * d_sc[:, 1::2, None] - dm_m[:, 1::2, None]
    return out.reshape(numel)


def dequantize_q5_k(raw: np.ndarray, numel: int) -> np.ndarray:
    nb = numel // 256
    blocks = raw.reshape(nb, 176)
    d = blocks[:, 0:2].view(np.float16).astype(np.float32)
    dmin = blocks[:, 2:4].view(np.float16).astype(np.float32)
    sc, m = _unpack_k4_scales(blocks[:, 4:16])
    qh = blocks[:, 16:48]                                       # [nb, 32]
    qs = blocks[:, 48:176].reshape(nb, 4, 32)                   # [nb, 4, 32]

    out = np.empty((nb, 8, 32), dtype=np.float32)
    d_sc = d * sc
    dm_m = dmin * m
    for c in range(4):
        bit_lo = np.uint8(1 << (2 * c))
        bit_hi = np.uint8(1 << (2 * c + 1))
        q_lo = (qs[:, c, :] & 0x0F).astype(np.float32) + np.where((qh & bit_lo) != 0, 16.0, 0.0)
        q_hi = (qs[:, c, :] >> 4).astype(np.float32) + np.where((qh & bit_hi) != 0, 16.0, 0.0)
        out[:, 2 * c, :] = q_lo * d_sc[:, 2 * c, None] - dm_m[:, 2 * c, None]
        out[:, 2 * c + 1, :] = q_hi * d_sc[:, 2 * c + 1, None] - dm_m[:, 2 * c + 1, None]
    return out.reshape(numel)


def dequantize_q6_k(raw: np.ndarray, numel: int) -> np.ndarray:
    nb = numel // 256
    blocks = raw.reshape(nb, 210)
    ql = blocks[:, 0:128].reshape(nb, 2, 64)
    qh = blocks[:, 128:192].reshape(nb, 2, 32)
    sc = blocks[:, 192:208].view(np.int8).astype(np.float32).reshape(nb, 16)
    d = blocks[:, 208:210].view(np.float16).astype(np.float32)  # [nb, 1]

    out = np.empty((nb, 2, 4, 32), dtype=np.float32)
    for half in range(2):
        ql_h = ql[:, half, :]   # [nb, 64]
        qh_h = qh[:, half, :]   # [nb, 32]
        q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int16) - 32
        q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32
        q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32
        q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32

        sb = half * 8
        for idx, q in enumerate((q1, q2, q3, q4)):
            s0 = (d * sc[:, sb + idx * 2 : sb + idx * 2 + 1])      # [nb, 1] for 0..15
            s1 = (d * sc[:, sb + idx * 2 + 1 : sb + idx * 2 + 2])  # [nb, 1] for 16..31
            out[:, half, idx, 0:16] = q[:, 0:16] * s0
            out[:, half, idx, 16:32] = q[:, 16:32] * s1
    return out.reshape(numel)


def dequantize_iq4_xs(raw: np.ndarray, numel: int) -> np.ndarray:
    nb = numel // 256
    blocks = raw.reshape(nb, 136)
    d = blocks[:, 0:2].view(np.float16).astype(np.float32)          # [nb, 1]
    scales_h = blocks[:, 2:4].view(np.uint16)[:, 0]                 # [nb]
    scales_l = blocks[:, 4:8]                                       # [nb, 4]
    qs = blocks[:, 8:136].reshape(nb, 8, 16)                        # [nb, 8, 16]

    out = np.empty((nb, 8, 32), dtype=np.float32)
    for ib in range(8):
        sl = (scales_l[:, ib // 2] >> (4 * (ib & 1))) & 0x0F
        sh = ((scales_h >> (2 * ib)) & 0x03).astype(np.uint8)
        ls = (sl | (sh << 4)).astype(np.int32) - 32
        dl = d[:, 0] * ls.astype(np.float32)                        # [nb]
        q_lo = KVALUES_IQ4NL[qs[:, ib, :] & 0x0F]
        q_hi = KVALUES_IQ4NL[qs[:, ib, :] >> 4]
        out[:, ib, 0:16] = q_lo * dl[:, None]
        out[:, ib, 16:32] = q_hi * dl[:, None]
    return out.reshape(numel)


def dequantize_ggml(raw: np.ndarray, ggml_type: int, numel: int) -> np.ndarray:
    if ggml_type == GGML_TYPE_F32:
        return raw.view(np.float32).copy()
    if ggml_type == GGML_TYPE_F16:
        return raw.view(np.float16).astype(np.float32)
    if ggml_type == GGML_TYPE_BF16:
        return _bf16_u16_to_f32(raw.view(np.uint16))
    if ggml_type == GGML_TYPE_Q4_0:
        return dequantize_q4_0(raw, numel)
    if ggml_type == GGML_TYPE_Q4_1:
        return dequantize_q4_1(raw, numel)
    if ggml_type == GGML_TYPE_Q8_0:
        return dequantize_q8_0(raw, numel)
    if ggml_type == GGML_TYPE_Q4_K:
        return dequantize_q4_k(raw, numel)
    if ggml_type == GGML_TYPE_Q5_K:
        return dequantize_q5_k(raw, numel)
    if ggml_type == GGML_TYPE_Q6_K:
        return dequantize_q6_k(raw, numel)
    if ggml_type == GGML_TYPE_IQ4_XS:
        return dequantize_iq4_xs(raw, numel)
    raise ValueError(f"Unsupported GGML tensor type: {ggml_type}")


# ---- NInfer RowSplit Q4G64_F16S & W8G32_F16S Packers (Exact C++ Layout) -----


def _pack_q4g64_chunk(w_chunk: np.ndarray, k_pad: int) -> tuple[bytes, bytes, float]:
    n, k = w_chunk.shape
    groups = k_pad // 64
    if k_pad != k:
        w = np.zeros((n, k_pad), dtype=np.float32)
        w[:, :k] = w_chunk
    else:
        w = np.ascontiguousarray(w_chunk, dtype=np.float32)

    wg = w.reshape(n, groups, 64)
    amax = np.max(np.abs(wg), axis=2)
    scales_f16 = np.where(amax > 0.0, amax / 7.0, 0.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv_scale = np.divide(1.0, scales_f32, out=np.zeros_like(scales_f32), where=scales_f32 > 0.0)
    q = np.clip(np.rint(wg * inv_scale[:, :, None]), -8, 7).astype(np.int8)

    sample_rows = min(n, 64)
    ref_s = wg[:sample_rows]
    rec_s = q[:sample_rows].astype(np.float32) * scales_f32[:sample_rows, :, None]
    sig_pow = float(np.sum(ref_s * ref_s))
    err_pow = float(np.sum((ref_s - rec_s) ** 2))
    sqnr_db = 99.9 if err_pow <= 1e-30 else float(10.0 * np.log10(max(sig_pow, 1e-30) / err_pow))

    nibbles = (q.astype(np.uint8) & np.uint8(0x0F)).reshape(n, groups, 32, 2)
    packed = (nibbles[:, :, :, 0] | (nibbles[:, :, :, 1] << np.uint8(4))).astype(np.uint8)
    return packed.tobytes(), scales_f16.tobytes(), sqnr_db


def stream_write_rowsplit(
    fp: Any, row_iter: Iterator[np.ndarray], n_rows: int, k: int, *, group_size: int
) -> float:
    """Write the two planes in bounded batches, padding only at plane boundaries."""
    k_pad = align_up(k, K_ALIGNMENT)
    groups = k_pad // group_size
    code_bytes = n_rows * groups * 32
    scale_bytes = n_rows * groups * 2
    start = fp.tell()
    scale_start = start + align_up(code_bytes, PLANE_ALIGNMENT)
    pack = _pack_q4g64_chunk if group_size == 64 else _pack_w8g32_chunk
    rows = 0
    sqnr_first = 99.9
    for chunk in row_iter:
        if chunk.shape[1] != k or rows + len(chunk) > n_rows:
            raise ValueError("inconsistent row-split input shape")
        codes, scales, sq = pack(chunk, k_pad)
        if rows == 0:
            sqnr_first = sq
        fp.seek(start + rows * groups * 32)
        fp.write(codes)
        fp.seek(scale_start + rows * groups * 2)
        fp.write(scales)
        rows += len(chunk)
    if rows != n_rows:
        raise ValueError(f"expected {n_rows} rows, got {rows}")
    fp.write(b"\x00" * (align_up(scale_bytes, PLANE_ALIGNMENT) - scale_bytes))
    return sqnr_first


def stream_write_q4g64_rowsplit(
    fp: Any, row_iter: Iterator[np.ndarray], n_rows: int, k: int
) -> float:
    return stream_write_rowsplit(fp, row_iter, n_rows, k, group_size=64)


def pack_q4g64_rowsplit(weight_f32: np.ndarray) -> tuple[bytes, float]:
    """Pack [N, K] float32 matrix into NInfer `Q4G64_F16S` + `row-split-k128-v1`.

    Returns (payload_bytes, sqnr_db_sample).
    Matches src/artifact/storage_layouts.cpp and src/ops/rocm/rdna4_kernels.cu:
      - k_pad = align_up(K, 128), groups = k_pad // 64
      - per group of 64: scale = max(|w|) / 7.0 (FP16), q = clip(round(w / scale), -8, 7)
      - nibble encoding: (q & 0x0f), decoded via ((nibble ^ 8) - 8)
      - plane 0 (base):  N * groups * 32 bytes (256B aligned)
      - plane 1 (scale): N * groups * 2 bytes  (256B aligned)
    """
    assert weight_f32.ndim == 2
    n, k = weight_f32.shape
    k_pad = align_up(k, K_ALIGNMENT)
    groups = k_pad // 64

    if k_pad != k:
        w = np.zeros((n, k_pad), dtype=np.float32)
        w[:, :k] = weight_f32
    else:
        w = np.ascontiguousarray(weight_f32, dtype=np.float32)

    wg = w.reshape(n, groups, 64)
    amax = np.max(np.abs(wg), axis=2)  # [n, groups]
    scales_f16 = np.where(amax > 0.0, amax / 7.0, 0.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv_scale = np.divide(1.0, scales_f32, out=np.zeros_like(scales_f32), where=scales_f32 > 0.0)

    q = np.clip(np.rint(wg * inv_scale[:, :, None]), -8, 7).astype(np.int8)
    # Sample SQNR on first <= 64 rows for conversion quality telemetry
    sample_rows = min(n, 64)
    ref_s = wg[:sample_rows]
    rec_s = q[:sample_rows].astype(np.float32) * scales_f32[:sample_rows, :, None]
    sig_pow = float(np.sum(ref_s * ref_s))
    err_pow = float(np.sum((ref_s - rec_s) ** 2))
    sqnr_db = 99.9 if err_pow <= 1e-30 else float(10.0 * np.log10(max(sig_pow, 1e-30) / err_pow))

    nibbles = (q.astype(np.uint8) & np.uint8(0x0F)).reshape(n, groups, 32, 2)
    packed = (nibbles[:, :, :, 0] | (nibbles[:, :, :, 1] << np.uint8(4))).astype(np.uint8)

    base_bytes = packed.tobytes()
    scale_bytes = scales_f16.tobytes()

    base_aligned = align_up(len(base_bytes), PLANE_ALIGNMENT)
    scale_aligned = align_up(len(scale_bytes), PLANE_ALIGNMENT)
    buf = bytearray(base_aligned + scale_aligned)
    buf[0 : len(base_bytes)] = base_bytes
    buf[base_aligned : base_aligned + len(scale_bytes)] = scale_bytes
    return bytes(buf), sqnr_db


def _pack_w8g32_chunk(weight_f32: np.ndarray, k_pad: int) -> tuple[bytes, bytes, float]:
    n, k = weight_f32.shape
    groups = k_pad // 32

    if k_pad != k:
        w = np.zeros((n, k_pad), dtype=np.float32)
        w[:, :k] = weight_f32
    else:
        w = np.ascontiguousarray(weight_f32, dtype=np.float32)

    wg = w.reshape(n, groups, 32)
    amax = np.max(np.abs(wg), axis=2)
    scales_f16 = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv_scale = np.divide(1.0, scales_f32, out=np.zeros_like(scales_f32), where=scales_f32 > 0.0)

    q = np.clip(np.rint(wg * inv_scale[:, :, None]), -127, 127).astype(np.int8)

    sample_rows = min(n, 64)
    ref_s = wg[:sample_rows]
    rec_s = q[:sample_rows].astype(np.float32) * scales_f32[:sample_rows, :, None]
    sig_pow = float(np.sum(ref_s * ref_s))
    err_pow = float(np.sum((ref_s - rec_s) ** 2))
    sqnr_db = 99.9 if err_pow <= 1e-30 else float(10.0 * np.log10(max(sig_pow, 1e-30) / err_pow))

    return q.tobytes(), scales_f16.tobytes(), sqnr_db


def pack_w8g32_rowsplit(weight_f32: np.ndarray) -> tuple[bytes, float]:
    k_pad = align_up(weight_f32.shape[1], K_ALIGNMENT)
    base_bytes, scale_bytes, sqnr_db = _pack_w8g32_chunk(weight_f32, k_pad)
    base_aligned = align_up(len(base_bytes), PLANE_ALIGNMENT)
    scale_aligned = align_up(len(scale_bytes), PLANE_ALIGNMENT)
    buf = bytearray(base_aligned + scale_aligned)
    buf[0 : len(base_bytes)] = base_bytes
    buf[base_aligned : base_aligned + len(scale_bytes)] = scale_bytes
    return bytes(buf), sqnr_db


def pack_bf16_contiguous(arr_f32: np.ndarray) -> bytes:
    return _f32_to_bf16_u16_rne(arr_f32).tobytes()


def pack_f32_contiguous(arr_f32: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr_f32, dtype=np.float32).tobytes()


# ---- Streaming NInfer v2 Writer ---------------------------------------------


@dataclass
class _PendingEntry:
    meta: dict[str, Any]
    size: int


class StreamingNInferWriter:
    """Plan the directory, then atomically publish a fully written sibling file."""

    def __init__(self, out_path: Path, model_id: str, weights_id: str) -> None:
        self.out_path = out_path
        self.model_id = model_id
        self.weights_id = weights_id
        self._entries: list[dict[str, Any]] = []
        self._producers: list[Any] = []

    @staticmethod
    def _tensor_nbytes(shape: tuple[int, ...], fmt: str, layout: str) -> int:
        if layout == "contiguous-le-v1":
            elem_b = {"BF16": 2, "FP32": 4, "I32": 4}[fmt]
            n = 1
            for d in shape:
                n *= d
            return n * elem_b
        if layout == "row-split-k128-v1":
            n, k = shape
            k_pad = align_up(k, K_ALIGNMENT)
            if fmt == "Q4G64_F16S":
                g = k_pad // 64
                return align_up(n * g * 32, PLANE_ALIGNMENT) + align_up(n * g * 2, PLANE_ALIGNMENT)
            if fmt == "W8G32_F16S":
                g = k_pad // 32
                return align_up(n * g * 32, PLANE_ALIGNMENT) + align_up(n * g * 2, PLANE_ALIGNMENT)
        raise ValueError(f"Unsupported format/layout: {fmt}/{layout}")

    def add_streaming_tensor(
        self, name: str, shape: tuple[int, ...], fmt: str, layout: str, stream_writer: Any
    ) -> None:
        nbytes = self._tensor_nbytes(shape, fmt, layout)
        self._entries.append(
            {
                "name": name,
                "kind": "tensor",
                "shape": list(shape),
                "format": fmt,
                "layout": layout,
                "offset": 0,
                "bytes": nbytes,
            }
        )
        self._producers.append(("stream", stream_writer))

    def add_tensor(
        self, name: str, shape: tuple[int, ...], fmt: str, layout: str, producer: Any
    ) -> None:
        nbytes = self._tensor_nbytes(shape, fmt, layout)
        self._entries.append(
            {
                "name": name,
                "kind": "tensor",
                "shape": list(shape),
                "format": fmt,
                "layout": layout,
                "offset": 0,
                "bytes": nbytes,
            }
        )
        self._producers.append(("bytes", producer))

    def add_resource(self, name: str, payload: bytes) -> None:
        self._entries.append(
            {
                "name": name,
                "kind": "resource",
                "encoding": "raw-bytes-v1",
                "offset": 0,
                "bytes": len(payload),
            }
        )
        self._producers.append(("bytes", lambda p=payload: (p, None)))

    def write(self, verbose: bool = True) -> dict[str, Any]:
        # Offsets in the NInfer v2 JSON directory are relative to payload_start
        # (align_up(16 + len(header_bytes), 4096)), per src/artifact/reader.cpp.
        cur = 0
        for entry in self._entries:
            cur = align_up(cur, PAYLOAD_ALIGNMENT)
            entry["offset"] = cur
            cur += entry["bytes"]
        doc = {
            "identity": {"model_id": self.model_id, "weights_id": self.weights_id},
            "objects": self._entries,
        }
        header_bytes = json.dumps(doc, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        payload_start = align_up(NINFER_PREFIX.size + len(header_bytes), PAYLOAD_ALIGNMENT)

        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        sqnrs: list[float] = []
        t0 = time.monotonic()
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.out_path.parent, prefix=f".{self.out_path.name}.", suffix=".tmp",
                delete=False,
            ) as fp:
                temporary = Path(fp.name)
                total_bytes = self._write_payload(fp, header_bytes, payload_start, sqnrs, verbose, t0)
                fp.flush()
                if os.fstat(fp.fileno()).st_size != payload_start + cur:
                    raise RuntimeError("unexpected final artifact size")
                os.fsync(fp.fileno())
            os.replace(temporary, self.out_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

        return {
            "total_bytes": total_bytes,
            "object_count": len(self._entries),
            "min_sqnr_db": min(sqnrs) if sqnrs else 99.9,
            "mean_sqnr_db": float(np.mean(sqnrs)) if sqnrs else 99.9,
            "seconds": time.monotonic() - t0,
        }

    def _write_payload(
        self, fp: Any, header_bytes: bytes, payload_start: int, sqnrs: list[float], verbose: bool, t0: float
    ) -> int:
        fp.write(NINFER_PREFIX.pack(NINFER_MAGIC, len(header_bytes)))
        fp.write(header_bytes)
        for idx, (entry, (mode, prod)) in enumerate(zip(self._entries, self._producers)):
            target_off = payload_start + entry["offset"]
            cur_pos = fp.tell()
            if target_off > cur_pos:
                fp.write(b"\x00" * (target_off - cur_pos))
            start_pos = fp.tell()
            if mode == "stream":
                sqnr = prod(fp)
                written = fp.tell() - start_pos
                if written != entry["bytes"]:
                    raise RuntimeError(
                        f"{entry['name']}: expected {entry['bytes']} bytes, wrote {written}"
                    )
            else:
                data, sqnr = prod()
                if len(data) != entry["bytes"]:
                    raise RuntimeError(
                        f"{entry['name']}: expected {entry['bytes']} bytes, got {len(data)}"
                    )
                fp.write(data)
            if sqnr is not None:
                sqnrs.append(sqnr)
            if verbose and ((idx + 1) % 50 == 0 or idx + 1 == len(self._entries)):
                elapsed = time.monotonic() - t0
                gb = fp.tell() / (1024**3)
                print(
                    f"  [{idx + 1:4d}/{len(self._entries)}] {gb:5.2f} GiB written "
                    f"({elapsed:5.1f}s) - {entry['name']}",
                    flush=True,
                )
        return fp.tell()


# ---- Muse-Glimmer 1.5 Conversion Plan ---------------------------------------


def _build_tokenizer_resources(text_gguf: GgufReader) -> tuple[bytes, bytes, bytes]:
    tokens = text_gguf.kv.get("tokenizer.ggml.tokens", [])
    token_types = text_gguf.kv.get("tokenizer.ggml.token_type", [])
    if isinstance(token_types, np.ndarray):
        token_types = token_types.tolist()
    merges = text_gguf.kv.get("tokenizer.ggml.merges", [])
    chat_template = str(text_gguf.kv.get("tokenizer.chat_template", ""))

    vocab_payload = json.dumps(
        {
            "model": text_gguf.kv.get("tokenizer.ggml.model", "gpt2"),
            "pre": text_gguf.kv.get("tokenizer.ggml.pre", "inkling2"),
            "bos_token_id": int(text_gguf.kv.get("tokenizer.ggml.bos_token_id", 200000)),
            "eos_token_id": int(text_gguf.kv.get("tokenizer.ggml.eos_token_id", 200001)),
            "eot_token_id": int(text_gguf.kv.get("tokenizer.ggml.eot_token_id", 200008)),
            "pad_token_id": int(text_gguf.kv.get("tokenizer.ggml.padding_token_id", 200018)),
            "tokens": list(tokens),
            "token_types": list(token_types),
        },
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    merges_payload = ("\n".join(merges)).encode("utf-8")
    template_payload = chat_template.encode("utf-8")
    return vocab_payload, merges_payload, template_payload


def convert_muse_glimmer_1_5(
    text_gguf_path: Path,
    out_path: Path,
    dflash_gguf_path: Path | None = None,
    mmproj_gguf_path: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    for source in (text_gguf_path, dflash_gguf_path, mmproj_gguf_path):
        if source is not None and (source.resolve() == out_path.resolve() or
                                   (out_path.exists() and source.samefile(out_path))):
            raise ValueError("output must be different from each input GGUF")
    with GgufReader(text_gguf_path) as text_r:
        arch = text_r.kv.get("general.architecture", "")
        if arch != "muse-glimmer":
            raise ValueError(f"Expected general.architecture='muse-glimmer', got {arch!r}")

        n_layers = int(text_r.kv["muse-glimmer.block_count"])
        hidden = int(text_r.kv["muse-glimmer.embedding_length"])
        ffn = int(text_r.kv["muse-glimmer.feed_forward_length"])
        n_heads = int(text_r.kv["muse-glimmer.attention.head_count"])
        n_kv_heads = int(text_r.kv["muse-glimmer.attention.head_count_kv"])
        head_dim = int(text_r.kv.get("muse-glimmer.attention.key_length", 128))
        vocab = text_r.tensors["token_embd.weight"].shape_rm[0]
        swa_window = int(text_r.kv.get("muse-glimmer.attention.sliding_window", 2048))
        swa_pattern = [bool(x) for x in text_r.kv.get("muse-glimmer.attention.sliding_window_pattern", [])]
        if not swa_pattern:
            swa_pattern = [(i % 4) != 3 for i in range(n_layers)]
        rms_eps = float(text_r.kv.get("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5))
        rope_theta = float(text_r.kv.get("muse-glimmer.rope.freq_base", 500000.0))
        logit_scale = float(text_r.kv.get("muse-glimmer.logit_scale", 0.19611613513818404))
        softcap = float(text_r.kv.get("muse-glimmer.final_logit_softcapping", 20.0))

        dflash_r = GgufReader(dflash_gguf_path) if dflash_gguf_path else None
        mmproj_r = GgufReader(mmproj_gguf_path) if mmproj_gguf_path else None
        try:
            writer = StreamingNInferWriter(out_path, MODEL_ID, WEIGHTS_ID)

            # ---- Metadata & Tokenizer resources ----
            cfg: dict[str, Any] = {
                "model_id": MODEL_ID,
                "weights_id": WEIGHTS_ID,
                "text": {
                    "layers": n_layers,
                    "hidden": hidden,
                    "intermediate": ffn,
                    "vocab_size": vocab,
                    "query_heads": n_heads,
                    "kv_heads": n_kv_heads,
                    "head_dim": head_dim,
                    "sliding_window": swa_window,
                    "sliding_window_pattern": swa_pattern,
                    "rms_norm_eps": rms_eps,
                    "post_norm_eps": 1e-8,
                    "rope_theta": rope_theta,
                    "logit_scale": logit_scale,
                    "final_logit_softcapping": softcap,
                    "max_context": int(text_r.kv.get("muse-glimmer.context_length", 1048576)),
                    "bos_token_id": int(text_r.kv.get("tokenizer.ggml.bos_token_id", 200000)),
                    "eos_token_id": int(text_r.kv.get("tokenizer.ggml.eos_token_id", 200001)),
                    "eot_token_id": int(text_r.kv.get("tokenizer.ggml.eot_token_id", 200008)),
                    "pad_token_id": int(text_r.kv.get("tokenizer.ggml.padding_token_id", 200018)),
                    "image_token_id": 200092,
                    "video_token_id": 200091,
                },
                "has_dflash": dflash_r is not None,
                "has_vision": mmproj_r is not None,
            }

            if dflash_r is not None:
                cfg["dflash"] = {
                    "layers": int(dflash_r.kv["dflash.block_count"]),
                    "hidden": int(dflash_r.kv["dflash.embedding_length"]),
                    "intermediate": int(dflash_r.kv["dflash.feed_forward_length"]),
                    "query_heads": int(dflash_r.kv["dflash.attention.head_count"]),
                    "kv_heads": int(dflash_r.kv["dflash.attention.head_count_kv"]),
                    "head_dim": int(dflash_r.kv.get("dflash.attention.key_length", 128)),
                    "block_size": int(dflash_r.kv.get("dflash.block_size", 16)),
                    "conv_kernel_size": int(dflash_r.kv.get("dflash.conv_kernel_size", 2)),
                    "conv_group_size": int(dflash_r.kv.get("dflash.conv_group_size", 16)),
                    "selector_rank": int(dflash_r.kv.get("dflash.selector_rank", 256)),
                    "selector_top_k": int(dflash_r.kv.get("dflash.selector_top_k", 16)),
                    "target_layers": [int(x) for x in dflash_r.kv["dflash.target_layers"]],
                    "sliding_window": int(dflash_r.kv.get("dflash.attention.sliding_window", 2048)),
                    "rope_theta": float(dflash_r.kv.get("dflash.rope.freq_base", 500000.0)),
                    "rms_norm_eps": float(dflash_r.kv.get("dflash.attention.layer_norm_rms_epsilon", 1e-5)),
                    "mask_token_id": int(dflash_r.kv.get("tokenizer.ggml.mask_token_id", 201818)),
                }

            if mmproj_r is not None:
                cfg["vision"] = {
                    "layers": int(mmproj_r.kv["clip.vision.block_count"]),
                    "hidden": int(mmproj_r.kv["clip.vision.embedding_length"]),
                    "intermediate": int(mmproj_r.kv["clip.vision.feed_forward_length"]),
                    "heads": int(mmproj_r.kv["clip.vision.attention.head_count"]),
                    "patch_size": int(mmproj_r.kv["clip.vision.patch_size"]),
                    "spatial_merge_size": int(mmproj_r.kv.get("clip.vision.spatial_merge_size", 2)),
                    "projection_dim": int(mmproj_r.kv["clip.vision.projection_dim"]),
                    "layer_norm_eps": float(mmproj_r.kv.get("clip.vision.attention.layer_norm_epsilon", 1e-5)),
                    "image_mean": [float(x) for x in mmproj_r.kv.get("clip.vision.image_mean", [0.5, 0.5, 0.5])],
                    "image_std": [float(x) for x in mmproj_r.kv.get("clip.vision.image_std", [0.5, 0.5, 0.5])],
                    "projector_type": str(mmproj_r.kv.get("clip.vision.projector_type", "muse-glimmer-1.5")),
                    "sparse_factor": 4,
                    "video_pool_factor": 2,
                    "rope_theta": 10000.0,
                }

            writer.add_resource(
                "muse_glimmer.config.json",
                json.dumps(cfg, indent=2, ensure_ascii=True).encode("utf-8"),
            )
            vocab_b, merges_b, tmpl_b = _build_tokenizer_resources(text_r)
            writer.add_resource("tokenizer.vocab.json", vocab_b)
            writer.add_resource("tokenizer.merges.txt", merges_b)
            writer.add_resource("tokenizer.chat_template.jinja", tmpl_b)

            def _iter_rows(reader: GgufReader, src_name: str) -> Iterator[np.ndarray]:
                n_rows, width = reader.tensors[src_name].shape_rm
                batch = rows_per_batch(width)
                for r0 in range(0, n_rows, batch):
                    yield reader.read_f32_rows(src_name, r0, min(batch, n_rows - r0))

            def _iter_rows_concat(
                reader: GgufReader, src_a: str, src_b: str
            ) -> Iterator[np.ndarray]:
                yield from _iter_rows(reader, src_a)
                yield from _iter_rows(reader, src_b)

            def add_q4(dst_name: str, reader: GgufReader, src_name: str) -> None:
                n_rows, k = reader.tensors[src_name].shape_rm
                writer.add_streaming_tensor(
                    dst_name,
                    (n_rows, k),
                    "Q4G64_F16S",
                    "row-split-k128-v1",
                    lambda fp, r=reader, s=src_name, nr=n_rows, kk=k: stream_write_q4g64_rowsplit(
                        fp, _iter_rows(r, s), nr, kk
                    ),
                )

            def add_q4_concat(
                dst_name: str, reader: GgufReader, src_a: str, src_b: str
            ) -> None:
                sa = reader.tensors[src_a].shape_rm
                sb = reader.tensors[src_b].shape_rm
                assert sa[1] == sb[1]
                n_rows, k = sa[0] + sb[0], sa[1]
                writer.add_streaming_tensor(
                    dst_name,
                    (n_rows, k),
                    "Q4G64_F16S",
                    "row-split-k128-v1",
                    lambda fp, r=reader, a=src_a, b=src_b, nr=n_rows, kk=k: stream_write_q4g64_rowsplit(
                        fp, _iter_rows_concat(r, a, b), nr, kk
                    ),
                )

            def add_w8(dst_name: str, reader: GgufReader, src_name: str) -> None:
                shape = reader.tensors[src_name].shape_rm
                writer.add_streaming_tensor(
                    dst_name, shape, "W8G32_F16S", "row-split-k128-v1",
                    lambda fp: stream_write_rowsplit(
                        fp, _iter_rows(reader, src_name), *shape, group_size=32
                    ),
                )

            def add_bf16(dst_name: str, reader: GgufReader, src_name: str) -> None:
                shape = reader.tensors[src_name].shape_rm
                if len(shape) == 2:
                    def write_bf16(fp: Any) -> None:
                        for chunk in _iter_rows(reader, src_name):
                            fp.write(pack_bf16_contiguous(chunk))
                    writer.add_streaming_tensor(
                        dst_name, shape, "BF16", "contiguous-le-v1", write_bf16
                    )
                    return
                writer.add_tensor(
                    dst_name,
                    shape,
                    "BF16",
                    "contiguous-le-v1",
                    lambda r=reader, s=src_name: (pack_bf16_contiguous(r.read_f32(s)), None),
                )

            def add_f32(dst_name: str, reader: GgufReader, src_name: str) -> None:
                shape = reader.tensors[src_name].shape_rm
                writer.add_tensor(
                    dst_name,
                    shape,
                    "FP32",
                    "contiguous-le-v1",
                    lambda r=reader, s=src_name: (pack_f32_contiguous(r.read_f32(s)), None),
                )

            # ---- Text 52 Layers ----
            add_q4("text.embedding", text_r, "token_embd.weight")
            add_bf16("text.final_norm", text_r, "output_norm.weight")
            add_q4("text.output_head", text_r, "output.weight")

            for i in range(n_layers):
                p = f"text.layers.{i}"
                b = f"blk.{i}"
                add_bf16(f"{p}.attn_norm", text_r, f"{b}.attn_norm.weight")
                add_bf16(f"{p}.attn_post_norm", text_r, f"{b}.post_attention_norm.weight")
                add_q4(f"{p}.attn.q", text_r, f"{b}.attn_q.weight")
                add_q4(f"{p}.attn.gate", text_r, f"{b}.attn_gate.weight")
                add_q4(f"{p}.attn.k", text_r, f"{b}.attn_k.weight")
                add_q4(f"{p}.attn.v", text_r, f"{b}.attn_v.weight")
                add_bf16(f"{p}.attn.q_norm", text_r, f"{b}.attn_q_norm.weight")
                add_bf16(f"{p}.attn.k_norm", text_r, f"{b}.attn_k_norm.weight")
                add_q4(f"{p}.attn.o", text_r, f"{b}.attn_output.weight")
                add_bf16(f"{p}.ffn_norm", text_r, f"{b}.ffn_norm.weight")
                add_bf16(f"{p}.ffn_post_norm", text_r, f"{b}.post_ffw_norm.weight")
                add_q4_concat(f"{p}.mlp.gate_up", text_r, f"{b}.ffn_gate.weight", f"{b}.ffn_up.weight")
                add_q4(f"{p}.mlp.down", text_r, f"{b}.ffn_down.weight")

            # ---- DFlash2 Drafter (optional) ----
            if dflash_r is not None:
                df_layers = cfg["dflash"]["layers"]
                add_q4("dflash.fc", dflash_r, "fc.weight")
                add_bf16("dflash.enc_output_norm", dflash_r, "enc.output_norm.weight")
                add_bf16("dflash.output_norm", dflash_r, "output_norm.weight")
                add_bf16("dflash.selector_hidden", dflash_r, "selector_hidden.weight")
                add_bf16("dflash.selector_prev", dflash_r, "selector_predecessor.weight")
                add_bf16("dflash.selector_next", dflash_r, "selector_successor.weight")
                for i in range(df_layers):
                    p = f"dflash.layers.{i}"
                    b = f"blk.{i}"
                    add_bf16(f"{p}.attn_norm", dflash_r, f"{b}.attn_norm.weight")
                    add_bf16(f"{p}.ffn_norm", dflash_r, f"{b}.ffn_norm.weight")
                    add_bf16(f"{p}.attn.q_norm", dflash_r, f"{b}.attn_q_norm.weight")
                    add_bf16(f"{p}.attn.k_norm", dflash_r, f"{b}.attn_k_norm.weight")
                    add_q4(f"{p}.attn.q", dflash_r, f"{b}.attn_q.weight")
                    add_q4(f"{p}.attn.k", dflash_r, f"{b}.attn_k.weight")
                    add_q4(f"{p}.attn.v", dflash_r, f"{b}.attn_v.weight")
                    add_q4(f"{p}.attn.o", dflash_r, f"{b}.attn_output.weight")
                    add_q4_concat(
                        f"{p}.mlp.gate_up", dflash_r, f"{b}.ffn_gate.weight", f"{b}.ffn_up.weight"
                    )
                    add_q4(f"{p}.mlp.down", dflash_r, f"{b}.ffn_down.weight")
                    add_f32(f"{p}.attn_conv_base", dflash_r, f"{b}.attn_conv_base")
                    add_bf16(f"{p}.attn_conv_proj", dflash_r, f"{b}.attn_conv_proj.weight")
                    add_f32(f"{p}.ffn_conv_base", dflash_r, f"{b}.ffn_conv_base")
                    add_bf16(f"{p}.ffn_conv_proj", dflash_r, f"{b}.ffn_conv_proj.weight")

            # ---- Vision ViT-G/14 mmproj (optional) ----
            if mmproj_r is not None:
                v_layers = cfg["vision"]["layers"]
                add_bf16("vision.patch_embd_0", mmproj_r, "v.patch_embd.weight")
                if "v.patch_embd.weight.1" in mmproj_r.tensors:
                    add_bf16("vision.patch_embd_1", mmproj_r, "v.patch_embd.weight.1")
                add_bf16("vision.position_embd", mmproj_r, "v.position_embd.weight")
                if "v.pre_ln.weight" in mmproj_r.tensors:
                    add_bf16("vision.pre_ln.weight", mmproj_r, "v.pre_ln.weight")
                    add_bf16("vision.pre_ln.bias", mmproj_r, "v.pre_ln.bias")
                if "v.post_ln.weight" in mmproj_r.tensors:
                    add_bf16("vision.post_ln.weight", mmproj_r, "v.post_ln.weight")
                    add_bf16("vision.post_ln.bias", mmproj_r, "v.post_ln.bias")
                for i in range(v_layers):
                    p = f"vision.layers.{i}"
                    b = f"v.blk.{i}"
                    add_bf16(f"{p}.ln1.weight", mmproj_r, f"{b}.ln1.weight")
                    add_bf16(f"{p}.ln1.bias", mmproj_r, f"{b}.ln1.bias")
                    add_bf16(f"{p}.ln2.weight", mmproj_r, f"{b}.ln2.weight")
                    add_bf16(f"{p}.ln2.bias", mmproj_r, f"{b}.ln2.bias")
                    add_w8(f"{p}.attn.q", mmproj_r, f"{b}.attn_q.weight")
                    add_bf16(f"{p}.attn.q.bias", mmproj_r, f"{b}.attn_q.bias")
                    add_w8(f"{p}.attn.k", mmproj_r, f"{b}.attn_k.weight")
                    add_bf16(f"{p}.attn.k.bias", mmproj_r, f"{b}.attn_k.bias")
                    add_w8(f"{p}.attn.v", mmproj_r, f"{b}.attn_v.weight")
                    add_bf16(f"{p}.attn.v.bias", mmproj_r, f"{b}.attn_v.bias")
                    add_w8(f"{p}.attn.o", mmproj_r, f"{b}.attn_out.weight")
                    add_bf16(f"{p}.attn.o.bias", mmproj_r, f"{b}.attn_out.bias")
                    add_w8(f"{p}.ffn.up", mmproj_r, f"{b}.ffn_up.weight")
                    add_bf16(f"{p}.ffn.up.bias", mmproj_r, f"{b}.ffn_up.bias")
                    add_w8(f"{p}.ffn.down", mmproj_r, f"{b}.ffn_down.weight")
                    add_bf16(f"{p}.ffn.down.bias", mmproj_r, f"{b}.ffn_down.bias")
                add_w8("vision.mm.0", mmproj_r, "mm.0.weight")
                add_w8("vision.mm.1", mmproj_r, "mm.1.weight")
                add_w8("vision.mm.2", mmproj_r, "mm.2.weight")

            if verbose:
                print(
                    f"Converting Muse-Glimmer-1.5 ({n_layers}L text"
                    f"{', +DFlash2' if dflash_r else ''}"
                    f"{', +Vision' if mmproj_r else ''}) -> {out_path}",
                    flush=True,
                )
            stats = writer.write(verbose=verbose)
            if verbose:
                print(
                    f"Done: {stats['total_bytes'] / (1024**3):.2f} GiB, "
                    f"{stats['object_count']} objects, "
                    f"SQNR min={stats['min_sqnr_db']:.2f} dB mean={stats['mean_sqnr_db']:.2f} dB, "
                    f"time={stats['seconds']:.1f}s",
                    flush=True,
                )
            return stats
        finally:
            if dflash_r is not None:
                dflash_r.close()
            if mmproj_r is not None:
                mmproj_r.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert Unsloth Muse-Glimmer-1.5 GGUF(s) to NInfer v2 (.ninfer) for ROCm"
    )
    ap.add_argument("--text-gguf", required=True, type=Path, help="Path to Muse-Glimmer-1.5 text GGUF")
    ap.add_argument("--dflash-gguf", type=Path, default=None, help="Optional DFlash2 drafter GGUF")
    ap.add_argument("--mmproj-gguf", type=Path, default=None, help="Optional Vision mmproj GGUF")
    ap.add_argument("--output", "-o", required=True, type=Path, help="Output .ninfer artifact path")
    ap.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = ap.parse_args(argv)
    convert_muse_glimmer_1_5(
        text_gguf_path=args.text_gguf,
        out_path=args.output,
        dflash_gguf_path=args.dflash_gguf,
        mmproj_gguf_path=args.mmproj_gguf,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Unit tests for Muse-Glimmer-1.5 GGUF dequantization, NInfer Q4G64/W8G32 packing, and v2 container."""

from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from tools.convert.muse_glimmer_1_5.convert_gguf import (
    GGML_TYPE_BF16,
    GGML_TYPE_F32,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q8_0,
    NINFER_MAGIC,
    NINFER_PREFIX,
    StreamingNInferWriter,
    rows_per_batch,
    stream_write_rowsplit,
    align_up,
    convert_muse_glimmer_1_5,
    dequantize_q4_k,
    dequantize_q8_0,
    pack_q4g64_rowsplit,
    pack_w8g32_rowsplit,
)


def _write_synthetic_gguf(path: Path, kv: dict[str, tuple[int, object]], tensors: list[tuple[str, tuple[int, ...], int, bytes]]) -> None:
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kv))

    def put_str(s: str) -> None:
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    def put_val(vt: int, val: object) -> None:
        if vt == 4:
            buf.extend(struct.pack("<I", int(val)))
        elif vt == 6:
            buf.extend(struct.pack("<f", float(val)))
        elif vt == 7:
            buf.extend(struct.pack("<?", bool(val)))
        elif vt == 8:
            put_str(str(val))
        elif vt == 9:
            etype, items = val  # type: ignore[misc]
            buf.extend(struct.pack("<IQ", etype, len(items)))
            for it in items:
                put_val(etype, it)
        else:
            raise ValueError(vt)

    for k, (vt, v) in kv.items():
        put_str(k)
        buf.extend(struct.pack("<I", vt))
        put_val(vt, v)

    rel_off = 0
    for name, dims, ttype, raw in tensors:
        put_str(name)
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", ttype, rel_off))
        rel_off = align_up(rel_off + len(raw), 32)

    data_start = align_up(len(buf), 32)
    buf.extend(b"\x00" * (data_start - len(buf)))
    for _, _, _, raw in tensors:
        buf.extend(raw)
        pad = align_up(len(raw), 32) - len(raw)
        if pad:
            buf.extend(b"\x00" * pad)

    path.write_bytes(buf)


def _make_q4_k_bytes(rows: int, cols: int, rng: np.random.Generator) -> bytes:
    assert cols % 256 == 0
    nb = (rows * cols) // 256
    out = bytearray(nb * 144)
    for b in range(nb):
        off = b * 144
        out[off : off + 2] = np.float16(0.05).tobytes()
        out[off + 2 : off + 4] = np.float16(0.02).tobytes()
        out[off + 4 : off + 16] = rng.integers(1, 32, size=12, dtype=np.uint8).tobytes()
        out[off + 16 : off + 144] = rng.integers(0, 256, size=128, dtype=np.uint8).tobytes()
    return bytes(out)


class TestMuseGlimmerConverter(unittest.TestCase):
    def test_interrupted_output_is_never_published(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "weights.ninfer"
            out.write_bytes(b"previous model")
            writer = StreamingNInferWriter(out, "model", "weights")

            def interrupt(fp):
                fp.write(b"incomplete")
                raise OSError("disk full")

            writer.add_streaming_tensor("x", (128,), "BF16", "contiguous-le-v1", interrupt)
            with self.assertRaisesRegex(OSError, "disk full"):
                writer.write(verbose=False)
            self.assertEqual(out.read_bytes(), b"previous model")
            self.assertEqual(list(Path(tmp).iterdir()), [out])

    def test_output_cannot_alias_any_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.gguf"
            source.write_bytes(b"source")
            alias = Path(tmp) / "output.ninfer"
            alias.hardlink_to(source)
            for args in ((source, alias), (source, source)):
                with self.assertRaisesRegex(ValueError, "different"):
                    convert_muse_glimmer_1_5(*args)
            self.assertEqual(source.read_bytes(), b"source")

    def test_multi_batch_plane_layout(self) -> None:
        rng = np.random.default_rng(72)
        for width in (193, 6656, 33280):
            n = min(67, rows_per_batch(width) + 1)
            weights = rng.standard_normal((n, width), dtype=np.float32)
            weights[0] = 0
            for group, oracle in ((64, pack_q4g64_rowsplit), (32, pack_w8g32_rowsplit)):
                expected, _ = oracle(weights)
                dest = io.BytesIO()
                dest.write(b"prefix")
                with np.errstate(divide="raise", invalid="raise"):
                    stream_write_rowsplit(dest, iter((weights[:1], weights[1:-1], weights[-1:])),
                                          n, width, group_size=group)
                self.assertEqual(dest.getvalue(), b"prefix" + expected)

    def test_q4g64_roundtrip_exact_decoding(self) -> None:
        rng = np.random.default_rng(42)
        w = rng.standard_normal((16, 256)).astype(np.float32) * 0.5
        payload, sqnr = pack_q4g64_rowsplit(w)
        self.assertGreater(sqnr, 18.0)

        # Verify bit-exact decoding matching rdna4_kernels.cu ((nibble ^ 8) - 8)
        groups = 256 // 64
        base_len = align_up(16 * groups * 32, 256)
        codes = np.frombuffer(payload[: 16 * groups * 32], dtype=np.uint8).reshape(16, groups, 32)
        scales = np.frombuffer(payload[base_len : base_len + 16 * groups * 2], dtype=np.float16).reshape(16, groups)

        lo = (((codes & 0x0F).astype(np.int16) ^ 8) - 8).astype(np.float32)
        hi = (((codes >> 4).astype(np.int16) ^ 8) - 8).astype(np.float32)
        rec = np.empty((16, groups, 64), dtype=np.float32)
        rec[:, :, 0::2] = lo * scales.astype(np.float32)[:, :, None]
        rec[:, :, 1::2] = hi * scales.astype(np.float32)[:, :, None]
        cos = float(np.sum(w * rec.reshape(16, 256)) / (np.linalg.norm(w) * np.linalg.norm(rec)))
        self.assertGreater(cos, 0.992)

    def test_w8g32_roundtrip_high_sqnr(self) -> None:
        rng = np.random.default_rng(7)
        w = rng.standard_normal((16, 128)).astype(np.float32)
        _, sqnr = pack_w8g32_rowsplit(w)
        self.assertGreater(sqnr, 38.0)

    def test_q4k_and_q8_0_dequant_shapes(self) -> None:
        rng = np.random.default_rng(1)
        q4k_raw = np.frombuffer(_make_q4_k_bytes(2, 256, rng), dtype=np.uint8)
        f = dequantize_q4_k(q4k_raw, 512)
        self.assertEqual(f.shape, (512,))
        self.assertTrue(np.all(np.isfinite(f)))

        # Q8_0 single block: d=0.5, qs=[0..31]
        blk = np.float16(0.5).tobytes() + np.arange(32, dtype=np.int8).tobytes()
        q8 = dequantize_q8_0(np.frombuffer(blk, dtype=np.uint8), 32)
        np.testing.assert_allclose(q8, np.arange(32, dtype=np.float32) * 0.5, rtol=1e-4)

    def test_end_to_end_synthetic_muse_glimmer_conversion(self) -> None:
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            text_gguf = td_path / "mini_muse.gguf"
            out_ninfer = td_path / "mini_muse.ninfer"

            h, ffn, qd, kvd, vocab = 256, 256, 256, 256, 128
            kv = {
                "general.architecture": (8, "muse-glimmer"),
                "muse-glimmer.block_count": (4, 1),
                "muse-glimmer.embedding_length": (4, h),
                "muse-glimmer.feed_forward_length": (4, ffn),
                "muse-glimmer.attention.head_count": (4, 2),
                "muse-glimmer.attention.head_count_kv": (4, 2),
                "muse-glimmer.attention.key_length": (4, 128),
                "muse-glimmer.attention.sliding_window": (4, 2048),
                "muse-glimmer.attention.sliding_window_pattern": (9, (7, [True])),
                "muse-glimmer.rope.freq_base": (6, 500000.0),
                "muse-glimmer.logit_scale": (6, 0.196116135),
                "muse-glimmer.final_logit_softcapping": (6, 20.0),
                "tokenizer.ggml.tokens": (9, (8, [f"t{i}" for i in range(vocab)])),
                "tokenizer.ggml.merges": (9, (8, [])),
                "tokenizer.chat_template": (8, "{{ prompt }}"),
            }
            ones_h = np.ones(h, dtype=np.float32).tobytes()
            ones_hd = np.ones(128, dtype=np.float32).tobytes()
            tensors = [
                ("token_embd.weight", (h, vocab), GGML_TYPE_Q4_K, _make_q4_k_bytes(vocab, h, rng)),
                ("output_norm.weight", (h,), GGML_TYPE_F32, ones_h),
                ("output.weight", (h, vocab), GGML_TYPE_Q4_K, _make_q4_k_bytes(vocab, h, rng)),
                ("blk.0.attn_norm.weight", (h,), GGML_TYPE_F32, ones_h),
                ("blk.0.post_attention_norm.weight", (h,), GGML_TYPE_F32, ones_h),
                ("blk.0.attn_q.weight", (h, qd), GGML_TYPE_Q4_K, _make_q4_k_bytes(qd, h, rng)),
                ("blk.0.attn_gate.weight", (h, qd), GGML_TYPE_Q4_K, _make_q4_k_bytes(qd, h, rng)),
                ("blk.0.attn_k.weight", (h, kvd), GGML_TYPE_Q4_K, _make_q4_k_bytes(kvd, h, rng)),
                ("blk.0.attn_v.weight", (h, kvd), GGML_TYPE_Q4_K, _make_q4_k_bytes(kvd, h, rng)),
                ("blk.0.attn_q_norm.weight", (128,), GGML_TYPE_F32, ones_hd),
                ("blk.0.attn_k_norm.weight", (128,), GGML_TYPE_F32, ones_hd),
                ("blk.0.attn_output.weight", (qd, h), GGML_TYPE_Q4_K, _make_q4_k_bytes(h, qd, rng)),
                ("blk.0.ffn_norm.weight", (h,), GGML_TYPE_F32, ones_h),
                ("blk.0.post_ffw_norm.weight", (h,), GGML_TYPE_F32, ones_h),
                ("blk.0.ffn_gate.weight", (h, ffn), GGML_TYPE_Q4_K, _make_q4_k_bytes(ffn, h, rng)),
                ("blk.0.ffn_up.weight", (h, ffn), GGML_TYPE_Q4_K, _make_q4_k_bytes(ffn, h, rng)),
                ("blk.0.ffn_down.weight", (ffn, h), GGML_TYPE_Q4_K, _make_q4_k_bytes(h, ffn, rng)),
            ]
            _write_synthetic_gguf(text_gguf, kv, tensors)
            stats = convert_muse_glimmer_1_5(text_gguf, out_ninfer, verbose=False)
            self.assertGreater(stats["total_bytes"], 4096)

            # Validate NInfer v2 header contract
            raw = out_ninfer.read_bytes()
            magic, hlen = NINFER_PREFIX.unpack_from(raw, 0)
            self.assertEqual(magic, NINFER_MAGIC)
            doc = json.loads(raw[NINFER_PREFIX.size : NINFER_PREFIX.size + hlen].decode("utf-8"))
            self.assertEqual(doc["identity"]["model_id"], "meta-models/Muse-Glimmer-1.5-30B")
            names = {o["name"] for o in doc["objects"]}
            self.assertIn("text.layers.0.mlp.gate_up", names)
            self.assertIn("muse_glimmer.config.json", names)


if __name__ == "__main__":
    unittest.main()

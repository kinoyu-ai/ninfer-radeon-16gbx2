# NInfer-ROCm — Radeon VRAM 16GB×2 向け ROCm/HIP 移植 & Muse-Glimmer-1.5-30B 高速推論エンジン

[giocom/ninfer-3060X2](https://github.com/giocom/ninfer-3060X2)（[wamansou/ninfer-tp2-1m](https://github.com/wamansou/ninfer-tp2-1m) / [Neroued/ninfer](https://github.com/Neroued/ninfer) ベース）を AMD ROCm/HIP へ移植し、**Radeon VRAM 16GB×2（RDNA2 / RDNA3 / RDNA4）** で **Meta Muse-Glimmer-1.5-30B（Unsloth Q4 GGUF: `UD-Q4_K_XL` + `DFlash2` + `Vision mmproj`）** を高速に動作させるフォークです。

## 対応 GPU（Radeon VRAM 16GB×2 / P2P・ReBAR 非依存）

デフォルトビルドでは以下 6 アーキテクチャを 1 つのバイナリ（multi-arch fatbin）に含めます：

- **RDNA4 (`gfx1200` / `gfx1201`)**: RX 9060 XT 16GB, RX 9070 / 9070 XT 16GB — `gfx12` ネイティブ WMMA + ソフトウェアパイプライン Q4 GEMM (**297 GB/s**) + WMMA FlashAttention-2
- **RDNA3 (`gfx1100` / `gfx1101` / `gfx1102`)**: RX 7900 GRE 16GB, RX 7800 XT 16GB, RX 7600 XT 16GB — `gfx11` ネイティブ WMMA + `exp2f` Shared-KV FlashAttention
- **RDNA2 (`gfx1030`)**: RX 6800 / 6800 XT / 6900 XT / 6950 XT 16GB — LDS 結合 Wave32 FMA + `exp2f` Shared-KV FlashAttention

## 実測ベンチマーク（2× RX 9060 XT 16GB / PCIe 3.0 x16 + x4 / ReBAR OFF）

- **CLI（Python RingBuffer 512 tok / greedy）**: **125.82 tok/s** decode / **3,886 tok/s** prefill（`llama-speculative-simple` 44.94 tok/s 比 **2.80×**）
- **OpenAI API サーバー（JSON OpenAPI 384 tok）**: **115.8 tok/s**（Thinking ON） / **139.6 tok/s**（非思考相当）
- **SSE ストリーミング（連番生成）**: **259.8 tok/s**（平均受理長 14.50 tok/round / 90.0% 受理）
- **Vision マルチモーダル（50層 ViT-G/14 + Thinking ON）**: **82.6〜127.7 tok/s**（合計 0.54〜1.63 秒）
- **最大コンテキスト**: Text + DFlash2 + Vision を全ロードした状態で INT8-G64 KV プール **1,048,576 トークン** を自動確保

## クイックスタート

```bash
# 1. ROCm/HIP ビルド（デフォルトは6アーキテクチャ一括、単一構成なら HIP_ARCH=gfx1200 等を指定）
bash scripts/rocm_build_and_run.sh build

# 2. Unsloth GGUF -> .ninfer v2 ストリーミング変換（ピーク RAM < 200 MiB）
bash scripts/rocm_build_and_run.sh convert \
  /path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  /path/to/muse_glimmer_1_5_30b.ninfer \
  /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  /path/to/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf

# 3. CLI 実行（TP2 + INT8 KV + DFlash2）
bash scripts/rocm_build_and_run.sh run /path/to/muse_glimmer_1_5_30b.ninfer \
  --prompt "Write a thread-safe ring buffer in Python." --max-new 512 --greedy

# 4. OpenAI / Anthropic 互換サーバー起動（port 8000 / TP2 + DFlash2 + Vision + 262K ctx）
bash scripts/rocm_build_and_run.sh serve /path/to/muse_glimmer_1_5_30b.ninfer
```

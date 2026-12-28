# NInfer-ROCm (Dual 16GB Radeon Edition)

> **AMD ROCm/HIP inference for dual 16 GiB Radeon GPUs.** Muse-Glimmer-1.5-30B supports Q4 weights, DFlash2 and vision. The host mailbox works without P2P or ReBAR.

> **Fork attribution:** This repository is a ROCm/HIP fork of [giocom/ninfer-3060X2](https://github.com/giocom/ninfer-3060X2) (built on [wamansou/ninfer-tp2-1m](https://github.com/wamansou/ninfer-tp2-1m) and upstream [Neroued/ninfer](https://github.com/Neroued/ninfer)). Licensed under Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

---

## Highlights

- **Built for Dual 16 GiB AMD Radeon GPUs (RDNA2 / RDNA3 / RDNA4):**
  - **RDNA4 (`gfx1200` / `gfx1201`)**: RX 9060 XT 16GB, RX 9070 / RX 9070 XT 16GB — native `gfx12` 16×16×16 BF16 WMMA + double-buffered software-pipelined Q4 GEMM + WMMA FlashAttention-2.
  - **RDNA3 (`gfx1100` / `gfx1101` / `gfx1102`)**: RX 7900 GRE 16GB, RX 7800 XT 16GB, RX 7600 XT 16GB — native `gfx11` 16×16×16 BF16 WMMA + `exp2f` Shared-KV FlashAttention.
  - **RDNA2 (`gfx1030`)**: RX 6800 / 6800 XT / 6900 XT / 6950 XT 16GB — coalesced LDS-tiled Wave32 FMA kernels + `exp2f` Shared-KV FlashAttention.
- **No P2P / No ReBAR Required (Works on Asymmetric PCIe Topologies):**
  - Custom Write-Combined / Coherent Host Mailbox INT8 Group-64 AllReduce (`uint4` coalesced codes & scales) runs independently inside per-device **HIP Graphs** without ROCm cross-device event stalls.
  - Tested on `PCIe 3.0 x16 + PCIe 3.0 x4` (behind chipset PCH, ReBAR OFF, `hipDeviceCanAccessPeer == 0`).
- **Full Meta Muse-Glimmer-1.5-30B Stack (Text + DFlash2 + Vision):**
  - 52-layer Text Decoder (39 cyclic SWA + 13 full causal, TP2 sharded, INT8 Group-64 KV cache).
  - 5-layer **DFlash2** speculative decoding (TP2 sharded, full HIP Graph including GPU-resident Top-16 merge and Lattice Selector walk).
  - 50-layer **ViT-G/14 Vision** encoder + 3-layer projector (image & video support, P2P-free TP2 broadcast).
  - Native Muse-Glimmer-1.5 chat template (`<|start|>role<|message|>...<|eot|>`) with clean `to=self` (`reasoning_content`) / `to=user` (`content`) channel separation.
  - OpenAI-compatible (`/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/health`) and Anthropic-compatible (`/v1/messages`) HTTP server (`ninfer-serve`) + CLI (`ninfer`).
- **Low-RAM Streaming GGUF Converter:**
  - Converts Unsloth `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + DFlash2 + Vision `mmproj` into a single NInfer v2 `.ninfer` artifact in row batches.

---

## Historical performance (2× AMD Radeon RX 9060 XT 16GB, `gfx1200`)

These measurements predate the SWA, TP2 reduction, vision placement and timing fixes. Recheck output quality, memory use and throughput on the current revision. Output lengths differ between engines, so the rows are not a controlled speed comparison.

Measured on `ROCm 7.15` (`gfx1200`), 2× RX 9060 XT 16GB (`PCIe 3.0 x16 + PCIe 3.0 x4`, ReBAR OFF, `hipDeviceCanAccessPeer == 0`), running **Muse-Glimmer-1.5-30B** (`UD-Q4_K_XL` + `DFlash2 Q4_K_M` + `Vision mmproj Q4_K_M`), `--tp 2 --kv-dtype int8 --spec dflash --draft-tokens 15 --vision`:

| Engine / Workload | Decode Speed | Prefill Speed | Notes |
|---|---:|---:|---|
| NInfer-ROCm TP2 Baseline (no spec) | 26.73 tok/s | 2,500 tok/s | T=1 Wave32 Q4 GEMV |
| `llama-speculative-simple` (reference, DFlash2) | 44.94 tok/s | 205 tok/s | Python RingBuffer (214 tok) |
| **NInfer-ROCm CLI — Python RingBuffer (512 tok, greedy)** | **125.82 tok/s** | **3,886 tok/s** | 7.10 tok/round, 54.7 ms/round |
| **NInfer-ROCm `ninfer-serve` — OpenAPI JSON (384 tok, thinking ON)** | **115.8 tok/s** | — | 6.60 tok/round (139.6 tok/s non-thinking) |
| **NInfer-ROCm `ninfer-serve` — SSE Streaming (counting)** | **259.8 tok/s** | — | TTFT 116 ms, 14.50 tok/round (90.0% accept) |
| **NInfer-ROCm `ninfer-serve` — Vision Multimodal (PNG + thinking)** | **82.6–127.7 tok/s** | 2,923 tok/s | 0.54–1.63 s total wall time incl. 50L ViT-G/14 |

The model context limit is 1,048,576 tokens. Admission uses a shared KV budget and storage is allocated per lane. Its capacity depends on available VRAM, chunk size, concurrency and enabled features. Check the startup allocation and the per-request --max-context separately.

---

## Supported Radeon 16GB×2 GPUs

By default, CMake builds a single multi-architecture fatbin covering all six Radeon 16 GiB targets (`gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201`):

| Generation | Target Arch | Example 16 GiB Radeon GPUs | Matrix / Attention Path |
|---|---|---|---|
| **RDNA4** | `gfx1200`, `gfx1201` | RX 9060 XT 16GB, RX 9070, RX 9070 XT | Native `gfx12` WMMA + WMMA FlashAttention-2 |
| **RDNA3** | `gfx1100`, `gfx1101`, `gfx1102` | RX 7900 GRE, RX 7800 XT, RX 7600 XT | Native `gfx11` WMMA + `exp2f` Shared-KV Attention |
| **RDNA2** | `gfx1030` | RX 6800, RX 6800 XT, RX 6900 XT, RX 6950 XT | LDS-coalesced Wave32 FMA + `exp2f` Shared-KV Attention |

> You can pass `-DCMAKE_HIP_ARCHITECTURES=<your_arch>` (e.g. `gfx1200`, `gfx1101`, `gfx1030`) for a single-architecture build.

---

## Requirements

- 64-bit Linux with **2× 16 GiB AMD Radeon GPUs** (or 1× 24+ GiB Radeon GPU for `--tp 1`)
- **AMD ROCm 6.x or 7.x** (standard `/opt/rocm` install or Python ROCm SDK wheel `_rocm_sdk_core`)
- **CMake >= 3.28**, **Ninja**, **pkg-config**
- **FFmpeg development libraries** (`libavformat >= 60`, `libavcodec >= 60`, `libavutil >= 58`, `libswscale >= 7`) and **libcurl** (`libcurl >= 7.85`):
  ```bash
  sudo apt-get install -y cmake ninja-build pkg-config \
    libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libcurl4-openssl-dev
  ```
- Python 3.10+ with `numpy` (for GGUF -> `.ninfer` conversion)

---

## Build

### Standard `/opt/rocm` Build (All 6 Radeon 16GB Architectures)

```bash
git clone https://github.com/kinoyu-ai/ninfer-radeon-16gbx2.git
cd ninfer-radeon-16gbx2

export ROCM_PATH=/opt/rocm
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$ROCM_PATH/llvm/bin/clang" \
  -DCMAKE_CXX_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
  -DNINFER_USE_ROCM=ON \
  -DNINFER_ROCM_ROOT="$ROCM_PATH"
cmake --build build -j"$(nproc)"
```

### Fast Single-Architecture Build (e.g., RX 9060 XT `gfx1200`, RX 7800 XT `gfx1101`, RX 6800 XT `gfx1030`)

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$ROCM_PATH/llvm/bin/clang" \
  -DCMAKE_CXX_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
  -DNINFER_USE_ROCM=ON \
  -DNINFER_ROCM_ROOT="$ROCM_PATH" \
  -DCMAKE_HIP_ARCHITECTURES="gfx1200"
cmake --build build -j"$(nproc)"
```

> **Note for Python ROCm SDK wheels (`_rocm_sdk_core`):** set `ROCM_PATH=/path/to/venv/lib/python3.12/site-packages/_rocm_sdk_core` and use `$ROCM_PATH/lib/llvm/bin/clang` / `clang++`. CMake automatically locates `lib/llvm/amdgcn/bitcode` and `libamdhip64.so.*`.
>
> **Upstream NVIDIA CUDA build:** pass `-DNINFER_USE_ROCM=OFF -DCMAKE_CUDA_ARCHITECTURES=86` (or `89`).

Built binaries:
- `build/apps/ninfer` — standalone CLI
- `build/apps/ninfer-serve` — OpenAI & Anthropic HTTP API server

---

## Convert Muse-Glimmer-1.5-30B GGUF to `.ninfer`

Download the Unsloth GGUF weights (Text + optional DFlash2 drafter + optional Vision `mmproj`), then run the streaming converter:

```bash
python3 -m tools.convert.muse_glimmer_1_5.convert_gguf \
  --text-gguf /path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --dflash-gguf /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --mmproj-gguf /path/to/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --output /path/to/muse_glimmer_1_5_30b.ninfer
```

---

The converter writes a temporary file in the destination directory and replaces the output only after a successful conversion. Allow space for the complete new artifact alongside any existing output. Matrix batches target 8 MiB of decoded FP32 data. Total process memory also includes scratch space and file mappings.

## Tests

Configure the ROCm build above with `-DBUILD_TESTING=ON` and rebuild. Install NumPy for the Python interpreter used by CMake.

```bash
ctest --test-dir build --output-on-failure -R ninfer_muse
python3 -m unittest tools.convert.muse_glimmer_1_5.test_convert_gguf
```

## Usage

Muse rejects tool definitions and tool-call history. Presence and frequency penalties or `top_k > 64` require full logits on the host and can reduce throughput.

### Recommended ROCm Environment Variables

```bash
export HSA_FORCE_FINE_GRAIN_PCIE=1   # Enables fine-grained PCIe atomics for the TP2 Host Mailbox
export HSA_ENABLE_SDMA=0             # Prevents SDMA queue stalls under HIP Graphs
export NINFER_ROCM_TP2_GRAPHS=1      # Enables independent per-device HIP Graph capture at --tp 2
unset HIPBLASLT_USE_ROCROLLER        # Do NOT enable rocRoller on gfx1200 (known driver hang)
```

Optional tuning environment variables:
- `NINFER_ROCM_AR_INT8=0`: disable INT8-G64 quantization on TP2 AllReduce (falls back to BF16).
- `NINFER_ROCM_AR_MODE=uva`: use standard HIP event + UVA D2D copies instead of the Host Mailbox (useful for testing on P2P-capable setups).
- `NINFER_ROCM_AR_BLOCKS=N`: override mailbox block count (`1..16`, default adaptive `2 / 8 / 16`).
- `NINFER_ROCM_PROFILE=1`: print per-round `draft / verify / append` millisecond timings to stderr.

### CLI (`ninfer`)

```bash
./build/apps/ninfer /path/to/muse_glimmer_1_5_30b.ninfer \
  --tp 2 --devices 0,1 \
  --kv-dtype int8 \
  --spec dflash --draft-tokens 15 \
  --max-context 4096 --max-new 512 --greedy \
  --prompt "Write a thread-safe fixed-capacity ring buffer in Python."
```

### OpenAI / Anthropic API Server (`ninfer-serve`)

```bash
./build/apps/ninfer-serve /path/to/muse_glimmer_1_5_30b.ninfer \
  --model-id muse-glimmer-1.5-30b \
  --host 0.0.0.0 --port 8000 \
  --tp 2 --devices 0,1 \
  --kv-dtype int8 \
  --spec dflash --draft-tokens 15 \
  --vision \
  --max-context 262144 --kv-capacity auto \
  --prefill-chunk 512 \
  --temperature 1.0 --top-p 0.95 --top-k 64 \
  --cors
```

Test with `curl`:

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}

curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 256
  }'
```

---

## License & Attribution

Licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE)).

- Upstream NInfer: [Neroued/ninfer](https://github.com/Neroued/ninfer)
- Dual-GPU TP2 & YaRN 1M fork: [wamansou/ninfer-tp2-1m](https://github.com/wamansou/ninfer-tp2-1m)
- Dual RTX 3060 fork: [giocom/ninfer-3060X2](https://github.com/giocom/ninfer-3060X2)
- ROCm/HIP Dual 16GB Radeon & Muse-Glimmer-1.5 port: this repository

#!/usr/bin/env bash
# NInfer-ROCm (Dual 16GB Radeon: RDNA2/RDNA3/RDNA4) build, GGUF conversion, and serving helper
# for Meta Muse-Glimmer-1.5-30B (Unsloth UD-Q4_K_XL + DFlash2 + Vision mmproj).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build}"
# Default multi-arch fatbin covering all 16 GiB Radeon GPUs (RDNA2/RDNA3/RDNA4).
# Override e.g. HIP_ARCH=gfx1200 (RX 9060 XT), gfx1101 (RX 7800 XT), gfx1030 (RX 6800 XT) for fast single-arch builds.
HIP_ARCH="${HIP_ARCH:-gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201}"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"

export ROCM_PATH
export HSA_FORCE_FINE_GRAIN_PCIE=1
export HSA_ENABLE_SDMA=0
export NINFER_ROCM_TP2_GRAPHS="${NINFER_ROCM_TP2_GRAPHS:-1}"
# Never enable HIPBLASLT_USE_ROCROLLER=1 on gfx1200 (known driver hang).
unset HIPBLASLT_USE_ROCROLLER || true

find_rocm_clang() {
  for cand in \
    "$ROCM_PATH/llvm/bin/clang++" \
    "$ROCM_PATH/lib/llvm/bin/clang++" \
    "$(command -v clang++ 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      echo "$cand"
      return 0
    fi
  done
  echo "Error: Could not find ROCm clang++ under ROCM_PATH='$ROCM_PATH'" >&2
  return 1
}

usage() {
  cat <<EOF
Usage: $0 <command> [args...]

Commands:
  build
      Configure and build ninfer + ninfer-serve with ROCm/HIP for ${HIP_ARCH}.

  convert <text.gguf> <output.ninfer> [dflash.gguf] [mmproj.gguf]
      Stream-convert Unsloth Muse-Glimmer-1.5 GGUF(s) into a single .ninfer v2 artifact.
      Reserve space for a complete temporary artifact in the output directory.

  run <artifact.ninfer> [extra ninfer args...]
      Run CLI with TP2 (devices 0,1) + INT8 KV + DFlash2.

  serve <artifact.ninfer> [extra ninfer-serve args...]
      Launch OpenAI/Anthropic-compatible HTTP server on 0.0.0.0:8000 with TP2 + INT8 KV + DFlash2 + Vision.

Environment overrides:
  ROCM_PATH=/opt/rocm    ROCm root (also supports pip _rocm_sdk_core paths)
  HIP_ARCH=...           Semicolon-separated ROCm archs (default: all 6 16GB Radeon targets)
  BUILD_DIR=...          CMake build directory (default: ./build)
  TP=2                   Tensor parallel degree (1 or 2)
  DEVICES=0,1            ROCm device indices for TP2
  MAX_CTX=...            Per-request context limit (run: 4096, serve: 262144)
  KV_DTYPE=int8          KV cache storage (int8 or bf16)
  SPEC=dflash            Speculative decoding backend (dflash or none)
  DRAFT_TOKENS=15        DFlash2 draft tokens per round (1..15)
  VISION=1               Enable Vision mmproj in serve (1 or 0)
  PORT=8000              HTTP server port
EOF
}

cmd="${1:-help}"
shift || true

case "$cmd" in
  build)
    CLANGXX="$(find_rocm_clang)"
    CLANG="${CLANGXX%++}"
    echo "[ninfer-rocm] Configuring for '${HIP_ARCH}' (ROCM_PATH=${ROCM_PATH}, CXX=${CLANGXX})..."
    cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER="$CLANG" \
      -DCMAKE_CXX_COMPILER="$CLANGXX" \
      -DNINFER_USE_ROCM=ON \
      -DNINFER_ROCM_ROOT="$ROCM_PATH" \
      -DCMAKE_HIP_ARCHITECTURES="$HIP_ARCH" \
      -DNINFER_BUILD_APPS=ON
    cmake --build "$BUILD_DIR" --parallel "$(nproc)"
    echo "[ninfer-rocm] Built:"
    ls -lh "$BUILD_DIR/apps/ninfer" "$BUILD_DIR/apps/ninfer-serve"
    ;;

  convert)
    if [[ $# -lt 2 ]]; then
      echo "Error: convert requires <text.gguf> <output.ninfer> [dflash.gguf] [mmproj.gguf]" >&2
      exit 1
    fi
    text_gguf="$1"
    out_ninfer="$2"
    extra=()
    [[ $# -ge 3 && -n "${3:-}" ]] && extra+=(--dflash-gguf "$3")
    [[ $# -ge 4 && -n "${4:-}" ]] && extra+=(--mmproj-gguf "$4")
    python3 "$ROOT_DIR/tools/convert/muse_glimmer_1_5/convert_gguf.py" \
      --text-gguf "$text_gguf" \
      --output "$out_ninfer" \
      "${extra[@]}"
    ;;

  run)
    artifact="${1:?artifact.ninfer required}"
    shift
    tp="${TP:-2}"
    devices="${DEVICES:-0,1}"
    max_ctx="${MAX_CTX:-4096}"
    kv="${KV_DTYPE:-int8}"
    spec="${SPEC:-dflash}"
    draft="${DRAFT_TOKENS:-15}"
    args=(--tp "$tp" --max-context "$max_ctx" --kv-dtype "$kv")
    [[ "$tp" == "2" ]] && args+=(--devices "$devices")
    [[ "$spec" == "dflash" ]] && args+=(--spec dflash --draft-tokens "$draft")
    [[ "${VISION:-0}" == "1" ]] && args+=(--vision)
    exec "$BUILD_DIR/apps/ninfer" "$artifact" "${args[@]}" "$@"
    ;;

  serve)
    artifact="${1:?artifact.ninfer required}"
    shift
    tp="${TP:-2}"
    devices="${DEVICES:-0,1}"
    max_ctx="${MAX_CTX:-262144}"
    kv="${KV_DTYPE:-int8}"
    spec="${SPEC:-dflash}"
    draft="${DRAFT_TOKENS:-15}"
    port="${PORT:-8000}"
    model_id="${MODEL_ID:-muse-glimmer-1.5-30b}"
    args=(--model-id "$model_id" --host 0.0.0.0 --port "$port" --tp "$tp" \
          --max-context "$max_ctx" --kv-capacity auto --kv-dtype "$kv" \
          --prefill-chunk 512 --cors)
    [[ "$tp" == "2" ]] && args+=(--devices "$devices")
    [[ "$spec" == "dflash" ]] && args+=(--spec dflash --draft-tokens "$draft")
    [[ "${VISION:-1}" == "1" ]] && args+=(--vision)
    exec "$BUILD_DIR/apps/ninfer-serve" "$artifact" "${args[@]}" "$@"
    ;;

  *)
    usage
    ;;
esac

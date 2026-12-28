#!/usr/bin/env bash
# Build and compare the Dory2 C kernel parity dumps: CPU golden bridge
# (src/cpu_bridge.c) vs Vulkan bridge (src/vulkan_bridge.c). Run from the repo root:
#   bash tests/run_dory2_c_parity.sh
# Requires src/kernels/vulkan/vulkan_spirv.h (run `bash tools/build_vulkan.sh` first),
# gcc/clang, python3, and a Vulkan device. GPU runs are serialized with flock.
# Env: CC (default gcc), GPU_LOCK (default ${TMPDIR:-/tmp}/lfm3-gpu.lock),
#      CPU_ONLY=1 to build/run the CPU golden dumps without Vulkan.
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
CC=${CC:-gcc}
GPU_LOCK=${GPU_LOCK:-${TMPDIR:-/tmp}/lfm3-gpu.lock}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/dory2-c-parity.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

echo "== build CPU golden bridge =="
"$CC" -std=gnu23 -O2 -I src tests/dory2_kernel_parity.c src/cpu_bridge.c -lm -o "$TMP/kp_cpu"
"$CC" -std=gnu23 -O2 -I src tests/dory2_kv_parity.c src/cpu_bridge.c -lm -o "$TMP/kvp_cpu"
echo "== run CPU golden dumps =="
"$TMP/kp_cpu" "$TMP/kp_cpu.bin"
"$TMP/kvp_cpu" "$TMP/kvp_cpu.bin"
if [ "${CPU_ONLY:-0}" = "1" ]; then
  ls -l "$TMP/kp_cpu.bin" "$TMP/kvp_cpu.bin"
  echo "DORY2 C PARITY CPU-ONLY OK"
  exit 0
fi

if [ ! -f src/kernels/vulkan/vulkan_spirv.h ]; then
  echo "error: src/kernels/vulkan/vulkan_spirv.h missing; run bash tools/build_vulkan.sh first" >&2
  exit 1
fi
echo "== build Vulkan bridge harnesses =="
"$CC" -std=gnu23 -O2 -I src tests/dory2_kernel_parity.c src/vulkan_bridge.c -ldl -lm -o "$TMP/kp_vk"
"$CC" -std=gnu23 -O2 -I src tests/dory2_kv_parity.c src/vulkan_bridge.c -ldl -lm -o "$TMP/kvp_vk"
mkdir -p "$(dirname "$GPU_LOCK")"
echo "== run Vulkan dumps (serialized under $GPU_LOCK) =="
flock "$GPU_LOCK" "$TMP/kp_vk" "$TMP/kp_vk.bin"
flock "$GPU_LOCK" "$TMP/kvp_vk" "$TMP/kvp_vk.bin"

echo "== compare =="
python3 tests/compare_dory2_parity.py kernel "$TMP/kp_cpu.bin" "$TMP/kp_vk.bin"
python3 tests/compare_dory2_parity.py kv "$TMP/kvp_cpu.bin" "$TMP/kvp_vk.bin"
echo "DORY2 C PARITY PASS"

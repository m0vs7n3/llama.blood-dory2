#!/usr/bin/env python3
"""Compare CPU-bridge and Vulkan-bridge Dory2 kernel parity dumps.

Usage:
    compare_dory2_parity.py kernel CPU.bin VK.bin [--max-float 1e-4] [--max-f16 1e-3]
    compare_dory2_parity.py kv     CPU.bin VK.bin [--max-q8 1e-5] [--max-t3 5e-4]

The dump layouts match tests/dory2_kernel_parity.c and tests/dory2_kv_parity.c.
Exit status is 0 only when every segment is within tolerance and both files have
exactly the expected length.
"""
import argparse
import struct
import sys

KDIM = dict(
    adaln_out=4 * 512,
    elem_mode0=4 * 512,
    elem_mode1=4 * 512,
    elem_mode2=4 * 512,
    elem_mode3=4 * 512,
    elem_mode4=4 * 512,
    gdp_conv_out=8 * 160,
    gdp_conv_state=160 * 3,
    gdp_recur_n1_out=1 * 24 * 32,
    gdp_recur_n1_state=24 * 32 * 64,
    gdp_recur_n8_out=8 * 24 * 32,
    gdp_recur_n8_state=24 * 32 * 64,
    group_rmsnorm_out=4 * 8 * 384,
    kv_store_k=8 * 16 * 128,
    kv_store_v=8 * 16 * 128,
)
KERNEL_SEGMENTS = [
    ("adaln_out", "f32", KDIM["adaln_out"]),
    ("elem_mode0", "f32", KDIM["elem_mode0"]),
    ("elem_mode1", "f32", KDIM["elem_mode1"]),
    ("elem_mode2", "f32", KDIM["elem_mode2"]),
    ("elem_mode3", "f32", KDIM["elem_mode3"]),
    ("elem_mode4", "f32", KDIM["elem_mode4"]),
    ("gdp_conv_out", "f32", KDIM["gdp_conv_out"]),
    ("gdp_conv_state", "f32", KDIM["gdp_conv_state"]),
    ("gdp_recur_n1_out", "f32", KDIM["gdp_recur_n1_out"]),
    ("gdp_recur_n1_state", "f32", KDIM["gdp_recur_n1_state"]),
    ("gdp_recur_n8_out", "f32", KDIM["gdp_recur_n8_out"]),
    ("gdp_recur_n8_state", "f32", KDIM["gdp_recur_n8_state"]),
    ("group_rmsnorm_out", "f32", KDIM["group_rmsnorm_out"]),
    ("kv_store_k", "f16", KDIM["kv_store_k"]),
    ("kv_store_v", "f16", KDIM["kv_store_v"]),
]

H, D = 6, 128
KV_SEGMENTS = [
    ("q8_attn", "f32", H * D),
    ("t3_attn", "f32", H * D),
    ("t3_seq_ref", "f32", H * D),
    ("t3_chunked", "f32", H * D),
    ("t3_prefill", "f32", H * D),
]


def decode(blob, off, kind, count):
    if kind == "f32":
        size = count * 4
        vals = struct.unpack_from(f"<{count}f", blob, off)
    elif kind == "f16":
        size = count * 2
        vals = struct.unpack_from(f"<{count}e", blob, off)
    else:
        raise ValueError(kind)
    return vals, off + size


def compare(mode, cpu_bytes, vk_bytes, args):
    segments = KERNEL_SEGMENTS if mode == "kernel" else KV_SEGMENTS
    expected = sum(n * (4 if k == "f32" else 2) for _, k, n in segments)
    for label, blob in (("cpu", cpu_bytes), ("vk", vk_bytes)):
        if len(blob) != expected:
            print(f"FAIL {mode}: {label} dump is {len(blob)} bytes, expected {expected}")
            return 1
    off_c = off_v = 0
    failed = False
    worst = 0.0
    for name, kind, count in segments:
        a, off_c = decode(cpu_bytes, off_c, kind, count)
        b, off_v = decode(vk_bytes, off_v, kind, count)
        if mode == "kernel":
            limit = args.max_float if kind == "f32" else args.max_f16
        else:
            limit = args.max_q8 if name == "q8_attn" else args.max_t3
        max_abs = 0.0
        for x, y in zip(a, b):
            diff = abs(x - y)
            if diff != diff:  # NaN
                diff = float("inf")
            if diff > max_abs:
                max_abs = diff
        ok = max_abs <= limit
        worst = max(worst, max_abs)
        print(f"  {name:20s} {kind:3s} n={count:6d} max_abs={max_abs:.3e} limit={limit:.1e} {'PASS' if ok else 'FAIL'}")
        if not ok:
            failed = True
    tag = "KERNEL" if mode == "kernel" else "KV"
    if failed:
        print(f"DORY2 {tag} PARITY FAIL (worst={worst:.3e})")
        return 1
    print(f"DORY2 {tag} PARITY PASS (worst={worst:.3e})")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["kernel", "kv"])
    ap.add_argument("cpu_bin")
    ap.add_argument("vk_bin")
    ap.add_argument("--max-float", type=float, default=1e-4)
    ap.add_argument("--max-f16", type=float, default=1e-3)
    ap.add_argument("--max-q8", type=float, default=1e-5)
    ap.add_argument("--max-t3", type=float, default=5e-4)
    args = ap.parse_args()
    cpu_bytes = open(args.cpu_bin, "rb").read()
    vk_bytes = open(args.vk_bin, "rb").read()
    return compare(args.mode, cpu_bytes, vk_bytes, args)


if __name__ == "__main__":
    sys.exit(main())

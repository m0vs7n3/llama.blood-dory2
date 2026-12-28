#!/usr/bin/env python3
"""Read-only GGUF header & tensor inventory inspector for Dory 2.0."""
import struct
import sys
from collections import Counter

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
}

BLOCK_INFO = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66),
    17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
    22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4),
    27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2),
}

def read_u8(f): return struct.unpack("<B", f.read(1))[0]
def read_i8(f): return struct.unpack("<b", f.read(1))[0]
def read_u16(f): return struct.unpack("<H", f.read(2))[0]
def read_i16(f): return struct.unpack("<h", f.read(2))[0]
def read_u32(f): return struct.unpack("<I", f.read(4))[0]
def read_i32(f): return struct.unpack("<i", f.read(4))[0]
def read_u64(f): return struct.unpack("<Q", f.read(8))[0]
def read_i64(f): return struct.unpack("<q", f.read(8))[0]
def read_f32(f): return struct.unpack("<f", f.read(4))[0]
def read_f64(f): return struct.unpack("<d", f.read(8))[0]
def read_str(f):
    n = read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")

READERS = {
    0: read_u8, 1: read_i8, 2: read_u16, 3: read_i16,
    4: read_u32, 5: read_i32, 6: read_f32, 7: lambda f: bool(read_u8(f)),
    8: read_str, 10: read_u64, 11: read_i64, 12: read_f64,
}

def skip_or_read_val(f, vtype, key=""):
    if vtype == 9:
        etype = read_u32(f)
        cnt = read_u64(f)
        if cnt > 64 and ("tokens" in key or "scores" in key or "token_type" in key or "merges" in key):
            # skip fast
            if etype == 8:
                for _ in range(cnt):
                    n = read_u64(f)
                    f.seek(n, 1)
            else:
                sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[etype]
                f.seek(sz * cnt, 1)
            return f"<array type={etype} count={cnt} (skipped)>"
        return [READERS[etype](f) if etype != 9 else skip_or_read_val(f, 9) for _ in range(cnt)]
    return READERS[vtype](f)

def tensor_bytes(dims, gtype):
    n = 1
    for d in dims: n *= d
    if gtype not in BLOCK_INFO:
        return -1
    bs, bsz = BLOCK_INFO[gtype]
    return (n // bs) * bsz

def main():
    path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else None
    lines = []
    with open(path, "rb") as f:
        magic = f.read(4)
        ver = read_u32(f)
        nt = read_u64(f)
        nkv = read_u64(f)
        lines.append(f"file: {path}")
        lines.append(f"magic: {magic!r} version: {ver} tensors: {nt} kv: {nkv}")
        lines.append("")
        lines.append("=== METADATA ===")
        for _ in range(nkv):
            k = read_str(f)
            vt = read_u32(f)
            val = skip_or_read_val(f, vt, k)
            s = repr(val)
            if len(s) > 400 and "chat_template" not in k:
                s = s[:400] + f"... (len={len(s)})"
            lines.append(f"{k} (t={vt}) = {s}")
        lines.append("")
        lines.append("=== TENSORS ===")
        dtype_counts = Counter()
        dtype_bytes = Counter()
        total_bytes = 0
        tensors = []
        for _ in range(nt):
            name = read_str(f)
            nd = read_u32(f)
            dims = [read_u64(f) for _ in range(nd)]
            gt = read_u32(f)
            off = read_u64(f)
            gname = GGML_TYPES.get(gt, f"UNKNOWN_{gt}")
            tb = tensor_bytes(dims, gt)
            dtype_counts[gname] += 1
            if tb > 0:
                dtype_bytes[gname] += tb
                total_bytes += tb
            tensors.append((off, name, dims, gname, gt, tb))
        align = 32
        pos = f.tell()
        data_offset = (pos + align - 1) // align * align
        lines.append(f"header_end={pos} data_offset={data_offset}")
        for off, name, dims, gname, gt, tb in tensors:
            lines.append(f"  {name:55s} dims={str(dims):20s} type={gname:8s} ({gt:2d}) off={off:12d} bytes={tb:10d}")
        lines.append("")
        lines.append("=== DTYPE SUMMARY ===")
        for gname, cnt in dtype_counts.most_common():
            lines.append(f"  {gname:10s}: {cnt:4d} tensors, {dtype_bytes[gname]:12d} bytes ({dtype_bytes[gname]/1e6:8.2f} MB)")
        lines.append(f"  TOTAL     : {nt:4d} tensors, {total_bytes:12d} bytes ({total_bytes/1e6:8.2f} MB)")

    text = "\n".join(lines) + "\n"
    if out_path:
        with open(out_path, "w") as out:
            out.write(text)
        print(f"wrote {len(lines)} lines to {out_path}")
    else:
        print(text)

if __name__ == "__main__":
    main()

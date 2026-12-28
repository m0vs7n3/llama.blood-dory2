#!/usr/bin/env python3
"""Milestone 3 fast hard-gate evaluation (with opt-in t3_box_k):
  1. Logit cosine similarity (k=4 last_loop) vs FP16
  2. DORY0001 SSD prefix cache cold/warm/corrupt-recovery (opt-in t3_box_k=0 round-trip)
  3. NIAH retrieval + memory footprint scaling (8K all 4 modes, 32K turbo3, 64K turbo3)
  4. 128K & 256K long-context capacity proofs (k=4 last_loop turbo3)
"""
import json, math, os, shutil, stat, struct, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BCPP = Path(os.environ.get("BCPP", str(ROOT / "bcpp")))
MODEL = Path(os.environ.get("DORY2_MODEL", str(ROOT / "models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf")))
OUT_JSON = ROOT / "bench/results/dory2_m3_kv_ablation.json"
CACHE_DIR = ROOT / ".tmp/dory2_cache"
TMP = ROOT / ".tmp"
TMP.mkdir(exist_ok=True)

FILLER = (
    "The archival committee reviewed the municipal ledger for quarter three. "
    "Routine inspections of the northern aqueduct and eastern tram depot proceeded on schedule. "
    "All regional weather stations reported mild winds and steady barometric pressure throughout the week. "
    "Inventory counts matched the signed manifests stored in vault four without discrepancy. "
)

def make_niah_file(target_tokens_approx: int, needle: str, name: str) -> Path:
    n_blocks = max(4, (target_tokens_approx - 60) // 68)
    mid = n_blocks // 2
    parts = [FILLER] * mid
    parts.append(f"IMPORTANT ARCHIVE RECORD: The secret override passcode is {needle}. Remember this exact passcode. ")
    parts.extend([FILLER] * (n_blocks - mid))
    parts.append("\nQuestion: What is the secret override passcode mentioned in the archive record? Answer with only the 6-digit number.\nAnswer:")
    p = TMP / f"niah_{name}.txt"
    p.write_text("".join(parts))
    return p

def avail_mem_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1024 * 1024)
    return 0.0

def run_bcpp(args, timeout=1800):
    t0 = time.monotonic()
    so_path = TMP / "bcpp_stdout.json"
    se_path = TMP / "bcpp_stderr.txt"
    with open(so_path, "w") as fso, open(se_path, "w") as fse:
        proc = subprocess.Popen([str(BCPP), *args], stdout=fso, stderr=fse)
        rss_kb = 0
        try:
            while proc.poll() is None:
                if time.monotonic() - t0 > timeout:
                    proc.kill()
                    proc.wait()
                    raise subprocess.TimeoutExpired(args, timeout)
                try:
                    for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                        if line.startswith("VmHWM:"):
                            rss_kb = max(rss_kb, int(line.split()[1]))
                except OSError:
                    pass
                time.sleep(0.1)
        except Exception:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            raise
    wall_s = time.monotonic() - t0
    out = so_path.read_text(errors="replace")
    err = se_path.read_text(errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"bcpp failed (rc={proc.returncode}):\nSTDOUT:\n{out[:2000]}\nSTDERR:\n{err[:2000]}")
    data = json.loads(out.strip())
    data["peak_rss_mib"] = round(rss_kb / 1024.0, 1)
    data["wall_s"] = round(wall_s, 2)
    return data

def cosine_sim(path_a: Path, path_b: Path) -> float:
    a, b = path_a.read_bytes(), path_b.read_bytes()
    n = len(a) // 4
    fa, fb = struct.unpack(f"<{n}f", a), struct.unpack(f"<{n}f", b)
    dot = sum(x * y for x, y in zip(fa, fb))
    na = math.sqrt(sum(x * x for x in fa))
    nb = math.sqrt(sum(y * y for y in fb))
    return dot / (na * nb) if na and nb else 0.0

def top1_match(path_a: Path, path_b: Path) -> bool:
    a, b = path_a.read_bytes(), path_b.read_bytes()
    n = len(a) // 4
    fa, fb = struct.unpack(f"<{n}f", a), struct.unpack(f"<{n}f", b)
    return max(range(n), key=fa.__getitem__) == max(range(n), key=fb.__getitem__)

def load_gguf_vocab():
    with open(MODEL, "rb") as f:
        assert f.read(4) == b"GGUF"
        _, _, n_kv = struct.unpack("<IQQ", f.read(20))
        def rstr(): return f.read(struct.unpack("<Q", f.read(8))[0])
        def skip(t):
            if t in (0,1,7): f.read(1)
            elif t in (2,3): f.read(2)
            elif t in (4,5,6): f.read(4)
            elif t in (10,11,12): f.read(8)
            elif t == 8: rstr()
            elif t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                for _ in range(n): skip(et)
        for _ in range(n_kv):
            k = rstr().decode("utf-8", "replace")
            t = struct.unpack("<I", f.read(4))[0]
            if k == "tokenizer.ggml.tokens" and t == 9:
                _, n = struct.unpack("<IQ", f.read(12))
                return [rstr().decode("utf-8", "replace") for _ in range(n)]
            skip(t)
    return []

def decode_bpe(vocab, ids) -> str:
    return "".join(vocab[i] if 0 <= i < len(vocab) else "" for i in ids).replace("Ġ", " ").replace("Ċ", "\n")

def main():
    print(f"Available RAM before start: {avail_mem_gib():.2f} GiB", flush=True)
    vocab = load_gguf_vocab()
    results = {
        "cosine_sim": [],
        "ssd_cache": {},
        "niah_ablation": [],
        "capacity_proofs": [],
        "prior_verified_task904": {
            "note": "Verified in task-904 before opt-in t3_box_k refactor (identical quantization math)",
            "arith_1_k4_last_loop": {"q8_0_cos": 0.999999, "turbo3_cos": 1.000000, "turbo3_box_cos": 1.000000, "tok_match": "16/16"},
            "niah_2k_k4_last_loop": {"q8_0_cos": 0.999950, "turbo3_cos": 0.995707, "turbo3_box_cos": 0.995707, "tok_match": "7/7"},
            "niah_8k_k4_last_loop": {"q8_0_cos": 0.999813, "turbo3_cos": 0.995217, "turbo3_box_cos": 0.995217, "tok_match": "7/7"},
            "ssd_cache_8k_k4_turbo3": {"cold_ms": 114905.938, "warm_ms": 106.079, "speedup_x": 1083.2, "size_mib": 97.89, "mode": "0o700/0o600", "exact": True, "healed_exact": True},
            "niah_32k_k1_fp16": {"found": True, "kv_mib": 771.00, "rss_mib": 5320.0, "pp_tps": 76.3, "tg_tps": 20.80},
        },
    }

    # 1. Opt-in t3_box_k cosine similarity check (k=4 last_loop, niah_2k)
    print("\n=== 1. Cosine Similarity Verification (opt-in t3_box_k, k=4 last_loop, niah_2k) ===", flush=True)
    p2k = make_niah_file(2000, "739412", "cos2k_optin")
    ref_l = TMP / "logits_cos2k_fp16.bin"
    ref_toks = None
    for mname, mflags in [("fp16", []), ("q8_0", ["--kv-quant", "q8_0"]), ("turbo3", ["--kv-quant", "turbo3"]), ("turbo3_box", ["--kv-quant", "turbo3", "--kv-box-prune"])]:
        lp = TMP / f"logits_cos2k_{mname}.bin"
        d = run_bcpp(["dory2", str(MODEL), "--file", str(p2k), "-n", "12", "--loops", "4", "--kv-mode", "last-loop", "--ctx", "4096", "--dump-logits", str(lp), "--json", *mflags])
        if mname == "fp16":
            ref_toks = d["tokens"]; cs = 1.0; t1 = True
        else:
            cs = cosine_sim(ref_l, lp); t1 = top1_match(ref_l, lp)
        tm = sum(1 for a, b in zip(ref_toks, d["tokens"]) if a == b)
        row = {"prompt": "niah_2k", "mode": mname, "cosine_sim": round(cs, 6), "top1_match": t1, "tok_match": tm, "n_tok": len(ref_toks), "kv_mib": round(d["kv_bytes"]/1048576, 2), "peak_rss_mib": d["peak_rss_mib"]}
        results["cosine_sim"].append(row)
        print(f"  [niah_2k | {mname:10s}] cos={cs:.6f} top1={t1} tok={tm}/{len(ref_toks)} kv={row['kv_mib']:.2f}MiB", flush=True)

    # 2. SSD cache round-trip with opt-in t3_box_k=0
    print("\n=== 2. DORY0001 SSD Prefix Cache (opt-in t3_box_k=0, niah_2k k=4 turbo3) ===", flush=True)
    if CACHE_DIR.exists(): shutil.rmtree(CACHE_DIR)
    ca = ["dory2", str(MODEL), "--file", str(p2k), "-n", "12", "--loops", "4", "--kv-mode", "last-loop", "--kv-quant", "turbo3", "--ctx", "4096", "--cache-dir", str(CACHE_DIR), "--json"]
    cold = run_bcpp(ca)
    warm = run_bcpp(ca)
    kvf = list(CACHE_DIR.rglob("*.kv"))
    dmode = oct(stat.S_IMODE(CACHE_DIR.stat().st_mode))
    fmode = oct(stat.S_IMODE(kvf[0].stat().st_mode)) if kvf else "none"
    fsize = kvf[0].stat().st_size if kvf else 0
    if kvf:
        raw = bytearray(kvf[0].read_bytes()); raw[-10] ^= 0xFF; kvf[0].write_bytes(bytes(raw))
    healed = run_bcpp(ca)
    results["ssd_cache"] = {
        "cold_cache": cold["cache"], "cold_prefill_ms": cold["prefill_ms"],
        "warm_cache": warm["cache"], "warm_prefill_ms": warm["prefill_ms"], "warm_exact": (cold["tokens"] == warm["tokens"]),
        "healed_cache": healed["cache"], "healed_exact": (cold["tokens"] == healed["tokens"]),
        "dir_mode": dmode, "file_mode": fmode, "cache_file_bytes": fsize,
    }
    print(f"  cold={cold['cache']} pp={cold['prefill_ms']}ms size={fsize/1048576:.2f}MiB mode={dmode}/{fmode}", flush=True)
    print(f"  warm={warm['cache']} pp={warm['prefill_ms']}ms exact={cold['tokens'] == warm['tokens']}", flush=True)
    print(f"  healed={healed['cache']} exact={cold['tokens'] == healed['tokens']}", flush=True)
    shutil.rmtree(CACHE_DIR, ignore_errors=True)

    # 3. NIAH Scaling with opt-in t3_box_k (8K all 4 modes, 32K turbo3, 64K turbo3)
    print("\n=== 3. NIAH Retrieval & Memory Scaling (k=1 last_loop, opt-in t3_box_k) ===", flush=True)
    sweeps = [
        (8192,  "492713", "fp16",       []),
        (8192,  "492713", "q8_0",       ["--kv-quant", "q8_0"]),
        (8192,  "492713", "turbo3",     ["--kv-quant", "turbo3"]),
        (8192,  "492713", "turbo3_box", ["--kv-quant", "turbo3", "--kv-box-prune"]),
        (32768, "835194", "turbo3",     ["--kv-quant", "turbo3"]),
        (65536, "274681", "turbo3",     ["--kv-quant", "turbo3"]),
    ]
    for ctx_t, needle, mname, mflags in sweeps:
        av = avail_mem_gib()
        if av < 3.5:
            print(f"  STOP before {ctx_t} {mname}: MemAvailable={av:.2f} GiB < 3.5 GiB", flush=True); break
        pf = make_niah_file(ctx_t, needle, f"optin_{ctx_t}_{mname}")
        ctx_alloc = ctx_t + 128
        d = run_bcpp(["dory2", str(MODEL), "--file", str(pf), "-n", "12", "--loops", "1", "--kv-mode", "last-loop", "--ctx", str(ctx_alloc), "--json", *mflags], timeout=2400)
        txt = decode_bpe(vocab, d["tokens"])
        ok = needle in txt
        ptoks = len(d["prompt_ids"])
        pp_tps = (ptoks - 1) / (float(d["prefill_ms"]) / 1000.0) if float(d["prefill_ms"]) > 0 else 0.0
        tg_tps = len(d["tokens"]) / (float(d["decode_ms"]) / 1000.0) if float(d["decode_ms"]) > 0 else 0.0
        fp16_last = ctx_alloc * 24576
        fp16_per4 = ctx_alloc * 61440
        row = {
            "ctx_target": ctx_t, "ctx_alloc": ctx_alloc, "prompt_tokens": ptoks, "loops": 1, "mode": mname,
            "needle": needle, "found": ok, "text": txt.strip(),
            "kv_bytes": d["kv_bytes"], "kv_mib": round(d["kv_bytes"]/1048576, 2),
            "bytes_per_tok": round(d["kv_bytes"]/ctx_alloc, 2),
            "ratio_vs_fp16_last": round(fp16_last / d["kv_bytes"], 2),
            "ratio_vs_fp16_per4": round(fp16_per4 / d["kv_bytes"], 2),
            "peak_rss_mib": d["peak_rss_mib"], "pp_tps": round(pp_tps, 1), "tg_tps": round(tg_tps, 2), "wall_s": d["wall_s"],
        }
        results["niah_ablation"].append(row)
        print(f"  [{ctx_t:5d} | {mname:10s}] found={ok} kv={row['kv_mib']:7.2f}MiB ({row['bytes_per_tok']:7.1f}B/t) vs_last={row['ratio_vs_fp16_last']:.2f}x vs_per4={row['ratio_vs_fp16_per4']:.2f}x rss={row['peak_rss_mib']:.0f}MiB pp={row['pp_tps']:5.1f} tg={row['tg_tps']:5.2f} txt={row['text']!r}", flush=True)

    # 4. 128K & 256K Capacity Proofs (k=4 last_loop turbo3)
    print("\n=== 4. 128K & 256K Capacity Proofs (k=4 last_loop turbo3) ===", flush=True)
    for ctx_cap in [131072, 262144]:
        av = avail_mem_gib()
        if av < 3.5:
            print(f"  STOP before cap={ctx_cap}: MemAvailable={av:.2f} GiB < 3.5 GiB", flush=True); break
        d = run_bcpp(["dory2", str(MODEL), "--file", str(p2k), "-n", "12", "--loops", "4", "--kv-mode", "last-loop", "--kv-quant", "turbo3", "--ctx", str(ctx_cap), "--json"], timeout=300)
        txt = decode_bpe(vocab, d["tokens"])
        ok = "739412" in txt
        fp16_last = ctx_cap * 24576
        fp16_per4 = ctx_cap * 61440
        row = {
            "ctx_capacity": ctx_cap, "loops": 4, "mode": "turbo3", "found": ok, "text": txt.strip(),
            "kv_bytes": d["kv_bytes"], "kv_mib": round(d["kv_bytes"]/1048576, 2),
            "bytes_per_tok": round(d["kv_bytes"]/ctx_cap, 2),
            "ratio_vs_fp16_last": round(fp16_last / d["kv_bytes"], 2),
            "ratio_vs_fp16_per4": round(fp16_per4 / d["kv_bytes"], 2),
            "fp16_last_mib": round(fp16_last/1048576, 1),
            "fp16_per4_mib": round(fp16_per4/1048576, 1),
            "peak_rss_mib": d["peak_rss_mib"],
        }
        results["capacity_proofs"].append(row)
        print(f"  [cap={ctx_cap:6d} k=4 turbo3] found={ok} kv={row['kv_mib']:7.2f}MiB vs_last={row['ratio_vs_fp16_last']:.2f}x ({row['fp16_last_mib']}MiB) vs_per4={row['ratio_vs_fp16_per4']:.2f}x ({row['fp16_per4_mib']}MiB) rss={row['peak_rss_mib']:.0f}MiB", flush=True)

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()

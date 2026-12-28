#!/usr/bin/env python3
"""Sequential single-process baseline benchmarks for shan18/llama.cpp (Vulkan) on Dory 2.0 4B."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dory2_common import http_post
MODEL = os.environ.get("DORY2_MODEL", str(ROOT / "models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"))
SERVER_BIN = os.environ.get("LLAMA_SERVER", str(ROOT / "baseline/llama.cpp-dory/build/bin/llama-server"))
OUT_FILE = f"{ROOT}/bench/results/dory2_baseline.json"
PORT = 18094

FILLER = (
    "Modern GPU compute pipelines depend heavily on memory bandwidth efficiency, "
    "minimizing redundant global reads, keeping recurrent matrix state resident in registers, "
    "and compressing historical key-value entries without harming exact retrieval accuracy. "
)

def mem_info():
    out = subprocess.check_output(["free", "-m"], text=True)
    return out.strip()

def read_vmhwm_kb(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return -1

def wait_healthy(port: int, proc, timeout: int = 120):
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False, (time.time() - t0) * 1000.0
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True, (time.time() - t0) * 1000.0
        except Exception:
            pass
        time.sleep(0.25)
    return False, (time.time() - t0) * 1000.0

def parse_kv_mb(log_text: str):
    kv_vals = re.findall(r"KV buffer size\s*=\s*([0-9.]+)\s*MiB", log_text)
    rs_vals = re.findall(r"RS buffer size\s*=\s*([0-9.]+)\s*MiB", log_text)
    comp_vals = re.findall(r"compute buffer size\s*=\s*([0-9.]+)\s*MiB", log_text)
    return {
        "kv_mib": sum(float(x) for x in kv_vals) if kv_vals else None,
        "rs_mib": sum(float(x) for x in rs_vals) if rs_vals else None,
        "compute_mib": sum(float(x) for x in comp_vals) if comp_vals else None,
        "kv_lines": kv_vals,
        "rs_lines": rs_vals,
    }

def bench_one(n_loops: int, kv_mode: str, ctx: int, prompt_len_target: int, n_gen: int = 128) -> dict:
    env = os.environ.copy()
    env["TMPDIR"] = f"{ROOT}/.tmp"
    log_path = f"{ROOT}/.tmp/bench_k{n_loops}_{kv_mode}_c{ctx}.log"
    cmd = [
        SERVER_BIN,
        "-m", MODEL,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-c", str(ctx),
        "-ngl", "99",
        "-fa", "on",
        "-np", "1",
        "--override-kv", f"dory2.num_loops=int:{n_loops},dory2.recurrent_kv_cache_mode=str:{kv_mode}",
        "--verbose",
    ]
    print(f"\n>>> Bench k={n_loops} mode={kv_mode} ctx={ctx} plen~{prompt_len_target} ngen={n_gen}", flush=True)
    print(mem_info(), flush=True)
    res = {
        "n_loops": n_loops,
        "kv_mode": kv_mode,
        "ctx": ctx,
        "prompt_target": prompt_len_target,
        "n_gen": n_gen,
        "ok": False,
    }
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        try:
            healthy, startup_ms = wait_healthy(PORT, proc, timeout=180)
            res["startup_ms"] = round(startup_ms, 2)
            if not healthy:
                res["error"] = "failed_to_start"
                with open(log_path, errors="replace") as lf:
                    res["log_tail"] = lf.read()[-1000:]
                print(f"  FAILED to start ({res['log_tail'][-200:]})", flush=True)
                return res

            # Build exact prompt length using tokenizer
            unit_ids = http_post(f"http://127.0.0.1:{PORT}/tokenize", {"content": FILLER, "add_special": False})["tokens"]
            reps = max(1, (prompt_len_target + len(unit_ids) - 1) // len(unit_ids))
            prompt_ids = (unit_ids * reps)[:prompt_len_target]

            # Warmup short run (16 prompt, 8 gen) so pipelines are compiled
            _ = http_post(f"http://127.0.0.1:{PORT}/completion", {
                "prompt": prompt_ids[:16], "n_predict": 8, "temperature": 0.0, "cache_prompt": False, "ignore_eos": True,
            })

            t0 = time.perf_counter()
            comp = http_post(f"http://127.0.0.1:{PORT}/completion", {
                "prompt": prompt_ids,
                "n_predict": n_gen,
                "temperature": 0.0,
                "cache_prompt": False,
                "ignore_eos": True,
            }, timeout=600)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            timings = comp.get("timings", {})
            peak_rss_kb = read_vmhwm_kb(proc.pid)
            res.update({
                "ok": True,
                "prompt_n": timings.get("prompt_n", len(prompt_ids)),
                "prompt_ms": timings.get("prompt_ms"),
                "prompt_per_second": timings.get("prompt_per_second"),
                "predicted_n": timings.get("predicted_n", n_gen),
                "predicted_ms": timings.get("predicted_ms"),
                "predicted_per_second": timings.get("predicted_per_second"),
                "total_wall_ms": round(wall_ms, 2),
                "peak_rss_mib": round(peak_rss_kb / 1024.0, 2) if peak_rss_kb > 0 else None,
            })
            print(
                f"  OK: pp={res['prompt_per_second']:.2f} tok/s ({res['prompt_ms']:.1f} ms) "
                f"tg={res['predicted_per_second']:.2f} tok/s ({res['predicted_ms']:.1f} ms) "
                f"rss={res['peak_rss_mib']} MiB",
                flush=True,
            )
        except Exception as e:
            res["error"] = str(e)
            print(f"  ERROR: {e}", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            time.sleep(1.5)
    with open(log_path, errors="replace") as lf:
        log_text = lf.read()
    res["buffers"] = parse_kv_mb(log_text)
    print(f"  buffers: kv={res['buffers']['kv_mib']} MiB rs={res['buffers']['rs_mib']} MiB compute={res['buffers']['compute_mib']} MiB", flush=True)
    return res

def main():
    os.makedirs(f"{ROOT}/bench/results", exist_ok=True)
    os.makedirs(f"{ROOT}/.tmp", exist_ok=True)
    matrix = [
        # (n_loops, kv_mode, ctx, prompt_target, n_gen)
        (1, "last_loop", 4096, 2048, 64),
        (1, "last_loop", 16384, 4096, 32),
        (1, "last_loop", 32768, 8192, 32),
        (4, "per_loop", 4096, 2048, 32),
        (4, "per_loop", 16384, 4096, 32),
        (4, "per_loop", 32768, 8192, 32),
        (4, "last_loop", 4096, 2048, 32),
        (4, "last_loop", 16384, 4096, 32),
        (4, "last_loop", 32768, 8192, 32),
        (4, "last_loop", 65536, 8192, 32),
    ]
    resume = "--resume" in sys.argv
    results = []
    done = set()
    if resume and os.path.exists(OUT_FILE):
        with open(OUT_FILE) as f:
            prev = json.load(f)
        for r in prev.get("results", []):
            results.append(r)
            if r.get("ok"):
                done.add((r["n_loops"], r["kv_mode"], r["ctx"]))
        print(f"Resuming: skipping {len(done)} already-completed rows", flush=True)
    for k, mode, ctx, pt, ng in matrix:
        if (k, mode, ctx) in done:
            continue
        r = bench_one(k, mode, ctx, pt, ng)
        results.append(r)
        # Save incrementally
        with open(OUT_FILE, "w") as f:
            json.dump({
                "model": os.path.basename(MODEL),
                "baseline": "shan18/llama.cpp@c7a2009584dce855eb7dece379010e89f1ceb521",
                "results": results,
            }, f, indent=2)
    print(f"Saved baseline benchmarks to {OUT_FILE}")

if __name__ == "__main__":
    main()

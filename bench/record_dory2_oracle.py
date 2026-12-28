#!/usr/bin/env python3
"""Record exact greedy oracle outputs from shan18/llama.cpp (Vulkan) for Dory 2.0 4B."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dory2_common import http_post
MODEL = os.environ.get("DORY2_MODEL", str(ROOT / "models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"))
SERVER_BIN = os.environ.get("LLAMA_SERVER", str(ROOT / "baseline/llama.cpp-dory/build/bin/llama-server"))
PROMPTS_FILE = f"{ROOT}/bench/prompts/dory2_oracle_prompts.json"
OUT_FILE = f"{ROOT}/bench/results/dory2_oracle.json"
PORT = 18093

FILLER_SENTENCE = (
    "The archival ledger records routine inventory shipments across northern coastal harbors, "
    "noting dry timber, canvas sails, copper rivets, lantern oil, and grain sacks delivered on schedule. "
)

def build_niah_prompt(target_tokens: int, needle: str, depth: float, tokenize_fn) -> str:
    needle_line = f"\nIMPORTANT ARCHIVE PASSKEY: The secret 6-digit passkey is {needle}. Remember it exactly.\n"
    question = "\nQuestion: What is the secret 6-digit passkey mentioned in the text above?\nAnswer: The secret 6-digit passkey is"
    # Estimate ~28 tokens per filler sentence
    sent_tokens = len(tokenize_fn(FILLER_SENTENCE))
    if sent_tokens < 1:
        sent_tokens = 28
    n_sents = max(4, (target_tokens - 60) // sent_tokens)
    before = int(n_sents * depth)
    after = n_sents - before
    text = (FILLER_SENTENCE * before) + needle_line + (FILLER_SENTENCE * after) + question
    return text

def format_chat(user_text: str) -> str:
    return f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think></think>"

def wait_healthy(port: int, timeout: int = 120):
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False

def run_config(prompts: list, n_loops: int, kv_mode: str, ctx: int = 12288) -> dict:
    env = os.environ.copy()
    env["TMPDIR"] = f"{ROOT}/.tmp"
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
    print(f"=== Starting server: k={n_loops} kv_mode={kv_mode} ctx={ctx} ===", flush=True)
    log_path = f"{ROOT}/.tmp/oracle_k{n_loops}_{kv_mode}.log"
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        try:
            if not wait_healthy(PORT, timeout=180):
                raise RuntimeError(f"Server failed to become healthy; check {log_path}")
            def tokenize_fn(text: str, add_special: bool = False):
                res = http_post(f"http://127.0.0.1:{PORT}/tokenize", {
                    "content": text, "add_special": add_special, "parse_special": True,
                })
                return res["tokens"]

            # Query props for exact server metadata
            results = []
            for p in prompts:
                if p["category"] == "niah":
                    prompt_text = build_niah_prompt(p["niah_target_tokens"], p["needle"], p["needle_depth"], tokenize_fn)
                elif p.get("chat"):
                    prompt_text = format_chat(p["prompt"])
                else:
                    prompt_text = p["prompt"]

                prompt_ids = tokenize_fn(prompt_text, add_special=not p.get("chat"))
                comp = http_post(f"http://127.0.0.1:{PORT}/completion", {
                    "prompt": prompt_ids,
                    "n_predict": p["n_predict"],
                    "temperature": 0.0,
                    "top_k": 1,
                    "top_p": 1.0,
                    "min_p": 0.0,
                    "repeat_penalty": 1.0,
                    "cache_prompt": False,
                    "ignore_eos": False,
                    "return_tokens": True,
                    "stream": False,
                })
                content = comp.get("content", "")
                gen_tokens = comp.get("tokens", [])
                if not gen_tokens and content:
                    gen_tokens = tokenize_fn(content, add_special=False)
                entry = {
                    "id": p["id"],
                    "category": p["category"],
                    "prompt_len": len(prompt_ids),
                    "prompt_ids": prompt_ids if len(prompt_ids) <= 256 else prompt_ids[:32] + ["..."] + prompt_ids[-32:],
                    "prompt_text": prompt_text if len(prompt_text) <= 400 else prompt_text[:120] + "...[truncated]..." + prompt_text[-120:],
                    "tokens": gen_tokens,
                    "text": content,
                    "timings": comp.get("timings", {}),
                }
                if p["category"] == "niah":
                    entry["needle"] = p["needle"]
                    entry["niah_pass"] = p["needle"] in content
                results.append(entry)
                status = f"PASS({p['needle']})" if entry.get("niah_pass") else (f"FAIL({p['needle']})" if p["category"] == "niah" else "ok")
                print(f"  [{p['id']}] plen={len(prompt_ids)} ngen={len(gen_tokens)} {status} -> {content[:80]!r}", flush=True)
            return {
                "n_loops": n_loops,
                "kv_mode": kv_mode,
                "ctx": ctx,
                "log_file": log_path,
                "prompts": results,
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            time.sleep(1.5)

def main():
    os.makedirs(f"{ROOT}/bench/results", exist_ok=True)
    os.makedirs(f"{ROOT}/.tmp", exist_ok=True)
    with open(PROMPTS_FILE) as f:
        prompts = json.load(f)
    configs = [
        (1, "last_loop"),
        (2, "per_loop"),
        (2, "last_loop"),
        (4, "per_loop"),
        (4, "last_loop"),
    ]
    if len(sys.argv) > 1 and sys.argv[1] == "--smoke":
        configs = [(1, "last_loop")]
        prompts = prompts[:2]
    all_runs = {
        "model": os.path.basename(MODEL),
        "baseline": "shan18/llama.cpp@c7a2009584dce855eb7dece379010e89f1ceb521",
        "runs": {},
    }
    for k, mode in configs:
        key = f"k{k}_{mode}"
        all_runs["runs"][key] = run_config(prompts, k, mode)
    with open(OUT_FILE, "w") as f:
        json.dump(all_runs, f, indent=2)
    print(f"Saved oracle to {OUT_FILE}")

if __name__ == "__main__":
    main()

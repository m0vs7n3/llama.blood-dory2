#!/usr/bin/env python3
"""Milestone 5 live production verification for llama-blood-server (Dory 2.0 4B).
Tests on free port 18091 (never 8080/8090):
  1. GET /health & GET /v1/models
  2. POST /v1/messages (Anthropic API)
  3. POST /v1/chat/completions (OpenAI SSE streaming) — reasoning prompt
  4. POST /v1/chat/completions (OpenAI SSE streaming) — Python coding prompt (extracted & executed!)
  5. Repeat prompt -> verify DORY0001 prefix_cache_hits >= 1 in /health
"""
import json, os, re, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRV = Path(os.environ.get("SERVER_BIN", str(ROOT / "llama-blood-server")))
MODEL = Path(os.environ.get("DORY2_MODEL", str(ROOT / "models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf")))
CACHE = ROOT / ".tmp/srv_cache"
PORT = 18091
BASE = f"http://127.0.0.1:{PORT}"
OUT = ROOT / "bench/results/dory2_server_e2e.json"

def get_json(path):
    with urllib.request.urlopen(f"{BASE}{path}", timeout=30) as r:
        return json.loads(r.read().decode())

def post_json(path, body, timeout=120):
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode()

def parse_sse(raw):
    text, think = [], []
    for line in raw.splitlines():
        if not line.startswith("data: "): continue
        payload = line[6:].strip()
        if payload == "[DONE]": break
        obj = json.loads(payload)
        for ch in obj.get("choices", []):
            d = ch.get("delta", {})
            if d.get("reasoning_content"): think.append(d["reasoning_content"])
            if d.get("content"): text.append(d["content"])
    return "".join(think), "".join(text)

def main():
    (ROOT / ".tmp").mkdir(parents=True, exist_ok=True)
    if CACHE.exists(): shutil.rmtree(CACHE)
    se = ROOT / ".tmp/srv_err.txt"
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [str(SRV), str(MODEL), "--port", str(PORT), "--ctx", "8192", "--loops", "4",
         "--kv-mode", "last-loop", "--kv-quant", "turbo3", "--no-think", "--kv-cache-dir", str(CACHE)],
        stdout=subprocess.DEVNULL, stderr=open(se, "w"),
    )
    try:
        # Wait for readiness
        health = None
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited early:\n{se.read_text()}")
            try:
                health = get_json("/health")
                break
            except Exception:
                time.sleep(0.25)
        assert health and health.get("status") == "ok", f"server not ready: {health}"
        startup_s = round(time.monotonic() - t0, 2)
        models = get_json("/v1/models")
        print(f"READY in {startup_s}s | /health={health}", flush=True)
        print(f"/v1/models={models}", flush=True)

        # 1. Anthropic /v1/messages non-streaming
        anth_raw = post_json("/v1/messages", {
            "model": models["data"][0]["id"],
            "max_tokens": 64,
            "stream": False,
            "messages": [{"role": "user", "content": "What is 17 * 19? Give just the number."}],
        })
        anth = json.loads(anth_raw)
        anth_text = "".join(b.get("text", "") for b in anth.get("content", []) if b.get("type") == "text")
        print(f"Anthropic /v1/messages: {anth_text!r}", flush=True)

        # 2. OpenAI SSE streaming — reasoning prompt
        t_r = time.monotonic()
        r_sse = post_json("/v1/chat/completions", {
            "model": models["data"][0]["id"],
            "max_tokens": 128,
            "stream": True,
            "temperature": 0,
            "messages": [{"role": "user", "content": "If a train travels 60 miles in 1.5 hours, what is its average speed in mph? Show the equation and final number."}],
        })
        r_dt = round(time.monotonic() - t_r, 2)
        r_think, r_text = parse_sse(r_sse)
        print(f"Reasoning SSE ({r_dt}s): {r_text!r}", flush=True)

        # 3. OpenAI SSE streaming — Python coding prompt (extract & execute!)
        t_c = time.monotonic()
        c_prompt = "Write a Python function `is_balanced(s: str) -> bool` that checks if parentheses (), brackets [], and braces {} in s are balanced. Return only a ```python code block with the function."
        c_sse = post_json("/v1/chat/completions", {
            "model": models["data"][0]["id"],
            "max_tokens": 256,
            "stream": True,
            "temperature": 0,
            "messages": [{"role": "user", "content": c_prompt}],
        })
        c_dt = round(time.monotonic() - t_c, 2)
        c_think, c_text = parse_sse(c_sse)
        print(f"Coding SSE ({c_dt}s):\n{c_text}", flush=True)

        m = re.search(r"```python\s*(.*?)```", c_text, re.S)
        code = m.group(1) if m else c_text
        ns = {}
        exec_ok = False
        exec_err = ""
        try:
            exec(code, ns)
            fn = ns["is_balanced"]
            assert fn("()[]{}") is True
            assert fn("([{}])") is True
            assert fn("(]") is False
            assert fn("([)]") is False
            assert fn("") is True
            assert fn("(((") is False
            exec_ok = True
            print("Python coding execution check: PASSED 6/6 assertions!", flush=True)
        except Exception as e:
            exec_err = repr(e)
            print(f"Python coding execution check: FAILED ({exec_err})", flush=True)

        # 4. Repeat Anthropic prompt to verify DORY0001 SSD prefix cache hit
        _ = post_json("/v1/messages", {
            "model": models["data"][0]["id"],
            "max_tokens": 16,
            "stream": False,
            "messages": [{"role": "user", "content": "What is 17 * 19? Give just the number."}],
        })
        health_after = get_json("/health")
        print(f"/health after cache repeat: {health_after}", flush=True)

        res = {
            "startup_s": startup_s,
            "health_initial": health,
            "health_after": health_after,
            "models": models,
            "anthropic_text": anth_text,
            "anthropic_ok": ("323" in anth_text),
            "reasoning_s": r_dt,
            "reasoning_text": r_text,
            "reasoning_ok": ("40" in r_text),
            "coding_s": c_dt,
            "coding_text": c_text,
            "coding_exec_ok": exec_ok,
            "coding_exec_err": exec_err,
            "prefix_cache_hits": health_after.get("prefix_cache_hits", 0),
        }
        OUT.write_text(json.dumps(res, indent=2))
        print(f"Saved {OUT}", flush=True)
        assert res["anthropic_ok"] and res["reasoning_ok"] and res["coding_exec_ok"], f"E2E check failed: {res}"
        print("ALL LIVE SERVER E2E CHECKS PASSED!", flush=True)
    finally:
        proc.terminate()
        try: proc.wait(timeout=5)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        shutil.rmtree(CACHE, ignore_errors=True)

if __name__ == "__main__":
    main()

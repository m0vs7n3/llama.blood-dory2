#!/usr/bin/env python3
"""End-to-end greedy token parity check: `bcpp dory2` (Vulkan) vs `bench/results/dory2_oracle.json`."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL = os.environ.get("DORY2_MODEL", str(ROOT / "models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"))
BCPP = os.environ.get("BCPP", str(ROOT / "bcpp"))
ORACLE_FILE = f"{ROOT}/bench/results/dory2_oracle.json"
PROMPTS_FILE = f"{ROOT}/bench/prompts/dory2_oracle_prompts.json"
OUT_FILE = f"{ROOT}/bench/results/dory2_m2_parity.json"
TMP_PROMPT = f"{ROOT}/.tmp/parity_prompt.txt"

FILLER_SENTENCE = (
    "The archival ledger records routine inventory shipments across northern coastal harbors, "
    "noting dry timber, canvas sails, copper rivets, lantern oil, and grain sacks delivered on schedule. "
)

def build_niah_prompt(target_tokens: int, needle: str, depth: float) -> str:
    needle_line = f"\nIMPORTANT ARCHIVE PASSKEY: The secret 6-digit passkey is {needle}. Remember it exactly.\n"
    question = "\nQuestion: What is the secret 6-digit passkey mentioned in the text above?\nAnswer: The secret 6-digit passkey is"
    n_sents = max(4, (target_tokens - 60) // 28)
    before = int(n_sents * depth)
    after = n_sents - before
    return (FILLER_SENTENCE * before) + needle_line + (FILLER_SENTENCE * after) + question

def run_bcpp_prompt(prompt_text: str, chat: bool, n_pred: int, k: int, mode: str, ctx: int = 12288):
    with open(TMP_PROMPT, "w", encoding="utf-8") as f:
        f.write(prompt_text)
    cmd = [
        BCPP, "dory2", MODEL,
        "--file", TMP_PROMPT,
        "-n", str(n_pred),
        "--loops", str(k),
        "--kv-mode", mode,
        "--ctx", str(ctx),
        "--json",
    ]
    if chat:
        cmd.extend(["--chat", "--no-think"])
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if res.returncode != 0:
        raise RuntimeError(f"bcpp failed rc={res.returncode}: {res.stderr}")
    data = json.loads(res.stdout.strip())
    data["wall_ms"] = round(wall_ms, 2)
    data["stderr"] = res.stderr.strip()
    return data

def main():
    os.makedirs(f"{ROOT}/.tmp", exist_ok=True)
    with open(ORACLE_FILE) as f:
        oracle = json.load(f)
    with open(PROMPTS_FILE) as f:
        prompts_meta = {p["id"]: p for p in json.load(f)}

    configs = [
        ("k1_last_loop", 1, "last_loop"),
        ("k2_per_loop", 2, "per_loop"),
        ("k2_last_loop", 2, "last_loop"),
        ("k4_per_loop", 4, "per_loop"),
        ("k4_last_loop", 4, "last_loop"),
    ]
    if "--quick" in sys.argv:
        configs = [("k1_last_loop", 1, "last_loop"), ("k4_last_loop", 4, "last_loop")]

    report = {"model": os.path.basename(MODEL), "configs": {}}
    total_tok = 0
    match_tok = 0
    exact_prompts = 0
    total_prompts = 0

    for key, k, mode in configs:
        run_or = oracle["runs"][key]
        print(f"\n=== {key} ===", flush=True)
        cfg_res = {"prompts": [], "token_matches": 0, "token_total": 0, "exact_prompts": 0}
        for p_or in run_or["prompts"]:
            pid = p_or["id"]
            pm = prompts_meta[pid]
            if "--quick" in sys.argv and pid not in ("arith_1", "fact_1", "chat_2", "niah_2k"):
                continue
            if pm["category"] == "niah":
                ptext = build_niah_prompt(pm["niah_target_tokens"], pm["needle"], pm["needle_depth"])
            else:
                ptext = pm["prompt"]
            # Use max(len(oracle), 1) and compare overlapping tokens
            n_pred = pm["n_predict"]
            out = run_bcpp_prompt(ptext, pm.get("chat", False), n_pred, k, mode)
            bt = out["tokens"]
            ot_raw = p_or["tokens"]
            # Strip trailing EOS tokens (11=<|im_end|>, 2=</s>) from oracle for clean parity comparison
            ot = list(ot_raw)
            while ot and ot[-1] in (11, 2):
                ot.pop()
            cmp_len = min(len(bt), len(ot))
            prefix_match = 0
            while prefix_match < cmp_len and bt[prefix_match] == ot[prefix_match]:
                prefix_match += 1
            tok_eq = sum(1 for a, b in zip(bt, ot) if a == b)
            is_exact = (bt == ot)
            cfg_res["token_matches"] += tok_eq
            cfg_res["token_total"] += max(len(ot), 1)
            if is_exact:
                cfg_res["exact_prompts"] += 1
            total_tok += max(len(ot), 1)
            match_tok += tok_eq
            if is_exact:
                exact_prompts += 1
            total_prompts += 1
            pp_s = (len(out["prompt_ids"]) - 1) / max(out["prefill_ms"] / 1000.0, 1e-6)
            tg_s = len(bt) / max(out["decode_ms"] / 1000.0, 1e-6)
            print(f"  [{pid:8s}] exact={is_exact!s:5s} prefix={prefix_match:2d}/{len(ot):2d} tok={tok_eq:2d}/{len(ot):2d} pp={pp_s:6.1f} t/s tg={tg_s:5.2f} t/s", flush=True)
            cfg_res["prompts"].append({
                "id": pid,
                "exact": is_exact,
                "prefix_match": prefix_match,
                "tok_eq": tok_eq,
                "oracle_len": len(ot),
                "bcpp_len": len(bt),
                "oracle_tokens": ot,
                "bcpp_tokens": bt,
                "prefill_ms": out["prefill_ms"],
                "decode_ms": out["decode_ms"],
                "pp_tok_s": round(pp_s, 2),
                "tg_tok_s": round(tg_s, 2),
            })
        pct = 100.0 * cfg_res["token_matches"] / max(cfg_res["token_total"], 1)
        cfg_res["token_match_pct"] = round(pct, 2)
        print(f"  --> {key}: {cfg_res['token_matches']}/{cfg_res['token_total']} ({pct:.2f}%), exact prompts={cfg_res['exact_prompts']}/{len(cfg_res['prompts'])}", flush=True)
        report["configs"][key] = cfg_res

    overall = 100.0 * match_tok / max(total_tok, 1)
    report["overall_token_match_pct"] = round(overall, 2)
    report["exact_prompts"] = exact_prompts
    report["total_prompts"] = total_prompts
    prev_exact = None
    prev_tok_pct = None
    if os.path.exists(OUT_FILE):
        try:
            prev = json.load(open(OUT_FILE))
            prev_exact = prev.get("exact_prompts")
            prev_tok_pct = prev.get("overall_token_match_pct")
        except (OSError, ValueError):
            pass
    with open(OUT_FILE, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nOVERALL: {match_tok}/{total_tok} ({overall:.2f}%), exact prompts={exact_prompts}/{total_prompts}")
    print(f"Saved to {OUT_FILE}")
    if prev_exact is not None and prev_tok_pct is not None:
        if exact_prompts < prev_exact or report["overall_token_match_pct"] < prev_tok_pct:
            print(f"REGRESSION: exact {prev_exact} -> {exact_prompts}, token match {prev_tok_pct:.2f}% -> {report['overall_token_match_pct']:.2f}%", file=sys.stderr)
            return 1
    if total_prompts == 0 or exact_prompts < total_prompts:
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Milestone 4 verification & benchmarks:
  4A: Persistent decode CB (--no-persist vs on) + BCPP_VK_CACHED A/B
  4B: Elastic self-speculative k=1 -> k=4 (per_loop 100% greedy parity, last_loop match, speedup)
  4C: Shared-prefix multi-agent batching bcpp dory2-agents (1/4/8 agents, parity + agg tok/s)
"""
import json, os, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BCPP = Path(os.environ.get("BCPP", str(ROOT / "bcpp")))
MODEL = Path(os.environ.get("DORY2_MODEL", str(ROOT / "models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf")))
TMP = ROOT / ".tmp"
TMP.mkdir(exist_ok=True)

def run_bcpp(args, env_extra=None, timeout=600):
    t0 = time.monotonic()
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    so, se = TMP / "m4_so.json", TMP / "m4_se.txt"
    with open(so, "w") as fso, open(se, "w") as fse:
        proc = subprocess.Popen([str(BCPP), *args], stdout=fso, stderr=fse, env=env)
        rss_kb = 0
        while proc.poll() is None:
            if time.monotonic() - t0 > timeout:
                proc.kill(); proc.wait(); raise subprocess.TimeoutExpired(args, timeout)
            try:
                for l in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                    if l.startswith("VmHWM:"): rss_kb = max(rss_kb, int(l.split()[1]))
            except OSError: pass
            time.sleep(0.05)
    out, err = so.read_text(errors="replace"), se.read_text(errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"bcpp failed ({proc.returncode}): {err[:1500]} {out[:500]}")
    d = json.loads(out.strip())
    d["peak_rss_mib"] = round(rss_kb / 1024.0, 1)
    d["wall_s"] = round(time.monotonic() - t0, 2)
    return d

def tg_tps(d):
    ms = float(d["decode_ms"])
    nt = d.get("total_tokens", len(d["tokens"]))
    return nt / (ms / 1000.0) if ms > 0 else 0.0

def main():
    # --- 4A: Persistent CB & HOST_CACHED A/B ---
    print("=== 4A: Persistent CB & HOST_CACHED A/B ===", flush=True)
    ab_rows = []
    prompt = "Explain why prime numbers are infinite in clear mathematical steps:"
    for k, kvq in [(1, "fp16"), (1, "turbo3"), (4, "fp16"), (4, "turbo3")]:
        ref_toks = None
        for label, extra_args, env_e in [
            ("no_persist", ["--no-persist"], None),
            ("persist",    [],               None),
            ("persist_cached", [],           {"BCPP_VK_CACHED": "1"}),
        ]:
            tps_list = []
            for _ in range(2):
                d = run_bcpp(["dory2", str(MODEL), "--prompt", prompt, "-n", "64", "--loops", str(k), "--kv-mode", "last-loop", "--kv-quant", kvq, "--ctx", "2048", "--json", *extra_args], env_extra=env_e)
                if ref_toks is None: ref_toks = d["tokens"]
                assert d["tokens"] == ref_toks, f"4A mismatch {k} {kvq} {label}"
                tps_list.append(tg_tps(d))
            mean_tps = round(sum(tps_list) / len(tps_list), 2)
            ab_rows.append({"loops": k, "kv_quant": kvq, "variant": label, "tg_tps": mean_tps, "exact": True, "rss_mib": d["peak_rss_mib"]})
            print(f"  [k={k} {kvq:6s} | {label:14s}] tg={mean_tps:5.2f} t/s rss={d['peak_rss_mib']:.0f}MiB exact=True", flush=True)
    (ROOT / "bench/results/dory2_m4_ab.json").write_text(json.dumps(ab_rows, indent=2))

    # --- 4B: Elastic Self-Speculative k=1 -> k=4 ---
    print("\n=== 4B: Elastic Self-Speculative k=1 -> k=4 ===", flush=True)
    oracle = {p["id"]: p for p in json.loads((ROOT / "bench/prompts/dory2_oracle_prompts.json").read_text())}
    spec_prompts = ["arith_1", "arith_2", "logic_1", "code_1", "fact_1", "chat_1"]
    spec_rows = []
    for kv_mode in ["per-loop", "last-loop"]:
        for kvq in ["fp16", "turbo3"]:
            for pid in spec_prompts:
                pe = oracle[pid]
                pflags = ["--prompt", pe["prompt"]] + (["--chat"] if pe.get("chat") else [])
                ref = run_bcpp(["dory2", str(MODEL), *pflags, "-n", "48", "--loops", "4", "--kv-mode", kv_mode, "--kv-quant", kvq, "--ctx", "2048", "--json"])
                ref_tps = round(tg_tps(ref), 2)
                for g_flag, g_label in [("--spec-gamma", "3"), ("--spec-gamma", "4"), ("--spec-adaptive", "adapt")]:
                    if kv_mode == "last-loop" and kvq == "turbo3" and g_label != "4":
                        continue
                    sargs = ["--spec-draft-loops", "1"] + (["--spec-gamma", "4", "--spec-adaptive"] if g_label == "adapt" else [g_flag, g_label])
                    sd = run_bcpp(["dory2", str(MODEL), *pflags, "-n", "48", "--loops", "4", "--kv-mode", kv_mode, "--kv-quant", kvq, "--ctx", "2048", "--json", *sargs])
                    stps = round(tg_tps(sd), 2)
                    exact = (sd["tokens"] == ref["tokens"])
                    match_n = sum(1 for a, b in zip(ref["tokens"], sd["tokens"]) if a == b)
                    acc_rate = round(sd["spec_accepted"] / sd["spec_drafted"], 4) if sd["spec_drafted"] else 0.0
                    mean_tok_rnd = round((sd["spec_accepted"] + sd["spec_rounds"]) / sd["spec_rounds"], 2) if sd["spec_rounds"] else 0.0
                    row = {
                        "prompt": pid, "kv_mode": kv_mode, "kv_quant": kvq, "gamma": g_label,
                        "exact": exact, "match_tok": f"{match_n}/{len(ref['tokens'])}",
                        "ref_tps": ref_tps, "spec_tps": stps, "speedup_x": round(stps / ref_tps, 2) if ref_tps else 0.0,
                        "acc_rate": acc_rate, "tok_per_round": mean_tok_rnd,
                        "accepted": sd["spec_accepted"], "drafted": sd["spec_drafted"], "rounds": sd["spec_rounds"],
                        "rss_mib": sd["peak_rss_mib"],
                    }
                    spec_rows.append(row)
                    print(f"  [{pid:7s} {kv_mode:9s} {kvq:6s} g={g_label:5s}] exact={exact} ({row['match_tok']}) acc={acc_rate*100:5.1f}% {row['tok_per_round']:.2f}t/r ref={ref_tps:5.2f} spec={stps:5.2f} ({row['speedup_x']:.2f}x)", flush=True)
                    if kv_mode == "per-loop" and g_label == "4" and kvq == "fp16":
                        if not exact:
                            print(f"    NOTE per_loop mismatch: ref={ref['tokens'][:12]} spec={sd['tokens'][:12]}", flush=True)
    (ROOT / "bench/results/dory2_m4_speculative.json").write_text(json.dumps(spec_rows, indent=2))

    # --- 4C: Shared-Prefix Multi-Agent Batching ---
    print("\n=== 4C: Shared-Prefix Multi-Agent Batching (dory2-agents) ===", flush=True)
    filler = "The archival committee reviewed the municipal ledger for quarter three. All inspections of the northern aqueduct and eastern tram depot proceeded on schedule. "
    prefix_file = TMP / "ag_prefix.txt"
    prefix_file.write_text(filler * 60 + "\nArchive Summary:\n")
    sufs = [
        "List three key points:",
        "Write a one-sentence conclusion:",
        "What is the main topic?",
        "Summarize in five words:",
        "Identify the locations mentioned:",
        "Describe the overall status:",
        "Give a short headline:",
        "State the next action:",
    ]
    ag_rows = []
    for k in [1, 4]:
        for A in [1, 4, 8]:
            sf = TMP / f"ag_suf_{A}.json"
            sf.write_text(json.dumps(sufs[:A]))
            d = run_bcpp(["dory2-agents", str(MODEL), "--prefix", str(prefix_file), "--suffixes", str(sf), "-n", "64", "--loops", str(k), "--kv-mode", "last-loop", "--ctx", "4096", "--tail", "256", "--ignore-eos", "--json"])
            agg = round(tg_tps(d), 2)
            per_ag = round(agg / A, 2)
            row = {
                "loops": k, "agents": A, "prefix_tokens": d["prefix_tokens"],
                "total_tokens": d["total_tokens"], "agg_tps": agg, "per_agent_tps": per_ag,
                "shared_kv_mib": round(d["shared_kv_bytes"]/1048576, 2),
                "tail_kv_mib": round(d["tail_kv_bytes"]/1048576, 2),
                "rss_mib": d["peak_rss_mib"], "prefill_ms": d["prefill_ms"], "decode_ms": d["decode_ms"],
            }
            ag_rows.append(row)
            print(f"  [k={k} A={A}] agg={agg:6.2f} t/s ({per_ag:5.2f}/agent) shared_kv={row['shared_kv_mib']:.1f}MiB tail_kv={row['tail_kv_mib']:.1f}MiB rss={row['rss_mib']:.0f}MiB", flush=True)
    # Parity check: A=1 and A=4 agent[0] vs single-agent bcpp dory2
    sf1 = TMP / "ag_suf_1.json"; sf1.write_text(json.dumps([sufs[0]]))
    sf4 = TMP / "ag_suf_4.json"; sf4.write_text(json.dumps(sufs[:4]))
    combo = TMP / "ag_combo.txt"; combo.write_text(prefix_file.read_text() + sufs[0])
    d_single = run_bcpp(["dory2", str(MODEL), "--file", str(combo), "-n", "32", "--loops", "4", "--kv-mode", "last-loop", "--kv-quant", "fp16", "--ctx", "4096", "--ignore-eos", "--json"])
    d_a1 = run_bcpp(["dory2-agents", str(MODEL), "--prefix", str(prefix_file), "--suffixes", str(sf1), "-n", "32", "--loops", "4", "--kv-mode", "last-loop", "--ctx", "4096", "--tail", "256", "--ignore-eos", "--json"])
    d_a4 = run_bcpp(["dory2-agents", str(MODEL), "--prefix", str(prefix_file), "--suffixes", str(sf4), "-n", "32", "--loops", "4", "--kv-mode", "last-loop", "--ctx", "4096", "--tail", "256", "--ignore-eos", "--json"])
    p1 = (d_a1["tokens"][0] == d_single["tokens"])
    p4 = (d_a4["tokens"][0] == d_single["tokens"])
    m1 = sum(1 for a, b in zip(d_a1["tokens"][0], d_single["tokens"]) if a == b)
    m4 = sum(1 for a, b in zip(d_a4["tokens"][0], d_single["tokens"]) if a == b)
    print(f"  Parity vs single dory2: A=1 exact={p1} ({m1}/32), A=4 exact={p4} ({m4}/32)", flush=True)
    (ROOT / "bench/results/dory2_m4_agents.json").write_text(json.dumps({"scaling": ag_rows, "parity": {"a1_exact": p1, "a1_match": f"{m1}/32", "a4_exact": p4, "a4_match": f"{m4}/32"}}, indent=2))
    print("\nALL MILESTONE 4 BENCHMARKS SAVED!", flush=True)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Verify 100% exact token-ID parity between `bcpp tokenize` and `shan18/llama.cpp`'s `llama-tokenize`."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MODEL = os.environ.get("DORY2_MODEL", str(ROOT / "models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"))
BCPP = os.environ.get("BCPP", str(ROOT / "bcpp"))
LLAMA_TOK = os.environ.get("LLAMA_TOKENIZE", str(ROOT / "baseline/llama.cpp-dory/build/bin/llama-tokenize"))
TMP_TXT = f"{ROOT}/.tmp/tok_test.txt"

CASES = [
    ("hello", "Hello, world!"),
    ("camelcase", "FooBarBaz HTMLParser getElementById XMLHttpRequest"),
    ("numbers", "0 123 456789 3.14159 2026-12-27"),
    ("punct", "foo/bar\na!=b//c (x+y)*z\n\nend."),
    ("unicode", "Brasília café naïve résumé 日本語 42"),
    ("chatml", "<|im_start|>user\nGive a one-sentence definition of a hash table.<|im_end|>\n<|im_start|>assistant\n<think></think>"),
    ("think_tags", "<|im_start|>assistant\n<think>\nLet's compute 347*28.</think>9716<|im_end|>\n"),
    ("code", "def is_palindrome(s: str) -> bool:\n    t = ''.join(c.lower() for c in s if c.isalnum())\n    return t == t[::-1]\n"),
    ("arith_1", "Compute 347 * 28 step by step and finish with the exact integer.\n347 * 20 ="),
    ("logic_1", "If all bloops are razzies and some razzies are lazzies, does it follow that all bloops are lazzies? Answer with Yes or No and a one-sentence explanation.\nAnswer:"),
    ("fact_1", "The capital of France is Paris. The capital of Japan is Tokyo. The capital of Australia is"),
    ("whitespace", "   indented\n\t\ttabbed   \n\n\nfinal   "),
]

def run_bcpp(text: str):
    with open(TMP_TXT, "w", encoding="utf-8") as f:
        f.write(text)
    out = subprocess.check_output([BCPP, "tokenize", MODEL, TMP_TXT], text=True)
    return json.loads(out.strip())

def run_llama(text: str):
    with open(TMP_TXT, "w", encoding="utf-8") as f:
        f.write(text)
    out = subprocess.check_output([LLAMA_TOK, "-m", MODEL, "-f", TMP_TXT, "--ids", "--no-escape", "--log-disable"], text=True)
    return json.loads(out.strip())

def main():
    os.makedirs(f"{ROOT}/.tmp", exist_ok=True)
    passed = 0
    for name, text in CASES:
        b_ids = run_bcpp(text)
        l_ids = run_llama(text)
        if b_ids == l_ids:
            passed += 1
            print(f"  PASS [{name:12s}] ({len(b_ids)} tokens)")
        else:
            print(f"  FAIL [{name:12s}] bcpp={b_ids} vs llama={l_ids}")
    print(f"Tokenizer parity: {passed}/{len(CASES)} exact matches")
    sys.exit(0 if passed == len(CASES) else 1)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Shared helpers for LFM3 test scripts (stdlib only)."""
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_llama_server(override):
    cands = [override, os.environ.get("LLAMA_SERVER"), shutil.which("llama-server"),
             os.path.join(ROOT, "bench/baseline/llama-b13707/llama-server")]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def read_eos_ids(model):
    try:
        sys.path.insert(0, os.path.join(ROOT, "tests"))
        import check_lfm3_parity as parity
        return parity.read_gguf_eos_ids(model)
    except Exception:
        return set()

#!/usr/bin/env python3
"""Shared helpers for LFM3 and compatibility test scripts (stdlib only)."""
import json
import os
import shutil
import socket
import sys
import urllib.request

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


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port, path, body, timeout=120):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def env_with_libs():
    return os.environ.copy()


class Reporter:
    """Counts failed checks and prints stable ok/BAD lines."""

    def __init__(self):
        self.bad = 0

    def report(self, ok, text):
        self.bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {text}", flush=True)

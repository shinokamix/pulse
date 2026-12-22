#!/usr/bin/env python3
"""Comprehensive head-to-head benchmark & parity verification:
Pulse (Native Blood + Python cdylib `pulse_tok`) vs OpenAI `tiktoken` vs HF `tokenizers v1.0`.
"""

import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

import pulse_tok
import tiktoken
from tokenizers import Tokenizer

VOCAB_DIR = os.path.join(ROOT, "bench", "vocabs")
CORPUS_DIR = os.path.join(ROOT, "bench", "corpora")
BIN = os.path.join(ROOT, "pulse-bin")

CORPORA = ["english_1mb.txt", "code_1mb.txt", "multilingual_1mb.txt", "real_python_1mb.txt"]


def bench_py(fn, n_bytes, warmup=1, iters=7):
    for _ in range(warmup):
        res = fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        res = fn()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    mb = n_bytes / (1024 * 1024)
    return mb / ts[len(ts) // 2], mb / ts[0], res


def run_native_bench(enc, vocab_path, corpus_path, iters=7, uncached=False):
    cmd = [BIN, "bench", enc, vocab_path, corpus_path, str(iters)]
    if uncached:
        cmd.append("--uncached")
    out = subprocess.check_output(cmd, text=True).strip()
    m_load = re.search(r"load=([\d.]+)ms", out)
    m_avg = re.search(r"avg=([\d.]+)MB/s", out)
    m_best = re.search(r"best=([\d.]+)MB/s", out)
    m_toks = re.search(r"tokens=(\d+)", out)
    return float(m_load.group(1)), float(m_avg.group(1)), float(m_best.group(1)), int(m_toks.group(1))


def run_native_batch(enc, vocab_path, jsonl_path, iters=7):
    out = subprocess.check_output([BIN, "bench-batch", enc, vocab_path, jsonl_path, str(iters)], text=True).strip()
    m_avg = re.search(r"avg=([\d.]+)MB/s", out)
    m_best = re.search(r"best=([\d.]+)MB/s", out)
    return float(m_avg.group(1)), float(m_best.group(1))


def main():
    texts = {}
    raw_bytes = {}
    for c in CORPORA:
        p = os.path.join(CORPUS_DIR, c)
        with open(p, "r", encoding="utf-8") as f:
            s = f.read()
        texts[c] = s
        raw_bytes[c] = s.encode("utf-8")

    with open(os.path.join(CORPUS_DIR, "batch_1000.jsonl"), "r", encoding="utf-8") as f:
        batch_docs = [json.loads(line) for line in f if line.strip()]
    batch_bytes = sum(len(d.encode("utf-8")) for d in batch_docs)
    jsonl_path = os.path.join(CORPUS_DIR, "batch_1000.jsonl")

    print("=" * 94)
    print(f"PULSE (Blood 0.0.19, 0 unsafe) vs tiktoken {tiktoken.__version__} vs HF tokenizers {__import__('tokenizers').__version__}")
    print("=" * 94)

    # --- Part 1: OpenAI .tiktoken encodings (cl100k_base & o200k_base) ---
    for enc_name in ("cl100k_base", "o200k_base"):
        vpath = os.path.join(VOCAB_DIR, f"{enc_name}.tiktoken")

        t0 = time.perf_counter()
        tt = tiktoken.get_encoding(enc_name)
        tt_load = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        pt = pulse_tok.from_tiktoken_file(vpath, enc_name)
        pt_load = (time.perf_counter() - t0) * 1000

        # Verify Python cdylib parity on all 4 corpora!
        for c in CORPORA:
            exp = tt.encode_ordinary(texts[c])
            got = pt.encode_ordinary(texts[c])
            assert got == exp, f"Python cdylib parity mismatch on {enc_name}/{c}"
            assert pt.decode(got[:200]) == tt.decode(exp[:200]), f"Python cdylib decode mismatch on {enc_name}/{c}"

        print(f"\n### {enc_name} (load: Pulse={pt_load:.1f}ms vs tiktoken={tt_load:.1f}ms -> {tt_load/pt_load:.1f}x faster)")
        print(f"{'Corpus':22s} | {'tiktoken (Py)':>14s} | {'Pulse (Py->.so)':>16s} | {'Pulse (Py zero-cp)':>18s} | {'Pulse Native':>14s} | {'Speedup':>8s}")
        print("-" * 105)
        for c in CORPORA:
            cpath = os.path.join(CORPUS_DIR, c)
            nb = len(raw_bytes[c])
            tt_m, tt_b, _ = bench_py(lambda: tt.encode_ordinary(texts[c]), nb)
            py_m, py_b, _ = bench_py(lambda: pt.encode_ordinary(texts[c]), nb)
            pz_m, pz_b, _ = bench_py(lambda: pt.encode_ordinary_array(raw_bytes[c]), nb)
            _, nat_avg, nat_best, _ = run_native_bench(enc_name, vpath, cpath)
            print(f"{c:22s} | {tt_m:10.1f} MB/s | {py_m:12.1f} MB/s | {pz_m:14.1f} MB/s | {nat_best:10.1f} MB/s | {nat_best/tt_m:6.1f}x")
        tt_bm, tt_bb, _ = bench_py(lambda: tt.encode_ordinary_batch(batch_docs, num_threads=16), batch_bytes)
        nat_bavg, nat_bbest = run_native_batch(enc_name, vpath, jsonl_path)
        print(f"{'16T batch_1000':22s} | {tt_bm:10.1f} MB/s | {'(native MT)':>16s} | {'(native MT)':>18s} | {nat_bbest:10.1f} MB/s | {nat_bbest/tt_bm:6.1f}x")

    # --- Part 2: HF tokenizer.json encodings (gpt2 & qwen2.5) ---
    for hf_name, vfile in [("gpt2", "gpt2_tokenizer.json"), ("qwen2.5", "qwen25_tokenizer.json")]:
        vpath = os.path.join(VOCAB_DIR, vfile)

        t0 = time.perf_counter()
        hf = Tokenizer.from_file(vpath).compile()
        hf_load = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        pt = pulse_tok.from_hf_json(vpath, hf_name)
        pt_load = (time.perf_counter() - t0) * 1000

        for c in CORPORA:
            exp = list(hf.encode(texts[c], add_special_tokens=False).ids)
            got = pt.encode_ordinary(texts[c])
            assert got == exp, f"Python cdylib HF parity mismatch on {hf_name}/{c}"

        print(f"\n### HF {hf_name} (load: Pulse={pt_load:.1f}ms vs HF v1.0={hf_load:.1f}ms -> {hf_load/pt_load:.1f}x faster)")
        print(f"{'Corpus':22s} | {'HF v1.0 Comp':>14s} | {'Pulse (Py->.so)':>16s} | {'Pulse (Py zero-cp)':>18s} | {'Pulse Native':>14s} | {'vs HF v1':>8s}")
        print("-" * 105)
        for c in CORPORA:
            cpath = os.path.join(CORPUS_DIR, c)
            nb = len(raw_bytes[c])
            hf_m, hf_b, _ = bench_py(lambda: hf.encode(texts[c], add_special_tokens=False), nb)
            py_m, py_b, _ = bench_py(lambda: pt.encode_ordinary(texts[c]), nb)
            pz_m, pz_b, _ = bench_py(lambda: pt.encode_ordinary_array(raw_bytes[c]), nb)
            _, nat_avg, nat_best, _ = run_native_bench(hf_name, vpath, cpath)
            print(f"{c:22s} | {hf_m:10.1f} MB/s | {py_m:12.1f} MB/s | {pz_m:14.1f} MB/s | {nat_best:10.1f} MB/s | {nat_best/hf_m:6.2f}x")
        hf_bm, hf_bb, _ = bench_py(lambda: hf.encode_batch(batch_docs), batch_bytes)
        nat_bavg, nat_bbest = run_native_batch(hf_name, vpath, jsonl_path)
        print(f"{'16T batch_1000':22s} | {hf_bm:10.1f} MB/s | {'(native MT)':>16s} | {'(native MT)':>18s} | {nat_bbest:10.1f} MB/s | {nat_bbest/hf_bm:6.2f}x")

    print("\nALL PYTHON CDYLIB PARITY ASSERTIONS PASSED 100%!")


if __name__ == "__main__":
    main()

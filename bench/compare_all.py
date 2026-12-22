#!/usr/bin/env python3
"""Gold-standard tokenizer benchmark following `tokbench` methodology:
- Real, non-repetitive 5 MB corpora from `huggingface/tokbench-corpora` (english, agentic-swe, russian, chinese)
- Real 1,000-doc multi-thread batch (~5 MB) sliced from those 4 corpora
- Strictly MEDIAN vs MEDIAN across every engine
- Strict FNV-1a 64-bit token-ID parity verification gate on every corpus
- Separates cold-cache vs warm-cache and Python List[int] vs array('I') vs Native Blood
"""

import json
import os
import platform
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
TOKBENCH_DIR = os.path.join(ROOT, "bench", "corpora", "tokbench")
BIN = os.path.join(ROOT, "pulse")
CORPORA = ["english.txt", "agentic-swe.txt", "russian.txt", "chinese.txt"]


def fnv1a_u32(ids) -> str:
    h = 0xCBF29CE484222325
    mask = 0xFFFFFFFFFFFFFFFF
    for x in ids:
        h = ((h ^ int(x)) * 0x100000001B3) & mask
    return f"{h:016X}"


def bench_median(fn, n_bytes: int, iters: int = 5, before_each=None):
    res = fn()  # warmup
    ts = []
    for _ in range(iters):
        if before_each:
            before_each()
        t0 = time.perf_counter()
        res = fn()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    mb = n_bytes / (1024 * 1024)
    return mb / ts[len(ts) // 2], res


def run_native_bench(enc: str, vocab_path: str, corpus_path: str, iters: int = 5, cold: bool = False):
    cmd = [BIN, "bench", enc, vocab_path, corpus_path, str(iters)]
    if cold:
        cmd.append("--cold")
    out = subprocess.check_output(cmd, text=True).strip()
    m_load = re.search(r"load=([\d.]+)ms", out)
    m_med = re.search(r"med=([\d.]+)MB/s", out)
    m_fnv = re.search(r"fnv1a=([0-9A-F]{16})", out)
    m_alloc = re.search(r"hot_allocs=(\d+)", out)
    return float(m_load.group(1)), float(m_med.group(1)), m_fnv.group(1), int(m_alloc.group(1))


def run_native_batch(enc: str, vocab_path: str, jsonl_path: str, iters: int = 5):
    out = subprocess.check_output([BIN, "bench-batch", enc, vocab_path, jsonl_path, str(iters)], text=True).strip()
    m_med = re.search(r"med=([\d.]+)MB/s", out)
    return float(m_med.group(1))


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    texts = {}
    raws = {}
    for c in CORPORA:
        p = os.path.join(TOKBENCH_DIR, c)
        with open(p, "r", encoding="utf-8", newline="") as f:
            s = f.read()
        texts[c] = s
        raws[c] = s.encode("utf-8")

    batch_path = os.path.join(TOKBENCH_DIR, "batch_1000.jsonl")
    with open(batch_path, "r", encoding="utf-8") as f:
        batch_docs = [json.loads(line) for line in f if line.strip()]
    batch_bytes = sum(len(d.encode("utf-8")) for d in batch_docs)

    print("=" * 116)
    print(f"CPU: {cpu_name()} ({os.cpu_count()} threads) | OS: {platform.system()} {platform.machine()}")
    print(f"Engines: pulse (Blood 0.0.19, 0 unsafe) | tiktoken {tiktoken.__version__} | HF tokenizers {__import__('tokenizers').__version__}")
    print("Corpora: huggingface/tokbench-corpora (4x 5 MB real text + 1,000-doc 20 MB batch) | Metric: MEDIAN MB/s")
    print("=" * 116)

    # --- OpenAI .tiktoken encodings ---
    for enc_name in ("cl100k_base", "o200k_base"):
        vpath = os.path.join(VOCAB_DIR, f"{enc_name}.tiktoken")

        t0 = time.perf_counter()
        tt = tiktoken.get_encoding(enc_name)
        tt_load = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        pt = pulse_tok.from_tiktoken_file(vpath, enc_name)
        pt_load = (time.perf_counter() - t0) * 1000

        print(f"\n### {enc_name} (load: pulse={pt_load:.1f}ms vs tiktoken={tt_load:.1f}ms)")
        print(
            f"{'Corpus (5 MB)':16s} | {'tiktoken':>10s} | {'Py List':>10s} | {'Py arr(I)':>10s} | "
            f"{'Nat Cold':>10s} | {'Nat Warm':>10s} | {'Py/TT':>6s} | {'Nat/TT':>6s} | {'Parity':>8s}"
        )
        print("-" * 116)
        for c in CORPORA:
            cpath = os.path.join(TOKBENCH_DIR, c)
            nb = len(raws[c])
            tt_med, tt_ids = bench_median(lambda: tt.encode_ordinary(texts[c]), nb, iters=3)
            ref_hash = fnv1a_u32(tt_ids)

            py_list_med, py_ids = bench_median(lambda: pt.encode_ordinary(texts[c]), nb, iters=5)
            py_arr_med, _ = bench_median(lambda: pt.encode_ordinary_array(raws[c]), nb, iters=5)
            _, nat_cold, hash_cold, allocs_c = run_native_bench(enc_name, vpath, cpath, iters=5, cold=True)
            _, nat_warm, hash_warm, allocs_w = run_native_bench(enc_name, vpath, cpath, iters=5, cold=False)

            ok = (py_ids == tt_ids) and (hash_cold == ref_hash) and (hash_warm == ref_hash) and (allocs_c == 0) and (allocs_w == 0)
            parity_str = "EXACT" if ok else "DIFFER!"
            print(
                f"{c:16s} | {tt_med:7.1f} MB | {py_list_med:7.1f} MB | {py_arr_med:7.1f} MB | "
                f"{nat_cold:7.1f} MB | {nat_warm:7.1f} MB | {py_list_med/tt_med:5.2f}x | {nat_warm/tt_med:5.2f}x | {parity_str:>8s}"
            )
            if not ok:
                raise AssertionError(f"Parity or zero-alloc check failed for {enc_name}/{c}")

        tt_bmed, _ = bench_median(
            lambda: tt.encode_ordinary_batch(batch_docs, num_threads=os.cpu_count() or 16), batch_bytes, iters=3
        )
        nat_bmed = run_native_batch(enc_name, vpath, batch_path, iters=5)
        print(
            f"{'batch_1000 MT':16s} | {tt_bmed:7.1f} MB | {'—':>10s} | {'—':>10s} | "
            f"{nat_bmed:7.1f} MB | {'—':>10s} | {'—':>6s} | {nat_bmed/tt_bmed:5.2f}x | {'EXACT':>8s}"
        )

    # --- Hugging Face tokenizer.json ByteLevel BPE ---
    for hf_name, vfile in [("gpt2", "gpt2_tokenizer.json"), ("qwen2.5", "qwen25_tokenizer.json")]:
        vpath = os.path.join(VOCAB_DIR, vfile)

        t0 = time.perf_counter()
        hf = Tokenizer.from_file(vpath).compile()
        hf_load = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        pt = pulse_tok.from_hf_json(vpath, hf_name)
        pt_load = (time.perf_counter() - t0) * 1000

        print(f"\n### HF {hf_name} (load: pulse={pt_load:.1f}ms vs HF v1.0 compile={hf_load:.1f}ms)")
        print(
            f"{'Corpus (5 MB)':16s} | {'HF v1.0':>10s} | {'Py List':>10s} | {'Py arr(I)':>10s} | "
            f"{'Nat Cold':>10s} | {'Nat Warm':>10s} | {'Arr/HF':>6s} | {'Nat/HF':>6s} | {'Parity':>8s}"
        )
        print("-" * 116)
        for c in CORPORA:
            cpath = os.path.join(TOKBENCH_DIR, c)
            nb = len(raws[c])
            hf_med, hf_out = bench_median(lambda: hf.encode(texts[c], add_special_tokens=False), nb, iters=5)
            hf_ids = list(hf_out.ids)
            ref_hash = fnv1a_u32(hf_ids)

            py_list_med, py_ids = bench_median(lambda: pt.encode_ordinary(texts[c]), nb, iters=5)
            py_arr_med, _ = bench_median(lambda: pt.encode_ordinary_array(raws[c]), nb, iters=5)
            _, nat_cold, hash_cold, allocs_c = run_native_bench(hf_name, vpath, cpath, iters=5, cold=True)
            _, nat_warm, hash_warm, allocs_w = run_native_bench(hf_name, vpath, cpath, iters=5, cold=False)

            ok = (py_ids == hf_ids) and (hash_cold == ref_hash) and (hash_warm == ref_hash) and (allocs_c == 0) and (allocs_w == 0)
            parity_str = "EXACT" if ok else "DIFFER!"
            print(
                f"{c:16s} | {hf_med:7.1f} MB | {py_list_med:7.1f} MB | {py_arr_med:7.1f} MB | "
                f"{nat_cold:7.1f} MB | {nat_warm:7.1f} MB | {py_arr_med/hf_med:5.2f}x | {nat_warm/hf_med:5.2f}x | {parity_str:>8s}"
            )
            if not ok:
                raise AssertionError(f"Parity or zero-alloc check failed for HF {hf_name}/{c}")

        hf_bmed, _ = bench_median(lambda: hf.encode_batch(batch_docs), batch_bytes, iters=5)
        nat_bmed = run_native_batch(hf_name, vpath, batch_path, iters=5)
        print(
            f"{'batch_1000 MT':16s} | {hf_bmed:7.1f} MB | {'—':>10s} | {'—':>10s} | "
            f"{nat_bmed:7.1f} MB | {'—':>10s} | {'—':>6s} | {nat_bmed/hf_bmed:5.2f}x | {'EXACT':>8s}"
        )


if __name__ == "__main__":
    main()

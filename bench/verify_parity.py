#!/usr/bin/env python3
"""Differential parity verifier: pulse (Blood) vs tiktoken (Rust) across edge cases and 1MB corpora."""

import json
import os
import subprocess
import sys
import tiktoken

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
BIN = os.path.join(ROOT_DIR, "pulse-bin")
VOCAB_DIR = os.path.join(BASE_DIR, "vocabs")
CORPUS_DIR = os.path.join(BASE_DIR, "corpora")


def run_pulse(enc_name, text, special=False):
    vocab = os.path.join(VOCAB_DIR, f"{enc_name}.tiktoken")
    cmd = [BIN, "encode", enc_name, vocab]
    if special:
        cmd.append("--special")
    res = subprocess.run(cmd, input=text.encode("utf-8"), capture_output=True, check=True)
    return json.loads(res.stdout.decode("utf-8"))


def run_pulse_file(enc_name, path):
    vocab = os.path.join(VOCAB_DIR, f"{enc_name}.tiktoken")
    cmd = [BIN, "encode", enc_name, vocab, path]
    res = subprocess.run(cmd, capture_output=True, check=True)
    return json.loads(res.stdout.decode("utf-8"))


def main():
    with open(os.path.join(CORPUS_DIR, "parity_vectors.json"), "r", encoding="utf-8") as f:
        vectors = json.load(f)

    failures = 0
    for enc_name in ("cl100k_base", "o200k_base", "r50k_base", "p50k_base"):
        cases = vectors[enc_name]
        enc_fail = 0
        for idx, case in enumerate(cases):
            text = case["text"]
            for mode, special in [("ordinary", False), ("with_special", True)]:
                expected = case[mode]
                got = run_pulse(enc_name, text, special=special)
                if got != expected:
                    enc_fail += 1
                    failures += 1
                    if enc_fail <= 5:
                        print(f"MISMATCH [{enc_name}/{mode}] case #{idx}: {text!r}")
                        print(f"  expected ({len(expected)}): {expected[:20]}")
                        print(f"  got      ({len(got)}): {got[:20]}")
        # Also verify exact token-for-token equality on full 1MB corpora!
        enc = tiktoken.get_encoding(enc_name)
        for cname in ("english_1mb.txt", "code_1mb.txt", "multilingual_1mb.txt", "real_python_1mb.txt"):
            cpath = os.path.join(CORPUS_DIR, cname)
            with open(cpath, "r", encoding="utf-8") as f:
                ctext = f.read()
            expected = enc.encode_ordinary(ctext)
            got = run_pulse_file(enc_name, cpath)
            if got != expected:
                enc_fail += 1
                failures += 1
                # Find first mismatch index
                for k, (a, b) in enumerate(zip(expected, got)):
                    if a != b:
                        print(f"CORPUS MISMATCH [{enc_name}/{cname}] at token #{k}: exp={a} ({enc.decode([a])!r}) vs got={b} ({enc.decode([b])!r})")
                        break
                else:
                    print(f"CORPUS LEN MISMATCH [{enc_name}/{cname}]: exp={len(expected)} vs got={len(got)}")
        status = "PASS 100%" if enc_fail == 0 else f"FAIL ({enc_fail})"
        print(f"[{enc_name:12s}] {len(cases)*2} edge cases + 4x 1MB corpora -> {status}")

    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

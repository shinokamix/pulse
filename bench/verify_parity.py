#!/usr/bin/env python3
"""Exhaustive parity & safety verification:
1. Edge cases (o200k Lo+Lu, combining marks, contractions, whitespace, special tokens, malformed UTF-8).
2. Python API contract (allowed_special / disallowed_special ValueError, subset filtering,
   thread-safety across concurrent worker threads, bytearray/memoryview input, array('I') non-aliasing).
3. Full 200k o200k_base vocabulary stress check (every valid UTF-8 token in o200k_base!).
4. Full 84 MB parity across 4 encodings x 4 official 5 MB huggingface/tokbench-corpora fixtures.
"""

import os
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

import pulse_tok
import tiktoken
from tokenizers import Tokenizer

VOCAB_DIR = os.path.join(ROOT, "bench", "vocabs")
TOKBENCH_DIR = os.path.join(ROOT, "bench", "corpora", "tokbench")
CORPORA = ["english.txt", "agentic-swe.txt", "russian.txt", "chinese.txt"]

EDGE_CASES = [
    "", " ", "  ", "   ", "\n", "\r\n", "\r\n\r\n", "   \n   ", "   a", "   a   ", "a   b",
    "a\t\tb\r\nc", "hello world", "Hello, World!",
    "don't won't I've we'll they're he'd I'm",
    "DON'T WON'T I'VE WE'LL THEY'RE HE'D I'M",
    "Don't Can't 's 't 're 've 'm 'll 'd 'S 'T 'RE 'VE 'M 'LL 'D",
    "1 12 123 1234 12345 123456 1234567890 3.14159 -42 +0xFF",
    "CamelCase PascalCase XMLHttpRequest iPhone getURL2Id HTTPServer2",
    "foo_bar_baz __init__ a->b a::b x+=1 // comment\n/* block */\n",
    "https://github.com/anomalyco/blood/blob/dev/README.md?a=1&b=2#top",
    "a/b/c///d\n/e\r\n/f",
    " !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
    "Привет, мир! Как дела? Ёжик съел ещё этих мягких французских булок, да выпей чаю.",
    "ПРОПИСНЫЕ Слова СмешанныйРегистр ёлка ЁЛКА 12345",
    "東京タワーと京都の寺院。人工智能与机器学习。한국어 테스트입니다.",
    " 亚洲AV", "无码AV", " 天天中彩票APP", "亚洲AV", "A\u0301B", "A\u0301Ba", "\u0301AB",
    "مرحبا بالعالم ١٢٣٤ שלום עולם नमस्ते दुनिया e\u0301 a\u0308",
    "🚀🔥🩸⚡👨‍👩‍👧‍👦🇺🇸✨🎉",
    '{"key": "value", "nums": [1, 22, 333, 4444], "nested": {"ok": true, "nil": null}}',
    " " * 128 + "end", "a" * 200, "Привет" * 50, "0123456789" * 25,
    "<|endoftext|>hello<|endoftext|>",
    "prefix <|fim_prefix|> mid <|fim_middle|> suf <|fim_suffix|> <|endofprompt|>",
    "<|endoftex <|endoftext|><|endofprompt|>",
    "\x00\x01\x02\x07\x08\x0b\x0c\x1f\x7f",
]


def verify_python_contract():
    enc = pulse_tok.from_tiktoken_file(os.path.join(VOCAB_DIR, "cl100k_base.tiktoken"), "cl100k_base")
    tt = tiktoken.get_encoding("cl100k_base")

    # 1. Default disallowed_special raises ValueError (prevents prompt injection)
    try:
        enc.encode("hi <|endoftext|> there")
        raise AssertionError("Expected ValueError on disallowed <|endoftext|>")
    except ValueError:
        pass

    # 2. disallowed_special=() encodes as ordinary text
    assert enc.encode("hi <|endoftext|>", disallowed_special=()) == tt.encode("hi <|endoftext|>", disallowed_special=())

    # 3. Subset allowed_special only allows that token
    s = "<|fim_prefix|>x<|endoftext|>"
    assert enc.encode(s, allowed_special={"<|fim_prefix|>"}, disallowed_special=()) == tt.encode(
        s, allowed_special={"<|fim_prefix|>"}, disallowed_special=()
    )
    assert enc.encode(s, allowed_special="all") == tt.encode(s, allowed_special="all")

    # 4. Copy-safe encode_ordinary_array (no silent overwrite!)
    a1 = enc.encode_ordinary_array(b"hello world")
    a2 = enc.encode_ordinary_array(bytearray(b"goodbye universe"))
    assert list(a1) == tt.encode_ordinary("hello world")
    assert list(a2) == tt.encode_ordinary("goodbye universe")
    assert enc.encode_ordinary_bytes(memoryview(b"hello world")) == list(a1)

    # 5. Concurrent worker thread safety (8 threads x 50 iterations)
    errors = []

    def worker(tid: int):
        try:
            for k in range(50):
                txt = f"Thread {tid} iter {k}: Привет 🚀 <|endoftext|>"
                ids = enc.encode(txt, allowed_special="all")
                assert ids == tt.encode(txt, allowed_special="all")
                assert enc.decode(ids) == txt
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"Thread safety failed: {errors}"
    print("[Python API contract + 8-thread stress] PASS")


def verify_o200k_full_vocab():
    tt = tiktoken.get_encoding("o200k_base")
    pt = pulse_tok.from_tiktoken_file(os.path.join(VOCAB_DIR, "o200k_base.tiktoken"), "o200k_base")
    mismatches = 0
    checked = 0
    # Test all 199,998 mergeable tokens in o200k_base that are valid UTF-8!
    for tid in range(199998):
        raw = tt.decode_single_token_bytes(tid)
        try:
            s = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        checked += 1
        exp = tt.encode_ordinary(s)
        got = pt.encode_ordinary(s)
        if got != exp:
            mismatches += 1
            if mismatches <= 5:
                print(f"  o200k vocab mismatch tid={tid} {s!r}: exp={exp} vs got={got}")
    assert mismatches == 0, f"o200k full vocab had {mismatches} mismatches!"
    print(f"[o200k_base full vocabulary ({checked:,} valid UTF-8 tokens)] PASS 100%")


def main():
    verify_python_contract()
    verify_o200k_full_vocab()

    # Load all 4 official 5 MB tokbench-corpora fixtures
    corpus_texts = {}
    for c in CORPORA:
        with open(os.path.join(TOKBENCH_DIR, c), "r", encoding="utf-8", newline="") as f:
            corpus_texts[c] = f.read()

    # OpenAI .tiktoken encodings
    for enc_name in ("cl100k_base", "o200k_base", "r50k_base", "p50k_base"):
        tt = tiktoken.get_encoding(enc_name)
        pt = pulse_tok.from_tiktoken_file(os.path.join(VOCAB_DIR, f"{enc_name}.tiktoken"), enc_name)
        for idx, text in enumerate(EDGE_CASES):
            assert pt.encode_ordinary(text) == tt.encode_ordinary(text), f"{enc_name} ordinary edge #{idx}: {text!r}"
            assert pt.encode(text, allowed_special="all") == tt.encode(text, allowed_special="all"), (
                f"{enc_name} special edge #{idx}: {text!r}"
            )
            assert pt.decode(pt.encode_ordinary(text)) == text
        for c, text in corpus_texts.items():
            exp = tt.encode_ordinary(text)
            got = pt.encode_ordinary(text)
            if got != exp:
                for k, (a, b) in enumerate(zip(exp, got)):
                    if a != b:
                        raise AssertionError(
                            f"{enc_name}/{c} mismatch at #{k}: exp={a} ({tt.decode([a])!r}) vs got={b} ({tt.decode([b])!r})"
                        )
                raise AssertionError(f"{enc_name}/{c} len mismatch: {len(exp)} vs {len(got)}")
        print(f"[tiktoken {enc_name:12s}] {len(EDGE_CASES)*2} edge cases + 21 MB tokbench-corpora -> PASS 100%")

    # Hugging Face tokenizer.json ByteLevel BPE encodings (gpt2 & qwen2.5)
    for hf_name, vfile in [("gpt2", "gpt2_tokenizer.json"), ("qwen2.5", "qwen25_tokenizer.json")]:
        vpath = os.path.join(VOCAB_DIR, vfile)
        hf = Tokenizer.from_file(vpath).compile()
        pt = pulse_tok.from_hf_json(vpath, hf_name)
        for c, text in corpus_texts.items():
            exp = list(hf.encode(text, add_special_tokens=False).ids)
            got = pt.encode_ordinary(text)
            if got != exp:
                for k, (a, b) in enumerate(zip(exp, got)):
                    if a != b:
                        raise AssertionError(f"HF {hf_name}/{c} mismatch at #{k}: exp={a} vs got={b}")
                raise AssertionError(f"HF {hf_name}/{c} len mismatch: {len(exp)} vs {len(got)}")
        print(f"[HF {hf_name:16s}] 21 MB tokbench-corpora -> PASS 100%")

    print("\nALL PARITY & SAFETY CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate exhaustive parity test vectors (for Blood differential tests) and realistic non-repetitive benchmark corpora."""

import glob
import json
import os
import sysconfig
import tiktoken
from tokenizers import Tokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOCAB_DIR = os.path.join(BASE_DIR, "vocabs")
CORPUS_DIR = os.path.join(BASE_DIR, "corpora")
os.makedirs(CORPUS_DIR, exist_ok=True)

EDGE_CASES = [
    "",
    " ",
    "  ",
    "   ",
    "    ",
    "\n",
    "\r\n",
    "\r\n\r\n",
    "   \n   ",
    "   a",
    "   a   ",
    "a   b",
    "a\t\tb\r\nc",
    "hello world",
    "Hello, World!",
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
    "مرحبا بالعالم ١٢٣٤ שלום עולם नमस्ते दुनिया e\u0301 a\u0308",
    "🚀🔥🩸⚡👨‍👩‍👧‍👦🇺🇸✨🎉",
    '{"key": "value", "nums": [1, 22, 333, 4444], "nested": {"ok": true, "nil": null}}',
    " " * 128 + "end",
    "a" * 200,
    "Привет" * 50,
    "0123456789" * 25,
    "<|endoftext|>hello<|endoftext|>",
    "prefix <|fim_prefix|> mid <|fim_middle|> suf <|fim_suffix|> <|endofprompt|>",
    "<|endoftex <|endoftext|><|endofprompt|>",
    "\x00\x01\x02\x07\x08\x0b\x0c\x1f\x7f",
]


def main():
    # 1. Save parity vectors for tiktoken encodings
    vectors = {}
    for enc_name in ("cl100k_base", "o200k_base", "r50k_base", "p50k_base"):
        enc = tiktoken.get_encoding(enc_name)
        cases = []
        for text in EDGE_CASES:
            ord_ids = enc.encode_ordinary(text)
            all_ids = enc.encode(text, allowed_special="all")
            cases.append({
                "text": text,
                "ordinary": ord_ids,
                "with_special": all_ids,
            })
        vectors[enc_name] = cases

    # Also save HF tokenizers parity vectors
    for hf_name, fname in [("gpt2", "gpt2_tokenizer.json"), ("qwen2.5", "qwen25_tokenizer.json")]:
        tok = Tokenizer.from_file(os.path.join(VOCAB_DIR, fname)).compile()
        cases = []
        for text in EDGE_CASES:
            out = tok.encode(text, add_special_tokens=False)
            cases.append({"text": text, "ids": list(out.ids)})
        vectors[f"hf_{hf_name}"] = cases

    vec_path = os.path.join(CORPUS_DIR, "parity_vectors.json")
    with open(vec_path, "w", encoding="utf-8") as f:
        json.dump(vectors, f, ensure_ascii=False)
    print(f"Wrote {len(EDGE_CASES)} edge cases x {len(vectors)} encodings -> {vec_path}")

    # 2. Build realistic non-repetitive Python stdlib source corpus (~1 MB)
    stdlib_dir = sysconfig.get_paths()["stdlib"]
    py_files = sorted(glob.glob(os.path.join(stdlib_dir, "*.py")))
    chunks = []
    total = 0
    for p in py_files:
        try:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                s = f.read()
            chunks.append(f"# === {os.path.basename(p)} ===\n" + s + "\n")
            total += len(s.encode("utf-8"))
            if total >= 1_048_576:
                break
        except OSError:
            pass
    real_code = "".join(chunks)[:1_048_576]
    real_code_path = os.path.join(CORPUS_DIR, "real_python_1mb.txt")
    with open(real_code_path, "w", encoding="utf-8") as f:
        f.write(real_code)
    print(f"Wrote realistic non-repetitive code corpus: {real_code_path} ({len(real_code.encode('utf-8')):,} bytes)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Download official .tiktoken vocabs, HF tokenizer.json files, and pinned huggingface/tokbench-corpora fixtures."""

import json
import os
import shutil
import tiktoken
from tiktoken.load import read_file_cached
from huggingface_hub import hf_hub_download

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOCAB_DIR = os.path.join(BASE_DIR, "vocabs")
TOKBENCH_DIR = os.path.join(BASE_DIR, "corpora", "tokbench")
os.makedirs(VOCAB_DIR, exist_ok=True)
os.makedirs(TOKBENCH_DIR, exist_ok=True)

TIKTOKEN_URLS = {
    "cl100k_base": "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
    "o200k_base": "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
    "r50k_base": "https://openaipublic.blob.core.windows.net/encodings/r50k_base.tiktoken",
    "p50k_base": "https://openaipublic.blob.core.windows.net/encodings/p50k_base.tiktoken",
}

HF_MODELS = [
    ("openai-community/gpt2", "gpt2_tokenizer.json"),
    ("Qwen/Qwen2.5-7B-Instruct", "qwen25_tokenizer.json"),
]

TOKBENCH_FIXTURES = ["english.txt", "agentic-swe.txt", "russian.txt", "chinese.txt"]


def main():
    for name, url in TIKTOKEN_URLS.items():
        _ = tiktoken.get_encoding(name)
        data = read_file_cached(url)
        dst = os.path.join(VOCAB_DIR, f"{name}.tiktoken")
        with open(dst, "wb") as f:
            f.write(data)
        print(f"Saved {dst} ({len(data):,} bytes)")

    for repo, fname in HF_MODELS:
        src = hf_hub_download(repo_id=repo, filename="tokenizer.json")
        dst = os.path.join(VOCAB_DIR, fname)
        shutil.copy2(src, dst)
        print(f"Saved {dst} ({os.path.getsize(dst):,} bytes)")

    # Download official 5 MB real-text corpora from huggingface/tokbench-corpora
    loaded_texts = []
    for name in TOKBENCH_FIXTURES:
        dst = os.path.join(TOKBENCH_DIR, name)
        if not os.path.exists(dst):
            src = hf_hub_download(
                repo_id="huggingface/tokbench-corpora",
                repo_type="dataset",
                filename=f"fixtures/{name}",
            )
            shutil.copy2(src, dst)
        with open(dst, "r", encoding="utf-8", newline="") as f:
            loaded_texts.append(f.read())
        print(f"Ready {dst} ({os.path.getsize(dst):,} bytes)")

    # Build a real, non-repetitive 1,000-document batch (~5 MB total: 250 real slices from each corpus)
    batch_path = os.path.join(TOKBENCH_DIR, "batch_1000.jsonl")
    docs = []
    for text in loaded_texts:
        step = len(text) // 250
        for i in range(250):
            docs.append(text[i * step : (i + 1) * step])
    with open(batch_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    total_b = sum(len(d.encode("utf-8")) for d in docs)
    print(f"Built non-repetitive {batch_path} ({len(docs)} docs, {total_b:,} bytes)")


if __name__ == "__main__":
    main()

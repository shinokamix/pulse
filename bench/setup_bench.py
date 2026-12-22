#!/usr/bin/env python3
"""Download official .tiktoken and Hugging Face tokenizer.json vocabularies for benchmarking."""

import os
import shutil
import tiktoken
from tiktoken.load import read_file_cached
from huggingface_hub import hf_hub_download

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOCAB_DIR = os.path.join(BASE_DIR, "vocabs")
os.makedirs(VOCAB_DIR, exist_ok=True)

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


if __name__ == "__main__":
    main()

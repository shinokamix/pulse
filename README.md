# pulse

Fast, zero-`unsafe` Byte-Level BPE tokenizer written in [Blood](https://github.com/anomalyco/blood).

Drop-in compatible with OpenAI `tiktoken` (`cl100k_base`, `o200k_base`, `r50k_base`, `p50k_base`) and Hugging Face ByteLevel BPE `tokenizer.json` (`gpt2`, `qwen2.5`, Llama 3 / DeepSeek).

```python
import pulse_tok as tiktoken

enc = tiktoken.encoding_for_model("gpt-4o")
assert enc.decode(enc.encode("hello world")) == "hello world"
```

## Installation

### Python (no Blood compiler required)

Install the prebuilt platform wheel (includes `libpulse.so` / `libpulse.dylib`):

```bash
# Linux x86-64
pip install https://github.com/shinokamix/pulse/releases/latest/download/pulse_tok-0.1.0-py3-none-manylinux_2_34_x86_64.whl

# macOS Apple Silicon
pip install https://github.com/shinokamix/pulse/releases/latest/download/pulse_tok-0.1.0-py3-none-macosx_15_0_arm64.whl
```

### CLI

```bash
curl -fsSL https://raw.githubusercontent.com/shinokamix/pulse/main/install.sh | sh
```

### Blood package

```bash
blood pkg add github:shinokamix/pulse@v0.1.0
```

### Build from source

Requires [Blood](https://github.com/anomalyco/blood) `v0.0.19+`:

```bash
blood build pulse.main --opt 3 --lto full -o pulse
blood build pulse --emit cdylib --opt 3 --lto full --emit-header pulse.h -o libpulse.so
blood build pulse --target wasm32-unknown-unknown --emit cdylib --opt z -o pulse.wasm
```

## Usage

### Python

```python
import pulse_tok

# OpenAI encodings (.tiktoken, auto-cached)
enc = pulse_tok.get_encoding("o200k_base")
ids = enc.encode_ordinary("Hello, world!")
text = enc.decode(ids)

# Zero-copy memoryview (avoids Python list boxing)
view = enc.encode_ordinary_array(b"Hello, world!")
count = enc.count_ordinary("Hello, world!")

# Hugging Face ByteLevel BPE tokenizer.json
qwen = pulse_tok.from_hf_json("tokenizer.json", "qwen2.5")
ids = qwen.encode_ordinary("Привет, мир!")
```

### CLI

```bash
# Count tokens from stdin or file
echo "Hello, world!" | pulse count o200k_base o200k_base.tiktoken
pulse count cl100k_base cl100k_base.tiktoken document.txt

# Encode (with optional --special) and decode
echo "Hello, world!" | pulse encode o200k_base o200k_base.tiktoken
pulse decode o200k_base o200k_base.tiktoken "[13225,11,2375,0]"

# Works directly with Hugging Face tokenizer.json too
echo "Hello, world!" | pulse encode qwen2.5 qwen25_tokenizer.json

# Built-in benchmark (1-thread & multi-thread batch)
pulse bench cl100k_base cl100k_base.tiktoken corpus.txt 9
pulse bench-batch cl100k_base cl100k_base.tiktoken docs.jsonl 9
```

## Performance

Measured on AMD Ryzen 7 7735HS (16 threads, Linux x86-64) against `tiktoken 0.14.0` and Hugging Face `tokenizers 1.0.0` (`CompiledTokenizer`), with 100% token-for-token parity and 0 heap allocations on the hot path.

### vs `tiktoken 0.14.0`

| Encoding / Workload | `tiktoken` | `pulse` (Py zero-copy) | `pulse` (Native) | Speedup |
|---|---:|---:|---:|---:|
| **`cl100k_base` load** | 108.4 ms | **9.5 ms** | **~8.5 ms** | **11.4×** |
| `cl100k_base` English (1 MB, 1T) | 20.8 MB/s | 436.6 MB/s | **442.5 MB/s** | **21.2×** |
| `cl100k_base` Code (1 MB, 1T) | 12.1 MB/s | 290.3 MB/s | **302.5 MB/s** | **24.9×** |
| `cl100k_base` Multilingual RU/CJK/Emoji (1T) | 15.0 MB/s | 159.4 MB/s | **160.9 MB/s** | **10.8×** |
| `cl100k_base` Python stdlib (non-repetitive, 1T) | 14.1 MB/s | 137.5 MB/s | **141.8 MB/s** | **10.0×** |
| **`cl100k_base` Batch (1,000 docs, 16T)** | 43.6 MB/s | — | **1,625.7 MB/s** | **37.2×** |
| **`o200k_base` load** | 194.4 ms | **17.0 ms** | **~18 ms** | **11.4×** |
| `o200k_base` English / Code (1T) | 33.6 / 19.9 MB/s | 387.9 / 240.4 MB/s | **393.0 / 244.6 MB/s** | **11.7× / 12.3×** |
| **`o200k_base` Batch (1,000 docs, 16T)** | 50.1 MB/s | — | **1,359.5 MB/s** | **27.1×** |

### vs Hugging Face `tokenizers 1.0.0`

| Encoding / Workload | `HF tokenizers v1.0` | `pulse` (Py zero-copy) | `pulse` (Native) | vs HF v1.0 |
|---|---:|---:|---:|---:|
| **`qwen2.5` load (7 MB `tokenizer.json`)** | 338.2 ms | **15.2 ms** | **~21 ms** | **22.3× faster** |
| `qwen2.5` English (1 MB, 1T) | 420.4 MB/s | 414.3 MB/s | **427.5 MB/s** | **1.02×** |
| `qwen2.5` Code / Multilingual (1T) | 353.2 / 187.4 MB/s | 280.0 / 149.3 MB/s | 287.6 / 148.7 MB/s | 0.81× / 0.79× |
| **`qwen2.5` Batch (1,000 docs, 16T)** | 1,497.0 MB/s | — | **1,689.7 MB/s** | **1.13×** |
| **`gpt2` load (`tokenizer.json`)** | 96.0 ms | **4.5 ms** | **~6 ms** | **21.3× faster** |
| `gpt2` English (1 MB, 1T) | 551.2 MB/s | 455.1 MB/s | 473.1 MB/s | 0.86× |

### WebAssembly (`pulse.wasm`)

- **Size:** `103 KB` raw / **`35 KB` gzipped** (includes full Unicode 16 tables + all 4 pre-tokenizers + `.tiktoken` and `tokenizer.json` loaders)
- **Throughput (Node.js V8, 1T):** `329 MB/s` median (`337 MB/s` best) on `cl100k_base` English, `23 ms` vocab load

## Bindings & Targets

| Target | Artifact | Status |
|---|---|---|
| Blood / CLI | `pulse` | ✅ |
| Python | `pulse_tok` (`libpulse.so` / `.dylib`) | ✅ |
| C / C++ / FFI | `libpulse.so` + `pulse.h` | ✅ |
| WebAssembly | `pulse.wasm` (35 KB gzipped) | ✅ |

## License

MIT

# pulse

Fast, zero-`unsafe` Byte-Level BPE tokenizer written in [Blood](https://github.com/anomalyco/blood).

Compatible with OpenAI `tiktoken` (`cl100k_base`, `o200k_base`, `r50k_base`, `p50k_base`, `p50k_edit`) and Hugging Face monotonic ByteLevel BPE `tokenizer.json` (`gpt2`, `qwen2.5` — pre-normalized UTF-8).

```python
import pulse_tok as tiktoken

enc = tiktoken.encoding_for_model("gpt-4o")
assert enc.decode(enc.encode("hello world")) == "hello world"
```

## Installation

### Python (no Blood compiler required)

Download the prebuilt platform wheel (includes `libpulse.so` / `libpulse.dylib`) from [Releases](https://github.com/shinokamix/pulse/releases):

```bash
# Example for v0.1.0 (Linux x86-64 / macOS Apple Silicon)
pip install https://github.com/shinokamix/pulse/releases/download/v0.1.0/pulse_tok-0.1.0-py3-none-manylinux_2_34_x86_64.whl
pip install https://github.com/shinokamix/pulse/releases/download/v0.1.0/pulse_tok-0.1.0-py3-none-macosx_15_0_arm64.whl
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

Requires [Blood](https://github.com/anomalyco/blood) `v0.0.19+` and Clang 16+ (`lld` / `wasm-ld` for WebAssembly):

```bash
blood build pulse.main --opt 3 --lto full -o pulse
blood build pulse --emit cdylib --opt 3 --lto full --emit-header pulse.h -o libpulse.so
blood build pulse --target wasm32-unknown-unknown --emit cdylib --opt z -o pulse.wasm
```

## Usage

### Python

```python
import pulse_tok

# OpenAI encodings (.tiktoken, SHA-256 verified & cached)
enc = pulse_tok.get_encoding("o200k_base")
ids = enc.encode("Hello, world!")                 # raises ValueError on disallowed special tokens
ids = enc.encode("a<|endoftext|>b", allowed_special="all")
text = enc.decode(ids)

# Copy-safe array('I') without Python int-list boxing
arr = enc.encode_ordinary_array(b"Hello, world!")
count = enc.count_ordinary("Hello, world!")

# Hugging Face ByteLevel BPE tokenizer.json (gpt2, qwen2.5)
qwen = pulse_tok.from_hf_json("qwen25_tokenizer.json", "qwen2.5")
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

# Built-in benchmark (cold/warm 1T & multi-thread batch)
pulse bench cl100k_base cl100k_base.tiktoken english.txt 5 --cold
pulse bench-batch cl100k_base cl100k_base.tiktoken batch_1000.jsonl 5
```

## Performance

![pulse benchmarks](bench/benchmarks.svg)

Measured on **AMD Ryzen 7 7735HS** (16 threads, Linux x86-64) against **`tiktoken 0.14.0`** and **Hugging Face `tokenizers 1.0.0`** (`CompiledTokenizer`) on the official non-repetitive 5 MB fixtures from [`huggingface/tokbench-corpora`](https://huggingface.co/datasets/huggingface/tokbench-corpora) plus a 1,000-document 20 MB real-text batch. All numbers are **median MB/s** with an **FNV-1a token-ID parity gate** (`EXACT` across all 16 corpus runs and all 198,436 valid UTF-8 tokens of `o200k_base`) and **0 hot-path heap allocations**.

| Workload | Baseline | `pulse` | Delta |
|---|---|---:|---:|
| `cl100k_base` 1T English / Code (5 MB) | `tiktoken` (17.8 / 12.3 MB/s) | **122.0 / 120.9 MB/s** | **6.9× / 9.9×** |
| `o200k_base` 1T English / Code (5 MB) | `tiktoken` (25.9 / 18.7 MB/s) | **101.3 / 117.2 MB/s** | **3.9× / 6.3×** |
| `cl100k_base` / `o200k_base` 16T batch (20 MB) | `tiktoken` (65.9 / 87.1 MB/s) | **989.7 / 962.6 MB/s** | **15.0× / 11.1×** |
| `gpt2` / `qwen2.5` 16T batch (20 MB) | `HF v1.0` (811.2 / 559.0 MB/s) | **1,166.5 / 898.2 MB/s** | **1.44× / 1.61×** |
| `gpt2` / `qwen2.5` 1T English (5 MB) | `HF v1.0` (299.7 / 227.6 MB/s) | **131.6 / 126.7 MB/s** | 0.44× / 0.56× |
| Vocab cold-start load (`cl100k` / `qwen2.5`) | 95.4 ms / 319.2 ms | **8.7 ms / 21.6 ms** | **11.0× / 14.8×** |
| WebAssembly (`pulse.wasm`, Node.js V8, 5 MB) | `tiktoken` native (17.8 MB/s) | **74.9 cold / 90.3 warm MB/s** | **36 KB gzip** |

<details>
<summary><b>Full per-corpus breakdown (cold vs warm cache, Python <code>list</code> &amp; <code>array('I')</code>, all scripts)</b></summary>

#### vs OpenAI `tiktoken 0.14.0`

| Encoding / Corpus (5 MB) | `tiktoken` | `pulse` Py `list` | `pulse` Py `array('I')` | `pulse` Native (Cold) | `pulse` Native (Warm) | Py / Native vs `tiktoken` |
|---|---:|---:|---:|---:|---:|---:|
| **`cl100k_base` load** | 95.4 ms | **8.7 ms** | — | **~8 ms** | — | **11.0×** |
| `cl100k_base` `english.txt` | 17.8 MB/s | 62.9 MB/s | 110.6 MB/s | 119.7 MB/s | **122.0 MB/s** | **3.5× / 6.9×** |
| `cl100k_base` `agentic-swe.txt` | 12.3 MB/s | 61.9 MB/s | 112.6 MB/s | 117.0 MB/s | **120.9 MB/s** | **5.1× / 9.9×** |
| `cl100k_base` `russian.txt` | 15.1 MB/s | 27.1 MB/s | 34.0 MB/s | 33.4 MB/s | **33.6 MB/s** | **1.8× / 2.2×** |
| `cl100k_base` `chinese.txt` | 14.4 MB/s | 16.5 MB/s | 19.6 MB/s | 19.9 MB/s | **20.6 MB/s** | **1.2× / 1.4×** |
| **`cl100k_base` 16T batch (20 MB)** | 65.9 MB/s | — | — | **989.7 MB/s** | — | **15.0×** |
| **`o200k_base` load** | 169.9 ms | **16.7 ms** | — | **~17 ms** | — | **10.2×** |
| `o200k_base` `english.txt` | 25.9 MB/s | 58.1 MB/s | 97.8 MB/s | 97.8 MB/s | **101.3 MB/s** | **2.2× / 3.9×** |
| `o200k_base` `agentic-swe.txt` | 18.7 MB/s | 59.8 MB/s | 98.3 MB/s | 116.3 MB/s | **117.2 MB/s** | **3.2× / 6.3×** |
| `o200k_base` `russian.txt` | 21.8 MB/s | 24.1 MB/s | 31.1 MB/s | 29.8 MB/s | **29.0 MB/s** | **1.1× / 1.3×** |
| `o200k_base` `chinese.txt` | 13.4 MB/s | 13.4 MB/s | 14.4 MB/s | **14.9 MB/s** | 13.6 MB/s | **1.0× / 1.0×** |
| **`o200k_base` 16T batch (20 MB)** | 87.1 MB/s | — | — | **962.6 MB/s** | — | **11.1×** |

#### vs Hugging Face `tokenizers 1.0.0` (`CompiledTokenizer`)

| Encoding / Corpus (5 MB) | `HF v1.0` | `pulse` Py `list` | `pulse` Py `array('I')` | `pulse` Native (Cold) | `pulse` Native (Warm) | Native vs `HF v1.0` |
|---|---:|---:|---:|---:|---:|---:|
| **`gpt2` load** | 80.6 ms | 22.0 ms | — | **~6 ms** | — | **3.7× – 13×** |
| `gpt2` `english.txt` | 299.7 MB/s | 59.0 MB/s | 115.6 MB/s | 118.0 MB/s | 131.6 MB/s | 0.44× |
| `gpt2` `agentic-swe.txt` | 232.9 MB/s | 66.5 MB/s | 161.6 MB/s | 168.2 MB/s | 174.4 MB/s | 0.75× |
| `gpt2` `russian.txt` | 93.9 MB/s | 24.4 MB/s | 40.8 MB/s | 40.5 MB/s | 41.6 MB/s | 0.44× |
| `gpt2` `chinese.txt` | 61.4 MB/s | 25.9 MB/s | 38.1 MB/s | 38.1 MB/s | 38.0 MB/s | 0.62× |
| **`gpt2` 16T batch (20 MB)** | 811.2 MB/s | — | — | **1,166.5 MB/s** | — | **1.44×** |
| **`qwen2.5` load (7 MB JSON)** | 319.2 ms | 70.3 ms | — | **~21 ms** | — | **4.5× – 15×** |
| `qwen2.5` `english.txt` | 227.6 MB/s | 66.8 MB/s | 115.4 MB/s | 123.2 MB/s | 126.7 MB/s | 0.56× |
| `qwen2.5` `agentic-swe.txt` | 218.9 MB/s | 63.4 MB/s | 116.9 MB/s | 119.7 MB/s | 127.9 MB/s | 0.58× |
| `qwen2.5` `russian.txt` | 40.9 MB/s | 27.7 MB/s | 31.9 MB/s | 31.1 MB/s | 31.9 MB/s | 0.78× |
| `qwen2.5` `chinese.txt` | 33.3 MB/s | 13.5 MB/s | 14.9 MB/s | 14.9 MB/s | 15.2 MB/s | 0.46× |
| **`qwen2.5` 16T batch (20 MB)** | 559.0 MB/s | — | — | **898.2 MB/s** | — | **1.61×** |

</details>

### Reproducing

```bash
python3 bench/setup_bench.py      # downloads official vocabs & huggingface/tokbench-corpora
python3 bench/verify_parity.py    # 198k o200k vocab + 126 MB multi-encoding parity + 8-thread stress
python3 bench/compare_all.py      # median-vs-median FNV-1a parity-gated benchmark
node bench/test_wasm.mjs          # V8 WebAssembly cold/warm benchmark
```

## Bindings & Targets

| Target | Artifact | Status |
|---|---|---|
| Blood / CLI | `pulse` | ✅ |
| Python | `pulse_tok` (`libpulse.so` / `.dylib`) | ✅ |
| C / C++ / FFI | `libpulse.so` + `pulse.h` | ✅ |
| WebAssembly | `pulse.wasm` (36 KB gzipped) | ✅ |

## License

MIT

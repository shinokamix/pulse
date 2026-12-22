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

Measured back-to-back on **AMD Ryzen 7 7735HS** (8 cores / 16 threads, Linux x86-64): **Native Blood** (`pulse`, `--opt 3 --lto full`, zero `unsafe`) vs **Native Rust** (`tiktoken-rs 0.12.1` & Hugging Face `tokenizers 1.0.0`, `--release`, `lto = "fat"`, zero Python overhead) on the official non-repetitive 5 MB fixtures from [`huggingface/tokbench-corpora`](https://huggingface.co/datasets/huggingface/tokbench-corpora) plus a 1,000-document 20 MB multilingual batch. All numbers are **median MB/s** with an **FNV-1a token-ID parity gate** (`EXACT` across all 16 single-thread runs, all 4 batch runs, and all 198,436 valid UTF-8 tokens of `o200k_base`) and **0 hot-path heap allocations**.

| Workload (Native Blood vs Native Rust) | Rust Baseline | `pulse` (Blood) | Delta |
|---|---|---:|---:|
| `cl100k_base` 1T English / Code (5 MB) | `tiktoken-rs` (22.1 / 15.0 MB/s) | **113.4 / 112.9 MB/s** | **5.1× / 7.5×** |
| `o200k_base` 1T English / Code (5 MB) | `tiktoken-rs` (31.8 / 23.1 MB/s) | **99.1 / 105.5 MB/s** | **3.1× / 4.6×** |
| `cl100k_base` / `o200k_base` 16T batch (20 MB) | `tiktoken-rs` (87.3 / 111.9 MB/s) | **320.5 / 287.2 MB/s** | **3.7× / 2.6×** |
| `gpt2` / `qwen2.5` 1T English (5 MB) | `HF v1.0` (294.5 / 232.3 MB/s) | **123.6 / 106.3 MB/s** | 0.42× / 0.46× |
| `gpt2` / `qwen2.5` 16T batch (20 MB) | `HF v1.0` (965.7 / 626.1 MB/s) | **504.1 / 272.9 MB/s** | 0.52× / 0.44× |
| Vocab load (`cl100k` / `o200k` / `gpt2` / `qwen2.5`) | 42.4 / 95.0 / 87.1 / 341.3 ms | **8.4 / 18.3 / 6.1 / 22.0 ms** | **5.0× – 15.5×** |
| WebAssembly (`pulse.wasm`, Node.js V8, 5 MB) | `tiktoken-rs` native (22.1 MB/s) | **74.9 cold / 90.3 warm MB/s** | **36 KB gzip** |

<details>
<summary><b>Full breakdown: Native Blood vs Native Rust + Python bindings vs <code>tiktoken 0.14.0</code></b></summary>

#### Native Blood vs Native Rust (`tiktoken-rs 0.12.1`, `--release` fat LTO)

| Encoding / Corpus (5 MB) | `tiktoken-rs` (Rust) | `pulse` (Blood) | Delta | Parity |
|---|---:|---:|---:|:---:|
| **`cl100k_base` load** | 42.4 ms (embedded) | **8.4 ms (disk)** | **5.0×** | — |
| `cl100k_base` `english.txt` | 22.1 MB/s | **113.4 MB/s** | **5.1×** | `EXACT` |
| `cl100k_base` `agentic-swe.txt` | 15.0 MB/s | **112.9 MB/s** | **7.5×** | `EXACT` |
| `cl100k_base` `russian.txt` | 17.3 MB/s | **34.1 MB/s** | **2.0×** | `EXACT` |
| `cl100k_base` `chinese.txt` | 17.1 MB/s | **21.2 MB/s** | **1.2×** | `EXACT` |
| **`cl100k_base` 16T batch (20 MB, 1,000 docs)** | 87.3 MB/s | **320.5 MB/s** | **3.7×** | `EXACT` |
| **`o200k_base` load** | 95.0 ms (embedded) | **18.3 ms (disk)** | **5.2×** | — |
| `o200k_base` `english.txt` | 31.8 MB/s | **99.1 MB/s** | **3.1×** | `EXACT` |
| `o200k_base` `agentic-swe.txt` | 23.1 MB/s | **105.5 MB/s** | **4.6×** | `EXACT` |
| `o200k_base` `russian.txt` | 23.3 MB/s | **31.6 MB/s** | **1.4×** | `EXACT` |
| `o200k_base` `chinese.txt` | 16.1 MB/s | **16.6 MB/s** | **1.0×** | `EXACT` |
| **`o200k_base` 16T batch (20 MB, 1,000 docs)** | 111.9 MB/s | **287.2 MB/s** | **2.6×** | `EXACT` |

#### Native Blood vs Native Rust (`tokenizers 1.0.0`, `--release` fat LTO, `encode_into`)

| Encoding / Corpus (5 MB) | `HF v1.0` (Rust) | `pulse` (Blood) | Delta | Parity |
|---|---:|---:|---:|:---:|
| **`gpt2` load** | 87.1 ms | **6.1 ms** | **14.3×** | — |
| `gpt2` `english.txt` | 294.5 MB/s | 123.6 MB/s | 0.42× | `EXACT` |
| `gpt2` `agentic-swe.txt` | 244.1 MB/s | 165.2 MB/s | 0.68× | `EXACT` |
| `gpt2` `russian.txt` | 92.7 MB/s | 41.0 MB/s | 0.44× | `EXACT` |
| `gpt2` `chinese.txt` | 56.8 MB/s | 38.5 MB/s | 0.68× | `EXACT` |
| **`gpt2` 16T batch (20 MB, 1,000 docs)** | 965.7 MB/s | 504.1 MB/s | 0.52× | `EXACT` |
| **`qwen2.5` load (7 MB JSON)** | 341.3 ms | **22.0 ms** | **15.5×** | — |
| `qwen2.5` `english.txt` | 232.3 MB/s | 106.3 MB/s | 0.46× | `EXACT` |
| `qwen2.5` `agentic-swe.txt` | 230.1 MB/s | 111.8 MB/s | 0.49× | `EXACT` |
| `qwen2.5` `russian.txt` | 39.3 MB/s | 30.9 MB/s | 0.79× | `EXACT` |
| `qwen2.5` `chinese.txt` | 31.3 MB/s | 15.2 MB/s | 0.49× | `EXACT` |
| **`qwen2.5` 16T batch (20 MB, 1,000 docs)** | 626.1 MB/s | 272.9 MB/s | 0.44× | `EXACT` |

#### Python vs Python (`pulse_tok` vs `tiktoken 0.14.0`, 5 MB 1T)

| Encoding / Corpus | `tiktoken` (`list`) | `pulse_tok` (`list`) | `pulse_tok` (`array('I')`) | `list` / `array` vs `tiktoken` |
|---|---:|---:|---:|---:|
| `cl100k_base` `english.txt` | 17.8 MB/s | **62.9 MB/s** | **110.6 MB/s** | **3.5× / 6.2×** |
| `cl100k_base` `agentic-swe.txt` | 12.3 MB/s | **61.9 MB/s** | **112.6 MB/s** | **5.1× / 9.2×** |
| `o200k_base` `english.txt` | 25.9 MB/s | **58.1 MB/s** | **97.8 MB/s** | **2.2× / 3.8×** |
| `o200k_base` `agentic-swe.txt` | 18.7 MB/s | **59.8 MB/s** | **98.3 MB/s** | **3.2× / 5.3×** |

</details>

### Reproducing

```bash
python3 bench/setup_bench.py                           # downloads official vocabs & huggingface/tokbench-corpora
python3 bench/verify_parity.py                         # 198k o200k vocab + 126 MB parity + 8-thread stress
(cd bench/rust_bench && cargo run --release)           # Native Rust baseline (tiktoken-rs 0.12.1 + tokenizers 1.0.0)
python3 bench/compare_all.py                           # Python + Native Blood median benchmark
node bench/test_wasm.mjs                               # V8 WebAssembly cold/warm benchmark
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

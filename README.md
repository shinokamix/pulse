# pulse

Fast, zero-`unsafe` Byte-Level [BPE](https://en.wikipedia.org/wiki/Byte_pair_encoding) tokenizer written in [Blood](https://github.com/anomalyco/blood).

Compatible with OpenAI `tiktoken` (`cl100k_base`, `o200k_base`, `r50k_base`, `p50k_base`, `p50k_edit`) and Hugging Face Byte-Level BPE `tokenizer.json` (`gpt2`, `qwen2.5`).

```python
import pulse_tok as tiktoken

enc = tiktoken.encoding_for_model("gpt-4o")
assert enc.decode(enc.encode("hello world")) == "hello world"
```

## Performance

On `cl100k_base`, pulse reached 9.6× the throughput of `tiktoken-rs` on code and 6.8× on a 16-thread multilingual batch.

![pulse benchmarks](bench/benchmarks.svg)

Median of five runs on a Ryzen 7 7735HS (Linux x86-64) using four 5 MiB [tokbench corpora](https://huggingface.co/datasets/huggingface/tokbench-corpora) and a 20 MiB batch of 1,000 documents. Token counts and FNV-1a checksums matched across all 20 native workloads.

WebAssembly (38 KiB gzipped) reached 136.6 MiB/s on English text with a warm cache in Node.js 26 (`cl100k_base`).

<details>
<summary>Full results and Python benchmarks</summary>

The native benchmarks use Blood with `--opt 3 --lto full` and Rust with `--release` and fat LTO. Hugging Face uses `encode_into` for single texts and the faster of its batch API and Rayon for batches. Pulse reads vocabularies from disk. `tiktoken-rs` embeds them.

### Native Pulse vs `tiktoken-rs 0.12.1`

| Encoding | Workload | tiktoken-rs | pulse | Speedup |
|---|---|---:|---:|---:|
| `cl100k_base` | Load | 43.0 ms | 9.1 ms | 4.7× |
| `cl100k_base` | `english.txt` | 21.8 MiB/s | 186.2 MiB/s | 8.5× |
| `cl100k_base` | `agentic-swe.txt` | 15.2 MiB/s | 145.7 MiB/s | 9.6× |
| `cl100k_base` | `russian.txt` | 17.8 MiB/s | 39.8 MiB/s | 2.2× |
| `cl100k_base` | `chinese.txt` | 17.4 MiB/s | 35.0 MiB/s | 2.0× |
| `cl100k_base` | 16T batch | 83.3 MiB/s | 564.1 MiB/s | 6.8× |
| `o200k_base` | Load | 97.6 ms | 20.7 ms | 4.7× |
| `o200k_base` | `english.txt` | 33.2 MiB/s | 174.3 MiB/s | 5.3× |
| `o200k_base` | `agentic-swe.txt` | 23.5 MiB/s | 137.5 MiB/s | 5.8× |
| `o200k_base` | `russian.txt` | 23.6 MiB/s | 42.1 MiB/s | 1.8× |
| `o200k_base` | `chinese.txt` | 14.1 MiB/s | 21.0 MiB/s | 1.5× |
| `o200k_base` | 16T batch | 109.1 MiB/s | 463.9 MiB/s | 4.3× |

### Native Pulse vs Hugging Face `tokenizers 1.0.0`

| Encoding | Workload | HF v1.0 | pulse | Speedup |
|---|---|---:|---:|---:|
| `gpt2` | Load | 102.8 ms | 6.7 ms | 15.3× |
| `gpt2` | `english.txt` | 273.1 MiB/s | 217.3 MiB/s | 0.80× |
| `gpt2` | `agentic-swe.txt` | 228.8 MiB/s | 211.3 MiB/s | 0.92× |
| `gpt2` | `russian.txt` | 89.2 MiB/s | 57.0 MiB/s | 0.64× |
| `gpt2` | `chinese.txt` | 54.5 MiB/s | 57.9 MiB/s | 1.06× |
| `gpt2` | 16T batch | 862.1 MiB/s | 802.3 MiB/s | 0.93× |
| `qwen2.5` | Load | 385.5 ms | 24.5 ms | 15.7× |
| `qwen2.5` | `english.txt` | 221.6 MiB/s | 179.5 MiB/s | 0.81× |
| `qwen2.5` | `agentic-swe.txt` | 212.9 MiB/s | 142.1 MiB/s | 0.67× |
| `qwen2.5` | `russian.txt` | 36.1 MiB/s | 35.8 MiB/s | 0.99× |
| `qwen2.5` | `chinese.txt` | 26.6 MiB/s | 20.6 MiB/s | 0.78× |
| `qwen2.5` | 16T batch | 594.1 MiB/s | 460.1 MiB/s | 0.77× |

### Python bindings vs `tiktoken 0.14.0`

| Encoding | Corpus | tiktoken list | pulse list | pulse array |
|---|---|---:|---:|---:|
| `cl100k_base` | `english.txt` | 16.0 MiB/s | 64.4 MiB/s | 99.9 MiB/s |
| `cl100k_base` | `agentic-swe.txt` | 12.6 MiB/s | 67.8 MiB/s | 141.2 MiB/s |
| `o200k_base` | `english.txt` | 25.1 MiB/s | 71.7 MiB/s | 118.7 MiB/s |
| `o200k_base` | `agentic-swe.txt` | 18.0 MiB/s | 65.5 MiB/s | 128.7 MiB/s |

</details>

### Reproducing

[Build from source](#build-from-source) first.

```bash
python3 bench/setup_bench.py
python3 bench/verify_parity.py
(cd bench/rust_bench && cargo run --release)
python3 bench/compare_all.py
node bench/test_wasm.mjs
```

## Installation

### Python

[Prebuilt wheels](https://github.com/shinokamix/pulse/releases) include the native library.

```bash
# Linux x86-64
pip install https://github.com/shinokamix/pulse/releases/download/v0.2.0/pulse_tok-0.2.0-py3-none-manylinux_2_34_x86_64.whl

# macOS Apple Silicon
pip install https://github.com/shinokamix/pulse/releases/download/v0.2.0/pulse_tok-0.2.0-py3-none-macosx_15_0_arm64.whl
```

### CLI

```bash
curl -fsSL https://raw.githubusercontent.com/shinokamix/pulse/main/install.sh | sh
```

### Blood package

```bash
blood pkg add github:shinokamix/pulse@v0.2.0
```

### Build from source

Requires [Blood](https://github.com/anomalyco/blood) `v0.0.19+` and Clang/LLVM 20+ (`lld` for WebAssembly):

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

# Hugging Face tokenizer.json (gpt2, qwen2.5)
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

## License

MIT

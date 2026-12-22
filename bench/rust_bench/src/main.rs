use std::fs;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;
use tiktoken_rs::{cl100k_base, o200k_base, CoreBPE};
use tokenizers::{EncodeOptions, Inputs, Token};

const CORPORA: [&str; 4] = ["english.txt", "agentic-swe.txt", "russian.txt", "chinese.txt"];

fn fnv1a_u32(ids: &[u32]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &x in ids {
        h = (h ^ (x as u64)).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn fnv1a_tokens(toks: &[Token]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &x in toks {
        h = (h ^ (x.id() as u64)).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn median_ms<F, R>(iters: usize, mut f: F) -> (f64, R)
where
    F: FnMut() -> R,
{
    let mut last = f(); // warmup
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        last = f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    (times[times.len() / 2], last)
}

fn bench_tiktoken(name: &str, loader: fn() -> anyhow::Result<CoreBPE>, corpora: &[(&str, String)], batch: &[String], batch_bytes: usize) {
    // Load time: median of 5 cold constructions from embedded vocab
    let (load_ms, bpe) = median_ms(5, || loader().expect("load tiktoken"));
    println!("RUST_LOAD tiktoken-rs {name} {load_ms:.2}");

    for (cname, text) in corpora {
        let mb = (text.len() as f64) / (1024.0 * 1024.0);
        let (med_ms, ids) = median_ms(5, || bpe.encode_ordinary(text));
        let mb_s = mb / (med_ms / 1000.0);
        let h = fnv1a_u32(&ids);
        println!("RUST_1T tiktoken-rs {name} {cname} {mb_s:.2} {:016X} {}", h, ids.len());
    }

    let mb_batch = (batch_bytes as f64) / (1024.0 * 1024.0);
    let (med_ms, out_batch) = median_ms(5, || {
        batch.par_iter().map(|d| bpe.encode_ordinary(d)).collect::<Vec<Vec<u32>>>()
    });
    let total_toks: usize = out_batch.iter().map(|v| v.len()).sum();
    let mut bh: u64 = 0xCBF2_9CE4_8422_2325;
    for row in &out_batch {
        for &x in row {
            bh = (bh ^ (x as u64)).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    let mb_s = mb_batch / (med_ms / 1000.0);
    println!("RUST_MT tiktoken-rs {name} batch_1000 {mb_s:.2} {total_toks} {bh:016X}");
}

fn bench_hf(name: &str, vpath: &Path, corpora: &[(&str, String)], batch: &[String], batch_bytes: usize) {
    // Load time: median of 5 loads from disk
    let (load_ms, tok) = median_ms(5, || tokenizers::from_file(vpath).expect("load hf"));
    println!("RUST_LOAD hf-rs {name} {load_ms:.2}");

    let opts = EncodeOptions::no_specials();

    for (cname, text) in corpora {
        let mb = (text.len() as f64) / (1024.0 * 1024.0);
        // Zero-copy encode_into with reused output Vec (best-case native Rust API)
        let mut out: Vec<Token> = Vec::with_capacity(text.len() / 2);
        let (med_ms_into, _) = median_ms(5, || {
            out.clear();
            tok.encode_into(text, &opts, &mut out).expect("encode_into");
        });
        let mb_s_into = mb / (med_ms_into / 1000.0);
        let h = fnv1a_tokens(&out);
        println!("RUST_1T hf-rs {name} {cname} {mb_s_into:.2} {:016X} {}", h, out.len());
    }

    let mb_batch = (batch_bytes as f64) / (1024.0 * 1024.0);

    // 1) Built-in parallel batch API (Inputs pre-built outside timer)
    let mut times_builtin = Vec::with_capacity(5);
    let mut total_builtin = 0usize;
    let mut batch_hash: u64 = 0xCBF2_9CE4_8422_2325;
    for i in 0..6 {
        let inputs = Inputs::from(batch.to_vec());
        let t0 = Instant::now();
        let encs = tok.encode(inputs, &opts).wait().expect("batch encode");
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        if i > 0 {
            times_builtin.push(dt);
        }
        if i == 5 {
            total_builtin = encs.iter().map(|e| e.ids().len()).sum();
            let mut h: u64 = 0xCBF2_9CE4_8422_2325;
            for e in &encs {
                for &x in e.ids() {
                    h = (h ^ (x as u64)).wrapping_mul(0x0000_0100_0000_01B3);
                }
            }
            batch_hash = h;
        }
    }
    times_builtin.sort_by(|a, b| a.total_cmp(b));
    let mb_s_builtin = mb_batch / (times_builtin[times_builtin.len() / 2] / 1000.0);

    // 2) Rayon + zero-copy encode_into (best-case native Rust multi-thread)
    let (med_ms_rayon, total_rayon) = median_ms(5, || {
        batch
            .par_iter()
            .map_init(
                || Vec::<Token>::with_capacity(8192),
                |buf, doc| {
                    buf.clear();
                    tok.encode_into(doc, &opts, buf).expect("encode_into");
                    buf.len()
                },
            )
            .sum::<usize>()
    });
    let mb_s_rayon = mb_batch / (med_ms_rayon / 1000.0);
    assert_eq!(total_builtin, total_rayon);
    let best_mt = mb_s_builtin.max(mb_s_rayon);
    println!(
        "RUST_MT hf-rs {name} batch_1000 {best_mt:.2} {total_rayon} {batch_hash:016X} (builtin={mb_s_builtin:.2}, rayon_into={mb_s_rayon:.2})"
    );
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let tokbench_dir = root.join("bench/corpora/tokbench");
    let vocab_dir = root.join("bench/vocabs");

    let corpora: Vec<(&str, String)> = CORPORA
        .iter()
        .map(|&name| {
            let s = fs::read_to_string(tokbench_dir.join(name)).expect("read corpus");
            (name, s)
        })
        .collect();

    let batch_raw = fs::read_to_string(tokbench_dir.join("batch_1000.jsonl")).expect("read batch");
    let batch: Vec<String> = batch_raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<String>(l).expect("parse jsonl string"))
        .collect();
    let batch_bytes: usize = batch.iter().map(|s| s.len()).sum();

    eprintln!(
        "Rust native bench: {} threads | {} corpora | {} batch docs ({:.2} MB)",
        rayon::current_num_threads(),
        corpora.len(),
        batch.len(),
        (batch_bytes as f64) / (1024.0 * 1024.0)
    );

    bench_tiktoken("cl100k_base", cl100k_base, &corpora, &batch, batch_bytes);
    bench_tiktoken("o200k_base", o200k_base, &corpora, &batch, batch_bytes);
    bench_hf("gpt2", &vocab_dir.join("gpt2_tokenizer.json"), &corpora, &batch, batch_bytes);
    bench_hf("qwen2.5", &vocab_dir.join("qwen25_tokenizer.json"), &corpora, &batch, batch_bytes);
}

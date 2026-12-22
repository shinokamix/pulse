#!/usr/bin/env node
// Smoke-test & V8 throughput benchmark for pulse.wasm (pure Blood, 35 KB gzipped!)
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const wasmBytes = fs.readFileSync(path.join(root, "pulse.wasm"));
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const e = instance.exports;
if (typeof e.__wasm_call_ctors === "function") e.__wasm_call_ctors();

console.log("WASM exports:", Object.keys(e));
console.log(`WASM size: ${(wasmBytes.length / 1024).toFixed(1)} KiB raw`);

const vocabBytes = fs.readFileSync(path.join(root, "bench/vocabs/cl100k_base.tiktoken"));
const vPtr = e.blood_alloc(vocabBytes.length, 16) >>> 0;
new Uint8Array(e.memory.buffer, vPtr, vocabBytes.length).set(vocabBytes);

const t0 = performance.now();
const handle = e.pulse_load_tiktoken(vPtr, vocabBytes.length, 1);
const loadMs = performance.now() - t0;
e.blood_free(vPtr, vocabBytes.length);
if (handle === 0n) throw new Error("pulse_load_tiktoken returned 0");
console.log(`Loaded cl100k_base in WASM in ${loadMs.toFixed(1)} ms (handle=${handle})`);

const sampleText = fs.readFileSync(path.join(root, "bench/corpora/english_1mb.txt"));
const tPtr = e.blood_alloc(sampleText.length, 16) >>> 0;
new Uint8Array(e.memory.buffer, tPtr, sampleText.length).set(sampleText);

const dstCap = 300000;
const dPtr = e.blood_alloc(dstCap * 4, 16) >>> 0;

// Warmup
let nToks = e.pulse_encode_ordinary(handle, tPtr, sampleText.length, dPtr, dstCap);
console.log(`Encoded english_1mb.txt in WASM -> ${nToks} tokens (expected 214053)`);
if (Number(nToks) !== 214053) throw new Error(`Token count mismatch: ${nToks} != 214053`);

// Benchmark 7 runs
const times = [];
for (let i = 0; i < 7; i++) {
  const s0 = performance.now();
  nToks = e.pulse_encode_ordinary(handle, tPtr, sampleText.length, dPtr, dstCap);
  times.push(performance.now() - s0);
}
times.sort((a, b) => a - b);
const mb = sampleText.length / (1024 * 1024);
console.log(
  `WASM V8 1T english_1mb: med=${(mb / (times[3] / 1000)).toFixed(2)} MB/s | best=${(mb / (times[0] / 1000)).toFixed(2)} MB/s`
);

// Verify roundtrip decode on a short snippet
const snippet = new TextEncoder().encode("Hello, Blood WASM! Привет 🚀 12345");
const sPtr = e.blood_alloc(snippet.length, 16) >>> 0;
new Uint8Array(e.memory.buffer, sPtr, snippet.length).set(snippet);
const sn = Number(e.pulse_encode_ordinary(handle, sPtr, snippet.length, dPtr, dstCap));
const outPtr = e.blood_alloc(256, 16) >>> 0;
const decLen = Number(e.pulse_decode(handle, dPtr, sn, outPtr, 256));
const decoded = new TextDecoder().decode(new Uint8Array(e.memory.buffer, outPtr, decLen));
if (decoded !== "Hello, Blood WASM! Привет 🚀 12345") {
  throw new Error(`Roundtrip mismatch: ${decoded}`);
}
console.log(`WASM roundtrip PASS: "${decoded}" -> ${sn} tokens`);

e.blood_free(sPtr, snippet.length);
e.blood_free(outPtr, 256);
e.blood_free(dPtr, dstCap * 4);
e.blood_free(tPtr, sampleText.length);
e.pulse_free(handle);

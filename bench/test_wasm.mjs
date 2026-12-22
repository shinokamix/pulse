#!/usr/bin/env node
// Smoke-test & V8 throughput benchmark for pulse.wasm on official 5 MB tokbench-corpora/english.txt
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const wasmBytes = fs.readFileSync(path.join(root, "pulse.wasm"));
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const e = instance.exports;
if (typeof e.__wasm_call_ctors === "function") e.__wasm_call_ctors();

console.log(`WASM size: ${(wasmBytes.length / 1024).toFixed(1)} KiB raw`);

const vocabBytes = fs.readFileSync(path.join(root, "bench/vocabs/cl100k_base.tiktoken"));
const vPtr = e.blood_alloc(vocabBytes.length, 16) >>> 0;
new Uint8Array(e.memory.buffer, vPtr, vocabBytes.length).set(vocabBytes);

const t0 = performance.now();
const handle = e.pulse_load_tiktoken(vPtr, vocabBytes.length, 1);
const loadMs = performance.now() - t0;
e.blood_free(vPtr, vocabBytes.length);
if (handle === 0n) throw new Error("pulse_load_tiktoken returned 0");
console.log(`Loaded cl100k_base in WASM in ${loadMs.toFixed(1)} ms`);

const corpusPath = path.join(root, "bench/corpora/tokbench/english.txt");
const sampleText = fs.readFileSync(corpusPath);
const tPtr = e.blood_alloc(sampleText.length, 16) >>> 0;
new Uint8Array(e.memory.buffer, tPtr, sampleText.length).set(sampleText);

const dstCap = 2_000_000;
const dPtr = e.blood_alloc(dstCap * 4, 16) >>> 0;
const lenPtr = e.blood_alloc(8, 8) >>> 0;

function runEncode(cold) {
  if (cold) e.pulse_clear_cache(handle);
  const s0 = performance.now();
  const st = e.pulse_encode_ordinary(handle, tPtr, sampleText.length, dPtr, dstCap, lenPtr, 1);
  const dt = performance.now() - s0;
  if (st !== 0) throw new Error(`pulse_encode_ordinary status=${st}`);
  const n = Number(new BigUint64Array(e.memory.buffer, lenPtr, 1)[0]);
  return { n, dt };
}

// Warmup
const warm0 = runEncode(false);
const mb = sampleText.length / (1024 * 1024);

for (const cold of [true, false]) {
  const times = [];
  for (let i = 0; i < 5; i++) {
    times.push(runEncode(cold).dt);
  }
  times.sort((a, b) => a - b);
  const med = mb / (times[2] / 1000);
  console.log(
    `WASM V8 1T tokbench/english.txt (5 MB, ${cold ? "cold" : "warm"}): med=${med.toFixed(1)} MB/s | tokens=${warm0.n}`
  );
}

// Verify roundtrip decode on Unicode + emoji
const snippet = new TextEncoder().encode("Hello, Blood WASM! Привет 🚀 亚洲AV 12345");
const sPtr = e.blood_alloc(snippet.length, 16) >>> 0;
new Uint8Array(e.memory.buffer, sPtr, snippet.length).set(snippet);
const stEnc = e.pulse_encode_ordinary(handle, sPtr, snippet.length, dPtr, dstCap, lenPtr, 1);
if (stEnc !== 0) throw new Error(`encode status=${stEnc}`);
const sn = Number(new BigUint64Array(e.memory.buffer, lenPtr, 1)[0]);
const outPtr = e.blood_alloc(256, 16) >>> 0;
const stDec = e.pulse_decode(handle, dPtr, sn, outPtr, 256, lenPtr, 1);
if (stDec !== 0) throw new Error(`decode status=${stDec}`);
const decLen = Number(new BigUint64Array(e.memory.buffer, lenPtr, 1)[0]);
const decoded = new TextDecoder().decode(new Uint8Array(e.memory.buffer, outPtr, decLen));
if (decoded !== "Hello, Blood WASM! Привет 🚀 亚洲AV 12345") {
  throw new Error(`Roundtrip mismatch: ${decoded}`);
}
console.log(`WASM roundtrip PASS: "${decoded}" -> ${sn} tokens`);

e.blood_free(sPtr, snippet.length);
e.blood_free(outPtr, 256);
e.blood_free(lenPtr, 8);
e.blood_free(dPtr, dstCap * 4);
e.blood_free(tPtr, sampleText.length);
e.pulse_free(handle);

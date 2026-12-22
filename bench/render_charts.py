#!/usr/bin/env python3
"""Generate a clean, publication-grade SVG benchmark chart for README.md (zero external dependencies)."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_SVG = os.path.join(ROOT, "bench", "benchmarks.svg")

# Verified median MB/s numbers on AMD Ryzen 7 7735HS (16T, Linux x86_64)
# Dataset: huggingface/tokbench-corpora (4x 5 MB real text + 20 MB 1,000-doc real batch)
SINGLE_THREAD = [
    # (label, pulse_native, pulse_py, tiktoken, speedup_str)
    ("cl100k · English",   122.0, 62.9, 17.8, "6.9×"),
    ("cl100k · Code (SWE)",120.9, 61.9, 12.3, "9.9×"),
    ("cl100k · Russian",    33.6, 27.1, 15.1, "2.2×"),
    ("cl100k · Chinese",    20.6, 16.5, 14.4, "1.4×"),
    ("o200k · English",    101.3, 58.1, 25.9, "3.9×"),
    ("o200k · Code (SWE)", 117.2, 59.8, 18.7, "6.3×"),
    ("o200k · Russian",     29.0, 24.1, 21.8, "1.3×"),
]

BATCH_16T = [
    # (label, pulse_mt, rival_mt, rival_name, speedup_str)
    ("cl100k_base",  989.7,  65.9, "tiktoken",   "15.0×"),
    ("o200k_base",   962.6,  87.1, "tiktoken",   "11.1×"),
    ("HF gpt2",     1166.5, 811.2, "HF v1.0",    "1.44×"),
    ("HF qwen2.5",   898.2, 559.0, "HF v1.0",    "1.61×"),
]

LOAD_MS = [
    # (label, pulse_ms, rival_ms, rival_name, speedup_str)
    ("cl100k_base",  8.7,  95.4, "tiktoken", "11.0×"),
    ("o200k_base",  16.7, 169.9, "tiktoken", "10.2×"),
    ("HF gpt2",      6.1,  80.6, "HF v1.0",  "13.2×"),
    ("HF qwen2.5",  21.6, 319.2, "HF v1.0",  "14.8×"),
]


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_svg() -> str:
    W = 960
    H = 660

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Pulse Blood Tokenizer Benchmarks">',
        """<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#0d1117"/>
    <stop offset="100%" stop-color="#11161f"/>
  </linearGradient>
  <linearGradient id="pulseBar" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0%" stop-color="#ef4444"/>
    <stop offset="100%" stop-color="#f97316"/>
  </linearGradient>
  <linearGradient id="pyBar" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0%" stop-color="#fb7185"/>
    <stop offset="100%" stop-color="#f43f5e"/>
  </linearGradient>
  <style>
    .title { font: 700 20px ui-sans-serif, system-ui, -apple-system, sans-serif; fill: #f1f5f9; }
    .sub { font: 400 12px ui-sans-serif, system-ui, -apple-system, sans-serif; fill: #94a3b8; }
    .sec { font: 700 13px ui-sans-serif, system-ui, -apple-system, sans-serif; fill: #e2e8f0; letter-spacing: 0.02em; }
    .lbl { font: 500 12px ui-sans-serif, system-ui, -apple-system, sans-serif; fill: #cbd5e1; }
    .val { font: 600 11.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #f8fafc; }
    .val-dim { font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #94a3b8; }
    .pill-txt { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #fca5a5; }
    .pill-green { font: 700 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #86efac; }
    .card-k { font: 600 10.5px ui-sans-serif, system-ui, sans-serif; fill: #94a3b8; letter-spacing: 0.06em; }
    .card-v { font: 700 17px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #f8fafc; }
    .legend { font: 500 11px ui-sans-serif, system-ui, sans-serif; fill: #cbd5e1; }
  </style>
</defs>""",
        f'<rect width="{W}" height="{H}" rx="14" fill="url(#bg)" stroke="#1e293b" stroke-width="1.5"/>',
        # Header
        '<text x="28" y="38" class="title">pulse — Blood BPE Tokenizer Benchmarks</text>',
        '<text x="28" y="57" class="sub">AMD Ryzen 7 7735HS (16T, Linux x86-64) · huggingface/tokbench-corpora (5 MB real text each) · Median MB/s · 100% FNV-1a parity</text>',
    ]

    # Top KPI strip (4 compact stat cards)
    kpis = [
        ("UNSAFE BLOCKS", "0", "#ef4444"),
        ("HOT ALLOCS", "0 (@budget)", "#f97316"),
        ("WASM (GZIPPED)", "36 KB · 90 MB/s", "#38bdf8"),
        ("PEAK 16T BATCH", "1,167 MB/s", "#22c55e"),
    ]
    cw = 214
    for i, (k, v, col) in enumerate(kpis):
        cx = 28 + i * (cw + 16)
        cy = 72
        parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="52" rx="9" fill="#161d29" stroke="#243044" stroke-width="1"/>')
        parts.append(f'<rect x="{cx}" y="{cy + 10}" width="3" height="32" rx="1.5" fill="{col}"/>')
        parts.append(f'<text x="{cx + 14}" y="{cy + 21}" class="card-k">{esc(k)}</text>')
        parts.append(f'<text x="{cx + 14}" y="{cy + 42}" class="card-v">{esc(v)}</text>')

    # ---------------- LEFT PANEL: 1-Thread vs tiktoken ----------------
    lx, ly, lw, lh = 28, 142, 464, 492
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="10" fill="#131924" stroke="#1e293b" stroke-width="1"/>')
    parts.append(f'<text x="{lx + 18}" y="{ly + 26}" class="sec">Single-Thread Throughput vs tiktoken (MB/s, higher is better)</text>')

    # Legend
    leg_y = ly + 44
    parts.append(f'<rect x="{lx + 18}" y="{leg_y - 8}" width="10" height="10" rx="2" fill="url(#pulseBar)"/>')
    parts.append(f'<text x="{lx + 33}" y="{leg_y + 1}" class="legend">pulse (Native)</text>')
    parts.append(f'<rect x="{lx + 124}" y="{leg_y - 8}" width="10" height="10" rx="2" fill="#fb7185" opacity="0.75"/>')
    parts.append(f'<text x="{lx + 139}" y="{leg_y + 1}" class="legend">pulse (Python list)</text>')
    parts.append(f'<rect x="{lx + 248}" y="{leg_y - 8}" width="10" height="10" rx="2" fill="#475569"/>')
    parts.append(f'<text x="{lx + 263}" y="{leg_y + 1}" class="legend">tiktoken 0.14</text>')

    bar_x = lx + 144
    bar_max_w = 228.0
    max_1t = 130.0
    row_h = 59
    for idx, (label, nat, pyv, tt, sp) in enumerate(SINGLE_THREAD):
        ry = ly + 66 + idx * row_h
        if idx > 0:
            parts.append(f'<line x1="{lx + 16}" y1="{ry - 7}" x2="{lx + lw - 16}" y2="{ry - 7}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{lx + 18}" y="{ry + 18}" class="lbl">{esc(label)}</text>')

        w_nat = max(3.0, (nat / max_1t) * bar_max_w)
        w_py = max(3.0, (pyv / max_1t) * bar_max_w)
        w_tt = max(3.0, (tt / max_1t) * bar_max_w)

        # Native bar
        parts.append(f'<rect x="{bar_x}" y="{ry + 1}" width="{w_nat:.1f}" height="12" rx="3" fill="url(#pulseBar)"/>')
        parts.append(f'<text x="{bar_x + w_nat + 6:.1f}" y="{ry + 11}" class="val">{nat:.1f}</text>')
        # Python bar
        parts.append(f'<rect x="{bar_x}" y="{ry + 16}" width="{w_py:.1f}" height="10" rx="2.5" fill="#fb7185" opacity="0.75"/>')
        parts.append(f'<text x="{bar_x + w_py + 6:.1f}" y="{ry + 25}" class="val-dim">{pyv:.1f}</text>')
        # tiktoken bar
        parts.append(f'<rect x="{bar_x}" y="{ry + 29}" width="{w_tt:.1f}" height="10" rx="2.5" fill="#475569"/>')
        parts.append(f'<text x="{bar_x + w_tt + 6:.1f}" y="{ry + 38}" class="val-dim">{tt:.1f}</text>')

        # Speedup pill
        px = lx + lw - 58
        parts.append(f'<rect x="{px}" y="{ry + 10}" width="44" height="22" rx="11" fill="#2b141a" stroke="#7f1d1d" stroke-width="1"/>')
        parts.append(f'<text x="{px + 22}" y="{ry + 25}" text-anchor="middle" class="pill-txt">{esc(sp)}</text>')

    # ---------------- RIGHT TOP PANEL: 16-Thread Batch ----------------
    rx, ry0, rw, rh0 = 508, 142, 424, 240
    parts.append(f'<rect x="{rx}" y="{ry0}" width="{rw}" height="{rh0}" rx="10" fill="#131924" stroke="#1e293b" stroke-width="1"/>')
    parts.append(f'<text x="{rx + 18}" y="{ry0 + 26}" class="sec">16-Thread Batch (20 MB, 1,000 docs · MB/s)</text>')
    parts.append(f'<rect x="{rx + 18}" y="{ry0 + 36}" width="10" height="10" rx="2" fill="url(#pulseBar)"/>')
    parts.append(f'<text x="{rx + 33}" y="{ry0 + 45}" class="legend">pulse (Native MT)</text>')
    parts.append(f'<rect x="{rx + 148}" y="{ry0 + 36}" width="10" height="10" rx="2" fill="#475569"/>')
    parts.append(f'<text x="{rx + 163}" y="{ry0 + 45}" class="legend">tiktoken / HF tokenizers v1.0</text>')

    rb_x = rx + 108
    rb_max_w = 162.0
    max_mt = 1200.0
    for idx, (label, pmt, rmt, rname, sp) in enumerate(BATCH_16T):
        y = ry0 + 62 + idx * 42
        if idx > 0:
            parts.append(f'<line x1="{rx + 16}" y1="{y - 6}" x2="{rx + rw - 16}" y2="{y - 6}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{rx + 18}" y="{y + 15}" class="lbl">{esc(label)}</text>')
        w_p = max(3.0, (pmt / max_mt) * rb_max_w)
        w_r = max(3.0, (rmt / max_mt) * rb_max_w)
        parts.append(f'<rect x="{rb_x}" y="{y + 1}" width="{w_p:.1f}" height="12" rx="3" fill="url(#pulseBar)"/>')
        parts.append(f'<text x="{rb_x + w_p + 6:.1f}" y="{y + 11}" class="val">{int(pmt + 0.5):,}</text>')
        parts.append(f'<rect x="{rb_x}" y="{y + 16}" width="{w_r:.1f}" height="10" rx="2.5" fill="#475569"/>')
        parts.append(f'<text x="{rb_x + w_r + 6:.1f}" y="{y + 25}" class="val-dim">{int(rmt + 0.5):,} ({rname})</text>')

        px = rx + rw - 60
        is_hf = rname == "HF v1.0"
        fill_p = "#10281c" if is_hf else "#2b141a"
        stroke_p = "#166534" if is_hf else "#7f1d1d"
        cls_p = "pill-green" if is_hf else "pill-txt"
        parts.append(f'<rect x="{px}" y="{y + 6}" width="46" height="20" rx="10" fill="{fill_p}" stroke="{stroke_p}" stroke-width="1"/>')
        parts.append(f'<text x="{px + 23}" y="{y + 20}" text-anchor="middle" class="{cls_p}">{esc(sp)}</text>')

    # ---------------- RIGHT BOTTOM PANEL: Vocab Load Time ----------------
    ry1, rh1 = 398, 236
    parts.append(f'<rect x="{rx}" y="{ry1}" width="{rw}" height="{rh1}" rx="10" fill="#131924" stroke="#1e293b" stroke-width="1"/>')
    parts.append(f'<text x="{rx + 18}" y="{ry1 + 26}" class="sec">Cold-Start Vocab Load Time (ms, lower is better)</text>')
    parts.append(f'<rect x="{rx + 18}" y="{ry1 + 36}" width="10" height="10" rx="2" fill="#38bdf8"/>')
    parts.append(f'<text x="{rx + 33}" y="{ry1 + 45}" class="legend">pulse (Blood)</text>')
    parts.append(f'<rect x="{rx + 130}" y="{ry1 + 36}" width="10" height="10" rx="2" fill="#475569"/>')
    parts.append(f'<text x="{rx + 145}" y="{ry1 + 45}" class="legend">tiktoken / HF v1.0 compile</text>')

    load_max_w = 120.0
    max_ms = 340.0
    for idx, (label, pms, rms, rname, sp) in enumerate(LOAD_MS):
        y = ry1 + 60 + idx * 41
        if idx > 0:
            parts.append(f'<line x1="{rx + 16}" y1="{y - 5}" x2="{rx + rw - 16}" y2="{y - 5}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{rx + 18}" y="{y + 15}" class="lbl">{esc(label)}</text>')
        w_p = max(4.0, (pms / max_ms) * load_max_w)
        w_r = max(4.0, (rms / max_ms) * load_max_w)
        parts.append(f'<rect x="{rb_x}" y="{y + 1}" width="{w_p:.1f}" height="11" rx="3" fill="#38bdf8"/>')
        parts.append(f'<text x="{rb_x + w_p + 6:.1f}" y="{y + 11}" class="val">{pms:.1f} ms</text>')
        parts.append(f'<rect x="{rb_x}" y="{y + 15}" width="{w_r:.1f}" height="10" rx="2.5" fill="#475569"/>')
        parts.append(f'<text x="{rb_x + w_r + 6:.1f}" y="{y + 24}" class="val-dim">{rms:.1f} ms ({rname})</text>')

        px = rx + rw - 60
        parts.append(f'<rect x="{px}" y="{y + 5}" width="46" height="20" rx="10" fill="#0f2537" stroke="#0369a1" stroke-width="1"/>')
        parts.append(f'<text x="{px + 23}" y="{y + 19}" text-anchor="middle" style="font:700 11px ui-monospace,monospace;fill:#7dd3fc">{esc(sp)}</text>')

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main():
    svg = build_svg()
    with open(OUT_SVG, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"Wrote {OUT_SVG} ({len(svg):,} bytes)")


if __name__ == "__main__":
    main()

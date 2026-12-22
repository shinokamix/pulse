#!/usr/bin/env python3
"""Generate a clean, minimal Blood-styled SVG benchmark chart for README.md.

Pure Native Blood (`pulse`, --opt 3 --lto full, 0 unsafe) vs
Pure Native Rust (`tiktoken-rs 0.12.1` & `tokenizers 1.0.0`, --release, lto=fat).
Zero Python overhead on either side; 100% FNV-1a token-ID parity on all 20 workloads.
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_SVG = os.path.join(ROOT, "bench", "benchmarks.svg")

# Verified back-to-back median metrics on AMD Ryzen 7 7735HS (16T, Linux x86-64)
# Dataset: huggingface/tokbench-corpora (4x 5 MB real text + 20 MB 1,000-doc multilingual batch)
SINGLE_THREAD_TT = [
    ("cl100k", "english",  113.4, 22.1, "5.1×", True),
    ("cl100k", "code",     112.9, 15.0, "7.5×", True),
    ("cl100k", "russian",   34.1, 17.3, "2.0×", True),
    ("cl100k", "chinese",   21.2, 17.1, "1.2×", True),
    ("o200k",  "english",   99.1, 31.8, "3.1×", True),
    ("o200k",  "code",     105.5, 23.1, "4.6×", True),
    ("o200k",  "russian",   31.6, 23.3, "1.4×", True),
    ("o200k",  "chinese",   16.6, 16.1, "1.0×", False),
]

BATCH_16T = [
    ("cl100k",   320.5,  87.3, "tiktoken-rs", "3.7×",  True),
    ("o200k",    287.2, 111.9, "tiktoken-rs", "2.6×",  True),
    ("gpt2",     504.1, 965.7, "HF v1.0",     "0.52×", False),
    ("qwen2.5",  272.9, 626.1, "HF v1.0",     "0.44×", False),
]

SINGLE_THREAD_HF = [
    ("gpt2",    123.6, 294.5, "0.42×"),
    ("qwen2.5", 106.3, 232.3, "0.46×"),
]

LOAD_MS = [
    ("cl100k",    8.4,  42.4, "tiktoken-rs", "5.0×"),
    ("o200k",    18.3,  95.0, "tiktoken-rs", "5.2×"),
    ("gpt2",      6.1,  87.1, "HF v1.0",     "14.3×"),
    ("qwen2.5",  22.0, 341.3, "HF v1.0",     "15.5×"),
]


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_svg() -> str:
    W = 940
    H = 578

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="pulse native Blood vs Rust benchmarks">',
        """<defs>
  <linearGradient id="bloodGrad" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0%" stop-color="#b8162e"/>
    <stop offset="78%" stop-color="#dc1f3a"/>
    <stop offset="100%" stop-color="#e8324c"/>
  </linearGradient>
  <pattern id="bloodHatch" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
    <line x1="0" y1="0" x2="0" y2="4" stroke="#0a0a0a" stroke-opacity="0.20" stroke-width="1.2"/>
  </pattern>
  <style>
    .wordmark { font: 800 26px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; fill: #dc1f3a; letter-spacing: 0.08em; }
    .meta { font: 400 11.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #686868; }
    .sec { font: 700 12px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #f2f2f2; letter-spacing: 0.02em; }
    .unit { font: 400 11.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #686868; }
    .th { font: 400 10.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #62605c; }
    .lbl { font: 400 12px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #d4d2cd; }
    .lbl-enc { font: 400 12px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #7c7a75; }
    .val { font: 700 11.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #f2f2f2; }
    .val-dim { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #8a8884; }
    .val-eng { font: 400 10.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #5e5c58; }
    .gain { font: 700 12px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #dc1f3a; }
    .gain-dim { font: 700 12px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #8a8884; }
    .legend { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #787878; }
  </style>
</defs>""",
        f'<rect width="{W}" height="{H}" fill="#0a0a0a"/>',
        f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" fill="none" stroke="#1b1b1b" stroke-width="1"/>',
        # Crisp, aligned header: clean vector droplet + PULSE on left, quiet label on right
        '<path transform="translate(8.2, 4.2) scale(0.056)" fill="#dc1f3a" d="M494.75 307.36a20 20 0 0 1 34.5 0L648.24 510a158 158 0 1 1-272.48 0Z"/>',
        '<text x="55" y="42" class="wordmark">PULSE</text>',
        f'<text x="{W - 28}" y="38" text-anchor="end" class="meta">Blood vs Rust (native)</text>',
        f'<line x1="28" y1="64" x2="{W - 28}" y2="64" stroke="#1e1e1e" stroke-width="1"/>',
        f'<line x1="486" y1="64" x2="486" y2="{H - 20}" stroke="#191919" stroke-width="1"/>',
    ]

    # ---------------- LEFT COLUMN: 1-thread vs tiktoken-rs (Rust) ----------------
    lx = 28
    ly = 90
    parts.append(f'<text x="{lx}" y="{ly}" class="sec">1-thread vs tiktoken-rs <tspan class="unit">(MB/s ↑)</tspan></text>')

    leg_y = ly + 20
    parts.append(f'<rect x="{lx}" y="{leg_y - 7}" width="10" height="7" fill="#dc1f3a"/>')
    parts.append(f'<text x="{lx + 15}" y="{leg_y}" class="legend">pulse (Blood)</text>')
    parts.append(f'<rect x="{lx + 122}" y="{leg_y - 7}" width="10" height="7" fill="#333230"/>')
    parts.append(f'<text x="{lx + 137}" y="{leg_y}" class="legend">tiktoken-rs (Rust)</text>')

    bar_x = lx + 132
    bar_max_w = 204.0
    max_1t = 120.0
    row_h = 56
    for idx, (enc, corpus, nat, tt, sp, is_win) in enumerate(SINGLE_THREAD_TT):
        ry = 132 + idx * row_h
        parts.append(f'<line x1="{lx}" y1="{ry - 8}" x2="466" y2="{ry - 8}" stroke="#161616" stroke-width="1"/>')
        parts.append(f'<text x="{lx}" y="{ry + 18}" class="lbl-enc">{esc(enc)}</text>')
        parts.append(f'<text x="{lx + 54}" y="{ry + 18}" class="lbl">{esc(corpus)}</text>')

        w_nat = max(3.0, (nat / max_1t) * bar_max_w)
        w_tt = max(3.0, (tt / max_1t) * bar_max_w)

        parts.append(f'<rect x="{bar_x}" y="{ry + 2}" width="{w_nat:.1f}" height="12" fill="url(#bloodGrad)"/>')
        parts.append(f'<rect x="{bar_x}" y="{ry + 2}" width="{w_nat:.1f}" height="12" fill="url(#bloodHatch)"/>')
        parts.append(f'<text x="{bar_x + w_nat + 7:.1f}" y="{ry + 12}" class="val">{nat:.1f}</text>')

        parts.append(f'<rect x="{bar_x}" y="{ry + 18}" width="{w_tt:.1f}" height="9" fill="#333230"/>')
        parts.append(f'<text x="{bar_x + w_tt + 7:.1f}" y="{ry + 26}" class="val-dim">{tt:.1f}</text>')

        gain_cls = "gain" if is_win else "gain-dim"
        parts.append(f'<text x="466" y="{ry + 18}" text-anchor="end" class="{gain_cls}">{esc(sp)}</text>')

    # ---------------- RIGHT TOP: 16-thread batch ----------------
    rx = 508
    ry0 = 90
    parts.append(f'<text x="{rx}" y="{ry0}" class="sec">16-thread batch <tspan class="unit">(MB/s ↑)</tspan></text>')

    parts.append(f'<rect x="{rx}" y="{ry0 + 13}" width="10" height="7" fill="#dc1f3a"/>')
    parts.append(f'<text x="{rx + 15}" y="{ry0 + 20}" class="legend">pulse (Blood)</text>')
    parts.append(f'<rect x="{rx + 122}" y="{ry0 + 13}" width="10" height="7" fill="#333230"/>')
    parts.append(f'<text x="{rx + 137}" y="{ry0 + 20}" class="legend">tiktoken-rs / HF v1.0 (Rust)</text>')

    rb_x = rx + 74
    rb_max_w = 166.0
    max_mt = 1000.0
    for idx, (label, pmt, rmt, rname, sp, is_win) in enumerate(BATCH_16T):
        y = 128 + idx * 36
        parts.append(f'<line x1="{rx}" y1="{y - 6}" x2="{W - 28}" y2="{y - 6}" stroke="#161616" stroke-width="1"/>')
        parts.append(f'<text x="{rx}" y="{y + 14}" class="lbl">{esc(label)}</text>')

        w_p = max(3.0, (pmt / max_mt) * rb_max_w)
        w_r = max(3.0, (rmt / max_mt) * rb_max_w)
        parts.append(f'<rect x="{rb_x}" y="{y + 1}" width="{w_p:.1f}" height="10" fill="url(#bloodGrad)"/>')
        parts.append(f'<rect x="{rb_x}" y="{y + 1}" width="{w_p:.1f}" height="10" fill="url(#bloodHatch)"/>')
        parts.append(f'<text x="{rb_x + w_p + 7:.1f}" y="{y + 10}" class="val">{int(pmt + 0.5):,}</text>')

        parts.append(f'<rect x="{rb_x}" y="{y + 14}" width="{w_r:.1f}" height="8" fill="#333230"/>')
        parts.append(
            f'<text x="{rb_x + w_r + 7:.1f}" y="{y + 22}" class="val-dim">'
            f'{int(rmt + 0.5):,} <tspan class="val-eng">{esc(rname)}</tspan></text>'
        )

        gain_cls = "gain" if is_win else "gain-dim"
        parts.append(f'<text x="{W - 28}" y="{y + 14}" text-anchor="end" class="{gain_cls}">{esc(sp)}</text>')

    parts.append(f'<line x1="502" y1="274" x2="{W - 28}" y2="274" stroke="#1e1e1e" stroke-width="1"/>')

    # ---------------- RIGHT MIDDLE: 1-thread vs HF v1.0 (Rust) ----------------
    ry1 = 296
    parts.append(f'<text x="{rx}" y="{ry1}" class="sec">1-thread vs HF v1.0 <tspan class="unit">(english, MB/s ↑)</tspan></text>')

    parts.append(f'<rect x="{rx}" y="{ry1 + 13}" width="10" height="7" fill="#dc1f3a"/>')
    parts.append(f'<text x="{rx + 15}" y="{ry1 + 20}" class="legend">pulse (Blood)</text>')
    parts.append(f'<rect x="{rx + 122}" y="{ry1 + 13}" width="10" height="7" fill="#333230"/>')
    parts.append(f'<text x="{rx + 137}" y="{ry1 + 20}" class="legend">HF v1.0 (Rust)</text>')

    max_hf = 310.0
    for idx, (label, p1t, h1t, sp) in enumerate(SINGLE_THREAD_HF):
        y = 334 + idx * 36
        parts.append(f'<line x1="{rx}" y1="{y - 6}" x2="{W - 28}" y2="{y - 6}" stroke="#161616" stroke-width="1"/>')
        parts.append(f'<text x="{rx}" y="{y + 14}" class="lbl">{esc(label)}</text>')

        w_p = max(3.0, (p1t / max_hf) * rb_max_w)
        w_h = max(3.0, (h1t / max_hf) * rb_max_w)
        parts.append(f'<rect x="{rb_x}" y="{y + 1}" width="{w_p:.1f}" height="10" fill="url(#bloodGrad)"/>')
        parts.append(f'<rect x="{rb_x}" y="{y + 1}" width="{w_p:.1f}" height="10" fill="url(#bloodHatch)"/>')
        parts.append(f'<text x="{rb_x + w_p + 7:.1f}" y="{y + 10}" class="val">{p1t:.1f}</text>')

        parts.append(f'<rect x="{rb_x}" y="{y + 14}" width="{w_h:.1f}" height="8" fill="#333230"/>')
        parts.append(f'<text x="{rb_x + w_h + 7:.1f}" y="{y + 22}" class="val-dim">{h1t:.1f}</text>')

        parts.append(f'<text x="{W - 28}" y="{y + 14}" text-anchor="end" class="gain-dim">{esc(sp)}</text>')

    parts.append(f'<line x1="502" y1="408" x2="{W - 28}" y2="408" stroke="#1e1e1e" stroke-width="1"/>')

    # ---------------- RIGHT BOTTOM: vocab load (compact tabular readout) ----------------
    ry2 = 428
    parts.append(f'<text x="{rx}" y="{ry2}" class="sec">vocab load <tspan class="unit">(ms ↓)</tspan></text>')

    th_y = ry2 + 20
    parts.append(f'<text x="{rx}" y="{th_y}" class="th">encoding</text>')
    parts.append(f'<text x="646" y="{th_y}" text-anchor="end" class="th">pulse</text>')
    parts.append(f'<text x="734" y="{th_y}" text-anchor="end" class="th">rust</text>')
    parts.append(f'<text x="748" y="{th_y}" class="th">baseline</text>')
    parts.append(f'<text x="{W - 28}" y="{th_y}" text-anchor="end" class="th">faster</text>')

    for idx, (label, pms, rms, rname, sp) in enumerate(LOAD_MS):
        y = 472 + idx * 26
        parts.append(f'<line x1="{rx}" y1="{y - 16}" x2="{W - 28}" y2="{y - 16}" stroke="#161616" stroke-width="1"/>')
        parts.append(f'<text x="{rx}" y="{y}" class="lbl">{esc(label)}</text>')
        parts.append(f'<text x="646" y="{y}" text-anchor="end" class="val">{pms:.1f} ms</text>')
        parts.append(f'<text x="734" y="{y}" text-anchor="end" class="val-dim">{rms:.1f} ms</text>')
        parts.append(f'<text x="748" y="{y}" class="val-eng">{esc(rname)}</text>')
        parts.append(f'<text x="{W - 28}" y="{y}" text-anchor="end" class="gain">{esc(sp)}</text>')

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main():
    svg = build_svg()
    with open(OUT_SVG, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"Wrote {OUT_SVG} ({len(svg):,} bytes)")


if __name__ == "__main__":
    main()

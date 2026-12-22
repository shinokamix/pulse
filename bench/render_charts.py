#!/usr/bin/env python3
"""Generate a Blood-styled editorial ink-stamp SVG benchmark chart for README.md.

Uses Blood's exact visual language from blood-lang.org:
- Ground: #090909 / #0a0a0a
- Ink: #e3e1dd / #f2f2f2 (primary), #8a8a8a / #686868 (secondary), #222222 (rules)
- Crimson: #dc1f3a with SVG feTurbulence + feDisplacementMap ink-stamp filters
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_SVG = os.path.join(ROOT, "bench", "benchmarks.svg")

# Verified median numbers on AMD Ryzen 7 7735HS (16T, Linux x86_64)
# Dataset: huggingface/tokbench-corpora (4x 5 MB real text + 20 MB 1,000-doc real batch)
SINGLE_THREAD = [
    ("cl100k · english",    122.0, 62.9, 17.8, "6.9×"),
    ("cl100k · code (swe)", 120.9, 61.9, 12.3, "9.9×"),
    ("cl100k · russian",     33.6, 27.1, 15.1, "2.2×"),
    ("cl100k · chinese",     20.6, 16.5, 14.4, "1.4×"),
    ("o200k · english",     101.3, 58.1, 25.9, "3.9×"),
    ("o200k · code (swe)",  117.2, 59.8, 18.7, "6.3×"),
    ("o200k · russian",      29.0, 24.1, 21.8, "1.3×"),
]

BATCH_16T = [
    ("cl100k_base",  989.7,  65.9, "tiktoken", "15.0×"),
    ("o200k_base",   962.6,  87.1, "tiktoken", "11.1×"),
    ("HF gpt2",     1166.5, 811.2, "HF v1.0",  "1.44×"),
    ("HF qwen2.5",   898.2, 559.0, "HF v1.0",  "1.61×"),
]

LOAD_MS = [
    ("cl100k_base",  8.7,  95.4, "tiktoken", "11.0×"),
    ("o200k_base",  16.7, 169.9, "tiktoken", "10.2×"),
    ("HF gpt2",      6.1,  80.6, "HF v1.0",  "13.2×"),
    ("HF qwen2.5",  21.6, 319.2, "HF v1.0",  "14.8×"),
]


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def stamp(x: float, y: float, w: float, h: float, text: str, filt: str = "bs-stamp-ink", font_size: float = 11.0) -> str:
    """Blood-style crimson ink stamp: #090909 bold monospace text on a displaced #dc1f3a rectangle."""
    ty = y + h * 0.72
    return (
        f'<g>'
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="1.5" fill="#dc1f3a" filter="url(#{filt})"/>'
        f'<text x="{x + w / 2:.1f}" y="{ty:.1f}" text-anchor="middle" '
        f'style="font:700 {font_size}px ui-monospace,SFMono-Regular,Menlo,monospace;fill:#090909;letter-spacing:0.03em">{esc(text)}</text>'
        f'</g>'
    )


def build_svg() -> str:
    W = 960
    H = 668

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="pulse — Blood BPE Tokenizer Benchmarks">',
        """<defs>
  <filter id="bs-title-ink" x="-6%" y="-10%" width="112%" height="120%" color-interpolation-filters="sRGB">
    <feTurbulence type="fractalNoise" baseFrequency="0.022 0.030" numOctaves="2" seed="3" result="n"/>
    <feDisplacementMap in="SourceGraphic" in2="n" scale="2.2" xChannelSelector="R" yChannelSelector="G"/>
  </filter>
  <filter id="bs-stamp-ink" x="-10%" y="-20%" width="120%" height="140%" color-interpolation-filters="sRGB">
    <feTurbulence type="fractalNoise" baseFrequency="0.055 0.085" numOctaves="2" seed="7" result="n"/>
    <feDisplacementMap in="SourceGraphic" in2="n" scale="2.4" xChannelSelector="R" yChannelSelector="G"/>
  </filter>
  <filter id="bs-stamp-ink-2" x="-10%" y="-20%" width="120%" height="140%" color-interpolation-filters="sRGB">
    <feTurbulence type="fractalNoise" baseFrequency="0.055 0.085" numOctaves="2" seed="19" result="n"/>
    <feDisplacementMap in="SourceGraphic" in2="n" scale="2.4" xChannelSelector="R" yChannelSelector="G"/>
  </filter>
  <filter id="bs-bar-ink" x="-3%" y="-25%" width="106%" height="150%" color-interpolation-filters="sRGB">
    <feTurbulence type="fractalNoise" baseFrequency="0.035 0.070" numOctaves="2" seed="11" result="n"/>
    <feDisplacementMap in="SourceGraphic" in2="n" scale="1.3" xChannelSelector="R" yChannelSelector="G"/>
  </filter>
  <style>
    .wordmark { font: 900 38px "Arial Narrow", "Impact", ui-sans-serif, system-ui, sans-serif; fill: #dc1f3a; letter-spacing: 0.02em; }
    .tagline { font: 400 13px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #e3e1dd; }
    .sec { font: 700 12.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #f2f2f2; letter-spacing: 0.03em; }
    .sec-sub { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #686868; }
    .lbl { font: 400 12px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #d4d2cd; }
    .val { font: 700 11.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #f2f2f2; }
    .val-mid { font: 500 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #c2808b; }
    .val-dim { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #8a8a8a; }
    .legend { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #8a8a8a; }
    .foot { font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #686868; }
  </style>
</defs>""",
        # Pure Blood ink-black canvas
        f'<rect width="{W}" height="{H}" fill="#090909"/>',
        f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" fill="none" stroke="#1e1e1e" stroke-width="1"/>',
        # Blood droplet + PULSE wordmark with organic ink displacement filter
        '<g filter="url(#bs-title-ink)">',
        '<path transform="translate(15, 10) scale(0.088)" fill="#dc1f3a" d="M494.75 307.36a20 20 0 0 1 34.5 0L648.24 510a158 158 0 1 1-272.48 0Z"/>',
        '<text x="84" y="64" class="wordmark">PULSE</text>',
        '</g>',
        # Editorial Blood-style stamped tagline (mirrors blood-lang.org/card.png!)
        '<text x="264" y="42" class="tagline">a</text>',
        stamp(280, 26, 98, 22, "ZERO-UNSAFE", "bs-stamp-ink", 11.5),
        '<text x="386" y="42" class="tagline">BPE tokenizer written in Blood.</text>',
        stamp(264, 54, 104, 22, "0 HOT ALLOCS", "bs-stamp-ink-2", 11.5),
        '<text x="376" y="70" class="tagline">·</text>',
        stamp(392, 54, 96, 22, "36 KB WASM", "bs-stamp-ink", 11.5),
        '<text x="496" y="70" class="tagline">·</text>',
        stamp(512, 54, 128, 22, "1,167 MB/S 16T", "bs-stamp-ink-2", 11.5),
        '<text x="648" y="70" class="tagline">·</text>',
        stamp(664, 54, 114, 22, "100% PARITY", "bs-stamp-ink", 11.5),
        # Editorial top divider
        f'<line x1="28" y1="96" x2="{W - 28}" y2="96" stroke="#242424" stroke-width="1"/>',
        # Vertical center divider between left and right columns
        '<line x1="498" y1="96" x2="498" y2="626" stroke="#1e1e1e" stroke-width="1"/>',
    ]

    # ---------------- LEFT COLUMN: Single-Thread Throughput vs tiktoken ----------------
    lx = 28
    ly = 122
    parts.append(f'<text x="{lx}" y="{ly}" class="sec">single-thread throughput vs tiktoken</text>')
    parts.append(f'<text x="{lx}" y="{ly + 16}" class="sec-sub">5 MB tokbench-corpora · median MB/s (higher is better)</text>')

    # Inline legend
    leg_y = ly + 36
    parts.append(f'<rect x="{lx}" y="{leg_y - 8}" width="12" height="8" fill="#dc1f3a"/>')
    parts.append(f'<text x="{lx + 18}" y="{leg_y}" class="legend">pulse native</text>')
    parts.append(f'<rect x="{lx + 114}" y="{leg_y - 8}" width="12" height="8" fill="#7a1b2b"/>')
    parts.append(f'<text x="{lx + 132}" y="{leg_y}" class="legend">pulse python</text>')
    parts.append(f'<rect x="{lx + 228}" y="{leg_y - 8}" width="12" height="8" fill="#353432"/>')
    parts.append(f'<text x="{lx + 246}" y="{leg_y}" class="legend">tiktoken 0.14</text>')

    bar_x = lx + 148
    bar_max_w = 212.0
    max_1t = 130.0
    row_h = 62
    for idx, (label, nat, pyv, tt, sp) in enumerate(SINGLE_THREAD):
        ry = ly + 56 + idx * row_h
        parts.append(f'<line x1="{lx}" y1="{ry - 8}" x2="480" y2="{ry - 8}" stroke="#191919" stroke-width="1"/>')
        parts.append(f'<text x="{lx}" y="{ry + 19}" class="lbl">{esc(label)}</text>')

        w_nat = max(3.0, (nat / max_1t) * bar_max_w)
        w_py = max(3.0, (pyv / max_1t) * bar_max_w)
        w_tt = max(3.0, (tt / max_1t) * bar_max_w)

        # Crimson ink bar (Blood native)
        parts.append(f'<rect x="{bar_x}" y="{ry + 1}" width="{w_nat:.1f}" height="12" fill="#dc1f3a" filter="url(#bs-bar-ink)"/>')
        parts.append(f'<text x="{bar_x + w_nat + 7:.1f}" y="{ry + 11}" class="val">{nat:.1f}</text>')
        # Dark crimson bar (Python list)
        parts.append(f'<rect x="{bar_x}" y="{ry + 16}" width="{w_py:.1f}" height="9" fill="#7a1b2b"/>')
        parts.append(f'<text x="{bar_x + w_py + 7:.1f}" y="{ry + 24}" class="val-mid">{pyv:.1f}</text>')
        # Ash bar (tiktoken)
        parts.append(f'<rect x="{bar_x}" y="{ry + 28}" width="{w_tt:.1f}" height="9" fill="#353432"/>')
        parts.append(f'<text x="{bar_x + w_tt + 7:.1f}" y="{ry + 36}" class="val-dim">{tt:.1f}</text>')

        # Stamped speedup badge
        flt = "bs-stamp-ink" if idx % 2 == 0 else "bs-stamp-ink-2"
        parts.append(stamp(432, ry + 10, 44, 20, sp, flt, 11.0))

    # ---------------- RIGHT TOP: 16-Thread Batch ----------------
    rx = 520
    ry0 = 122
    parts.append(f'<text x="{rx}" y="{ry0}" class="sec">16-thread batch (20 MB, 1,000 docs)</text>')
    parts.append(f'<text x="{rx}" y="{ry0 + 16}" class="sec-sub">real non-repetitive slices · median MB/s (higher is better)</text>')

    parts.append(f'<rect x="{rx}" y="{ry0 + 28}" width="12" height="8" fill="#dc1f3a"/>')
    parts.append(f'<text x="{rx + 18}" y="{ry0 + 36}" class="legend">pulse native MT</text>')
    parts.append(f'<rect x="{rx + 136}" y="{ry0 + 28}" width="12" height="8" fill="#353432"/>')
    parts.append(f'<text x="{rx + 154}" y="{ry0 + 36}" class="legend">tiktoken / HF tokenizers v1.0</text>')

    rb_x = rx + 96
    rb_max_w = 172.0
    max_mt = 1200.0
    for idx, (label, pmt, rmt, rname, sp) in enumerate(BATCH_16T):
        y = ry0 + 54 + idx * 45
        parts.append(f'<line x1="{rx}" y1="{y - 7}" x2="{W - 28}" y2="{y - 7}" stroke="#191919" stroke-width="1"/>')
        parts.append(f'<text x="{rx}" y="{y + 15}" class="lbl">{esc(label)}</text>')
        w_p = max(3.0, (pmt / max_mt) * rb_max_w)
        w_r = max(3.0, (rmt / max_mt) * rb_max_w)
        parts.append(f'<rect x="{rb_x}" y="{y + 1}" width="{w_p:.1f}" height="12" fill="#dc1f3a" filter="url(#bs-bar-ink)"/>')
        parts.append(f'<text x="{rb_x + w_p + 7:.1f}" y="{y + 11}" class="val">{int(pmt + 0.5):,}</text>')
        parts.append(f'<rect x="{rb_x}" y="{y + 16}" width="{w_r:.1f}" height="9" fill="#353432"/>')
        parts.append(f'<text x="{rb_x + w_r + 7:.1f}" y="{y + 24}" class="val-dim">{int(rmt + 0.5):,} ({rname})</text>')

        flt = "bs-stamp-ink-2" if idx % 2 == 0 else "bs-stamp-ink"
        parts.append(stamp(W - 76, y + 6, 48, 20, sp, flt, 11.0))

    # Horizontal divider between right top & right bottom
    parts.append(f'<line x1="512" y1="366" x2="{W - 28}" y2="366" stroke="#242424" stroke-width="1"/>')

    # ---------------- RIGHT BOTTOM: Cold-Start Vocab Load ----------------
    ry1 = 392
    parts.append(f'<text x="{rx}" y="{ry1}" class="sec">cold-start vocab load</text>')
    parts.append(f'<text x="{rx}" y="{ry1 + 16}" class="sec-sub">milliseconds from disk to ready (lower is better)</text>')

    parts.append(f'<rect x="{rx}" y="{ry1 + 28}" width="12" height="8" fill="#dc1f3a"/>')
    parts.append(f'<text x="{rx + 18}" y="{ry1 + 36}" class="legend">pulse (Blood)</text>')
    parts.append(f'<rect x="{rx + 124}" y="{ry1 + 28}" width="12" height="8" fill="#353432"/>')
    parts.append(f'<text x="{rx + 142}" y="{ry1 + 36}" class="legend">tiktoken / HF v1.0 compile</text>')

    load_max_w = 128.0
    max_ms = 340.0
    for idx, (label, pms, rms, rname, sp) in enumerate(LOAD_MS):
        y = ry1 + 54 + idx * 45
        parts.append(f'<line x1="{rx}" y1="{y - 7}" x2="{W - 28}" y2="{y - 7}" stroke="#191919" stroke-width="1"/>')
        parts.append(f'<text x="{rx}" y="{y + 15}" class="lbl">{esc(label)}</text>')
        w_p = max(4.0, (pms / max_ms) * load_max_w)
        w_r = max(4.0, (rms / max_ms) * load_max_w)
        parts.append(f'<rect x="{rb_x}" y="{y + 1}" width="{w_p:.1f}" height="11" fill="#dc1f3a" filter="url(#bs-bar-ink)"/>')
        parts.append(f'<text x="{rb_x + w_p + 7:.1f}" y="{y + 10}" class="val">{pms:.1f} ms</text>')
        parts.append(f'<rect x="{rb_x}" y="{y + 15}" width="{w_r:.1f}" height="9" fill="#353432"/>')
        parts.append(f'<text x="{rb_x + w_r + 7:.1f}" y="{y + 23}" class="val-dim">{rms:.1f} ms ({rname})</text>')

        flt = "bs-stamp-ink" if idx % 2 == 0 else "bs-stamp-ink-2"
        parts.append(stamp(W - 76, y + 6, 48, 20, sp, flt, 11.0))

    # Editorial footer rule
    parts.append(f'<line x1="28" y1="626" x2="{W - 28}" y2="626" stroke="#242424" stroke-width="1"/>')
    parts.append('<text x="28" y="649" class="foot">Ryzen 7 7735HS (16T, Linux) · Blood 0.0.19 · tiktoken 0.14 · HF 1.0</text>')
    parts.append(f'<text x="{W - 28}" y="649" text-anchor="end" class="foot">huggingface/tokbench-corpora · median MB/s · FNV-1a parity</text>')

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main():
    svg = build_svg()
    with open(OUT_SVG, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"Wrote {OUT_SVG} ({len(svg):,} bytes)")


if __name__ == "__main__":
    main()

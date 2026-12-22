#!/usr/bin/env python3
"""Build a self-contained PEP 427 platform wheel bundling libpulse.so / libpulse.dylib."""

import argparse
import base64
import hashlib
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_b64(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True, help="Path to libpulse.so or libpulse.dylib")
    ap.add_argument("--version", default="0.1.0", help="Package version (without leading v)")
    ap.add_argument("--plat", required=True, help="Wheel platform tag, e.g. manylinux_2_34_x86_64")
    ap.add_argument("--out", default="dist", help="Output directory")
    args = ap.parse_args()

    ver = args.version.lstrip("v")
    os.makedirs(args.out, exist_ok=True)
    lib_name = os.path.basename(args.lib)
    dist_info = f"pulse_tok-{ver}.dist-info"
    whl_name = f"pulse_tok-{ver}-py3-none-{args.plat}.whl"
    whl_path = os.path.join(args.out, whl_name)

    readme = open(os.path.join(ROOT, "README.md"), "rb").read()
    license_txt = open(os.path.join(ROOT, "LICENSE"), "rb").read()
    init_py = open(os.path.join(ROOT, "python", "pulse_tok", "__init__.py"), "rb").read()
    lib_bytes = open(args.lib, "rb").read()

    metadata = (
        f"Metadata-Version: 2.1\n"
        f"Name: pulse-tok\n"
        f"Version: {ver}\n"
        f"Summary: Fast, zero-unsafe Byte-Level BPE tokenizer written in Blood\n"
        f"License: MIT\n"
        f"Requires-Python: >=3.9\n"
        f"Description-Content-Type: text/markdown\n\n"
    ).encode("utf-8") + readme

    wheel_meta = (
        f"Wheel-Version: 1.0\n"
        f"Generator: pulse-build-wheel\n"
        f"Root-Is-Purelib: false\n"
        f"Tag: py3-none-{args.plat}\n"
    ).encode("utf-8")

    entries = [
        ("pulse_tok/__init__.py", init_py, 0o644),
        (f"pulse_tok/{lib_name}", lib_bytes, 0o755),
        (f"{dist_info}/METADATA", metadata, 0o644),
        (f"{dist_info}/WHEEL", wheel_meta, 0o644),
        (f"{dist_info}/LICENSE", license_txt, 0o644),
    ]

    records = []
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, data, mode in entries:
            zi = zipfile.ZipInfo(arcname)
            zi.external_attr = (mode & 0xFFFF) << 16
            zf.writestr(zi, data)
            records.append(f"{arcname},sha256={sha256_b64(data)},{len(data)}")
        rec_name = f"{dist_info}/RECORD"
        records.append(f"{rec_name},,")
        zi_rec = zipfile.ZipInfo(rec_name)
        zi_rec.external_attr = (0o644 & 0xFFFF) << 16
        zf.writestr(zi_rec, ("\n".join(records) + "\n").encode("utf-8"))

    print(f"Built {whl_path} ({os.path.getsize(whl_path):,} bytes)")


if __name__ == "__main__":
    main()

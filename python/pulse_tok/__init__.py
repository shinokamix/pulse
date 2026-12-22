"""Drop-in Python bindings for `pulse` (pure-Blood, zero-unsafe BPE tokenizer).

Usage:
    import pulse_tok as tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    ids = enc.encode_ordinary("Hello, Blood!")
    text = enc.decode(ids)
"""

from __future__ import annotations

import ctypes
import os
import urllib.request
from typing import Iterable, List, Optional

_KIND_MAP = {
    "r50k_base": 0,
    "p50k_base": 0,
    "p50k_edit": 0,
    "gpt2": 0,
    "cl100k_base": 1,
    "llama3": 1,
    "o200k_base": 2,
    "qwen2": 3,
    "qwen2.5": 3,
}

_OFFICIAL_URLS = {
    "cl100k_base": "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
    "o200k_base": "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
    "r50k_base": "https://openaipublic.blob.core.windows.net/encodings/r50k_base.tiktoken",
    "p50k_base": "https://openaipublic.blob.core.windows.net/encodings/p50k_base.tiktoken",
}

_MODEL_PREFIX_TO_ENCODING = (
    ("gpt-4o", "o200k_base"),
    ("gpt-4.1", "o200k_base"),
    ("gpt-4.5", "o200k_base"),
    ("gpt-5", "o200k_base"),
    ("o1", "o200k_base"),
    ("o3", "o200k_base"),
    ("o4", "o200k_base"),
    ("gpt-4", "cl100k_base"),
    ("gpt-3.5", "cl100k_base"),
    ("text-embedding-3", "cl100k_base"),
    ("text-embedding-ada", "cl100k_base"),
    ("gpt-2", "r50k_base"),
    ("gpt2", "r50k_base"),
)


def _find_library() -> str:
    env = os.environ.get("PULSE_LIB_PATH")
    if env and os.path.exists(env):
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(os.path.dirname(here))
    candidates = [
        os.path.join(here, "libpulse.so"),
        os.path.join(here, "libpulse.dylib"),
        os.path.join(repo_root, "libpulse.so"),
        os.path.join(repo_root, "libpulse.dylib"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Could not locate bundled libpulse.so / libpulse.dylib. "
        "Install a platform wheel from GitHub Releases or build with: "
        "blood build pulse --emit cdylib --opt 3 --lto full -o libpulse.so"
    )


def _load_cdll() -> ctypes.CDLL:
    lib = ctypes.CDLL(_find_library())
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)

    lib.pulse_load_tiktoken.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32]
    lib.pulse_load_tiktoken.restype = ctypes.c_uint64

    lib.pulse_load_hf_json.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32]
    lib.pulse_load_hf_json.restype = ctypes.c_uint64

    lib.pulse_free.argtypes = [ctypes.c_uint64]
    lib.pulse_free.restype = None

    lib.pulse_encode_ordinary.argtypes = [
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_size_t,
        c_u32_p,
        ctypes.c_size_t,
    ]
    lib.pulse_encode_ordinary.restype = ctypes.c_int64

    lib.pulse_encode_with_special.argtypes = [
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_size_t,
        c_u32_p,
        ctypes.c_size_t,
    ]
    lib.pulse_encode_with_special.restype = ctypes.c_int64

    lib.pulse_copy_last_tokens.argtypes = [ctypes.c_uint64, c_u32_p, ctypes.c_size_t]
    lib.pulse_copy_last_tokens.restype = ctypes.c_int64

    lib.pulse_count_ordinary.argtypes = [ctypes.c_uint64, ctypes.c_char_p, ctypes.c_size_t]
    lib.pulse_count_ordinary.restype = ctypes.c_int64

    lib.pulse_decode.argtypes = [
        ctypes.c_uint64,
        c_u32_p,
        ctypes.c_size_t,
        c_u8_p,
        ctypes.c_size_t,
    ]
    lib.pulse_decode.restype = ctypes.c_int64

    lib.pulse_copy_last_bytes.argtypes = [ctypes.c_uint64, c_u8_p, ctypes.c_size_t]
    lib.pulse_copy_last_bytes.restype = ctypes.c_int64

    return lib


_LIB: Optional[ctypes.CDLL] = None


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_cdll()
    return _LIB


class Encoding:
    """Drop-in tiktoken-compatible Encoding backed by Blood's `libpulse.so`."""

    def __init__(self, name: str, handle: int):
        if handle == 0:
            raise ValueError(f"Failed to load vocabulary for {name!r}")
        self.name = name
        self._handle = handle
        self._tok_cap = 4096
        self._tok_buf = (ctypes.c_uint32 * self._tok_cap)()
        self._byte_cap = 16384
        self._byte_buf = (ctypes.c_uint8 * self._byte_cap)()

    def __del__(self):
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _lib().pulse_free(h)
            except Exception:
                pass

    def _ensure_tok_buf(self, needed: int):
        if needed > self._tok_cap:
            new_cap = max(needed, self._tok_cap * 2)
            self._tok_buf = (ctypes.c_uint32 * new_cap)()
            self._tok_cap = new_cap

    def _ensure_byte_buf(self, needed: int):
        if needed > self._byte_cap:
            new_cap = max(needed, self._byte_cap * 2)
            self._byte_buf = (ctypes.c_uint8 * new_cap)()
            self._byte_cap = new_cap

    def encode_ordinary(self, text: str) -> List[int]:
        raw = text.encode("utf-8")
        return self.encode_ordinary_bytes(raw)

    def encode_ordinary_bytes(self, raw: bytes) -> List[int]:
        lib = _lib()
        n = lib.pulse_encode_ordinary(self._handle, raw, len(raw), self._tok_buf, self._tok_cap)
        if n < 0:
            needed = -n
            if needed == 1:
                raise RuntimeError("Invalid pulse tokenizer handle")
            self._ensure_tok_buf(needed)
            n = lib.pulse_copy_last_tokens(self._handle, self._tok_buf, self._tok_cap)
        return self._tok_buf[:n]

    def encode_ordinary_array(self, raw: bytes) -> memoryview:
        """Zero-copy view of token IDs (avoids Python list boxing overhead)."""
        lib = _lib()
        n = lib.pulse_encode_ordinary(self._handle, raw, len(raw), self._tok_buf, self._tok_cap)
        if n < 0:
            needed = -n
            self._ensure_tok_buf(needed)
            n = lib.pulse_copy_last_tokens(self._handle, self._tok_buf, self._tok_cap)
        return memoryview(self._tok_buf)[:n]

    def count_ordinary(self, text: str) -> int:
        raw = text.encode("utf-8")
        return int(_lib().pulse_count_ordinary(self._handle, raw, len(raw)))

    def encode(self, text: str, allowed_special: str | set[str] = "all") -> List[int]:
        raw = text.encode("utf-8")
        if allowed_special == "all" or (isinstance(allowed_special, set) and len(allowed_special) > 0):
            lib = _lib()
            n = lib.pulse_encode_with_special(self._handle, raw, len(raw), self._tok_buf, self._tok_cap)
            if n < 0:
                needed = -n
                self._ensure_tok_buf(needed)
                n = lib.pulse_copy_last_tokens(self._handle, self._tok_buf, self._tok_cap)
            return self._tok_buf[:n]
        return self.encode_ordinary_bytes(raw)

    def decode_bytes(self, tokens: Iterable[int]) -> bytes:
        tok_list = tokens if isinstance(tokens, (list, tuple)) else list(tokens)
        n_toks = len(tok_list)
        if n_toks == 0:
            return b""
        arr = (ctypes.c_uint32 * n_toks)(*tok_list)
        lib = _lib()
        n = lib.pulse_decode(self._handle, arr, n_toks, self._byte_buf, self._byte_cap)
        if n < 0:
            needed = -n
            self._ensure_byte_buf(needed)
            n = lib.pulse_copy_last_bytes(self._handle, self._byte_buf, self._byte_cap)
        return bytes(memoryview(self._byte_buf)[:n])

    def decode(self, tokens: Iterable[int], errors: str = "replace") -> str:
        return self.decode_bytes(tokens).decode("utf-8", errors=errors)


def from_tiktoken_file(path: str, name: str = "cl100k_base") -> Encoding:
    kind = _KIND_MAP.get(name)
    if kind is None:
        raise ValueError(f"Unknown encoding {name!r}; expected one of {sorted(_KIND_MAP)}")
    with open(path, "rb") as f:
        data = f.read()
    handle = _lib().pulse_load_tiktoken(data, len(data), kind)
    return Encoding(name, handle)


def from_hf_json(path: str, name: str = "qwen2.5") -> Encoding:
    kind = _KIND_MAP.get(name)
    if kind is None:
        raise ValueError(f"Unknown encoding {name!r}; expected one of {sorted(_KIND_MAP)}")
    with open(path, "rb") as f:
        data = f.read()
    handle = _lib().pulse_load_hf_json(data, len(data), kind)
    return Encoding(name, handle)


def get_encoding(name: str, cache_dir: Optional[str] = None) -> Encoding:
    if name not in _OFFICIAL_URLS:
        raise ValueError(f"Unknown OpenAI encoding {name!r}; expected one of {sorted(_OFFICIAL_URLS)}")
    here = os.path.dirname(os.path.abspath(__file__))
    local_vocab = os.path.join(os.path.dirname(os.path.dirname(here)), "bench", "vocabs", f"{name}.tiktoken")
    if os.path.exists(local_vocab):
        return from_tiktoken_file(local_vocab, name)
    cdir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "pulse_tok")
    os.makedirs(cdir, exist_ok=True)
    cached = os.path.join(cdir, f"{name}.tiktoken")
    if not os.path.exists(cached):
        urllib.request.urlretrieve(_OFFICIAL_URLS[name], cached)
    return from_tiktoken_file(cached, name)


def encoding_for_model(model_name: str, cache_dir: Optional[str] = None) -> Encoding:
    for prefix, enc_name in _MODEL_PREFIX_TO_ENCODING:
        if model_name.startswith(prefix):
            return get_encoding(enc_name, cache_dir=cache_dir)
    raise KeyError(f"Could not automatically map {model_name!r} to an encoding. Use get_encoding() or from_hf_json().")

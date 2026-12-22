"""Thread-safe, drop-in Python bindings for `pulse` (pure-Blood, zero-unsafe BPE tokenizer).

Usage:
    import pulse_tok as tiktoken
    enc = tiktoken.encoding_for_model("gpt-4o")
    ids = enc.encode("hello world")
    assert enc.decode(ids) == "hello world"
"""

from __future__ import annotations

import array
import ctypes
import hashlib
import os
import re
import tempfile
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Collection, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple, Union

_STATUS_OK = 0
_STATUS_INVALID_HANDLE = -1
_STATUS_BUFFER_TOO_SMALL = -2
_STATUS_INVALID_ARG = -3

_KIND_MAP: Dict[str, int] = {
    "r50k_base": 0,
    "p50k_base": 0,
    "gpt2": 0,
    "cl100k_base": 1,
    "o200k_base": 2,
    "qwen2": 3,
    "qwen2.5": 3,
    "llama3": 4,
    "p50k_edit": 5,
}

# Official OpenAI .tiktoken URLs and pinned SHA-256 digests (same as tiktoken_ext.openai_public).
_OFFICIAL_VOCABS: Dict[str, Tuple[str, str, Dict[str, int], int]] = {
    "cl100k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
        "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
        {
            "<|endoftext|>": 100257,
            "<|fim_prefix|>": 100258,
            "<|fim_middle|>": 100259,
            "<|fim_suffix|>": 100260,
            "<|endofprompt|>": 100276,
        },
        100257,
    ),
    "o200k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
        "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
        {
            "<|endoftext|>": 199999,
            "<|endofprompt|>": 200018,
        },
        199999,
    ),
    "r50k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/r50k_base.tiktoken",
        "306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930",
        {"<|endoftext|>": 50256},
        50256,
    ),
    "p50k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/p50k_base.tiktoken",
        "94b5ca7dff4d00767bc256fdd1b27e5b17361d7b8a5f968547f9f23eb70d2069",
        {"<|endoftext|>": 50256},
        50256,
    ),
    "p50k_edit": (
        "https://openaipublic.blob.core.windows.net/encodings/p50k_base.tiktoken",
        "94b5ca7dff4d00767bc256fdd1b27e5b17361d7b8a5f968547f9f23eb70d2069",
        {
            "<|endoftext|>": 50256,
            "<|fim_prefix|>": 50281,
            "<|fim_middle|>": 50282,
            "<|fim_suffix|>": 50283,
        },
        50256,
    ),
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
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)

    lib.pulse_load_tiktoken.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    lib.pulse_load_tiktoken.restype = ctypes.c_uint64

    lib.pulse_load_hf_json.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    lib.pulse_load_hf_json.restype = ctypes.c_uint64

    lib.pulse_free.argtypes = [ctypes.c_uint64]
    lib.pulse_free.restype = None

    lib.pulse_n_vocab.argtypes = [ctypes.c_uint64]
    lib.pulse_n_vocab.restype = ctypes.c_int64

    lib.pulse_clear_cache.argtypes = [ctypes.c_uint64]
    lib.pulse_clear_cache.restype = ctypes.c_int32

    lib.pulse_encode_ordinary.argtypes = [
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_size_t,
        c_u32_p,
        ctypes.c_size_t,
        c_u64_p,
        ctypes.c_size_t,
    ]
    lib.pulse_encode_ordinary.restype = ctypes.c_int32

    lib.pulse_encode_with_special.argtypes = [
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_size_t,
        c_u32_p,
        ctypes.c_size_t,
        c_u64_p,
        ctypes.c_size_t,
    ]
    lib.pulse_encode_with_special.restype = ctypes.c_int32

    lib.pulse_copy_last_tokens.argtypes = [
        ctypes.c_uint64,
        c_u32_p,
        ctypes.c_size_t,
        c_u64_p,
        ctypes.c_size_t,
    ]
    lib.pulse_copy_last_tokens.restype = ctypes.c_int32

    lib.pulse_count_ordinary.argtypes = [
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_size_t,
        c_u64_p,
        ctypes.c_size_t,
    ]
    lib.pulse_count_ordinary.restype = ctypes.c_int32

    lib.pulse_decode.argtypes = [
        ctypes.c_uint64,
        c_u32_p,
        ctypes.c_size_t,
        c_u8_p,
        ctypes.c_size_t,
        c_u64_p,
        ctypes.c_size_t,
    ]
    lib.pulse_decode.restype = ctypes.c_int32

    lib.pulse_copy_last_bytes.argtypes = [
        ctypes.c_uint64,
        c_u8_p,
        ctypes.c_size_t,
        c_u64_p,
        ctypes.c_size_t,
    ]
    lib.pulse_copy_last_bytes.restype = ctypes.c_int32

    return lib


_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        with _LIB_LOCK:
            if _LIB is None:
                _LIB = _load_cdll()
    return _LIB


def _bytes_ptr(buf: Union[bytes, bytearray, memoryview]) -> Tuple[int, int, object]:
    """Extracts a C pointer and byte length from any contiguous bytes-like object."""
    if isinstance(buf, bytes):
        if len(buf) == 0:
            return 0, 0, buf
        return ctypes.cast(ctypes.c_char_p(buf), ctypes.c_void_p).value or 0, len(buf), buf
    mv = memoryview(buf).cast("B")
    if len(mv) == 0:
        return 0, 0, mv
    if mv.readonly or not mv.c_contiguous:
        b = mv.tobytes()
        return ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p).value or 0, len(b), b
    arr = (ctypes.c_uint8 * len(mv)).from_buffer(mv)
    return ctypes.addressof(arr), len(mv), arr


def _check_status(status: int, op: str) -> None:
    if status == _STATUS_OK:
        return
    if status == _STATUS_INVALID_HANDLE:
        raise RuntimeError(f"{op}: invalid, freed, or busy pulse handle")
    if status == _STATUS_INVALID_ARG:
        raise ValueError(f"{op}: invalid FFI argument")
    raise RuntimeError(f"{op}: unexpected FFI status {status}")


class Encoding:
    """Thread-safe, drop-in tiktoken-compatible Encoding backed by Blood's `libpulse.so`."""

    def __init__(
        self,
        name: str,
        handle: int,
        special_tokens: Optional[Dict[str, int]] = None,
        eot_token: Optional[int] = None,
    ):
        if handle == 0:
            raise ValueError(f"Failed to load vocabulary for {name!r}")
        self.name = name
        self._handle = handle
        self._lock = threading.Lock()
        self._special_tokens: Dict[str, int] = dict(special_tokens or {})
        self._eot_token = eot_token
        self._tok_cap = 4096
        self._tok_buf = (ctypes.c_uint32 * self._tok_cap)()
        self._byte_cap = 16384
        self._byte_buf = (ctypes.c_uint8 * self._byte_cap)()
        self._out_len = (ctypes.c_uint64 * 1)()

    def __del__(self):
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _lib().pulse_free(h)
            except Exception:
                pass

    @property
    def n_vocab(self) -> int:
        with self._lock:
            n = int(_lib().pulse_n_vocab(self._handle))
        if n < 0:
            raise RuntimeError("Invalid pulse tokenizer handle")
        return n

    @property
    def eot_token(self) -> Optional[int]:
        return self._eot_token

    @property
    def special_tokens_set(self) -> Set[str]:
        return set(self._special_tokens.keys())

    def clear_cache(self) -> None:
        """Clears the internal L2 pre-token cache (useful for cold-cache benchmarks)."""
        with self._lock:
            st = _lib().pulse_clear_cache(self._handle)
            _check_status(st, "pulse_clear_cache")

    def _ensure_tok_buf(self, needed: int) -> None:
        if needed > self._tok_cap:
            new_cap = max(needed, self._tok_cap * 2)
            self._tok_buf = (ctypes.c_uint32 * new_cap)()
            self._tok_cap = new_cap

    def _ensure_byte_buf(self, needed: int) -> None:
        if needed > self._byte_cap:
            new_cap = max(needed, self._byte_cap * 2)
            self._byte_buf = (ctypes.c_uint8 * new_cap)()
            self._byte_cap = new_cap

    def _encode_raw_locked(self, raw: Union[bytes, bytearray, memoryview], with_special: bool) -> int:
        lib = _lib()
        ptr, length, _keep = _bytes_ptr(raw)
        fn = lib.pulse_encode_with_special if with_special else lib.pulse_encode_ordinary
        st = fn(self._handle, ptr, length, self._tok_buf, self._tok_cap, self._out_len, 1)
        if st == _STATUS_BUFFER_TOO_SMALL:
            needed = int(self._out_len[0])
            self._ensure_tok_buf(needed)
            st = lib.pulse_copy_last_tokens(self._handle, self._tok_buf, self._tok_cap, self._out_len, 1)
        _check_status(st, "pulse_encode")
        return int(self._out_len[0])

    def encode_ordinary(self, text: str) -> List[int]:
        raw = text.encode("utf-8")
        return self.encode_ordinary_bytes(raw)

    def encode_ordinary_bytes(self, raw: Union[bytes, bytearray, memoryview]) -> List[int]:
        with self._lock:
            n = self._encode_raw_locked(raw, with_special=False)
            return self._tok_buf[:n]

    def encode_ordinary_array(self, raw: Union[bytes, bytearray, memoryview]) -> array.array:
        """Returns a copy-safe `array.array('I')` of uint32 token IDs (avoids Python int boxing)."""
        with self._lock:
            n = self._encode_raw_locked(raw, with_special=False)
            out = array.array("I")
            out.frombytes(memoryview(self._tok_buf).cast("B")[: n * 4])
            return out

    def count_ordinary(self, text: str) -> int:
        raw = text.encode("utf-8")
        return self.count_ordinary_bytes(raw)

    def count_ordinary_bytes(self, raw: Union[bytes, bytearray, memoryview]) -> int:
        with self._lock:
            ptr, length, _keep = _bytes_ptr(raw)
            st = _lib().pulse_count_ordinary(self._handle, ptr, length, self._out_len, 1)
            _check_status(st, "pulse_count_ordinary")
            return int(self._out_len[0])

    def encode(
        self,
        text: str,
        *,
        allowed_special: Union[Literal["all"], Collection[str]] = set(),
        disallowed_special: Union[Literal["all"], Collection[str]] = "all",
    ) -> List[int]:
        """Encodes `text` following OpenAI `tiktoken`'s `allowed_special` / `disallowed_special` contract."""
        if allowed_special == "all":
            allowed: Set[str] = set(self._special_tokens.keys())
        else:
            allowed = set(allowed_special)

        if disallowed_special == "all":
            disallowed = set(self._special_tokens.keys()) - allowed
        else:
            disallowed = set(disallowed_special)

        if disallowed:
            pattern = "|".join(re.escape(s) for s in sorted(disallowed, key=len, reverse=True))
            m = re.search(pattern, text)
            if m:
                raise ValueError(
                    f"Encountered text corresponding to disallowed special token {m.group(0)!r}.\n"
                    "If you want this text to be encoded as a special token, pass it to `allowed_special`, "
                    "e.g. `allowed_special={...}` or `allowed_special='all'`.\n"
                    "If you want this text to be encoded as normal text, disable the check by passing "
                    "`disallowed_special=()`."
                )

        if not allowed or not self._special_tokens:
            return self.encode_ordinary(text)

        # Fast path: all configured special tokens are allowed -> handle entirely inside Blood FFI.
        if allowed >= set(self._special_tokens.keys()):
            raw = text.encode("utf-8")
            with self._lock:
                n = self._encode_raw_locked(raw, with_special=True)
                return self._tok_buf[:n]

        # Subset of special tokens allowed -> split longest-match in Python, encode spans in Blood.
        active = sorted((s for s in allowed if s in self._special_tokens), key=len, reverse=True)
        if not active:
            return self.encode_ordinary(text)
        pat = re.compile("|".join(re.escape(s) for s in active))
        out: List[int] = []
        pos = 0
        for m in pat.finditer(text):
            if m.start() > pos:
                out.extend(self.encode_ordinary(text[pos : m.start()]))
            out.append(self._special_tokens[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self.encode_ordinary(text[pos:]))
        return out

    def encode_ordinary_batch(self, texts: Sequence[str], *, num_threads: int = 8) -> List[List[int]]:
        if num_threads <= 1 or len(texts) <= 1:
            return [self.encode_ordinary(t) for t in texts]
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            return list(pool.map(self.encode_ordinary, texts))

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        num_threads: int = 8,
        allowed_special: Union[Literal["all"], Collection[str]] = set(),
        disallowed_special: Union[Literal["all"], Collection[str]] = "all",
    ) -> List[List[int]]:
        if num_threads <= 1 or len(texts) <= 1:
            return [
                self.encode(t, allowed_special=allowed_special, disallowed_special=disallowed_special)
                for t in texts
            ]
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            return list(
                pool.map(
                    lambda t: self.encode(
                        t, allowed_special=allowed_special, disallowed_special=disallowed_special
                    ),
                    texts,
                )
            )

    def decode_bytes(self, tokens: Iterable[int]) -> bytes:
        tok_list = tokens if isinstance(tokens, (list, tuple)) else list(tokens)
        n_toks = len(tok_list)
        if n_toks == 0:
            return b""
        for t in tok_list:
            if t < 0 or t > 0xFFFF_FFFF:
                raise ValueError(f"Token ID out of uint32 range: {t}")
        arr = (ctypes.c_uint32 * n_toks)(*tok_list)
        with self._lock:
            lib = _lib()
            st = lib.pulse_decode(self._handle, arr, n_toks, self._byte_buf, self._byte_cap, self._out_len, 1)
            if st == _STATUS_BUFFER_TOO_SMALL:
                needed = int(self._out_len[0])
                self._ensure_byte_buf(needed)
                st = lib.pulse_copy_last_bytes(self._handle, self._byte_buf, self._byte_cap, self._out_len, 1)
            _check_status(st, "pulse_decode")
            n = int(self._out_len[0])
            return bytes(memoryview(self._byte_buf)[:n])

    def decode(self, tokens: Iterable[int], errors: str = "replace") -> str:
        return self.decode_bytes(tokens).decode("utf-8", errors=errors)

    def decode_batch(
        self, batch: Sequence[Iterable[int]], *, errors: str = "replace", num_threads: int = 8
    ) -> List[str]:
        if num_threads <= 1 or len(batch) <= 1:
            return [self.decode(toks, errors=errors) for toks in batch]
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            return list(pool.map(lambda toks: self.decode(toks, errors=errors), batch))


def _download_verified(url: str, expected_sha256: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(dest), prefix=".tmp_vocab_")
    try:
        with os.fdopen(fd, "wb") as out_f, urllib.request.urlopen(url, timeout=60) as resp:
            h = hashlib.sha256()
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                h.update(chunk)
                out_f.write(chunk)
        actual = h.hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}")
        os.replace(tmp_path, dest)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def from_tiktoken_file(path: str, name: str = "cl100k_base") -> Encoding:
    kind = _KIND_MAP.get(name)
    if kind is None:
        raise ValueError(f"Unknown encoding {name!r}; expected one of {sorted(_KIND_MAP)}")
    with open(path, "rb") as f:
        data = f.read()
    ptr, length, _keep = _bytes_ptr(data)
    handle = _lib().pulse_load_tiktoken(ptr, length, kind)
    meta = _OFFICIAL_VOCABS.get(name)
    specials = meta[2] if meta else {}
    eot = meta[3] if meta else None
    return Encoding(name, handle, special_tokens=specials, eot_token=eot)


def from_hf_json(path: str, name: str = "qwen2.5") -> Encoding:
    kind = _KIND_MAP.get(name)
    if kind is None:
        raise ValueError(f"Unknown encoding {name!r}; expected one of {sorted(_KIND_MAP)}")
    with open(path, "rb") as f:
        data = f.read()
    ptr, length, _keep = _bytes_ptr(data)
    handle = _lib().pulse_load_hf_json(ptr, length, kind)
    # Extract special tokens metadata for `allowed_special` / `disallowed_special` parity
    import json

    specials: Dict[str, int] = {}
    try:
        parsed = json.loads(data)
        for tok in parsed.get("added_tokens", []):
            if tok.get("special") and "content" in tok and "id" in tok:
                specials[tok["content"]] = int(tok["id"])
    except Exception:
        pass
    eot = specials.get("<|endoftext|>")
    return Encoding(name, handle, special_tokens=specials, eot_token=eot)


def get_encoding(name: str, cache_dir: Optional[str] = None) -> Encoding:
    meta = _OFFICIAL_VOCABS.get(name)
    if meta is None:
        raise ValueError(f"Unknown OpenAI encoding {name!r}; expected one of {sorted(_OFFICIAL_VOCABS)}")
    url, expected_sha, _, _ = meta
    here = os.path.dirname(os.path.abspath(__file__))
    local_vocab = os.path.join(os.path.dirname(os.path.dirname(here)), "bench", "vocabs", f"{name}.tiktoken")
    if os.path.exists(local_vocab):
        return from_tiktoken_file(local_vocab, name)
    cdir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "pulse_tok")
    cached = os.path.join(cdir, f"{name}.tiktoken")
    if not os.path.exists(cached):
        _download_verified(url, expected_sha, cached)
    return from_tiktoken_file(cached, name)


def encoding_for_model(model_name: str, cache_dir: Optional[str] = None) -> Encoding:
    for prefix, enc_name in _MODEL_PREFIX_TO_ENCODING:
        if model_name.startswith(prefix):
            return get_encoding(enc_name, cache_dir=cache_dir)
    raise KeyError(
        f"Could not automatically map {model_name!r} to an encoding. "
        "Use get_encoding() or from_hf_json()."
    )

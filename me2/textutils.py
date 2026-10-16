"""Shared text utilities (pure python, unit-testable without models)."""

from __future__ import annotations

import re
import json
import unicodedata
from typing import Iterator, Tuple, Any, Optional


_WS = re.compile(r"\s+")


def normalize_title(title: str) -> str:
    """Normalise a Wikipedia title/URL slug for O3 mapping.

    Rule set (fixed, documented): unicode NFKC, casefold, underscores -> spaces,
    collapse whitespace. The same function is applied on BOTH sides (Wikidata
    labels/aliases and KB page titles) so the mapping is a pure string join.
    """
    if not title:
        return ""
    t = unicodedata.normalize("NFKC", title)
    t = t.replace("_", " ")
    t = _WS.sub(" ", t).strip().casefold()
    return t


def title_from_wiki_url(url: str) -> str:
    """Extract the article title from a /wiki/<slug> URL (percent-decoded)."""
    if not url:
        return ""
    marker = "/wiki/"
    i = url.find(marker)
    if i < 0:
        return ""
    slug = url[i + len(marker):].split("#")[0].split("?")[0]
    from urllib.parse import unquote
    return unquote(slug).replace("_", " ")


def chunk_text(text: str, max_chars: int, stride: int) -> Iterator[Tuple[int, str]]:
    """Split a long section into overlapping chunks: yields (chunk_id, text).

    Used by O2 (kb_loader) so dense retrieval operates on ~1000-char passages
    instead of whole sections.
    """
    text = (text or "").strip()
    if not text:
        return
    if len(text) <= max_chars:
        yield 0, text
        return
    step = max(1, stride)
    cid = 0
    start = 0
    while start < len(text):
        piece = text[start:start + max_chars]
        yield cid, piece
        if start + max_chars >= len(text):
            return
        cid += 1
        start += step


def _read_json_string(read_char) -> str:
    """Read a JSON string value char-by-char via ``read_char``; escapes handled."""
    out = []
    while True:
        ch = read_char()
        if not ch:
            raise ValueError("unterminated string")
        if ch == '"':
            return json.loads('"' + "".join(out) + '"')
        if ch == "\\":  # a single backslash character opens an escape sequence
            esc = read_char()
            if not esc:
                raise ValueError("unterminated escape")
            out.append(ch)
            out.append(esc)
        else:
            out.append(ch)


def _raw_decode_stream(f, dec: json.JSONDecoder, first_char: str, extra: str = "",
                       budget: int = 64 << 20) -> Tuple[Any, str]:
    """Decode one JSON value from the stream, buffering until it completes.

    ``extra`` is any text already read past ``first_char`` (a caller's pushback
    buffer); it is consumed BEFORE further file reads so no characters are
    lost or duplicated. Returns (value, unconsumed) where ``unconsumed`` is
    trailing text buffered past the end of the value.
    """
    buf = first_char + extra
    while True:
        try:
            val, idx = dec.raw_decode(buf)
            return val, buf[idx:]
        except json.JSONDecodeError:
            chunk = f.read(1 << 20)
            if not chunk:
                raise
            buf += chunk
            if len(buf) > budget:
                raise ValueError("JSON value exceeds buffer budget")


def iter_kb_json(path: str) -> Iterator[Tuple[str, dict]]:
    """Stream (url, entry) pairs from the E-VQA KB json (memory-bounded).

    Grammar handled: ``{ "key": <object>, ... }`` — exactly the KB layout.
    Chars decoded past a value's end are pushed back via a pending buffer so
    no entry is ever lost or duplicated.
    """
    dec = json.JSONDecoder()
    with open(path, "r", encoding="utf-8") as f:
        pending = ""

        def next_char():
            nonlocal pending
            if pending:
                ch, pending = pending[0], pending[1:]
                return ch
            return f.read(1)

        # expect '{'
        while True:
            ch = next_char()
            if ch == "{":
                break
            if not ch:
                return
            if not ch.isspace():
                raise ValueError("expected '{' at top level")
        while True:
            # next structural char, skipping whitespace and commas
            while True:
                ch = next_char()
                if not ch:
                    return
                if ch.isspace() or ch == ",":
                    continue
                break
            if ch == "}":
                return
            if ch != '"':
                raise ValueError(f"expected key, got {ch!r}")
            key = _read_json_string(next_char)
            # expect ':' (skip whitespace)
            while True:
                ch = next_char()
                if ch == ":":
                    break
                if not ch.isspace():
                    raise ValueError(f"expected ':', got {ch!r}")
            # first char of the value (skip whitespace)
            while True:
                ch = next_char()
                if not ch.isspace():
                    break
            val, pending = _raw_decode_stream(f, dec, ch, pending)
            if not isinstance(val, dict):
                val = {"_raw": val}
            yield key, val

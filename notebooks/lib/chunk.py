import re

import httpx
import numpy as np

SENTENCE_END = re.compile(r"(?<=[.;:])\s+(?=[A-Z(])")


def approx_tokens(text: str) -> int:
    return len(text) // 4


def context_prefix(row: dict) -> str:
    parts = [row["doc"]] + list(row.get("path") or []) + ([row["heading"]] if row.get("heading") else [])
    return " > ".join(p for p in parts if p)


def split_text(text: str, max_tokens: int) -> list[str]:
    units = []
    for para in [p.strip() for p in re.split(r"\n+", text) if p.strip()]:
        if approx_tokens(para) <= max_tokens:
            units.append(para)
        else:
            units += [s.strip() for s in SENTENCE_END.split(para) if s.strip()]

    pieces, buf = [], []
    for u in units:
        if buf and approx_tokens("\n".join(buf + [u])) > max_tokens:
            pieces.append("\n".join(buf))
            buf = []
        buf.append(u)
    if buf:
        pieces.append("\n".join(buf))
    return pieces


def make_chunks(sections: list[dict], max_tokens: int = 800) -> list[dict]:
    chunks = []
    for s in sections:
        prefix = context_prefix(s)
        pieces = split_text(s["text"], max_tokens)
        for i, piece in enumerate(pieces):
            chunks.append({
                "chunk_id": f"{s['doc']}:{s.get('version') or 'na'}:{s['section_index']}:{i}",
                "source": s["source"],
                "doc": s["doc"],
                "version": s.get("version"),
                "heading": s.get("heading"),
                "path": s.get("path") or [],
                "context_prefix": prefix + (f" (part {i + 1}/{len(pieces)})" if len(pieces) > 1 else ""),
                "text": piece,
                "approx_tokens": approx_tokens(piece),
                "url": s.get("url"),
                "licence": s.get("licence"),
            })
    return chunks


def embed(texts: list[str], url: str, model: str = "embed", batch: int = 32,
          instruct: str | None = None) -> np.ndarray:
    if instruct:
        texts = [instruct + t for t in texts]
    out = []
    with httpx.Client(timeout=300) as client:
        for i in range(0, len(texts), batch):
            r = client.post(url, json={"model": model, "input": texts[i:i + batch]})
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            out += [d["embedding"] for d in data]
    v = np.asarray(out, dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)
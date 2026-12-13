import re

import httpx
import numpy as np
from rank_bm25 import BM25Okapi

from lib.chunk import embed

TOKEN = re.compile(r"[a-z0-9]+(?:\([a-z0-9]+\))*")  # keeps "192(2)", "18a"
DEF_SECTION = re.compile(r"dictionary|definition|meaning of", re.I)
DEF_LINE = re.compile(r"^\s*\(?([a-z][a-z \-]{2,40}?)\)?\s+(means|includes)\b", re.I)


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def assign_validity(chunks: list[dict]) -> None:
    versions: dict[str, set] = {}
    for c in chunks:
        if c.get("version"):
            versions.setdefault(c["doc"], set()).add(c["version"])
    for c in chunks:
        vs = sorted(versions.get(c["doc"], []))
        if c.get("version") in vs:
            i = vs.index(c["version"])
            c["valid_from"], c["valid_to"] = c["version"], (vs[i + 1] if i + 1 < len(vs) else None)
        else:
            c["valid_from"] = c["valid_to"] = None


def extract_definitions(chunks: list[dict]) -> dict[str, list[tuple]]:
    defs: dict[str, list[tuple]] = {}
    for c in chunks:
        if c["source"] != "legislation" or not DEF_SECTION.search(c["context_prefix"]):
            continue
        for line in c["text"].splitlines():
            if m := DEF_LINE.match(line):
                entry = (c.get("valid_from"), c.get("valid_to"), line.strip())
                defs.setdefault(m.group(1).lower().strip(), [])
                if entry not in defs[m.group(1).lower().strip()]:
                    defs[m.group(1).lower().strip()].append(entry)
    return defs


def _in_force(valid_from, valid_to, on_date) -> bool:
    return on_date is None or ((valid_from is None or valid_from <= on_date) and (valid_to is None or on_date < valid_to))


class Retriever:
    def __init__(self, chunks, emb, embed_url, rerank_url, query_instruct="",
                 threshold=1, candidates=30, keep=5):
        self.chunks, self.emb = chunks, emb
        self.embed_url, self.rerank_url, self.instruct = embed_url, rerank_url, query_instruct
        self.threshold, self.candidates, self.keep = threshold, candidates, keep

        assign_validity(chunks)
        self.bm25 = BM25Okapi([tokenize(c["context_prefix"] + " " + c["text"]) for c in chunks])
        self.definitions = extract_definitions(chunks)
        self._from = [c["valid_from"] for c in chunks]
        self._to = [c["valid_to"] for c in chunks]

    def in_force(self, on_date: str | None) -> np.ndarray:
        return np.array([_in_force(f, t, on_date) for f, t in zip(self._from, self._to)])

    def hybrid(self, question: str, on_date: str | None = None) -> list[int]:
        mask = self.in_force(on_date)
        dense = self.emb @ embed([question], self.embed_url, instruct=self.instruct)[0]
        sparse = self.bm25.get_scores(tokenize(question))
        dense[~mask] = -np.inf
        sparse[~mask] = -np.inf

        fused: dict[int, float] = {}
        for scores in (dense, sparse):
            for rank, i in enumerate(np.argsort(-scores)[:100]):
                if np.isfinite(scores[i]) and (scores is dense or scores[i] > 0):
                    fused[int(i)] = fused.get(int(i), 0.0) + 1 / (60 + rank)
        return sorted(fused, key=fused.get, reverse=True)[: self.candidates]

    def rerank(self, question: str, idxs: list[int]) -> list[dict]:
        if not idxs:
            return []
        docs = [f"{self.chunks[i]['context_prefix']}\n{self.chunks[i]['text']}" for i in idxs]
        r = httpx.post(self.rerank_url, json={"model": "rerank", "query": question, "documents": docs}, timeout=120)
        r.raise_for_status()
        results = sorted(r.json()["results"], key=lambda x: -x["relevance_score"])[: self.keep]
        return [{**self.chunks[idxs[x["index"]]], "rerank": float(x["relevance_score"])} for x in results]

    def definitions_for(self, hits: list[dict], on_date: str | None = None, limit: int = 5) -> list[str]:
        text = " ".join(h["text"].lower() for h in hits)
        out = []
        for term in sorted(self.definitions, key=len, reverse=True):
            if len(out) >= limit or not re.search(rf"\b{re.escape(term)}\b", text):
                continue
            current = [d for f, t, d in self.definitions[term] if _in_force(f, t, on_date)]
            if current:
                out.append(current[-1])
        return out

    def should_escalate(self, hits: list[dict]) -> bool:
        return not hits or hits[0]["rerank"] < self.threshold

    def retrieve(self, question: str, on_date: str | None = None) -> dict:
        hits = self.rerank(question, self.hybrid(question, on_date))
        return {
            "hits": hits,
            "definitions": self.definitions_for(hits, on_date) if hits else [],
            "top_score": hits[0]["rerank"] if hits else None,
            "escalate": self.should_escalate(hits),
        }
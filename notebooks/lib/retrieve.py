import re
import warnings
from pathlib import Path

import httpx
import numpy as np
from rank_bm25 import BM25Okapi

from lib.chunk import embed
from lib.parse import _local, parse_xml, xml_element_lines, xml_text

TOKEN = re.compile(r"[a-z0-9]+(?:\([a-z0-9]+\))*")
LEGISLATION_DIR = Path(__file__).resolve().parents[2] / "sources" / "raw" / "legislation"
DEFINES = re.compile(r"\b(means|includes|does not include|has the meaning)\b", re.I)
MAX_REFS, MAX_REF_CHARS = 3, 1500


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


def _clean_term(text: str) -> str:
    return " ".join(text.split()).strip(" \"'“”‘’*,.;:—–-").lower()


def _render(el) -> str:
    return "\n".join(re.sub(r"^#+\s+", "", l) for l in xml_element_lines(el) if l.strip())


def _ancestor(el, tag):
    return next((a for a in el.iterancestors() if _local(a) == tag), None)


def _location(el) -> tuple[str, bool]:
    sched = _ancestor(el, "schedule")
    if sched is not None:
        no = xml_text(sched.find("no")) if sched.find("no") is not None else "schedule"
        heading = xml_text(sched.find("heading")) if sched.find("heading") is not None else ""
        return no.replace("Schedule", "sch"), heading.lower() == "dictionary"
    clause = _ancestor(el, "clause")
    no = clause.find("no") if clause is not None else None
    return (f"s {xml_text(no)}" if no is not None else ""), False


def _defterms(d) -> list:
    return [t for t in d.iter("defterm") if t.get("type") != "mention" and _ancestor(t, "historynote") is None]


def _expand(d, term: str, ids: dict, hops: int = 2) -> str:
    body = _render(d)
    terms = _defterms(d)
    after_term = body.split(xml_text(terms[0]), 1)[-1] if terms else body
    if hops and not DEFINES.search(after_term):
        refs = []
        for r in d.iter("intref"):
            rid = r.get("refid") or ""
            if rid.startswith("sec.") and _ancestor(r, "historynote") is None and rid not in refs:
                refs.append(rid)
        refs = [r for r in refs if not any(o.startswith(r + "-") for o in refs)]
        for rid in refs[:MAX_REFS]:
            text = _resolve(rid, term, ids, hops - 1)
            if text:
                body += f"\n→ {text}"
    return body


def _resolve(ref_id: str, term: str, ids: dict, hops: int) -> str | None:
    target = ids.get(ref_id)
    if target is None:
        return None
    clause = target if _local(target) == "clause" else _ancestor(target, "clause")
    label = ""
    if clause is not None:
        label = " ".join(xml_text(x) for x in (clause.find("no"), clause.find("heading")) if x is not None)
    for d in target.iter("definition"):
        terms = _defterms(d)
        if terms and _clean_term(xml_text(terms[0])) == term:
            text = f"{label}\n{_expand(d, term, ids, hops)}".strip()
            break
    else:
        text = _render(target)
        if clause is not None and clause is not target:
            text = f"{label}\n{text}"
    return text if len(text) <= MAX_REF_CHARS else text[:MAX_REF_CHARS].rsplit(" ", 1)[0] + " …"


def definitions_from_xml(path: Path) -> dict[str, tuple[int, str]]:
    root = parse_xml(path)
    is_act = _local(root) == "act"
    ids = {e.get("id"): e for e in root.iter() if isinstance(e.tag, str) and e.get("id")}
    found: dict[str, tuple[int, str]] = {}

    for d in root.iter("definition"):
        terms = _defterms(d)
        if not terms:
            continue
        term = _clean_term(xml_text(terms[0]))
        where, is_dictionary = _location(d)
        rank = (3 if is_act else 2) if is_dictionary else (1 if where.startswith("s ") else 0)
        text = f"[{path.stem.split('_')[0]} {where}] {_expand(d, term, ids)}".replace(" ]", "]")

        entries = [(term, rank)] + [(_clean_term(xml_text(t)), rank - 0.5) for t in terms[1:]]
        for t, r in entries:
            if not t:
                continue
            if t not in found or r > found[t][0]:
                found[t] = (r, text)
            elif r == found[t][0] and text not in found[t][1]:
                found[t] = (r, found[t][1] + "\n" + text)
    return found


def _xml_for(doc: str, version: str | None, raw_dir: Path) -> Path | None:
    p = raw_dir / f"{doc}_{version}.xml"
    if version and p.exists():
        return p
    current = sorted(raw_dir.glob(f"{doc}_current_*.xml"))
    return current[-1] if current else None


def extract_definitions(chunks: list[dict], raw_dir: Path = LEGISLATION_DIR) -> dict[str, list[tuple]]:
    validity = {}
    for c in chunks:
        if c["source"] == "legislation":
            validity[(c["doc"], c.get("version"))] = (c.get("valid_from"), c.get("valid_to"))

    per_doc: dict[tuple[str, str], list[tuple]] = {}
    for (doc, version), (vf, vt) in sorted(validity.items(), key=lambda kv: (kv[0][0], kv[1][0] or "")):
        path = _xml_for(doc, version, raw_dir)
        if path is None:
            warnings.warn(f"No XML for {doc} {version} in {raw_dir}; skipping its definitions")
            continue
        for term, (rank, text) in definitions_from_xml(path).items():
            runs = per_doc.setdefault((term, doc), [])
            if runs and runs[-1][3] == text and runs[-1][1] == vf:
                runs[-1] = (runs[-1][0], vt, rank, text)
            else:
                runs.append((vf, vt, rank, text))

    defs: dict[str, list[tuple]] = {}
    for (term, _), runs in per_doc.items():
        defs.setdefault(term, []).extend(runs)
    return {
        term: [(f, t, text) for f, t, _, text in sorted(runs, key=lambda r: (r[2], r[0] or ""))]
        for term, runs in sorted(defs.items())
    }


def _in_force(valid_from, valid_to, on_date) -> bool:
    return on_date is None or ((valid_from is None or valid_from <= on_date) and (valid_to is None or on_date < valid_to))


class Retriever:
    def __init__(self, chunks, emb, embed_url, rerank_url, query_instruct="",
                 threshold=0.3, candidates=60, keep=5):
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

        n_dense = self.candidates * 2 // 3
        out = [int(i) for i in np.argsort(-dense)[:n_dense] if np.isfinite(dense[i])]
        seen = set(out)
        for i in np.argsort(-sparse)[: self.candidates - n_dense]:
            if np.isfinite(sparse[i]) and sparse[i] > 0 and int(i) not in seen:
                out.append(int(i))
        return out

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

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import hashlib
    import json
    import re
    from datetime import date
    from pathlib import Path

    import litellm
    import marimo as mo
    import numpy as np
    import pandas as pd

    from lib.chunk import embed, make_chunks
    from lib.retrieve import Retriever

    SECTIONS = Path("sources/parsed/sections.jsonl")
    BUILD = Path("builds") / f"build-{date.today().isoformat()}"
    BUILD.mkdir(parents=True, exist_ok=True)
    TODAY = date.today().isoformat()

    EMBED_URL = "http://localhost:8081/v1/embeddings"
    RERANK_URL = "http://localhost:8082/v1/rerank"
    LLM_BASE = "http://localhost:8080/v1"
    LLM_MODEL = "openai/generator"
    MAX_TOKENS = 800
    THRESHOLD = 0.88
    QUERY_INSTRUCT = (
        "Instruct: Given a question about Queensland residential tenancy law, "
        "retrieve passages that answer it\nQuery: "
    )
    QSTARS = "I couldn't find a reliable answer in the sources. Call QSTARS (free tenant advice) on 1300 744 263."
    return (
        BUILD,
        EMBED_URL,
        LLM_BASE,
        LLM_MODEL,
        MAX_TOKENS,
        QSTARS,
        QUERY_INSTRUCT,
        RERANK_URL,
        Retriever,
        SECTIONS,
        THRESHOLD,
        TODAY,
        embed,
        hashlib,
        json,
        litellm,
        make_chunks,
        mo,
        np,
        pd,
        re,
    )


@app.cell
def _(MAX_TOKENS, SECTIONS, json, make_chunks, pd):
    _sections = [json.loads(l) for l in SECTIONS.read_text().splitlines() if l.strip()]
    chunks = make_chunks(_sections, max_tokens=MAX_TOKENS)
    chunks_df = pd.DataFrame(chunks)

    chunks_df.groupby("source").agg(
        chunks=("chunk_id", "size"),
        median_tokens=("approx_tokens", "median"),
        max_tokens=("approx_tokens", "max"),
    )
    return chunks, chunks_df


@app.cell
def _(chunks_df):
    chunks_df.sample(min(5, len(chunks_df)), random_state=1)[["chunk_id", "context_prefix", "approx_tokens", "text"]]


@app.cell
def _(BUILD, EMBED_URL, chunks, embed, hashlib, json, np):
    _texts = [f"{c['context_prefix']}\n{c['text']}" for c in chunks]
    _fingerprint = hashlib.sha256("\n\n".join(_texts).encode()).hexdigest()
    _manifest_path = BUILD / "manifest.json"

    _cached = (
        _manifest_path.exists()
        and json.loads(_manifest_path.read_text()).get("chunks_sha256") == _fingerprint
    )
    if _cached:
        emb = np.load(BUILD / "embeddings.npy")
    else:
        emb = embed(_texts, EMBED_URL)
        np.save(BUILD / "embeddings.npy", emb)
        (BUILD / "chunks.jsonl").write_text(
            "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n"
        )
        _manifest_path.write_text(json.dumps({
            "build_id": BUILD.name,
            "embed_url": EMBED_URL,
            "dim": int(emb.shape[1]),
            "num_chunks": len(chunks),
            "chunks_sha256": _fingerprint,
        }, indent=2))

    assert emb.shape[0] == len(chunks)
    {"cached": _cached, "shape": emb.shape, "build": str(BUILD)}
    return (emb,)


@app.cell
def _(
    EMBED_URL,
    QUERY_INSTRUCT,
    RERANK_URL,
    Retriever,
    THRESHOLD,
    chunks,
    emb,
    pd,
):
    retriever = Retriever(chunks, emb, EMBED_URL, RERANK_URL, QUERY_INSTRUCT, threshold=THRESHOLD)

    _versioned = pd.DataFrame(
        [(c["doc"], c["valid_from"], c["valid_to"]) for c in chunks if c["valid_from"]],
        columns=["doc", "valid_from", "valid_to"],
    ).drop_duplicates()

    {
        "definitions_found": len(retriever.definitions),
        "sample_definitions": [(t, v[-1][2]) for t, v in list(retriever.definitions.items())[:8]],
        "versions": _versioned.to_dict("records"),
    }
    return (retriever,)


@app.cell
def _(TODAY, pd, retriever):
    def show(question: str, on_date: str = TODAY) -> pd.DataFrame:
        r = retriever.retrieve(question, on_date)
        df = pd.DataFrame(r["hits"])
        print(f"top score {r['top_score']}, escalate={r['escalate']}, definitions={len(r['definitions'])}")
        return df[["rerank", "source", "context_prefix", "text"]] if not df.empty else df

    return (show,)


@app.cell
def _(show):
    show("How much notice does my landlord have to give before an inspection?")


@app.cell
def _(show):
    show("How do I get my bond back when I move out?")


@app.cell
def _(show):
    show("What's the notice period to end a commercial lease in New South Wales?")


@app.cell
def _(LLM_BASE, LLM_MODEL, QSTARS, TODAY, litellm, re, retriever):
    PROMPT = """You help Queensland renters understand their rights.
    Answer using ONLY the sources and definitions below. After each claim, cite the source label in square brackets, e.g. [S2] or [D1].
    If the sources don't answer the question, say you can't answer from the available information.

    SOURCES:
    {sources}

    DEFINITIONS:
    {definitions}

    QUESTION: {question}"""

    def answer(question: str, on_date: str = TODAY) -> dict:
        r = retriever.retrieve(question, on_date)
        if r["escalate"]:
            return {"answer": QSTARS, "escalated": True, "top_score": r["top_score"], "sources": {}}

        labels = {f"S{i + 1}": h for i, h in enumerate(r["hits"])}
        defs = {f"D{i + 1}": d for i, d in enumerate(r["definitions"])}
        prompt = PROMPT.format(
            sources="\n\n".join(f"[{k}] {h['context_prefix']}\n{h['text']}" for k, h in labels.items()),
            definitions="\n".join(f"[{k}] {d}" for k, d in defs.items()) or "(none)",
            question=question,
        )
        resp = litellm.completion(model=LLM_MODEL, api_base=LLM_BASE, api_key="none",
                                  messages=[{"role": "user", "content": prompt}],
                                  extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        text = re.sub(r"<think>.*?</think>", "", resp.choices[0].message.content or "", flags=re.S).strip()
        if not text or resp.choices[0].finish_reason == "length":
            return {"answer": QSTARS, "escalated": True, "top_score": r["top_score"], "sources": {},
                    "reason": f"generation incomplete (finish_reason={resp.choices[0].finish_reason})"}

        cited = set(re.findall(r"\[([SD]\d+)\]", text))
        return {
            "answer": text,
            "escalated": False,
            "top_score": r["top_score"],
            "no_citations": not cited,
            "invalid_citations": sorted(cited - labels.keys() - defs.keys()),
            "sources": {k: (h["context_prefix"], h["url"]) for k, h in labels.items() if k in cited},
            "definitions": {k: d for k, d in defs.items() if k in cited},
        }

    return (answer,)


@app.cell
def _(answer):
    answer("How much notice does my landlord have to give before an inspection?")


@app.cell
def _(answer):
    answer("What can I do if my landlord won't fix a broken hot water system?")


@app.cell
def _(TODAY, retriever):
    from lib import evals

    defs_df = evals.run_definitions(retriever.definitions, retriever.definitions_for)
    retrieval_df = evals.run_retrieval(retriever, TODAY)
    calibration = evals.best_threshold(retrieval_df)
    {
        "definitions": f"{defs_df['pass'].sum()}/{len(defs_df)} pass",
        "definition_failures": defs_df[~defs_df["pass"]],
        "retrieval": evals.retrieval_summary(retrieval_df),
        "threshold": {"current": retriever.threshold, **calibration},
    }
    return calibration, defs_df, evals, retrieval_df


@app.cell
def _(evals, retrieval_df):
    _cols = ["id", "answerable", "top_score", "rank", "version_ok", "forbid_ok", "not_in_force", "escalate", "top_hit"]
    {
        "cases": retrieval_df[[c for c in _cols if c in retrieval_df]].sort_values("top_score"),
        "sweep": evals.sweep_threshold(retrieval_df, [0.05, 0.3, 0.5, 0.7, 0.8, 0.85, 0.88, 0.9, 0.95, 0.97, 0.99]),
    }


@app.cell
def _(mo):
    run_answer_evals = mo.ui.run_button(label="Run end-to-end answer evals (~5 min)")
    run_answer_evals
    return (run_answer_evals,)


@app.cell
def _(BUILD, TODAY, answer, calibration, defs_df, evals, mo, retrieval_df, run_answer_evals):
    mo.stop(not run_answer_evals.value)
    answers_df = evals.run_answers(answer, TODAY)
    _report = evals.save_report(BUILD, definitions=defs_df, retrieval=retrieval_df, calibration=calibration,
                                retrieval_summary=evals.retrieval_summary(retrieval_df), answers=answers_df)
    {"pass": f"{answers_df['pass'].sum()}/{len(answers_df)}", "report": str(_report), "answers": answers_df}


@app.cell
def _(answer, mo):
    def rag_chat(messages, config):
        r = answer(messages[-1].content)
        if r["escalated"]:
            return f"{r['answer']}\n\n_top score {r['top_score']}_"
        sources = "\n".join(f"- **{k}** {p}" + (f" ([link]({u}))" if u else "") for k, (p, u) in r["sources"].items())
        defs = "\n".join(f"- **{k}** {d}" for k, d in r["definitions"].items())
        flags = []
        if r["no_citations"]:
            flags.append("⚠️ No citations")
        if r["invalid_citations"]:
            flags.append(f"⚠️ Invalid citations: {r['invalid_citations']}")
        parts = [r["answer"], sources and f"**Sources**\n{sources}", defs and f"**Definitions**\n{defs}", " · ".join(flags)]
        return "\n\n".join(p for p in parts if p)

    mo.ui.chat(rag_chat, prompts=[
        "How much notice does my landlord need before an inspection?",
        "How do I get my bond back?",
        "My landlord won't fix the hot water, what can I do?",
    ])


if __name__ == "__main__":
    app.run()

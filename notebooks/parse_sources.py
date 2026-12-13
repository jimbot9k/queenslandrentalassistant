import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    from pathlib import Path

    import pandas as pd

    from lib.parse import doc_info, load_sidecar, markdown_sections, to_markdown

    RAW = Path("sources/raw")
    MD_DIR = Path("sources/parsed/markdown")
    OUT = Path("sources/parsed/sections.jsonl")
    MD_DIR.mkdir(parents=True, exist_ok=True)
    return (
        MD_DIR,
        OUT,
        Path,
        RAW,
        doc_info,
        json,
        load_sidecar,
        markdown_sections,
        pd,
        to_markdown,
    )


@app.cell
def _(RAW, doc_info, pd):
    # 1. What's going to be parsed
    #    Skips sidecars, legislative history files, and "current" legislation when dated versions exist.
    _files = [
        p for p in RAW.rglob("*")
        if p.is_file() and p.suffix.lower() in {".html", ".htm", ".pdf", ".xml"} and "_lh_" not in p.name
    ]
    files = pd.DataFrame([doc_info(p, RAW) for p in _files])
    _has_dated = files[files["version"].notna() & ~files["file"].str.contains("_current_")]["doc"].unique()
    files = files[~(files["file"].str.contains("_current_") & files["doc"].isin(_has_dated))]

    files.groupby("source").size()
    return (files,)


@app.cell
def _(MD_DIR, Path, files, to_markdown):
    # 2. Convert everything to Markdown (saved, so you can open and eyeball any of it)
    failed = []
    for _f in files["file"]:
        _p = Path(_f)
        _out = MD_DIR / _p.parent.name / (_p.stem + ".md")
        if _out.exists():
            continue
        _out.parent.mkdir(parents=True, exist_ok=True)
        try:
            _out.write_text(to_markdown(_p))
        except Exception as e:
            failed.append((_f, repr(e)))
    failed


@app.cell
def _(MD_DIR, Path, files, load_sidecar, markdown_sections, pd):
    # 3. Split Markdown into sections and attach provenance
    _rows = []
    for _info in files.to_dict("records"):
        _p = Path(_info["file"])
        _md = MD_DIR / _p.parent.name / (_p.stem + ".md")
        if not _md.exists():
            continue
        _meta = load_sidecar(_p)
        for _i, _s in enumerate(markdown_sections(_md.read_text())):
            _rows.append({
                **_info,
                "section_index": _i,
                **_s,
                "url": _meta.get("final_url") or _meta.get("url"),
                "fetched_at": _meta.get("fetched_at"),
                "licence": _meta.get("licence"),
            })
    sections = pd.DataFrame(_rows)

    sections.groupby("source").agg(
        docs=("doc", "nunique"),
        sections=("text", "size"),
        median_tokens=("approx_tokens", "median"),
        over_800=("approx_tokens", lambda t: int((t > 800).sum())),
        no_heading=("heading", lambda h: int((h == "").sum())),
    )
    return (sections,)


@app.cell
def _(sections):
    # 4. Eyeball a few sections from each source
    sections.sample(frac=1, random_state=1).groupby("source").head(3)[["source", "doc", "path", "heading", "approx_tokens", "text"]]


@app.cell
def _(sections):
    # 5. Longest sections (candidates for splitting at chunk time)
    sections.nlargest(10, "approx_tokens")[["source", "doc", "heading", "approx_tokens"]]


@app.cell
def _(OUT, json, sections):
    # 6. Write one JSONL for the chunking step
    with OUT.open("w") as _f:
        for _r in sections.astype(object).where(sections.notna(), None).to_dict("records"):
            _f.write(json.dumps(_r, ensure_ascii=False, default=str) + "\n")
    f"{len(sections)} sections → {OUT}"


if __name__ == "__main__":
    app.run()

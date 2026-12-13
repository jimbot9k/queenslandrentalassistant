import json
import re
from pathlib import Path

from lxml import etree

HEADING_TAGS = {"heading", "head", "title"}
NUMBER_TAGS = {"no", "num", "number", "label"}
NUMBER_ONLY = re.compile(r"^\(?[0-9A-Za-z]{1,5}\)?\.?$")  # "(1)", "(a)", "12A", "iv."
HEADING_LINE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
DATE_IN_NAME = re.compile(r"(\d{4}-\d{2}-\d{2})")


# ---------- format -> markdown ----------

def html_to_markdown(path: Path) -> str:
    import trafilatura

    md = trafilatura.extract(
        path.read_text(encoding="utf-8", errors="replace"),
        output_format="markdown",
        include_tables=True,
        include_links=False,
        include_images=False,
        favor_recall=True,
    )
    return md or ""


def pdf_to_markdown(path: Path) -> str:
    import pymupdf4llm

    return pymupdf4llm.to_markdown(str(path))


def _local(el) -> str:
    return etree.QName(el).localname.lower() if isinstance(el.tag, str) else ""


def _clean(text: str) -> str:
    return " ".join(text.split())


def _child_text(el, tags) -> str | None:
    for c in el:
        if _local(c) in tags:
            return _clean("".join(c.itertext()))
    return None


def xml_to_markdown(path: Path) -> str:
    parser = etree.XMLParser(recover=True, load_dtd=False, resolve_entities=False)
    root = etree.parse(str(path), parser).getroot()
    lines: list[str] = []
    pending = []  # numbering waiting for its paragraph

    def emit_para(text: str):
        text = _clean(text)
        if not text:
            return
        if NUMBER_ONLY.match(text):
            pending.append(text)
            return
        lines.append(" ".join(pending + [text]))
        pending.clear()

    def walk(el, depth: int):
        heading = _child_text(el, HEADING_TAGS)
        skip = set()
        if heading is not None:
            number = _child_text(el, NUMBER_TAGS)
            pending.clear()
            lines.append("")
            lines.append("#" * min(depth + 1, 6) + " " + " ".join(x for x in (number, heading) if x))
            lines.append("")
            skip = {c for c in el if _local(c) in HEADING_TAGS | NUMBER_TAGS}
            depth += 1

        for child in el:
            if child in skip or not isinstance(child.tag, str):
                continue
            has_direct_text = bool(child.text and child.text.strip())
            is_leaf = len(child) == 0
            if has_direct_text or is_leaf:
                emit_para("".join(child.itertext()))
            else:
                walk(child, depth)

    walk(root, 0)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"


CONVERTERS = {
    ".html": html_to_markdown,
    ".htm": html_to_markdown,
    ".pdf": pdf_to_markdown,
    ".xml": xml_to_markdown,
}


def to_markdown(path: Path) -> str:
    try:
        return CONVERTERS[path.suffix.lower()](path)
    except KeyError:
        raise ValueError(f"No converter for {path.suffix}: {path}")


# ---------- markdown -> sections ----------

def markdown_sections(md: str) -> list[dict]:
    sections, stack, buf = [], [], []
    current = {"heading": "", "level": 0}

    def flush():
        text = "\n".join(buf).strip()
        if text:
            sections.append({
                "heading": current["heading"],
                "level": current["level"],
                "path": [h for _, h in stack[:-1]] if current["level"] else [],
                "text": text,
                "approx_tokens": len(text) // 4,
            })
        buf.clear()

    for line in md.splitlines():
        m = HEADING_LINE.match(line)
        if m:
            flush()
            level, heading = len(m.group(1)), m.group(2).strip("* ").strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            current = {"heading": heading, "level": level}
        else:
            buf.append(line)
    flush()
    return sections


# ---------- provenance ----------

def load_sidecar(path: Path) -> dict:
    meta = path.with_name(path.name + ".meta.json")
    return json.loads(meta.read_text()) if meta.exists() else {}


def doc_info(path: Path, raw_root: Path) -> dict:
    rel = path.relative_to(raw_root)
    date = DATE_IN_NAME.search(path.stem)
    return {
        "source": rel.parts[0],
        "doc": re.sub(r"[_-]current$", "", DATE_IN_NAME.split(path.stem)[0].rstrip("_-")) or path.stem,
        "version": date.group(1) if date else None,
        "file": str(path),
    }
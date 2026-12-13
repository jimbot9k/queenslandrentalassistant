import json
import re
from pathlib import Path

from lxml import etree

HEADING_TAGS = {"heading", "head", "title"}
NUMBER_TAGS = {"no", "num", "number", "label"}
SKIP_TAGS = {"historynote", "coverdata"}
INLINE_TAGS = {"b", "i", "u", "sup", "sub", "intref", "legref", "extref", "defterm", "name", "emph"}
TEXT_TAGS = {"txt", "p", "para", "shorttitle", "sourceref", "eqn"}
BOXED_TAGS = {"note", "example", "penalty", "editorsnote"}
ROW_TAGS = {"row", "tr"}
HEADING_LINE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
DATE_IN_NAME = re.compile(r"(\d{4}-\d{2}-\d{2})")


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


def xml_text(el) -> str:
    parts: list[str] = []

    def rec(e):
        if e.text:
            parts.append(e.text)
        for c in e:
            if isinstance(c.tag, str) and _local(c) not in SKIP_TAGS:
                rec(c)
            if c.tail:
                parts.append(c.tail)

    rec(el)
    return _clean("".join(parts))


def _child(el, tags):
    return next((c for c in el if _local(c) in tags), None)


def _is_text_unit(el) -> bool:
    local = _local(el)
    if local in TEXT_TAGS or local in INLINE_TAGS or len(el) == 0:
        return True
    if local in BOXED_TAGS or _child(el, HEADING_TAGS | NUMBER_TAGS) is not None:
        return False
    return bool(el.text and el.text.strip()) or any(c.tail and c.tail.strip() for c in el)


def xml_element_lines(el, depth: int = 0) -> list[str]:
    lines: list[str] = []
    pending: list[str] = []

    def emit(text: str):
        text = _clean(text)
        if text:
            lines.append(" ".join(pending + [text]))
            pending.clear()

    def walk(e, depth: int):
        local = _local(e)
        if local in SKIP_TAGS:
            return
        heading, number = _child(e, HEADING_TAGS), _child(e, NUMBER_TAGS)
        consumed = {heading, number} - {None}
        if heading is not None and local not in BOXED_TAGS:
            pending.clear()
            title = " ".join(x for x in (number is not None and xml_text(number), xml_text(heading)) if x)
            lines.extend(["", "#" * min(depth + 1, 6) + " " + title, ""])
            depth += 1
        else:
            if number is not None and xml_text(number):
                pending.append(xml_text(number))
            if heading is not None:
                emit(xml_text(heading))

        if local in ROW_TAGS:
            emit(" | ".join(xml_text(c) for c in e if isinstance(c.tag, str)))
            return
        if e.text and e.text.strip():
            emit(e.text)
        for child in e:
            if isinstance(child.tag, str) and child not in consumed:
                if _local(child) in ROW_TAGS or not _is_text_unit(child):
                    walk(child, depth)
                elif _local(child) not in SKIP_TAGS:
                    emit(xml_text(child))
            if child.tail and child.tail.strip():
                emit(child.tail)

    walk(el, depth)
    return lines


def parse_xml(path: Path):
    parser = etree.XMLParser(recover=True, load_dtd=False, resolve_entities=False, remove_comments=True)
    return etree.parse(str(path), parser).getroot()


def xml_to_markdown(path: Path) -> str:
    lines = xml_element_lines(parse_xml(path))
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

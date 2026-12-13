import hashlib
import json
import time
from datetime import datetime, timezone
from email.message import Message
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

CLIENT = httpx.Client(timeout=60, follow_redirects=True)


def _filename_from_response(r: httpx.Response, fallback: str) -> str:
    if cd := r.headers.get("content-disposition"):
        msg = Message()
        msg["content-disposition"] = cd
        if name := msg.get_filename():
            return Path(name).name  # .name blocks directory traversal
    return Path(unquote(urlparse(str(r.url)).path)).name or fallback


def download_file(
    url: str,
    dest: Path | str,
    name: str | None = None,
    licence: str = "",
    overwrite: bool = False,
    delay: float = 0.0,
) -> Path:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    if name and (dest / name).exists() and not overwrite:
        return dest / name

    with CLIENT.stream("GET", url) as r:
        r.raise_for_status()
        fallback = hashlib.sha256(url.encode()).hexdigest()[:16]
        out = dest / (name or _filename_from_response(r, fallback))
        if out.exists() and not overwrite:
            return out

        h = hashlib.sha256()
        with open(out, "wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
                h.update(chunk)

        meta = {
            "url": url,
            "final_url": str(r.url),
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "sha256": h.hexdigest(),
            "bytes": out.stat().st_size,
            "content_type": r.headers.get("content-type"),
            "licence": licence,
        }

    out.with_name(out.name + ".meta.json").write_text(json.dumps(meta, indent=2))
    if delay:
        time.sleep(delay)
    return out


def get_soup(url: str) -> BeautifulSoup:
    r = CLIENT.get(url)
    r.raise_for_status()
    return BeautifulSoup(r.text, "html.parser")


def page_links(page_url: str, suffix: str = ".pdf") -> list[str]:
    soup = get_soup(page_url)
    found = set()
    for a in soup.select("a[href]"):
        href = urljoin(page_url, a["href"])
        if urlparse(href).path.lower().endswith(suffix):
            found.add(href)
    return sorted(found)


def sitemap_urls(base: str) -> list[str]:
    todo, seen_maps, pages = [f"{base.rstrip('/')}/sitemap.xml"], set(), set()
    while todo:
        sm = todo.pop()
        if sm in seen_maps:
            continue
        seen_maps.add(sm)
        soup = get_soup(sm)
        if soup.find("sitemapindex"):
            todo += [loc.get_text(strip=True) for loc in soup.find_all("loc")]
        else:
            pages |= {loc.get_text(strip=True) for loc in soup.find_all("loc")}
    return sorted(pages)


def first_path_segment(url: str) -> str:
    parts = urlparse(url).path.strip("/").split("/")
    return parts[0] if parts and parts[0] else "(root)"


def url_to_filename(url: str, ext: str = ".html") -> str:
    path = urlparse(url).path.strip("/")
    slug = path.replace("/", "__") or "index"
    return slug if slug.endswith(ext) else slug + ext


def reprint_dates(lh_xml: Path) -> list[str]:
    soup = BeautifulSoup(lh_xml.read_text(encoding="utf-8"), "html.parser")
    dates = {e.get("effective.date") for e in soup.find_all("reprintentry")}
    return sorted(d for d in dates if d)


def load_meta(root: Path | str) -> list[dict]:
    rows = []
    for m in Path(root).rglob("*.meta.json"):
        row = json.loads(m.read_text())
        row["file"] = str(m.with_name(m.name.removesuffix(".meta.json")))
        rows.append(row)
    return rows
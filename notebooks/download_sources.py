import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    from datetime import date
    from pathlib import Path

    import pandas as pd

    from lib.files import (
        download_file,
        first_path_segment,
        load_meta,
        page_links,
        reprint_dates,
        sitemap_urls,
        url_to_filename,
    )

    RAW = Path("sources/raw")
    TODAY = date.today().isoformat()

    LEG = "https://www.legislation.qld.gov.au/view/xml/inforce"
    LEG_LICENCE = f"CC BY 4.0. Based on content from the Queensland Legislation website at {TODAY}."
    RTA = "https://www.rta.qld.gov.au"
    RTA_LICENCE = "CC BY 3.0 AU. © The State of Queensland Residential Tenancies Authority"
    return (
        LEG,
        LEG_LICENCE,
        RAW,
        RTA,
        RTA_LICENCE,
        TODAY,
        download_file,
        first_path_segment,
        load_meta,
        page_links,
        pd,
        reprint_dates,
        sitemap_urls,
        url_to_filename,
    )


@app.cell
def _(LEG, LEG_LICENCE, RAW, TODAY, download_file):
    # Legislation: current XML + legislative history
    DOCS = {"rtra-act-2008": "act-2008-073", "rtra-reg-2025": "sl-2025-0089"}

    history = {}
    for _key, _id in DOCS.items():
        download_file(f"{LEG}/current/{_id}", RAW / "legislation", f"{_key}_current_{TODAY}.xml", LEG_LICENCE)
        history[_key] = download_file(f"{LEG}/current/{_id}/lh", RAW / "legislation", f"{_key}_lh_{TODAY}.xml",
                                      LEG_LICENCE)
    return DOCS, history


@app.cell
def _(DOCS, LEG, LEG_LICENCE, RAW, download_file, history, reprint_dates):
    # Point-in-time versions since 2024
    pit_failed = []
    for _key, _id in DOCS.items():
        for _d in reprint_dates(history[_key]):
            if _d >= "2024-01-01":
                try:
                    download_file(f"{LEG}/{_d}/{_id}", RAW / "legislation", f"{_key}_{_d}.xml", LEG_LICENCE)
                except Exception as e:
                    pit_failed.append((_key, _d, repr(e)))
    pit_failed


@app.cell
def _(RAW, RTA, RTA_LICENCE, download_file, page_links):
    # RTA forms: every PDF on the general tenancies forms page
    form_urls = page_links(f"{RTA}/forms-resources/forms/forms-for-general-tenancies", ".pdf")
    forms = [download_file(_u, RAW / "rta-forms", licence=RTA_LICENCE, delay=0.5).name for _u in form_urls]
    forms


@app.cell
def _(RTA, first_path_segment, pd, sitemap_urls):
    # RTA sitemap: look at the sections, then edit ALLOW below
    site = pd.DataFrame({"url": sitemap_urls(RTA)})
    site["section"] = site["url"].map(first_path_segment)
    site["section"].value_counts()
    return (site,)


@app.cell
def _(RAW, RTA_LICENCE, download_file, site, url_to_filename):
    # RTA guidance pages
    ALLOW = ["renting", "forms-resources", "rental-law-changes", "disputes"]

    page_urls = [u for u in site.loc[site["section"].isin(ALLOW), "url"] if "?" not in u]
    pages = [
        download_file(_u, RAW / "rta-pages", url_to_filename(_u), RTA_LICENCE, delay=1.0).name
        for _u in page_urls
    ]
    len(pages)


@app.cell
def _(RAW, load_meta, pd):
    # Inventory
    pd.DataFrame(load_meta(RAW))[["file", "url", "bytes", "fetched_at", "licence"]]


if __name__ == "__main__":
    app.run()

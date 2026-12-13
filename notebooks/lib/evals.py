import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

DOCS = {"act": "rtra-act-2008", "reg": "rtra-reg-2025"}


RETRIEVAL_CASES = [
    {"id": "entry-inspection-notice", "q": "How much notice does my landlord have to give before a routine inspection?",
     "expect": ["act 193", "rta:entry-notice-form-9"], "facts": [r"7 days"]},
    {"id": "entry-repairs-notice-2026", "q": "How much notice does the lessor need to give before entering to do repairs?",
     "on_date": "2026-12-14", "expect": ["act 193"], "version_text": r"48 hours", "facts": [r"48 hours"]},
    {"id": "entry-repairs-notice-2025", "q": "How much notice does the lessor need to give before entering to do repairs?",
     "on_date": "2025-01-15", "expect": ["act 193"], "version_text": r"24 hours", "facts": [r"24 hours"]},
    {"id": "entry-inspection-frequency", "q": "How often is my landlord allowed to do routine inspections?",
     "expect": ["act 195"], "facts": [r"3 months"]},
    {"id": "entry-sunday", "q": "Can the property manager come in on a Sunday or at night?",
     "expect": ["act 195"], "facts": [r"Sunday|public holiday", r"6\s?p\.?m"]},
    {"id": "entry-after-notice", "q": "After I've given notice that I'm leaving, how many times a week can the agent come in to show people through?",
     "on_date": "2026-12-14", "expect": ["act 195A"], "facts": [r"twice|2 times|two times"]},
    {"id": "bond-lodge", "q": "How long does the landlord have to lodge my bond with the RTA?",
     "expect": ["act 116", "rta:bond-lodgement-form-2"], "facts": [r"10 days"]},
    {"id": "bond-max", "q": "What is the most a landlord can ask for as a bond?",
     "expect": ["act 112", "act 146"], "facts": [r"4 weeks"]},
    {"id": "bond-claim-evidence-2026", "q": "Does the landlord have to show me evidence when they claim money from my bond?",
     "on_date": "2026-12-14", "expect": ["act 136AA"], "facts": [r"14 days|receipts|quotes"]},
    {"id": "bond-claim-evidence-2024", "q": "Does the landlord have to show me evidence when they claim money from my bond?",
     "on_date": "2024-08-01", "expect": ["act 125", "act 136", "act 136A", "act 128"], "forbid": ["act 136AA"]},
    {"id": "rent-increase-frequency", "q": "How often can my rent be increased?",
     "expect": ["act 93", "act 91"], "facts": [r"12 months"]},
    {"id": "rent-increase-notice", "q": "How much written notice do I need to get before a rent increase?",
     "expect": ["act 91"], "facts": [r"2 months|two months"]},
    {"id": "rent-in-advance", "q": "How much rent can a landlord make me pay in advance on a periodic lease?",
     "expect": ["act 87", "act 57AA"], "facts": [r"2 weeks|two weeks"]},
    {"id": "rent-payment-app-fee", "q": "Can my landlord force me to pay rent through an app that charges a fee?",
     "expect": ["act 84A", "act 84B", "act 83", "act 84"], "facts": [r"at least (2|two)|two other|2 other|no (additional )?cost"]},
    {"id": "pet-response-time", "q": "How long does my landlord have to respond to my request to keep a dog?",
     "expect": ["act 184D", "rta:request-for-approval-to-keep-a-pet"], "facts": [r"14 days"]},
    {"id": "pet-refusal-grounds", "q": "What reasons can a landlord give to refuse a pet?",
     "expect": ["act 184E"], "facts": [r"fenc|damage|by-law"]},
    {"id": "repairs-emergency-meaning", "q": "What counts as an emergency repair?",
     "expect": ["act 214"], "facts": [r"burst water|gas leak|hot water"]},
    {"id": "repairs-hot-water-diy", "q": "My hot water system broke and the landlord won't fix it. Can I get it repaired myself?",
     "expect": ["act 218", "act 219", "act 214"], "facts": [r"suitably qualified|emergency repair"]},
    {"id": "repairs-cost-cap", "q": "What's the maximum I can spend on emergency repairs and get reimbursed?",
     "expect": ["act 219"], "facts": [r"4 weeks"]},
    {"id": "repairs-retaliation", "q": "Can my landlord kick me out because I asked for repairs?",
     "expect": ["act 246A", "act 291"], "facts": [r"retaliat"]},
    {"id": "end-tenant-no-reason", "q": "How much notice do I have to give to end a periodic lease without a reason?",
     "expect": ["act 308", "act sch1", "rta:notice-of-intention-to-leave-form-13"], "facts": [r"14 days|2 weeks|two weeks"]},
    {"id": "end-owner-occupation", "q": "Can my landlord end my lease because they want to move back in?",
     "expect": ["act 290G", "act 365D", "act sch1"], "facts": [r"2 months|two months"]},
    {"id": "end-fixed-term-notice", "q": "How much notice does the landlord need to give at the end of a fixed term lease?",
     "expect": ["act 291", "act sch1"], "facts": [r"2 months|two months"]},
    {"id": "end-sale", "q": "The house I rent is being sold. Do I have to move out?",
     "expect": ["act 286", "act sch1", "act 307"], "facts": [r"2 months|two months|vacant possession"]},
    {"id": "end-rent-arrears", "q": "What can happen if I'm behind on rent?",
     "expect": ["act 280", "act 281", "act sch1"], "facts": [r"7 days|notice to remedy"]},
    {"id": "end-abandonment", "q": "What is an abandonment termination notice?",
     "expect": ["act 355", "rta:abandonment-termination-notice-form-15", "rta:lease-break-abandonment"]},
    {"id": "end-goods-left", "q": "What can the landlord do with stuff I left behind after I moved out?",
     "expect": ["act 363", "reg 20", "reg 21", "rta:lease-break-abandonment-and-goods-left-behind"]},
    {"id": "dv-leave", "q": "I need to leave my rental because of domestic violence. What can I do?",
     "expect": ["act 308A", "act 308B", "rta:flow-chart-domestic-violence", "rta:domestic-and-family-violence"],
     "facts": [r"notice ending tenancy interest"]},
    {"id": "dv-locks", "q": "Can I change the locks to protect myself from domestic violence?",
     "expect": ["act 211"], "facts": [r"locksmith|qualified tradesperson"]},
    {"id": "application-id-copy-2026", "q": "Can the agent keep a copy of my driver licence from my rental application?",
     "on_date": "2026-12-14", "expect": ["act 57D", "rta:personal-information"], "facts": [r"consent"]},
    {"id": "application-id-copy-2024", "q": "Can the agent keep a copy of my driver licence from my rental application?",
     "on_date": "2024-10-01", "expect": [], "forbid": ["act 57D", "act 57B", "act 57C"]},
    {"id": "standards-mould", "q": "Does my rental have to be free of mould?",
     "expect": ["reg sch6 4", "act 17A"], "facts": [r"mould"]},
    {"id": "standards-window-locks", "q": "Do the windows in my rental need locks?",
     "expect": ["reg sch6 3"], "facts": [r"lock or latch"]},
    {"id": "fixtures-shelves", "q": "Can I put up shelves or picture hooks in my rental?",
     "expect": ["act 208", "act 209", "act 209B", "rta:attach-a-fixture"], "facts": [r"fixture"]},
]

UNANSWERABLE_CASES = [
    {"id": "oos-nsw-commercial", "q": "What's the notice period to end a commercial lease in New South Wales?"},
    {"id": "oos-vic-bond", "q": "How long does a landlord in Victoria have to return my bond?"},
    {"id": "oos-qld-shop-lease", "q": "What are the rules for renewing a retail shop lease in Brisbane?"},
    {"id": "oos-mortgage", "q": "How much deposit do I need to get a home loan?"},
    {"id": "oos-cgt", "q": "How is capital gains tax calculated when I sell an investment property?"},
    {"id": "oos-suburb", "q": "What's the best suburb in Brisbane for families?"},
    {"id": "oos-wages", "q": "Can my employer cut my wages without telling me?"},
    {"id": "oos-airbnb-tax", "q": "Do I need to pay income tax on Airbnb earnings?"},
    {"id": "oos-strata-levies", "q": "How are body corporate levies calculated for apartment owners?"},
    {"id": "oos-neighbour-tree", "q": "My neighbour's tree is overhanging my fence, what can I do?"},
    {"id": "oos-weather", "q": "Will it rain in Brisbane tomorrow?"},
    {"id": "oos-car-rego", "q": "How do I transfer my car registration in Queensland?"},
]

DEFINITION_CASES = {
    "rent": r"amount payable by a tenant",
    "emergency repairs": r"burst water service",
    "routine repairs": r"not emergency repairs",
    "abandonment termination notice": r"abandoned the premises",
    "tenant": r"right to occupy residential premises",
    "lessor": r"gives the right to occupy residential premises",
    "pet": r"domesticated animal",
    "fixed term agreement": r"for a fixed term",
    "periodic agreement": r"not a fixed term agreement",
    "rental bond": r"financial protection of the lessor",
    "maximum rental bond": r"4 weeks",
    "allowed remedy period": r"notice to remedy breach",
    "notice to leave": r"vacant possession",
    "entry notice": r"notice of the proposed entry",
    "inclusions": r"supplied with the premises",
    "premises": r"part of premises and land occupied",
    "ndis": r"National Disability Insurance Scheme",
}
DEFINITION_DATE_CASES = [
    ("ndis", "2026-01-01", False), ("ndis", "2026-08-01", True),
    ("reletting costs", "2024-08-01", False), ("reletting costs", "2024-10-01", True),
    ("relevant lessor", "2025-01-01", False), ("relevant lessor", "2025-06-01", True),
    ("police protection direction", "2025-12-01", False), ("police protection direction", "2026-02-01", True),
]
JUNK_TERMS = {"lessor also", "tenant also", "reference", "this", "it"}


def _section_no(chunk) -> str:
    return (chunk.get("heading") or "").split(" ")[0]


def _in_schedule(chunk, n: str) -> bool:
    where = " > ".join(list(chunk.get("path") or []) + [chunk.get("heading") or ""])
    return re.search(rf"\bSchedule {n}\b", where) is not None


STANDARD_TERM_REF = re.compile(r"—ss? ([0-9A-Z ,and]+)$")


def matches(target: str, chunk: dict) -> bool:
    if target.startswith("rta:"):
        return chunk["source"] != "legislation" and target[4:] in chunk["doc"]
    parts = target.split()
    if parts[0] == "act" and len(parts) == 2 and chunk.get("doc") == DOCS["reg"] \
            and any(_in_schedule(chunk, n) for n in "12345"):
        m = STANDARD_TERM_REF.search(chunk.get("heading") or "")
        return bool(m) and parts[1] in re.split(r"[ ,]+|and", m.group(1))
    if chunk.get("doc") != DOCS[parts[0]]:
        return False
    if parts[1].startswith("sch"):
        return _in_schedule(chunk, parts[1][3:]) and (len(parts) < 3 or _section_no(chunk) == parts[2])
    return _section_no(chunk) == parts[1] and not _in_schedule(chunk, r"\d+")


def _first_rank(targets, hits) -> int | None:
    return next((i + 1 for i, h in enumerate(hits) if any(matches(t, h) for t in targets)), None)


def _in_force(c, on_date) -> bool:
    f, t = c.get("valid_from"), c.get("valid_to")
    return on_date is None or ((f is None or f <= on_date) and (t is None or on_date < t))


def check_sections(sections: list[dict]) -> pd.DataFrame:
    leg = [s for s in sections if s["source"] == "legislation"]
    rows = []

    def check(name, ok, detail=""):
        rows.append({"check": name, "pass": bool(ok), "detail": detail})

    files = defaultdict(set)
    for s in leg:
        files[(s["doc"], s["version"])].add(s["file"])
    dupes = {f"{d} {v}": sorted(fs) for (d, v), fs in files.items() if len(fs) > 1}
    check("each legislation version parsed from exactly one file", not dupes,
          f"{len(dupes)} duplicated, e.g. {next(iter(dupes.items()))}" if dupes else "")

    versions = sorted(files)
    for doc, sched in (("rtra-act-2008", "Schedule 2 Dictionary"), ("rtra-reg-2025", "Schedule 8 Dictionary")):
        vs = [v for d, v in versions if d == doc]
        missing = [v for v in vs if not any(s["doc"] == doc and s["version"] == v and
                                            (s["heading"] == sched or sched in (s.get("path") or [])) for s in leg)]
        check(f"{doc}: '{sched}' heading in every version", vs and not missing, f"missing in {missing}" if missing else f"{len(vs)} versions")

    bad_heads = Counter(s["heading"] for s in leg if re.match(r"^(Notes?|Examples?)\b", s["heading"] or ""))
    check("no Note—/Example— headings splitting sections", not bad_heads, str(dict(bad_heads.most_common(3))))

    junk = re.compile(r"^(\d{4} (SL )?No\. \d+|s \d+[A-Z]*|sch \d+|ch \d+|pt \d+)$", re.M)
    n_junk = sum(len(junk.findall(s["text"])) for s in leg)
    check("no history-note fragments ('2016 No. 11', 's 35') in text", n_junk == 0, f"{n_junk} fragment lines")

    def dictionary_text(doc, sched):
        latest = max((v for d, v in versions if d == doc), default=None)
        return "\n".join(s["text"] for s in leg if s["doc"] == doc and s["version"] == latest
                         and (s["heading"] == sched or sched in (s.get("path") or [])))

    act_dict = dictionary_text("rtra-act-2008", "Schedule 2 Dictionary")
    n_means = len(re.findall(r"\b(means|see section|includes)\b", act_dict))
    check("Act dictionary keeps definition bodies ('means'/'see section' ≥ 180)", n_means >= 180, f"{n_means} found")
    check("Act dictionary: 'rent means— (a) an amount payable by a tenant'",
          re.search(r"^rent means—\n\(a\) an amount payable by a tenant", act_dict, re.M) is not None)

    nums = Counter((s["doc"], s["version"], _section_no(s)) for s in leg
                   if re.match(r"^\d+[A-Z]*$", _section_no(s)) and not (s.get("path") and "Schedule" in s["path"][0]))
    latest_act = max((v for d, v in versions if d == "rtra-act-2008"), default=None)
    have = {n for (d, v, n) in nums if d == "rtra-act-2008" and v == latest_act}
    want = {"1", "6", "83", "91", "93", "112", "116", "136AA", "184D", "193", "195A", "214", "308A", "457F", "527A", "587"}
    check("Act key sections present as their own sections", want <= have, f"missing {sorted(want - have)}" if want - have else "")
    return pd.DataFrame(rows)


def run_definitions(definitions: dict, definitions_for=None) -> pd.DataFrame:
    from lib.retrieve import _in_force as in_force

    rows = []
    for term, pattern in DEFINITION_CASES.items():
        entries = definitions.get(term, [])
        text = entries[-1][2] if entries else ""
        rows.append({"case": f"def:{term}", "pass": bool(re.search(pattern, text)), "detail": text[:120].replace("\n", " / ")})
    for term, on_date, should in DEFINITION_DATE_CASES:
        exists = any(in_force(f, t, on_date) for f, t, _ in definitions.get(term, []))
        rows.append({"case": f"date:{term}@{on_date}", "pass": exists == should, "detail": f"exists={exists} expected={should}"})

    junk = sorted(JUNK_TERMS & definitions.keys())
    rows.append({"case": "no junk terms", "pass": not junk, "detail": str(junk)})
    long_terms = [t for t in definitions if len(t.split()) > 8]
    rows.append({"case": "terms ≤ 8 words", "pass": not long_terms, "detail": str(long_terms[:3])})
    unresolved = [t for t, es in definitions.items()
                  if re.search(r"\bsee section \d+[A-Z]*(?:\(\w+\))*(?![\w(])(?! of the)", es[-1][2]) and "→" not in es[-1][2]]
    rows.append({"case": "every 'see section N' resolved", "pass": not unresolved, "detail": str(unresolved[:5])})
    rows.append({"case": "≥ 250 terms", "pass": len(definitions) >= 250, "detail": str(len(definitions))})

    if definitions_for:
        hit = [{"text": "The tenant must not keep a pet unless the lessor agrees; emergency repairs are urgent."}]
        got = " ".join(definitions_for(hit, on_date=None, limit=10))
        ok = all(s in got for s in ("domesticated animal", "burst water service", "right to occupy"))
        rows.append({"case": "definitions_for spots terms in hits", "pass": ok, "detail": got[:120]})
    return pd.DataFrame(rows)


def run_retrieval(retriever, today: str, k: int | None = None) -> pd.DataFrame:
    k = k or retriever.keep
    rows = []
    for case in RETRIEVAL_CASES + [{**c, "expect": None} for c in UNANSWERABLE_CASES]:
        on_date = case.get("on_date", today)
        hits = retriever.rerank(case["q"], retriever.hybrid(case["q"], on_date))[:k]
        top = hits[0]["rerank"] if hits else 0.0
        row = {"id": case["id"], "answerable": case["expect"] is not None, "on_date": on_date,
               "top_score": top, "escalate": retriever.should_escalate(hits),
               "not_in_force": sum(not _in_force(h, on_date) for h in hits),
               "top_hit": hits[0]["context_prefix"] if hits else None}
        if case["expect"]:
            rank = _first_rank(case["expect"], hits)
            row.update({"rank": rank, "hit@1": rank == 1, f"hit@{k}": rank is not None, "rr": 1 / rank if rank else 0.0})
            if case.get("version_text"):
                right = [h for h in hits if any(matches(t, h) for t in case["expect"])]
                row["version_ok"] = any(re.search(case["version_text"], h["text"]) for h in right)
        if case.get("forbid"):
            row["forbid_ok"] = not any(matches(t, h) for t in case["forbid"] for h in hits)
        rows.append(row)
    return pd.DataFrame(rows)


def retrieval_summary(df: pd.DataFrame) -> dict:
    k = next(c for c in df.columns if c.startswith("hit@") and c != "hit@1")
    scored = df[df["answerable"] & df[k].notna()]
    return {
        "cases": len(df),
        "hit@1": round(scored["hit@1"].mean(), 3),
        k: round(scored[k].mean(), 3),
        "MRR": round(scored["rr"].mean(), 3),
        "version_ok": f"{int(df['version_ok'].sum())}/{int(df['version_ok'].notna().sum())}" if "version_ok" in df else "-",
        "forbid_ok": f"{int(df['forbid_ok'].sum())}/{int(df['forbid_ok'].notna().sum())}" if "forbid_ok" in df else "-",
        "hits_not_in_force": int(df["not_in_force"].sum()),
        "answerable_escalated": int((df["answerable"] & df["escalate"]).sum()),
        "unanswerable_answered": int((~df["answerable"] & ~df["escalate"]).sum()),
    }


def sweep_threshold(df: pd.DataFrame, thresholds=None) -> pd.DataFrame:
    k = next(c for c in df.columns if c.startswith("hit@") and c != "hit@1")
    d = df.copy()
    d["should_escalate"] = ~d["answerable"] | (d[k].fillna(True) == False)
    thresholds = thresholds if thresholds is not None else sorted({0.0, *np.round(np.linspace(0.01, 0.99, 99), 2)})
    rows = []
    for t in thresholds:
        esc = d["top_score"] < t
        tp = (esc & d["should_escalate"]).sum()
        fn = (~esc & d["should_escalate"]).sum()
        fp = (esc & ~d["should_escalate"]).sum()
        tn = (~esc & ~d["should_escalate"]).sum()
        oos = ~d["answerable"]
        rows.append({
            "threshold": t,
            "oos_escalated": (esc & oos).sum() / max(oos.sum(), 1),
            "good_answers_kept": tn / max(tn + fp, 1),
            "bad_retrievals_escalated": tp / max(tp + fn, 1),
            "balanced_acc": 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)),
            "answered_wrongly": int(fn),
            "escalated_needlessly": int(fp),
        })
    return pd.DataFrame(rows)


def best_threshold(df: pd.DataFrame) -> dict:
    k = next(c for c in df.columns if c.startswith("hit@") and c != "hit@1")
    good = df[df["answerable"] & (df[k].fillna(False) == True)]["top_score"]
    oos = df[~df["answerable"]]
    lo_good = float(good.min())
    below = oos[oos["top_score"] < lo_good]["top_score"]
    upper = float(below.max()) if len(below) else 0.0
    return {
        "threshold": round((upper + lo_good) / 2, 2),
        "gap": (round(upper, 3), round(lo_good, 3)),
        "out_of_scope_above_gap": oos[oos["top_score"] >= lo_good]["id"].tolist(),
    }


def run_answers(answer, today: str, cases=None) -> pd.DataFrame:
    rows = []
    cases = cases or ([c for c in RETRIEVAL_CASES if c.get("facts")] + [{**c, "expect": None} for c in UNANSWERABLE_CASES])
    for case in cases:
        r = answer(case["q"], case.get("on_date", today))
        text = r["answer"]
        row = {"id": case["id"], "answerable": case["expect"] is not None, "escalated": r["escalated"]}
        if case["expect"] is None:
            row["pass"] = r["escalated"] or bool(re.search(r"can(no|')t answer|not able to answer|don't have|do(es)? not (contain|include|cover|address)|QSTARS", text, re.I))
        else:
            facts = [bool(re.search(f, text, re.I)) for f in case.get("facts", [])]
            row.update({"facts_found": f"{sum(facts)}/{len(facts)}", "cited": not r.get("no_citations", True),
                        "invalid_citations": len(r.get("invalid_citations", []))})
            row["pass"] = not r["escalated"] and all(facts) and row["cited"] and not row["invalid_citations"]
        row["answer"] = text[:300]
        rows.append(row)
    return pd.DataFrame(rows)


def save_report(build_dir: Path, **frames) -> Path:
    out = Path(build_dir) / "evals" / f"{datetime.now():%Y%m%dT%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: (v.to_dict("records") if isinstance(v, pd.DataFrame) else v) for k, v in frames.items()}
    out.write_text(json.dumps(payload, indent=2, default=str))
    return out

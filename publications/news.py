"""Generate only public-facing selections. A human reviews the existing sync PR."""
import datetime
import json
from pathlib import Path
import re
import sys
import yaml


def eligible(record, today, reviewed=False, since="2026-09"):
    date = str(record.get("date", ""))
    if record.get("status", "published") != "published" or record.get("highlight") is False:
        return False
    if not reviewed and record.get("highlight") is not True:
        return False
    if date < since or not re.fullmatch(r"[0-9]{4}-[0-9]{2}(-[0-9]{2})?", date):
        return False
    try:
        return datetime.date.fromisoformat(date + ("-01" if len(date) == 7 else "")) <= today
    except ValueError:
        return False


def select(papers, records, awards, today):
    versions = json.loads(Path(__file__).with_name("versions.json").read_text())
    known = {p["doi"].lower(): p for p in papers if len(p.get("authors") or []) > 1}
    selected = {}
    for record in records:
        if not eligible(record, today):
            continue
        key = str(record.get("doi") or "10.48550/arXiv." + str(record.get("arxiv"))).lower()
        if key in versions:
            # A preprint date is not a journal publication date.
            continue
        if key in known:
            selected[key] = {"date": str(record["date"]), "doi": known[key]["doi"]}
    wording = json.loads(Path(__file__).with_name("award-copy.json").read_text())
    for award in awards:
        if award.get("type") not in {"award", "scholarship"}:
            continue
        key = f"{award.get('date')} | {award.get('title')}"
        if key in wording and eligible(award, today, reviewed=True):
            selected[key] = {"date": str(award["date"]), "text": wording[key]}
    return sorted(selected.values(), key=lambda row: row["date"], reverse=True)


if __name__ == "__main__":
    source = Path(sys.argv[1])
    data = Path(__file__).resolve().parents[1] / "data"
    rows = select(json.loads((data / "publications.json").read_text())["papers"],
                  yaml.safe_load((source / "publications.yaml").read_text())["outputs"],
                  yaml.safe_load((source / "awards.yaml").read_text())["outputs"],
                  datetime.date.today())
    (data / "highlights.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + chr(10))

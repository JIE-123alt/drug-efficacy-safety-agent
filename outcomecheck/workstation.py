"""Local review records. A recorded finding must have an exact, recoverable publication quote."""

import hashlib
import json
import os
import sqlite3
import sys
import zlib
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


LABELS = {"significantly increased", "significantly decreased", "no significant difference"}
REFER = "needs pharmacist review"


def storage_dir():
    if os.environ.get("OUTCOMECHECK_HOME"):
        return Path(os.environ["OUTCOMECHECK_HOME"])
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "OutcomeCheck"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/OutcomeCheck"
    return Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share"))) / "outcomecheck"


@contextmanager
def database():
    directory = storage_dir()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "reviews.sqlite3", timeout=10)
    try:
        with db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("CREATE TABLE IF NOT EXISTS sources (id TEXT PRIMARY KEY, body BLOB NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS drafts (id TEXT PRIMARY KEY, source TEXT NOT NULL REFERENCES sources, body TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS reviews (id TEXT PRIMARY KEY, draft TEXT NOT NULL REFERENCES drafts, created TEXT NOT NULL, body TEXT NOT NULL)")
            yield db
    finally:
        db.close()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def field(data, name, limit):
    value = data.get(name)
    if not isinstance(value, str) or not 0 < len(value.strip()) <= limit:
        raise ValueError(f"Enter a valid {name.replace('_', ' ')} (up to {limit} characters).")
    return value.strip()


def register(brief, source, origin):
    source_id = digest(source)
    snapshot = {key: brief[key] for key in ("pmcid", "title", "intervention", "comparator")}
    snapshot.update(origin=origin, source_sha256=source_id, url=f"https://pmc.ncbi.nlm.nih.gov/articles/{brief['pmcid']}/",
                    findings=[{k: f.get(k) for k in ("prompt_id", "outcome", "label", "citation",
                                                       "table", "tables", "candidate_tables", "reason",
                                                       "checkpoint_sha256")}
                              for f in brief["findings"]])
    body = canonical(snapshot)
    draft_id = digest(body)
    with database() as db:
        if not db.execute("SELECT 1 FROM sources WHERE id=?", (source_id,)).fetchone():
            db.execute("INSERT OR IGNORE INTO sources VALUES (?,?)", (source_id, zlib.compress(source.encode(), 6)))
        db.execute("INSERT OR IGNORE INTO drafts VALUES (?,?,?)", (draft_id, source_id, body))
    return draft_id


def draft_source(draft_id):
    with database() as db:
        row = db.execute("SELECT drafts.body, sources.body FROM drafts JOIN sources ON drafts.source=sources.id WHERE drafts.id=?",
                         (draft_id,)).fetchone()
    if row is None:
        raise ValueError("Open the agent brief again to start a review.")
    return json.loads(row[0]), zlib.decompress(row[1]).decode()


def locate(source, quote, start):
    if type(start) is int and 0 <= start <= len(source) - len(quote) and source.startswith(quote, start):
        return start
    first = source.find(quote)
    if first < 0 or source.find(quote, first + 1) >= 0:
        raise ValueError("Select an exact passage in the source. The entered quote is missing or occurs more than once.")
    return first


def save_review(data):
    draft_id = field(data, "draft", 64)
    draft, source = draft_source(draft_id)
    reviewer = field(data, "reviewer", 80)
    changes = data.get("decisions")
    if not isinstance(changes, list) or len(changes) != 2:
        raise ValueError("Review both outcomes before saving.")
    checked = []
    for finding, decision in zip(draft["findings"], changes):
        if not isinstance(decision, dict) or finding["prompt_id"] != decision.get("prompt_id"):
            raise ValueError("The review does not match the open pair.")
        label = decision.get("label")
        if label not in LABELS | {REFER}:
            raise ValueError("Choose a review decision for each outcome.")
        citation = None
        if label != REFER:
            table = decision.get("table")
            available = [*(finding.get("tables") or []), *(finding.get("candidate_tables") or [])]
            if finding.get("table"):
                available.append(finding["table"])
            if table is not None:
                if not isinstance(table, dict) or canonical(table) not in {canonical(row) for row in available}:
                    raise ValueError("Choose a table row shown for this outcome.")
                citation = {"kind":"table", "table":table}
            else:
                quote = field(decision, "quote", 6000)
                start = locate(source, quote, decision.get("start"))
                citation = {"kind":"text", "text":quote, "start":start, "end":start + len(quote)}
        original = finding["citation"] or {}
        same_source = citation and (
            (citation.get("kind") == "text" and citation.get("text") == original.get("text"))
            or (citation.get("kind") == "table" and citation["table"] in available))
        confirmed = label == finding["label"] and same_source
        checked.append({**finding, "reviewed_result": label, "reviewed_citation": citation,
                        "decision": "referred" if label == REFER else "confirmed" if confirmed else "amended"})
    record = {**draft, "draft": draft_id, "reviewer": reviewer, "findings": checked}
    record_id = digest(canonical(record))
    record.update(id=record_id, reviewed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    with database() as db:
        db.execute("INSERT OR IGNORE INTO reviews VALUES (?,?,?,?)",
                   (record_id, draft_id, record["reviewed_at"], canonical(record)))
        return json.loads(db.execute("SELECT body FROM reviews WHERE id=?", (record_id,)).fetchone()[0])


def recent():
    with database() as db:
        records = db.execute("SELECT body FROM reviews ORDER BY created DESC, rowid DESC LIMIT 100").fetchall()
    return [{k: r[k] for k in ("id","pmcid","title","reviewer","reviewed_at")}
            for r in map(lambda row: json.loads(row[0]), records)]


def get_review(record_id):
    with database() as db:
        row = db.execute("SELECT body FROM reviews WHERE id=?", (record_id,)).fetchone()
    if not row:
        raise ValueError("Review record unavailable.")
    return json.loads(row[0])

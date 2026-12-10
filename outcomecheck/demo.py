"""Serve the local trial reader. Inference receives only publication text and prompt fields."""

import argparse
import hashlib
import json
import mimetypes
import sys
from importlib.util import find_spec
from collections import Counter, defaultdict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

from .publications import (ROOT, WALKTHROUGH, abstract, cached_publication_file, content,
                           find_table_rows, publication, walkthrough)
from .evaluate import matches, span
from .import_trial import SourceUnavailable, load_trial, normalize_pmcid
from .workstation import get_review, recent, register, save_review


RUNTIME = ROOT / "data/prepared/runtime"
WEB = Path(__file__).with_name("web")
MODEL_DIR = ROOT / "artifacts/models"
LOCK = Lock()


def jsonlines(path):
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                yield json.loads(line)


def key(value):
    return " ".join(value.casefold().split())


@lru_cache(maxsize=1)
def catalogue():
    metadata = {r["pmcid"]: r for r in jsonlines(RUNTIME / "metadata.jsonl")}
    questions, groups, splits = {}, defaultdict(lambda: defaultdict(dict)), {}
    for split in ("train", "validation", "test"):
        for row in jsonlines(RUNTIME / f"{split}.jsonl"):
            pmc, pid = row["pmcid"], str(row["prompt_id"])
            questions[pid] = row
            splits[pmc] = split
            arms = key(row["intervention"]), key(row["comparator"])
            groups[pmc][arms].setdefault(key(row["outcome"]), row)
    papers = []
    for pmc, arm_groups in groups.items():
        comparisons = []
        for outcomes in arm_groups.values():
            rows = list(outcomes.values())
            if len(rows) < 2:
                continue
            comparisons.append({"intervention": rows[0]["intervention"], "comparator": rows[0]["comparator"],
                                "outcomes": [{"prompt_id": str(r["prompt_id"]), "outcome": r["outcome"]}
                                             for r in rows]})
        if comparisons:
            papers.append({"pmcid": pmc, "title": metadata.get(pmc, {}).get("title") or pmc,
                           "split": splits[pmc], "comparisons": comparisons})
    papers.sort(key=lambda r: (r["pmcid"] != WALKTHROUGH, r["title"].casefold()))
    return papers, questions


@lru_cache(maxsize=1)
def agent():
    from .inference import TrialAgent
    return TrialAgent(str(MODEL_DIR))


@lru_cache(maxsize=1)
def highlighter():
    import joblib
    return joblib.load(MODEL_DIR / "abstract-outcomes.joblib")


@lru_cache(maxsize=1)
def catalogued_pmcids():
    return frozenset(row["pmcid"] for row in catalogue()[1].values())


def paper_abstract(pmcid):
    pmcid = normalize_pmcid(pmcid)
    if pmcid in catalogued_pmcids():
        # Catalogue trials come from the pinned Evidence Inference release. Europe PMC
        # omits the RCT publication type for many of them, so its import gate does not apply.
        body = abstract(publication(pmcid))
    else:
        _, _, meta = load_trial(pmcid)
        body = meta["abstract"]
    marks = []
    enabled = (MODEL_DIR / "abstract-outcomes.joblib").is_file()
    if enabled and body:
        from .highlight import spans
        marks = spans(body, highlighter())
    return {"text": body, "spans": marks, "enabled": enabled}


def make_brief(first, second):
    questions = catalogue()[1]
    if first not in questions or second not in questions:
        raise ValueError("Select two listed outcomes")
    a, b = questions[first], questions[second]
    if (any(key(a[k]) != key(b[k]) for k in ["pmcid", "intervention", "comparator"])
            or key(a["outcome"]) == key(b["outcome"])):
        raise ValueError("Choose different outcomes for the same paper and comparison")
    pmcid = a["pmcid"]
    source = article_text(pmcid)
    with LOCK:
        findings = traced(agent().explain_pair(source, a, b))
    try:
        xml = publication(pmcid)
    except FileNotFoundError:
        xml = None
    for prediction, prompt in zip(findings, (a, b)):
        prediction["outcome"] = prompt["outcome"].strip()
        citation = prediction.get("citation")
        if prediction.get("review") or not citation:
            _add_candidate_context(prediction, source, prompt, xml)
            prediction.update(label=None, review=True, citation=None)
            continue
        start, end = citation["start"], citation["end"]
        if not 0 <= start < end <= len(source) or source[start:end] != citation["text"]:
            prediction.update(label=None, review=True, citation=None, reason="Source offsets could not be verified")
            _overruled(prediction)
            continue
        prediction["context"] = [source[max(0, start-350):start], source[start:end], source[end:end+350]]
        prediction["focus"] = 1
        prediction["section"] = citation.get("section") or "Trial report"
        prediction["tables"] = find_table_rows(xml, prompt["outcome"])[:3] if xml is not None else []
    return {"pmcid": pmcid, "intervention": a["intervention"], "comparator": a["comparator"],
            "findings": findings, "mode": "Agent brief"}


def article_text(pmcid):
    path = cached_publication_file(pmcid, "txt_files", RUNTIME / "articles" / f"{pmcid}.txt")
    with path.open(encoding="utf-8", newline="") as handle:
        return handle.read()


def traced(pairs):
    """Findings from TrialAgent.explain_pair, each carrying its decision trace."""
    findings = []
    for row, trace in pairs:
        row["trace"] = trace
        findings.append(row)
    return findings


def _overruled(finding):
    # The reader re-checks citation offsets against the source; record it when that check refers a finding.
    decision = finding["trace"]["decision"]
    decision.update(answered=False, stopped_at="source offsets", reason=finding["reason"])


def _add_candidate_context(finding, source, prompt, root):
    candidates = finding.get("retrieved") or []
    for candidate in candidates:
        start, end = candidate.get("start"), candidate.get("end")
        if type(start) is int and type(end) is int and 0 <= start < end <= len(source):
            finding["candidate_context"] = [
                source[max(0, start - 350):start], source[start:end], source[end:end + 350]]
            finding["candidate_section"] = candidate.get("section") or "Unverified retrieved passage"
            finding["candidate_citation"] = {"start":start, "end":end}
            break
    finding["candidate_tables"] = find_table_rows(root, prompt["outcome"])[:3] if root is not None else []


def make_custom_brief(data):
    if not isinstance(data, dict):
        raise ValueError("The trial request must be a JSON object.")
    pmcid = normalize_pmcid(data.get("pmcid", ""))
    root, source, meta = load_trial(pmcid)
    intervention = data.get("intervention")
    comparator = data.get("comparator")
    if not isinstance(intervention, str) or not isinstance(comparator, str):
        raise ValueError("Enter the randomized intervention and its comparator.")
    intervention, comparator = intervention.strip(), comparator.strip()
    outcomes = data.get("outcomes")
    if not 1 <= len(intervention) <= 240 or not 1 <= len(comparator) <= 240:
        raise ValueError("Enter a drug and comparator, each up to 240 characters.")
    if not isinstance(outcomes, list) or len(outcomes) != 2 or any(
            not isinstance(outcome, str) or not 1 <= len(outcome.strip()) <= 240 for outcome in outcomes):
        raise ValueError("Enter two distinct trial outcomes, each up to 240 characters.")
    outcomes = [s.strip() for s in outcomes]
    if key(outcomes[0]) == key(outcomes[1]):
        raise ValueError("Enter two different outcomes.")
    prompts = [{"prompt_id": f"PMCID-{i + 1}", "pmcid": pmcid,
                "intervention": intervention, "comparator": comparator, "outcome": outcome}
               for i, outcome in enumerate(outcomes)]
    with LOCK:
        findings = traced(agent().explain_pair(source, *prompts))
    for finding, prompt in zip(findings, prompts):
        finding["outcome"] = prompt["outcome"]
        finding["prompt_id"] = prompt["prompt_id"]
        citation = finding.get("citation")
        if finding["review"] or not citation:
            _add_candidate_context(finding, source, prompt, root)
            finding.update(label=None, review=True, citation=None)
            continue
        start, end = citation["start"], citation["end"]
        if not 0 <= start < end <= len(source) or source[start:end] != citation["text"]:
            finding.update(label=None, review=True, citation=None, reason="Source offsets failed verification.")
            _overruled(finding)
            continue
        finding["context"] = [source[max(0, start - 350):start], source[start:end],
                              source[end:end + 350]]
        finding["focus"] = 1
        finding["section"] = citation.get("section") or "Trial report"
        finding["tables"] = find_table_rows(root, prompt["outcome"])[:3]
    brief = {"pmcid": pmcid, "title": meta["title"], "intervention": intervention,
             "comparator": comparator, "findings": findings, "mode": "Agent brief"}
    source_id = register(brief, source, "europepmc")
    return {**brief, "draft": source_id, "source_meta": meta}


def make_catalogue_brief(first, second):
    brief = make_brief(first, second)
    paper = next((item for item in catalogue()[0] if item["pmcid"] == brief["pmcid"]), {})
    brief["title"] = paper.get("title") or brief["pmcid"]
    brief["split"] = paper.get("split")
    source_id = register(brief, article_text(brief["pmcid"]), "evidence-inference")
    return {**brief, "draft": source_id}


def opening_brief():
    # With just stdlib available, the named reading guide still opens the paper.
    if not all(find_spec(dep) for dep in ("torch", "joblib", "sklearn", "tokenizers", "numpy")):
        return walkthrough()
    if not (MODEL_DIR / "encoder.pt").exists() or not (RUNTIME / "train.jsonl").exists():
        return walkthrough()
    brief = make_catalogue_brief("10936", "10941")
    brief.update(title=content(publication(WALKTHROUGH).find(".//article-title")), split="train")
    guide = {str(f["prompt_id"]): f for f in walkthrough()["findings"]}
    for f in brief["findings"]:
        example = guide.get(str(f["prompt_id"]))
        if not example:
            continue
        # Curated data comes directly from the publication. It does not replace
        # the model's result, citation, confidence, or review decision.
        table = example["table"]
        f.update(category=example["category"], anchor=table["id"], table=table,
                 publication_context=example["context"][example["focus"]],
                 publication_section=example["section"], columns=example["columns"],
                 metric=example["metric"],
                 tables=[row for row in (f.get("tables") or []) if row.get("id") != table["id"]])
    return brief


# The test bench compares the agent with expert annotations on the validation split only. It never
# opens test-split annotations, which are reserved for the protocol's held-out evaluation.
BENCH_SPLIT = "validation"
BENCH_GOLD = ROOT / "data/prepared/gold" / f"{BENCH_SPLIT}.jsonl"
BENCH_PREDICTIONS = ROOT / "artifacts/predictions" / f"{BENCH_SPLIT}.verified.jsonl"
OPPOSITE = {"significantly increased": "significantly decreased",
            "significantly decreased": "significantly increased"}


def file_sha256(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def bench_status(prediction, expert, evidence):
    """How the agent's saved validation answer compares with the expert annotation."""
    if prediction["review"]:
        reading = prediction.get("classifier_label")
        if reading is None:
            return "referred, nothing found"
        return "referred, reading right" if reading == expert else "referred, reading wrong"
    if prediction["label"] != expert:
        return "reversed" if OPPOSITE.get(expert) == prediction["label"] else "wrong result"
    return "correct" if evidence else "right result, other evidence"


@lru_cache(maxsize=1)
def bench():
    prompts = {str(r["prompt_id"]): r for r in jsonlines(RUNTIME / f"{BENCH_SPLIT}.jsonl")}
    experts = {str(r["prompt_id"]): r for r in jsonlines(BENCH_GOLD)}
    titles = {r["pmcid"]: r.get("title") for r in jsonlines(RUNTIME / "metadata.jsonl")}
    rows, hashes = [], set()
    for p in jsonlines(BENCH_PREDICTIONS):
        pid = str(p["prompt_id"])
        q, expert = prompts[pid], experts[pid]
        cited = span(p.get("citation"))
        evidence = matches(cited, [(s["start"], s["end"]) for s in expert["spans"]]) if cited else None
        # A prediction with no retrieved passage never reached the direction reader.
        hashes.update({("encoder", p.get("checkpoint_sha256")), ("direction", p.get("direction_sha256"))} - {("direction", None)})
        rows.append({"prompt_id": pid, "other_prompt_id": str(p["other_prompt_id"]), "pmcid": q["pmcid"],
                     "title": titles.get(q["pmcid"]) or q["pmcid"], "intervention": q["intervention"],
                     "comparator": q["comparator"], "outcome": q["outcome"].strip(),
                     "expert": expert["label"], "agent": None if p["review"] else p["label"],
                     "reading": p.get("classifier_label"), "probability": p.get("classifier_probability"),
                     "review": p["review"], "reason": p["reason"], "evidence_match": evidence,
                     "status": bench_status(p, expert["label"], evidence)})
    current = {("encoder", file_sha256(MODEL_DIR / "encoder.pt")),
               ("direction", file_sha256(MODEL_DIR / "direction.joblib"))}
    summary = Counter(r["status"] for r in rows)
    answered = [r for r in rows if not r["review"]]
    return {"split": BENCH_SPLIT, "rows": rows, "stale": hashes != current,
            "summary": {"outcomes": len(rows), "articles": len({r["pmcid"] for r in rows}),
                        "pairs": len({frozenset((r["prompt_id"], r["other_prompt_id"])) for r in rows}),
                        "answered": len(answered),
                        "answered_correct_result": sum(r["agent"] == r["expert"] for r in answered),
                        "statuses": dict(summary)}}


def bench_trace(prompt_id, other_id):
    # An outcome can be paired with several others, and the evidence checks depend on the pair.
    items = {(r["prompt_id"], r["other_prompt_id"]): r for r in bench()["rows"]}
    if (prompt_id, other_id) not in items:
        raise ValueError("Only validation outcome pairs can be opened in the test bench.")
    item = items[prompt_id, other_id]
    prompts = {str(r["prompt_id"]): r for r in jsonlines(RUNTIME / f"{BENCH_SPLIT}.jsonl")}
    expert = next(r for r in jsonlines(BENCH_GOLD) if str(r["prompt_id"]) == prompt_id)
    source = article_text(item["pmcid"])
    with LOCK:
        row, trace = agent().explain_pair(source, prompts[prompt_id], prompts[other_id])[0]
    citation = row.get("citation")
    live_agent = None if row["review"] else row["label"]
    return {"item": item, "trace": trace, "reason": row["reason"],
            "citation": citation and {**citation, "match": matches(
                (citation["start"], citation["end"]), [(s["start"], s["end"]) for s in expert["spans"]])},
            "expert": {"label": expert["label"],
                       "evidence": [{"start": s["start"], "end": s["end"], "text": source[s["start"]:s["end"]]}
                                    for s in expert["spans"]]},
            "matches_saved": live_agent == item["agent"] and row["review"] == item["review"]
                             and row["reason"] == item["reason"]}


class Reader(BaseHTTPRequestHandler):
    server_version = "OutcomeCheck"
    sys_version = ""

    def log_message(self, fmt, *args):
        # Do not log search terms or free-text outcome queries.
        print(f"{self.client_address[0]} {self.command} {urlparse(self.path).path}", file=sys.stderr)

    def reply(self, status, body, kind="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'; connect-src 'self'")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self, limit=1_048_576):
        if "application/json" not in self.headers.get("Content-Type", "").casefold():
            raise ValueError("Send the review as JSON.")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("The request length is invalid.") from exc
        if not 0 < length <= limit:
            raise ValueError("The request is empty or too large.")
        try:
            return json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("The submitted review is not valid JSON.") from exc

    def do_GET(self):
        url = urlparse(self.path)
        args = parse_qs(url.query)
        try:
            if url.path in ("/", "/style.css", "/app.js"):
                path = WEB / (url.path[1:] or "index.html")
                return self.reply(200, path.read_bytes(), mimetypes.guess_type(path.name)[0] + "; charset=utf-8")
            if url.path == "/api/walkthrough":
                return self.reply(200, opening_brief())
            if url.path == "/api/catalogue":
                return self.reply(200, catalogue()[0])
            if url.path == "/api/brief":
                return self.reply(200, make_catalogue_brief(
                    args.get("first", [""])[0], args.get("second", [""])[0]))
            if url.path == "/api/trial":
                pmcid = normalize_pmcid(args.get("pmcid", [""])[0])
                _, _, meta = load_trial(pmcid)
                return self.reply(200, meta)
            if url.path == "/api/reviews":
                return self.reply(200, recent())
            if url.path == "/api/review":
                return self.reply(200, get_review(args.get("id", [""])[0]))
            if url.path == "/api/bench":
                if args.get("split", [BENCH_SPLIT])[0] != BENCH_SPLIT:
                    raise ValueError("The test bench shows the validation split only; test annotations stay sealed.")
                return self.reply(200, bench())
            if url.path == "/api/bench-trace":
                return self.reply(200, bench_trace(args.get("prompt", [""])[0], args.get("other", [""])[0]))
            if url.path == "/api/abstract":
                return self.reply(200, paper_abstract(args.get("pmcid", [WALKTHROUGH])[0]))
            if url.path == "/api/report":
                filename = {"performance": "evaluation.md", "errors": "error-analysis.md"}.get(args.get("view", ["performance"])[0])
                if not filename:
                    raise ValueError("Unknown report")
                result = {"text": (ROOT / "reports" / filename).read_text(encoding="utf-8")}
                if filename == "evaluation.md":
                    scores = json.loads((ROOT / "reports/evaluation.json").read_text(encoding="utf-8"))
                    result["primary"] = scores["results"]["all"]["matched"]
                    result["test"] = scores["corpus"]["test"]
                return self.reply(200, result)
            self.reply(404, {"error": "Unknown page"})
        except ValueError as exc:
            self.reply(400, {"error": str(exc)})
        except SourceUnavailable as exc:
            self.reply(503, {"error": str(exc)})
        except (FileNotFoundError, ImportError) as exc:
            print(f"Missing resource: {exc}", file=sys.stderr)
            self.reply(503, {"error": "This resource is not installed. Follow the preparation and training commands in the README, then restart the reader."})
        except Exception:
            import traceback
            traceback.print_exc()
            self.reply(500, {"error": "The reader could not complete this request. See the local server log."})

    def do_POST(self):
        try:
            if self.client_address[0] not in {"127.0.0.1", "::1"}:
                return self.reply(403, {"error": "The pharmacist review service is local to this workstation."})
            if urlparse(self.path).path == "/api/custom-brief":
                return self.reply(200, make_custom_brief(self.read_json()))
            if urlparse(self.path).path == "/api/review":
                return self.reply(201, save_review(self.read_json()))
            return self.reply(404, {"error": "Unknown action."})
        except ValueError as exc:
            self.reply(400, {"error": str(exc)})
        except SourceUnavailable as exc:
            self.reply(503, {"error": str(exc)})
        except (FileNotFoundError, ImportError) as exc:
            print(f"Missing resource: {exc}", file=sys.stderr)
            self.reply(503, {"error": "Required local resources are missing."})
        except Exception:
            import traceback
            traceback.print_exc()
            self.reply(500, {"error": "The request could not be saved. See the local server log."})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Reader) as server:
        print(f"OutcomeCheck is running at http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

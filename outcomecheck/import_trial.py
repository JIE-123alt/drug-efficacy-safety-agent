"""Import an indexed randomized trial and its original open JATS article from Europe PMC."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

from .publications import ROOT, content


API = "https://www.ebi.ac.uk/europepmc/webservices/rest"
DEFAULT_CACHE = ROOT / "data" / "raw" / "imported-trials"
EXCLUDED = {
    "table", "table-wrap", "table-wrap-group", "fig", "fig-group", "graphic", "media",
    "supplementary-material", "ref-list", "ref", "fn-group", "app-group", "back",
    "sub-article", "response", "alternatives",
}


class SourceUnavailable(RuntimeError):
    """Europe PMC did not answer. The message is written for the pharmacist."""


def normalize_pmcid(value):
    match = re.fullmatch(r"(?:PMC)?([1-9][0-9]{0,11})", str(value).strip(), re.I)
    if not match:
        raise ValueError("Enter a PubMed Central article ID, such as PMC4682474.")
    return "PMC" + match[1]


def fetch(url, limit):
    request = Request(url, headers={"User-Agent": "OutcomeCheck/1.0 (academic trial reader)"})
    try:
        with urlopen(request, timeout=30) as response:
            data = response.read(limit + 1)
    except HTTPError as error:
        if error.code in {403, 404, 410}:
            raise ValueError("Europe PMC could not provide this article's open full text.") from error
        raise SourceUnavailable(f"Europe PMC returned HTTP {error.code}. Try again later.") from error
    except (URLError, TimeoutError) as error:
        raise SourceUnavailable("Europe PMC is unavailable. Check the connection and retry.") from error
    if len(data) > limit:
        raise ValueError("The article exceeds the local reader's import size limit.")
    return data


def source_category(record):
    values = record.get("pubTypeList", {}).get("pubType", [])
    if isinstance(values, str):
        values = [values]
    types = {t.strip().casefold() for t in values}
    if types & {"retracted publication", "retraction of publication", "expression of concern"}:
        raise ValueError("The publication index flags a retraction or expression of concern.")
    if "randomized controlled trial" not in types:
        raise ValueError("Europe PMC has not indexed this publication as a randomized controlled trial.")


def prose(element):
    result = [element.text or ""]
    for child in element:
        if child.tag not in EXCLUDED:
            result.append(prose(child))
        result.append(child.tail or "")
    return "".join(result)


def build_narrative(root, title):
    """Render identifiable paragraphs in document order, retaining publication section anchors."""
    pieces = [f"TITLE: {title}\n"]
    size = len(pieces[0])
    sections = []
    abstracts = []

    def emit(text, path, anchor, is_abstract):
        nonlocal size
        value = " ".join(text.split())
        if not value:
            return
        heading = ".".join(path)
        if not sections or (sections[-1]["heading"], sections[-1]["anchor"]) != (heading, anchor):
            marker = f"\n  {heading.upper()}:\n"
            pieces.append(marker)
            size += len(marker)
            sections.append({"heading":heading, "anchor":anchor, "start":size, "end":size})
        pieces.append(value + "\n")
        size += len(value) + 1
        sections[-1]["end"] = size - 1
        if is_abstract:
            abstracts.append(value)

    def visit(node, path, anchor, is_abstract):
        for child in node:
            if child.tag in EXCLUDED:
                continue
            if child.tag == "sec":
                heading = content(child.find("title")) or child.get("sec-type") or "Section"
                visit(child, [*path, heading], child.get("id") or anchor, is_abstract)
            elif child.tag == "p":
                emit(prose(child), path, anchor, is_abstract)
            elif child.tag not in {"title", "label"}:
                visit(child, path, anchor, is_abstract)

    for abstract in root.findall("./front/article-meta/abstract"):
        if abstract.get("abstract-type") in {"graphical", "toc", "teaser"}:
            continue
        visit(abstract, ["Abstract"], abstract.get("id"), True)
    body = root.find("./body")
    if body is None:
        raise ValueError("The publication lacks a machine-readable article body.")
    visit(body, ["Body"], body.get("id"), False)
    if not any(s["heading"].startswith("Body") for s in sections):
        raise ValueError("The publication lacks machine-readable body paragraphs.")
    return "".join(pieces), sections, "\n\n".join(abstracts)


def read_record(pmcid, snapshot, xml):
    record = snapshot["record"]
    if record.get("pmcid") != pmcid:
        raise ValueError("The publication index returned a different article.")
    source_category(record)
    if sha256(xml).hexdigest() != snapshot["xml_sha256"]:
        raise ValueError("The cached publication checksum does not match.")
    root = ET.fromstring(xml)
    if root.tag != "article":
        raise ValueError("Europe PMC did not return an original JATS article.")
    front = root.find("./front/article-meta")
    if front is None:
        raise ValueError("The publication lacks identifying front matter.")
    ids = {n.get("pub-id-type"): content(n) for n in front.findall("article-id")}
    if normalize_pmcid(ids.get("pmcid") or ids.get("pmc") or "") != pmcid:
        raise ValueError("The full-text article ID differs from the selected trial.")
    for field in ("pmid", "doi"):
        if ids.get(field) and record.get(field) and ids[field].casefold() != str(record[field]).casefold():
            raise ValueError(f"The publication index and JATS identifiers disagree for {field.upper()}.")
    title = content(front.find("./title-group/article-title")) or record["title"]
    text, sections, abstract_text = build_narrative(root, title)
    meta = {
        "pmcid":pmcid, "title":title, "pmid":ids.get("pmid") or record.get("pmid"),
        "doi":ids.get("doi") or record.get("doi"), "url":f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
        "source_url":f"{API}/{pmcid}/fullTextXML", "retrieved_at":snapshot["retrieved_at"],
        "pub_types":record["pubTypeList"]["pubType"], "sections":sections, "abstract":abstract_text,
        "text_sha256":sha256(text.encode("utf-8")).hexdigest(), "xml_sha256":snapshot["xml_sha256"],
    }
    return root, text, meta


def load_trial(pmcid, *, cache_dir=None, refresh=False):
    """Return (JATS root, indexed narrative, source metadata). Refresh rechecks the live publication."""
    pmcid = normalize_pmcid(pmcid)
    directory = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE
    cached = directory / f"{pmcid}.zip"
    if not refresh and cached.is_file():
        try:
            with ZipFile(cached) as archive:
                snapshot = json.loads(archive.read("source.json"))
                return read_record(pmcid, snapshot, archive.read("article.xml"))
        except (BadZipFile, KeyError, ValueError, ET.ParseError):
            pass  # A partial or corrupt cache entry can be replaced by the original source.
    query = urlencode({"query":f"PMCID:{pmcid}", "resultType":"core", "format":"json"})
    records = json.loads(fetch(f"{API}/search?{query}", 5_000_000))["resultList"]["result"]
    matches = [r for r in records if r.get("pmcid") == pmcid]
    if len(matches) != 1:
        raise ValueError("Europe PMC did not return one identifiable publication for this PMCID.")
    source_category(matches[0])
    xml = fetch(f"{API}/{pmcid}/fullTextXML", 50_000_000)
    snapshot = {"record":matches[0], "xml_sha256":sha256(xml).hexdigest(),
                "retrieved_at":datetime.now(timezone.utc).isoformat()}
    result = read_record(pmcid, snapshot, xml)
    directory.mkdir(parents=True, exist_ok=True)
    # Publish XML and bibliographic metadata together, including on concurrent requests.
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as temp:
        name = Path(temp.name)
    try:
        with ZipFile(name, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("article.xml", xml)
            archive.writestr("source.json", json.dumps(snapshot, ensure_ascii=False).encode("utf-8"))
        name.replace(cached)
    finally:
        name.unlink(missing_ok=True)
    return result

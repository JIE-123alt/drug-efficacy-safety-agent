"""Read publication text and original JATS table headings, keeping group nesting."""

import re
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "data/raw/evidence-inference/annotations/xml_files"
WALKTHROUGH = "PMC4015540"
REVISION = "a661e8c14f973398380c8865cf2f27a535aaaf6d"


def cached_publication_file(pmcid, kind, destination):
    if not re.fullmatch(r"PMC\d+", pmcid):
        raise ValueError("Invalid publication ID")
    if destination.is_file():
        return destination
    extension = {"xml_files": "nxml", "txt_files": "txt"}[kind]
    url = (f"https://raw.githubusercontent.com/jayded/evidence-inference/{REVISION}/"
           f"annotations/{kind}/{pmcid}.{extension}")
    with urlopen(url, timeout=45) as response:
        data = response.read()
    if extension == "nxml":
        ET.fromstring(data)
    else:
        data.decode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        temp.write(data)
        temporary = Path(temp.name)
    try:
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def content(element):
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def narrative(element):
    """Keep prose without accidentally appending an entire embedded table or figure."""
    parts = [element.text or ""]
    for child in element:
        if child.tag not in {"table-wrap", "fig", "supplementary-material"}:
            parts.append(narrative(child))
        parts.append(child.tail or "")
    return "".join(parts)


@lru_cache(maxsize=16)
def publication(pmcid):
    if not re.fullmatch(r"PMC\d+", pmcid):
        raise ValueError("Invalid publication ID")
    path = XML / f"{pmcid}.nxml"
    if not path.exists():
        path = ROOT / "data/raw/cached-xml" / f"{pmcid}.nxml"
        cached_publication_file(pmcid, "xml_files", path)
    return ET.parse(path).getroot()


def header_grid(table):
    """Expand multi-level group headers to an ordered heading path per data column."""
    occupied = {}
    rows = table.findall("./thead/tr")
    for row_index, row in enumerate(rows):
        col = 0
        for cell in row:
            if cell.tag not in {"td", "th"}:
                continue
            while (row_index, col) in occupied:
                col += 1
            width, height = int(cell.get("colspan", 1)), int(cell.get("rowspan", 1))
            for y in range(row_index, row_index + height):
                for x in range(col, col + width):
                    occupied[y, x] = content(cell)
            col += width
    width = max((x + 1 for _, x in occupied), default=0)
    return [list(dict.fromkeys(occupied[y, x] for y in range(len(rows))
                               if occupied.get((y, x)))) for x in range(width)]


def table_row(wrapper, row):
    table = wrapper.find(".//table")
    headers = header_grid(table)
    cells = [content(c) for c in row if c.tag in {"td", "th"}]
    # Complex body spanners can shift values under the wrong arms. Show prose instead.
    has_body_rowspan = any(c.get("rowspan", "1") != "1"
                           for r in table.findall("./tbody/tr") for c in r)
    if (len(cells) != len(headers) or len(cells) < 2 or has_body_rowspan
            or any(c.get("colspan", "1") != "1" for c in row)):
        return None
    return {"id": wrapper.get("id"), "label": content(wrapper.find("label")),
            "caption": content(wrapper.find("caption")), "row": cells[0],
            "columns": [{"headings": path, "value": value}
                        for path, value in zip(headers[1:], cells[1:]) if path],
            "notes": [content(p) for p in wrapper.findall("./table-wrap-foot//p")]}


def normalized(text):
    return " ".join("".join(c if c.isalnum() else " " for c in text.casefold()).split())


def find_table_rows(root, outcome):
    results = []
    term = normalized(outcome)
    if not term:
        return results
    for wrapper in root.findall(".//table-wrap"):
        for row in wrapper.findall(".//table/tbody/tr"):
            if not len(row):
                continue
            label = normalized(content(row[0]))
            if term == label or (len(term) > 6 and f" {term} " in f" {label} "):
                item = table_row(wrapper, row)
                if item:
                    results.append(item)
    return results


def abstract(root):
    return "\n\n".join(" ".join(narrative(p).split())
                      for p in root.findall("./front/article-meta/abstract//p"))


def walkthrough_columns(table):
    """Select the original combined-treatment and placebo columns for the demonstration."""
    if table["id"] == "t3":
        blocks = {}
        for column in table["columns"]:
            headings = column["headings"]
            if not headings or headings[0] != "Adverse events":
                continue
            group = next((heading for heading in headings if "(n =" in heading), None)
            if group not in {"Combined duloxetine (n = 171)", "Placebo (n = 167)"}:
                continue
            item = blocks.setdefault(group, {"headings": ["Adverse events", group], "values": {}})
            item["values"][headings[-1]] = column["value"]
        columns = []
        for group in ("Combined duloxetine (n = 171)", "Placebo (n = 167)"):
            values = blocks.get(group, {}).get("values", {})
            if set(values) != {"n", "%"}:
                raise ValueError("The published adverse-event table lacks count or percent cells")
            percent = values["%"].rstrip("*†")
            marker = values["%"][len(percent):]
            columns.append({"headings": blocks[group]["headings"],
                            "value": f"{values['n']} ({percent}%{marker})"})
        return columns
    columns = [c for c in table["columns"] if
               any("Combined duloxetine" in h or "Placebo" in h for h in c["headings"])
               and "Mean change (SE)" in c["headings"]]
    if len(columns) != 2:
        raise ValueError("Walkthrough source columns differ from the expected publication")
    return columns


def walkthrough():
    """A named publication reading example, independent of model predictions."""
    root = publication(WALKTHROUGH)
    cases = [("10936", "24‐h average pain", "Efficacy", "ss11", "Figure", "t2",
              "significantly decreased", "Change from baseline to week 12, adjusted mean (SE)"),
             ("10941", "Somnolence", "Safety", "ss12", "AE and ADR reported", "t3",
              "significantly increased", "Patients reporting an adverse event")]
    findings = []
    for pid, outcome, category, section_id, prefix, table_id, result, metric in cases:
        sec = root.find(f".//sec[@id='{section_id}']")
        paragraphs = [" ".join(narrative(p).split()) for p in sec.findall("p")]
        index = next(i for i, p in enumerate(paragraphs) if p.startswith(prefix))
        table = next(t for t in find_table_rows(root, outcome) if t["id"] == table_id)
        findings.append({"prompt_id": pid, "outcome": outcome, "category": category,
                         "label": result, "metric": metric, "columns": walkthrough_columns(table),
                         "context": paragraphs[max(0, index - 1):index + 2],
                         "focus": min(index, 1), "section": f"Results · {category}",
                         "anchor": section_id, "table": table})
    return {"pmcid": WALKTHROUGH, "title": content(root.find(".//article-title")),
            "intervention": "Duloxetine", "comparator": "Placebo", "findings": findings,
            "split": "train", "mode": "Publication walkthrough"}

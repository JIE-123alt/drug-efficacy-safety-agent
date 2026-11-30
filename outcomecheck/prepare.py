"""Prepare the published human-annotated Evidence Inference and EBM-NLP releases."""

import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import unicodedata
from collections import Counter, defaultdict
from urllib.request import urlopen
from xml.etree import ElementTree


EI_REV = "a661e8c14f973398380c8865cf2f27a535aaaf6d"
EBM_REV = "43a4a1ea3f0a21cfb8820c040b843dfaf66192d0"
EBM_HASH = "b7357503911ba9f708d04e24c1ab3fe9e0a79833910e53e2472ed21214a44e3f"
SPLITS = ("train", "validation", "test")
LABELS = {
    "-1": "significantly decreased",
    "0": "no significant difference",
    "1": "significantly increased",
}


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def download(raw):
    raw.mkdir(parents=True, exist_ok=True)
    repo = raw / "evidence-inference"
    if not repo.exists():
        subprocess.run(
            [
                "git",
                "-c",
                "core.autocrlf=false",
                "clone",
                "--no-checkout",
                "https://github.com/jayded/evidence-inference.git",
                str(repo),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "-c", "core.autocrlf=false", "checkout", EI_REV], check=True
        )
    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != EI_REV:
        raise ValueError(f"Expected Evidence Inference commit {EI_REV}, found {revision}")
    if subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--", "annotations"]
    ):
        raise ValueError("The upstream annotations checkout has local changes.")
    archive = raw / "ebm_nlp_2_00.tar.gz"
    if not archive.exists():
        url = f"https://raw.githubusercontent.com/bepnye/EBM-NLP/{EBM_REV}/{archive.name}"
        temp = archive.with_suffix(".partial")
        with urlopen(url, timeout=180) as source, temp.open("wb") as output:
            shutil.copyfileobj(source, output)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != EBM_HASH:
            raise ValueError("EBM-NLP download checksum mismatch")
        temp.replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != EBM_HASH:
        raise ValueError("EBM-NLP archive checksum mismatch")
    return repo / "annotations", archive


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(text):
    # Preserve digits, units, polarity, ordering and all words. Only typographic variants fold.
    value = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub("[‐‑‒–—]", "-", value).split()).strip(" .")


def confirmed_span(text, annotation):
    start, end = int(annotation["Evidence Start"]), int(annotation["Evidence End"])
    quote = annotation["Annotations"].strip()
    if not (0 <= start <= end <= len(text)) or not quote:
        return None, "missing_or_invalid_offsets"
    for stop, method in [(end, "exact_half_open"), (end + 1, "exact_inclusive")]:
        if text[start:stop] == quote:
            return (start, stop), method
    # Never find offsets by searching the whole paper: repeated reports could point to another arm.
    left, right = max(0, start - 32), min(len(text), end + 33)
    window = text[left:right]
    compact = "".join(quote.split())
    if not compact:
        return None, "empty_evidence"
    indices = [i for i, char in enumerate(window) if not char.isspace()]
    normalized = "".join(window[i] for i in indices)
    first = normalized.find(compact)
    if first == -1 or normalized.find(compact, first + 1) != -1:
        return None, "offset_quote_mismatch"
    a, b = left + indices[first], left + indices[first + len(compact) - 1] + 1
    if abs(a - start) > 32 or abs(b - end) > 32:
        return None, "offset_quote_mismatch"
    return (a, b), "local_whitespace_alignment"


def source_splits(base):
    splits = {}
    for split in SPLITS:
        entries = (base / "splits" / f"{split}_article_ids.txt").read_text().split()
        for pmc in entries:
            pmcid = f"PMC{pmc}"
            if pmcid in splits:
                raise ValueError(f"Duplicate article {pmcid} in combined article splits")
            splits[pmcid] = split
    return splits


def source_flags(base):
    doc = (base / "README.md").read_text(encoding="utf-8-sig")
    excluded = {}
    for label in ("Incorrect", "Questionable", "Somewhat malformed"):
        section = re.search(r"### " + label + r":\s*([\d\s,]+)", doc, flags=re.I)
        if not section:
            raise ValueError(f"Missing upstream caveat list {label}")
        for prompt_id in re.findall(r"\d+", section.group(1)):
            excluded[prompt_id] = "upstream_" + label.lower().replace(" ", "_")
    return excluded


def article_metadata(base, article):
    path = base / "xml_files" / f"{article}.nxml"
    # JATS front matter is sufficient. Do not parse the reference list for article identity.
    for _, element in ElementTree.iterparse(path, events=("end",)):
        if element.tag == "article-meta":
            ids = {
                node.get("pub-id-type"): (node.text or "").strip()
                for node in element.findall("article-id")
            }
            title = element.find("title-group/article-title")
            return {
                "pmcid": article,
                "pmid": ids.get("pmid"),
                "doi": ids.get("doi"),
                "title": "".join(title.itertext()).strip() if title is not None else "",
            }
    raise ValueError(f"Missing article metadata in {path}")


def prepare_core(base, output, reports):
    splits = source_splits(base)
    flags = source_flags(base)
    rows = csv_rows(base / "prompts_merged.csv")
    annotations = defaultdict(list)
    for row in csv_rows(base / "annotations_merged.csv"):
        annotations[row["PromptID"]].append(row)
    groups = defaultdict(list)
    for row in rows:
        groups["PMC" + row["PMCID"]].append(row)
    metadata, exclusions = [], []
    prompt_lists, gold_lists = defaultdict(list), defaultdict(list)
    checks = Counter()
    article_dir = output / "runtime" / "articles"
    article_dir.mkdir(parents=True, exist_ok=True)
    if len({r["PromptID"] for r in rows}) != len(rows):
        raise ValueError("Nonunique PromptID")
    for pmcid, prompts in sorted(groups.items()):
        if pmcid not in splits:
            exclusions.extend(
                {
                    "level": "prompt",
                    "prompt_id": p["PromptID"],
                    "pmcid": pmcid,
                    "reason": "outside_combined_splits",
                }
                for p in prompts
            )
            continue
        split = splits[pmcid]
        path = base / "txt_files" / f"{pmcid}.txt"
        text = path.read_text(encoding="utf-8")
        dest = article_dir / path.name
        if not dest.exists():
            try:
                os.link(path, dest)
            except OSError:
                shutil.copyfile(path, dest)
        elif dest.read_text(encoding="utf-8") != text:
            raise ValueError(f"Stale runtime source {dest}")
        for item in prompts:
            pid = item["PromptID"]
            identity = {"prompt_id": pid, "pmcid": pmcid}
            public = {
                **identity,
                **{
                    name.lower(): item[name].strip()
                    for name in ("Intervention", "Comparator", "Outcome")
                },
            }
            reason = flags.get(pid)
            votes, by_label = defaultdict(set), defaultdict(set)
            if not reason and not all(public.values()):
                reason = "incomplete_ico"
            if not reason:
                for r in annotations[pid]:
                    label, user = r["Label"], r["UserID"]
                    failure = None
                    if r["PMCID"] != item["PMCID"]:
                        failure = "annotation_article_mismatch"
                    elif r["Valid Label"].lower() not in {"1", "true"}:
                        failure = "unverified_label"
                    elif LABELS.get(r["Label Code"]) != label:
                        failure = "invalid_label_code"
                    else:
                        votes[user].add(label)
                        if r["Valid Reasoning"].lower() not in {"1", "true"}:
                            failure = "unverified_reasoning"
                        else:
                            span, method = confirmed_span(text, r)
                            if span:
                                by_label[label].add(span)
                                checks[method] += 1
                            else:
                                failure = method
                    if failure:
                        exclusions.append(
                            {
                                **identity,
                                "level": "annotation",
                                "source_row": r[""],
                                "user_id": user,
                                "reason": failure,
                            }
                        )
                counts = Counter(next(iter(v)) for v in votes.values() if len(v) == 1)
                if not counts:
                    reason = "no_valid_independent_votes"
                else:
                    label, n = counts.most_common(1)[0]
                    if n * 2 <= len(votes):
                        reason = "no_strict_annotator_majority"
                    elif not by_label[label]:
                        reason = "no_verified_matching_span"
            if reason:
                exclusions.append({**identity, "level": "prompt", "reason": reason})
                continue
            prompt_lists[split].append(public)
            gold_lists[split].append(
                {
                    **identity,
                    "label": label,
                    "spans": [{"start": a, "end": b} for a, b in sorted(by_label[label])],
                }
            )
    for split in SPLITS:
        write_rows(output / "runtime" / f"{split}.jsonl", prompt_lists[split])
        write_rows(output / "gold" / f"{split}.jsonl", gold_lists[split])
    for article in sorted(splits):
        metadata.append(article_metadata(base, article))
    metadata_by_id = {m["pmcid"]: m for m in metadata}
    by_pmid = defaultdict(set)
    for m in metadata:
        if m["pmid"]:
            by_pmid[m["pmid"]].add(splits[m["pmcid"]])
    if any(len(s) > 1 for s in by_pmid.values()):
        raise ValueError("Duplicate PMID across Evidence Inference splits")
    write_rows(output / "runtime" / "metadata.jsonl", metadata)
    write_rows(output / "audit" / "exclusions.jsonl", exclusions)
    stats = {
        "combined_split_articles": dict(Counter(splits.values())),
        "source_prompts": len(rows),
        "source_annotation_rows": sum(map(len, annotations.values())),
        "retained_prompts": {s: len(v) for s, v in prompt_lists.items()},
        "offset_validation": dict(checks),
        "exclusions_by_level_reason": {
            level: dict(Counter(r["reason"] for r in exclusions if r["level"] == level))
            for level in ("annotation", "prompt")
        },
    }
    write_json(reports / "data-audit.json", stats)
    return prompt_lists, metadata_by_id, splits, stats


def drug_dictionary():
    path = Path(__file__).resolve().parent.parent / "resources" / "orange-book-ingredients.tsv"
    names = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            name = key(row["ingredient"])
            names[name] = row
    with path.with_name("rxnorm-ingredients.tsv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["atc"].startswith(("A11", "A12", "V06")):
                continue
            for synonym in (row["ingredient"], row["atc_name"]):
                name = key(synonym)
                if name:
                    names[name] = {**names.get(name, {}), **row}
    return names


def drug_mentions(arm, dictionary):
    words = re.findall(r"[^\W_]+", key(arm))
    found = {}
    for i in range(len(words)):
        for j in range(min(len(words), i + 6), i, -1):
            space = " ".join(words[i:j])
            row = dictionary.get(space) or dictionary.get("-".join(words[i:j]))
            if row:
                found[space] = row
                break
    return found


NON_DRUG_CONTEXT = re.compile(
    r"\b(?:diet\w*|exercise|education\w*|counsel\w*|monitor\w*|"
    r"stents?|eluting|coated|coating|catheters?|surgery|surgical|"
    r"training|depriv\w*|restriction|withdraw\w*|discontinu\w*|without|free|"
    r"supplement\w*|nutrit\w*|micronutrient\w*|beverage|food|dentin|autograft|"
    r"placebo containing|placebo matching|insulin resistance)\b"
)

AMBIGUOUS_INGREDIENT = re.compile(
    r"^(?:air|alcohol|amino acids|calcium|carbon|copper|dextrose|ethanol|gelatin|glucose|"
    r"iron|lactate|magnesium|nitrogen|oil|oxygen|phosphate|potassium|silver|sodium|starch|"
    r"sucrose|titanium|water|zinc|vitamin .+|.+ (?:juice|oil|extract))$"
)


def drug_matches(intervention, comparator, dictionary):
    if NON_DRUG_CONTEXT.search(intervention):
        return []
    drugs = drug_mentions(intervention, dictionary)
    control = drug_mentions(comparator, dictionary)
    control_ingredients = {row["ingredient"] for row in control.values()}
    return [
        row
        for name, row in drugs.items()
        if row["ingredient"] not in control_ingredients and not AMBIGUOUS_INGREDIENT.fullmatch(name)
    ]


def prepare_pairs(prompts, output):
    dictionary = drug_dictionary()
    counts, duplicates = {}, []
    for split in SPLITS:
        groups = defaultdict(list)
        for item in prompts[split]:
            groups[(item["pmcid"], key(item["intervention"]), key(item["comparator"]))].append(item)
        pairs = []
        for (article, intervention, comparator), items in sorted(groups.items()):
            distinct = {}
            for item in sorted(items, key=lambda p: int(p["prompt_id"])):
                normalized = key(item["outcome"])
                if normalized in distinct:
                    duplicates.append(
                        {
                            "split": split,
                            "prompt_id": item["prompt_id"],
                            "alias_of": distinct[normalized],
                        }
                    )
                else:
                    distinct[normalized] = item["prompt_id"]
            drugs = drug_matches(intervention, comparator, dictionary)
            for a, b in itertools.combinations(distinct.values(), 2):
                pairs.append(
                    {
                        "pmcid": article,
                        "prompt_ids": [a, b],
                        "drug_trial": True if drugs else None,
                        "drug_matches": drugs,
                    }
                )
        drug_pairs = [p for p in pairs if p["drug_trial"]]
        counts[split] = {
            "pairs": len(pairs),
            "paired_articles": len({p["pmcid"] for p in pairs}),
            "drug_pairs": len(drug_pairs),
            "articles_with_drug_pairs": len({p["pmcid"] for p in drug_pairs}),
            "unclassified_pairs": len(pairs) - len(drug_pairs),
        }
        write_rows(output / "pairs" / f"{split}.jsonl", pairs)
    write_rows(output / "audit" / "duplicate-outcomes.jsonl", duplicates)
    return counts


def token_offsets(text, tokens):
    result, pos = [], 0
    for token in tokens:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if not text.startswith(token, pos):
            return None
        end = pos + len(token)
        result.append([pos, end])
        pos = end
    return result if not text[pos:].strip() else None


def prepare_ebm(archive, metadata, splits, output):
    held_out = {pmc for pmc, subset in splits.items() if subset in {"validation", "test"}}
    crosswalk_path = (
        Path(__file__).resolve().parent.parent / "resources" / "pmc-held-out-idconv.json"
    )
    crosswalk = {
        r["pmcid"]: r for r in json.loads(crosswalk_path.read_text(encoding="utf-8"))["records"]
    }
    held_pmids, no_pmid = set(), []
    for pmc in sorted(held_out):
        pmid = metadata[pmc]["pmid"]
        if not (pmid or "").isdigit():
            record = crosswalk.get(pmc)
            if (
                not record
                or not record.get("doi")
                or record["doi"].casefold() != (metadata[pmc]["doi"] or "").casefold()
            ):
                raise ValueError(f"Missing verified PMCID/DOI crosswalk for {pmc}")
            pmid = record.get("pmid")
        if pmid:
            held_pmids.add(str(pmid))
        else:
            no_pmid.append(pmc)

    # EBM-NLP only contains PMID-indexed abstracts. Independently screen titles, including
    # conference abstracts and corrections that NCBI's identifier service maps only to a DOI.
    def title_key(value):
        return re.sub(r"[\W_]+", "", key(value))

    held_titles = {title_key(metadata[pmc]["title"]) for pmc in held_out if metadata[pmc]["title"]}
    docs, labels = defaultdict(dict), defaultdict(dict)
    # One streaming pass avoids extracting untrusted tar paths or unpacking 100,000 files.
    with tarfile.open(archive, "r|gz") as files:
        for member in files:
            if not member.isfile():
                continue
            doc = re.fullmatch(r"ebm_nlp_2_00/documents/(\d+)\.(tokens|txt)", member.name)
            lab = re.fullmatch(
                r"ebm_nlp_2_00/annotations/aggregated/starting_spans/outcomes/"
                r"(train|test/gold)/(\d+)\.AGGREGATED\.ann",
                member.name,
            )
            if doc:
                pmid, field = doc.groups()
                docs[pmid][field] = files.extractfile(member).read().decode("utf-8")
            elif lab:
                split, pmid = lab.groups()
                values = files.extractfile(member).read().decode("utf-8").split()
                labels[split.split("/")[0]][pmid] = list(map(int, values))
    if labels["train"].keys() & labels["test"].keys():
        raise ValueError("EBM-NLP test and train share PMIDs")
    audit, stats = [], {}
    for split in ("train", "test"):
        kept = []
        for pmid, tags in sorted(labels[split].items()):
            source = docs[pmid]
            tokens = source.get("tokens", "").splitlines()
            raw = source.get("txt", "")
            reason = None
            if pmid in held_pmids:
                reason = "ei_held_out_pmid"
            elif raw and title_key(raw.splitlines()[0]) in held_titles:
                reason = "ei_held_out_title"
            elif not tags or len(tokens) != len(tags) or not set(tags) <= {0, 1}:
                reason = "invalid_token_labels"
            else:
                offsets = token_offsets(raw, tokens)
                if offsets is None:
                    reason = "token_source_offset_mismatch"
            if reason:
                audit.append({"pmid": pmid, "ebm_split": split, "reason": reason})
            else:
                kept.append(
                    {
                        "pmid": pmid,
                        "text": raw,
                        "tokens": tokens,
                        "labels": tags,
                        "offsets": offsets,
                    }
                )
        write_rows(output / "ebm" / f"{split}.jsonl", kept)
        stats[split] = {
            "source": len(labels[split]),
            "kept": len(kept),
            "excluded": dict(Counter(x["reason"] for x in audit if x["ebm_split"] == split)),
        }
    write_rows(output / "audit" / "auxiliary-exclusions.jsonl", audit)
    stats["ei_held_out_identity"] = {
        "split_articles": len(held_out),
        "pmids": len(held_pmids),
        "ncbi_records_without_pmid": no_pmid,
    }
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    base, archive = download(args.raw)
    prompts, metadata, splits, stats = prepare_core(base, args.output, args.reports)
    stats["paired_evaluation"] = prepare_pairs(prompts, args.output)
    print("Evidence Inference preparation complete.", flush=True)
    stats["auxiliary"] = prepare_ebm(archive, metadata, splits, args.output)
    stats["revisions"] = {"evidence_inference": EI_REV, "ebm_nlp": EBM_REV, "ebm_sha256": EBM_HASH}
    write_json(args.reports / "data-audit.json", stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

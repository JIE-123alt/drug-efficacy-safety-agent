"""Regenerate the names-only FDA Orange Book subgroup dictionary from the pinned archive."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("resources/orange-book-ingredients.tsv")
    )
    parser.add_argument(
        "--rxnorm", type=Path, help="Prescribable RxNorm getAllConceptsByTTY JSON (IN and PIN)"
    )
    parser.add_argument(
        "--rxclass",
        type=Path,
        help="Folder of RxClass ATC classMembers JSON responses for the 14 top-level classes",
    )
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        product_bytes = archive.read("products.txt")
    rows = csv.DictReader(io.StringIO(product_bytes.decode("cp1252")), delimiter="~")
    identifiers = {}
    for row in rows:
        application = row["Appl_Type"] + row["Appl_No"]
        for component in row["Ingredient"].split(";"):
            name = component.strip().casefold()
            if name:
                identifiers[name] = min(identifiers.get(name, application), application)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["ingredient", "example_application"])
        writer.writerows(sorted(identifiers.items()))
    print("products.txt SHA-256", hashlib.sha256(product_bytes).hexdigest())
    print("Archived active ingredient names", len(identifiers))
    if args.rxnorm and args.rxclass:
        data = json.loads(args.rxnorm.read_text(encoding="utf-8"))
        names = {r["rxcui"]: r for r in data["minConceptGroup"]["minConcept"]}
        classes = defaultdict(set)
        for code in "ABCDGHJLMNPRSV":
            path = args.rxclass / f"{code}.json"
            for member in json.loads(path.read_text(encoding="utf-8"))["drugMemberGroup"][
                "drugMember"
            ]:
                rxcui = member["minConcept"]["rxcui"]
                attr = {a["attrName"]: a["attrValue"] for a in member["nodeAttr"]}
                if rxcui in names:
                    classes[rxcui].add((attr["SourceId"], attr["SourceName"].casefold()))
        path = args.output.with_name("rxnorm-ingredients.tsv")
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(["ingredient", "rxcui", "tty", "atc", "atc_name"])
            writer.writerows(
                sorted(
                    (names[c]["name"].casefold(), c, names[c]["tty"], code, name)
                    for c, links in classes.items()
                    for code, name in links
                )
            )
        print("RxNorm response SHA-256", hashlib.sha256(args.rxnorm.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

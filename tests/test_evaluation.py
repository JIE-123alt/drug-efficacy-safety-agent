"""Regression checks against the real prepared walkthrough and published scores."""

import json
import unittest
from pathlib import Path

from outcomecheck.evaluate import article_text, load_split, matches, rows, span
from outcomecheck.publications import cached_publication_file


DATA = Path("data/prepared")
SCORES = Path("reports/evaluation.json")


class EvaluationTests(unittest.TestCase):
    @unittest.skipUnless((DATA / "pairs/test.jsonl").is_file(), "run data preparation first")
    def test_walkthrough_and_split_isolation(self):
        rosters = {s: load_split(DATA, s) for s in ("train", "validation", "test")}
        article_sets = [{p["pmcid"] for p in prompts.values()} for prompts, _ in rosters.values()]
        self.assertTrue(all(a.isdisjoint(b) for i, a in enumerate(article_sets) for b in article_sets[i + 1:]))
        self.assertIn("PMC4015540", article_sets[0])
        self.assertTrue(any({p.left, p.right} == {"10936", "10941"} for p in rosters["train"][1]))

        gold = {str(r["prompt_id"]): r for r in rows(DATA / "gold/train.jsonl")}
        pain, somnolence = gold["10936"], gold["10941"]
        self.assertEqual(pain["label"], "significantly decreased")
        self.assertEqual(somnolence["label"], "significantly increased")
        article_path = DATA / "runtime" / "articles" / "PMC4015540.txt"
        cached_publication_file("PMC4015540", "txt_files", article_path)
        article = article_text(DATA, "PMC4015540")
        spans = [span(s) for s in somnolence["spans"]]
        start, end = spans[0]
        self.assertIn("somnolence", article[start:end].lower())
        self.assertTrue(matches((start, end), spans))

    @unittest.skipUnless(SCORES.is_file(), "run held-out evaluation first")
    def test_published_denominators_and_exact_worklist_match(self):
        result = json.loads(SCORES.read_text(encoding="utf8"))
        all_modes = result["results"]["all"]
        quota = result["coverage_controls"]["test_quota"]
        for m in ("encoder", "verified"):
            c = all_modes["matched"][m]
            self.assertEqual(c["answered"], quota)
            self.assertEqual(c["answered"] + c["review"], 2 * c["pairs"])
            self.assertLessEqual(c["both_correct"], c["both_answered"])
            self.assertLessEqual(2 * c["both_answered"], c["answered"])
            self.assertLessEqual(c["answered"], all_modes["native"][m]["answered"])
            self.assertEqual(c["both_correct"], result["matched_evidence_sensitivity"]["0.5"][m])
            self.assertLessEqual(result["matched_evidence_sensitivity"]["0.75"][m], c["both_correct"])
            self.assertLessEqual(c["both_correct"], result["matched_evidence_sensitivity"]["0.25"][m])
            per_article = result["matched_correct_and_total_by_article"][m].values()
            self.assertEqual(tuple(map(sum, zip(*per_article))), (c["both_correct"], c["pairs"]))


if __name__ == "__main__":
    unittest.main()

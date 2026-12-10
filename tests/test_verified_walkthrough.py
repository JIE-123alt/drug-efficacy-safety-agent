"""Regression checks against the published walkthrough and its actual training prompts."""
import json
from pathlib import Path
import unittest

from outcomecheck.inference import TrialAgent
from outcomecheck.publications import cached_publication_file


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/prepared"
MODELS = ROOT / "artifacts/models"


def walkthrough_rows(path):
    with path.open(encoding="utf-8") as stream:
        rows = (json.loads(line) for line in stream)
        return {r["prompt_id"]:r for r in rows if str(r["prompt_id"]) in {"10936","10941"}}


@unittest.skipUnless((MODELS/"encoder.pt").is_file() and (DATA/"gold/train.jsonl").is_file(),
                     "Prepare the real datasets and fit the model first.")
class VerifiedWalkthrough(unittest.TestCase):
    def test_no_stated_result_contradicts_the_annotations_and_answers_cite_verifiable_text(self):
        qs = walkthrough_rows(DATA/"runtime/train.jsonl")
        refs = walkthrough_rows(DATA/"gold/train.jsonl")
        article_path = DATA/"runtime/articles/PMC4015540.txt"
        cached_publication_file("PMC4015540", "txt_files", article_path)
        article = article_path.read_bytes().decode("utf-8")
        agent = TrialAgent(MODELS)
        findings = agent.answer_pair(article,qs["10936"],qs["10941"])
        for finding in findings:
            pid = finding["prompt_id"]
            with self.subTest(prompt=pid):
                # A classifier result that disagrees with the annotation must reach a pharmacist, not the brief.
                if finding["classifier_label"] != refs[pid]["label"]:
                    self.assertTrue(finding["review"])
                if finding["review"]:
                    self.assertIsNone(finding["label"])
                    self.assertIsNone(finding["citation"])
                    self.assertTrue(finding["reason"])
                    continue
                self.assertEqual(finding["label"],refs[pid]["label"])
                citation = finding["citation"]
                self.assertEqual(citation["text"],article[citation["start"]:citation["end"]])
                self.assertIn(qs[pid]["outcome"].strip().casefold(),citation["text"].casefold())


if __name__=="__main__":
    unittest.main()

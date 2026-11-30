"""Regression checks against the published walkthrough and its actual training prompts."""
import json
from pathlib import Path
import unittest

from outcomecheck.inference import TrialAgent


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
    def test_both_outcomes_match_the_training_annotations_and_have_verifiable_citations(self):
        qs = walkthrough_rows(DATA/"runtime/train.jsonl")
        refs = walkthrough_rows(DATA/"gold/train.jsonl")
        article_path = DATA/"runtime/articles/PMC4015540.txt"
        if not article_path.is_file():
            self.skipTest("The original article text is downloaded on demand and is not bundled.")
        article = article_path.read_bytes().decode("utf-8")
        agent = TrialAgent(MODELS)
        findings = agent.answer_pair(article,qs["10936"],qs["10941"])
        for finding in findings:
            pid = finding["prompt_id"]
            self.assertFalse(finding["review"])
            self.assertEqual(finding["label"],refs[pid]["label"])
            citation = finding["citation"]
            self.assertEqual(citation["text"],article[citation["start"]:citation["end"]])
            self.assertIn(qs[pid]["outcome"].strip().casefold(),citation["text"].casefold())


if __name__=="__main__":
    unittest.main()

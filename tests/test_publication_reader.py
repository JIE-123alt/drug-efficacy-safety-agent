"""Regression checks against published data. No generated questions or patient records."""

import unittest

from outcomecheck.publications import WALKTHROUGH, abstract, publication, walkthrough


class PublicationReaderTests(unittest.TestCase):
    def test_walkthrough_uses_requested_prompts_and_endpoint(self):
        brief = walkthrough()
        pain, safety = brief["findings"]
        self.assertEqual([x["prompt_id"] for x in (pain, safety)], ["10936", "10941"])
        self.assertEqual((brief["intervention"], brief["comparator"]), ("Duloxetine", "Placebo"))
        self.assertEqual(pain["table"]["id"], "t2")
        self.assertIn("week 12", pain["context"][pain["focus"]])
        self.assertIn("−2.47", pain["columns"][0]["value"])
        self.assertIn("−1.61", pain["columns"][1]["value"])
        self.assertIn("Mean change (SE)", pain["columns"][1]["headings"])

    def test_somnolence_uses_adverse_events_column_block(self):
        safety = walkthrough()["findings"][1]
        groups = [c["headings"] for c in safety["columns"]]
        self.assertTrue(all("Adverse events" in g for g in groups))
        self.assertIn("Placebo (n = 167)", groups[1])
        self.assertEqual(safety["columns"][0]["value"], "37 (21.6%*)")
        self.assertEqual(safety["columns"][1]["value"], "14 (8.4%)")
        other_half = [c for c in safety["table"]["columns"] if "Adverse drug reactions" in c["headings"]]
        self.assertTrue(any("Placebo (n = 167)" in c["headings"] and c["value"] == "7.8" for c in other_half))
        self.assertIn("0.0007", safety["context"][safety["focus"]])

    def test_abstract_keeps_source_characters(self):
        text = abstract(publication(WALKTHROUGH))
        self.assertIn("combined duloxetine (−2.47 ± 0.18)", text)


if __name__ == "__main__":
    unittest.main()

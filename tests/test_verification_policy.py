"""The verified mode's threshold rule and its saved validation calibration."""

import json
import unittest
from pathlib import Path

from outcomecheck.calibrate import fit
from outcomecheck.evaluate import rows
from outcomecheck.verify import GROUPS, finding_group


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "artifacts/models"
PREDICTIONS = ROOT / "artifacts/predictions"


def ranked(group, outcomes):
    """Answers in descending probability; True marks a correct label."""
    return [(group, 1 - i / 100, ok) for i, ok in enumerate(outcomes)]


class ThresholdRule(unittest.TestCase):
    def test_cut_is_the_lowest_probability_keeping_target_precision(self):
        scored = ranked("null", [True] * 9 + [False] + [False] * 5)
        cut = fit(scored, target_percent=90, minimum=5)["null"]
        self.assertEqual(cut, scored[9][1])  # 9 of 10 correct; one more drops below 90%

    def test_groups_are_fitted_separately_and_unreachable_targets_never_answer(self):
        scored = ranked("null", [True] * 10) + ranked("directional", [False] * 10)
        thresholds = fit(scored, target_percent=90, minimum=5)
        self.assertEqual(thresholds["null"], scored[9][1])
        self.assertIsNone(thresholds["directional"])

    def test_minimum_count_prevents_a_cut_from_a_few_lucky_answers(self):
        scored = ranked("null", [True] * 4 + [False] * 6)
        self.assertIsNone(fit(scored, target_percent=90, minimum=5)["null"])

    def test_tied_probabilities_are_answered_together(self):
        scored = ranked("null", [True] * 9) + [("null", 0.5, True), ("null", 0.5, False), ("null", 0.5, False)]
        # Taking the 0.5 tie would answer 12 at 10/12 precision, so the cut stays above it.
        self.assertEqual(fit(scored, target_percent=90, minimum=5)["null"], scored[8][1])


@unittest.skipUnless((MODELS / "verification.json").is_file(), "run python -m outcomecheck.calibrate first")
class SavedCalibration(unittest.TestCase):
    def test_calibration_matches_the_encoder_and_every_verified_answer_respects_it(self):
        manifest = json.loads((MODELS / "verification.json").read_text(encoding="utf-8"))
        training = json.loads((MODELS / "training.json").read_text(encoding="utf-8"))
        reader = json.loads((MODELS / "direction.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["encoder_sha256"], training["encoder_sha256"])
        self.assertEqual(manifest["direction_sha256"], reader["direction_sha256"])
        thresholds = manifest["thresholds"]
        self.assertEqual(set(thresholds), set(GROUPS))
        for split in ("validation", "test"):
            path = PREDICTIONS / f"{split}.verified.jsonl"
            if not path.is_file():
                continue
            for row in rows(path):
                with self.subTest(split=split, prompt=row["prompt_id"], partner=row["other_prompt_id"]):
                    self.assertTrue(row["reason"])
                    self.assertEqual(row["direction_sha256"], reader["direction_sha256"])
                    if not row["review"]:
                        cut = thresholds[finding_group(row["label"])]
                        self.assertIsNotNone(cut)
                        self.assertGreaterEqual(row["confidence"], cut)
                        self.assertEqual(row["confidence"], row["classifier_probability"])


if __name__ == "__main__":
    unittest.main()

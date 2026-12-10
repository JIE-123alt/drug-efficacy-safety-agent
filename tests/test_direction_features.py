import unittest

import numpy as np

from outcomecheck.direction import (COMPARATOR, INTERVENTION, OUTCOME, P_NOT_SIGNIFICANT, P_OTHER,
                                    P_SIGNIFICANT, anchored_terms, arm_words, arms_with_short_forms,
                                    class_probabilities, flip_columns, masked, names_an_arm,
                                    outcome_words, replace_pvalues, short_forms, swapped, text_pipeline,
                                    with_swaps)


class PValues(unittest.TestCase):
    def test_reported_p_values_map_to_their_significance(self):
        cases = {
            "P < 0.001.": P_SIGNIFICANT, "p=.04": P_SIGNIFICANT, "P = 0·03": P_SIGNIFICANT,
            "p ≤ 0.05": P_SIGNIFICANT, "P-value of 0.02": P_SIGNIFICANT, "P values < .01": P_SIGNIFICANT,
            "p = 0.32": P_NOT_SIGNIFICANT, "P>0.05": P_NOT_SIGNIFICANT, "p = 0.05": P_NOT_SIGNIFICANT,
            "p was 0.4": P_NOT_SIGNIFICANT, "p < 0.1": P_OTHER, "p > 0.01": P_OTHER,
        }
        for text, token in cases.items():
            with self.subTest(text=text):
                # A sentence's closing full stop stays; the P value itself becomes one token.
                self.assertEqual(replace_pvalues(text).strip(" .").split(), [token])

    def test_other_numbers_are_left_alone(self):
        self.assertEqual(replace_pvalues("pain fell by 0.05 points"), "pain fell by 0.05 points")


class Masking(unittest.TestCase):
    q = {"intervention": "Insulin plus metformin", "comparator": "insulin alone", "outcome": "HbA1c"}

    def test_shared_words_name_neither_arm(self):
        intervention, comparator = arm_words(self.q)
        self.assertIn("metformin", intervention)
        self.assertNotIn("insulin", intervention | comparator)

    def test_arm_mentions_become_placeholders_and_collapse(self):
        arms = arm_words(self.q)
        text = "HbA1c was lower with metformin plus insulin than with insulin alone (P<0.01)."
        result = masked(text, arms, outcome_words(self.q, arms))
        # "alone" is a stop word, so this comparator has no unique word and stays unmasked.
        self.assertEqual(result, f"{OUTCOME} was lower with {INTERVENTION} insulin than with insulin "
                                 f"alone {P_SIGNIFICANT}")
        self.assertTrue(names_an_arm(result))
        placebo = arm_words({"intervention": "aspirin", "comparator": "placebo", "outcome": "pain"})
        self.assertEqual(masked("Placebo patients had more pain than aspirin patients", placebo),
                         f"{COMPARATOR} patients had more pain than {INTERVENTION} patients")

    def test_outcome_masking_is_optional(self):
        arms = arm_words(self.q)
        self.assertTrue(masked("HbA1c fell", arms).startswith("hba1c"))

    def test_swap_exchanges_only_the_arms(self):
        text = f"{INTERVENTION} lower than {COMPARATOR} {P_SIGNIFICANT}"
        self.assertEqual(swapped(text), f"{COMPARATOR} lower than {INTERVENTION} {P_SIGNIFICANT}")
        self.assertEqual(swapped(swapped(text)), text)
        self.assertFalse(names_an_arm("no arm here"))


class AnchoredTerms(unittest.TestCase):
    def test_words_near_an_arm_are_tied_to_it(self):
        features = anchored_terms(f"pain was lower in the {COMPARATOR} group")
        self.assertIn("lower<" + COMPARATOR, features)
        self.assertIn("lower~the<" + COMPARATOR, features)
        self.assertIn(f"{COMPARATOR}>group", features)
        self.assertIn("pain was", features)
        self.assertNotIn("pain<" + COMPARATOR, features)  # outside the window

    def test_than_and_in_the_stay_distinct(self):
        than = anchored_terms(f"higher than {COMPARATOR}")
        in_the = anchored_terms(f"higher in the {COMPARATOR}")
        self.assertIn("higher<" + COMPARATOR, than)
        self.assertNotIn("higher~the<" + COMPARATOR, than)
        self.assertIn("higher~the<" + COMPARATOR, in_the)

    def test_scanning_stops_at_the_other_arm(self):
        features = anchored_terms(f"{INTERVENTION} {COMPARATOR} lower")
        self.assertNotIn(f"{INTERVENTION}>lower", features)
        self.assertIn(f"{COMPARATOR}>lower", features)

    def test_swapping_arms_swaps_their_features(self):
        def exchange(feature):
            return feature.replace(INTERVENTION, "@").replace(COMPARATOR, INTERVENTION).replace("@", COMPARATOR)

        text = f"{INTERVENTION} reduced pain versus {COMPARATOR} xxpsig"
        self.assertEqual(sorted(map(exchange, anchored_terms(text))), sorted(anchored_terms(swapped(text))))


class SwapAndSymmetry(unittest.TestCase):
    def test_only_texts_that_name_an_arm_are_swapped(self):
        texts, labels, weights = with_swaps(
            [f"{INTERVENTION} lower", "pain lower"], ["significantly decreased"] * 2, [0.5, 1.0])
        self.assertEqual(texts[2:], [f"{COMPARATOR} lower"])
        self.assertEqual(labels[2:], ["significantly increased"])
        self.assertEqual(weights[2:], [0.5])

    def test_symmetric_reading_mirrors_exactly(self):
        increased, decreased = "significantly increased", "significantly decreased"
        texts = [f"{INTERVENTION} higher than {COMPARATOR}", f"{COMPARATOR} higher than {INTERVENTION}",
                 f"{INTERVENTION} lower than {COMPARATOR}", f"{COMPARATOR} lower than {INTERVENTION}",
                 "no difference between groups", "similar in both groups"] * 3
        labels = [increased, decreased, decreased, increased,
                  "no significant difference", "no significant difference"] * 3
        model = text_pipeline().fit(texts, labels)
        text = f"{INTERVENTION} was higher than {COMPARATOR}"
        p = class_probabilities(model, [text, swapped(text)], symmetric=True)
        self.assertTrue(np.allclose(p[0], p[1][flip_columns(model.classes_)]))
        self.assertEqual(model.classes_[p[0].argmax()], increased)
        plain = class_probabilities(model, ["similar in both groups"], symmetric=True)
        self.assertTrue(np.allclose(plain, model.predict_proba(["similar in both groups"])))


class ShortForms(unittest.TestCase):
    article = ("Patients received dexmedetomidine (DEX) or normal saline (NS). Doses were 1 (mg) "
               "per kg in group (n = 20). DEX reduced pain.")

    def test_defined_short_forms_join_their_arm(self):
        self.assertEqual(short_forms(self.article, {"dexmedetomidine"}), {"dex"})
        q = {"intervention": "dexmedetomidine", "comparator": "normal saline", "outcome": "pain"}
        intervention, comparator = arms_with_short_forms(q, self.article)
        self.assertIn("dex", intervention)
        self.assertIn("ns", comparator)
        self.assertEqual(masked("DEX reduced pain versus NS", (intervention, comparator)),
                         f"{INTERVENTION} reduced pain versus {COMPARATOR}")

    def test_short_form_claimed_by_both_arms_is_dropped(self):
        article = "dexmedetomidine dose (DD) and dexamethasone dose (DD) were compared"
        q = {"intervention": "dexmedetomidine", "comparator": "dexamethasone", "outcome": "pain"}
        intervention, comparator = arms_with_short_forms(q, article)
        self.assertNotIn("dd", intervention | comparator)


if __name__ == "__main__":
    unittest.main()

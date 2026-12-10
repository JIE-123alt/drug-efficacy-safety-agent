"""The decision trace must show the decision the agent actually made, and the test bench must stay on
the validation split."""
import json
import math
import threading
import unittest
from http.server import ThreadingHTTPServer
from itertools import islice
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from outcomecheck.retrieval import ArticleIndex
from outcomecheck.verify import PASSED, check, checks


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/prepared"
MODELS = ROOT / "artifacts/models"
SAVED = ROOT / "artifacts/predictions/validation.verified.jsonl"
PAIRS = 30


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def article(pmcid):
    return (DATA / "runtime/articles" / f"{pmcid}.txt").read_bytes().decode("utf-8")


def saved_pairs(limit):
    """The first `limit` validation pairs, as (question, rival, saved prediction) for both sides."""
    prompts = {str(r["prompt_id"]): r for r in rows(DATA / "runtime/validation.jsonl")}
    seen, pairs = set(), []
    for p in rows(SAVED):
        key = frozenset((str(p["prompt_id"]), str(p["other_prompt_id"])))
        if key in seen:
            continue
        seen.add(key)
        pairs.append((prompts[str(p["prompt_id"])], prompts[str(p["other_prompt_id"])]))
        if len(pairs) == limit:
            break
    return pairs, {str(p["prompt_id"]): p for p in rows(SAVED)}


@unittest.skipUnless((DATA / "runtime/validation.jsonl").is_file() and SAVED.is_file(),
                     "Prepare the datasets and generate validation predictions first.")
class ChecksAndSearch(unittest.TestCase):
    def test_check_reports_the_first_failing_check_of_the_trace(self):
        pairs, _ = saved_pairs(PAIRS)
        compared = 0
        for q, rival in pairs:
            index = ArticleIndex(article(q["pmcid"]))
            for i in index.rank(q, 10):
                listed = checks(q, rival, index.passages[i])
                failed = next((c["reason"] for c in listed if not c["passed"]), None)
                self.assertEqual(check(q, rival, index.passages[i]), (False, failed) if failed else (True, PASSED))
                compared += 1
        self.assertGreater(compared, 200)

    def test_scored_search_keeps_the_ranking_order(self):
        pairs, _ = saved_pairs(10)
        for q, _ in pairs:
            index = ArticleIndex(article(q["pmcid"]))
            scored = index.scored(q, 10)
            self.assertEqual([i for i, _ in scored], index.rank(q, 10))
            self.assertEqual([s for _, s in scored], sorted((s for _, s in scored), reverse=True))


@unittest.skipUnless((MODELS / "encoder.pt").is_file() and (MODELS / "direction.joblib").is_file()
                     and SAVED.is_file(), "Fit the models and generate validation predictions first.")
class TraceReproducesTheAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from outcomecheck.inference import TrialAgent
        cls.agent = TrialAgent(str(MODELS))
        pairs, cls.saved = saved_pairs(PAIRS)
        cls.traced = [result for q, rival in pairs
                      for result in cls.agent.explain_pair(article(q["pmcid"]), q, rival)]

    def test_each_trace_matches_the_saved_validation_decision(self):
        answered = 0
        for row, trace in self.traced:
            saved = self.saved[row["prompt_id"]]
            with self.subTest(prompt=row["prompt_id"]):
                for field in ("label", "review", "reason", "classifier_label"):
                    self.assertEqual(row.get(field), saved.get(field))
                self.assertEqual(trace["decision"]["answered"], not saved["review"])
                self.assertEqual(trace["decision"]["reason"], saved["reason"])
                if trace["search"]["candidates"]:
                    chosen = [c for c in trace["search"]["candidates"] if c["chosen"]]
                    self.assertEqual(len(chosen), 1)
                    self.assertAlmostEqual(trace["decision"]["probability"], saved["classifier_probability"], places=9)
                    self.assertAlmostEqual(sum(c["relevance"] for c in trace["search"]["candidates"]), 1.0)
                    if not saved["review"]:
                        self.assertEqual((chosen[0]["start"], chosen[0]["end"]),
                                         (saved["citation"]["start"], saved["citation"]["end"]))
                answered += not saved["review"]
        self.assertGreater(answered, 0, "The sample must include answered outcomes.")

    def test_feature_contributions_add_up_to_the_readers_log_odds(self):
        for row, trace in self.traced:
            reading = trace["reading"]
            if not reading or reading["symmetric"] or "log_odds" not in reading:
                continue
            with self.subTest(prompt=row["prompt_id"]):
                p = reading["probabilities"]["reader"]
                logs = {label: math.log(value) for label, value in p.items()}
                centred = logs[reading["label"]] - sum(logs.values()) / len(logs)
                self.assertAlmostEqual(reading["log_odds"]["total"], centred, places=6)
                self.assertTrue(all(f["weight"] > 0 for f in reading["toward"]))
                self.assertTrue(all(f["weight"] < 0 for f in reading["against"]))


@unittest.skipUnless((MODELS / "encoder.pt").is_file() and SAVED.is_file() and (DATA / "gold/validation.jsonl").is_file(),
                     "Fit the models and generate validation predictions first.")
class BenchStaysOnValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from outcomecheck import demo
        cls.demo = demo
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), demo.Reader)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def get(self, path):
        try:
            with urlopen(self.base + path, timeout=300) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            return error.code, json.load(error)

    def test_bench_lists_validation_outcomes_only(self):
        status, body = self.get("/api/bench")
        self.assertEqual(status, 200, body)
        validation = {str(r["prompt_id"]) for r in rows(DATA / "runtime/validation.jsonl")}
        test = {str(r["prompt_id"]) for r in rows(DATA / "runtime/test.jsonl")}
        listed = {r["prompt_id"] for r in body["rows"]}
        self.assertEqual(body["split"], "validation")
        self.assertTrue(listed and listed <= validation)
        self.assertFalse(listed & test)
        self.assertFalse(body["stale"], "Saved validation predictions belong to another model.")

    def test_bench_refuses_the_test_split(self):
        test_pair = rows(ROOT / "artifacts/predictions/test.verified.jsonl")[0]
        for path in ("/api/bench?split=test",
                     f"/api/bench-trace?prompt={test_pair['prompt_id']}&other={test_pair['other_prompt_id']}"):
            with self.subTest(path=path):
                status, body = self.get(path)
                self.assertEqual(status, 400, body)
        self.assertEqual(self.demo.BENCH_GOLD.name, "validation.jsonl")
        self.assertNotIn("gold/test", (ROOT / "outcomecheck/demo.py").read_text(encoding="utf-8"))

    def test_bench_trace_reproduces_the_saved_answer_of_the_row_opened(self):
        _, body = self.get("/api/bench")
        # An outcome paired with several others: each row must re-run with its own partner.
        seen = {}
        for r in body["rows"]:
            seen.setdefault(r["prompt_id"], []).append(r)
        shared = next(group for group in seen.values() if len(group) > 1)
        for item in [*shared[:2], next(r for r in body["rows"] if not r["review"])]:
            with self.subTest(prompt=item["prompt_id"], other=item["other_prompt_id"]):
                status, traced = self.get(f"/api/bench-trace?prompt={item['prompt_id']}&other={item['other_prompt_id']}")
                self.assertEqual(status, 200, traced)
                self.assertTrue(traced["matches_saved"])
                self.assertEqual(traced["item"]["other_prompt_id"], item["other_prompt_id"])
        self.assertEqual(body["summary"]["pairs"] * 2, body["summary"]["outcomes"])
        expert = next(r for r in rows(DATA / "gold/validation.jsonl") if str(r["prompt_id"]) == item["prompt_id"])
        self.assertEqual(traced["expert"]["label"], expert["label"])
        self.assertTrue(all(e["text"] for e in traced["expert"]["evidence"]))


if __name__ == "__main__":
    unittest.main()

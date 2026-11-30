import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from tools.molt_campaign_benchmark import METHODS, campaign_cases, evaluate, window_key


class CampaignBenchmarkTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.corpus = SimpleNamespace(
            layer=29,
            evidence_directory=self.root,
            provenance={"cache_sha256": "test"},
            vocab={"8": " supply"},
        )
        self.source = self.root / "features" / "2375.json"
        self.source.parent.mkdir()
        self.rows = {}
        for method in METHODS:
            rows = []
            for i in range(100):
                active = i < 50
                source = i - 50 if method == "active_fuzz" and not active else i
                row = {
                    "str_tokens": [str(source), " water"],
                    "activations": [0, int(source < 50)],
                    "activating": active,
                }
                if method != "detection":
                    row["shown_text"] = (
                        f"{source}<< water>>" if active else f"<<{source}>> water"
                    )
                rows.append(row)
            self.rows[method] = {"status": "complete", "rows": rows}
        self.save()
        windows = {window_key(r): [8] for r in self.rows["detection"]["rows"]}
        self.tail = self.root / "layer-29" / "2375.json"
        self.tail.parent.mkdir()
        self.tail.write_text(json.dumps({"cache_sha256": "test", "windows": windows}))

    def save(self):
        self.source.write_text(json.dumps({"id": 2375, "methods": self.rows}))

    def test_same_cases_and_highlights_with_optional_suffix(self):
        regular = campaign_cases(self.corpus, 2375, "regular")
        extended = campaign_cases(self.corpus, 2375, "extended", self.root)
        self.assertEqual(
            [(m, text + " supply", label) for m, text, label in regular], extended
        )
        self.assertIn(("active_fuzz", "<<0>> water supply", False), extended)
        self.assertIn(("fuzz", "0<< water>> supply", True), extended)
        self.assertEqual(len(regular), 300)

    def test_shared_prompts_and_denominators(self):
        calls = []

        async def classify(kind, shown):
            calls.append((kind, shown))
            return True

        scores = asyncio.run(
            evaluate(campaign_cases(self.corpus, 2375, "regular"), classify)
        )
        self.assertEqual(len(calls), len(set(calls)))
        self.assertEqual(len(calls), 250)
        for method in METHODS:
            self.assertEqual(
                scores[method], {"correct": 50, "total": 100, "accuracy": 0.5}
            )

    def test_judge_failure_cannot_produce_a_partial_accuracy(self):
        async def classify(kind, shown):
            if shown == "0 water":
                raise ValueError("Invalid judge response")
            return True

        with self.assertRaises(ExceptionGroup) as failure:
            asyncio.run(
                evaluate(campaign_cases(self.corpus, 2375, "regular"), classify)
            )
        self.assertIsInstance(failure.exception.exceptions[0], ValueError)

    def test_incomplete_or_unbalanced_methods(self):
        for change in ("missing", "unbalanced", "incomplete"):
            with self.subTest(change=change):
                method = json.loads(json.dumps(self.rows["fuzz"]))
                if change == "missing":
                    method["rows"].pop()
                elif change == "unbalanced":
                    method["rows"][0]["activating"] = False
                else:
                    method["status"] = "failed"
                self.source.write_text(
                    json.dumps({"id": 2375, "methods": {**self.rows, "fuzz": method}})
                )
                with self.assertRaisesRegex(ValueError, "50 positive"):
                    campaign_cases(self.corpus, 2375, "regular")

    def test_mismatched_cache_and_missing_window(self):
        self.corpus.provenance["cache_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "different campaign"):
            campaign_cases(self.corpus, 2375, "extended", self.root)
        self.corpus.provenance["cache_sha256"] = "test"
        self.tail.write_text(json.dumps({"cache_sha256": "test", "windows": {}}))
        with self.assertRaisesRegex(ValueError, "match campaign row"):
            campaign_cases(self.corpus, 2375, "extended", self.root)
        self.tail.unlink()
        with self.assertRaisesRegex(ValueError, "No verified"):
            campaign_cases(self.corpus, 2375, "extended", self.root)
        self.assertEqual(len(campaign_cases(self.corpus, 2375, "regular")), 300)

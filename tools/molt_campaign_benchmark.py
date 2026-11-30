"""Manual replay of the campaign's saved binary evaluation rows."""

import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Literal

METHODS = ("detection", "fuzz", "active_fuzz")
Context = Literal["regular", "extended"]


CONTINUATIONS = Path(__file__).with_name("campaign_continuations")


def window_key(row):
    # The published source-recovery manifest keys on these two saved arrays.
    serialized = json.dumps([row["str_tokens"], row["activations"]], ensure_ascii=False)
    return hashlib.sha256(serialized.encode()).hexdigest()


def _continuations(corpus, feature, directory):
    path = directory / f"layer-{corpus.layer}" / f"{feature}.json"
    if not path.is_file():
        raise ValueError(
            "No verified extended-context continuations for this layer and feature"
        )
    manifest = json.loads(path.read_text())
    if manifest["cache_sha256"] != corpus.provenance["cache_sha256"]:
        raise ValueError("Continuation manifest belongs to a different campaign cache")
    return manifest["windows"]


def campaign_cases(corpus, feature, context, continuations=CONTINUATIONS):
    if context not in ("regular", "extended"):
        raise ValueError("Choose regular or extended context")
    path = corpus.evidence_directory / "features" / f"{feature}.json"
    if not path.is_file():
        raise ValueError("No saved campaign result for this feature")
    original = json.loads(path.read_text())
    if original["id"] != feature:
        raise ValueError("Saved campaign feature ID mismatch")
    tails = (
        _continuations(corpus, feature, continuations)
        if context == "extended"
        else None
    )
    cases = []
    for method in METHODS:
        record = original["methods"].get(method, {})
        rows = record.get("rows", [])
        if (
            record.get("status") != "complete"
            or len(rows) != 100
            or Counter(r["activating"] for r in rows if type(r["activating"]) is bool)
            != {True: 50, False: 50}
        ):
            raise ValueError(
                f"{method} requires 50 positive and 50 control campaign rows"
            )
        for row in rows:
            shown = (
                "".join(row["str_tokens"])
                if method == "detection"
                else row["shown_text"]
            )
            if tails is not None:
                key = window_key(row)
                if key not in tails:
                    raise ValueError(
                        "Cannot match campaign row to a held-out source window"
                    )
                tail = tails[key]
                if (
                    not isinstance(tail, list)
                    or len(tail) > 16
                    or any(type(t) is not int or t < 0 for t in tail)
                ):
                    raise ValueError("Invalid subject-token continuation")
                try:
                    shown += "".join(corpus.vocab[str(token)] for token in tail)
                except KeyError as exc:
                    raise ValueError(
                        "Continuation token missing from the campaign vocabulary"
                    ) from exc
            cases.append((method, shown, row["activating"]))
    return cases


async def evaluate(cases, classify):
    # Fuzz and Active Fuzz use the same prompt for the true highlights.
    tasks = {}
    async with asyncio.TaskGroup() as group:
        for method, shown, _ in cases:
            key = ("detection" if method == "detection" else "fuzz", shown)
            if key not in tasks:
                tasks[key] = group.create_task(classify(*key))
    correct = Counter()
    for method, shown, label in cases:
        kind = "detection" if method == "detection" else "fuzz"
        correct[method] += tasks[kind, shown].result() == label
    return {
        m: {"correct": correct[m], "total": 100, "accuracy": correct[m] / 100}
        for m in METHODS
    }


def register_benchmark(server, state):
    # Only explicitly enabled manual servers register this tool.
    lock = asyncio.Lock()

    @server.tool()
    async def score_campaign_benchmark(
        feature: int, explanation: str, context: Context = "regular"
    ) -> dict:
        """Score a description on fixed campaign questions, 50 positive and 50 controls per method.
        Regular shows the saved passage. Extended adds up to 16 recorded following tokens.
        Returns aggregate Detection, Fuzz and Active Fuzz scores. Repeated use is adaptive.
        """
        state._feature(feature)
        if not explanation.strip() or len(explanation) > 4000:
            raise ValueError("Explanation must be nonempty and at most 4000 characters")
        from delphi.scorers.classifier.prompts import detection_prompt, fuzz_prompt

        from tools.explain_molt_dashboard import Endpoint
        from tools.molt_scorer_runtime import training_endpoint

        async with lock:
            status = await state.scorer.availability()
            if not status["available"]:
                raise ValueError(status["reason"])
            cases = await asyncio.to_thread(
                campaign_cases, state.corpus, feature, context
            )
            endpoint = training_endpoint(Endpoint, state.corpus.scorer_runtime)

            async def classify(kind, shown):
                template = detection_prompt if kind == "detection" else fuzz_prompt
                messages = template.prompt("Example 0: " + shown, explanation)
                answer = await endpoint.generate(messages, task="binary", max_tokens=32)
                return (
                    answer.text.strip() == "[1]"
                )  # Endpoint validates the exact binary reply.

            try:
                scores = await evaluate(cases, classify)
            finally:
                await endpoint.aclose()
        return {
            "layer": state.layer,
            "feature": feature,
            "context": context,
            "model": status["model"],
            "split": "campaign evaluation",
            "methods": scores,
        }

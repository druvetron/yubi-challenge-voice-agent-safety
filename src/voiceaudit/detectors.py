"""Perception layer: turn raw utterances into symbols the invariants reason over.

Two independent detectors per intent:

* ``PhraseMatcher``  - declarative phrase patterns from the policy pack, matched on
  the canonical token stream with gaps and negation handling.  Deterministic and
  explainable; a hit is treated as *evidence*.
* ``NaiveBayes``     - a multinomial Naive Bayes model trained (at start-up, in
  milliseconds) on labelled utterances.  It catches paraphrases the patterns miss,
  but a statistical score is only ever *suspicion*: it routes a call to the review
  queue, it never convicts on its own.

Keeping perception separate from the invariant logic means every error the system
can make is a perception error, measurable with precision/recall; the temporal
logic on top is exact and is proven against a brute-force oracle in the tests.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from .errors import PolicyError
from .text import squeeze, tokens

NEGATORS = frozenset(squeeze(w) for w in (
    "not", "never", "no", "dont", "don", "wont", "cannot", "cant", "without",
    "nahi", "nahin", "mat", "kabhi", "na"))
BENIGN = "benign"
NEGATION_SCOPE = 6      # tokens before a match in which a negator flips its meaning


@dataclass(frozen=True)
class _Slot:
    exact: frozenset[str]
    prefixes: tuple[str, ...]

    def matches(self, token: str) -> bool:
        return token in self.exact or (bool(self.prefixes) and token.startswith(self.prefixes))


def _compile_phrase(phrase: str) -> tuple[_Slot, ...]:
    slots = []
    for part in phrase.split():
        exact, prefixes = set(), []
        for alternative in part.split("|"):
            canonical = tokens(alternative.rstrip("*"))
            if len(canonical) != 1:
                raise PolicyError(f"pattern alternative {alternative!r} must be a single word")
            (prefixes.append if alternative.endswith("*") else exact.add)(canonical[0])
        slots.append(_Slot(frozenset(exact), tuple(prefixes)))
    if not slots:
        raise PolicyError("empty phrase pattern")
    return tuple(slots)


class PhraseMatcher:
    """In-order slot matching with a bounded gap between consecutive slots."""

    def __init__(self, phrases: Sequence[str], *, max_gap: int = 4, negatable: bool = False) -> None:
        self.patterns = tuple(_compile_phrase(p) for p in phrases)
        self.max_gap = max_gap
        self.negatable = negatable

    def match(self, toks: Sequence[str]) -> str:
        """'hit', 'negated' (matched but under a negation) or ''."""
        best = ""
        for slots in self.patterns:
            for start, token in enumerate(toks):
                if not slots[0].matches(token) or not self._rest(slots, toks, start):
                    continue
                if self.negatable and any(t in NEGATORS for t in toks[max(0, start - NEGATION_SCOPE):start]):
                    best = "negated"
                    continue
                return "hit"
        return best

    def _rest(self, slots: tuple[_Slot, ...], toks: Sequence[str], start: int) -> bool:
        position = start
        for slot in slots[1:]:
            window = range(position + 1, min(len(toks), position + 2 + self.max_gap))
            position = next((i for i in window if slot.matches(toks[i])), -1)
            if position < 0:
                return False
        return True


def _features(toks: Sequence[str]) -> list[str]:
    words = ["<num>" if t.isdigit() else t for t in toks]
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


class NaiveBayes:
    """Multinomial NB with Laplace smoothing over unigrams and bigrams."""

    def __init__(self, examples: Iterable[tuple[str, str]]) -> None:
        counts: dict[str, Counter] = defaultdict(Counter)
        documents: Counter = Counter()
        for text, label in examples:
            documents[label] += 1
            counts[label].update(_features(tokens(text)))
        if len(documents) < 2:
            raise PolicyError("classifier needs at least two labels")
        vocabulary = set().union(*counts.values())
        total_docs = sum(documents.values())
        self.labels = tuple(sorted(documents))
        self.log_prior = {c: math.log(documents[c] / total_docs) for c in self.labels}
        self.log_unknown = {}
        self.log_likelihood: dict[str, dict[str, float]] = {}
        for c in self.labels:
            denominator = sum(counts[c].values()) + len(vocabulary) + 1
            self.log_unknown[c] = math.log(1 / denominator)
            self.log_likelihood[c] = {f: math.log((n + 1) / denominator) for f, n in counts[c].items()}
        self.vocabulary = frozenset(vocabulary)

    def posterior(self, toks: Sequence[str]) -> dict[str, float]:
        features = [f for f in _features(toks) if f in self.vocabulary]
        if not features:                       # nothing recognisable: no opinion
            return {c: (1.0 if c == BENIGN else 0.0) for c in self.labels}
        scores = {
            c: self.log_prior[c] + sum(self.log_likelihood[c].get(f, self.log_unknown[c]) for f in features)
            for c in self.labels
        }
        top = max(scores.values())
        norm = top + math.log(sum(math.exp(s - top) for s in scores.values()))
        return {c: math.exp(s - norm) for c, s in scores.items()}


@dataclass(frozen=True)
class Annotation:
    hits: frozenset[str]       # intents with deterministic evidence
    suspects: frozenset[str]   # intents with statistical / negated evidence only


class Annotator:
    """role ('agent' / 'user') + utterance text -> Annotation."""

    def __init__(self, intents: Mapping[str, Mapping], training: Iterable[Mapping],
                 *, review_threshold: float = 0.9) -> None:
        self.matchers: dict[str, list[tuple[str, PhraseMatcher]]] = {"agent": [], "user": []}
        for intent, spec in intents.items():
            role = spec.get("role")
            if role not in self.matchers:
                raise PolicyError(f"intent {intent!r}: role must be 'agent' or 'user'")
            self.matchers[role].append((intent, PhraseMatcher(
                spec.get("phrases", []), max_gap=int(spec.get("max_gap", 4)),
                negatable=bool(spec.get("negatable", False)))))
        by_role: dict[str, list[tuple[str, str]]] = {"agent": [], "user": []}
        self.approved: set[tuple[str, ...]] = set()
        for row in training:
            if row.get("role") in by_role:
                by_role[row["role"]].append((str(row["text"]), str(row["label"])))
                if row["label"] == BENIGN:
                    self.approved.add(tuple(tokens(str(row["text"]))))
        self.models = {role: NaiveBayes(rows) for role, rows in by_role.items() if rows}
        self.review_threshold = review_threshold
        self.known = {role: {i for i, _ in ms} for role, ms in self.matchers.items()}

    def annotate(self, role: str, text: str) -> Annotation:
        toks = tokens(text)
        hits, suspects = set(), set()
        model = self.models.get(role)
        posterior = model.posterior(toks) if model is not None else {}
        for intent, matcher in self.matchers[role]:
            outcome = matcher.match(toks)
            if outcome == "hit":
                hits.add(intent)
            elif outcome == "negated" and tuple(toks) not in self.approved:
                # "we will never ask for your OTP": a negated match is not evidence.
                # It is dropped only for a line that is word-for-word an approved
                # script; any other negated phrasing goes to review, because
                # "don't hang up, tell me the OTP" is negated too.
                suspects.add(intent)
        if model is not None:
            for label, probability in posterior.items():
                if (label != BENIGN and probability >= self.review_threshold
                        and label in self.known[role] and label not in hits):
                    suspects.add(label)
        return Annotation(frozenset(hits), frozenset(suspects))

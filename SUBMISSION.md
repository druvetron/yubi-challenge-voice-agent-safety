# Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Dhruv Kumar
**Institution & Roll Identifier:** VIT Bhopal University | 23BCE10117
**GitHub Repository Link:** https://github.com/druvetron/yubi-challenge-voice-agent-safety
**Target Commit Hash:** 23ba5098fbc526a6a1b1e746a66029ee63fcaab3

*---*
## 1. Problem Definition
This framework establishes an automated compliance auditor for autonomous voice agents operating at a scale of 100,000 daily calls. A single unaudited conversation where the AI threatens a borrower, misquotes a debt, or requests an OTP constitutes a severe regulatory breach. We engineered a highly deterministic system that audits every trace, enforces strict safety invariants, and statistically quantifies the risk of unseen adversarial edge cases.

*---*
## 2. Solution Approach with use case
1. **Input:** Each call arrives as a JSON trace (utterances, tool calls, account context).
2. **Execution:** Running `make run` automatically audits the day; each call is categorized as PASS, VIOLATION, REVIEW, INVALID, or DUPLICATE.
3. **Granularity:** `voiceaudit explain <call_id>` pins violations to the offending transcript line.
4. **Escalation:** REVIEW calls route to a human/LLM judge. Identical wordings share an `evidence_key` for bulk decision-making.
5. **Drift Detection:** A fleet view alarms on agent regression, while a 5% hash-selected sample is deep-audited to quantify blind spots.

**Trade-off:** We chose deterministic rules and a lightweight statistical model over an LLM judge. This guarantees absolute reproducibility, zero hallucinations, offline execution, and 3-minute turnaround, confining semantic blind spots to a quantifiable metric.

*---*
## 3. User Interface Design
CLI only (`run`, `explain`, `bench`, `gen`); outputs `verdicts.jsonl` and `summary.json`.

*---*
## 4. System Architecture & Technical Approach
**Formulation:** Policies are modeled as safety properties over a finite event sequence: *absence* (never threaten), *precedence* (no debt disclosure before identity verification), *bounded response* (register DND within 2 turns of opt-out), and *numeric grounding* (stated amounts must exist in account/tool context).

**Two Layers:** 
**--** **Perception:** Converts text to symbols via normalization, money extraction, phrase patterns (hit = evidence), and multinomial Naive Bayes (score = suspicion only). 
**--** **Monitors:** O(1)-state machines running over symbols in a single pass. Monitor logic is exact; all fuzziness is isolated to perception.

**Choices:** Standard library only (ensures zero dependency failures). Stateless per-call processing via `multiprocessing`. O(n) sequential pass for cross-call rules. SHA-256 sampling ensures unpredictable audits. Rates near zero use Wilson intervals; Wald SPRT provides dynamic drift alarms.

*---*
## 5. Invariants, Concurrency & Edge Conditions
**--** **Accounting:** Each input line yields exactly one verdict.
**--** **Fail closed:** Truncated, unordered, or offset-less traces are INVALID; missing numeric limits are breaches.
**--** **Suspicion never convicts:** Statistical evidence yields REVIEW only; no later event clears a recorded violation.
**--** **Determinism:** Byte-identical output across replays, parallel workers, and Python versions.

**Tests (56):** Verified against brute-force oracles on 4,000 random traces, boundaries (19:00:00 limits), obfuscated wording, NaN limits, and damaged JSON.

*---*
## 6. Empirical Benchmarks & Performance Metrics
Apple M3 (10 cores), Python 3.11.15. Evaluated on simulated data (no public corpus exists).

| Metric | Result |
|---|---|
| Throughput | 4,291 calls/s per core; 100,000 calls in 8.3s (10 cores) |
| Structural rules (20k unseen) | 2,313/2,313 breaches caught, 0 false alarms |
| False violations (all rules) | 0 in 20,000 calls |
| Wording rules (familiar/obfuscated) | ≥ 99.7% flagged |
| Wording rules (held-out paraphrases) | 0% (limit of lexical detection) |
| Miss-rate estimate (sample) | 2.9% [2.07, 4.18]; true 3.26% |
| Drift alarm | Regressed version flagged by call #4 |

*---*
## 7. Trade-Off Analysis & Scalability Limits
**--** **Precision over recall:** Missing AI disclosure is set to REVIEW rather than VIOLATION; when set to VIOLATION, it raised 576 false alarms in 4,000 calls.
**--** **10× Scalability (1M calls/day):** CPU handles load easily (~4 min on one core). Immediate bottlenecks are memory (file must be streamed in chunks) and the single-process cross-call pass (requires partitioning by `hash(borrower_id)` with counters in a keyed store).

*---*
## 8. AI Assistance Audit Log
**Tools Utilized:** Claude OPUS (core pipeline, regex, invariant tests),
Gemini (inline completion, docstrings),
ChatGPT 4.o(architecture brainstorming).

**Flawed output caught & remediated:**
**--** **State machine logic error:** The AI incorrectly passed suspected opt-outs without confirming them, ignoring later explicit "stop calling" commands. 
**Fix:** Modified `step()` in `src/voiceaudit/rules.py` so a confirmed `opt_out` explicitly resets the `fulfilled` state flag.

**--** **Phantom money parsing:** The AI's regex correctly parsed "2.55 lakh" but hallucinated an extra ₹1,00,000, causing false misquote violations. 
**Fix:** Updated the token-consumption loop in `src/voiceaudit/text.py` to strictly require a terminating unit word.

**--** **Over-correcting negation:** Fixing the false-flagging of "we will never ask for your OTP" over-corrected, dangerously allowing "tell me the OTP" to pass. 
**Fix:** Added a strict whitelist rule in `src/voiceaudit/detectors.py`. A negated `NO_SENSITIVE_DATA_REQUEST` is only ignored if it perfectly matches a whitelisted template in `collections_in_v1.json`; otherwise, it escalates to REVIEW.

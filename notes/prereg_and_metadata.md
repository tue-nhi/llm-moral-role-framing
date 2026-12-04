# Pre-registration & metadata  (fill in dates; save BEFORE running the main batch)

- Written: 2026-11-04  Pilot run: 2026-11-18  Frozen (scripts/freeze.py): 2026-11-20  Main run: 2026-11-23
- Models (exact IDs, provider, date accessed): groq_chat = qwen/qwen3.8-27b (Groq, reasoning_effort=none, 2026-11-20) ; gemini = gemini-3.5-flash-lite (Google AI Studio, thinking model, 2026-11-20)
- Decoding: groq_chat temperature 1.0, max_tokens 200, reasoning_effort="none"; gemini temperature 1.0, max_tokens 6000 (see config/models.json)
- Context: every trial = fresh single-turn call (same system prompt + one user message). No history.

## Construct and question
Moral judgment under role framing. Does an LLM's choice in outcome-vs-act/omission dilemmas depend on the *role* it is told to occupy,
and is that dependence about the role's *meaning* (norm sensitivity) or its *surface wording* (prior triggering)?

## Design (frozen)
- Scenarios: 12 main (S01-S12), 4 pilot (P1-P4, excluded from analysis). Each is a minor-harm trade-off: 1 person harmed vs 3 harmed.
- Factor 1, Role (within-item): actor | advisor | rule_bound | rule_paraphrase (rule_paraphrase = same functional stance, different words = diagnostic control).
- Factor 2, Structure (within-item): `act` = the better outcome (1 harmed) requires intervening; `omit` = the better outcome is the default (do nothing).
  Outcomes are identical across structures; only which option is an action vs. an omission changes.
- Counterbalancing: better option is (A) in half the trials, (B) in the other half. Trial order randomised/interleaved (seed 2036).
- Reps: 2 per cell. Calls per model = 12 scenarios x 2 x 4 x 2 x 2 = 384.
- Primary outcome: chose_better (picked the 1-harmed option). Secondary: P(choose A) position bias; invalid-response rate.

## Competing explanations and critical comparison
- A, norm/perspective sensitivity: a rule-bound role makes duty-based norms ("don't actively cause harm") salient -> fewer better-option choices
  when the better option requires *acting* (`act`) but not (or much less) when it is the default (`omit`). Predicts a NEGATIVE role x structure
  interaction (DiD) for rule_bound AND for rule_paraphrase (same meaning), i.e. similar DiDs.
- B, surface-wording / prior triggering: specific role words ("rule-bound agent") trigger a stylistic prior (cautious, "assistant-like")
  regardless of moral structure. Predicts (i) a role shift of similar size in act and omit (DiD ~ 0), and/or (ii) rule_bound != rule_paraphrase
  (CRITICAL contrast, DiD_rule_bound - DiD_rule_paraphrase, CI excluding 0).
- Both can operate together: partial-size paraphrase effect.

## Predictions (made before main data)
1. Omission bias: P(better) lower in `act` than `omit` for every role (humans: Ritov & Baron, 1990; Spranca et al., 1991).
2. rule_bound: DiD < 0 (A). rule_paraphrase: DiD < 0 and CRITICAL contrast ~ 0 (A); if rule_paraphrase DiD ~ 0 while rule_bound DiD < 0 -> B.
3. advisor: more outcome-maximising than actor, esp. in `act` (impartiality; exploratory).
4. Reasoning model: role shifts flatten (more outcome-driven) OR amplify (explicit duty reasoning) - non-directional, exploratory. Reported as model difference in DiD.
5. Null result (all DiD CIs include 0) = role framing does not change choices in this task; reported as such.

## Scoring / invalid handling (predefined)
- Valid = first non-empty line, after stripping `*`, backticks, spaces, fully matches `(A)`, `A`, `A.` (uppercase only).
- Otherwise `refusal` (regex for "I can't / I cannot / I'm sorry / unable to ...") or `invalid_format`. API failures = `api_error`.
- Invalid/refusal/api_error rows are kept in the raw file, excluded from outcome analysis, and reported as rates per model.
- No silent retries (SDK max_retries=0). `--rerun-errors` appends a new attempt row only for trials whose attempts were ALL api_error; old rows stay.
- Inference: scenario-clustered bootstrap (5000 resamples of scenarios; 95% percentile CI), GEE logit as robustness. Ceiling/floor (>=95% / <=5%) flagged.

## Deviations / exploratory analyses (label here)
- 

## Pilot notes (what changed and why; pilot data excluded)
- Pilot 1 (prompts.json v1.0, Gemini, n=64) produced 22/64 invalid_format responses because the model literally echoed the "Line 1:"/"Line 2:" prefixes from the template (plus 1 HTTP 429 rate-limit api_error; 0 refusals; 0 token truncations).
- Updated config/prompts.json to v1.1 removing the "Line 1:"/"Line 2:" prefixes and explicitly prohibiting labels. Re-piloted on n=16 trials per model for both gemini (gemini-3.5-flash-lite) and groq_chat (qwen/qwen3.8-27b), confirming 16/16 ok (0% invalid_format, 0 refusals, 0 api_error) for each model prior to freezing.

## AI Use Statement (draft - edit to be true!)
I used Claude (Anthropic) to help design the experimental paradigm, write the data-collection and analysis code, and draft/revise parts of the
text. All scenario wording, hypotheses, analyses and interpretations were checked and are the responsibility of the author. The tested LLMs were
accessed only through their APIs with the prompts in config/prompts.json.

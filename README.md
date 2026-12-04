# Moral judgment vs. "whose rules are these?" - LLM mini-experiment

## Setup (once)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # then paste your API key(s) into .env  (never submit .env)
```
Edit `config/models.json` (model IDs, keys, base_url). Default = DeepSeek (`deepseek-chat` vs `deepseek-reasoner`).
`_examples` in that file show OpenAI and Anthropic entries; copy one into the top level under a key like "chat"/"reasoning".

## Workflow
```bash
python scripts/run_pilot.py --models mock --yes            # dry run with a fake model, no API cost
python scripts/run_pilot.py --models chat reasoning        # real pilot: 64 calls per model, scenarios P1-P4 only
python scripts/score_and_analyze.py --stage pilot --boot 500
#  -> check: invalid rate, position bias (P(A)), ceiling/floor, reasoning model finishing within max_tokens
#  -> edit prompts/scenarios if needed, write what you changed in notes/prereg_and_metadata.md
python scripts/freeze.py                                    # hashes config files; main run refuses if they change
python scripts/run_experiment.py --models chat reasoning --reps 2    # 384 calls per model
python scripts/score_and_analyze.py                         # tables + figures in results/main/
```
Interrupted? Just rerun the same command: finished trials are skipped (resume). API errors are logged as `api_error`, never silently retried.

## Files
- `config/prompts.json` system prompt, 4 role texts, trial template, scoring rule
- `config/scenarios.json` 4 pilot + 12 main scenarios, each in `act` and `omit` form
- `data/*_raw.jsonl` one line per attempt (full prompt, raw response, status, usage); `*_run_metadata.jsonl` model IDs, params, hashes
- `results/<stage>/` status_counts.csv, descriptives.csv, bootstrap_effects.csv, position_bias.csv, summary.txt, fig_cells.png, fig_did.png

Submit: code + config + raw data (without `.env`) as supplementary material if allowed; cite the repo/zip in the Method.

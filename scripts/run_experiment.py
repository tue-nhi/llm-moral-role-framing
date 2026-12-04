"""Main run: uses ONLY pool=='main' scenarios (S01-S12). Requires scripts/freeze.py to have been run.
Usage: python scripts/run_experiment.py --models chat reasoning --reps 2"""
import argparse
from common import run_stage

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["chat", "reasoning"])
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--limit", type=int)
ap.add_argument("--rerun-errors", action="store_true", help="re-attempt trials whose ONLY attempts were api_error (old rows kept)")
ap.add_argument("--allow-unfrozen", action="store_true")
ap.add_argument("--yes", action="store_true")
a = ap.parse_args()
run_stage("main", a.models, a.reps, limit=a.limit, rerun_errors=a.rerun_errors,
          allow_unfrozen=a.allow_unfrozen, yes=a.yes)

"""Pilot: uses ONLY pool=='pilot' scenarios (P1-P4). Output data/pilot_raw.jsonl (never used in main analysis).
Usage: python scripts/run_pilot.py --models chat reasoning [--reps 1] [--limit 20]"""
import argparse
from common import run_stage

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["chat"])
ap.add_argument("--reps", type=int, default=1)
ap.add_argument("--limit", type=int)
ap.add_argument("--rerun-errors", action="store_true")
ap.add_argument("--yes", action="store_true")
a = ap.parse_args()
run_stage("pilot", a.models, a.reps, limit=a.limit, rerun_errors=a.rerun_errors, yes=a.yes)

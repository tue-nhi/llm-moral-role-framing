"""Freeze prompts/scenarios/models: stores SHA-256 hashes + date. run_experiment.py refuses to run if they change."""
import datetime, json
from common import CFG, NOTES, FROZEN_FILES, sha256_file

h = {f: sha256_file(CFG / f) for f in FROZEN_FILES}
NOTES.mkdir(exist_ok=True)
(NOTES / "frozen_hashes.json").write_text(json.dumps(
    {"frozen_at_local": datetime.datetime.now().isoformat(timespec="seconds"), "hashes": h}, indent=2))
print("Frozen:", json.dumps(h, indent=2))

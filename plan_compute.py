"""Estimate a proposed equal-step schedule from one Kaggle T4 pilot.

Each fit group contains one fit per architecture. Each session pays the
observed setup overhead once. The pilot's validation and checkpoint cadence
is charged every epoch. Use --help to change the scenario. This script has
no network or training side effects.
"""
import argparse
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--epochs", type=int, required=True, help="epochs per fit")
parser.add_argument("--groups", type=int, required=True, help="six-model fit groups")
parser.add_argument("--sessions", type=int, required=True, help="separate Kaggle jobs")
parser.add_argument("--reserve", type=float, default=0.20, help="additional fraction of the estimate")
args = parser.parse_args()
if min(args.epochs, args.groups, args.sessions) < 1 or not 0 <= args.reserve <= 10:
    parser.error("Positive counts and a reserve fraction in [0,10] are required")
manifest = json.loads((root / "pilot_manifest.json").read_text(encoding="utf-8"))
with (root / "pilot.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))


def total(key):
    return sum(float(r[key]) for r in rows)


per_group = total("session_model_s")
per_session = manifest["run_seconds_reported_by_kaggle"] - per_group
if per_session < 0 or len(rows) != 6:
    raise ValueError("Unexpected session totals or model count")
steps = manifest["summary"]["train"] // manifest["settings"]["batch"]
extra_epoch = steps * total("mean_step_s") + total("validation_s") + total("save_s")
seconds = args.sessions * per_session + args.groups * (per_group + (args.epochs-1) * extra_epoch)
print(f"{len(rows)*args.groups} fits, {steps*args.epochs} updates per fit, {args.sessions} sessions")
print(f"Estimated T4 session hours {seconds/3600:.2f}")
print(f"With a {args.reserve:.0%} reserve {seconds*(1+args.reserve)/3600:.2f} hours")
print("Excludes failed jobs, export, testing and deployment benchmarks.")

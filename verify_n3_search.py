"""Replay N3 selection offline with Python 3.12+ and the standard library.

Run beside N3.ipynb and n3_splits.csv. The optional positional inputs default
to n3_trials.json and n3_freeze.json in the same directory. Both are JSON
arrays containing full-precision N3_ROW and ordered N3_CHOICE objects.
Pass --freeze-sha256 from the training log for a separate digest check.
This audits aggregate consistency. It cannot recover predictions, establish
data independence or verify checkpoint bytes without the private artifacts.
"""
import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parent
MODELS = ("unet_reference", "lraspp_mobilenet_v3", "unext", "egeunet",
          "pranet", "ultralight_vm_unet")
BASE = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
RESTRICTED = BASE[2:5]
SEEDS = (2027, 2028, 2029)
SPLIT = "a10b3b91dc5536e99defe5774b4a8ecd653840d0b2ea80e8de65af9530f6f60f"
SUBSET = "7fde2e5ccb05dce2dfe46454bd400c840fe94766f101cfae29b2168e24cd3ae7"
ENGINE = "769e6360877f749ff94b2610615421c3f575d9bd3cb41f534bb1ba7c17b8c986"
TORCH = "2.10.0+cu130"
FIELDS = set(("model lr seed phase status updates trial init curve seconds "
              "resumed_epochs failure scan_bwd checkpoint dice iou").split())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def is_hash(s):
    return isinstance(s, str) and re.fullmatch("[a-f0-9]{64}", s)


def load(path):
    def unique(pairs):
        result = dict(pairs)
        check(len(result) == len(pairs), f"{path.name} contains duplicate keys")
        return result
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def frozen(obj):
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False).encode()


def verify_inputs(root):
    raw = (root / "n3_splits.csv").read_bytes().replace(b"\r\n", b"\n")
    check(sha(raw) == SPLIT, "Unexpected N3 split digest")
    rows = list(csv.DictReader(raw.decode("ascii").splitlines()))
    chosen = {}
    for role, count, seed in (("train", 700, 703), ("val", 100, 704)):
        ids = sorted(int(r["ordinal"]) for r in rows
                     if r["partition"] == "1" and r["role"] == role)
        check(len(ids) == count, "Development count mismatch")
        random.Random(seed).shuffle(ids)
        chosen[role] = ids
    check(sha(json.dumps(chosen).encode()) == SUBSET, "Development order mismatch")
    # Parse the literal worker source without executing any notebook code.
    cells = load(root / "N3.ipynb")["cells"]
    workers = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"
               and "".join(c["source"]).startswith("engine=")]
    check(len(workers) == 1, "Expected the N3 worker cell")
    engine = ast.literal_eval(workers[0].split("=", 1)[1].strip())
    check(engine.count(ENGINE) == 1 and
          sha(engine.replace(ENGINE, "__N3_ENGINE__").encode()) == ENGINE,
          "N3 worker digest mismatch")


def trial_id(r, torch_version):
    sig = dict(model=r["model"], seed=r["seed"], lr=r["lr"], batch=4, epochs=5,
               subset=SUBSET, split=SPLIT, code=ENGINE, init=r["init"], torch=torch_version)
    return sha(json.dumps(sig, sort_keys=True).encode())


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate_row(r, torch_version, initials):
    check(isinstance(r, dict) and r.keys() == FIELDS, "Unexpected trial fields")
    model, lr, seed = r["model"], r["lr"], r["seed"]
    tag = f"{model} {lr} seed {seed} | "
    check(model in MODELS and type(seed) is int and seed in SEEDS
          and number(lr) and lr > 0, tag + "invalid key")
    check(is_hash(r["init"]) and initials.setdefault((model, seed), r["init"]) == r["init"],
          tag + "inconsistent initialisation")
    check(r["trial"] == trial_id(r, torch_version), tag + "trial signature mismatch")
    check(number(r["seconds"]) and r["seconds"] >= 0, tag + "invalid elapsed time")
    count, resume, bwd = r["updates"], r["resumed_epochs"], r["scan_bwd"]
    curve = r["curve"]
    check(isinstance(curve, list) and len(curve) <= 5 and
          all(type(x) is int and x >= 0 for x in (count, resume, bwd))
          and resume <= len(curve), tag + "invalid counters")
    for i, point in enumerate(curve, 1):
        check(isinstance(point, list) and len(point) == 5 and
              all(type(x) is int for x in point[:2]) and point[:2] == [i, i * 175]
              and all(number(x) for x in point[2:]), tag + f"invalid epoch {i}")
        loss, dice, iou = point[2:]
        # Macro Dice is bounded above by the concave transform of macro IoU.
        check(loss >= 0 and 0 <= iou <= dice <= 1 and dice <= 2*iou/(1+iou) + 1e-12,
              tag + f"impossible metrics at epoch {i}")
    if r["status"] == "PASS":
        check(count == 875 and len(curve) == 5 and r["failure"] == "",
              tag + "incomplete successful fit")
        check(number(r["dice"]) and number(r["iou"]) and
              [r["dice"], r["iou"]] == curve[-1][3:], tag + "final score mismatch")
        check(is_hash(r["checkpoint"]) if seed == 2027 else r["checkpoint"] is None,
              tag + "unexpected checkpoint reference")
        if model == "ultralight_vm_unet":
            check(bwd >= count - resume * 175, tag + "missing CUDA backward calls")
    else:
        completed = 175 * len(curve)
        check(r["status"] == "DIVERGED" and len(curve) < 5 and
              all(r[k] is None for k in ("dice", "iou", "checkpoint")) and
              ((r["failure"] == "loss or gradient" and completed <= count < completed + 175)
               or (r["failure"] == "validation logits" and count == completed + 175)),
              tag + "inconsistent divergence")
    if model != "ultralight_vm_unet":
        check(bwd == 0, tag + "unexpected selective scan")
    return model, lr, seed


def replay(model, records):
    expected = set()

    def require(lr, seed, phase):
        key = (lr, seed)
        check(key in records and records[key]["phase"] == phase,
              f"{model} missing or mislabelled {phase} {lr} seed {seed}")
        expected.add(key)

    def rank(rates, seeds):
        scores = []
        for lr in rates:
            rows = [records[lr, seed] for seed in seeds]
            if all(row["status"] == "PASS" for row in rows):
                scores.append([lr, sum(row["dice"] for row in rows) / len(rows)])
        return sorted(scores, key=lambda pair: (-pair[1], pair[0]))

    grid = list(BASE)
    for lr in grid:
        require(lr, 2027, "screen")
    left = right = 0
    while True:
        screen = rank(grid, [2027])
        check(screen, f"{model} no valid screen")
        winner = screen[0][0]
        if winner == grid[0] and left < 2:
            grid.insert(0, winner / 3)
            left += 1
            require(grid[0], 2027, "extension")
        elif winner == grid[-1] and right < 2:
            grid.append(winner * 3)
            right += 1
            require(grid[-1], 2027, "extension")
        else:
            break
    pairs = [[lr for lr, _ in ranking[:2]] for ranking in
             (screen, rank(RESTRICTED, [2027]))]
    check(all(len(pair) == 2 for pair in pairs), f"{model} missing screen finalists")
    for lr in sorted(set(pairs[0] + pairs[1])):
        for seed in SEEDS[1:]:
            require(lr, seed, "confirmation")
    check(records.keys() == expected, f"{model} unexpected extra trials")
    wide, old = [rank(pair, SEEDS) for pair in pairs]
    check(len(wide) == len(old) == 2, f"{model} incomplete confirmations")
    lr, score = wide[0]
    selected = records[lr, 2027]
    edges = (grid[0], grid[-1])
    choice = dict(model=model, lr=lr, mean_dice=score, restricted_lr=old[0][0],
                  restricted_mean_dice=old[0][1], finalists=wide, restricted_finalists=old,
                  boundary=lr in edges, screen_boundary=winner in edges, extensions=[left, right],
                  trials=len(records), divergences=sum(r["status"] == "DIVERGED" for r in records.values()),
                  checkpoint=selected["checkpoint"], checkpoint_file=f"{model}-2027-{selected['trial'][:16]}.pt",
                  trial=selected["trial"], seed=2027, split=SPLIT)
    stats = []
    for pair, chosen in zip(pairs, (lr, old[0][0])):
        wins = sum(rank(pair, [s])[0][0] == chosen for s in SEEDS)
        scores = [records[chosen, s]["dice"] for s in SEEDS]
        stats.append(f"lr={chosen:g} wins={wins}/3 Dice={statistics.mean(scores):.6f} "
                     f"SD={statistics.stdev(scores):.6f}")
    report = (f"{model} | wide {stats[0]} | restricted {stats[1]} | "
              f"extensions={left},{right} boundary={choice['boundary']} "
              f"trials={len(records)} diverged={choice['divergences']}")
    return choice, report


def verify(rows, choices, torch_version=TORCH, expected_hash=None):
    check(isinstance(rows, list) and isinstance(choices, list) and len(choices) == len(MODELS),
          "Expected a trial array and six ordered frozen choices")
    grouped = {name: {} for name in MODELS}
    initials = {}
    for row in rows:
        model, lr, seed = validate_row(row, torch_version, initials)
        check((lr, seed) not in grouped[model], f"{model} duplicate trial {lr} seed {seed}")
        grouped[model][lr, seed] = row
    reports = []
    for name, actual in zip(MODELS, choices):
        expected, summary = replay(name, grouped[name])
        check(len({initials[name, s] for s in SEEDS}) == 3, f"{name} initialisations repeated")
        check(frozen(actual) == frozen(expected), f"{name} frozen choice mismatch")
        reports.append(summary)
    digest = sha(frozen(choices))
    check(expected_hash is None or digest == expected_hash, "Training freeze digest mismatch")
    updates = sum(r["updates"] for r in rows)
    failed = sum(r["status"] == "DIVERGED" for r in rows)
    reports.append(f"PASS | {len(rows)} trials | {failed} diverged | {updates} updates | N3_FREEZE {digest}")
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="?", default=ROOT / "n3_trials.json")
    parser.add_argument("freeze", type=Path, nargs="?", default=ROOT / "n3_freeze.json")
    parser.add_argument("--torch-version", default=TORCH, help="exact torch string from N3_ENV")
    parser.add_argument("--freeze-sha256", help="original N3_FREEZE SHA-256")
    args = parser.parse_args()
    try:
        check(sys.version_info >= (3, 12), "Use Python 3.12+ for the training sum algorithm")
        verify_inputs(ROOT)
        reports = verify(load(args.trials), load(args.freeze), args.torch_version, args.freeze_sha256)
        print("Wins count the selected rate's wins within each finalist pair by seed. SD is sample SD.")
        print(*reports, sep="\n")
    except (ValueError, OSError, TypeError, KeyError, SyntaxError, OverflowError) as exc:
        parser.exit(1, f"FAIL | {exc}\n")


if __name__ == "__main__":
    main()

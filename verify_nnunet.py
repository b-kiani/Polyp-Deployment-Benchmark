"""Check the separate nnU-Net benchmark offline with Python 3.12+.

Keep N4_nnUNet.ipynb, n4_plan.json and n3_splits.csv beside this script.
When nnunet_results.json exists, check all nine fits. Use --require-results
to reject a missing results file. This reads literal notebook bindings without
running the notebook. It checks public records, including the reported absence
of test access. It cannot verify private weights or independently audit runtime
file access.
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
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parent
PLAN = "5589ecb98329b0c5a8af12e9024af7b9c595e59fc78bc3c7fe19464b6948d5ba"
SPLIT = "a10b3b91dc5536e99defe5774b4a8ecd653840d0b2ea80e8de65af9530f6f60f"
PARTITIONS = (1, 2, 3)
SEEDS = (2027, 2028, 2029)
FIELDS = frozenset("""
model version engine partition seed subset train val test_decoded excluded_decoded
epochs batch iterations optimizer_steps checkpoint plan init architecture patch
dice iou seconds replay_max_abs_error status torch gpu parameters auto_batch versions
""".split())


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path, expected=None):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if expected is not None:
        check(digest(data) == expected, f"Changed {path.name}")
    return data


def load(path, expected=None):
    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), f"Repeated key in {path.name}")
        return obj

    return json.loads(read(path, expected), object_pairs_hook=unique)


def literals(body, names):
    found = {}
    for node in body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    check(target.id not in found, f"Repeated assignment to {target.id}")
                    found[target.id] = ast.literal_eval(node.value)
    check(set(found) == names, f"Missing literal assignments {names - set(found)}")
    return found


def validate_inputs(root):
    plan = load(root / "n4_plan.json", PLAN)
    split = read(root / "n3_splits.csv", SPLIT)
    check(plan["split"] == SPLIT, "N4 split digest mismatch")
    rows = list(csv.DictReader(split.decode("ascii").splitlines()))
    check(len(rows) == 2991, "Wrong split count")
    sealed = None
    subsets = {}
    for part in PARTITIONS:
        roles = {int(r["ordinal"]): r["role"] for r in rows if int(r["partition"]) == part}
        check(set(roles) == set(range(1000)) - {138, 395, 719}, "Exclusions changed")
        test = {i for i in roles if roles[i] == "test"}
        check(len(test) == 197 and sealed in (None, test), "Test set changed")
        sealed = test
        selected = {}
        for role, size, seed in (("train", 700, 703), ("val", 100, 704)):
            members = sorted(i for i in roles if roles[i] == role)
            check(len(members) == size, f"Wrong {role} count for partition {part}")
            random.Random(seed).shuffle(members)
            selected[role] = members
        subsets[part] = digest(json.dumps(selected).encode())
        check(subsets[part] == plan["subsets"][str(part)], f"Subset {part} changed")

    nb = load(root / "N4_nnUNet.ipynb")
    body = []
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            body.extend(ast.parse("".join(cell["source"])).body)
    outer = literals(body, {"engine", "engine_sha"})
    engine = outer["engine"]
    check(isinstance(engine, str) and digest(engine.encode()) == outer["engine_sha"],
          "nnU-Net worker digest mismatch")
    loaders = [n for n in ast.parse(engine).body
               if isinstance(n, ast.FunctionDef) and n.name == "prepare_data"]
    check(len(loaders) == 1, "Expected one development data loader")
    pins = literals(loaders[0].body, {"N3_HASH", "SUBSETS"})
    check(pins["N3_HASH"] == SPLIT and pins["SUBSETS"] == subsets,
          "nnU-Net loader and N4 development assignments differ")
    return subsets, outer["engine_sha"]


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def nonempty(value):
    return isinstance(value, str) and value.strip()


def validate_results(rows, subsets, engine):
    check(isinstance(rows, list) and len(rows) == 9, "Expected nine nnU-Net fits")
    pending = {(p, s) for p in PARTITIONS for s in SEEDS}
    weights = set()
    fixed = dict(model="nnUNet_2d", version="2.9.0", engine=engine, status="PASS",
                 train=700, val=100, test_decoded=0, excluded_decoded=0,
                 epochs=50, batch=4, iterations=8750)
    for i, r in enumerate(rows, 1):
        check(isinstance(r, dict) and set(r) == FIELDS, f"Wrong fields in row {i}")
        p, s = r["partition"], r["seed"]
        tag = f"Partition {p}, seed {s} | "
        check(type(p) is int and type(s) is int and (p, s) in pending,
              tag + "unknown or repeated fit")
        pending.remove((p, s))
        for k, v in dict(fixed, subset=subsets[p]).items():
            check(type(r[k]) is type(v) and r[k] == v, tag + "unexpected " + k)
        for k in ("plan", "init", "checkpoint"):
            check(nonempty(r[k]) and re.fullmatch("[0-9a-f]{64}", r[k]),
                  tag + "invalid digest for " + k)
        check(r["checkpoint"] not in weights, tag + "repeated final checkpoint")
        weights.add(r["checkpoint"])
        for k in ("optimizer_steps", "parameters", "auto_batch"):
            check(type(r[k]) is int and r[k] > 0, tag + "invalid " + k)
        check(r["optimizer_steps"] <= r["iterations"], tag + "too many optimiser steps")
        check(isinstance(r["patch"], list) and len(r["patch"]) == 2
              and all(type(v) is int and v > 0 for v in r["patch"]), tag + "invalid 2D patch")
        check(all(nonempty(r[k]) for k in ("architecture", "torch", "gpu")),
              tag + "missing architecture or runtime")
        versions = r["versions"]
        check(isinstance(versions, dict) and versions
              and all(nonempty(k) and nonempty(v) for k, v in versions.items()),
              tag + "invalid package versions")
        check(versions.get("nnunetv2", r["version"]) == r["version"],
              tag + "inconsistent nnU-Net version")
        check(finite(r["seconds"]) and r["seconds"] > 0, tag + "invalid runtime")
        error = r["replay_max_abs_error"]
        check(finite(error) and 0 <= error <= 1e-5, tag + "checkpoint replay failed")
        dice, iou = r["dice"], r["iou"]
        # Apply concavity of 2x/(1+x) to the mean of per-image IoU.
        check(finite(dice) and finite(iou) and 0 <= iou <= 1 and 0 <= dice <= 1
              and iou - 1e-12 <= dice <= 2 * iou / (1 + iou) + 1e-12,
              tag + "incompatible validation means")
    check(not pending, "Incomplete nnU-Net design")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-results", action="store_true")
    args = parser.parse_args()
    subsets, engine = validate_inputs(ROOT)
    path = ROOT / "nnunet_results.json"
    if not path.exists() and not args.require_results:
        print("nnU-Net worker and three N4 splits verified | No results checked")
        return
    check(path.is_file(), "Missing nnunet_results.json")
    rows = load(path)
    validate_results(rows, subsets, engine)
    dice = [r["dice"] for r in rows]
    iou = [r["iou"] for r in rows]
    print(f"nnU-Net validation | 9 fits | mean Dice {mean(dice):.6f} | "
          f"sample SD {stdev(dice):.6f} | mean IoU {mean(iou):.6f}")


if __name__ == "__main__":
    main()

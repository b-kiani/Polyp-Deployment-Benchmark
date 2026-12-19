"""Check the N4 training plan and, when present, all results offline.

Use Python 3.12+ beside N4.ipynb, n4_plan.json, n3_splits.csv, n3_trials.json
and n3_freeze.json. Supply --require-results to fail on a missing n4_results.json,
or --results PATH to verify a separate full set of 63 records. The default
reports a plan-only check if there is no results file. No notebook code runs.
These checks assess consistency of public records. They cannot verify private
checkpoint bytes, reproduce predictions, or establish patient independence.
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
import sys

ROOT = Path(__file__).resolve().parent
MODELS = ("unet_reference", "lraspp_mobilenet_v3", "unext", "egeunet",
          "pranet", "ultralight_vm_unet")
SEEDS = (2027, 2028, 2029)
PARTITIONS = (1, 2, 3)
SPLIT = "a10b3b91dc5536e99defe5774b4a8ecd653840d0b2ea80e8de65af9530f6f60f"
FREEZE = "1fac5ff66de102edf5107e3af1d46bb623d98b77efb27fea5bd453658a8a64e2"
TRIALS = "cfa55f792d58ee4a6a2514eaf4217686a9c90d624430172a1ac1796ec3a2975f"
EPOCHS, BATCH, STEPS = 50, 4, 175
UPDATES = EPOCHS * STEPS
JOB_FIELDS = ("partition", "seed", "model", "arm", "lr", "shard", "lane")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(s):
    return isinstance(s, str) and re.fullmatch(r"[a-f0-9]{64}", s)


def read(path, expected=None):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if expected is not None:
        check(sha(raw) == expected, f"{path.name} digest mismatch")
    return raw


def load(path, expected=None):
    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), f"{path.name} contains repeated keys")
        return obj
    return json.loads(read(path, expected), object_pairs_hook=unique)


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False).encode()


def subsets(root):
    raw = read(root / "n3_splits.csv", SPLIT)
    rows = list(csv.DictReader(raw.decode("ascii").splitlines()))
    result = {}
    groups = set(range(1000)) - {138, 395, 719}
    tests = []
    for part in PARTITIONS:
        assignments = [r for r in rows if int(r["partition"]) == part]
        roles = {int(r["ordinal"]): r["role"] for r in assignments}
        check(len(assignments) == len(groups) and set(roles) == groups,
              f"Partition {part} membership mismatch")
        test = {i for i in roles if roles[i] == "test"}
        check(len(test) == 197 and (not tests or test == tests[0]), "Changed holdout")
        tests.append(test)
        chosen = {}
        for role, count, key in (("train", 700, 703), ("val", 100, 704)):
            members = sorted(i for i in roles if roles[i] == role)
            check(len(members) == count, f"Wrong {role} size in partition {part}")
            random.Random(key).shuffle(members)
            chosen[role] = members
        result[str(part)] = sha(json.dumps(chosen).encode())
    return result


def bindings(body, names):
    values = {}
    for stmt in body:
        if not isinstance(stmt, ast.Assign):
            continue
        for target in stmt.targets:
            if isinstance(target, ast.Name) and target.id in names:
                check(target.id not in values, "Repeated binding for " + target.id)
                values[target.id] = ast.literal_eval(stmt.value)
    check(set(values) == set(names), "Missing literal bindings " + str(set(names) - set(values)))
    return values


def worker_digest(path, plan, initials):
    statements = []
    for cell in load(path)["cells"]:
        if cell["cell_type"] != "code":
            continue
        statements.extend(ast.parse("".join(cell["source"])).body)
    outer = bindings(statements, {"plan", "plan_sha", "engine"})
    check(encode(outer["plan"]) == encode(plan), "Embedded notebook plan mismatch")
    canonical = json.dumps(plan, sort_keys=True, indent=2, allow_nan=False).encode()
    check(sha(canonical) == outer["plan_sha"], "Embedded plan digest mismatch")
    worker = outer["engine"]
    check(isinstance(worker, str), "Expected one N4 worker")
    # Compare worker constants with the scheduler and the N3 records.
    configs = {"JOBS": plan["jobs"], "FREEZE": FREEZE, "EPOCHS": EPOCHS, "BATCH": BATCH,
               "N3_HASH": SPLIT, "SUBSETS": {int(k): v for k, v in plan["subsets"].items()},
               "INITIAL": {model: {str(seed): initials[model, seed] for seed in SEEDS}
                           for model in MODELS}}
    actual = bindings(ast.parse(worker).body, configs)
    for key, value in configs.items():
        check(encode(actual[key]) == encode(value), "Worker and plan differ for " + key)
    hashes = re.findall(r'engine_template_sha256="([0-9a-f]{64})"', worker)
    check(len(hashes) == 1, "Expected one worker template digest")
    ref = hashes[0]
    check(worker.count(ref) == 1 and sha(worker.replace(ref, "__N4_ENGINE__").encode()) == ref,
          "N4 worker digest mismatch")
    return ref


def expected_jobs(choices):
    check([c["model"] for c in choices] == list(MODELS), "Unexpected N3 model list")
    for part in PARTITIONS:
        for seed in SEEDS:
            shard = "A" if part == 1 or (part == 3 and seed < 2029) else "B"
            for c in choices:
                model = c["model"]
                for arm, lr in (("wide", c["lr"]), ("restricted", c["restricted_lr"])):
                    if arm == "restricted" and lr == c["lr"]:
                        continue
                    if model == "unet_reference":
                        lane = ((part + seed) % 2) ^ int(arm == "restricted")
                    else:
                        lane = 0 if model in ("pranet", "unext") else 1
                    yield dict(partition=part, seed=seed, model=model, arm=arm, lr=lr,
                               shard=shard, lane=lane)


def validate_plan(root):
    choices = load(root / "n3_freeze.json", FREEZE)
    trials = load(root / "n3_trials.json", TRIALS)
    initials = {}
    for row in trials:
        key = row["model"], row["seed"]
        check(digest(row["init"]) and initials.setdefault(key, row["init"]) == row["init"],
              "Inconsistent N3 initialisation")
    check(set(initials) == {(m, s) for m in MODELS for s in SEEDS}, "Missing N3 initialisation")
    plan = load(root / "n4_plan.json")
    expected = dict(version=1, epochs=EPOCHS, batch=BATCH, updates=UPDATES,
                    split=SPLIT, freeze=FREEZE, subsets=subsets(root),
                    engine=worker_digest(root / "N4.ipynb", plan, initials))
    for key, value in expected.items():
        check(encode(plan[key]) == encode(value), f"Plan mismatch for {key}")
    jobs = list(expected_jobs(choices))
    check(len(jobs) == 63 and sum(j["arm"] == "wide" for j in jobs) == 54,
          "Unexpected paired design")
    check(isinstance(plan["jobs"], list) and
          sorted(map(encode, jobs)) == sorted(map(encode, plan["jobs"])),
          "Changed, missing or repeated partition, seed, model, arm, rate, shard or lane")
    return plan, initials


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate_results(plan, initials, rows):
    check(isinstance(rows, list) and len(rows) == 63, "Expected 63 result records")
    pending = {encode(j) for j in plan["jobs"]}
    checkpoints = set()
    for r in rows:
        job = {k: r[k] for k in JOB_FIELDS}
        key = encode(job)
        check(key in pending, f"Unexpected or repeated result {job}")
        pending.remove(key)
        model, part, seed = job["model"], job["partition"], job["seed"]
        tag = f"{model} partition {part} seed {seed} {job['arm']} | "
        init = initials[model, seed]
        check(r["init"] == init, tag + "initialisation differs from N3")
        signature = dict(**job, epochs=EPOCHS, batch=BATCH, split=SPLIT,
                         subset=plan["subsets"][str(part)], code=plan["engine"],
                         init=init, torch="2.10.0+cu130", freeze=FREEZE)
        check(r["trial"] == sha(encode(signature)), tag + "trial signature mismatch")
        check(r["status"] == "PASS" and not r.get("failure"), tag + "failed fit")
        delta = r["replay_max_abs_error"]
        check(number(delta) and 0 <= delta <= 1e-5, tag + "checkpoint replay error")
        ck = r["checkpoint"]
        check(digest(ck) and ck not in checkpoints, tag + "invalid or reused checkpoint")
        checkpoints.add(ck)
        count, resume, scans = r["updates"], r["resumed_epochs"], r["scan_bwd"]
        check(all(type(v) is int for v in (count, resume, scans)) and count == UPDATES
              and 0 <= resume <= EPOCHS and scans >= 0, tag + "training counters")
        if model == "ultralight_vm_unet":
            check(scans >= count, tag + "missing selective scan calls")
        else:
            check(scans == 0, tag + "unexpected selective scan calls")
        check(number(r["seconds"]) and r["seconds"] >= 0, tag + "invalid duration")
        curve = r["curve"]
        check(isinstance(curve, list) and len(curve) == EPOCHS, tag + "incomplete curve")
        for epoch, point in enumerate(curve, 1):
            check(isinstance(point, list) and len(point) == 5 and
                  all(type(v) is int for v in point[:2]) and point[:2] == [epoch, epoch * STEPS]
                  and all(number(v) for v in point[2:]), tag + f"epoch {epoch} malformed")
            loss, dice, iou = point[2:]
            # The mean of 2*IoU/(1+IoU) cannot exceed its value at the mean IoU.
            check(loss >= 0 and 0 <= iou <= dice <= 1 and dice <= 2*iou/(1+iou) + 1e-12,
                  tag + f"epoch {epoch} inconsistent loss or overlap")
        check(number(r["dice"]) and number(r["iou"]) and
              [r["dice"], r["iou"]] == curve[-1][3:], tag + "final metrics mismatch")
    check(not pending, "Incomplete result coverage")


def verify(root=ROOT, results=None, require_results=False):
    plan, initials = validate_plan(root)
    path = results if results is not None else root / "n4_results.json"
    if not path.exists() and results is None and not require_results:
        return "PASS | N4 plan only | 54 main fits and 9 paired controls | no results checked"
    rows = load(path)
    validate_results(plan, initials, rows)
    return f"PASS | N4 plan and 63 complete fits | 551250 updates | results SHA-256 {sha(read(path))}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-results", action="store_true")
    parser.add_argument("--results", type=Path, help="Path to a full results JSON array")
    args = parser.parse_args()
    try:
        check(sys.version_info >= (3, 12), "Use Python 3.12 or later")
        print(verify(results=args.results, require_results=args.require_results))
    except (ValueError, KeyError, OSError, TypeError, IndexError, SyntaxError, OverflowError) as exc:
        parser.exit(1, f"FAIL | {exc}\n")

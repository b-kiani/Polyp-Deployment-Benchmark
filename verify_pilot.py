"""Run the offline N2 consistency checks. No model weights or source data needed."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import math
import random

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def verify(prefix, expected):
    manifest = load(prefix + "_manifest.json")
    result = rows(prefix + ".csv")
    summary = manifest["summary"]
    cfg = manifest["settings"]
    require(summary["status"] == "PASS" and not summary["unsuccessful"], "Incomplete run")
    require(summary["passed"] == expected == [r["name"] for r in result], "Model list mismatch")
    require(set(expected) == set(manifest["model_sources"]), "Missing source record")
    require(summary["test_decoded"] == 0 and not summary["smoke"], "Unexpected scope")
    require((summary["train"], summary["validation"]) == (700, 100), "Development counts")
    require((cfg["batch"], cfg["epochs"], cfg["size_px"], cfg["partition"]) == (4,1,256,1),
            "Changed recipe")
    for r in result:
        require(r["status"] == "PASS", r["name"])
        require(int(r["updates"]) == int(r["restored_optimizer_steps"]) == 175, "Step count")
        require(float(r["replay_max_abs_error"]) == 0, "Reported reload discrepancy")
        require(int(r["warmup_steps"]) == 5, "Warm-up count")
        require(math.isclose(float(r["images_per_s"]) * float(r["mean_step_s"]), 4), "Rate")
        require(float(r["training_s"]) >= 170 * float(r["mean_step_s"]), "Training time")
        require(int(r["parameters"]) > 0 and int(r["peak_allocated_bytes"]) > 0, "Model record")
        record = manifest["model_sources"][r["name"]]
        require(int(r["parameters"]) == record.get("parameters", int(r["parameters"])), "Parameters")
    # Replay the deterministic in-memory subset order, including validation order.
    chosen = {}
    for role, seed in [("train", 703), ("val", 704)]:
        chosen[role] = sorted(i for i in assignment if assignment[i] == role)
        random.Random(seed).shuffle(chosen[role])
    digest = hashlib.sha256(json.dumps(chosen).encode()).hexdigest()
    require(digest == manifest["environment"]["subset"], "Subset order mismatch")
    require(summary["split_hash"] in source and manifest["archive_sha256"] in source, "Input pins")
    print(f'PASS | {prefix} | {len(expected)} models | {175 * len(expected)} updates')


for f in ROOT.glob("*.ipynb"):
    cells = load(f.name)["cells"]
    for c in cells:
        if c["cell_type"] == "code":
            require(not c.get("outputs") and c.get("execution_count") is None, "Saved outputs")
            ast.parse("".join(c["source"]))
source = (ROOT / "N2.ipynb").read_text(encoding="utf-8")
split = [r for r in rows("provisional_splits.csv") if r["partition"] == "1"]
assignment = {int(r["ordinal"]):r["role"] for r in split}
groups = {r["component"] for r in rows("holdout_exclusions.csv")}
flagged = {int(r["ordinal"]) for r in split if r["component"] in groups}
require(flagged == {138,395,719} and all(assignment[i] == "test" for i in flagged), "Holdout flags")
require(sum(role == "test" and i not in flagged for i,role in assignment.items()) == 197, "Holdout count")
verify("pilot", ["unet_reference","lraspp_mobilenet_v3","unext","egeunet","pranet","ultralight_vm_unet"])
manifest = load("pilot_manifest.json")
scan = manifest["selective_scan"]
require(min(scan["dispatch"].values()) >= 175, "Selective scan dispatch evidence")
require(max(scan["fixture"][key] for key in ("forward_max_abs","gradient_max_abs")) < 1e-5,
        "Selective scan reference check")
cells = load("N2.ipynb")["cells"]
def string_cell(i):
    tree = ast.parse("".join(cells[i]["source"]))
    return ast.literal_eval(tree.body[0].value)
engine = string_cell(3) + "\n" + string_cell(5)
ast.parse(engine)
digest = manifest["environment"]["engine"]
require(digest in engine and hashlib.sha256(engine.replace(digest, "__ENGINE_HASH__").encode()).hexdigest() == digest, "Training code digest")
if (ROOT / "SHA256SUMS.txt").exists():
    for line in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(Path(name).name == name, "Unexpected path")
        data = (ROOT / name).read_text(encoding="utf-8").encode()
        require(hashlib.sha256(data).hexdigest() == digest, "Digest mismatch for " + name)
    print("PASS | SHA-256 of listed UTF-8 files with LF line endings")

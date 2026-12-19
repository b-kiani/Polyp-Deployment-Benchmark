"""Check the six public FAR results against the locked N3 inputs, offline.

Use Python 3.10+ beside far_results.csv, far_audit.json, n3_freeze.json
and N3_FAR.ipynb. Pass --aggregate-sha256 with the digest from FAR_COMPLETE
for an independent comparison. No notebook code is run. These checks cannot
recompute predictions, bootstrap draws or checkpoint hashes from public data.
"""
import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
MODELS = ["unet_reference", "lraspp_mobilenet_v3", "unext", "egeunet",
          "pranet", "ultralight_vm_unet"]
SPLIT = "a10b3b91dc5536e99defe5774b4a8ecd653840d0b2ea80e8de65af9530f6f60f"
SUBSET = "7fde2e5ccb05dce2dfe46454bd400c840fe94766f101cfae29b2168e24cd3ae7"
ENGINE = "769e6360877f749ff94b2610615421c3f575d9bd3cb41f534bb1ba7c17b8c986"
FAR = "026a7b1e2ce9407e77b73373e999afcdbcbac776c5ac84c7944acf6285ed994d"
KVASIR = "03b30e21d584e04facf49397a2576738fd626815771afbbf788f74a7153478f7"
REFERENCE = "9f6e2b04aa8c99ef9ee0303359e34881e3d2ddbe23e087f2d49c4417873eb2d8"
SELECTION = "cdd9e7980ea7fae0f00fe0d7dc1c690e092508a46f7efb6b737ebbd84165fc2d"
STRINGS = {"name", "checkpoint", "trial", "freeze", "cohort"}
COUNTS = set(("seed pos_images pos_patients pos_empty_pred boundary_pairs normal_images "
              "normal_patients normal_fp_images normal_fp100_images normal_only_images "
              "normal_only_patients normal_from_positive_images normal_from_positive_patients "
              "all_dice_images all_iou_images all_fp_images all_fp100_images").split())
MEASURES = ("dice_image_mean", "iou_image_mean", "dice_patient_mean", "iou_patient_mean",
            "normal_fp_image_rate", "normal_fp100_image_rate",
            "normal_fp_patient_mean", "normal_fp100_patient_mean")
SUFFIXES = ("", "_ci95_low", "_ci95_high")
COHORTS = ("normal_only", "normal_from_positive")
RATES = {m + s for m in MEASURES for s in SUFFIXES}
RATES.update(c + gate for c in COHORTS for gate in ("_fp_rate", "_fp100_rate"))
RATES.update({"all_dice_mean", "all_iou_mean", "all_fp_mean", "all_fp100_mean"})
FIELDS = STRINGS | COUNTS | RATES | {"lr", "hd95_px_mean", "bf2_mean"}
EPS = 1e-12


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def canonical(obj):
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False).encode()


def load(data):
    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), "Duplicate JSON key")
        return obj
    return json.loads(data, object_pairs_hook=unique)


def literals(sources, names):
    """Read only direct literal assignments, without importing the worker."""
    values = {}
    for source in sources:
        for stmt in ast.parse(source).body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                target = stmt.targets[0]
                if isinstance(target, ast.Name) and target.id in names:
                    check(target.id not in values, "Repeated binding " + target.id)
                    values[target.id] = ast.literal_eval(stmt.value)
    check(values.keys() == names, "Missing notebook constants " + str(names - values.keys()))
    return values


def verify_lock(root, audit):
    raw = (root / "n3_freeze.json").read_bytes().replace(b"\r\n", b"\n")
    choices = load(raw)
    check(raw == canonical(choices), "The freeze must use the original JSON encoding and no final newline")
    check([r["model"] for r in choices] == MODELS, "Unexpected frozen models or order")
    for key in ("checkpoint", "trial"):
        check(all(digest(r[key]) for r in choices) and len({r[key] for r in choices}) == 6,
              "Invalid or duplicate frozen " + key)
    for r in choices:
        check(r["seed"] == 2027 and type(r["seed"]) is int and r["split"] == SPLIT and
              r["checkpoint_file"] == f'{r["model"]}-2027-{r["trial"][:16]}.pt' and
              r["lr"] == r["finalists"][0][0], r["model"] + " inconsistent frozen choice")
    nb = load((root / "N3_FAR.ipynb").read_bytes())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    main = literals(code, {"engine", "EXPECTED_FREEZE"})
    check(main["EXPECTED_FREEZE"] == sha(raw), "Notebook freeze digest differs from n3_freeze.json")
    expected = dict(MODELS=MODELS, SPLIT=SPLIT, SUBSET=SUBSET, ENGINE=ENGINE,
                    COHORT=audit["cohort"], FAR_SHA256=FAR)
    check(canonical(literals([main["engine"]], set(expected))) == canonical(expected),
          "Notebook selection, model list, archive or training constants changed")
    return choices, sha(raw)


def verify_audit(a):
    expected = dict(far_sha256=FAR, kvasir_sha256=KVASIR, split=SPLIT, reference_sha256=REFERENCE,
                    exact_reference_n=1000, similarity_reference_n=800, test_decoded=0,
                    excluded_decoded=0, exact_files=0, exact_rgb=0, similarity_alerts=0,
                    contradictory_groups=0, patients=455, images=8181, positives=432, controls=7749,
                    positive_patients=187, control_patients=455, only_negative_patients=268,
                    controls_negative_only=4802, unique_rgb=8132, duplicate_groups=38,
                    duplicate_cross_patient=37, dct_candidates=8,
                    native_sizes={"(572, 470)": 3429, "(672, 480)": 2689, "(720, 480)": 2063})
    for key, value in expected.items():
        check(type(a[key]) is type(value) and a[key] == value, "Unexpected audit value " + key)
    # Fix the original audited selection independently of the notebook. The
    # digest covers both the retained ordinals and the linked folder roots.
    cohort = dict(affected_folders=16, all_clusters=444, control_clusters=444,
                  control_folders=454, controls=7662, controls_negative_only=4742,
                  cross_folder_groups=37, eligible=8094, eligible_clusters=444,
                  eligible_folders=455, largest_cluster=7, mixed_labels=0,
                  positive=432, positive_clusters=186, positive_folders=187,
                  positive_mask_disagreements=0, removed=87, removed_normal=87,
                  removed_positive=0, repeated_normal_groups=38, repeated_positive_groups=0,
                  selection_sha256=SELECTION, unique_rgb=8132)
    check(canonical(a["cohort"]) == canonical(cohort), "Changed external cohort or selection digest")
    return max(math.hypot(w - 1, h - 1) for w, h in map(ast.literal_eval, a["native_sizes"]))


def read_rows(path):
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        keys = reader.fieldnames or []
        check(len(keys) == len(FIELDS) and set(keys) == FIELDS, "Unexpected or duplicate CSV columns")
        for line, row in enumerate(reader, 2):
            check(None not in row and None not in row.values(), f"Ragged CSV row {line}")
            for k, s in row.items():
                if k in COUNTS:
                    check(re.fullmatch("[0-9]+", s), f"Invalid count {k} in row {line}")
                    row[k] = int(s)
                elif k not in STRINGS:
                    if not s and k in ("hd95_px_mean", "bf2_mean"):
                        row[k] = None
                    else:
                        row[k] = float(s)
                        check(math.isfinite(row[k]), f"Nonfinite {k} in row {line}")
            rows.append(row)
    check([r["name"] for r in rows] == MODELS, "Expected exactly six results in frozen order")
    return rows


def verify_row(r, choice, freeze, audit, diagonal):
    c = audit["cohort"]
    tag = r["name"] + " | "
    check(r["name"] == choice["model"] and r["seed"] == 2027 and r["lr"] > 0 and
          all(r[k] == choice[k] for k in ("seed", "lr", "trial", "checkpoint")) and
          r["freeze"] == freeze and r["cohort"] == c["selection_sha256"], tag + "lock mismatch")
    p, n = c["positive"], c["controls"]
    check((r["pos_images"], r["pos_patients"], r["normal_images"], r["normal_patients"]) ==
          (p, c["positive_folders"], n, c["control_folders"]), tag + "cohort sizes")
    check(r["normal_only_images"] == c["controls_negative_only"] and
          sum(r[k + "_images"] for k in COHORTS) == n and
          sum(r[k + "_patients"] for k in COHORTS) == c["control_folders"] and
          0 < r["normal_only_patients"] <= audit["only_negative_patients"] and
          0 < r["normal_from_positive_patients"] <= audit["control_patients"] - audit["only_negative_patients"],
          tag + "normal subgroups")
    check(all(-EPS <= r[k] <= 1 + EPS for k in RATES), tag + "fraction outside [0,1]")
    for m in MEASURES:
        check(r[m + "_ci95_low"] <= r[m + "_ci95_high"], tag + "reversed interval for " + m)
    # Percentile intervals can exclude the point estimate. Check paired monotonicity
    # and the bounds implied by Dice = 2*IoU/(1+IoU) for identical weights.
    def overlap(d, j):
        check(-EPS <= j <= d + EPS and d <= 2*j/(1+j) + EPS and d <= 1 + EPS,
              tag + "inconsistent Dice and IoU")
    for suffix in SUFFIXES:
        for unit in ("image", "patient"):
            overlap(r["dice_" + unit + "_mean" + suffix], r["iou_" + unit + "_mean" + suffix])
        for unit in ("image_rate", "patient_mean"):
            check(r["normal_fp100_" + unit + suffix] <= r["normal_fp_" + unit + suffix] + EPS,
                  tag + "area-gated rate exceeds any-pixel rate")
    valid = r["boundary_pairs"]
    check(valid + r["pos_empty_pred"] == p and r["dice_image_mean"] <= valid/p + EPS,
          tag + "empty prediction or boundary count")
    if valid:
        check(0 <= r["hd95_px_mean"] <= diagonal + EPS and 0 <= r["bf2_mean"] <= 1,
              tag + "implausible contour scores")
    else:
        check(r["hd95_px_mean"] is None and r["bf2_mean"] is None, tag + "undefined contours")
    check(r["all_dice_images"] == r["all_iou_images"] == audit["positives"] and
          r["all_fp_images"] == r["all_fp100_images"] == audit["controls"], tag + "full cohort counts")
    # All 87 excluded images are controls. Positive image means can differ
    # only through the order of floating-point summation.
    for metric in ("dice", "iou"):
        check(abs(r["all_" + metric + "_mean"] - r[metric + "_image_mean"]) <= EPS,
              tag + "full and primary positive scores disagree")
    def alarms(rate, count):
        x = r[rate] * count
        check(abs(x - round(x)) <= 1e-8, tag + "noninteger alarms from " + rate)
        return round(x)
    excluded = []
    for gate in ("fp", "fp100"):
        raw = r["normal_" + gate + "_images"]
        check(raw == alarms("normal_" + gate + "_image_rate", n) ==
              sum(alarms(k + "_" + gate + "_rate", r[k + "_images"]) for k in COHORTS),
              tag + "normal alarm counts or rates")
        excluded.append(alarms("all_" + gate + "_mean", audit["controls"]) - raw)
    check(0 <= excluded[1] <= excluded[0] <= c["removed_normal"] and
          all(r[k + "_fp100_rate"] <= r[k + "_fp_rate"] + EPS for k in COHORTS),
          tag + "inconsistent subgroup or full-cohort alarms")


def verify(root=ROOT, aggregate_sha256=None):
    audit = load((root / "far_audit.json").read_bytes())
    diagonal = verify_audit(audit)
    choices, freeze = verify_lock(root, audit)
    rows = read_rows(root / "far_results.csv")
    for r, choice in zip(rows, choices):
        verify_row(r, choice, freeze, audit, diagonal)
    check(len({r["normal_only_patients"] for r in rows}) == 1, "Mismatched normal subgroups")
    actual = sha(canonical(rows))
    check(aggregate_sha256 is None or actual == aggregate_sha256, "FAR_COMPLETE digest mismatch")
    return f'PASS | {len(rows)} models | {audit["cohort"]["eligible"]} primary frames | FAR_COMPLETE {len(rows)} {actual}'


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate-sha256", help="SHA-256 printed after FAR_COMPLETE 6")
    args = parser.parse_args()
    try:
        print(verify(ROOT, args.aggregate_sha256))
    except (ValueError, KeyError, IndexError, TypeError, SyntaxError, OSError, csv.Error, OverflowError) as exc:
        parser.exit(1, f"FAIL | {exc}\n")

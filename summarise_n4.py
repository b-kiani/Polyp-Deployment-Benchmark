"""Summarise the two verified N4 batches using development data only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import verify_n4 as v


def collect(root, batches):
    plan, initials = v.validate_plan(root)
    rows = []
    for batch, path, digest in batches:
        raw = v.read(path)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Mismatch against N4_COMPLETE " + batch)
        group = v.load(path)
        if len(group) != (35 if batch == "A" else 28) or any(r["shard"] != batch for r in group):
            raise ValueError("Incomplete or mixed batch")
        rows.extend(group)
    v.validate_results(plan, initials, rows)
    return sorted(rows, key=lambda r: (r["partition"], r["seed"], r["model"], r["arm"]))


def summarise(rows):
    summaries = []
    for model in sorted({r["model"] for r in rows}):
        subset = [r for r in rows if r["model"] == model]
        for arm in ("wide", "restricted"):
            selected = [r for r in subset if r["arm"] == arm]
            if not selected:
                continue
            assert len(selected) == 9
            dice = [r["dice"] for r in selected]
            entry = dict(model=model, arm=arm, lr=selected[0]["lr"], fits=len(selected),
                         mean_dice=mean(dice), sd_dice=stdev(dice),
                         mean_iou=mean(r["iou"] for r in selected),
                         workers_seconds=sum(r["seconds"] for r in selected))
            for p in (1, 2, 3):
                entry[f"p{p}_dice"] = mean(r["dice"] for r in selected if r["partition"] == p)
            summaries.append(entry)
    paired = {(r["partition"], r["seed"], r["arm"]): r for r in rows if r["model"] == "unet_reference"}
    contrasts = []
    for p in (1, 2, 3):
        for s in (2027, 2028, 2029):
            a, b = paired[p, s, "wide"], paired[p, s, "restricted"]
            contrasts.append(dict(partition=p, seed=s, wide=a["dice"], restricted=b["dice"],
                                  wide_minus_restricted=a["dice"] - b["dice"]))
    return summaries, contrasts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for batch in ("a", "b"):
        parser.add_argument("--" + batch, type=Path, required=True)
        parser.add_argument("--" + batch + "-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = collect(Path(__file__).resolve().parent, [("A", args.a, args.a_sha256), ("B", args.b, args.b_sha256)])
    summaries, contrasts = summarise(rows)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "n4_results.json").write_bytes(json.dumps(rows, indent=2, sort_keys=True, allow_nan=False).encode())
    for fn, records in [("n4_validation.csv", summaries), ("n4_unet_pairs.csv", contrasts)]:
        with (args.output / fn).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    print("N4 development summary verified | 54 main fits | 9 U-Net controls")
    print("Mean paired U-Net validation difference", mean(r["wide_minus_restricted"] for r in contrasts))

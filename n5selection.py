"""Verify raw N5 timings, freeze choices after day 2, then assess day 3.

Python 3.12+, standard library only. Give each --dayN one or more target
directories, each containing timing_summary.json and timing_samples.csv, or a
parent containing these directories. Omit the supplementary nnU-Net sessions.
Archive the freeze file and the printed digest independently before day 3.
The dates and session identifiers are consistency checks, not trusted timestamps
or proof that kernels were freshly started.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re


MODELS = ("unet_reference", "lraspp_mobilenet_v3", "unext", "egeunet",
          "pranet", "ultralight_vm_unet")
N4 = "ea4848ef99e717cb05e61dca10029d1ca5396ed43460d0d6bd519100fc921fce"
RULES = {"pipeline_p95": ("pipeline", "p95_pass"),
         "inference_mean": ("inference", "mean_pass")}
LIMIT_NS = 33_300_000
BLOCKS, FRAMES = 10, 100
DRAWS, SEED = 2000, 2027


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def decode(raw):
    def unique(items):
        obj = dict(items)
        require(len(obj) == len(items), "Repeated JSON keys")
        return obj
    return json.loads(raw, object_pairs_hook=unique)


def save(path, obj):
    raw = (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    # A rerun must not overwrite an earlier decision.
    with Path(path).open("xb") as f:
        f.write(raw)
    return sha(raw)


def utc(value):
    result = datetime.fromisoformat(value)
    require(result.utcoffset() == timedelta(0), "Expected a UTC timestamp")
    return result


def validation_panel(path):
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == N4, "Expected the published n4_results.json")
    panel = {}
    for r in decode(raw):
        if (r["partition"], r["seed"], r["arm"]) != (1, 2027, "wide"):
            continue
        require(r["status"] == "PASS" and r["updates"] == 8750 and
                r["curve"][-1][:2] == [50, 8750] and r["curve"][-1][3] == r["dice"],
                "Expected a complete epoch-50 main fit")
        panel[r["model"]] = {"validation_dice": r["dice"], "checkpoint": r["checkpoint"]}
    require(set(panel) == set(MODELS), "Incorrect candidate panel")
    return panel


def percentile(ordered, pct):
    # Type 7 linear interpolation. Use exact integer weights at the deadline.
    index, remainder = divmod((len(ordered) - 1) * int(pct * 10), 1000)
    if not remainder:
        return ordered[index]
    return ((1000 - remainder) * ordered[index] + remainder * ordered[index + 1]) / 1000


def statistics_ns(samples):
    ordered = sorted(samples)
    n, total = len(ordered), sum(ordered)
    p95 = percentile(ordered, 95)
    count = sum(x <= LIMIT_NS for x in ordered)
    return dict(n=n, mean_ms=total / n / 1e6, p50_ms=percentile(ordered, 50) / 1e6,
                p95_ms=p95 / 1e6, p99_ms=percentile(ordered, 99) / 1e6,
                on_time=count, fraction_on_time=count / n,
                p95_pass=p95 <= LIMIT_NS, mean_pass=total <= n * LIMIT_NS)


def read_samples(raw, summary, names):
    arrays = {m: {mode: [[] for _ in range(BLOCKS)] for mode in ("pipeline", "inference")}
              for m in names}
    slots, positions, mode_positions = {}, {}, {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf8"))):
        model, mode = row["model"], row["mode"]
        b, pos, mp = (int(row[k]) for k in ("block", "position", "mode_position"))
        i, slot, ns = (int(row[k]) for k in ("trial", "frame_slot", "latency_ns"))
        require(int(row["day"]) == summary["day"] and row["target"] == summary["target"] and
                1 <= b <= BLOCKS and 1 <= pos <= len(names) and mp in (1, 2) and
                1 <= i <= FRAMES and 0 <= slot < FRAMES and ns > 0 and
                int(row["on_time"]) == int(ns <= LIMIT_NS), "Invalid timing row")
        require(positions.setdefault((b, pos), model) == model and
                mode_positions.setdefault((b, model, mp), mode) == mode and
                slots.setdefault((b, i), slot) == slot, "Unmatched timing blocks")
        block = arrays[model][mode][b - 1]
        require(i == len(block) + 1, "Missing, repeated or unordered trial")
        block.append(ns)
    for b in range(1, BLOCKS + 1):
        require(len({slots[b, i] for i in range(1, FRAMES + 1)}) == FRAMES,
                "Expected every frame once per block")
    for model in names:
        for mode, blocks in arrays[model].items():
            require(all(len(block) == FRAMES for block in blocks), "Incomplete timing block")
            actual = statistics_ns([x for block in blocks for x in block])
            reported = summary["results"][model][mode]
            for field in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "fraction_on_time"):
                require(math.isclose(actual[field], reported[field], rel_tol=1e-12, abs_tol=1e-9),
                        f"Summary differs from samples for {model} {mode} {field}")
            for field in ("mean_pass", "p95_pass"):
                require(actual[field] is reported[field], f"Incorrect {field} flag")
    return arrays


def read_session(folder, day, panel):
    raw = (folder / "timing_summary.json").read_bytes()
    s = decode(raw)
    target, env = s["target"], s["environment"]
    required = dict(cohort="primary", partition=1, seed=2027, epoch=50, batch=1,
                    input_size=[256, 256], runtime="pytorch_eager", quantile_method="linear",
                    block_count=BLOCKS, trials_per_block=FRAMES, order_seed=20270100 + day)
    require(all(s[k] == v for k, v in required.items()), "Unexpected timing design")
    require(s["day"] == day and s["status"] == "COMPLETE" and s["precision"] == "fp32"
            and s["n_per_mode"] == BLOCKS * FRAMES and s["deadline_ms"] == LIMIT_NS / 1e6,
            f"{folder} is not a complete primary day {day} session")
    require(utc(s["started_utc"]) < utc(s["finished_utc"]) <= datetime.now(timezone.utc),
            "Invalid session interval")
    require(s["session_nonce"] and env["torch"] and
            all(re.fullmatch("[0-9a-f]{64}", s[key]) for key in ("timing_sha256", "frames_sha256")),
            "Missing session identifiers")
    if target == "cuda_fp32":
        require(env["gpu"] == "Tesla T4", "Expected a Tesla T4")
        names = MODELS
    else:
        require(target in ("cpu_fp32_t1", "cpu_fp32_t2", "cpu_fp32_t4") and
                env["cpu"] and env["threads"] == int(target[-1]), "Unknown CPU target")
        names = MODELS[:-1]
    require(set(s["results"]) == set(names) and set(s["skipped"]) == set(MODELS) - set(names)
            and s["checkpoints"] == {m: panel[m]["checkpoint"] for m in names},
            "Changed candidate set or checkpoint")
    data = (folder / "timing_samples.csv").read_bytes()
    require(sha(data) == s["samples_sha256"], "Raw timing digest mismatch")
    info = {key: s[key] for key in ("started_utc", "finished_utc", "session_nonce", "environment",
                                   "timing_sha256", "frames_sha256", "samples_sha256", "skipped",
                                   "residency", "peak_allocated_bytes", "process_peak_rss_bytes")}
    info["summary_sha256"] = sha(raw)
    return target, info, read_samples(data, s, names)


def load_days(validation, directories):
    panel = validation_panel(validation)
    info, samples, seen = {}, {}, set()
    common = None
    for day, paths in enumerate(directories, 1):
        today = set()
        if isinstance(paths, (str, Path)):
            paths = [paths]
        for path in map(Path, paths):
            if (path / "timing_summary.json").is_file():
                folders = [path]
            else:
                folders = sorted(p.parent for p in path.glob("*/timing_summary.json"))
                require(folders, f"No sessions found under {path}")
            for folder in folders:
                t, s, arrays = read_session(folder, day, panel)
                require(t not in today, f"Repeated target {t} for day {day}")
                today.add(t)
                signature = s["timing_sha256"], s["frames_sha256"]
                if common is None:
                    common = signature
                require(signature == common, "Timing code or frame set changed")
                require(s["session_nonce"] not in seen, "Repeated session identifier")
                seen.add(s["session_nonce"])
                if day > 1:
                    require(t in info, "Unexpected target")
                    prior = info[t][-1]
                    a, b = utc(prior["started_utc"]), utc(s["started_utc"])
                    require(b.date() > a.date() and b - a >= timedelta(hours=18) and
                            b > utc(prior["finished_utc"]), "Sessions must be on distinct UTC "
                            "dates with starts at least 18 hours apart and no overlap")
                    device = "gpu" if t == "cuda_fp32" else "cpu"
                    require(all(prior["environment"][k] == s["environment"][k]
                                for k in ("torch", device)), f"Changed device or PyTorch on {t}")
                info.setdefault(t, []).append(s)
                samples.setdefault(t, []).append(arrays)
        require(today and today == set(info), "Missing timing target")
    return panel, info, samples


def choose(scores, days):
    """Require the same candidate to qualify on each day. max keeps first tie."""
    eligible, choices = {}, {}
    for rule, (mode, flag) in RULES.items():
        eligible[rule] = [m for m in MODELS if m in days[0] and
                          all(day[m][mode][flag] for day in days)]
        choices[rule] = max(eligible[rule], key=lambda m: scores[m]["validation_dice"], default=None)
    return dict(eligible=eligible, choices=choices)


def daily_stats(arrays):
    return {model: {mode: statistics_ns([x for block in blocks for x in block])
                    for mode, blocks in modes.items()} for model, modes in arrays.items()}


def decision(panel, info, samples):
    targets = {}
    for t, data in samples.items():
        stats = [daily_stats(day) for day in data[:2]]
        targets[t] = dict(sessions=info[t][:2], daily=stats, **choose(panel, stats))
    return dict(kind="N5_two_day_lock", deadline_ms=LIMIT_NS / 1e6, validation_sha256=N4,
                selection_sha256=sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
                tie_order=list(MODELS), panel=panel, targets=targets)


def freeze(validation, day1, day2, output):
    lock = decision(*load_days(validation, [day1, day2]))
    lock["frozen_utc"] = datetime.now(timezone.utc).isoformat()
    return save(output, lock)


def interval(values):
    ordered = sorted(values)
    return [percentile(ordered, p) for p in (2.5, 97.5)]


def summarise(blocks, draws):
    """Resample whole matched blocks within days. Pool individual frame times."""
    pipeline = [sorted(b) for b in blocks["pipeline"]]
    totals = list(map(sum, blocks["inference"]))
    counts = [sum(x <= LIMIT_NS for x in b) for b in pipeline]
    n = len(pipeline) * FRAMES
    estimates = {mode: statistics_ns([x for b in data for x in b])
                 for mode, data in blocks.items()}
    means, tails, fractions = [], [], []
    for draw in draws:
        means.append(sum(totals[i] for i in draw) / n / 1e6)
        fractions.append(sum(counts[i] for i in draw) / n)
        values = []
        for i in draw:
            values.extend(pipeline[i])
        values.sort()
        tails.append(percentile(values, 95) / 1e6)
    estimates["inference"]["mean_ms_ci95"] = interval(means)
    estimates["pipeline"]["p95_ms_ci95"] = interval(tails)
    estimates["pipeline"]["fraction_on_time_ci95"] = interval(fractions)
    return estimates


def report(panel, info, samples):
    targets = {}
    for t, days in samples.items():
        # Each target is a separate experiment. Draws are shared by all models
        # and both modes, with independent draws in each day stratum.
        rng = random.Random(SEED)
        draws = [[rng.choices(range(BLOCKS), k=BLOCKS) for _ in range(DRAWS)] for _ in days]
        combined = [[day * BLOCKS + i for day, plan in enumerate(draws) for i in plan[r]]
                    for r in range(DRAWS)]
        models = {}
        for m in days[0]:
            daily = [summarise(day[m], plan) for day, plan in zip(days, draws)]
            models[m] = dict(daily=daily)
            if len(days) == 3:
                pooled = {mode: [b for day in days for b in day[m][mode]]
                          for mode in ("pipeline", "inference")}
                result = summarise(pooled, combined)
                models[m].update(pooled=result, sustained_fit=all(
                    row["pipeline"]["p95_pass"] for row in [*daily, result]))
        targets[t] = dict(sessions=info[t], models=models)
    return dict(deadline_ms=LIMIT_NS / 1e6, validation_sha256=N4, panel=panel, targets=targets,
                bootstrap=dict(replicates=DRAWS, seed=SEED, rng="random.Random.choices",
                               method="Paired whole blocks within each day and target, "
                                      "linear 2.5th and 97.5th percentiles. Descriptive only. "
                                      "No resampling of hosts or days."))


def describe(validation, day1, output):
    result = report(*load_days(validation, [day1]))
    result["kind"] = "N5_day1_descriptive_only"
    save(output, result)
    return result


def compare(result, locked):
    """All locked targets have equal weight, including abstentions and misses."""
    targets = result["targets"]
    for t, target in targets.items():
        models = target["models"]
        last = {m: row["daily"][2]["pipeline"] for m, row in models.items()}
        target["infeasible_day3"] = not any(x["p95_pass"] for x in last.values())
        target["no_sustained_fit"] = not any(x["sustained_fit"] for x in models.values())
        outcomes = {}
        for rule, model in locked[t]["choices"].items():
            if model is None:
                outcomes[rule] = dict(choice=None, status="abstention", success=False)
            else:
                stats = last[model]
                success = stats["p95_pass"]
                outcomes[rule] = dict(choice=model, status="success" if success else "miss",
                                      success=success, sustained_fit=models[model]["sustained_fit"],
                                      day3_pipeline_p95_ms=stats["p95_ms"],
                                      day3_fraction_on_time=stats["fraction_on_time"])
        target["outcomes"] = outcomes
    paired = dict(n_targets=len(targets), weight_per_target=1 / len(targets),
                  infeasible_day3=[t for t, x in targets.items() if x["infeasible_day3"]],
                  no_sustained_fit=[t for t, x in targets.items() if x["no_sustained_fit"]])
    for rule in RULES:
        groups = {status: [t for t, x in targets.items() if x["outcomes"][rule]["status"] == status]
                  for status in ("success", "miss", "abstention")}
        paired[rule] = dict(success_fraction=len(groups["success"]) / len(targets), **groups)
    paired["pipeline_p95_minus_inference_mean"] = (
        paired["pipeline_p95"]["success_fraction"] - paired["inference_mean"]["success_fraction"])
    result["paired"] = paired


def assess(validation, day1, day2, lock, lock_sha256, day3, output):
    raw = Path(lock).read_bytes()
    require(sha(raw) == lock_sha256, "Decision digest does not match the archived lock")
    frozen = decode(raw)
    date = utc(frozen.pop("frozen_utc"))
    panel, info, samples = load_days(validation, [day1, day2, day3])
    require(decision(panel, info, samples) == frozen, "Two-day inputs or choices changed")
    for t, sessions in info.items():
        require(utc(sessions[1]["finished_utc"]) <= date < utc(sessions[2]["started_utc"]),
                f"Lock must follow day 2 and precede day 3 on {t}")
    result = report(panel, info, samples)
    result.update(kind="N5_day3_assessment", lock_sha256=lock_sha256, frozen_utc=date.isoformat())
    compare(result, frozen["targets"])
    save(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, count in (("describe", 1), ("freeze", 2), ("assess", 3)):
        p = commands.add_parser(command)
        p.add_argument("--validation", type=Path, required=True, help="Published n4_results.json")
        for day in range(1, count + 1):
            p.add_argument(f"--day{day}", type=Path, nargs="+", required=True)
        if command == "assess":
            p.add_argument("--lock", type=Path, required=True)
            p.add_argument("--lock-sha256", required=True, help="Digest archived before day 3")
        p.add_argument("--output", type=Path, required=True, help="New JSON file")
    args = vars(parser.parse_args())
    command = args.pop("command")
    try:
        if command == "freeze":
            print("N5_LOCK_SHA256", freeze(**args))
        elif command == "assess":
            print("N5_ASSESSED", json.dumps(assess(**args)["paired"], sort_keys=True))
        else:
            print("N5_DAY1_DESCRIPTIVE", sorted(describe(**args)["targets"]))
    except (ValueError, OSError, KeyError, TypeError, IndexError, OverflowError, csv.Error) as exc:
        parser.exit(1, f"FAIL | {exc}\n")


if __name__ == "__main__":
    main()

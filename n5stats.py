"""Aggregate N5 model scores. Keep source records and all identifiers private."""

import itertools
import json
import numpy as np


_N5_WIDE = ("egeunet", "lraspp_mobilenet_v3", "pranet", "ultralight_vm_unet",
            "unet_reference", "unext")
_N5_MODELS = tuple((name, "wide") for name in _N5_WIDE) + (
    ("unet_reference", "restricted"), ("nnUNet_2d", "supplement"))
_N5_CELLS = tuple(itertools.product((1, 2, 3), (2027, 2028, 2029)))
_N5_FITS = tuple(m + c for m in _N5_MODELS for c in _N5_CELLS)
_N5_COUNTS = {"internal": (197, 194, None), "positive": (432, 186, 187),
              "healthy": (7662, 444, 454)}
_N5_DRAWS = 2000
_N5_SEED = 2027


def _n5_load(records, counts):
    """Pack a complete Cartesian layout. Fail closed on absent or mismatched pairs."""
    if len(records) != len(_N5_FITS) * sum(c[0] for c in counts.values()):
        raise ValueError("Incorrect number of N5 fit-image rows")
    fit_lookup = {fit: j for j, fit in enumerate(_N5_FITS)}
    tables = {}
    for cohort, (n, _, _) in counts.items():
        fields = ("empty", "fp100", "area") if cohort == "healthy" else (
            "dice", "iou", "empty", "bf", "hd95")
        tables[cohort] = (fields, np.empty((n, len(_N5_FITS), len(fields))),
                          np.zeros((n, len(_N5_FITS)), bool), [None] * n)
    for r in records:
        cohort = r["cohort"]
        fields, data, seen, metadata = tables[cohort]
        j = fit_lookup[r["model"], r["arm"], r["partition"], r["seed"]]
        i = r["index"]
        if not isinstance(i, (int, np.integer)) or not 0 <= i < len(data) or seen[i, j]:
            raise ValueError("Duplicate or invalid N5 image index within fit")
        group = r["group"]
        folder = r["folder"] if cohort != "internal" else group
        positive = r["has_positives"] if cohort == "healthy" else True
        if (not isinstance(positive, (bool, np.bool_, int, np.integer)) or positive not in (0, 1)
                or group is None or folder is None or group == "" or folder == ""):
            raise ValueError("Missing or invalid N5 grouping metadata")
        meta = group, folder, bool(positive)
        if metadata[i] is None:
            metadata[i] = meta
        elif metadata[i] != meta:
            raise ValueError("Image grouping changed across N5 fits")
        if cohort != "healthy" and r["empty"] and (r["bf"] is not None or r["hd95"] is not None):
            raise ValueError("Empty positive predictions must have null boundary scores")
        data[i, j] = tuple(r[k] for k in fields)
        seen[i, j] = True

    # Assign anonymous internal array positions in index order, independent of row order.
    packed = {}
    for cohort, (fields, data, seen, metadata) in tables.items():
        if not seen.all():
            raise ValueError("Incomplete N5 fit-image matrix")
        x = {name: data[:, :, i] for i, name in enumerate(fields)}
        empty = x["empty"]
        if not ((empty == 0) | (empty == 1)).all():
            raise ValueError("Invalid predicted-empty indicator")
        if cohort == "healthy":
            x["fp"] = 1.0 - x.pop("empty")
            if (not ((x["fp100"] == 0) | (x["fp100"] == 1)).all()
                    or (x["fp100"] > x["fp"]).any()
                    or not ((x["area"] > 0) == (x["fp"] == 1)).all()):
                raise ValueError("Inconsistent healthy-frame predictions")
        else:
            missing = empty == 1
            if (x["dice"][missing].any() or x["iou"][missing].any()
                    or not np.array_equal(np.isnan(x["bf"]), missing)
                    or not np.array_equal(np.isnan(x["hd95"]), missing)):
                raise ValueError("Inconsistent positive-frame predictions")
        for name, arr in x.items():
            checked = arr[empty == 0] if name in ("bf", "hd95") else arr
            if (not np.isfinite(checked).all() or (checked < 0).any()
                    or (name != "hd95" and (checked > 1).any())):
                raise ValueError("Invalid N5 score")

        groups, folders, links = {}, {}, {}
        for group, folder, pos in metadata:
            groups.setdefault(group, len(groups))
            folders.setdefault(folder, len(folders))
            if links.setdefault(folder, (group, pos)) != (group, pos):
                raise ValueError("A folder has conflicting N5 labels or groups")
        _, ng, nf = counts[cohort]
        if len(groups) != ng or (nf is not None and len(folders) != nf):
            raise ValueError("N5 group or folder count differs from the audit")
        g = np.array([groups[row[0]] for row in metadata])
        f = np.array([folders[row[1]] for row in metadata])
        pos = np.array([row[2] for row in metadata], dtype=bool)
        packed[cohort] = x, g, f, pos
    return packed


def _n5_counts(draws, n):
    counts = np.zeros((len(draws), n), dtype=float)
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1.0)
    # Leading row gives the observed estimate using every unit once.
    return np.vstack((np.ones(n), counts))


def _n5_divide(num, den):
    return np.divide(num, den, out=np.full(np.broadcast_shapes(np.shape(num), np.shape(den)),
                                         np.nan), where=np.asarray(den) > 0)


def _n5_number(value):
    return float(value) if np.isfinite(value) else None


def _n5_interval(series):
    values = series[1:][np.isfinite(series[1:])]
    return {"estimate": _n5_number(series[0]),
            "ci95": np.percentile(values, (2.5, 97.5)).tolist()
                    if len(values) and np.isfinite(series[0]) else [None, None],
            "valid_draws": int(len(values))}


def _n5_project(x, groups, group_weights, scale):
    # Collapse to cluster totals before multiplying by bootstrap multiplicities.
    sums = np.zeros((group_weights.shape[1], x.shape[1]))
    np.add.at(sums, groups, x * scale[:, None])
    return (group_weights @ sums).reshape(len(group_weights), len(_N5_MODELS), -1)


def _n5_average(values, fit_weights):
    return np.einsum("bmc,bc->bm", values, fit_weights) / len(_N5_CELLS)


def _n5_cohort(name, packed, rng, fit_weights, per_fit):
    x, g, f, pos = packed
    n = len(g)
    sizes = np.bincount(g)
    ng = len(sizes)
    W = _n5_counts(rng.integers(ng, size=(_N5_DRAWS, ng)), ng)
    scales = {"image": np.ones(n), "group": 1.0 / sizes[g]}
    summary = {"images": n, "groups": ng, "wide": {}, "restricted": {}, "supplement": {}}
    if name != "internal":
        scales["folder"] = 1.0 / np.bincount(f)[f]
        summary["folders"] = int(f.max() + 1)
    models = []
    for model, arm in _N5_MODELS:
        result = {unit: {} for unit in scales}
        summary[arm][model] = result
        models.append(result)
    metrics = ("fp", "fp100", "area") if name == "healthy" else ("dice", "iou", "empty")
    dice = {}
    for unit, scale in scales.items():
        denom = W @ np.bincount(g, weights=scale)
        for metric in metrics:
            cells = _n5_project(x[metric], g, W, scale) / denom[:, None, None]
            values = _n5_average(cells, fit_weights)
            for j, model in enumerate(models):
                model[unit][metric] = _n5_interval(values[:, j])
            if metric == "dice":
                dice[unit] = values
                if unit == "image":
                    dice["cells"] = cells
            if unit == "image":
                for item, value in zip(per_fit, cells[0].ravel()):
                    item[name][metric] = float(value)

    if name != "healthy":
        # Ratios pool all nonempty image-fit pairs, including their draw weights.
        valid = 1.0 - x["empty"]
        valid_per_fit = valid.sum(axis=0).astype(int)
        denominators = _n5_average(_n5_project(valid, g, W, scales["image"]), fit_weights)
        for j, model in enumerate(models):
            total = len(_N5_CELLS) * n
            pairs = int(valid_per_fit.reshape(len(models), -1)[j].sum())
            model.update(nonempty_pairs=pairs, empty_pairs=total - pairs, conditional={})
        for item, count in zip(per_fit, valid_per_fit):
            item[name]["empty_count"] = n - int(count)
        for metric in ("bf", "hd95"):
            v = np.nan_to_num(x[metric], nan=0.0)
            numerators = _n5_average(_n5_project(v, g, W, scales["image"]), fit_weights)
            ratio = _n5_divide(numerators, denominators)
            for j, model in enumerate(models):
                model["conditional"][metric] = _n5_interval(ratio[:, j])
            for item, value in zip(per_fit, _n5_divide(v.sum(axis=0), valid_per_fit)):
                item[name][metric] = _n5_number(value)
    else:
        for j, model in enumerate(models):
            model["fp_count"] = int(x["fp"].sum(axis=0).reshape(len(models), -1)[j].sum())
            model["fp100_count"] = int(x["fp100"].sum(axis=0).reshape(len(models), -1)[j].sum())
            model["subgroups"] = {}
        for label, mask in (("negative_only", ~pos), ("from_positive", pos)):
            summary[label] = {"images": int(mask.sum()), "folders": int(len(np.unique(f[mask])))}
            for model in models:
                model["subgroups"][label] = {}
            for metric in metrics:
                values = (x[metric][mask].reshape(int(mask.sum()), len(models), len(_N5_CELLS))
                          .mean(axis=(0, 2)) if mask.any() else np.full(len(models), np.nan))
                for j, model in enumerate(models):
                    model["subgroups"][label][metric] = _n5_number(values[j])
    return summary, dice


def _n5_tau(x, y):
    """Vectorised Kendall tau-b. The last dimension indexes architectures."""
    i, j = np.triu_indices(x.shape[-1], 1)
    a = np.sign(x[..., i] - x[..., j])
    b = np.sign(y[..., i] - y[..., j])
    return _n5_divide((a * b).sum(axis=-1),
                      np.sqrt((a * a).sum(axis=-1) * (b * b).sum(axis=-1)))


def _n5_weighted(values, weights):
    valid = np.isfinite(values)
    return _n5_divide((np.where(valid, values, 0.0) * weights).sum(axis=1),
                      (valid * weights).sum(axis=1))


def _n5_rankings(scores, fit_weights):
    n = len(_N5_WIDE)
    result = {}
    leaders = {}
    for cohort in ("internal", "positive"):
        x = scores[cohort]["image"][:, :n]
        difference = x[:, None, :] - x[:, :, None]
        ranks = (1 + (difference > 0).sum(axis=-1) +
                 0.5 * ((difference == 0).sum(axis=-1) - 1))
        top = leaders[cohort] = x == x.max(axis=1, keepdims=True)
        frequency = (top[1:] / top[1:].sum(axis=1, keepdims=True)).mean(axis=0)
        result[cohort] = {model: dict(_n5_interval(ranks[:, i]),
                                      top_frequency=float(frequency[i]))
                          for i, model in enumerate(_N5_WIDE)}
    a, b = (scores[name]["image"][:, :n] for name in ("internal", "positive"))
    tau = _n5_tau(a, b)
    perm = np.array(list(itertools.permutations(range(n))))
    null = _n5_tau(a[0], b[0, perm])
    p = (float(np.mean(np.abs(null) >= abs(tau[0]))) if np.isfinite(tau[0]) else None)
    result["cross_cohort_tau_b"] = dict(_n5_interval(tau), p_exact_two_sided=p,
                                        permutations=len(perm))
    result["leave_one_out_tau_b"] = {
        name: _n5_number(_n5_tau(np.delete(a[0], i), np.delete(b[0], i)))
        for i, name in enumerate(_N5_WIDE)}
    changed = (leaders["internal"] != leaders["positive"]).any(axis=1)
    result["top_set_changed"] = bool(changed[0])
    result["top_set_change_frequency"] = float(changed[1:].mean())
    result["positive_minus_internal_dice"] = {
        name: _n5_interval(b[:, i] - a[:, i]) for i, name in enumerate(_N5_WIDE)}

    # Compare all distinct two-cell combinations with the nine matched transfers.
    # Never count two copies of a single fit as an independent internal pair.
    a, b = (scores[name]["cells"][:, :n].swapaxes(1, 2) for name in ("internal", "positive"))
    first, second = np.triu_indices(len(_N5_CELLS), 1)
    within = _n5_weighted(_n5_tau(a[:, first], a[:, second]),
                          fit_weights[:, first] * fit_weights[:, second])
    cross = _n5_weighted(_n5_tau(a, b), fit_weights)
    result["mean_internal_pair_tau_b"] = _n5_interval(within)
    result["mean_matched_cross_tau_b"] = _n5_interval(cross)
    result["matched_minus_internal_tau_b"] = _n5_interval(cross - within)
    return result


def _n5_contrasts(scores):
    wide = _N5_MODELS.index(("unet_reference", "wide"))
    restricted = _N5_MODELS.index(("unet_reference", "restricted"))
    result = {}
    for name in ("internal", "positive"):
        x = scores[name]["image"]
        delta = x[:, wide] - x[:, restricted]
        # Include the observed case in the numerator and denominator.
        p = (1 + int((np.abs(delta[1:] - delta[0]) >= abs(delta[0])).sum())) / len(delta)
        cells = scores[name]["cells"][0]
        result[name] = dict(_n5_interval(delta), p_two_sided=p,
                            cell_differences=(cells[wide] - cells[restricted]).tolist())
    first, second = sorted(result.values(), key=lambda row: row["p_two_sided"])
    first["p_holm"] = min(1.0, 2.0 * first["p_two_sided"])
    second["p_holm"] = max(first["p_holm"], second["p_two_sided"])
    return result


def _n5_components(cells):
    """Balanced ANOVA on fit means. Estimate signed variance components by moments.

    Model main effects are fixed. All remaining effects are random. With one
    value per cell, the three-way interaction is confounded with residual error.
    """
    x = cells[0, :len(_N5_WIDE)].reshape(len(_N5_WIDE), 3, 3)
    a, p, s = x.shape
    mu = x.mean()
    A = x.mean(axis=(1, 2), keepdims=True) - mu
    P = x.mean(axis=(0, 2), keepdims=True) - mu
    S = x.mean(axis=(0, 1), keepdims=True) - mu
    AP = x.mean(axis=2, keepdims=True) - mu - A - P
    AS = x.mean(axis=1, keepdims=True) - mu - A - S
    PS = x.mean(axis=0, keepdims=True) - mu - P - S
    eps = x - mu - A - P - S - AP - AS - PS
    def ms(effect, df):
        return float((np.broadcast_to(effect, x.shape) ** 2).sum() / df)
    mp = ms(P, p - 1)
    msd = ms(S, s - 1)
    map_ = ms(AP, (a - 1) * (p - 1))
    mas = ms(AS, (a - 1) * (s - 1))
    mps = ms(PS, (p - 1) * (s - 1))
    me = ms(eps, (a - 1) * (p - 1) * (s - 1))
    return {"partition": (mp - map_ - mps + me) / (a * s),
            "seed": (msd - mas - mps + me) / (a * p),
            "model_partition": (map_ - me) / s, "model_seed": (mas - me) / p,
            "partition_seed": (mps - me) / a, "three_way_plus_error": me}


def _n5_compute(records, counts):
    packed = _n5_load(records, counts)
    rng = np.random.default_rng(_N5_SEED)
    partitions = rng.integers(3, size=(_N5_DRAWS, 3))
    seeds = rng.integers(3, size=(_N5_DRAWS, 3))
    crossed = (3 * partitions[:, :, None] + seeds[:, None, :]).reshape(_N5_DRAWS, 9)
    weights = _n5_counts(crossed, len(_N5_CELLS))
    per_fit = [dict(model=m, arm=a, partition=p, seed=s, internal={}, positive={}, healthy={})
               for m, a, p, s in _N5_FITS]
    cohorts, scores = {}, {}
    for name in ("internal", "positive", "healthy"):
        cohorts[name], scores[name] = _n5_cohort(name, packed[name], rng, weights, per_fit)
    return {
        "schema": "n5_statistics_v1",
        "design": {
            "fits": len(_N5_FITS), "main_models": list(_N5_WIDE),
            "cell_order_partition_seed": [list(t) for t in _N5_CELLS],
            "bootstrap_draws": _N5_DRAWS, "bootstrap_seed": _N5_SEED,
            "draw_order": ["partition", "seed", "internal", "positive", "healthy"],
            "bootstrap": "Cross independent partition and seed draws. Draw groups within cohort. "
                         "Use common multiplicities across models and arms.",
            "ci95": "Percentiles 2.5 and 97.5 of finite draws. Undefined values are null.",
            "weights": "Image, equal group or equal contributing folder. Retain linked clusters.",
            "conditional": "Nonempty image-fit pairs pooled for BF at 2 px and HD95 in pixels.",
            "healthy": "FP indicates any foreground. FP100 requires an 8-connected region of "
                       "at least 100 native pixels. Area is the fraction of foreground pixels.",
            "subgroups": "Healthy image means split by original folder positive status.",
            "ranking": "Descending mean image Dice over nine fits, midranks, tied top credit "
                       "split equally. Top change compares sets of tied leaders.",
            "tau": "Two-sided exact label permutation test of internal versus positive ranks. "
                   "Distinct internal pairs use products of cell multiplicities. "
                   "Omit undefined tau values in pair means.",
            "unet_lr": "Paired wide minus restricted mean image Dice. Two-sided centered "
                       "bootstrap with plus-one correction and Holm across two cohorts.",
            "variance_components": "Signed balanced method-of-moments estimates on fit image "
                                   "Dice means. Model fixed, other effects random.",
        },
        "cohorts": cohorts, "rankings": _n5_rankings(scores, weights),
        "unet_lr": _n5_contrasts(scores),
        "variance_components": {k: _n5_components(scores[k]["cells"])
                                for k in ("internal", "positive")},
        "per_fit": per_fit,
    }


def summarise(records, out):
    """Write only public N5 aggregates and return a smaller JSON-safe summary."""
    result = _n5_compute(records, _N5_COUNTS)
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    out.mkdir(parents=True, exist_ok=True)
    (out / "n5_statistics.json").write_text(text + "\n", encoding="utf-8")
    compact = {key: result[key] for key in ("schema", "rankings", "unet_lr")}
    compact["cohorts"] = {}
    for key, cohort in result["cohorts"].items():
        c = compact["cohorts"][key] = {"images": cohort["images"], "groups": cohort["groups"]}
        for arm in ("wide", "restricted", "supplement"):
            c[arm] = {model: {metric: value["estimate"] for metric, value in row["image"].items()}
                      for model, row in cohort[arm].items()}
    return compact

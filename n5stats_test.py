"""Run with python -B n5stats_test.py [--full]. No study data or files required."""
import json
import sys
import time
from unittest.mock import MagicMock

import numpy as np

import n5stats as stats


SMALL = {"internal": (5, 3, None), "positive": (5, 3, 4), "healthy": (7, 3, 4)}


class Synthetic:
    def __init__(self, counts):
        self.counts = counts

    def __len__(self):
        return sum(value[0] for value in self.counts.values()) * len(stats._N5_FITS)

    def __iter__(self):
        for model, arm, partition, seed in stats._N5_FITS:
            m = stats._N5_MODELS.index((model, arm))
            for cohort, (n, groups, folders) in self.counts.items():
                for i in range(n):
                    f = i % (folders or groups)
                    g = f % groups
                    r = dict(model=model, arm=arm, partition=partition, seed=seed,
                             cohort=cohort, index=i, folder=f, group="secret" + str(g),
                             has_positives=cohort != "healthy" or f % 2 == 0,
                             dice=None, iou=None, bf=None, hd95=None, fp100=None)
                    if cohort == "healthy":
                        r.update(empty=i % 2, fp100=int(i % 4 == 0), area=.1 * (1 - i % 2))
                    elif arm == "supplement":
                        r.update(empty=1, dice=0.0, iou=0.0, area=0.0)
                    else:
                        level = 4 if arm == "restricted" else m
                        base = .1 * (1 + (level if cohort == "internal" else 5 - level))
                        d = base + .01 * (i % 5) ** 2 + .005 * (partition - 2) + .01 * (seed - 2028)
                        if arm == "restricted":
                            d -= .03
                        r.update(empty=0, dice=d, iou=d / (2 - d), area=.3, bf=.8, hd95=4.0)
                    yield r


def small():
    records = list(Synthetic(SMALL))
    report = stats._n5_compute(records, SMALL)
    assert report == stats._n5_compute(records[::-1], SMALL)
    assert "secret" not in json.dumps(report, allow_nan=False)
    assert len(report["per_fit"]) == 72
    pos = report["cohorts"]["positive"]
    model = pos["wide"]["egeunet"]
    for unit, value in [("image", .66), ("folder", .655), ("group", .6 + (.25 / 3 + .05) / 3)]:
        np.testing.assert_allclose(model[unit]["dice"]["estimate"], value)
    np.testing.assert_allclose(model["conditional"]["hd95"]["ci95"], [4., 4.])
    supplement = pos["supplement"]["nnUNet_2d"]
    assert supplement["empty_pairs"] == 45
    assert supplement["conditional"]["bf"] == dict(estimate=None, ci95=[None, None], valid_draws=0)
    healthy = report["cohorts"]["healthy"]["wide"]["pranet"]
    assert healthy["image"]["fp"]["estimate"] == 4 / 7
    assert healthy["image"]["fp100"]["estimate"] == 2 / 7
    assert healthy["subgroups"]["negative_only"]["fp"] == 0
    assert healthy["subgroups"]["from_positive"]["fp"] == 1
    rank = report["rankings"]
    assert rank["cross_cohort_tau_b"]["estimate"] == -1
    assert rank["cross_cohort_tau_b"]["p_exact_two_sided"] == 2 / 720
    assert rank["top_set_change_frequency"] == 1
    assert rank["mean_internal_pair_tau_b"]["estimate"] == 1
    assert rank["matched_minus_internal_tau_b"]["ci95"] == [-2., -2.]
    assert rank["positive"]["egeunet"]["top_frequency"] == 1
    assert rank["internal"]["unext"]["ci95"] == [1., 1.]
    for name, row in report["unet_lr"].items():
        assert row["p_holm"] == 2 / 2001
        np.testing.assert_allclose(row["ci95"], [.03, .03])
        comps = report["variance_components"][name]
        np.testing.assert_allclose([comps["partition"], comps["seed"]], [.005**2, .01**2])
    for replacement in (records[1], dict(records[0], group="bad"), dict(records[0], dice=np.nan)):
        try:
            stats._n5_compute([replacement] + records[1:], SMALL)
        except ValueError:
            pass
        else:
            raise AssertionError("Should reject mismatched or invalid records")
    for r in records:
        if r["cohort"] != "healthy" and r["arm"] != "supplement":
            r.update(dice=.5, iou=1/3)
    tied = stats._n5_compute(records, SMALL)
    assert tied["rankings"]["cross_cohort_tau_b"]["p_exact_two_sided"] is None
    assert tied["rankings"]["internal"]["pranet"]["estimate"] == 3.5
    np.testing.assert_allclose(tied["rankings"]["internal"]["pranet"]["top_frequency"], 1/6)
    assert tied["unet_lr"]["internal"]["p_holm"] == 1
    json.dumps(tied, allow_nan=False)


def full():
    start = time.monotonic()
    out = MagicMock()
    rows = Synthetic(stats._N5_COUNTS)
    compact = stats.summarise(rows, out)
    out.__truediv__.assert_called_once_with("n5_statistics.json")
    text = out.__truediv__.return_value.write_text.call_args.args[0]
    assert "secret" not in text
    report = json.loads(text)
    assert len(report["per_fit"]) == 72
    assert report["rankings"] == compact["rankings"]
    assert compact["rankings"]["cross_cohort_tau_b"]["p_exact_two_sided"] == 2 / 720
    print("Full smoke passed", len(rows), "rows", len(text), "bytes",
          len(json.dumps(compact, allow_nan=False)), "compact bytes",
          round(time.monotonic() - start, 2), "seconds")


if __name__ == "__main__":
    small()
    print("Synthetic checks passed")
    if "--full" in sys.argv:
        full()

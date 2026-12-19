"""Offline synthetic checks for n5selection.py. No measured timings are used."""
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import n5selection as n


HERE = Path(__file__).resolve().parent
VALIDATION = HERE / "n4_results.json"
if not VALIDATION.is_file():
    VALIDATION = HERE / "stage7" / "n4_results.json"
GPU, CPU = "cuda_fp32", "cpu_fp32_t2"
UNET, LR, UNEXT, EGE, PRANET, ULTRA = n.MODELS
START = datetime(2020, 1, 1, 12, tzinfo=timezone.utc)


class CalibrationClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return START + timedelta(hours=25)


def latency(day, target, model, mode, block, i):
    if target == CPU:
        return 50_000_000
    if mode == "inference":
        return (4 if model == LR else 15) * 1_000_000
    if model == UNET:
        if day < 3:
            return n.LIMIT_NS
        return 36_000_000 if block == 1 and i <= 50 else 31_000_000
    if model == PRANET and day == 1:
        return 25_000_000
    if model == EGE and not (day == 1 and block == 1 and i <= 60):
        return 20_000_000
    return 40_000_000


def generate(folder, day, target, panel):
    folder.mkdir(parents=True)
    names = n.MODELS if target == GPU else n.MODELS[:-1]
    results = {m: {} for m in names}
    raw = folder / "timing_samples.csv"
    with raw.open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("day target block position model mode mode_position trial frame_slot "
                   "latency_ns on_time".split())
        for position, model in enumerate(names, 1):
            for mp, mode in enumerate(("inference", "pipeline"), 1):
                data = []
                for b in range(1, 11):
                    for i in range(1, 101):
                        ns = latency(day, target, model, mode, b, i)
                        data.append(ns)
                        w.writerow([day, target, b, position, model, mode, mp, i, i - 1, ns,
                                    int(ns <= n.LIMIT_NS)])
                results[model][mode] = n.statistics_ns(data)
    start = START + timedelta(days=day - 1)
    s = dict(day=day, target=target, status="COMPLETE", cohort="primary", partition=1,
             seed=2027, epoch=50, batch=1, input_size=[256, 256], runtime="pytorch_eager",
             order_seed=20270100 + day, quantile_method="linear", block_count=10,
             trials_per_block=100, precision="fp32", n_per_mode=1000, deadline_ms=33.3,
             started_utc=start.isoformat(), finished_utc=(start + timedelta(minutes=10)).isoformat(),
             session_nonce=f"{target}-{day}", timing_sha256="a"*64, frames_sha256="b"*64,
             environment=dict(gpu="Tesla T4" if target == GPU else None,
                              cpu="example CPU", torch="example", threads=2),
             residency="all_resident", peak_allocated_bytes=None, process_peak_rss_bytes=None,
             skipped={} if target == GPU else {ULTRA: "CUDA only"},
             checkpoints={m: panel[m]["checkpoint"] for m in names},
             samples_sha256=n.sha(raw.read_bytes()), results=results)
    (folder / "timing_summary.json").write_text(json.dumps(s), encoding="utf8")


class TestSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.panel = n.validation_panel(VALIDATION)
        cls.days = [cls.root / str(i) for i in (1, 2, 3)]
        for day, path in enumerate(cls.days, 1):
            for target in (GPU, CPU):
                generate(path / target, day, target, cls.panel)
        cls.lock = cls.root / "lock.json"
        with patch.object(n, "datetime", CalibrationClock):
            cls.digest = n.freeze(VALIDATION, *cls.days[:2], cls.lock)

    def assess(self, digest):
        return n.assess(VALIDATION, *self.days[:2], self.lock, digest, self.days[2],
                        self.root / "assessment.json")

    def test_selection(self):
        locked = json.loads(self.lock.read_bytes())
        self.assertEqual(locked["targets"][GPU]["choices"],
                         {"pipeline_p95": UNET, "inference_mean": LR})
        self.assertIsNone(locked["targets"][CPU]["choices"]["pipeline_p95"])
        self.assertNotIn(ULTRA, locked["targets"][CPU]["daily"][0])
        self.assertAlmostEqual(locked["panel"][LR]["validation_dice"], 0.8700921382302274)
        self.assertEqual(locked["panel"][UNET]["checkpoint"], self.panel[UNET]["checkpoint"])
        day = locked["targets"][GPU]["daily"][0]
        tie = {m: {"validation_dice": 0.7} for m in n.MODELS}
        self.assertEqual(n.choose(tie, [day, day])["choices"]["pipeline_p95"], UNET)
        with self.assertRaises(FileExistsError):
            n.freeze(VALIDATION, *self.days[:2], self.lock)

    def test_outcomes_and_intervals(self):
        first = n.describe(VALIDATION, [self.days[0] / GPU], self.root / "day1.json")
        self.assertNotIn("choices", first["targets"][GPU])
        result = self.assess(self.digest)
        paired = result["paired"]
        self.assertEqual(paired["n_targets"], 2)
        self.assertEqual(paired["pipeline_p95_minus_inference_mean"], 0.5)
        self.assertEqual(paired["pipeline_p95"]["success"], [GPU])
        self.assertEqual(paired["inference_mean"]["miss"], [GPU])
        self.assertEqual(paired["inference_mean"]["abstention"], [CPU])
        self.assertEqual(paired["infeasible_day3"], [CPU])
        models = result["targets"][GPU]["models"]
        self.assertEqual(first["targets"][GPU]["models"][EGE]["daily"][0],
                         models[EGE]["daily"][0])
        self.assertTrue(models[UNET]["sustained_fit"])
        self.assertFalse(models[EGE]["sustained_fit"])
        self.assertTrue(models[EGE]["pooled"]["pipeline"]["p95_pass"])
        third = models[UNET]["daily"][2]["pipeline"]
        self.assertEqual(third["fraction_on_time"], 0.95)
        self.assertEqual(third["p95_ms"], 31.25)
        self.assertEqual(third["p95_ms_ci95"], [31.0, 36.0])
        self.assertEqual(models[UNET]["pooled"]["pipeline"]["n"], 3000)

    def test_lock_rejection(self):
        with self.assertRaisesRegex(ValueError, "digest"):
            self.assess("0"*64)
        raw = self.lock.read_bytes()
        self.addCleanup(self.lock.write_bytes, raw)
        for field in ("timestamp", "choice"):
            lock = json.loads(raw)
            if field == "timestamp":
                lock["frozen_utc"] = (START + timedelta(hours=48)).isoformat()
            else:
                lock["targets"][GPU]["choices"]["pipeline_p95"] = LR
            changed = json.dumps(lock).encode()
            self.lock.write_bytes(changed)
            with self.assertRaisesRegex(ValueError, "precede day 3|choices changed"):
                self.assess(n.sha(changed))

    def test_invalid_calibration(self):
        path = self.days[1] / GPU / "timing_summary.json"
        raw = path.read_bytes()
        self.addCleanup(path.write_bytes, raw)
        for key, bad in (("started_utc", (START + timedelta(hours=17)).isoformat()),
                         ("started_utc", (START + timedelta(hours=10)).isoformat()),
                         ("frames_sha256", "0"*64), ("session_nonce", GPU + "-1"),
                         ("cohort", "supplement"), ("samples_sha256", "0"*64),
                         ("checkpoints", {}), ("precision", "amp"),
                         ("environment", dict(cpu="test", torch="example", gpu="GPU B"))):
            s = json.loads(raw)
            s[key] = bad
            path.write_text(json.dumps(s), encoding="utf8")
            with self.subTest(field=key), self.assertRaises(ValueError):
                n.load_days(VALIDATION, [d / GPU for d in self.days[:2]])


if __name__ == "__main__":
    unittest.main()

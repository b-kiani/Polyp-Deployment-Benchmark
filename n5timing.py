"""One fresh session of paired batch-one timing. The caller authenticates inputs.

Call once per target, with a separate output folder for each. N5_DAY is 1,
2 or 3. Run the supplementary nnU-Net separately from the primary candidates.
"""
import csv
import gc
import hashlib
import io
import json
import os
import platform
import random
import secrets
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import PIL
from PIL import Image
import torch
import torch.nn.functional as F
from n5models import load_model


PRIMARY = {"unet_reference", "lraspp_mobilenet_v3", "pranet", "unext",
           "egeunet", "ultralight_vm_unet"}
SUPPLEMENT = "nnUNet_2d"
BLOCKS, FRAMES, WARM = 10, 100, 5
LIMIT_NS = 33_300_000
MODES = ("inference", "pipeline")
COLUMNS = ("day", "target", "block", "position", "model", "mode",
           "mode_position", "trial", "frame_slot", "latency_ns", "on_time")


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _schedule(names, seed):
    """Balanced positions in random cyclic orders, with paired, shared frames."""
    order, frames = random.Random(seed), random.Random(seed + 100)
    names = sorted(names)
    order.shuffle(names)
    phase = {name: i % 2 for i, name in enumerate(names)}
    shifts = []
    for b in range(BLOCKS):
        if not shifts:
            order.shuffle(names)
            shifts = order.sample(range(len(names)), len(names))
        k = shifts.pop()
        slots = frames.sample(range(FRAMES), FRAMES)
        yield slots, [(name, MODES if (phase[name]+b) % 2 == 0 else MODES[::-1])
                      for name in names[k:] + names[:k]]


def _summarise(ns):
    x = sorted(ns)
    n = len(x)
    if n != FRAMES * BLOCKS or x[0] <= 0:
        raise ValueError("Invalid or incomplete latency samples")

    def percentile(p):
        # Type 7 linear interpolation with integer weights at the threshold.
        i, r = divmod((n - 1) * p, 100)
        return ((100 - r) * x[i] + r * x[i + 1]) / 100

    p50, p95, p99 = map(percentile, (50, 95, 99))
    total, count = sum(x), sum(v <= LIMIT_NS for v in x)
    return dict(n=n, mean_ms=total/n/1e6, p50_ms=p50/1e6, p95_ms=p95/1e6,
                p99_ms=p99/1e6, on_time=count, fraction_on_time=count/n,
                p95_pass=p95 <= LIMIT_NS, mean_pass=total <= n * LIMIT_NS)


def _rss():
    # Process-lifetime high-water mark. Never attribute this to one model.
    try:
        import resource
        units = 1 if platform.system() == "Darwin" else 1024
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * units)
    except (ImportError, OSError):
        return None


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def _environment(device):
    cuda = device.type == "cuda"
    cpu = next((line.split(":", 1)[1].strip() for line in _read("/proc/cpuinfo").splitlines()
                if line.startswith("model name") and ":" in line), None)
    return dict(cpu=cpu, system=platform.system(), machine=platform.machine(),
                logical_cpus=os.cpu_count(), cpu_max=_read("/sys/fs/cgroup/cpu.max") or None,
                affinity_count=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                gpu=torch.cuda.get_device_name(device) if cuda else None,
                gpu_bytes=torch.cuda.get_device_properties(device).total_memory if cuda else None,
                torch=str(torch.__version__), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version() if cuda else None,
                threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                python=platform.python_version(), numpy=np.__version__, pillow=PIL.__version__,
                timer_resolution_s=time.get_clock_info("perf_counter").resolution)


def _telemetry(device):
    # Query only a fixed list of nonidentifying attributes. Do not save stderr.
    row = dict(utc=_utc(), process_peak_rss_bytes=_rss())
    if device.type != "cuda":
        return row
    index = device.index if device.index is not None else torch.cuda.current_device()
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible:
        ids = visible.split(",")
        if index >= len(ids) or not ids[index].strip().isdigit():
            return row
        index = int(ids[index])
    for fields in ("driver_version,pstate,temperature.gpu,power.draw,power.limit,"
                   "clocks.current.sm,clocks.current.memory,utilization.gpu",
                   "clocks_event_reasons.active", "clocks_throttle_reasons.active"):
        try:
            result = subprocess.run(["nvidia-smi", "-i", str(index), "--query-gpu="+fields,
                                     "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, check=True, timeout=5)
            values = result.stdout.strip().split(",")
            if len(values) == len(fields.split(",")) and "\n" not in result.stdout.strip():
                row.update(zip(fields.split(","), (v.strip() for v in values)))
                if fields.endswith("active"):
                    break
        except (OSError, subprocess.SubprocessError):
            continue
    return row


def _decode(model, encoded):
    with Image.open(io.BytesIO(encoded)) as image:
        native = image.convert("RGB")
    resized = native.resize((256, 256), Image.Resampling.BILINEAR)
    return native, model.prepare(np.array(resized, dtype=np.uint8)).contiguous().unsqueeze(0)


def _pipeline(model, encoded, device):
    native, x = _decode(model, encoded)
    y = model.network(x.to(device))
    scores = F.interpolate(y.float(), size=(native.height, native.width),
                           mode="bilinear", align_corners=False)
    alpha = scores[0, 0].ge(0).to(torch.uint8).mul_(102).cpu().numpy()
    native.paste((255, 0, 0), (0, 0, *native.size), Image.fromarray(alpha))
    return np.array(native, dtype=np.uint8)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed(fn, x, device):
    _sync(device)
    start = time.perf_counter_ns()
    result = fn(x)
    _sync(device)
    elapsed = time.perf_counter_ns() - start
    del result
    return elapsed


def _measure(model, mode, frames, inputs, slots, device):
    if mode == "inference":
        # All transfers and decoding are outside the inference-only timer.
        data = [x.to(device) for x in inputs]
        fn = model.network
    else:
        data = frames
        fn = lambda x: _pipeline(model, x, device)
    warm = [_timed(fn, data[i], device) for i in slots[-WARM:]]
    cuda = device.type == "cuda"
    memory = {}
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
        memory["baseline_allocated_bytes"] = torch.cuda.memory_allocated(device)
    memory["started_utc"] = _utc()
    times = [_timed(fn, data[i], device) for i in slots]
    if cuda:
        peak = torch.cuda.max_memory_allocated(device)
        memory.update(peak_allocated_bytes=peak, peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                      above_baseline_bytes=peak - memory["baseline_allocated_bytes"])
    return times, dict(warmup_ns=warm, process_peak_rss_bytes=_rss(), **memory)


def _check_rows(pairs, device):
    requested, skipped = {}, {}
    for row, path in pairs:
        name = row["model"]
        if name in requested or name not in PRIMARY | {SUPPLEMENT}:
            raise ValueError("Expected one reference checkpoint per model")
        if row["partition"] != 1 or row["seed"] != 2027 or row["status"] != "PASS":
            raise ValueError("Unexpected timing checkpoint")
        if name == SUPPLEMENT:
            if row["epochs"] != 50 or row["iterations"] != 8750:
                raise ValueError("Expected final nnU-Net checkpoint")
        elif row["arm"] != "wide" or row["updates"] != 8750:
            raise ValueError("Expected final N4 main-arm checkpoint")
        requested[name] = (row, path)
    if not requested or (SUPPLEMENT in requested and len(requested) != 1):
        raise ValueError("Supply primary models or the separate supplement")
    if device.type == "cpu" and "ultralight_vm_unet" in requested:
        skipped["ultralight_vm_unet"] = "Official fused selective scan requires CUDA"
        print("TIMING_SKIP", json.dumps(skipped), flush=True)
    return {n: pair for n, pair in requested.items() if n not in skipped}, skipped


def _load(pair, name, frames, device, startup, block):
    # First call after weight loading, excluding the already initialised runtime.
    _sync(device)
    t0 = time.perf_counter_ns()
    model = load_model(*pair, device)
    try:
        _sync(device)
        load_ns = time.perf_counter_ns() - t0
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = False
        first = _timed(lambda x: _pipeline(model, x, device), frames[0], device)
        startup.append(dict(model=name, block=block, load_ns=load_ns, first_pipeline_ns=first))
        return model
    except BaseException:
        model.close()
        raise


def _check_inputs(model, frames, device, amp):
    data = [_decode(model, f)[1] for f in frames]
    if any(x.shape != (1, 3, 256, 256) or x.dtype != torch.float32 or
           x.device.type != "cpu" for x in data):
        raise ValueError("Invalid preprocessed timing inputs")
    if bool(getattr(model, "uses_amp", False)) != amp:
        raise ValueError("Unexpected autocast policy")
    y = model.network(data[0].to(device))
    if (y.shape != (1, 1, 256, 256) or y.device.type != device.type or
            (not amp and y.dtype != torch.float32) or not torch.isfinite(y).all().item()):
        raise ValueError("Invalid preflight logits or device fallback")
    return data


def _clear(models, device):
    while models:
        models.popitem()[1].close()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _preload(requested, frames, device, amp, models, startup, seed):
    order = sorted(requested)
    random.Random(seed + 200).shuffle(order)
    data = {}
    try:
        for name in order:
            models[name] = _load(requested[name], name, frames, device, startup, 0)
            data[name] = _check_inputs(models[name], frames, device, amp)
        if device.type != "cuda" or torch.cuda.mem_get_info(device)[0] >= 1024**3:
            return data, "all_resident"
        reason = "less than 1 GiB of free CUDA memory"
    except torch.cuda.OutOfMemoryError:
        if device.type != "cuda":
            raise
        reason = "CUDA out of memory during preload"
    print("TIMING_RELOAD", reason, flush=True)
    _clear(models, device)
    for name in order:
        if name not in data:
            models[name] = _load(requested[name], name, frames, device, startup, 0)
            data[name] = _check_inputs(models[name], frames, device, amp)
            _clear(models, device)
    return data, "reload_per_block: " + reason


@torch.inference_mode()
def run_timing(pairs, frames, device, out):
    """Time the caller's verified P1/s2027 final models on 100 validation frames."""
    day = int(os.getenv("N5_DAY", "1"))
    if day not in (1, 2, 3) or device.type not in ("cpu", "cuda"):
        raise ValueError("Expected day 1, 2 or 3 on CPU or CUDA")
    if device.type == "cpu" and torch.get_num_threads() not in (1, 2, 4):
        raise ValueError("Select CPU intra-op threads 1, 2 or 4 before timing")
    if len(frames) != FRAMES or any(not isinstance(f, bytes) or not f for f in frames):
        raise ValueError("Expected 100 encoded validation images as bytes")
    digests = [hashlib.sha256(f).digest() for f in frames]
    if len(set(digests)) != FRAMES:
        raise ValueError("Repeated timing image")
    requested, skipped = _check_rows(pairs, device)
    amp = device.type == "cuda" and SUPPLEMENT in requested
    precision = "amp" if amp else "fp32"
    target = "cuda_" + precision if device.type == "cuda" else f"cpu_fp32_t{torch.get_num_threads()}"
    seed = 20270100 + day
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    raw, summary = out/"timing_samples.csv", out/"timing_summary.json"
    pending = out/"timing_samples.partial.csv"
    if raw.exists() or summary.exists():
        raise FileExistsError("Use a separate output directory for each timing target and session")
    startup, blocks, models = [], [], {}
    environment = _environment(device)
    record = dict(day=day, setup_utc=_utc(), target=target, precision=precision,
                  session_nonce=secrets.token_hex(16), environment=environment,
                  timing_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  frames_sha256=hashlib.sha256(b"".join(digests)).hexdigest(),
                  checkpoints={n: row["checkpoint"] for n, (row, _) in requested.items()},
                  cohort="supplement" if SUPPLEMENT in requested else "primary",
                  partition=1, seed=2027, epoch=50, batch=1, input_size=[256, 256],
                  runtime="pytorch_eager", skipped=skipped, order_seed=seed,
                  n_per_mode=FRAMES*BLOCKS if requested else 0, deadline_ms=LIMIT_NS/1e6,
                  block_count=BLOCKS, trials_per_block=FRAMES, warmup_per_mode_block=WARM,
                  quantile_method="linear", clock="perf_counter_ns",
                  startup=startup, blocks=blocks, telemetry=[_telemetry(device)])
    values = {n: {m: [] for m in MODES} for n in requested}
    cuda = device.type == "cuda"
    if cuda:
        old = (torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32,
               torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        print("TIMING_START", day, target, sorted(requested), flush=True)
        inputs, policy = _preload(requested, frames, device, amp, models, startup, seed)
        record["residency"] = policy
        record["memory_scope"] = ("Process RSS is a lifetime high-water mark. CUDA allocation "
                                  "peaks include resident models and inputs. The increase above "
                                  "each pre-block baseline excludes their persistent allocation.")
        record["cuda_settings"] = dict(
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32) if cuda else None
        schedule = _schedule(requested, seed) if requested else ()
        with pending.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(COLUMNS)
            for b, (slots, order) in enumerate(schedule, 1):
                for pos, (name, modes) in enumerate(order, 1):
                    if name not in models:
                        models[name] = _load(requested[name], name, frames, device, startup, b)
                    for mpos, mode in enumerate(modes, 1):
                        times, memory = _measure(models[name], mode, frames, inputs[name], slots, device)
                        if torch.get_num_threads() != environment["threads"]:
                            raise RuntimeError("Thread setting changed during timing")
                        values[name][mode].extend(times)
                        blocks.append(dict(block=b, position=pos, model=name, mode=mode,
                                           mode_position=mpos, **memory))
                        writer.writerows((day, target, b, pos, name, mode, mpos, trial, slot, ns,
                                          int(ns <= LIMIT_NS))
                                         for trial, (slot, ns) in enumerate(zip(slots, times), 1))
                        f.flush()
                    if policy != "all_resident":
                        _clear(models, device)
                record["telemetry"].append(_telemetry(device))
                print("TIMING_BLOCK", target, b, "/", BLOCKS, flush=True)
    finally:
        _clear(models, device)
        if cuda:
            (torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32,
             torch.backends.cuda.matmul.allow_tf32) = old
    results = {n: {m: _summarise(v) for m, v in modes.items()} for n, modes in values.items()}
    record.update(results=results, started_utc=blocks[0]["started_utc"] if blocks else None,
                  finished_utc=_utc(), process_peak_rss_bytes=_rss(),
                  peak_allocated_bytes=max((b["peak_allocated_bytes"] for b in blocks
                                            if "peak_allocated_bytes" in b), default=None),
                  samples_sha256=hashlib.sha256(pending.read_bytes()).hexdigest(),
                  status="COMPLETE" if results else "UNSUPPORTED")
    encoded = json.dumps(record, allow_nan=False, indent=2, sort_keys=True)
    pending.replace(raw)
    summary.write_text(encoded + "\n", encoding="utf-8")
    print("TIMING_END", target, record["samples_sha256"], flush=True)
    return {k: record[k] for k in ("day", "target", "status", "started_utc", "finished_utc",
            "n_per_mode", "samples_sha256", "skipped", "peak_allocated_bytes", "results")}

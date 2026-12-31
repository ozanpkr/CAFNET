"""Measure batch-one deployment graphs and compare matched test summaries."""

import copy
import csv
import json
import platform
import statistics
import time

import numpy as np
import timm
import torch
from timm.utils import reparameterize_model

from .model import EDGE, HEAVY, build
from .trainer import unpack


def synchronize(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elif device == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def measure(backbone, variant, depth, device, repeats, classes, checkpoint=None):
    import thop

    model = build(backbone, variant, classes, inference=True, depth=depth).eval()
    if checkpoint:
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
    x = torch.randn(1, 3, 224, 224)
    deployed = reparameterize_model(model).eval()
    torch.testing.assert_close(
        unpack(model(x))[0], unpack(deployed(x))[0], atol=1e-4, rtol=1e-4
    )
    del model
    params = sum(p.numel() for p in deployed.parameters())
    storage = sum(v.numel() * v.element_size() for v in deployed.state_dict().values())
    macs, _ = thop.profile(copy.deepcopy(deployed), inputs=(x,), verbose=False)
    deployed, x = deployed.to(device), x.to(device)
    times = []
    with torch.inference_mode():
        for _ in range(20):
            deployed(x)
        synchronize(device)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
            base = torch.cuda.memory_allocated(device)
        for _ in range(repeats):
            start = time.perf_counter_ns()
            deployed(x)
            synchronize(device)
            times.append((time.perf_counter_ns() - start) / 1e6)
    extra = (
        (torch.cuda.max_memory_allocated(device) - base) / 2**20
        if device.startswith("cuda")
        else None
    )
    return {
        "backbone": backbone,
        "variant": variant,
        "parameters": params,
        "state_mib": storage / 2**20,
        "thop_gmac": macs / 1e9,
        "mean_ms": statistics.mean(times),
        "sd_ms": statistics.stdev(times),
        "median_ms": statistics.median(times),
        "p95_ms": float(np.percentile(times, 95)),
        "fps": 1000 / statistics.mean(times),
        "extra_cuda_mib": extra,
    }


def benchmark(args, jobs, hardware, trained=None):
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    results = []
    summaries = {}
    classes = 6
    seed = None
    if trained:
        config = json.loads((trained / "config.json").read_text(encoding="utf-8"))
        if config["validation_only"] or config["depth"] != args.depth:
            raise ValueError("Expected a completed test suite with matching --depth")
        classes = len(config["classes"])
        seed = config["seeds"][0]
        with (trained / "summary.csv").open(newline="") as f:
            summaries = {row["experiment"]: row for row in csv.DictReader(f)}
    for name, job in jobs:
        if trained and (
            name not in summaries
            or int(summaries[name]["n_seeds"]) != len(config["seeds"])
        ):
            raise ValueError(
                f"Missing completed results for {name}. Match --backbones and --variants to the training run."
            )
        checkpoint = trained / name / str(seed) / "inference.pt" if trained else None
        row = measure(
            job.backbone,
            job.variant,
            job.depth,
            args.device,
            args.repeats,
            classes,
            checkpoint,
        )
        if trained:
            for key in ("accuracy_mean", "accuracy_sd", "f1_mean", "mcc_mean"):
                row[key] = float(summaries[name][key]) if summaries[name][key] else None
        print(
            f"{name}: {row['median_ms']:.3f} ms median, {row['p95_ms']:.3f} ms p95",
            flush=True,
        )
        results.append(row)
    return {
        "hardware": hardware,
        "platform": platform.platform(),
        "device": args.device,
        "threads": args.threads,
        "torch": str(torch.__version__),
        "timm": timm.__version__,
        "precision": "fp32",
        "batch": 1,
        "input": 224,
        "warmup": 20,
        "repeats": args.repeats,
        "depth": args.depth,
        "weights_seed": seed,
        "trained": str(trained) if trained else None,
        "results": results,
    }


def comparisons(rows, tolerance):
    pairs = []
    for a in rows:
        if a["variant"] != "cafnet" or a["backbone"] not in HEAVY:
            continue
        for b in rows:
            if b["backbone"] not in EDGE:
                continue
            ratio = a["median_ms"] / b["median_ms"]
            tail = a["p95_ms"] / b["p95_ms"]
            delta = (
                100 * (a["accuracy_mean"] - b["accuracy_mean"])
                if "accuracy_mean" in a
                else None
            )
            pairs.append(
                {
                    "cafnet": a["backbone"],
                    "edge": b["backbone"],
                    "median_ratio": ratio,
                    "p95_ratio": tail,
                    "storage_ratio": a["state_mib"] / b["state_mib"],
                    "accuracy_delta_pp": delta,
                    "latency_tolerance": tolerance,
                    "meets_target": (max(ratio, tail) <= 1 + tolerance and delta > 0)
                    if delta is not None
                    else None,
                }
            )
    return pairs

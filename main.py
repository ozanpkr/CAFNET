import argparse
import csv
import json
import platform
import statistics
import time
from pathlib import Path

import torch
import torchvision
from scipy.stats import binomtest

from src.dataset import load_data
from src.model import BACKBONES, LEGACY, VARIANTS, build
from src.trainer import train


def compare(a, b):
    def read(filename):
        with open(filename, newline="") as f:
            rows = list(csv.DictReader(f))
        items = {
            (r["path"], r["sha256"], r["label"]): r["prediction"] == r["label"]
            for r in rows
        }
        if not items or len(items) != len(rows):
            raise ValueError("Expected one prediction per test image")
        return items

    left, right = read(a), read(b)
    if left.keys() != right.keys():
        raise ValueError("Test sets differ")
    wins = sum(left[k] and not right[k] for k in left)
    losses = sum(right[k] and not left[k] for k in left)
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    return {
        "n": len(left),
        "left_only": wins,
        "right_only": losses,
        "exact_mcnemar_p": p,
    }


@torch.inference_mode()
def profile(device, repeats):
    import thop

    torch.set_num_threads(1)
    torch.manual_seed(0)
    x = torch.zeros(1, 3, 224, 224)
    rows = []
    for backbone in LEGACY:
        for variant in VARIANTS if backbone in BACKBONES[:2] else ["full"]:
            training = build(backbone, variant)
            model = build(backbone, variant, inference=True).eval()
            macs, _ = thop.profile(model, inputs=(x,), verbose=False)
            model, sample = model.to(device), x.to(device)

            def run(model=model, sample=sample):
                model(sample)
                if device.startswith("cuda"):
                    torch.cuda.synchronize(device)
                elif device == "mps":
                    torch.mps.synchronize()

            for _ in range(20):
                run()
            times = []
            for _ in range(repeats):
                start = time.perf_counter_ns()
                run()
                times.append((time.perf_counter_ns() - start) / 1e6)
            rows.append(
                {
                    "backbone": backbone,
                    "variant": variant,
                    "training_params": sum(p.numel() for p in training.parameters()),
                    "inference_params": sum(p.numel() for p in model.parameters()),
                    "macs": int(macs),
                    "median_ms": statistics.median(times),
                    "mean_ms": statistics.mean(times),
                    "sd_ms": statistics.stdev(times),
                    "fps": 1000 / statistics.mean(times),
                }
            )
    return {
        "platform": platform.platform(),
        "device": device,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "thop": thop.__version__,
        "threads": 1,
        "warmup": 20,
        "repeats": repeats,
        "results": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=BACKBONES, default="resnet18")
    parser.add_argument("--variant", choices=VARIANTS, default="cafnet")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--root", type=Path, default=Path("dataset"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--common-resolution", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--compare", nargs=2)
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(compare(*args.compare), indent=2))
        return
    if args.profile:
        if args.repeats < 2:
            parser.error("Use at least two timing repetitions")
        print(json.dumps(profile(args.device, args.repeats), indent=2))
        return
    if not (0 < args.temperature < float("inf") and 0 < args.alpha < float("inf")):
        parser.error("Contrastive weights and temperatures must be finite and positive")
    if len(set(args.seeds)) != len(args.seeds) or args.epochs < 1:
        parser.error("Use distinct seeds and positive epochs")
    data = load_data(args.root, args.manifest, args.common_resolution)
    base = (
        args.out / f"{args.backbone}-{args.variant}-a{args.alpha}-t{args.temperature}"
    )
    if args.common_resolution:
        base = base.with_name(base.name + "-common")
    if args.validation_only:
        base = base.with_name(base.name + "-validation")
    base.mkdir(parents=True, exist_ok=False)
    (base / "config.json").write_text(
        json.dumps(
            dict(
                vars(args), torch=torch.__version__, torchvision=torchvision.__version__
            ),
            default=str,
            indent=2,
        )
    )
    (base / "splits.json").write_text(
        json.dumps({s: d.rows for s, d in data.items()}, indent=2)
    )
    results = [train(args, data, seed, base / str(seed)) for seed in args.seeds]
    summary = {}
    for metric in results[0]:
        values = [r[metric] for r in results]
        summary[metric] = {
            "mean": statistics.mean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else None,
        }
    (base / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()

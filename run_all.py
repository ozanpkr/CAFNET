"""Single entry point for the CAFNET experiments. See python run_all.py --help."""

import argparse
import csv
import hashlib
import itertools
import json
import platform
import statistics
import tempfile
from pathlib import Path

import timm
import torch
import torchvision

from main import compare
from prepare_diat import prepare
from src.benchmark import benchmark, comparisons
from src.dataset import load_data
from src.model import BACKBONES, COMPACT, EDGE, HEAVY, VARIANTS
from src.trainer import train

PROJECT = Path(__file__).resolve().parent
SEEDS = [11, 22, 33, 44, 55]
ALPHAS = (0.1, 0.5, 1.0)
TEMPERATURES = (0.05, 0.07, 0.2)


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["suite", "sweep", "quick", "bench"],
        default="suite",
        help="bench: batch-one timing, suite: model comparisons, sweep: validation grid, quick: one validation epoch",
    )
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--device", default="cuda", help="cuda, cuda:1, cpu or mps")
    parser.add_argument("--source", type=Path, default=PROJECT / "DIAT-uSAT_dataset")
    parser.add_argument("--root", type=Path, default=PROJECT / "dataset/diat")
    parser.add_argument(
        "--manifest", type=Path, help="CSV with paths relative to --root"
    )
    parser.add_argument("--out", type=Path, default=PROJECT / "runs")
    parser.add_argument("--common-resolution", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument(
        "--no-cache", action="store_true", help="Read JPEG files on every epoch"
    )
    parser.add_argument("--no-profile", action="store_true")
    parser.add_argument("--depth", type=int, choices=[2, 3], default=2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument(
        "--results", type=Path, help="Trained suite-test directory for bench mode"
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.10,
        help="Maximum relative slowdown for median and p95",
    )
    args = parser.parse_args(argv)
    if args.threads < 1 or args.repeats < 2 or not 0 <= args.tolerance < float("inf"):
        parser.error(
            "Use positive threads, at least two repeats and a nonnegative tolerance"
        )
    if args.results and args.mode != "bench":
        parser.error("--results requires --mode bench")
    quick = args.mode == "quick"
    if args.mode == "sweep" and (
        args.variants or args.alpha != 0.5 or args.temperature != 0.07
    ):
        parser.error("Sweep uses CAFNET with ALPHAS and TEMPERATURES from run_all.py")
    args.backbones = args.backbones or (
        ["fastvit_sa24"] if quick else HEAVY if args.mode == "sweep" else HEAVY + EDGE
    )
    args.variants = args.variants or (
        ["cafnet"] if args.mode in ("quick", "sweep") else ["full", "cafnet"]
    )
    args.seeds = args.seeds or ([11] if quick else SEEDS)
    if args.epochs is None:
        args.epochs = 1 if quick else 30
    args.validation_only |= args.mode != "suite"
    args.resume = True
    if any(len(v) != len(set(v)) for v in (args.seeds, args.backbones, args.variants)):
        parser.error("Select each seed, backbone and variant once")
    if args.epochs < 1 or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error("Use positive epochs and uint32 seeds")
    if not all(0 < x < float("inf") for x in (args.alpha, args.temperature)):
        parser.error("Weight and temperature must be positive and finite")
    return args


def experiments(args):
    grid = (
        list(itertools.product(ALPHAS, TEMPERATURES))
        if args.mode == "sweep"
        else [(args.alpha, args.temperature)]
    )
    for backbone, variant in itertools.product(args.backbones, args.variants):
        if backbone not in COMPACT and variant != "full":
            continue
        for alpha, temperature in grid:
            job = argparse.Namespace(**vars(args))
            job.backbone, job.variant = backbone, variant
            job.alpha, job.temperature = alpha, temperature
            name = f"{backbone}-{variant}-a{alpha}-t{temperature}"
            yield name, job


def dataset(args):
    manifest = args.manifest or args.root / "split.csv"
    if not args.manifest and not args.root.exists():
        if len(list(args.source.glob("*.zip"))) != 10:
            raise SystemExit(f"Expected 10 DIAT ZIP files in {args.source}")
        args.root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.root.parent) as tmp:
            prepared = Path(tmp) / "prepared"
            prepare(args.source, prepared)
            prepared.rename(args.root)
    if not manifest.is_file():
        raise SystemExit(
            f"Missing {manifest}. Specify --manifest and --root or use a new --root."
        )
    return load_data(args.root, manifest, args.common_resolution)


def report(folder, scores, paths):
    summary, pairs = [], []
    for name, records in scores.items():
        row = {"experiment": name, "n_seeds": len(records)}
        for metric in records[0]:
            values = [r[metric] for r in records]
            row[metric + "_mean"] = statistics.mean(values)
            row[metric + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(row)
    for (backbone, variant, seed), left in paths.items():
        if variant != "cafnet":
            continue
        controls = [(backbone, v) for v in ("full", "cut", "se", "con", "eca-con")]
        controls.extend((edge, "full") for edge in EDGE)
        for reference, control in controls:
            right = paths.get((reference, control, seed))
            if right:
                pairs.append(
                    {
                        "backbone": backbone,
                        "seed": seed,
                        "left": "cafnet",
                        "right": f"{reference}-{control}",
                        **compare(left, right),
                    }
                )
    write_csv(folder / "summary.csv", summary)
    write_csv(folder / "mcnemar.csv", pairs)


def run_bench(args, jobs, hardware, folder, trained):
    folder.mkdir(parents=True, exist_ok=True)
    measurements = benchmark(args, jobs, hardware, trained)
    write_json(folder / "profile.json", measurements)
    write_csv(folder / "profile.csv", measurements["results"])
    write_csv(
        folder / "edge_comparison.csv",
        comparisons(measurements["results"], args.tolerance),
    )
    print("Benchmark:", folder)


def main(argv=None):
    args = parse_args(argv)
    jobs = list(experiments(args))
    if not jobs:
        raise SystemExit(
            "No compatible models. Edge reference classifiers require --variants full"
        )
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(
                "CUDA unavailable. Check PyTorch and NVIDIA driver. For a CPU check use --mode quick --device cpu."
            )
        torch.cuda.set_device(device.index if device.index is not None else 0)
        hardware = torch.cuda.get_device_name()
    else:
        hardware = platform.platform()
    if args.mode == "bench":
        import datetime

        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run_bench(
            args,
            jobs,
            hardware,
            args.out / f"bench-d{args.depth}-{stamp}",
            args.results,
        )
        return
    count = len(jobs) * len(args.seeds)
    print(f"{hardware} | {count} runs x {args.epochs} epochs | {args.mode}", flush=True)
    data = dataset(args)
    split = {k: d.rows for k, d in data.items()}
    print({k: len(v) for k, v in split.items()}, flush=True)
    folder = args.out / (
        args.mode
        + ("-validation" if args.validation_only else "-test")
        + ("-common" if args.common_resolution else "")
        + f"-d{args.depth}"
    )
    folder.mkdir(parents=True, exist_ok=True)
    config = {
        "jobs": [name for name, _ in jobs],
        "epochs": args.epochs,
        "depth": args.depth,
        "timm": timm.__version__,
        "seeds": args.seeds,
        "device": args.device,
        "hardware": hardware,
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "cuda": torch.version.cuda,
        "classes": data["train"].classes,
        "validation_only": args.validation_only,
        "common_resolution": args.common_resolution,
        "split_sha256": hashlib.sha256(
            json.dumps(split, sort_keys=True).encode()
        ).hexdigest(),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                PROJECT / "src/model.py",
                PROJECT / "src/trainer.py",
                PROJECT / "src/dataset.py",
            )
        },
    }
    plan = folder / "config.json"
    if plan.exists() and json.loads(plan.read_text(encoding="utf-8")) != config:
        raise SystemExit(
            f"Plan, code, hardware or data changed. Choose a different --out folder to preserve {folder}"
        )
    write_json(plan, config)
    write_json(folder / "splits.json", split)
    scores, paths = {}, {}
    cached = False
    for i, (name, job) in enumerate(jobs):
        for j, seed in enumerate(args.seeds):
            directory = folder / name / str(seed)
            done = directory / "done.json"
            print(
                f"[{i * len(args.seeds) + j + 1}/{count}] {name} seed={seed}",
                flush=True,
            )
            if done.exists():
                result = json.loads(done.read_text())
                print("Already completed")
            else:
                if not cached and not args.no_cache:
                    for key, part in data.items():
                        if key != "test" or not args.validation_only:
                            print(f"Caching {key} images in RAM", flush=True)
                            part.cache_images()
                    cached = True
                result = train(job, data, seed, directory)
                write_json(done, result)
            (directory / "last.pt").unlink(missing_ok=True)
            scores.setdefault(name, []).append(result)
            if not args.validation_only:
                paths[(job.backbone, job.variant, seed)] = directory / "predictions.csv"
            report(folder, scores, paths)
    if (
        not args.no_profile
        and args.mode == "suite"
        and not args.validation_only
        and not (folder / "profile.csv").exists()
    ):
        print("Profiling inference graphs", flush=True)
        run_bench(args, jobs, hardware, folder, folder)
    print("Results:", folder, flush=True)


if __name__ == "__main__":
    main()

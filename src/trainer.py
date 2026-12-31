import csv
import json
import math
import time

import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
)
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .model import build


def multi_view_supcon(f2, f3, labels, temperature=0.07):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    features = torch.cat((f2, f3))
    labels = labels.repeat(2)
    diagonal = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    positives = (labels[:, None] == labels) & ~diagonal
    scores = features @ features.T / temperature
    logp = F.log_softmax(scores.masked_fill(diagonal, -torch.inf), dim=1)
    return -(logp.masked_fill(~positives, 0).sum(1) / positives.sum(1)).mean()


def unpack(output):
    return output if isinstance(output, tuple) else (output, None, None)


def epoch(model, loader, device, alpha, temperature, optimizer=None, scheduler=None):
    training = optimizer is not None
    model.train(training)
    total = np.zeros(3)
    predictions, truth = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, early, late = unpack(model(x))
            ce = F.cross_entropy(logits, y)
            con = (
                multi_view_supcon(early, late, y, temperature)
                if early is not None
                else ce.new_zeros(())
            )
            loss = ce + alpha * con
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
            total += np.array([ce.item(), con.item(), loss.item()]) * len(y)
            predictions.extend(logits.argmax(1).tolist())
            truth.extend(y.tolist())
    metrics = dict(zip(("ce", "supcon", "objective"), (total / len(truth)).tolist()))
    report = classification_report(
        truth,
        predictions,
        target_names=loader.dataset.classes,
        output_dict=True,
        zero_division=0,
    )
    metrics.update(
        accuracy=report["accuracy"],
        precision=report["macro avg"]["precision"],
        recall=report["macro avg"]["recall"],
        f1=report["macro avg"]["f1-score"],
        mcc=float(matthews_corrcoef(truth, predictions)),
        kappa=float(cohen_kappa_score(truth, predictions)),
    )
    return metrics, predictions, report, confusion_matrix(truth, predictions).tolist()


def save_atomic(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args, data, seed, directory):
    torch.manual_seed(seed)
    np.random.seed(seed)
    resume = getattr(args, "resume", False)
    directory.mkdir(parents=True, exist_ok=resume)
    cuda = args.device.startswith("cuda")
    loaders = {
        s: DataLoader(
            d,
            batch_size=16 if s == "train" else 8,
            shuffle=s == "train",
            pin_memory=cuda,
            generator=torch.Generator().manual_seed(seed),
        )
        for s, d in data.items()
    }
    classes = data["train"].classes
    depth = getattr(args, "depth", 2)
    model = build(args.backbone, args.variant, len(classes), depth=depth).to(
        args.device
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.001,
        epochs=args.epochs,
        steps_per_epoch=len(loaders["train"]),
        pct_start=0.3,
        anneal_strategy="cos",
        div_factor=25,
        final_div_factor=1e5,
    )
    best, history = float("inf"), []
    checkpoint = directory / "best.pt"
    last = directory / "last.pt"
    if resume and last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best = state["history"], state["best"]
        loaders["train"].generator.set_state(state["shuffle"])
        torch.set_rng_state(state["rng"])
        if cuda:
            torch.cuda.set_rng_state(state["cuda_rng"], args.device)
        del state
        print(f"Resuming after epoch {len(history)}", flush=True)
    for number in range(len(history) + 1, args.epochs + 1):
        start = time.perf_counter()
        train_metrics = epoch(
            model,
            loaders["train"],
            args.device,
            args.alpha,
            args.temperature,
            optimizer,
            scheduler,
        )[0]
        seconds = time.perf_counter() - start
        val, _, report, matrix = epoch(
            model, loaders["val"], args.device, args.alpha, args.temperature
        )
        if not math.isfinite(val["ce"]) or not math.isfinite(
            train_metrics["objective"]
        ):
            raise FloatingPointError(
                "Nonfinite loss. Check training data and settings."
            )
        history.append(
            {
                "epoch": number,
                "train": train_metrics,
                "val": val,
                "train_seconds": seconds,
            }
        )
        (directory / "history.json").write_text(json.dumps(history, indent=2))
        print(
            f"Seed {seed} | epoch {number}/{args.epochs} | {seconds:.1f}s | "
            f"val CE {val['ce']:.5f} | accuracy {val['accuracy']:.2%}",
            flush=True,
        )
        if val["ce"] < best:
            best = val["ce"]
            (directory / "validation.json").write_text(
                json.dumps(
                    {
                        "epoch": number,
                        "classes": classes,
                        "metrics": val,
                        "report": report,
                        "confusion": matrix,
                    },
                    indent=2,
                )
            )
            save_atomic(
                {"epoch": number, "model": model.state_dict(), "classes": classes},
                checkpoint,
            )
        if resume:
            save_atomic(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best": best,
                    "history": history,
                    "shuffle": loaders["train"].generator.get_state(),
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(args.device) if cuda else None,
                },
                last,
            )
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if args.validation_only:
        return history[saved["epoch"] - 1]["val"]
    inference = build(
        args.backbone, args.variant, len(classes), inference=True, depth=depth
    )
    inference.load_state_dict(
        {
            k: v
            for k, v in saved["model"].items()
            if not k.startswith(("proj2.", "proj3."))
        }
    )
    save_atomic(inference.state_dict(), directory / "inference.pt")
    test, preds, report, matrix = epoch(
        inference.to(args.device), loaders["test"], args.device, 0, args.temperature
    )
    test.pop("supcon")
    test.pop("objective")
    rows = data["test"].rows
    with (directory / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0], "prediction"])
        writer.writeheader()
        for row, pred in zip(rows, preds):
            writer.writerow(dict(row, prediction=classes[pred]))
    result = {
        "seed": seed,
        "best_epoch": saved["epoch"],
        "test": test,
        "classes": classes,
        "report": report,
        "confusion": matrix,
    }
    (directory / "metrics.json").write_text(json.dumps(result, indent=2))
    return test

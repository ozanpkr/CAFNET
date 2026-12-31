import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from run_all import experiments, main, parse_args
from src import trainer


class RunnerTest(unittest.TestCase):
    def test_plans(self):
        full = parse_args([])
        self.assertEqual(len(list(experiments(full))) * len(full.seeds), 80)
        sweep = parse_args(["--mode", "sweep"])
        self.assertTrue(sweep.validation_only)
        self.assertEqual(len(list(experiments(sweep))), 45)
        self.assertTrue(parse_args(["--mode", "quick"]).validation_only)

    def test_resume(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "split.csv"
            with manifest.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["path", "label", "split", "group"])
                for i, split in enumerate(["train", "val", "test"]):
                    for j in range(18 if i == 0 else 6):
                        name = f"{split}{j}.png"
                        Image.new("RGB", (20, 20), (i * 50, j * 10, 30)).save(
                            root / name
                        )
                        writer.writerow([name, j % 6, split, split])
            args = [
                "--root",
                tmp,
                "--out",
                tmp,
                "--device",
                "cpu",
                "--no-profile",
                "--backbones",
                "mobilenet",
                "--variants",
                "se",
                "cafnet",
                "--seeds",
                "11",
                "--epochs",
                "2",
            ]
            original = trainer.epoch
            calls = 0

            def interrupt(*a, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise InterruptedError()
                return original(*a, **kwargs)

            with (
                patch.object(trainer, "epoch", interrupt),
                self.assertRaises(InterruptedError),
            ):
                main(args)
            folder = root / "suite-test-d2"
            self.assertEqual(len(list(folder.rglob("last.pt"))), 1)
            main(args)
            self.assertTrue((folder / "mcnemar.csv").is_file())
            self.assertFalse(list(folder.rglob("last.pt")))
            with patch("run_all.train", side_effect=AssertionError("retrained")):
                main(args)
            main([*args, "--out", str(root / "reference"), "--no-cache"])
            reference = root / "reference/suite-test-d2"
            self.assertEqual(
                (folder / "summary.csv").read_bytes(),
                (reference / "summary.csv").read_bytes(),
            )
            for file in folder.rglob("history.json"):
                ref = reference / file.relative_to(folder)
                for x, y in zip(
                    json.loads(file.read_text()), json.loads(ref.read_text())
                ):
                    self.assertEqual(x["train"], y["train"])
                    self.assertEqual(x["val"], y["val"])
            with self.assertRaises(SystemExit):
                main([*args, "--epochs", "3"])

    def test_modern_backprop_and_export(self):
        from src.model import HEAVY, build

        torch.set_num_threads(2)
        x = torch.randn(2, 3, 224, 224)
        for name in HEAVY:
            for depth in [2, 3]:
                with self.subTest(name=name, depth=depth):
                    model = build(name, "cafnet", depth=depth)
                    logits, early, late = model(x)
                    labels = torch.tensor([0, 1])
                    loss = torch.nn.functional.cross_entropy(
                        logits, labels
                    ) + 0.5 * trainer.multi_view_supcon(early, late, labels)
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    for layer in (model.att2, model.att3, model.proj2, model.proj3):
                        self.assertTrue(
                            all(p.grad is not None for p in layer.parameters())
                        )
                    export = build(name, "cafnet", inference=True, depth=depth)
                    export.load_state_dict(
                        {
                            k: v
                            for k, v in model.state_dict().items()
                            if not k.startswith("proj")
                        }
                    )
                    with torch.no_grad():
                        torch.testing.assert_close(
                            export.eval()(x)[0], model.eval()(x)[0]
                        )

    def test_criteria(self):
        from src.benchmark import comparisons

        a = {
            "backbone": "fastvit_sa24",
            "variant": "cafnet",
            "state_mib": 5,
            "median_ms": 9,
            "p95_ms": 11,
        }
        b = {
            **a,
            "backbone": "repvit_m0_9",
            "variant": "full",
            "median_ms": 10,
            "p95_ms": 10,
        }
        self.assertIsNone(comparisons([a, b], 0.1)[0]["meets_target"])
        a["accuracy_mean"] = 0.99
        b["accuracy_mean"] = 0.98
        self.assertTrue(comparisons([a, b], 0.1)[0]["meets_target"])
        self.assertFalse(comparisons([a, b], 0)[0]["meets_target"])

    def test_trained_benchmark(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / "split.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["path", "label", "split", "group"])
                for i, split in enumerate(["train", "val", "test"]):
                    for j in range(6):
                        name = f"{split}{j}.png"
                        Image.new("RGB", (20, 20), (i * 50, j * 10, 30)).save(
                            root / name
                        )
                        writer.writerow([name, j, split, split])
            args = [
                "--device",
                "cpu",
                "--root",
                tmp,
                "--out",
                tmp,
                "--backbones",
                "cpubone_b2_bfrobust",
                "cpubone_nano",
                "--seeds",
                "11",
                "--epochs",
                "1",
                "--repeats",
                "2",
            ]
            main(args)
            folder = root / "suite-test-d2"
            with (folder / "edge_comparison.csv").open() as f:
                pairs = list(csv.DictReader(f))
            self.assertEqual(len(pairs), 1)
            self.assertIn(pairs[0]["meets_target"], ["True", "False"])
            self.assertEqual(
                json.loads((folder / "profile.json").read_text())["weights_seed"], 11
            )

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch
from PIL import Image

from main import compare
from src.dataset import SPLITS, load_data
from src.model import BACKBONES, VARIANTS, build
from src.trainer import multi_view_supcon, train, unpack


class ExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_supcon(self):
        x = torch.ones(2, 1, requires_grad=True)
        loss = multi_view_supcon(x, x, torch.tensor([0, 1]), 0.001)
        self.assertAlmostEqual(loss.item(), torch.tensor(3.0).log().item(), places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(multi_view_supcon(x[:1], x[:1], torch.tensor([0])).item(), 0)

    @torch.no_grad()
    def test_export_logits(self):
        x = torch.randn(1, 3, 224, 224)
        for backbone in BACKBONES:
            for variant in VARIANTS if backbone in BACKBONES[:2] else ["full"]:
                model = build(backbone, variant).eval()
                export = build(backbone, variant, inference=True).eval()
                export.load_state_dict(
                    {
                        k: v
                        for k, v in model.state_dict().items()
                        if not k.startswith("proj")
                    }
                )
                logits, a, b = unpack(model(x))
                self.assertEqual(tuple(logits.shape), (1, 6))
                if variant in ("con", "cafnet", "eca-con"):
                    self.assertEqual(a.shape, (1, 64))
                    self.assertEqual(b.shape, (1, 64))
                torch.testing.assert_close(logits, unpack(export(x))[0])

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = ["path,label,group,split"]
            for i, split in enumerate(SPLITS):
                for j in range(6):
                    path = root / split / str(j) / "x.png"
                    path.parent.mkdir(parents=True)
                    Image.new("RGB", (32, 32), (i * 30, j * 30, 10)).save(path)
                    rows.append(f"{path.relative_to(root)},{j},group{i},{split}")
            manifest = root / "data.csv"
            manifest.write_text("\n".join(rows))
            data = load_data(root, manifest)
            args = Namespace(
                backbone="mobilenet",
                variant="cafnet",
                device="cpu",
                alpha=0.5,
                temperature=0.07,
                epochs=2,
                validation_only=False,
            )
            run = root / "run"
            result = train(args, data, 1, run)
            self.assertIn("ce", result)
            history = json.loads((run / "history.json").read_text())
            best = min(history, key=lambda r: r["val"]["ce"])
            self.assertEqual(
                best["epoch"],
                json.loads((run / "metrics.json").read_text())["best_epoch"],
            )
            args.validation_only = True
            tuning = train(args, data, 1, root / "tune")
            self.assertEqual(best["val"], tuning)
            self.assertFalse((root / "tune/predictions.csv").exists())
            file = run / "predictions.csv"
            self.assertEqual(compare(file, file)["exact_mcnemar_p"], 1)
            manifest.write_text("\n".join(rows).replace("group2", "group1"))
            with self.assertRaisesRegex(ValueError, "Acquisition"):
                load_data(root, manifest)
            path.write_bytes((root / "train/0/x.png").read_bytes())
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_data(root)

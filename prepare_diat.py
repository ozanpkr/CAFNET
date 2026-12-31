"""Prepare the ten DIAT-μSAT ZIP parts without trusting archive paths."""

import argparse
import csv
import hashlib
import io
import json
import random
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

LABELS = {
    "2_blade_rotor": "two_blades",
    "3_short_blade_rotor": "three_short",
    "3_long_blades_rotor": "three_long",
    "Bird": "bionic_bird",
    "Bird+2_Blade_rotor": "combined",
    "drone": "quadcopter",
}


def prepare(source, target):
    target.mkdir(parents=True, exist_ok=False)
    seen, rows, duplicates = {}, [], []
    sizes, counts = Counter(), Counter()
    for archive in sorted(source.glob("*.zip")):
        with ZipFile(archive) as z:
            for name in sorted(z.namelist()):
                if name.endswith("/"):
                    continue
                folder, filename = name.split("/")
                label = LABELS[re.sub(r"_[12]$", "", folder)]
                index = int(re.fullmatch(r"figure(\d+)\.jpg", filename)[1])
                raw = z.read(name)
                digest = hashlib.sha256(raw).hexdigest()
                counts[label] += 1
                with Image.open(io.BytesIO(raw)) as im:
                    sizes[(label, *im.size)] += 1
                    im.verify()
                if digest in seen:
                    if seen[digest]["label"] != label:
                        raise ValueError("Conflicting labels for duplicate")
                    duplicates.append([seen[digest]["original"], name])
                    continue
                path = Path(label) / f"{index:04d}.jpg"
                (target / label).mkdir(exist_ok=True)
                with (target / path).open("xb") as f:
                    f.write(raw)
                row = {
                    "path": str(path),
                    "label": label,
                    "original": name,
                    "group": f"{label}-{(index - 1) // 40:02d}",
                }
                rows.append(row)
                seen[digest] = row
    if sum(counts.values()) != 4849 or set(counts) != set(LABELS.values()):
        raise ValueError(f"Incomplete or unexpected DIAT archive: {counts}")
    rng = random.Random(1337)
    report = {}
    for label in sorted(counts):
        subset = [r for r in rows if r["label"] == label]
        groups = sorted({r["group"] for r in subset})
        rng.shuffle(groups)
        for r in subset:
            i = groups.index(r["group"])
            r["split"] = "val" if i < 2 else "test" if i < 4 else "train"
        report[label] = dict(Counter(r["split"] for r in subset))
    with (target / "split.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    audit = {
        "original": dict(counts),
        "sizes": [[*k, v] for k, v in sizes.items()],
        "duplicates": duplicates,
        "unique": len(rows),
        "blocks": report,
    }
    (target / "audit.json").write_text(json.dumps(audit, indent=2))
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("DIAT-uSAT_dataset"))
    parser.add_argument("--target", type=Path, default=Path("dataset/diat"))
    args = parser.parse_args()
    prepare(args.source, args.target)

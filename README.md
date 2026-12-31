# CAFNET — Contrastive Attention Fusion for Micro-Doppler Signature Classification

[Revised manuscript](paper/CAFNET.pdf) · [Editable Typst source](paper/CAFNET.typ) · [M4 CPU profile](paper/profile.json) · [Review change log](paper/REVISION.md)

Ozan Peker, Fırat Hardalaç and Özkan Altay

## Large backbones versus edge classifiers

[Python deneyleri ve GPU kurulum kılavuzu](DENEYLER.md) · [Single entry point](run_all.py)

Run `python run_all.py` on the CUDA training machine after installing the requirements and copying the ten DIAT ZIP files. Run `python run_all.py --mode bench --device cpu` independently on a target device. The current experiment compares five full backbones, five corresponding CAFNET variants and six lightweight reference models from [timm](https://github.com/huggingface/pytorch-image-models). The model list and cut points are defined in [src/model.py](src/model.py). Training and timing do not require pretrained weights.

The runner produces per-seed predictions, paired tests and latency/accuracy comparisons. Relative speed is specific to each runtime. The larger-backbone experiments are separate from the historical results in the manuscript.

## Historical architectures

CAFNET truncates ResNet18 after layer 3 or MobileNetV3-Small after feature index 8. Two added squeeze-and-excitation gates feed a pooled linear classifier. During training, independently projected 64-dimensional embeddings from two depths share a supervised contrastive loss. The inference export omits both projections.

The paper separates historical DIAT-μSAT estimates from new architectural measurements. The new archive audit and short validation pilot do not establish revised test accuracy.

## Environment

Tested with Python 3.12 on macOS arm64. Use a clean environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py --profile --device cpu > local-profile.json
```

The tests use generated images. Profiling needs no dataset. It measures a six-class inference graph with untrained FP32 weights, one CPU thread, batch one, 224 × 224 RGB, 20 warm-ups and 100 timed calls. CUDA and MPS timing synchronize after each call. THOP estimates MACs. Calculate FP32 parameter storage in MiB as inference parameters × 4 / 2²⁰. This excludes buffers and runtime allocations.

## Prepare the downloaded DIAT-μSAT archives

Keep all ten ZIP files in `DIAT-uSAT_dataset/`. The following command creates `dataset/diat/` once. Skip it if that directory is already prepared.

```sh
python prepare_diat.py
```

The script maps split archive parts to six classes, removes exact duplicates, and writes `audit.json` and `split.csv`. See [the archive audit](paper/archive.json). The 40-index filename blocks are a sensitivity analysis because the JPEG folders do not supply recording IDs. Do not interpret them as verified sessions. The original ZIP files stay intact. Run a validation-only pilot with the following command.

```sh
python main.py --device mps --root dataset/diat --manifest dataset/diat/split.csv --backbone mobilenet --variant cafnet --epochs 1 --seeds 11 --validation-only --out runs/pilot
```

## Prepare a fixed split with recording metadata

Obtain [DIAT-μSAT](https://doi.org/10.1109/LGRS.2021.3102039) under its access terms. The raw and prepared data directories are ignored by Git. Prefer a CSV with these columns, using actual acquisition identifiers. Example rows illustrate the schema only.

```csv
path,label,group,split
rotor/001.png,rotor,flight01,train
rotor/002.png,rotor,flight02,val
rotor/003.png,rotor,flight03,test
```

Paths are relative to `--root`. Keep each recording or session in one split, targeting 80/10/10 within each class. Include every class in every split. The loader rejects overlapping groups, repeated paths and byte-identical images across splits. It cannot identify near-duplicates or infer missing recording IDs. Without a manifest it reads existing `dataset/{train,val,test}/CLASS/image.png` folders. Automatic splitting of raw files has been removed to avoid silent image-level leakage.

## Reproduce the earlier experiment design with main.py

```sh
python main.py --root raw-data --manifest split.csv --backbone resnet18 --variant cafnet --validation-only --alpha 0.5 --temperature 0.07
```

Use `--common-resolution` to resample all inputs to 700 × 525 before the final resize as an input-resolution control. Use validation only for tuning. The suggested grid crosses weights 0.1, 0.5 and 1.0 with temperatures 0.05, 0.07 and 0.2. Freeze choices before evaluating test predictions. The reference protocol below uses 0.5 and 0.07. Each invocation runs seeds 11, 22, 33, 44 and 55 for 30 epochs. Use `--device mps` for Apple GPU or `--device cuda` for CUDA. The default selects CUDA when available and CPU otherwise.

```sh
for backbone in resnet18 mobilenet; do
  for variant in full cut se con cafnet eca eca-con; do
    python main.py --root raw-data --manifest split.csv --backbone "$backbone" --variant "$variant"
  done
done
for backbone in shuffle efficient; do
  python main.py --root raw-data --manifest split.csv --backbone "$backbone" --variant full
done
```

| Variant | Backbone | Added attention | Training loss |
|---|---|---|---|
| full | Full | None | CE |
| cut | Truncated | None | CE |
| se | Truncated | SE | CE |
| con | Truncated | None | CE + α SupCon |
| cafnet | Truncated | SE | CE + α SupCon |
| eca | Truncated | ECA | CE |
| eca-con | Truncated | ECA | CE + α SupCon |

Native MobileNetV3 SE blocks remain in retained layers. The other full controls are ShuffleNetV2 ×1.0 and EfficientNet-B0.

## Outputs and statistical analysis

The command writes configuration, hashed split records and mean/sample SD to `runs/BACKBONE-VARIANT-aWEIGHT-tTEMPERATURE/`. Use another `--out` directory to repeat a run. Existing results are protected against overwrite. Validation-only directories end in `-validation`.

Each seed saves history, validation diagnostics and the minimum-validation-CE checkpoint. Full runs also save inference weights, class order, confusion matrix (true rows, predicted columns), per-class scores and file-level predictions. Load `inference.pt` into `src.model.build(backbone, variant, classes, inference=True)` and call `eval()`. The first output of CAFNET is the logits tensor.

```sh
python main.py --compare runs/resnet18-se-a0.5-t0.07/11/predictions.csv runs/resnet18-cafnet-a0.5-t0.07/11/predictions.csv
```

The exact two-sided McNemar test matches path, content hash and label. Prespecify a comparison and account for multiple tests. Use a group-aware analysis when observations are correlated. Do not pool repeated predictions across seeds. Seed dispersion describes variability on a fixed partition.

To regenerate the manuscript, use Typst 0.15.2 with `typst compile paper/CAFNET.typ paper/CAFNET.pdf`. The tables record the archived measurements in this revision. Reprofiling on a different system will produce different times.

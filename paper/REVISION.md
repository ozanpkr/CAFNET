# Revision record

The editable manuscript is [CAFNET.typ](CAFNET.typ). The original PDF is unchanged. The historical estimates come from the supplied manuscript and the interpretation of the historical implementation uses repository revision `a5958ff`.

| Review topic | Changes and status |
|---|---|
| Scope and related work | Sections 1–2 distinguish classification of supplied spectrograms from operational detection. The comparison includes Park and Park and cites Kumawat et al. for DIAT-RadSATNet. Cross-dataset rankings and unsupported embedded claims were removed. |
| Architecture | Section 3 and Figure 1 identify the retained stages, extra gates, native MobileNetV3 SE, pooling, linear heads and projection branches. Table 4 separates training and inference parameter counts. |
| Loss formulation | The original sigmoid bounded the learned weight but allowed it to shrink. The revised protocol uses a fixed configurable coefficient. Equations define positive sets, temperature, normalization and the two gradient paths. |
| Data integrity | Section 4 and [archive.json](archive.json) document the downloaded files, exact duplicates, image sizes and class counts. Filename blocks are a proxy. The original split remains unknown. Contradictory angle increments were removed pending acquisition records. |
| Training and evaluation | The CLI logs individual runs, split membership, sample-weighted CE and separate contrastive terms. It selects by validation CE, saves the checkpoint immediately and exports a projection-free model. The validation-only path avoids test scoring. |
| Historical numbers | Original Table 6 supplies the 98.97% MobileNetV3 accuracy. Its 0.9876 kappa is a separate metric. Windows FPS changes are +37.8% for MobileNetV3 and +34.5% for ResNet18. Repeated plots and incomparable validation losses were removed. |
| Efficiency | [profile.json](profile.json) records new CPU measurements and train/inference counts for 16 configurations. Table 6 retains historical timings separately. No power or embedded-device measurements were made. |
| Diagnostics | [pilot.json](pilot.json) records the one-epoch validation failure and confusion matrix. No prediction or significance values were inferred from rounded historical metrics. |

## Remaining evidence for a submission

1. Obtain session assignments or document their unavailability. Check adjacent segments and near-duplicates. Run sensitivity analyses with the lower common resolution and alternative block boundaries.
2. Complete the prespecified 30-epoch comparisons across seeds. Freeze hyperparameters using validation only. Report dispersion, paired effects, combined-scene errors, and per-class confusion matrices. For correlated recordings use recording-level resampling. Keep the test set separate from tuning.
3. Use source-linked condition metadata for SNR analysis. The ZIP paths alone do not identify range or weather. External generalization and live-bird discrimination require additional data.
4. Document the chosen target runtime, energy, peak memory and end-to-end latency before making embedded deployment claims.

The rewritten CLI replaces the previous Python Trainer and CustomDataset interfaces. Existing attention checkpoint keys are retained for the same class count. Historical baseline and attention results should not be attributed to the revised fixed-weight protocol.

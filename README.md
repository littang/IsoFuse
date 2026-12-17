# IsoFuse

Code for **IsoFuse: order-preserving isotonic recalibration of cell-cell communication scores in spatial transcriptomics**.

Preprint: https://doi.org/10.64898/2026.12.13.773661

[中文说明](README_zh.md) · [Validation scope](docs/REPRODUCIBILITY.md) · [Input formats](docs/INPUTS.md) · [Dependencies and licenses](THIRD_PARTY_NOTICES.md)

## Scope

This code-only release provides portable frozen inference for the three modules:

- **IsoFuse-Comp** combines aligned HVGStable, AdRoit and MuSiC proportions with learned cell-type-specific weights.
- **IsoFuse-Comm** constructs local LR expression features, integrates significance/strength ranks from SpaCCI, stLearn and COMMOT with frozen parameters, and applies abundance gating.
- **IsoFuse-Cal** constructs the specified anchor and projects auxiliary evidence through weighted isotonic regression, preserving strict within-LR comparisons and exact ties while allowing cross-LR reprioritization.

The included JSON configuration contains small learned parameter arrays and scoring coefficients, not sample-level expression, labels, proportions, predictions or benchmark records. The runnable example generates artificial arrays in memory. Experimental data and archived predictions are **not distributed**, at the author's request; reproducing paper metrics requires obtaining the original prepared inputs from the authors or independently rebuilding them. GEO links alone are not a substitute for the exact simulated benchmark inputs.

## Install and smoke example

Use a fresh **Python 3.11** environment. The numerical configuration below was tested on Windows with CPU PyTorch. A Linux CI workflow is provided for the same artificial tests.

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m isofuse demo
python -m pytest -q
```

The demo checks composition normalization and exact rank/tie preservation. Its random artificial inputs do **not** represent the experiments or reproduce performance numbers.

## Use IsoFuse-Cal on your scores

Prepare an NPZ containing `anchor` and `auxiliary`, both finite LR × 15 × 15 arrays. For the paper's full update, standardize the SpaCCI-Gated and Equal-Gated branches globally, and mix them with weights 0.75 and 0.25 to form `auxiliary` before calling `calibrate`. The `score_pipeline` API performs that preparation and anchor construction from the frozen raw branches.

```sh
python -m isofuse calibrate --input inputs/my_scores.npz --output outputs/calibrated.npz --strength 0.55
```

The frozen benchmark configuration uses exactly 15 cell types / 225 directed pairs per LR. Supply arrays in the documented axis and cell-type order.

## Rerun external frozen inference

With the author-provided external input archive (see [required layout](docs/INPUTS.md)):

```sh
python scripts/reproduce_external.py --inputs /path/to/external-input-root --out outputs/external
```

This command recomputes composition integration, local expression features, frozen communication scoring, gating, anchor construction, calibration and metrics for three donors and four composition estimators. It compares against the archived predictions and checks within-LR ranks/ties. It reads the archive without modifying it and writes generated files only under `--out`.

This is inference from archived **native-tool outputs**, not a rerun of SpaCCI/stLearn/COMMOT or model training from GEO. See [validation boundaries](docs/REPRODUCIBILITY.md) and [upstream workflow](docs/UPSTREAM.md).

## Source layout

- `src/isofuse/`: supported, filesystem-independent numerical APIs and command line.
- `config/frozen_parameters.json`: human-readable exported frozen parameters (also packaged under `src/isofuse/assets/`).
- `scripts/reproduce_external.py`: inference and archive-parity entry point for privately supplied experimental inputs.
- `tests/`: artificial numerical tests; contains no experimental records.
- `legacy/`: path-redacted historical research scripts for provenance and examination of development/training routines. These use the original project layout and are not supported standalone entry points.

## License and citation

The authors' original code and configuration are licensed under [MIT](LICENSE). Third-party packages retain their own licenses and are installed separately; no third-party library source or original GEO data is bundled. See [notices](THIRD_PARTY_NOTICES.md).

Please cite the preprint when using the method. `CITATION.cff` supplies citation metadata. This source release does not assert independent verification of historical freeze/label-access chronology, full raw-data reproducibility, or biological validity of the protected ranking.

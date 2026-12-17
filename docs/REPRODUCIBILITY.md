# Reproducibility and validation boundaries

## Tested supported paths

1. A fresh Python 3.11 environment with the pinned core dependencies can install the package, run the artificial three-module example and run the numerical tests.
2. With the private author-provided prepared external archive, the portable implementation was checked on U10, U12 and U18 across TypeExpert (IsoFuse-Comp), HVGStable, AdRoit and MuSiC and the three archived parameter seeds.
3. IsoFuse-Comp is recomputed from the three aligned estimator outputs. The maximum absolute difference from the stored ensemble proportions was below 3e-8 across the three donors.
4. Significance/strength ranks and local LR expression features are recomputed from the aligned native-tool outputs, expression and compositions. Frozen communication scoring and the full gating/anchor/calibration chain are actually executed, rather than only reading the final scores.
5. The resulting primary external communication metrics match the archived results at the precision reported in the manuscript; the preserved anchor ranks and exact ties are checked. For the IsoFuse-Comp branch, the top-5% positive counts remain 13 (anchor), 15 (IsoFuse), 23 (SpaCCI-Gated) over the three donors, separately for each parameter seed.

The experimental inputs and generated numerical reports used for those checks are retained by the authors and are not part of this code-only release. The public tests use artificial arrays. External validation tests composition integration and downstream inference against archived component outputs; it does not recompute native-tool results using newly generated compositions.

## Not rerun by the public smoke tests

- Download, alignment and reference construction from the source GEO datasets.
- The full raw-expression-to-native-tool chain (HVGStable/AdRoit/MuSiC and SpaCCI/stLearn/COMMOT).
- Training or historical hyperparameter/model selection.
- All development and in-protocol views, all diagnostic ablations, bootstrap intervals and every paper figure.

The source archive contains developmental code for these stages under `legacy/`, but historical filesystem assumptions and the absence of input data prevent calling that directory a self-contained raw-data pipeline. A new environment snapshot cannot establish the exact package versions at the historical run time. File hashes establish file identity, not historical freeze-before-label-access chronology.

## Frozen parameter identity

`config/frozen_parameters.json` contains the numeric values exported from the archived PyTorch states and scalers and the selected gating coefficients. Tensor data were read with `weights_only=True`; the public code loads only JSON/NPZ with pickle disabled. Original model/scaler hashes are recorded in that JSON. The composition state hash is `27bd34ff19114adbe50b69af8794126c5044b090f2bc08482f6ee30f01a18b74`; it must not be confused with the archived MODEL_LOCK.json hash.

The estimator-specific selection is preserved verbatim: TypeExpert projection_0.75_0.55; HVGStable projection_0.50_0.55; AdRoit projection_0.75_0.20; MuSiC projection_0.50_0.55. The standalone IsoFuse-Cal example defaults to the paper's TypeExpert configuration. These distinctions are visible in configuration and should be retained when interpreting cross-estimator comparisons.

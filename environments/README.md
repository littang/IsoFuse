# Environments

## Supported portable inference

Use Python 3.11. Pinned direct dependencies are in requirements.txt and pyproject.toml: NumPy 1.26.4, SciPy 1.14.1, pandas 2.2.3, scikit-learn 1.5.2, PyTorch 2.5.1; tests use pytest 8.3.4. CPU PyTorch can be installed from https://download.pytorch.org/whl/cpu before installing this package. This environment was independently assembled for the portable implementation and checked against archived component outputs. It is not represented as the original historical environment.

## Native-tool environment snapshot

A read-only inspection on 2026-12-17 found the following installed environments on the original system:

| Stage | Python | Relevant packages |
|---|---|---|
| original scoring/core environment | 3.12.16 | numpy 2.2.6; scipy 1.18.1; pandas 2.3.3; torch 2.5.1+cu121; scikit-learn 1.9.1; anndata 0.13.4 |
| original stLearn environment | 3.12.16 | stlearn 1.5.1; numpy 2.5.5; scipy 1.18.1; pandas 2.3.3; anndata 0.13.4 |
| original COMMOT environment | 3.8.10 | commot 0.0.3; numpy 1.22.4; scipy 1.10.1; pandas 1.3.5; anndata 0.9.2 |

The archived native status files identify SpaCCI 1.0.3; the inspected R libraries contain AdRoit 0.2.2 and MuSiC 1.0.0. Those stages additionally use R packages Matrix, SingleCellExperiment, S4Vectors, nnls, FNN and jsonlite. They are not needed for the portable frozen inference package.

This is an observed package snapshot, not a complete historical lockfile: it cannot prove which versions were present when each older result was generated. Native stLearn APIs have changed between versions, so installing the latest version is not a substitute for checking the archived worker's API. GPU native aggregation also depends on CUDA and a matching PyTorch build. No original environment binary or container is bundled.

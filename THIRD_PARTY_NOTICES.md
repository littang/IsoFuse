# Third-party software and data notices

MIT covers this repository's author-written source and exported numerical configuration. It does not replace the licenses of packages installed separately. No third-party library source code, compiled package, ligand-receptor database object, GEO matrix or experimental data archive is redistributed here.

| Software | Role | Upstream license / source |
|---|---|---|
| NumPy | arrays | BSD-3-Clause; https://github.com/numpy/numpy/blob/main/LICENSE.txt |
| SciPy | weighted isotonic regression, ranks, spatial features | BSD-3-Clause; https://github.com/scipy/scipy/blob/main/LICENSE.txt |
| pandas | optional input table processing | BSD-3-Clause; https://github.com/pandas-dev/pandas/blob/main/LICENSE |
| scikit-learn | average precision | BSD-3-Clause; https://github.com/scikit-learn/scikit-learn/blob/main/COPYING |
| PyTorch | frozen float32 inference | BSD-style, with separately listed bundled notices; https://github.com/pytorch/pytorch/blob/main/LICENSE |
| SpaCCI | external native scoring | GPL (>=2); https://cran.r-project.org/package=SpaCCI ; historical 1.0.3: https://cran.r-project.org/src/contrib/Archive/SpaCCI/ |
| stLearn | external native scoring | BSD-3-Clause; https://github.com/BiomedicalMachineLearning/stLearn/blob/master/LICENSE |
| COMMOT | external optimal-transport scoring | MIT (confirmed in installed 0.0.3 metadata); https://github.com/zcang/COMMOT |
| AdRoit | external base deconvolution | GPL (>=2.0), confirmed from installed 0.2.2 DESCRIPTION; https://github.com/TaoYang-dev/AdRoit |
| MuSiC | external base deconvolution | GPL (>=3); https://github.com/xuranw/MuSiC/blob/master/DESCRIPTION |

The legacy R wrappers invoke installed SpaCCI, AdRoit and MuSiC packages; these package implementations and RDS objects are not included. Any redistribution or modification of a third-party package must retain that package's license and notices. This repository does not grant a license to third-party datasets or databases; obtain them from their original providers under the applicable terms.

Source/license metadata was checked on 2026-12-17 using upstream pages or the installed package DESCRIPTION/metadata. Version snapshots are described separately in `environments/README.md`; current versions must not be assumed to reproduce an older native-tool run.

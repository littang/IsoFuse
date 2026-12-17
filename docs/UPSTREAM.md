# Upstream workflow and excluded inputs

The supported inference APIs start from aligned base deconvolution estimates and/or native communication outputs. To regenerate those inputs from source data, the research workflow has these additional stages:

1. Retrieve the original data and donor/sample metadata from GEO; preserve the chosen donor and sample splits.
2. Construct the development reference, stable gene weights and fixed HVG list. This also requires the original cell-type mapping and preprocessing decisions; these are not inferred from file names.
3. Build the paper's simulated spatial cases with the original seeds and perturbation/matching rules. Preserve labels outside model inference and do not substitute a newly generated simulation while claiming identity with the old benchmark.
4. Run HVGStable weighted NNLS plus native AdRoit and MuSiC, align their outputs and apply IsoFuse-Comp.
5. Run native SpaCCI, stLearn and COMMOT with the fixed LR registry, neighborhood and permutation settings. Audit structural support and align all candidates in LR/sender/receiver order.
6. Compute local features and apply the frozen parameters, gates, specified anchor and IsoFuse-Cal using the portable package. Read labels only for evaluation.

The historical author-written code for the native calls, simulation preparation, composition model and scoring/selection routines is in `legacy/`. It retains historical layout assumptions and is provided for provenance, not as a tested portable orchestrator for stages 1–5. Input datasets, reference objects, simulated cases and derived experiment records are excluded by the author's code-only release decision. No end-to-end raw-GEO validation of stages 1–5 was performed for this release.

## Original source datasets

- GSE242230: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE242230
- GSE233254 / GSE233293: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE233254 and https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE233293
- GSE111672: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE111672
- GSE202051: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE202051

These accession links identify sources; they do not constitute a manifest of the exact processed inputs. Original data providers' terms and ethics/consent information remain applicable. This source release does not redistribute human expression or relicense any upstream dataset.

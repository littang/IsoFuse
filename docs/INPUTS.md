# Inputs and array conventions

The code repository contains no experimental inputs. `scripts/reproduce_external.py` expects a local directory reconstructed from the author's external-run archive. Paths below are relative to the directory passed as `--inputs`.

For each of U10, U12, U18, CASE is `heldout_U10_2026120710`, `heldout_U12_2026120712`, or `heldout_U18_2026120718`:

```
cases/CASE/
  native_CP10000.npy
  genes.tsv
  COMMON_LR.tsv
  coordinates.tsv
  ADROIT_PROPORTIONS.tsv
  MUSIC_PROPORTIONS.tsv
native/ESTIMATOR/cases/CASE/
  native_PROPORTIONS.tsv
  alignment/native_ALIGNED_OBSERVED_FEATURES.tsv.gz
truth/CASE/
  truth.npz
  matched_pairs.tsv
scores/B_predictions/ESTIMATOR/CASE/native.npz
scores/CASE/ESTIMATOR_locked.npz
scores/CASE/ESTIMATOR_spacci_order.npz
```

ESTIMATOR is TypeExpert, HVGStable, AdRoit or MuSiC. Truth is accessed for evaluation after scoring; none of the inference functions reads labels.

- CP10000: spots × genes; genes.tsv gives the gene order.
- Proportion TSVs: spot index followed by 15 named cell types. Estimator order is HVGStable, AdRoit, MuSiC. Type order is in `composition_metadata.types` in the packaged config. All spot orders must align with coordinates and expression.
- LR registry: `interaction_name`, `ligand`, `receptor`; coordinates: indexed TSV with `pxl_col`, `pxl_row`.
- Aligned features: LR-major, sender-major, receiver-minor rows; keys `interaction_name`, `sender`, `receiver`; columns `spacci_p`, `stlearn_p`, `commot_dominant_p`, `spacci_score`, `stlearn_score`, `commot_dominant_score`. Missing p-values retain the archived missing-evidence semantics before rank conversion.
- `truth.npz`: Boolean `labels` with shape LR × 15 × 15, `lr` and `types` identifying both axes. The type axis is identical for sender and receiver.
- `matched_pairs.tsv`: `positive_lr`, `negative_lr`, `sender`, `receiver`. It contains comparison records, not extra positive labels.
- Archived score NPZ files are used for parity checks, not as replacement outputs. All NPZ loading uses `allow_pickle=False`.

For a new dataset, use the numerical APIs directly: `infer_composition`, `tool_rank_features`, `local_expression_features`, `communication_scores`, `score_pipeline` or `calibrate`. The published frozen configuration assumes 15 types and 225 directed pairs; other dimensions require a separately validated configuration. Do not silently change axis order or interpret the benchmark's frozen coefficients as retrained parameters.

from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

HOME = Path(__file__).resolve().parent
EVIDENCE = HOME / "source_snapshot/experiments/E12_v2_execution_20261203_v1"
sys.path.insert(0, str(EVIDENCE / "src"))
from evaluation import metrics

LABELS = json.loads((HOME / "label_snapshot/MANIFEST.json").read_text())["records"]
OUT = HOME / "pilot_results"
METHODS = {
    "M_add": (0,),
    "M_gate": (0, 1),
    "M_R_add": (0, 2),
    "M_R_gate": (0, 1, 2, 3),
    "M_shuffle_gate": (0, 1, 4, 5),
    "M_shuffle2_gate": (0, 1, 6, 7),
    "M_shuffle3_gate": (0, 1, 8, 9),
}
CONDITIONAL = "Within_LR_AP_mixed"
REPORT_METRICS = ("Overall_AP", CONDITIONAL, "Macro_typepair_LR_AP_positive", "Top5_precision")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def read_view(path):
    with np.load(path, allow_pickle=False) as raw:
        base = raw["S0"].astype(float)
        scale = max(np.std(base), 1e-8)
        score = (base - np.mean(base)) / scale
        rank = rankdata(base.reshape(-1, 225), axis=1).reshape(base.shape)
        gate = 1.0 - np.abs(2.0 * (rank - 0.5) / 225.0 - 1.0)
        marginal = np.tanh((raw["COMPOSITION_MARGINAL_ONLY"].sum(axis=-1) + 6.0) / 4.0)
        null = raw["E12_MARGINAL_X"][..., 0]
        columns = [marginal, marginal * gate]
        for key in ("E12_CORRECT", "E12_IID__20261211", "E12_IID__20261212", "E12_IID__20261213"):
            residual = np.tanh((raw[key][..., 0] - null) / 2.0)
            columns.extend((residual, residual * gate))
        design = np.stack(columns, axis=-1)
        assert base.ndim == 3 and base.shape[1:] == (15, 15)
        assert design.shape == base.shape + (10,)
        assert np.isfinite(score).all() and np.isfinite(design).all()
        return score, design, raw["lr"], raw["types"]


def labels_for(parent, split, lr, types):
    row = LABELS[parent]
    assert row["split"] == split and split in ("G1", "G2")
    path = HOME / row["path"]
    assert digest(path) == row["label_sha256"]
    with np.load(path, allow_pickle=False) as truth:
        assert np.array_equal(lr, truth["interaction_names"])
        assert np.array_equal(types, truth["types"])
        return truth["labels"][row["label_setting_index"]]


def pair_rows(parent, view, score, design, labels):
    seed = int.from_bytes(hashlib.sha256(f"20261204:{parent}:{view}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    flat = labels.ravel()
    score = score.ravel()
    design = design.reshape(-1, design.shape[-1])
    positive = np.flatnonzero(flat)
    negative = np.flatnonzero(~flat)
    assert positive.size and negative.size
    global_pairs = (rng.choice(positive, 256), rng.choice(negative, 256))
    local_positive = []
    local_negative = []
    for lr, row in enumerate(labels.reshape(-1, 225)):
        pos = np.flatnonzero(row)
        neg = np.flatnonzero(~row)
        if pos.size and neg.size:
            local_positive.extend(rng.choice(pos, 16) + lr * 225)
            local_negative.extend(rng.choice(neg, 16) + lr * 225)
    assert local_positive
    design_rows, offsets, weights = [], [], []
    for pos, neg in (global_pairs, (local_positive, local_negative)):
        design_rows.append(design[pos] - design[neg])
        offsets.append(score[pos] - score[neg])
        weights.append(np.full(len(pos), 0.5 / len(pos)))
    return np.concatenate(design_rows), np.concatenate(offsets), np.concatenate(weights)


def fit(split_paths):
    samples = []
    for path in split_paths:
        parent, view = path.parts[-3:-1]
        frozen, design, lr, types = read_view(path)
        truth = labels_for(parent, "G1", lr, types)
        samples.append(pair_rows(parent, view, frozen, design, truth))
    all_features, offsets, weights = (np.concatenate([row[i] for row in samples]) for i in range(3))
    weights /= len(samples)
    coefficients = {}
    for name, columns in METHODS.items():
        features = all_features[:, columns]

        def objective(beta):
            margin = offsets + features @ beta
            loss = weights @ np.logaddexp(0.0, -margin) + 0.02 * (beta @ beta)
            grad = features.T @ (-weights * expit(-margin)) + 0.04 * beta
            return loss, grad

        result = minimize(objective, np.zeros(len(columns)), jac=True, bounds=[(-2, 2)] * len(columns), method="L-BFGS-B")
        assert result.success and np.isfinite(result.x).all(), result.message
        coefficients[name] = result.x.tolist()
    return coefficients


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    rng = np.random.default_rng(20261204)
    parents = sorted({row["parent"] for row in rows})
    assert len(parents) == 30
    boot = rng.integers(0, len(parents), (4000, len(parents)))
    lookup = {(row["variant"], row["parent"], row["view"]): row for row in rows}
    summary = []
    for method in ("S0", *METHODS):
        for metric in REPORT_METRICS:
            observed = np.array([[lookup[method, p, v][metric] for v in ("native", "half")] for p in parents])
            base = np.array([[lookup["S0", p, v][metric] for v in ("native", "half")] for p in parents])
            assert np.isfinite(observed).all() and np.isfinite(base).all()
            delta = (observed - base).mean(axis=1)
            lo, hi = np.quantile(delta[boot].mean(axis=1), (0.025, 0.975))
            summary.append(dict(variant=method, metric=metric, native=observed[:, 0].mean(),
                                half=observed[:, 1].mean(), both=observed.mean(), delta=delta.mean(),
                                delta_ci_low=lo, delta_ci_high=hi, parents_improved=int((delta > 0).sum())))
    return summary


def main():
    OUT.mkdir()
    root = EVIDENCE / "features"
    split_paths = {split: sorted((root / split).glob("*/*/RAW.npz")) for split in ("G1", "G2")}
    for split, paths in split_paths.items():
        assert len(paths) == 60 and len({p.parts[-3] for p in paths}) == 30
        for path in paths:
            assert LABELS[path.parts[-3]]["split"] == split
            proof = json.loads(path.with_name("PROVENANCE.json").read_text())
            assert proof["features_sha256"] == digest(path)
    fitted = fit(split_paths["G1"])
    write_json(OUT / "FROZEN_FIT.json", {"split": "G1", "coef": fitted, "methods": METHODS, "regularization": 0.02})
    predictions = OUT / "predictions"
    predictions.mkdir()
    lock = []
    for path in split_paths["G2"]:
        parent, view = path.parts[-3:-1]
        score, design, lr, types = read_view(path)
        arrays = {"S0": score, "lr": lr, "types": types}
        for name, cols in METHODS.items():
            arrays[name] = score + design[..., cols] @ np.asarray(fitted[name])
        target = predictions / f"{parent}__{view}.npz"
        np.savez_compressed(target, **arrays)
        lock.append(dict(path=target.name, parent=parent, view=view, sha256=digest(target)))
    write_json(OUT / "PREDICTION_LOCK.json", {"g2_labels_loaded_by_fit": False, "g3_access": False, "files": lock})
    rows = []
    for item in lock:
        target = predictions / item["path"]
        assert digest(target) == item["sha256"]
        with np.load(target, allow_pickle=False) as arrays:
            lr, types = arrays["lr"], arrays["types"]
            truth = labels_for(item["parent"], "G2", lr, types)
            keys = [(l, a, b) for l in lr for a in types for b in types]
            for name in ("S0", *METHODS):
                values = metrics(truth, arrays[name], keys, keys)
                rows.append(dict(parent=item["parent"], view=item["view"], variant=name,
                                 **{key: values[key] for key in REPORT_METRICS}))
    assert len(rows) == 480
    write_csv(OUT / "G2_CASE_METRICS.csv", rows)
    summary = summarize(rows)
    write_csv(OUT / "G2_SUMMARY.csv", summary)
    for row in summary:
        if row["metric"] in (CONDITIONAL, "Overall_AP"):
            print(f'{row["variant"]:16s} {row["metric"]:22s} {row["both"]:.5f} '
                  f'vs S0 {row["delta"]:+.5f} CI [{row["delta_ci_low"]:+.5f}, {row["delta_ci_high"]:+.5f}]')


if __name__ == "__main__":
    main()


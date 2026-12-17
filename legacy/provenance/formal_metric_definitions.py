"""Extend evaluation of locked G2 forecasts without modifying any previous artifact."""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
WORK = OUT.parent
ORIGINAL = WORK.parent / "pdac_benchmark_20261123_v1"
OLD = WORK / "independent_fusion"
NEW = WORK / "dual_metric"
sys.path.insert(0, str(WORK))
from independent_compare import AS, BS, SEEDS, design, fast_ap_rows, fast_metrics
from fusion_pilot import labels_for

VIEWS = ("native", "half")
TARGET = ("TypeExpert", "new:Q_simple")
AP_KEYS = ("Overall_AP", "Within_LR_AP", "Cross_LR_AP")
TOP_KEYS = ("Precision_at_5", "Recall_at_5", "Precision_top_5pct", "Recall_top_5pct")
METRICS = (*AP_KEYS, *TOP_KEYS)
UP_METRICS = ("RMSE", "JSD", "Pearson")
OVERALL_KEYS = ("Overall_AP", "Within_LR_AP", "Cross_LR_AP", "Precision_at_5", "Recall_at_5")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save_rows(name, rows):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def composition_table(path):
    table = pd.read_csv(path, sep="\t", index_col=0)
    assert table.index.is_unique and table.columns.is_unique, path
    values = table.to_numpy(dtype=float)
    assert np.isfinite(values).all() and np.min(values) >= 0, path
    assert np.max(np.abs(values.sum(axis=1) - 1)) < 2e-6, path
    return table


def pearson_by_type(estimate, truth):
    x = estimate - estimate.mean(axis=0)
    y = truth - truth.mean(axis=0)
    den = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
    valid = (np.ptp(estimate, axis=0) > 0) & (np.ptp(truth, axis=0) > 0)
    result = np.full(x.shape[1], np.nan)
    np.divide((x * y).sum(axis=0), den, out=result, where=valid)
    return result


def upstream(parents, base_locks):
    rows = []
    locks = []
    by_type = []
    for case in parents:
        truth_path = ORIGINAL / "simulations/formal_parents_v1" / case / "true_proportions.tsv"
        truth_table = composition_table(truth_path)
        locks.append(dict(role="composition_truth", path=str(truth_path), sha256=digest(truth_path)))
        for view in VIEWS:
            for a in AS:
                path = OLD / "fixtures" / a / case / f"{view}_PROPORTIONS.tsv"
                receipt = base_locks[a, case, view]
                source_hash = digest(path)
                assert source_hash == receipt["inputs"][str(path)], path
                locks.append(dict(role="composition_prediction", path=str(path), sha256=source_hash))
                table = composition_table(path)
                assert set(table.index) == set(truth_table.index), path
                assert set(table.columns) == set(truth_table.columns) and len(table.columns) == 15, path
                truth = truth_table.loc[table.index, table.columns].to_numpy(dtype=float)
                estimate = table.to_numpy(dtype=float)
                squared_error = (estimate - truth)**2
                # Base 2 divergence, not its square root. Normalize numerical simplex drift.
                p = estimate / estimate.sum(axis=1, keepdims=True)
                q = truth / truth.sum(axis=1, keepdims=True)
                m = (p + q) / 2
                spot_jsd = (rel_entr(p, m) + rel_entr(q, m)).sum(axis=1) / (2 * np.log(2))
                correlations = pearson_by_type(estimate, truth)
                assert np.isfinite(correlations).any() and spot_jsd.min() > -1e-12
                rows.append(dict(A=a, case=case, view=view, spots=len(table),
                                 Pearson_valid_types=int(np.isfinite(correlations).sum()),
                                 RMSE=float(np.sqrt(squared_error.mean())), JSD=float(spot_jsd.mean()),
                                 Pearson=float(np.nanmean(correlations))))
                for i, cell_type in enumerate(table.columns):
                    by_type.append(dict(A=a, case=case, view=view, type=cell_type,
                                        mean_true_proportion=float(truth[:, i].mean()),
                                        RMSE=float(np.sqrt(squared_error[:, i].mean())),
                                        Pearson=float(correlations[i]) if np.isfinite(correlations[i]) else ""))
    assert len(rows) == 240 and len(by_type) == 3600
    summary = []
    for a in AS:
        for subset in ("both", *VIEWS):
            selected = [r for r in rows if r["A"] == a and (subset == "both" or r["view"] == subset)]
            summary.append(dict(A=a, depth=subset, views=len(selected),
                                **{key: float(np.mean([r[key] for r in selected])) for key in UP_METRICS}))
    save_rows("UPSTREAM_CASE_METRICS.csv", rows)
    save_rows("UPSTREAM_BY_TYPE.csv", by_type)
    save_rows("UPSTREAM_SUMMARY.csv", summary)
    geometric = []
    for a in AS:
        for view in VIEWS:
            for t in sorted({r["type"] for r in by_type}):
                selected = [r for r in by_type if (r["A"], r["view"], r["type"]) == (a, view, t)]
                cor = [r["Pearson"] for r in selected if r["Pearson"] != ""]
                geometric.append(dict(A=a, view=view, type=t,
                                      mean_true_proportion=float(np.mean([r["mean_true_proportion"] for r in selected])),
                                      RMSE=float(np.mean([r["RMSE"] for r in selected])),
                                      Pearson=float(np.mean(cor)) if cor else "", Pearson_valid_parents=len(cor)))
    save_rows("UPSTREAM_TYPE_SUMMARY.csv", geometric)
    save_json("UPSTREAM_INPUTS.json", locks)
    return summary


def expected_top_hits(labels, scores, k):
    boundary = np.partition(scores, scores.size - k)[scores.size - k]
    above = scores > boundary
    tied = scores == boundary
    return float(labels[above].sum() + (k - above.sum()) * labels[tied].mean())


def score_metrics(y, scores):
    overall, within = fast_metrics(y, scores)
    flat_y, flat_scores = y.ravel(), scores.ravel()
    positives = int(flat_y.sum())
    k_fraction = math.ceil(0.05 * flat_y.size)
    fixed_hits = expected_top_hits(flat_y, flat_scores, 5)
    fraction_hits = expected_top_hits(flat_y, flat_scores, k_fraction)
    pairs = y.reshape(-1, 225).T
    cross_scores = scores.reshape(-1, 225).T
    valid = pairs.any(axis=1)  # matches the existing early-pilot positive type-pair metric
    cross = fast_ap_rows(pairs[valid], cross_scores[valid]).mean()
    return dict(Overall_AP=overall, Within_LR_AP=within, Cross_LR_AP=float(cross),
                Precision_at_5=fixed_hits / 5, Recall_at_5=fixed_hits / positives,
                Precision_top_5pct=fraction_hits / k_fraction, Recall_top_5pct=fraction_hits / positives)


def evaluate_view(job):
    base_record, new_records, fits = job
    a, case, view = (base_record[k] for k in ("A", "case", "view"))
    path = Path(base_record["path"])
    assert digest(path) == base_record["sha256"]
    rows = []
    cache = {}

    def add(model, seed, score):
        identity = hashlib.sha256(score.tobytes()).digest()
        if identity not in cache:
            assert score.shape == y.shape, (model, case)
            cache[identity] = score_metrics(y, score)
        rows.append(dict(A=a, model=model, case=case, view=view, seed=seed, **cache[identity]))

    with np.load(path, allow_pickle=False) as z:
        y = labels_for(case, "G2", z["lr"], z["types"])
        for b in BS:
            base, h = design(z, b)
            for seed in SEEDS:
                fit = fits[f"{a}__{b}__{seed}"]
                add(f"old:{b}+none", seed, base)
                for fusion in ("M_add", "M_gate", "M_only"):
                    coef = np.asarray(fit[fusion]["coefficient"])
                    offset = np.zeros_like(base) if fusion == "M_only" else base
                    add(f"old:{b}+{fusion}", seed, offset + h[..., :len(coef)] @ coef)
    for receipt in new_records:
        path = Path(receipt["path"])
        assert receipt["input_sha256"] == base_record["sha256"] and digest(path) == receipt["sha256"]
        with np.load(path, allow_pickle=False) as z:
            assert len(z.files) == 11
            for model in z.files:
                add(f"new:{model}", receipt["seed"], z[model])
    assert len(rows) == 129
    return rows, dict(A=a, case=case, view=view, positives=int(y.sum()),
                      candidates=y.size, positive_type_pairs=int(y.reshape(-1,225).any(axis=0).sum()))


def ordering(rows):
    keys = list(rows)
    matrix = {m: np.array([rows[k][m] for k in keys]) for m in METRICS}
    # Resolve numerical roundoff in ties. Midranks enter the aggregation; display competition ranks.
    mid = {m: rankdata(-np.round(v,12), method="average") for m,v in matrix.items()}
    ranks = {m: rankdata(-np.round(v,12), method="min") for m,v in matrix.items()}

    def block(p, r):
        return (mid["Overall_AP"] + mid["Within_LR_AP"] + mid["Cross_LR_AP"] + (mid[p] + mid[r])/2) / 4

    score = block("Precision_at_5", "Recall_at_5")
    percent_score = block("Precision_top_5pct", "Recall_top_5pct")
    equal_five = np.mean([mid[m] for m in OVERALL_KEYS], axis=0)
    options = dict(Composite=score, Composite_top_5pct=percent_score, Composite_equal_five=equal_five)
    option_ranks = {name: rankdata(np.round(values,12),method="min") for name, values in options.items()}
    output = []
    for i, (a, model) in enumerate(keys):
        output.append(dict(A=a, model=model, **rows[a,model],
                           **{m+"_rank":int(ranks[m][i]) for m in METRICS},
                           **{name+"_mean_rank":float(values[i]) for name,values in options.items()},
                           **{name+"_rank":int(values[i]) for name,values in option_ranks.items()}))
    return sorted(output, key=lambda row: (row["Composite_rank"], row["A"], row["model"]))


def pooled(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["A"],row["model"]].append(row)
    return {key: {m: float(np.mean([r[m] for r in rr])) for m in METRICS} for key,rr in sorted(result.items())}


def historical_parity(rows):
    expected = {}
    for folder, fname, version in ((OLD, "CASE_METRICS.csv", "old"), (NEW, "G2_CASE_METRICS.csv", "new")):
        for r in read_rows(folder / fname):
            model = r["B"] + "+" + r["fusion"] if version == "old" else r["variant"]
            key = (r["A"], version+":"+model, r["case"],r["view"],int(r["seed"]))
            assert key not in expected
            expected[key] = r
    assert len(expected) == len(rows) == 30960
    maximum = {m:0.0 for m in AP_KEYS[:2]}
    for r in rows:
        prior = expected.pop((r["A"],r["model"],r["case"],r["view"],r["seed"]))
        for m in maximum:
            maximum[m] = max(maximum[m], abs(float(prior[m])-r[m]))
    assert not expected and max(maximum.values()) < 1e-12, maximum
    return maximum


def paired_statistics(rows, parents):
    compare = [("TypeExpert","new:full"), ("TypeExpert","new:simple"),
               ("TypeExpert","old:S0+none"), ("HVGStable","new:Q_simple")]
    rng = np.random.default_rng(20261206)
    bootstrap = rng.integers(0,len(parents),(8000,len(parents)))
    lookup = {(r["A"],r["model"],r["case"],r["view"],r["seed"]):r for r in rows}
    output = []
    for baseline in compare:
        for subset in ("both",*VIEWS):
            views = VIEWS if subset == "both" else (subset,)
            for m in METRICS:
                delta = np.array([np.mean([lookup[(*TARGET,c,v,s)][m] - lookup[(*baseline,c,v,s)][m]
                                           for v in views for s in SEEDS]) for c in parents])
                low, high = np.quantile(delta[bootstrap].mean(axis=1),[0.025,0.975])
                output.append(dict(vs_A=baseline[0],vs_model=baseline[1],depth=subset,metric=m,
                                   delta=float(delta.mean()),ci_low=float(low),ci_high=float(high),
                                   parents_improved=int(np.count_nonzero(delta>1e-12))))
    save_rows("PAIRED_CONTRASTS.csv",output)
    return output


def main():
    assert not (OUT/"COMPLETE.json").exists()
    save_json("PROTOCOL.json", dict(split="G2", K=5, sensitivity_rate=0.05,
              top_ties="expected hits under a uniform draw from the boundary tie group",
              ranking="Equal weight to Overall AP, Within-LR AP, Cross-LR AP and retrieval; retrieval averages midranks of precision and recall; competition ranks shown",
              ranking_sensitivities=["top 5% instead of K=5", "equal rank weights across five individual metrics"],
              cross_LR="Macro AP across fixed directed type pairs containing positive labels, as in early pilot",
              upstream="spot-by-type RMSE; mean spot base-2 Jensen-Shannon divergence; macro type-wise spatial Pearson excluding undefined coefficients",
              sampling="30 simulated G2 parents, two paired depths, three frozen sampling seeds downstream",
              G2_exploratory=True, read_G3=False))
    label_records = read_json(WORK/"label_snapshot/MANIFEST.json")["records"]
    parents = sorted(k for k,v in label_records.items() if v["split"] == "G2")
    assert len(parents)==30 and all(p.startswith("validation_G2_") for p in parents)
    locks = {(r["A"],r["case"],r["view"]):r for r in read_json(OLD/"SCORE_LOCK.json") if r["case"] in parents}
    new_locks = defaultdict(list)
    for r in read_json(NEW/"PREDICTION_LOCK.json"):
        assert r["case"] in parents
        new_locks[r["A"],r["case"],r["view"]].append(r)
    assert len(locks) == len(new_locks) == 240
    assert all(sorted(q["seed"] for q in receipts)==SEEDS for receipts in new_locks.values())
    fits = read_json(OLD/"FROZEN_FITS.json")
    upstream_summary = upstream(parents, locks)
    print("UPSTREAM_DONE",flush=True)

    rows = []
    support = []
    jobs = [(locks[k],new_locks[k],{key:v for key,v in fits.items() if key.startswith(k[0]+"__")}) for k in sorted(locks)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i,(chunk, size) in enumerate(pool.map(evaluate_view,jobs),1):
            rows.extend(chunk)
            support.append(size)
            if i%30==0:
                print("VIEWS",i,len(jobs),flush=True)
    assert all(support[i]["positives"]>0 for i in range(240))
    for case in parents:
        samples = {(r["positives"],r["candidates"],r["positive_type_pairs"]) for r in support if r["case"]==case}
        assert len(samples)==1, case
    parity = historical_parity(rows)
    save_rows("DOWNSTREAM_CASE_METRICS.csv",rows)
    save_rows("DOWNSTREAM_SUPPORT.csv",support)
    pooled_all = pooled(rows)
    assert len(pooled_all)==172
    ranking = ordering(pooled_all)
    save_rows("DOWNSTREAM_RANKING.csv",ranking)
    within_new = ordering({k:v for k,v in pooled_all.items() if k[1]=="new:Q_simple"})
    save_rows("SAME_FUSION_RANKING.csv",within_new)
    stratified = []
    for subset, selected in [(v,[r for r in rows if r["view"]==v]) for v in VIEWS]+[
        (str(s),[r for r in rows if r["seed"]==s]) for s in SEEDS]:
        stratified.extend(dict(subset=subset,**r) for r in ordering(pooled(selected)))
    save_rows("DEPTH_AND_SEED_RANKS.csv",stratified)
    paired = paired_statistics(rows,parents)
    key_rows = [next(r for r in ranking if (r["A"],r["model"])==k) for k in [
        TARGET,("HVGStable","new:Q_simple"),("AdRoit","new:Q_simple"),("MuSiC","new:Q_simple"),
        ("TypeExpert","new:full"),("TypeExpert","new:simple"),("TypeExpert","old:S0+none")]]
    save_json("FINDINGS.json",dict(upstream=upstream_summary,focus=key_rows,
        winners={m:{"score":max(row[m] for row in ranking),
                    "configurations":[f"{r['A']} {r['model']}" for r in ranking if r[m+"_rank"]==1]}
                 for m in METRICS}, top_composite=ranking[:10],
        target_stratified=[r for r in stratified if (r["A"],r["model"])==TARGET],
        paired_focus=[r for r in paired if r["depth"]=="both"]))
    save_json("COMPLETE.json",dict(status="PASS",composition_views=240,prediction_inputs=240,
              frozen_new_predictions=720,downstream_rows=len(rows),configurations=len(ranking),
              historical_AP_max_difference=parity,G3_access=False))
    print("COMPLETE",len(rows),flush=True)


if __name__ == "__main__":
    main()

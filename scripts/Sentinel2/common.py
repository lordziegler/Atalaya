"""Shared helpers for scripts/Sentinel2/0[2-6]_*.py. common.R holds the same definitions for R.

usage of every script: .venv/bin/python scripts/Sentinel2/0X_*.py [stratum|species]   (default stratum)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(ROOT / "scripts/Sentinel2/config.yaml"))
TARGET = sys.argv[1] if len(sys.argv) > 1 else "stratum"
PRED = CFG["predictors"]
SEED = CFG["seed"]


def out(lang="py"):
    d = ROOT / CFG["results"] / lang / TARGET
    d.mkdir(parents=True, exist_ok=True)
    return d


def classes_of(labels):
    """Config order for stratum (map codes 1..K); code-point order for species (R uses sort(method = "radix"))."""
    return CFG["targets"][TARGET].get("classes") or sorted(set(labels))


def training(lang="py"):
    d = pd.read_csv(out(lang) / "training.csv", dtype={"id": str, "label": str, "source": str})
    return d, classes_of(d.label)


def proba(model, X, classes):
    """predict_proba with columns in `classes` order (sklearn sorts them; a class absent from training gets 0)."""
    return pd.DataFrame(model.predict_proba(X), columns=model.classes_).reindex(columns=classes, fill_value=0.0).to_numpy()


def auc(pos, score):
    """One-vs-rest ROC AUC as the Mann-Whitney statistic (average ranks for ties, same as R rank()).
    Scores are rounded to 1e-10 first: tree averages differ by 1 ulp depending on summation order and CSV parsing,
    which would otherwise break or create ties differently in each language."""
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(np.round(score, 10)).rank().to_numpy()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def metrics(ref, pred, prob, classes):
    """Overall and per-class metrics. Confusion matrix rows = predicted, columns = reference."""
    ix = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes),) * 2)
    np.add.at(cm, ([ix[p] for p in pred], [ix[r] for r in ref]), 1)
    n, tp, rs, cs = cm.sum(), np.diag(cm), cm.sum(1), cm.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ua, pa = tp / rs, tp / cs                        # user's acc. = precision; producer's acc. = recall = sensitivity
        spec = (n - rs - cs + tp) / (n - cs)
        f1 = 2 * tp / (rs + cs)
    oa, pe = tp.sum() / n, (rs * cs).sum() / n**2
    ref = np.asarray(ref)
    m = {"OA": oa, "kappa": (oa - pe) / (1 - pe), "balanced_accuracy": np.nanmean(pa), "macro_F1": np.nanmean(f1)}
    for j, c in enumerate(classes):
        m |= {f"UA_{c}": ua[j], f"PA_{c}": pa[j], f"spec_{c}": spec[j], f"F1_{c}": f1[j],
              f"AUC_{c}": auc(ref == c, prob[:, j])}
    return m


def block_bootstrap(o, prob, classes, B, seed):
    """95 % percentile intervals from resampling whole spatial blocks (pixels of a block are not independent)."""
    rng = np.random.default_rng(seed)
    groups = list(o.groupby("block").indices.values())
    ref, pred = o.label.to_numpy(), o.pred.to_numpy()
    reps = []
    for _ in range(B):
        i = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        reps.append(metrics(ref[i], pred[i], prob[i], classes))
    reps = pd.DataFrame(reps)
    return reps.quantile(0.025), reps.quantile(0.975)


if __name__ == "__main__":  # self-check of the metric definitions on a hand-computed 2-class case
    m = metrics(["a", "a", "b", "b"], ["a", "b", "b", "b"], np.array([[.9, .1], [.4, .6], [.3, .7], [.2, .8]]), ["a", "b"])
    assert m["OA"] == 0.75 and m["UA_b"] == 2 / 3 and m["PA_a"] == 0.5 and m["spec_a"] == 1.0
    assert abs(m["kappa"] - 0.5) < 1e-12 and m["F1_a"] == 2 / 3 and m["AUC_a"] == 1.0
    print("common.py self-check ok")

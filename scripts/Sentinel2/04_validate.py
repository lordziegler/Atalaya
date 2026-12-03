"""04 - Validation metrics from spatial cross-validation.

Models (rows of metrics.csv, column `model`):
  rf             nested spatial CV of 03 (the honest estimate)
  rf_confident   same predictions, only labels marked confident (confidence == 1)
  rf_spatial     final parameters, plain spatial block CV (no nested tuning)
  rf_random      final parameters, random row-wise 5-fold CV: neighbouring pixels split between train and test,
                 so the gap rf_random - rf_spatial measures how much a non-spatial CV would overstate accuracy
  logreg         baseline: multinomial logistic regression on standardized predictors (L2, C = 1), spatial CV
Each metric gets a 95 % interval from a spatial-block bootstrap. OA_fold_k = accuracy per fold (stability across zones).
calibration.csv: does the RF probability of the predicted class match the observed accuracy?
learning_curve.csv: spatial-CV accuracy vs share of the training folds used (would more labels help?).
These numbers measure agreement with the reference labels (photo-interpretation for stratum), not map accuracy:
that needs the validation plots and the stratified estimators of Olofsson et al. (2014).

outputs: data/Sentinel2/results/py/<target>/{metrics.csv, confusion.csv, calibration.csv, learning_curve.csv}
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, PredefinedSplit, cross_val_predict, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CFG, PRED, SEED, block_bootstrap, metrics, out, training

d, classes = training()
X, y = d[PRED].to_numpy(), d.label.to_numpy()
spatial = PredefinedSplit(d.fold)
rf = clone(joblib.load(out() / "model.joblib")).set_params(n_jobs=-1)
P = [f"prob_{c}" for c in classes]
BINS = [0, .4, .5, .6, .7, .8, .9, 1]
BIN_LABELS = [f"{a:.1f}-{b:.1f}" for a, b in zip(BINS[:-1], BINS[1:])]


def cv(model, folds):
    prob = pd.DataFrame(cross_val_predict(model, X, y, cv=folds, method="predict_proba"), columns=sorted(set(y)))
    prob = prob.reindex(columns=classes, fill_value=0.0)
    prob.columns = P
    return pd.concat([d[["id", "block", "fold", "label"]], prob], axis=1).assign(pred=np.array(classes)[prob.to_numpy().argmax(1)])


o = pd.read_csv(out() / "oof.csv", dtype={"id": str}).merge(d[["id", "confidence"]], on="id", validate="1:1")
runs = {"rf": o, "rf_confident": o[o.confidence == 1].reset_index(drop=True),
        "rf_spatial": cv(rf, spatial),
        "rf_random": cv(rf, KFold(CFG["cv"]["folds"], shuffle=True, random_state=SEED)),
        "logreg": cv(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)), spatial)}
rows = []
for name, r in runs.items():
    prob = r[P].to_numpy()
    est = metrics(r.label, r.pred, prob, classes)
    lo, hi = block_bootstrap(r, prob, classes, CFG["bootstrap"], SEED)
    rows += [{"model": name, "metric": k, "estimate": v, "lo": lo[k], "hi": hi[k]} for k, v in est.items()]
    if name == "rf":
        rows += [{"model": name, "metric": f"OA_fold_{k}", "estimate": (g.pred == g.label).mean()}
                 for k, g in r.groupby("fold")]
m = pd.DataFrame(rows)
m.to_csv(out() / "metrics.csv", index=False)

cm = pd.crosstab(pd.Categorical(o.pred, classes), pd.Categorical(o.label, classes), dropna=False,
                 rownames=["pred"], colnames=["ref"])
cm.stack().rename("n").reset_index().to_csv(out() / "confusion.csv", index=False)

pmax = o[P].max(axis=1)
(o.assign(bin=pd.cut(pmax, BINS, labels=BIN_LABELS, include_lowest=True).astype(str), p=pmax,
          hit=o.pred == o.label)
 .groupby("bin").agg(n=("hit", "size"), mean_prob=("p", "mean"), accuracy=("hit", "mean")).reset_index()
 .to_csv(out() / "calibration.csv", index=False))

sizes, tr_sc, te_sc = learning_curve(rf, X, y, cv=spatial, train_sizes=[.2, .4, .6, .8, 1.], scoring="accuracy",
                                     shuffle=True, random_state=SEED)
pd.DataFrame([{"fraction": f, "n_train": n, "fold": k + 1, "train_acc": a, "test_acc": b}
              for f, n, ta, tb in zip([.2, .4, .6, .8, 1.], sizes, tr_sc, te_sc)
              for k, (a, b) in enumerate(zip(ta, tb))]).to_csv(out() / "learning_curve.csv", index=False)

w = m[m.metric.isin(["OA", "kappa", "balanced_accuracy", "macro_F1"])]
print(w.assign(v=w.apply(lambda r: f"{r.estimate:.3f} ({r.lo:.3f}-{r.hi:.3f})", axis=1))
      .pivot(index="model", columns="metric", values="v").loc[list(runs)].to_string())
print(cm.to_string())

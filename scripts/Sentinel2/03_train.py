"""03 - Tuning and training with nested spatial CV.

Outer loop: the spatial block folds of 02. Inner loop: leave-one-fold-out over the other folds, exhaustive search of
the config grid (RandomizedSearchCV with n_iter = grid size samples every combination). The out-of-fold (OOF)
probabilities therefore come from models that never saw the test fold, not even for tuning, so 04 is not optimistic.
Best = highest inner accuracy; ties -> larger min_n, then smaller mtry (same rule in R).
Importance = drop in accuracy when one predictor is permuted in the held-out fold, mean over outer folds. It is not
Gini/impurity importance, which is computed on training data and favours variables with many split points.
Final model: same search over all folds, refit on every labelled pixel.

outputs: data/Sentinel2/results/py/<target>/{oof.csv, tuning.csv, importance.csv, model.joblib}
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV

from common import CFG, PRED, SEED, out, proba, training

d, classes = training()
X, y, fold = d[PRED].to_numpy(), d.label.to_numpy(), d.fold.to_numpy()
grid = {"max_features": CFG["rf"]["mtry"], "min_samples_split": CFG["rf"]["min_n"]}
rf = RandomForestClassifier(n_estimators=CFG["rf"]["trees"], random_state=SEED)


def pick(cv):
    r = pd.DataFrame(cv)
    return r.sort_values(["mean_test_score", "param_min_samples_split", "param_max_features"],
                         ascending=[False, False, True], kind="stable").index[0]


def tune(idx):
    s = RandomizedSearchCV(rf, grid, n_iter=len(grid["max_features"]) * len(grid["min_samples_split"]),
                           cv=PredefinedSplit(fold[idx]), scoring="accuracy", refit=pick, random_state=SEED, n_jobs=-1)
    s.fit(X[idx], y[idx])
    r = pd.DataFrame(s.cv_results_)
    return s, pd.DataFrame({"mtry": r.param_max_features, "min_n": r.param_min_samples_split,
                            "accuracy": r.mean_test_score, "sd": r.std_test_score})


oof, rows, imp = np.zeros((len(d), len(classes))), [], []
for k in sorted(set(fold)):
    tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    s, res = tune(tr)
    oof[te] = proba(s.best_estimator_, X[te], classes)
    rows.append(res.iloc[[s.best_index_]].assign(search=f"outer_{k}"))
    imp.append(permutation_importance(s.best_estimator_, X[te], y[te], scoring="accuracy",
                                      n_repeats=CFG["rf"]["perm_repeats"], random_state=SEED).importances_mean)
    print(f"outer fold {k}: n_test {len(te)}, best {s.best_params_}, inner acc {res.accuracy[s.best_index_]:.3f}, "
          f"test acc {np.mean(np.array(classes)[oof[te].argmax(1)] == y[te]):.3f}")

s, res = tune(np.arange(len(d)))
joblib.dump(s.best_estimator_, out() / "model.joblib")
res = res.sort_values(["accuracy", "min_n", "mtry"], ascending=[False, False, True], kind="stable")  # best first, as in R
pd.concat(rows + [res.assign(search="final")]).to_csv(out() / "tuning.csv", index=False)
o = d[["id", "block", "fold", "label"]].assign(pred=np.array(classes)[oof.argmax(1)])
pd.concat([o, pd.DataFrame(oof, columns=[f"prob_{c}" for c in classes])], axis=1).to_csv(out() / "oof.csv", index=False)
imp = np.array(imp)
(pd.DataFrame({"variable": PRED, "importance": imp.mean(0), "sd": imp.std(0, ddof=1)})
 .sort_values("importance", ascending=False).to_csv(out() / "importance.csv", index=False))
print(f"final: {s.best_params_} | inner acc {res.accuracy[s.best_index_]:.3f} "
      f"(default mtry 4 / min_n 2: {res.query('mtry == 4 and min_n == 2').accuracy.iloc[0]:.3f}) | "
      f"nested OOF acc {(o.pred == o.label).mean():.3f}")

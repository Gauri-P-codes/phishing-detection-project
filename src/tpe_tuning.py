"""Bayesian optimisation with TPE (Tree-structured Parzen Estimator) via Optuna.
Added on top of the existing pipeline - nothing else is changed.

For every model in the comparison table we run a TPE search on the VALIDATION data only (the test set is never
used for tuning), then re-score the tuned model on the same domain-grouped TEST set with the same metrics.
Output: BEFORE (default hyper-parameters) vs AFTER (TPE-tuned) for all models.

TPE in one line: it keeps two density models, l(x) for the best trials so far and g(x) for the rest, and proposes
the next point that maximises l(x)/g(x) (= expected improvement), so each trial is chosen using all earlier trials.
The default configuration is enqueued as trial 0, so the tuned model can never be worse than the default on validation."""
import json, os, time
import numpy as np, pandas as pd
import optuna, lightgbm as lgb, xgboost as xgb
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import evaluate as ev
from .char_cnn import CharCNNClassifier
from .hybrid import HybridModel, fit_lgbm, LGB_PARAMS

optuna.logging.set_verbosity(optuna.logging.WARNING)
SEED = 0
MET = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("fpr", "FPR")]
def say(m): print(m, flush=True)
def vf1(y, p): return f1_score(y, (np.asarray(p) >= 0.5).astype(int))

def tpe_search(name, objective, defaults, n_trials, log):
    """Run TPE (multivariate, seeded). `defaults` is enqueued first so 'before' is always one of the candidates."""
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED, multivariate=True, n_startup_trials=min(5, n_trials)))
    if defaults: study.enqueue_trial(defaults)
    t0 = time.time(); study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    say(f"  [TPE] {name:34s} best val-F1 = {study.best_value:.5f}  ({n_trials} trials, {time.time()-t0:.0f}s)")
    for t in study.trials: log.append({"model": name, "trial": t.number, "val_f1": t.value, **t.params})
    return study.best_params

# ------------------------------------------------------------------ search spaces (one per model) ----------
def _lr(t): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=t.suggest_float("C", 1e-3, 1e2, log=True)))
def _dt(t): return DecisionTreeClassifier(max_depth=t.suggest_int("max_depth", 3, 30), min_samples_split=t.suggest_int("min_samples_split", 2, 50),
                                          min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 20), criterion=t.suggest_categorical("criterion", ["gini", "entropy"]), random_state=0)
_HID = {"32-16": (32, 16), "64-32": (64, 32), "128-64": (128, 64), "64": (64,), "128-64-32": (128, 64, 32)}
def _mlp(t): return make_pipeline(StandardScaler(), MLPClassifier(_HID[t.suggest_categorical("hidden", list(_HID))], alpha=t.suggest_float("alpha", 1e-6, 1e-1, log=True),
                                  learning_rate_init=t.suggest_float("lr", 1e-4, 1e-2, log=True), activation=t.suggest_categorical("activation", ["relu", "tanh"]),
                                  max_iter=100, early_stopping=True, random_state=0))
def _xgb(t): return xgb.XGBClassifier(n_estimators=400, learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True), max_depth=t.suggest_int("max_depth", 3, 12),
                                      subsample=t.suggest_float("subsample", 0.5, 1.0), colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                                      min_child_weight=t.suggest_float("min_child_weight", 1, 10), reg_lambda=t.suggest_float("reg_lambda", 1e-2, 10, log=True),
                                      gamma=t.suggest_float("gamma", 0, 2), eval_metric="logloss", early_stopping_rounds=30, n_jobs=-1, verbosity=0)
def lgb_space(t): return dict(learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True), num_leaves=t.suggest_int("num_leaves", 8, 128, log=True),
                              subsample=t.suggest_float("subsample", 0.5, 1.0), colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                              min_child_samples=t.suggest_int("min_child_samples", 5, 100), reg_lambda=t.suggest_float("reg_lambda", 1e-2, 10, log=True),
                              reg_alpha=t.suggest_float("reg_alpha", 1e-3, 5, log=True))
D_LGB = dict(learning_rate=LGB_PARAMS["learning_rate"], num_leaves=LGB_PARAMS["num_leaves"], subsample=LGB_PARAMS["subsample"], colsample_bytree=LGB_PARAMS["colsample_bytree"],
             min_child_samples=LGB_PARAMS["min_child_samples"], reg_lambda=LGB_PARAMS["reg_lambda"], reg_alpha=1e-3)   # reg_alpha default 0 ~ lower bound
D_CNN = dict(lr=2e-3, emb=32, filters=64, hidden=32, drop=0.3, kernels="3-5-7")
_KER = {"3-5-7": (3, 5, 7), "2-4-6": (2, 4, 6), "3-5-7-9": (3, 5, 7, 9), "3-5": (3, 5)}

def cnn_from(p, optimizer, epochs):
    return CharCNNClassifier(optimizer=optimizer, lr=p["lr"], epochs=epochs, hidden=p["hidden"], emb=p["emb"], filters=p["filters"], drop=p["drop"], kernels=_KER[p["kernels"]])

def run(ctx, trials=15, cnn_trials=6, cnn_trial_epochs=3):
    """ctx = dict with everything train_hybrid.main already built. Returns the before/after dataframe."""
    R, log, best = ctx["R"], [], {}
    parts, F, y, T, names, probs_before = ctx["parts"], ctx["F"], ctx["y"], ctx["T"], ctx["names"], ctx["probs"]
    from .features import featurize
    ty, turls = T["label"].values, T["url"].tolist()
    feats = lambda urls: featurize(list(urls))[names].values
    Xl = np.vstack([F["A_tr"].values, F["B_tr"].values]); yl = np.concatenate([y["A_tr"], y["B_tr"]])
    Xlv = np.vstack([F["A_val"].values, F["B_val"].values]); ylv = np.concatenate([y["A_val"], y["B_val"]])
    P = {}                                                      # tuned predictors on raw URL lists
    say("\n[TPE] Bayesian optimisation (Tree-structured Parzen Estimator) - tuning on validation data only")

    # ---- lexical baselines -------------------------------------------------------------------------------
    sk = {"LogisticRegression (lexical)": (_lr, {"C": 1.0}), "DecisionTree (lexical)": (_dt, {"max_depth": 8, "min_samples_split": 2, "min_samples_leaf": 1, "criterion": "gini"}),
          "MLP (Adam) (lexical)": (_mlp, {"hidden": "32-16", "alpha": 1e-4, "lr": 1e-3, "activation": "relu"})}
    for n, (mk, d) in sk.items():
        obj = lambda t, mk=mk: vf1(ylv, mk(t).fit(Xl, yl).predict_proba(Xlv)[:, 1])
        best[n] = tpe_search(n, obj, d, trials, log); m = mk(optuna.trial.FixedTrial(best[n])).fit(Xl, yl)
        P[n] = lambda urls, m=m: m.predict_proba(feats(urls))[:, 1]
    def xgb_fit(t): return _xgb(t).fit(Xl, yl, eval_set=[(Xlv, ylv)], verbose=False)
    best["XGBoost (lexical)"] = tpe_search("XGBoost (lexical)", lambda t: vf1(ylv, xgb_fit(t).predict_proba(Xlv)[:, 1]),
                                           {"learning_rate": 0.05, "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1, "reg_lambda": 1.0, "gamma": 0.0}, trials, log)
    mx = xgb_fit(optuna.trial.FixedTrial(best["XGBoost (lexical)"])); P["XGBoost (lexical)"] = lambda urls: mx.predict_proba(feats(urls))[:, 1]
    best["LightGBM (lexical)"] = tpe_search("LightGBM (lexical)", lambda t: vf1(ylv, fit_lgbm(Xl, yl, Xlv, ylv, **lgb_space(t)).predict_proba(Xlv)[:, 1]), D_LGB, trials, log)
    gb_lex = fit_lgbm(Xl, yl, Xlv, ylv, **lgb_space(optuna.trial.FixedTrial(best["LightGBM (lexical)"])))
    P["LightGBM (lexical)"] = lambda urls: gb_lex.predict_proba(feats(urls))[:, 1]

    # ---- stage 1: Char-CNN (each trial = a short training run; the best config is then trained with full epochs) ----
    A_urls, Av_urls = parts["A_tr"]["url"].tolist(), parts["A_val"]["url"].tolist()
    def cnn_obj(t):
        p = dict(lr=t.suggest_float("lr", 3e-4, 1e-2, log=True), emb=t.suggest_categorical("emb", [16, 32, 64]), filters=t.suggest_categorical("filters", [32, 64, 128]),
                 hidden=t.suggest_categorical("hidden", [16, 32, 64]), drop=t.suggest_float("drop", 0.1, 0.5), kernels=t.suggest_categorical("kernels", list(_KER)))
        c = cnn_from(p, ctx["optimizer"], cnn_trial_epochs).fit(A_urls, y["A_tr"], Av_urls, y["A_val"]); return vf1(y["A_val"], c.predict_proba(Av_urls))
    best["Char-CNN only"] = tpe_search("Char-CNN only", cnn_obj, D_CNN, cnn_trials, log)
    say("  [TPE] re-training the best Char-CNN with full epochs ...")
    cnn = cnn_from(best["Char-CNN only"], ctx["optimizer"], ctx["epochs"]).fit(A_urls, y["A_tr"], Av_urls, y["A_val"])
    P["Char-CNN only"] = lambda urls: cnn.predict_proba(list(urls))

    # ---- blend weight (TPE on one parameter) ----
    cv = cnn.predict_proba(Av_urls + parts["B_val"]["url"].tolist()); gv = gb_lex.predict_proba(Xlv)[:, 1]   # order matches Xlv (A_val then B_val)
    best["Blend 0.6 CNN + 0.4 LightGBM"] = tpe_search("Blend 0.6 CNN + 0.4 LightGBM", lambda t: vf1(ylv, (lambda w: w * cv + (1 - w) * gv)(t.suggest_float("w_cnn", 0.0, 1.0))), {"w_cnn": 0.6}, trials, log)
    w = best["Blend 0.6 CNN + 0.4 LightGBM"]["w_cnn"]
    P["Blend 0.6 CNN + 0.4 LightGBM"] = lambda urls: w * cnn.predict_proba(list(urls)) + (1 - w) * gb_lex.predict_proba(feats(urls))[:, 1]

    # ---- stage 2: LightGBM on B using the TUNED CNN ----
    out = {k: cnn.predict_and_embed(parts[k]["url"].tolist()) for k in ["B_tr", "B_val"]}
    By, Bvy = y["B_tr"], y["B_val"]
    Xp = {k: np.hstack([F[k].values, out[k][0][:, None]]) for k in out}
    best["LightGBM (lexical + CNN prob)"] = tpe_search("LightGBM (lexical + CNN prob)", lambda t: vf1(Bvy, fit_lgbm(Xp["B_tr"], By, Xp["B_val"], Bvy, **lgb_space(t)).predict_proba(Xp["B_val"])[:, 1]), D_LGB, trials, log)
    gb_p = fit_lgbm(Xp["B_tr"], By, Xp["B_val"], Bvy, **lgb_space(optuna.trial.FixedTrial(best["LightGBM (lexical + CNN prob)"])))
    P["LightGBM (lexical + CNN prob)"] = lambda urls: gb_p.predict_proba(np.hstack([feats(urls), cnn.predict_proba(list(urls))[:, None]]))[:, 1]
    Xh = {k: HybridModel.build_matrix(F[k].values, *out[k]) for k in out}
    best["HYBRID"] = tpe_search("HYBRID (lexical + CNN prob + embedding)", lambda t: vf1(Bvy, fit_lgbm(Xh["B_tr"], By, Xh["B_val"], Bvy, **lgb_space(t)).predict_proba(Xh["B_val"])[:, 1]), D_LGB, trials, log)
    gb_h = fit_lgbm(Xh["B_tr"], By, Xh["B_val"], Bvy, **lgb_space(optuna.trial.FixedTrial(best["HYBRID"])))
    P["HYBRID CNN->LightGBM (lexical + CNN prob + embedding)"] = HybridModel(cnn, gb_h, names, out["B_tr"][1].shape[1]).predict_proba

    # ---- score tuned models on the SAME test set, build before/after tables ----
    label = {"LogisticRegression (lexical)": "Logistic regression", "DecisionTree (lexical)": "Decision tree", "MLP (Adam) (lexical)": "MLP (Adam)", "XGBoost (lexical)": "XGBoost (lexical)",
             "LightGBM (lexical)": "LightGBM (lexical)", "Char-CNN only": "Char-CNN only", "Blend 0.6 CNN + 0.4 LightGBM": "Blend CNN + LGBM (tuned weight)",
             "LightGBM (lexical + CNN prob)": "LGBM + CNN prob.", "HYBRID CNN->LightGBM (lexical + CNN prob + embedding)": "Hybrid (proposed)"}
    rows, long = [], []
    for n in label:
        b, a = ev.metrics(ty, probs_before[n]), ev.metrics(ty, P[n](turls))
        for tag, m in (("Before TPE", b), ("After TPE", a)): rows.append({"Model": label[n], "Stage": tag, **{h: round(m[k], 4) for k, h in MET}})
        for k, h in MET: long.append({"Model": label[n], "Metric": h, "Before_TPE": b[k], "After_TPE": a[k], "Change": a[k] - b[k]})
    tab = pd.DataFrame(rows); tab.to_csv(f"{R}/tpe_before_after.csv", index=False); pd.DataFrame(long).to_csv(f"{R}/tpe_before_after_long.csv", index=False)
    pd.DataFrame(log).to_csv(f"{R}/tpe_trials.csv", index=False)
    json.dump(best, open(f"{R}/tpe_best_params.json", "w"), indent=2, default=str)
    say("\nTABLE: results on the domain-grouped TEST set, BEFORE vs AFTER TPE optimisation"); say(tab.to_string(index=False))

    # grouped bar chart: F1 and FPR before/after
    fig, ax = plt.subplots(1, 2, figsize=(11, 4)); x = np.arange(len(label)); L = list(label.values())
    for a_, (k, h) in zip(ax, [("f1", "F1"), ("fpr", "FPR")]):
        a_.bar(x - 0.2, tab[tab.Stage == "Before TPE"][h], 0.4, label="before TPE"); a_.bar(x + 0.2, tab[tab.Stage == "After TPE"][h], 0.4, label="after TPE")
        a_.set_xticks(x); a_.set_xticklabels(L, rotation=60, ha="right", fontsize=7); a_.set_title(h); a_.legend(fontsize=7)
        if k == "f1": a_.set_ylim(tab[h].min() - 0.005, 1.0)
    plt.tight_layout(); plt.savefig(f"{R}/tpe_before_after.png", dpi=140); plt.close()
    return tab

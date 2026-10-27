"""Upgraded pipeline (2025-26 techniques):  python -m src.train_hybrid [--quick] [--external data/external.csv]
 domain-grouped split -> Char-CNN (stage 1, data A) -> CNN outputs + 24 lexical features -> LightGBM (stage 2, data B)
 + ablation (lexical only / CNN only / blend / hybrid) + SHAP + robustness + calibration + latency (+ cross-dataset)."""
import argparse, json, os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import calibration_curve
import xgboost as xgb
from . import data_loader as dl
from .features import featurize
from .char_cnn import CharCNNClassifier
from .hybrid import HybridModel, fit_lgbm
from . import evaluate as ev, explain as ex

R = "reports"
def say(m): print(m, flush=True)

def main(a):
    os.makedirs(R, exist_ok=True); os.makedirs("models", exist_ok=True)
    df = dl.load_clean(a.data, sample=a.sample or (6000 if a.quick else None))
    parts = dl.three_way(df)
    A_tr, A_val, B_tr, B_val, T = (parts[k] for k in ["A_tr", "A_val", "B_tr", "B_val", "test"])
    say("[features] extracting 24 lexical features ...")
    F = {k: featurize(v["url"]) for k, v in parts.items()}; names = list(F["test"].columns)
    ytr = {k: v["label"].values for k, v in parts.items()}

    # ---------- stage 1: character-level CNN on data A ----------
    say(f"[stage 1] Char-CNN ({a.optimizer}) on {len(A_tr)} URLs")
    cnn = CharCNNClassifier(optimizer=a.optimizer, epochs=a.epochs or (3 if a.quick else 8)).fit(
        A_tr["url"].tolist(), ytr["A_tr"], A_val["url"].tolist(), ytr["A_val"])
    pd.DataFrame(cnn.history).to_csv(f"{R}/cnn_training.csv", index=False)
    h = pd.DataFrame(cnn.history); plt.figure(figsize=(5, 3.5)); plt.plot(h.epoch, h.train_loss, "o-", label="train"); plt.plot(h.epoch, h.val_loss, "s-", label="validation")
    plt.xlabel("epoch"); plt.ylabel("BCE loss"); plt.legend(); plt.title("Char-CNN training"); plt.tight_layout(); plt.savefig(f"{R}/cnn_training.png", dpi=140); plt.close()

    # ---------- stage 2: LightGBM on data B using CNN outputs (+ lexical features) ----------
    say(f"[stage 2] LightGBM fusion on {len(B_tr)} URLs the CNN has never seen")
    cnn_out = {k: cnn.predict_and_embed(parts[k]["url"].tolist()) for k in ["B_tr", "B_val", "test"]}
    mat = lambda k: HybridModel.build_matrix(F[k].values, *cnn_out[k])
    gb = fit_lgbm(mat("B_tr"), ytr["B_tr"], mat("B_val"), ytr["B_val"])
    hybrid = HybridModel(cnn, gb, names, cnn_out["test"][1].shape[1])
    # ablation: lexical features + CNN probability only (no embedding)
    lp = lambda k: np.hstack([F[k].values, cnn_out[k][0][:, None]])
    gb_p = fit_lgbm(lp("B_tr"), ytr["B_tr"], lp("B_val"), ytr["B_val"])

    # ---------- baselines on lexical features only (trained on A+B = same total data) ----------
    say("[baselines] lexical-feature models on A+B")
    Xl = pd.concat([F["A_tr"], F["B_tr"]]).values; yl = np.concatenate([ytr["A_tr"], ytr["B_tr"]])
    Xlv = pd.concat([F["A_val"], F["B_val"]]).values; ylv = np.concatenate([ytr["A_val"], ytr["B_val"]])
    lex = {"LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
           "DecisionTree": DecisionTreeClassifier(max_depth=8, random_state=0),
           "MLP (Adam)": make_pipeline(StandardScaler(), MLPClassifier((32, 16), max_iter=100, early_stopping=True, random_state=0)),
           "XGBoost": xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", early_stopping_rounds=30, n_jobs=-1, verbosity=0)}
    for n, m in lex.items():
        m.fit(Xl, yl, eval_set=[(Xlv, ylv)], verbose=False) if n == "XGBoost" else m.fit(Xl, yl)
    gb_lex = fit_lgbm(Xl, yl, Xlv, ylv)

    # ---------- predictors on raw URL lists (so robustness / external tests reuse them) ----------
    feats = lambda urls: featurize(list(urls))[names].values
    P = {f"{n} (lexical)": (lambda urls, m=m: m.predict_proba(feats(urls))[:, 1]) for n, m in lex.items()}
    P["LightGBM (lexical)"] = lambda urls: gb_lex.predict_proba(feats(urls))[:, 1]
    P["Char-CNN only"] = lambda urls: cnn.predict_proba(list(urls))
    P["Blend 0.6 CNN + 0.4 LightGBM"] = lambda urls: 0.6 * cnn.predict_proba(list(urls)) + 0.4 * gb_lex.predict_proba(feats(urls))[:, 1]
    def lex_cnnprob(urls):
        urls = list(urls); return gb_p.predict_proba(np.hstack([feats(urls), cnn.predict_proba(urls)[:, None]]))[:, 1]
    P["LightGBM (lexical + CNN prob)"] = lex_cnnprob
    P["HYBRID CNN->LightGBM (lexical + CNN prob + embedding)"] = hybrid.predict_proba

    # ---------- evaluation on the domain-grouped TEST set ----------
    say("[evaluate] domain-grouped test set")
    turls, ty = T["url"].tolist(), T["label"].values; probs = {n: f(turls) for n, f in P.items()}
    res = pd.DataFrame([{"model": n, **ev.metrics(ty, p)} for n, p in probs.items()])
    res.to_csv(f"{R}/hybrid_comparison.csv", index=False)
    say(res[["model", "accuracy", "recall", "f1", "pr_auc", "fpr", "ece"]].round(4).to_string(index=False))

    # cross-dataset test (optional): a second, independent file with columns url,label
    if a.external and os.path.exists(a.external):
        ext = dl.pp.clean(pd.read_csv(a.external)); eu, ey = ext["url"].tolist(), ext["label"].astype(int).values
        er = pd.DataFrame([{"model": n, **ev.metrics(ey, f(eu))} for n, f in P.items()]); er.to_csv(f"{R}/hybrid_external.csv", index=False)
        say("[cross-dataset]"); say(er[["model", "accuracy", "recall", "f1", "fpr"]].round(4).to_string(index=False))

    # ---------- calibration plot ----------
    plt.figure(figsize=(5, 4.2)); plt.plot([0, 1], [0, 1], "k--", lw=1)
    for n in ["LightGBM (lexical)", "Char-CNN only", "HYBRID CNN->LightGBM (lexical + CNN prob + embedding)"]:
        fr, mp = calibration_curve(ty, probs[n], n_bins=10, strategy="quantile"); plt.plot(mp, fr, "o-", label=n.split(" (")[0].replace("HYBRID CNN->LightGBM", "Hybrid"))
    plt.xlabel("predicted probability"); plt.ylabel("actual phishing fraction"); plt.legend(fontsize=7); plt.title("Calibration"); plt.tight_layout()
    plt.savefig(f"{R}/calibration.png", dpi=140); plt.close()

    # ---------- robustness ----------
    say("[robustness] homoglyph / benign path / subdomain padding on phishing URLs")
    keep = ["Char-CNN only", "LightGBM (lexical)", "XGBoost (lexical)", "HYBRID CNN->LightGBM (lexical + CNN prob + embedding)"]
    rb = ev.robustness({k: P[k] for k in keep}, T[T.label == 1]["url"]); rb.to_csv(f"{R}/robustness.csv", index=False)
    say(rb.round(3).to_string(index=False))

    # ---------- explainability ----------
    say("[explain] SHAP (TreeSHAP) + fragment attribution")
    ex.global_importance(hybrid, turls[:1500], path=f"{R}/shap_global.png").to_csv(f"{R}/shap_global.csv")
    ex_rows = []
    for u in T[T.label == 1]["url"].head(4).tolist() + T[T.label == 0]["url"].head(2).tolist():
        fr, base = ex.fragment_attribution(cnn, u)
        ex_rows.append({"url": u, "cnn_prob": round(base, 3), "top_fragments": "; ".join(f"{t} ({d:+.1f})" for t, d in sorted(fr, key=lambda x: -abs(x[1]))[:4] if d)})
    pd.DataFrame(ex_rows).to_csv(f"{R}/fragment_attribution_examples.csv", index=False)

    # ---------- latency + save ----------
    lat = ev.latency(hybrid.predict_proba, turls); say(f"[latency] {lat}")
    hybrid.save("models/hybrid"); say("[saved] models/hybrid/ (char_cnn.pt, lgbm.txt, meta.json)")
    best = res.iloc[-1]
    json.dump({"n_rows": len(df), "split": {k: len(v) for k, v in parts.items()}, "hybrid": {k: float(v) for k, v in best.items() if k != "model"},
               "latency_ms": lat, "cnn_optimizer": a.optimizer, "cnn_epochs_run": len(cnn.history)}, open(f"{R}/hybrid_summary.json", "w"), indent=2, default=float)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/urls.csv"); ap.add_argument("--external", default=None)
    ap.add_argument("--sample", type=int, default=None); ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--optimizer", default="adam", choices=["adam", "rmsprop", "sgd"]); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args())

"""Test the SAVED hybrid model on a new dataset (no retraining).
Put this file in the project root (next to app.py), then run:
    py test_external.py --data data\\external.csv --train-data data\\urls.csv
Label column: 1 = phishing, 0 = legitimate. Text labels (phishing/bad/malicious/legitimate/benign/good) are auto-mapped.
"""
import argparse, json, os
import numpy as np, pandas as pd
from src.hybrid import HybridModel
from src import evaluate as ev
from src.data_loader import registered_domain

URL_COLS = ["url", "URL", "Url", "link", "domain"]
LABEL_COLS = ["label", "Label", "class", "Class", "type", "Type", "status", "Status", "result", "Result"]
POS = {"1", "phishing", "phish", "bad", "malicious", "malware", "defacement", "spam", "yes", "true"}
NEG = {"0", "legitimate", "legit", "benign", "good", "safe", "no", "false"}

def pick(df, names, what):
    for c in names:
        if c in df.columns: return c
    raise SystemExit(f"Could not find the {what} column. Columns found: {list(df.columns)}. Use --{what}-col.")

def main(a):
    df = pd.read_csv(a.data)
    uc = a.url_col or pick(df, URL_COLS, "url"); lc = a.label_col or pick(df, LABEL_COLS, "label")
    df = df[[uc, lc]].rename(columns={uc: "url", lc: "label"}).dropna()
    df["url"] = df["url"].astype(str).str.strip()
    s = df["label"].astype(str).str.strip().str.lower()
    df["label"] = s.map(lambda v: 1 if v in POS else 0 if v in NEG else np.nan)
    bad = df["label"].isna().sum()
    if bad: print(f"[warn] dropped {bad} rows with unrecognised labels"); df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    n0 = len(df); df = df.drop_duplicates("url")
    print(f"[data] {len(df)} URLs ({n0 - len(df)} duplicates removed) | phishing ratio = {df.label.mean():.2f}")

    if a.train_data and os.path.exists(a.train_data):          # optional: remove overlap with the training set
        tr = pd.read_csv(a.train_data)
        seen = set(tr["url"].astype(str).map(registered_domain))
        keep = ~df["url"].map(registered_domain).isin(seen)
        print(f"[overlap] removed {(~keep).sum()} rows whose domain also appears in the training data"); df = df[keep]

    if a.sample and a.sample < len(df): df = df.sample(a.sample, random_state=0)
    model = HybridModel.load(a.model)
    p = np.concatenate([model.predict_proba(df.url.iloc[i:i + 5000].tolist()) for i in range(0, len(df), 5000)])
    y = df.label.values

    m = ev.metrics(y, p, thr=a.threshold)
    print("\n=== Hybrid on external dataset (threshold %.2f) ===" % a.threshold)
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "fpr", "brier", "ece"]: print(f"{k:10s} {m[k]:.4f}")
    print(f"TP={m['TP']} FP={m['FP']} TN={m['TN']} FN={m['FN']}")

    os.makedirs("reports", exist_ok=True)
    # threshold sweep: shows whether the 0.5 cut-off is the problem (common when the data distribution differs)
    sweep = pd.DataFrame([{"threshold": t, **{k: ev.metrics(y, p, t)[k] for k in ["precision", "recall", "f1", "fpr"]}} for t in np.arange(0.1, 0.95, 0.1)])
    sweep.to_csv("reports/external_threshold_sweep.csv", index=False); print("\n", sweep.round(3).to_string(index=False))
    out = df.assign(prob=p, pred=(p >= a.threshold).astype(int))
    out[out.label != out.pred].sort_values("prob").to_csv("reports/external_errors.csv", index=False)
    json.dump({k: float(v) for k, v in m.items()}, open("reports/external_metrics.json", "w"), indent=2)
    print("\n[saved] reports/external_metrics.json, external_threshold_sweep.csv, external_errors.csv (misclassified URLs)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--model", default="models/hybrid")
    ap.add_argument("--url-col"); ap.add_argument("--label-col"); ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--train-data", default=None, help="original training csv, to drop domains already seen in training")
    ap.add_argument("--sample", type=int, default=None)
    main(ap.parse_args())
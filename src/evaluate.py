"""Evaluation: metrics (incl. PR-AUC, FPR, calibration), robustness to URL perturbations, latency."""
import re, time
from urllib.parse import urlparse
import numpy as np, pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score,
                             brier_score_loss, confusion_matrix)

def ece(y, p, bins=10):
    """Expected Calibration Error: average gap between predicted probability and actual frequency."""
    y, p = np.asarray(y), np.asarray(p); edges = np.linspace(0, 1, bins + 1); e = 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e

def metrics(y, p, thr=0.5):
    y = np.asarray(y); pred = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p), "fpr": fp / max(fp + tn, 1), "brier": brier_score_loss(y, p),
            "ece": ece(y, p), "TP": tp, "FP": fp, "TN": tn, "FN": fn}

# ---------- robustness: simple evasion tricks applied to PHISHING URLs ----------
_IP = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
def homoglyph(u):
    """paypal.com -> paypa1.c0m style: swap up to 2 look-alike characters inside the host."""
    p = urlparse(u if "://" in u else "http://" + u); host = p.netloc
    m, out, n = {"o": "0", "l": "1", "i": "1", "e": "3"}, [], 0
    for ch in host:
        if ch in m and n < 2: out.append(m[ch]); n += 1
        else: out.append(ch)
    return u.replace(host, "".join(out), 1) if host else u
def benign_path(u): return u.rstrip("/") + "/blog/news/about"
def subdomain_pad(u):
    p = urlparse(u if "://" in u else "http://" + u)
    return u if _IP.match(p.hostname or "") else u.replace("://", "://docs.blog.", 1)
PERTURBATIONS = {"homoglyph": homoglyph, "benign_path": benign_path, "subdomain_padding": subdomain_pad}

def robustness(predictors, phish_urls, thr=0.5, n=1500):
    """Detection rate (recall) on phishing URLs before vs after each perturbation."""
    urls = list(phish_urls)[:n]; rows = []
    for name, f in predictors.items():
        base = (f(urls) >= thr).mean()
        row = {"model": name, "original_recall": base}
        for pn, pf in PERTURBATIONS.items():
            r = (f([pf(u) for u in urls]) >= thr).mean(); row[pn] = r; row[pn + "_drop"] = base - r
        rows.append(row)
    return pd.DataFrame(rows)

def latency(predict, urls, n=100):
    urls = list(urls)[:n]; predict(urls[:5])                         # warm-up
    t = time.perf_counter(); [predict([u]) for u in urls]; single = (time.perf_counter() - t) / len(urls) * 1000
    t = time.perf_counter(); predict(urls); batch = (time.perf_counter() - t) / len(urls) * 1000
    return {"ms_per_url_single": single, "ms_per_url_batch": batch}

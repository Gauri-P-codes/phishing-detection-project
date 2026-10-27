"""Data loading + DOMAIN-GROUPED splitting.
Why: random splits put URLs from the same website in both train and test, so a model can score well just by
memorising domains. Here every registered domain (e.g. paypal-login.xyz) lives in exactly ONE split."""
from urllib.parse import urlparse
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from . import preprocess as pp
from .features import normalize_url

try:                                    # offline snapshot of the public-suffix list bundled with the package
    import tldextract
    _EXT = tldextract.TLDExtract(suffix_list_urls=())
except Exception:
    _EXT = None
_MULTI = {"co.uk", "co.in", "gov.in", "ac.in", "org.in", "net.in", "edu.in", "com.au", "co.jp", "com.br", "ac.uk", "gov.uk", "org.uk"}

def registered_domain(url: str) -> str:
    u = normalize_url(url)
    host = (urlparse(u if "://" in u else "http://" + u).hostname or "").lower()
    if _EXT is not None:
        r = _EXT(host)
        return f"{r.domain}.{r.suffix}" if r.suffix else (r.domain or host)
    parts = host.split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in _MULTI: return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else host

def load_clean(path, sample=None, seed=42):
    df = pp.clean(pd.read_csv(path)); df["label"] = df["label"].astype(int)
    if sample and sample < len(df): df = df.sample(sample, random_state=seed)
    df["domain"] = df["url"].map(registered_domain)
    return df.reset_index(drop=True)

def group_split(df, frac, seed=42):
    """Split df into (rest, part) where `part` is ~frac of rows and no domain appears in both."""
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    a, b = next(gss.split(df, groups=df["domain"]))
    return df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)

def three_way(df, test=0.2, seed=42):
    """TEST (20%) | stage-1 data A (CNN) | stage-2 data B (LightGBM fusion); each with its own validation part.
    A and B are separate on purpose: the CNN's outputs on rows it never trained on are honest (not over-confident)."""
    dev, test_df = group_split(df, test, seed)
    A, B = group_split(dev, 0.5, seed)
    A_tr, A_val = group_split(A, 0.10, seed); B_tr, B_val = group_split(B, 0.15, seed)
    parts = dict(A_tr=A_tr, A_val=A_val, B_tr=B_tr, B_val=B_val, test=test_df)
    doms = {k: set(v.domain) for k, v in parts.items()}
    ks = list(doms)
    leaks = sum(len(doms[a] & doms[b]) for i, a in enumerate(ks) for b in ks[i + 1:])
    print(f"[split] domain-grouped | " + " ".join(f"{k}={len(v)}" for k, v in parts.items()) + f" | domains shared between splits = {leaks}")
    for k, v in parts.items(): print(f"        {k:6s} phishing ratio = {v.label.mean():.2f}")
    assert leaks == 0
    return parts

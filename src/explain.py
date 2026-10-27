"""Explainability for the hybrid model.
1) Feature level: exact TreeSHAP values from LightGBM (positive = pushes towards PHISHING).
   The 32 CNN-embedding columns are summed into ONE group 'cnn_embedding (character patterns)' to stay readable.
2) Fragment level: occlusion on the CNN - mask one URL fragment (between . / - _ ? = & : @) and see how much the
   CNN's phishing score drops. Highlights words such as 'paypal', 'secure', '.xyz'. The URL is never visited."""
import re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .char_cnn import encode, prep

EMB_GROUP = "cnn_embedding (character patterns)"

def grouped(hm, contrib):
    """contrib: (n, n_features+1) from hm.contributions -> DataFrame with embedding columns merged."""
    c = np.asarray(contrib)[:, :-1]; names = hm.names; keep = [i for i, n in enumerate(names) if not n.startswith("cnn_emb_")]
    df = pd.DataFrame(c[:, keep], columns=[names[i] for i in keep])
    df[EMB_GROUP] = c[:, [i for i, n in enumerate(names) if n.startswith("cnn_emb_")]].sum(1)
    return df

def local_explanation(hm, url, top=8):
    g = grouped(hm, hm.contributions([url])).iloc[0]
    return g.reindex(g.abs().sort_values(ascending=False).index)[:top]

def global_importance(hm, urls, path=None, top=15):
    g = grouped(hm, hm.contributions(list(urls))); imp = g.abs().mean().sort_values()[-top:]
    if path:
        plt.figure(figsize=(6.5, 4.5)); imp.plot.barh(color="#4C72B0"); plt.xlabel("mean |SHAP value| (log-odds)")
        plt.title("Global feature importance - hybrid model"); plt.tight_layout(); plt.savefig(path, dpi=140); plt.close()
    return imp.sort_values(ascending=False)

def fragments(url):
    """Split the (normalised) URL string used by the CNN into [(text, start, end, is_delimiter)]."""
    s = prep(url); out = []
    for m in re.finditer(r"[./\-_?=&:@#]|[^./\-_?=&:@#]+", s): out.append((m.group(), m.start(), m.end(), bool(re.fullmatch(r"[./\-_?=&:@#]", m.group()))))
    return s, out

def fragment_attribution(cnn, url):
    """Returns ([(fragment, delta)], base_prob). delta = drop in the CNN's LOG-ODDS when the fragment is masked
    (positive = this fragment pushes the URL towards PHISHING). Log-odds do not saturate like probabilities."""
    s, frs = fragments(url); codes = encode([url]); base = float(cnn.logit_from_codes(codes)[0])
    batch = []
    for _, a, b, delim in frs:
        c = codes.copy()
        if not delim: c[0, a:b] = 1                                   # 1 = 'unknown' character
        batch.append(c[0])
    z = cnn.logit_from_codes(np.array(batch))
    return [(t, 0.0 if d else float(base - zi)) for (t, _, _, d), zi in zip(frs, z)], float(1 / (1 + np.exp(-base)))

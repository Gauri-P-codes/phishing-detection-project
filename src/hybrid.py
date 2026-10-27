"""Sequential hybrid (CNN -> LightGBM):
   URL --> Char-CNN --> [cnn_prob, 32-d embedding]  +  24 lexical features  --> LightGBM --> phishing probability.
The CNN is trained on data A; LightGBM is trained on data B (rows the CNN has never seen)."""
import json, os
import numpy as np, pandas as pd, lightgbm as lgb
from .features import featurize
from .char_cnn import CharCNNClassifier

LGB_PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, min_child_samples=20, reg_lambda=1.0, random_state=0, verbose=-1, n_jobs=-1)

def fit_lgbm(X, y, Xv, yv, **over):
    m = lgb.LGBMClassifier(**{**LGB_PARAMS, **over})
    m.fit(X, y, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(30, verbose=False)])
    return m

class HybridModel:
    def __init__(self, cnn, booster, lex_names, emb_dim):
        self.cnn, self.booster, self.lex_names, self.emb_dim = cnn, booster, list(lex_names), emb_dim
        self.names = self.lex_names + ["cnn_prob"] + [f"cnn_emb_{i}" for i in range(emb_dim)]
    @staticmethod
    def build_matrix(F, p, E): return np.hstack([np.asarray(F), p[:, None], E])
    def matrix(self, urls):
        urls = list(urls); F = featurize(urls)[self.lex_names]; p, E = self.cnn.predict_and_embed(urls)
        return self.build_matrix(F.values, p, E)
    def predict_proba(self, urls):
        X = self.matrix(urls)
        return self.booster.predict(X) if isinstance(self.booster, lgb.Booster) else self.booster.predict_proba(X)[:, 1]
    def contributions(self, urls):
        """Exact TreeSHAP values (log-odds) from LightGBM: shape (n, n_features + 1); last column = bias."""
        b = self.booster if isinstance(self.booster, lgb.Booster) else self.booster.booster_
        return b.predict(self.matrix(urls), pred_contrib=True)
    def save(self, d):
        os.makedirs(d, exist_ok=True); self.cnn.save(f"{d}/char_cnn.pt")
        b = self.booster if isinstance(self.booster, lgb.Booster) else self.booster.booster_
        b.save_model(f"{d}/lgbm.txt")
        json.dump({"lex_names": self.lex_names, "emb_dim": self.emb_dim}, open(f"{d}/meta.json", "w"))
    @classmethod
    def load(cls, d):
        meta = json.load(open(f"{d}/meta.json"))
        return cls(CharCNNClassifier.load(f"{d}/char_cnn.pt"), lgb.Booster(model_file=f"{d}/lgbm.txt"), meta["lex_names"], meta["emb_dim"])

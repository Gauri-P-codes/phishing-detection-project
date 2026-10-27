"""Neural-network part: CHARACTER-LEVEL CNN on the raw URL string (no hand-made features).
Embedding -> 3 parallel 1-D convolutions (kernel 3/5/7) -> global max-pool -> dense -> output.
Learns patterns such as '-secure', 'paypa1', '.xyz', '@' by itself. Trained with Adam (SGD / RMSprop selectable),
dropout and early stopping. The 32-d dense layer is later used as an EMBEDDING for LightGBM."""
import copy, time
import numpy as np, torch, torch.nn as nn
from .features import normalize_url

CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-._~:/?#[]@!$&'()*+,;=%"
STOI = {c: i + 2 for i, c in enumerate(CHARS)}          # 0 = padding, 1 = unknown
MAX_LEN = 128

def prep(url): return normalize_url(url).lower()[:MAX_LEN]

def encode(urls, max_len=MAX_LEN):
    out = np.zeros((len(urls), max_len), dtype=np.int64)
    for i, u in enumerate(urls):
        s = prep(u); out[i, :len(s)] = [STOI.get(c, 1) for c in s]
    return out

class CharCNN(nn.Module):
    def __init__(self, vocab=len(CHARS) + 2, emb=32, filters=64, kernels=(3, 5, 7), hidden=32, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb, filters, k, padding=k // 2) for k in kernels])
        self.drop = nn.Dropout(drop); self.fc = nn.Linear(filters * len(kernels), hidden); self.out = nn.Linear(hidden, 1)
    def embed(self, x):
        e = self.emb(x).transpose(1, 2)
        h = torch.cat([torch.relu(c(e)).max(2)[0] for c in self.convs], 1)
        return torch.relu(self.fc(self.drop(h)))
    def forward(self, x): return self.out(self.drop(self.embed(x))).squeeze(1)

class CharCNNClassifier:
    def __init__(self, hidden=32, optimizer="adam", lr=2e-3, batch=256, epochs=8, patience=2, seed=0, **kw):
        torch.manual_seed(seed); np.random.seed(seed)
        self.cfg = dict(hidden=hidden, **kw); self.net = CharCNN(hidden=hidden, **kw)
        self.opt_name, self.lr, self.batch, self.epochs, self.patience = optimizer, lr, batch, epochs, patience
        self.history = []
    def _opt(self):
        p = self.net.parameters()
        return {"adam": lambda: torch.optim.Adam(p, lr=self.lr, weight_decay=1e-5),
                "rmsprop": lambda: torch.optim.RMSprop(p, lr=self.lr),
                "sgd": lambda: torch.optim.SGD(p, lr=self.lr * 10, momentum=0.9)}[self.opt_name]()
    def fit(self, urls, y, val_urls, val_y):
        X, Y = torch.tensor(encode(urls)), torch.tensor(np.asarray(y), dtype=torch.float32)
        Xv, Yv = torch.tensor(encode(val_urls)), torch.tensor(np.asarray(val_y), dtype=torch.float32)
        opt, lossf = self._opt(), nn.BCEWithLogitsLoss(); best, best_state, bad = 1e9, None, 0
        for ep in range(self.epochs):
            t0 = time.time(); self.net.train(); perm = torch.randperm(len(X)); tot = 0
            for i in range(0, len(X), self.batch):
                j = perm[i:i + self.batch]; opt.zero_grad()
                loss = lossf(self.net(X[j]), Y[j]); loss.backward(); opt.step(); tot += loss.item() * len(j)
            self.net.eval()
            with torch.no_grad():
                lv = lossf(self.net(Xv), Yv).item(); acc = ((self.net(Xv) > 0).float() == Yv).float().mean().item()
            self.history.append({"epoch": ep + 1, "train_loss": tot / len(X), "val_loss": lv, "val_acc": acc})
            print(f"  [CNN/{self.opt_name}] epoch {ep+1}/{self.epochs}  train_loss={tot/len(X):.4f}  val_loss={lv:.4f}  val_acc={acc:.4f}  ({time.time()-t0:.0f}s)", flush=True)
            if lv < best - 1e-4: best, best_state, bad = lv, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience: print("  early stopping"); break
        if best_state: self.net.load_state_dict(best_state)
        self.net.eval(); return self
    @torch.no_grad()
    def predict_and_embed(self, urls, bs=1024):
        self.net.eval(); P, E = [], []
        for i in range(0, len(urls), bs):
            x = torch.tensor(encode(urls[i:i + bs])); e = self.net.embed(x)
            P.append(torch.sigmoid(self.net.out(e).squeeze(1)).numpy()); E.append(e.numpy())
        return np.concatenate(P), np.vstack(E)
    def predict_proba(self, urls): return self.predict_and_embed(list(urls))[0]
    @torch.no_grad()
    def logit_from_codes(self, codes):
        return self.net(torch.tensor(codes)).numpy()
    @torch.no_grad()
    def proba_from_codes(self, codes):
        return torch.sigmoid(self.net(torch.tensor(codes))).numpy()
    def save(self, path): torch.save({"state": self.net.state_dict(), "cfg": self.cfg}, path)
    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu"); o = cls(**d["cfg"]); o.net.load_state_dict(d["state"]); o.net.eval(); return o

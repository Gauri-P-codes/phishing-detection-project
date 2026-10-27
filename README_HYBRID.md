# Upgrade: Char-CNN -> LightGBM hybrid (2025-26 techniques)

## What was added (nothing was removed)
| File | Purpose |
|---|---|
| `src/data_loader.py` | Domain-grouped split: a registered domain never appears in two splits (no leakage). 3-way: TEST / A (CNN) / B (LightGBM) |
| `src/char_cnn.py` | Character-level CNN on the raw URL (PyTorch, CPU-friendly; Adam / RMSprop / SGD, dropout, early stopping) |
| `src/hybrid.py` | Sequential fusion: CNN probability + 32-d embedding + 24 lexical features -> LightGBM |
| `src/evaluate.py` | F1, recall, PR-AUC, FPR, Brier, ECE, robustness (homoglyph, benign path, subdomain padding), latency |
| `src/explain.py` | TreeSHAP (global + per URL) and CNN fragment attribution (which URL parts look suspicious) |
| `src/train_hybrid.py` | Runs everything and writes the result files in `reports/` |
| `src/features.py` | Updated: shared `normalize_url()` (the "www" fix) used by features AND the CNN |
| `app.py` | Updated: probability + SHAP bar chart + highlighted URL fragments (falls back to the old model if no hybrid exists) |

`train.py`, `optimizers.py`, `feature_search.py`, `unsupervised.py`, `trie.py` stay as supporting studies.

## Run
```powershell
py -m pip install -r requirements.txt       # installs torch (CPU), lightgbm, xgboost, tldextract
py -u -m src.train_hybrid                   # ~5-15 min on a laptop for 100K rows
py -u -m src.train_hybrid --external data\external.csv     # + cross-dataset test (optional)
py -m streamlit run app.py
```
Useful options: `--quick` (small test run), `--sample 50000`, `--epochs 6`, `--optimizer rmsprop` (compare Adam / RMSprop / SGD on the CNN).

## Outputs in `reports/`
`hybrid_comparison.csv` (the ablation table), `hybrid_external.csv`, `robustness.csv`, `calibration.png`, `cnn_training.png/csv`,
`shap_global.png/csv`, `fragment_attribution_examples.csv`, `hybrid_summary.json` (incl. latency).

## Ablation rows (what each one proves)
LogReg / DecisionTree / MLP / XGBoost / LightGBM on the 24 lexical features -> strong classical baselines.
Char-CNN only -> what the neural network learns from raw text alone.
Blend 0.6 CNN + 0.4 LightGBM -> simple ensemble (arXiv:2512.16717 style).
LightGBM (lexical + CNN prob) / HYBRID (+ embedding) -> sequential fusion (JAIC Oct 2026 style).
Report the table honestly: if the hybrid does not beat LightGBM-lexical, say so and discuss why (the dataset is easy).

## Cross-dataset test file
Create `data\external.csv` with columns `url,label` (1 = phishing, 0 = legitimate) from a source other than PhiUSIIL
(e.g. a phishing feed + a top-sites list). Use it ONLY for testing - never for training.

## Notes
* The CNN is trained on split A, LightGBM on split B (rows the CNN never saw) - otherwise the CNN's outputs are over-confident.
* The "SHAP" values are LightGBM's exact TreeSHAP (`pred_contrib=True`). The 32 embedding columns are grouped into one bar.
* Dockerfile still trains the classic model (small image). Add torch to it only if you want the hybrid inside Docker.

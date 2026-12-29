import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

y = (pd.read_csv("train.csv")["attrition"] == "Yes").astype(int).values

models = {
    "xgb_te_v2": ("oof_xgb_te_v2.npy",   "test_xgb_te_v2.npy"),
    "cb_te":     ("oof_catboost_te.npy", "test_catboost_te.npy"),
    "xgb_te":    ("oof_xgb_te.npy",      "test_xgb_te.npy"),
    "xgb_d2":    ("oof_xgb_d2.npy",      "test_xgb_d2.npy"),
    "xgb_d3":    ("oof_xgb_d3.npy",      "test_xgb_d3.npy"),
    "lgbm_l3":   ("oof_lgbm_l3.npy",     "test_lgbm_l3.npy"),
    "xgb_d4":    ("oof_xgb.npy",         "test_xgb.npy"),
    "lgbm_te":   ("oof_lgbm_te.npy",     "test_lgbm_te.npy"),
    "cb_d4":     ("oof_catboost_d4.npy", "test_catboost_d4.npy"),
    "lr_stair":  ("oof_lr_stair.npy",    "test_lr_stair.npy"),
    "mlp":       ("oof_mlp.npy",         "test_mlp.npy"),
}

oof_list, tst_list = [], []
print("--- Все 11 моделей (OOF ROC-AUC) ---")
for name, (of, tf) in models.items():
    o = np.load(of)
    t = np.load(tf)
    print(f"{name:10s}: {roc_auc_score(y, o):.5f}")
    oof_list.append(logit(np.clip(o, 1e-6, 1 - 1e-6)))
    tst_list.append(logit(np.clip(t, 1e-6, 1 - 1e-6)))

X_meta = np.column_stack(oof_list)
X_meta_tst = np.column_stack(tst_list)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
meta_oof = np.zeros(len(y))
meta_tst = np.zeros(len(X_meta_tst))

for tr_idx, val_idx in cv.split(X_meta, y):
    meta = LogisticRegression(C=0.05, max_iter=1000)
    meta.fit(X_meta[tr_idx], y[tr_idx])
    meta_oof[val_idx] = meta.predict_proba(X_meta[val_idx])[:, 1]
    meta_tst += meta.predict_proba(X_meta_tst)[:, 1] / 5

print(f"\nMEGA-STACKING OOF ROC-AUC: {roc_auc_score(y, meta_oof):.5f}  (было: 0.83669)")

meta.fit(X_meta, y)
print("\nВеса мета-модели:")
for name, w in zip(models.keys(), meta.coef_[0]):
    print(f"  {name:10s}: {w:+.3f}")

pd.DataFrame({
    "id": pd.read_csv("test.csv")["id"],
    "attrition": meta_tst,
}).to_csv("submission_stacking_v2.csv", index=False)
print("\nSaved submission_stacking_v2.csv!")
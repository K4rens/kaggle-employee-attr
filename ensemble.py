import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

y = (pd.read_csv("train.csv")["attrition"] == "Yes").astype(int)

oof = {
    "xgb_te":  np.load("oof_xgb_te.npy"),
    "xgb_d2":  np.load("oof_xgb_d2.npy"),
    "xgb_d3":  np.load("oof_xgb_d3.npy"),
    "xgb_d4":  np.load("oof_xgb.npy"),
    "cb_d4":   np.load("oof_catboost_d4.npy"),
    "lgbm_te": np.load("oof_lgbm_te.npy"),
}
tst = {
    "xgb_te":  np.load("test_xgb_te.npy"),
    "xgb_d2":  np.load("test_xgb_d2.npy"),
    "xgb_d3":  np.load("test_xgb_d3.npy"),
    "xgb_d4":  np.load("test_xgb.npy"),
    "cb_d4":   np.load("test_catboost_d4.npy"),
    "lgbm_te": np.load("test_lgbm_te.npy"),
}

for name, preds in oof.items():
    print(f"{name:8s}: {roc_auc_score(y, preds):.5f}")

candidates = [
    {"xgb_te": 0.60, "xgb_d2": 0.05, "xgb_d3": 0.10, "xgb_d4": 0.00, "cb_d4": 0.25, "lgbm_te": 0.00},
    {"xgb_te": 0.50, "xgb_d2": 0.00, "xgb_d3": 0.05, "xgb_d4": 0.00, "cb_d4": 0.25, "lgbm_te": 0.20},
    {"xgb_te": 0.45, "xgb_d2": 0.05, "xgb_d3": 0.10, "xgb_d4": 0.00, "cb_d4": 0.20, "lgbm_te": 0.20},
    {"xgb_te": 0.40, "xgb_d2": 0.00, "xgb_d3": 0.10, "xgb_d4": 0.00, "cb_d4": 0.25, "lgbm_te": 0.25},
    {"xgb_te": 0.45, "xgb_d2": 0.00, "xgb_d3": 0.00, "xgb_d4": 0.00, "cb_d4": 0.25, "lgbm_te": 0.30},
    {"xgb_te": 0.55, "xgb_d2": 0.00, "xgb_d3": 0.00, "xgb_d4": 0.00, "cb_d4": 0.25, "lgbm_te": 0.20},
]

best_score, best_w = 0, None
print("\n--- Сравнение блендов ---")
for w in candidates:
    s = roc_auc_score(y, sum(w[k] * oof[k] for k in w))
    print(f"{s:.5f}  |  {w}")
    if s > best_score:
        best_score, best_w = s, w

print(f"\nЛУЧШИЙ OOF: {best_score:.5f}  (было: 0.83658)")
print("веса:", best_w)

blend_test = sum(best_w[k] * tst[k] for k in best_w)
pd.DataFrame({
    "id": pd.read_csv("test.csv")["id"],
    "attrition": blend_test,
}).to_csv("submission_ensemble_v3.csv", index=False)
print("Saved submission_ensemble_v3.csv!")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

y = (pd.read_csv("train.csv")["attrition"] == "Yes").astype(int)

oof = {
    "xgb_d2": np.load("oof_xgb_d2.npy"),
    "xgb_d3": np.load("oof_xgb_d3.npy"),
    "xgb_d4": np.load("oof_xgb.npy"),
    "cb_d4":  np.load("oof_catboost_d4.npy"),
    "lgbm":   np.load("oof_lgbm.npy"),
}
tst = {
    "xgb_d2": np.load("test_xgb_d2.npy"),
    "xgb_d3": np.load("test_xgb_d3.npy"),
    "xgb_d4": np.load("test_xgb.npy"),
    "cb_d4":  np.load("test_catboost_d4.npy"),
    "lgbm":   np.load("test_lgbm.npy"),
}

for name, preds in oof.items():
    print(f"{name:8s}: {roc_auc_score(y, preds):.5f}")

candidates = [
    {"xgb_d2": 0.45, "xgb_d3": 0.45, "xgb_d4": 0.10, "cb_d4": 0.00, "lgbm": 0.00},
    {"xgb_d2": 0.35, "xgb_d3": 0.35, "xgb_d4": 0.10, "cb_d4": 0.20, "lgbm": 0.00},
    {"xgb_d2": 0.30, "xgb_d3": 0.30, "xgb_d4": 0.10, "cb_d4": 0.30, "lgbm": 0.00},
    {"xgb_d2": 0.25, "xgb_d3": 0.25, "xgb_d4": 0.10, "cb_d4": 0.40, "lgbm": 0.00},
    {"xgb_d2": 0.25, "xgb_d3": 0.25, "xgb_d4": 0.05, "cb_d4": 0.35, "lgbm": 0.10},
    {"xgb_d2": 0.30, "xgb_d3": 0.30, "xgb_d4": 0.05, "cb_d4": 0.25, "lgbm": 0.10},
]

best_score = 0
best_w = None
print("\n--- Сравнение блендов ---")
for w in candidates:
    blend_oof = sum(w[k] * oof[k] for k in w)
    score = roc_auc_score(y, blend_oof)
    print(f"{score:.5f}  |  {w}")
    if score > best_score:
        best_score = score
        best_w = w

print(f"\nЛУЧШИЙ OOF: {best_score:.5f}  |  веса: {best_w}")

blend_test = sum(best_w[k] * tst[k] for k in best_w)
pd.DataFrame({
    "id": pd.read_csv("test.csv")["id"],
    "attrition": blend_test,
}).to_csv("submission_ensemble.csv", index=False)
print("Saved submission_ensemble.csv!")
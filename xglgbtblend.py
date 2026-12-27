import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

y = (pd.read_csv("train.csv")["attrition"] == "Yes").astype(int)
oof_xgb = np.load("oof_xgb.npy")
oof_lgb = np.load("oof_lgbm.npy")

print(f"XGB  OOF: {roc_auc_score(y, oof_xgb):.5f}")
print(f"LGBM OOF: {roc_auc_score(y, oof_lgb):.5f}")

for w in [0.0, 0.2, 0.3, 0.5, 0.7, 0.8, 1.0]:
    print(f"w_xgb={w:.1f} -> OOF AUC: {roc_auc_score(y, w * oof_xgb + (1 - w) * oof_lgb):.5f}")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

y = (pd.read_csv("train.csv")["attrition"] == "Yes").astype(int)

oof_d2 = np.load("oof_xgb_d2.npy")
oof_d3 = np.load("oof_xgb_d3.npy")
oof_d4 = np.load("oof_xgb.npy")

blend_oof = 0.45 * oof_d2 + 0.45 * oof_d3 + 0.10 * oof_d4
print(f"Blend OOF ROC-AUC: {roc_auc_score(y, blend_oof):.5f}")

test_d2 = np.load("test_xgb_d2.npy")
test_d3 = np.load("test_xgb_d3.npy")
test_d4 = np.load("test_xgb.npy")

blend_test = 0.45 * test_d2 + 0.45 * test_d3 + 0.10 * test_d4
pd.DataFrame({
    "id": pd.read_csv("test.csv")["id"],
    "attrition": blend_test,
}).to_csv("submission_blend_xgb.csv", index=False)
print("Saved submission_blend_xgb.csv!")
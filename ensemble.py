import numpy as np
import pandas as pd

tst_ens = (
    0.60 * np.load("test_xgb_te.npy")
    + 0.10 * np.load("test_xgb_d3.npy")
    + 0.05 * np.load("test_xgb_d2.npy")
    + 0.25 * np.load("test_catboost_d4.npy")
)
tst_mlp = np.load("test_mlp.npy")

final_test = 0.92 * tst_ens + 0.08 * tst_mlp
pd.DataFrame({
    "id": pd.read_csv("test.csv")["id"],
    "attrition": final_test,
}).to_csv("submission_ensemble_v4.csv", index=False)
print("Saved submission_ensemble_v4.csv!")
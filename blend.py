import pandas as pd
from sklearn.metrics import roc_auc_score

cb = pd.read_csv("submission_catboost.csv")
lgb = pd.read_csv("submission_lgbm2.csv")

blend = pd.DataFrame({
    "id": cb["id"],
    "attrition": 0.55 * cb["attrition"] + 0.45 * lgb["attrition"],
})
blend.to_csv("submission_blend_2.csv", index=False)
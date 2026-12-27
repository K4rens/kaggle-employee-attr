import pandas as pd

cb = pd.read_csv("submission_catboost.csv")
lgb = pd.read_csv("submission_lgbm.csv")

blend = pd.DataFrame({
    "id": cb["id"],
    "attrition": 0.7 * cb["attrition"] + 0.3 * lgb["attrition"],
})
blend.to_csv("submission_blend_2.csv", index=False)
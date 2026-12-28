import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from sklearn.preprocessing import TargetEncoder

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

X = train.drop(columns=["id", "attrition"])
X_test = test.drop(columns=["id"])
y = (train["attrition"] == "Yes").astype(int)

X["uses_ai_tools_at_work"] = X["uses_ai_tools_at_work"].astype(int)
X_test["uses_ai_tools_at_work"] = X_test["uses_ai_tools_at_work"].astype(int)

cat_cols = X.select_dtypes(include="object").columns.tolist()
for col in cat_cols:
    X[col] = X[col].astype("category")
    X_test[col] = X_test[col].astype("category")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(X))
test_preds = np.zeros(len(X_test))

for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y), 1):
    X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
    te = TargetEncoder(target_type="binary", cv=5, smooth="auto", random_state=42)
    X_tr_te = te.fit_transform(X_tr, y_tr) 
    X_val_te = te.transform(X_val)                
    X_test_te = te.transform(X_test)  

    te_cols = [f"{c}_te" for c in X.columns]
    X_tr_full = pd.concat([X_tr.reset_index(drop=True), pd.DataFrame(X_tr_te, columns=te_cols)], axis=1)
    X_val_full = pd.concat([X_val.reset_index(drop=True), pd.DataFrame(X_val_te, columns=te_cols)], axis=1)
    X_test_full = pd.concat([X_test.reset_index(drop=True), pd.DataFrame(X_test_te, columns=te_cols)], axis=1) 

    model = XGBClassifier(
        n_estimators=8000,
        learning_rate=0.02,
        max_depth=3,
        min_child_weight=100,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=10.0,
        tree_method="hist",
        enable_categorical=True,
        eval_metric="auc",
        early_stopping_rounds=150,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
    X_tr_full, y_tr,
    eval_set=[(X_val_full, y_val)],
    verbose=200,
)

    oof[val_idx] = model.predict_proba(X_val_full)[:, 1]
    test_preds += model.predict_proba(X_test_full)[:, 1] / 5
    print(f"Fold {fold} ROC-AUC: {roc_auc_score(y_val, oof[val_idx]):.5f}")

oof_auc = roc_auc_score(y, oof)
print(f"\nXGBoost TE OOF ROC-AUC: {oof_auc:.5f}  (было XGB d3: 0.83620)")

np.save("oof_xgb_te.npy", oof)
np.save("test_xgb_te.npy", test_preds) 

sub = pd.DataFrame({
    "id": test["id"],
    "attrition": test_preds,
})
sub.to_csv("submission_xgb_te.csv", index=False)
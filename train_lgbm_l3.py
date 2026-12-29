import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

X = train.drop(columns=["id", "attrition"])
X_test = test.drop(columns=["id"])
y = (train["attrition"] == "Yes").astype(int)

X["uses_ai_tools_at_work"] = X["uses_ai_tools_at_work"].astype(int)
X_test["uses_ai_tools_at_work"] = X_test["uses_ai_tools_at_work"].astype(int)

orig_cols = X.columns.tolist()
cat_cols = X.select_dtypes(include="object").columns.tolist()
float_cols = X.select_dtypes(include="float64").columns.tolist()

floor_cols = []
for c in float_cols:
    fc = f"{c}_floor"
    X[fc] = np.floor(X[c]).astype(int).astype(str)
    X_test[fc] = np.floor(X_test[c]).astype(int).astype(str)
    X[f"{c}_frac"] = np.round(X[c] - np.floor(X[c]), 4)
    X[f"{c}_is_int"] = np.isclose(X[c] % 1, 0, atol=1e-6).astype(int)
    X_test[f"{c}_frac"] = np.round(X_test[c] - np.floor(X_test[c]), 4)
    X_test[f"{c}_is_int"] = np.isclose(X_test[c] % 1, 0, atol=1e-6).astype(int)
    floor_cols.append(fc)

for col in cat_cols + floor_cols:
    X[col] = X[col].astype("category")
    X_test[col] = X_test[col].astype("category")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(X))
test_preds = np.zeros(len(X_test))

for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y), 1):
    X_tr, y_tr = X.iloc[tr_idx].reset_index(drop=True), y.iloc[tr_idx]
    X_val, y_val = X.iloc[val_idx].reset_index(drop=True), y.iloc[val_idx]
    X_tst = X_test.reset_index(drop=True)

    te = TargetEncoder(
        target_type="binary",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        smooth="auto",
    )
    tr_te = te.fit_transform(X_tr[orig_cols], y_tr)
    val_te = te.transform(X_val[orig_cols])
    tst_te = te.transform(X_tst[orig_cols])

    te_cols = [f"{c}_te" for c in orig_cols]
    X_tr_full = pd.concat([X_tr, pd.DataFrame(tr_te, columns=te_cols)], axis=1)
    X_val_full = pd.concat([X_val, pd.DataFrame(val_te, columns=te_cols)], axis=1)
    X_tst_full = pd.concat([X_tst, pd.DataFrame(tst_te, columns=te_cols)], axis=1)

    model = LGBMClassifier(
        n_estimators=10000,
        learning_rate=0.04,
        num_leaves=3,           
        min_child_samples=100,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=10.0,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
        X_tr_full, y_tr,
        eval_set=[(X_val_full, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(200), lgb.log_evaluation(1000)],
    )

    oof[val_idx] = model.predict_proba(X_val_full)[:, 1]
    test_preds += model.predict_proba(X_tst_full)[:, 1] / 5
    print(f"Fold {fold} ROC-AUC: {roc_auc_score(y_val, oof[val_idx]):.5f}")

print(f"\nLGBM num_leaves=3 + TE + floor OOF ROC-AUC: {roc_auc_score(y, oof):.5f}  (было LGBM TE: 0.83600)")

np.save("oof_lgbm_l3.npy", oof)
np.save("test_lgbm_l3.npy", test_preds)
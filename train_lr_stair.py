import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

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
    X[f"{c}_is_int"] = np.isclose(X[c] % 1, 0, atol=1e-6).astype(int)
    X_test[f"{c}_is_int"] = np.isclose(X_test[c] % 1, 0, atol=1e-6).astype(int)
    floor_cols.append(fc)

num_cols = [c for c in X.columns if c not in cat_cols and c not in floor_cols]
ohe_cols = cat_cols + floor_cols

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
    te_scaler = StandardScaler()
    tr_te = te_scaler.fit_transform(te.fit_transform(X_tr[orig_cols], y_tr))
    val_te = te_scaler.transform(te.transform(X_val[orig_cols]))
    tst_te = te_scaler.transform(te.transform(X_tst[orig_cols]))

    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ohe_cols),
    ])
    from scipy.sparse import hstack
    X_tr_mat = hstack([prep.fit_transform(X_tr), tr_te])
    X_val_mat = hstack([prep.transform(X_val), val_te])
    X_tst_mat = hstack([prep.transform(X_tst), tst_te])

    model = LogisticRegression(C=0.1, max_iter=500)
    model.fit(X_tr_mat, y_tr)

    oof[val_idx] = model.predict_proba(X_val_mat)[:, 1]
    test_preds += model.predict_proba(X_tst_mat)[:, 1] / 5
    print(f"Fold {fold} ROC-AUC: {roc_auc_score(y_val, oof[val_idx]):.5f}")

print(f"\nStaircase LogReg + TE OOF ROC-AUC: {roc_auc_score(y, oof):.5f}  (было LogReg: 0.83105)")

np.save("oof_lr_stair.npy", oof)
np.save("test_lr_stair.npy", test_preds)
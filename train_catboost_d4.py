import pandas as pd
from catboost import CatBoostClassifier
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

X = train.drop(columns=['id', 'attrition'])
X_test = test.drop(columns=['id'])

y = (train['attrition'] == 'Yes').astype(int)

X['uses_ai_tools_at_work'] = X['uses_ai_tools_at_work'].astype(int)
X_test['uses_ai_tools_at_work'] = X_test['uses_ai_tools_at_work'].astype(int)
cat_cols = X.select_dtypes(include='object').columns.tolist()
num_cols = X.select_dtypes(exclude='object').columns.tolist()

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof = np.zeros(len(X))
test_preds = np.zeros(len(X_test))

for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y), 1):

    X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

    model = CatBoostClassifier(
        iterations=2000,
        learning_rate=0.05,
        depth=4,
        eval_metric="Logloss",
        random_seed=42,
        early_stopping_rounds=100,
        l2_leaf_reg=10.0,
        verbose=200,
        metric_period=50,  
    thread_count=-1,
    )
    model.fit(X_tr, y_tr, cat_features=cat_cols, eval_set=(X_val, y_val))
    oof[val_idx] = model.predict_proba(X_val)[:, 1]
    test_preds += model.predict_proba(X_test)[:, 1] / 5

    fold_auc = roc_auc_score(y_val, oof[val_idx])
    print(f"Fold {fold} ROC-AUC: {fold_auc:.5f}")

print(f"{roc_auc_score(y, oof):.5f}) ROC AUC")

sub = pd.DataFrame({
    "id": test["id"],
    "attrition": test_preds,
})

sub.to_csv('submission_catboost_d4.csv', index=False)

np.save("oof_catboost_d4.npy", oof)
np.save("test_catboost_d4.npy", test_preds)
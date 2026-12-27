import lightgbm as lgb
from lightgbm import LGBMClassifier
import pandas as pd 
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

X = train.drop(columns=['id', 'attrition'])
X_test = test.drop(columns=['id'])

y = (train['attrition'] == 'Yes').astype(int)
def add_features(df):
    df = df.copy()
    df["burnout_x_overtime"] = df["burnout_score"] * df["overtime_hours_per_week"]
    df["burnout_minus_support"] = df["burnout_score"] - df["manager_support_score"]
    df["ai_risk_no_tools"] = df["perceived_ai_job_risk"] * (1 - df["uses_ai_tools_at_work"])
    df["promo_gap_ratio"] = df["years_since_promotion"] / (df["years_at_company"] + 1)
    df["income_per_exp"] = df["monthly_income"] / (df["total_working_years"] + 1)
    return df
X['uses_ai_tools_at_work'] = X['uses_ai_tools_at_work'].astype(int)
X_test['uses_ai_tools_at_work'] = X_test['uses_ai_tools_at_work'].astype(int)
cat_cols = X.select_dtypes(include='object').columns.tolist()
num_cols = X.select_dtypes(exclude='object').columns.tolist()
X = add_features(X)
X_test = add_features(X_test)


for col in cat_cols:
    X[col] = X[col].astype('category')
    X_test[col] = X_test[col].astype('category')


    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))


for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y), 1):
    X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

    model = LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    model.fit(
        X_tr, y_tr, eval_set = [(X_val, y_val)], eval_metric='auc', callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)]
    )
    oof[val_idx] = model.predict_proba(X_val)[:, 1]
    test_preds += model.predict_proba(X_test)[:, 1] / 5
    
    fold_auc = roc_auc_score(y_val, oof[val_idx])
    print(f"Fold {fold} ROC-AUC: {fold_auc:.5f}")
print(f'OOF ROC-AUC: {roc_auc_score(y, oof)}')
np.save('oof_lgbm_fe.npy', oof)
np.save('test_lgbm_fe.npy', test_preds)

sub = pd.DataFrame({
    "id": test["id"],
    "attrition": test_preds,
})
sub.to_csv("submission_lgbm_fe.csv", index=False)


imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 10 features:\n", imp.head(10))
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

test = pd.read_csv('test.csv')
train = pd.read_csv('train.csv')

y = (train['attrition'] == 'Yes').astype(int)
X = train.drop(columns=['id', 'attrition'])
X_test = test.drop(columns=['id'])
X['uses_ai_tools_at_work'] = X['uses_ai_tools_at_work'].astype(int)
cat_cols = X.select_dtypes(include='object').columns.tolist()
num_cols = X.select_dtypes(exclude='object').columns.tolist()

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)]
)

pipe = Pipeline([
    ('prep', preprocessor), ('model', LogisticRegression(max_iter=1000))
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipe, X, y, cv=cv, scoring='roc_auc')

print('ROC-AUC', scores)
print(f'{scores.mean()} +- {scores.std()}')

pipe.fit(X, y)
preds = pipe.predict_proba(X_test)

sub = pd.DataFrame({
    'id': test['id'],
    'attrition': preds[:, 1]

})

sub = pd.DataFrame({
    "id": test["id"],
    "attrition": test_preds,
})

sub.to_csv('submission_lgbm.csv')
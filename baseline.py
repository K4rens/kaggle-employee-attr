import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Parallel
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


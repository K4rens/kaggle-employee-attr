import pandas as pd

test = pd.read_csv('test.csv')
train = pd.read_csv('train.csv')

y = (train['attrition'] == 'Yes').astype(int)
X = train.drop(columns=['id', 'attrition'])
X_test = test.drop(columns=['id'])
X['uses_ai_tools_at_work'] = X['uses_ai_tools_at_work'].astype(int)
cat_cols = X.select_dtypes(include='object').columns.tolist()
num_cols = X.select_dtypes(exclude='object').columns.tolist()

print(cat_cols)
import pandas as pd

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

X = train.drop(columns=['id', 'attrition'])
y = train['attrition']
X['uses_ai_tools_at_work'] = X['uses_ai_tools_at_work'].astype(int)
print(y.head())
print(X.head())
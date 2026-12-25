import pandas as pd

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

print(test.shape, train.shape)
train.info()
print(train["attrition"].value_counts(normalize=True))
print(pd.read_csv("sample_submission.csv").head())
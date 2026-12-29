import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
np.random.seed(42)

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

X = train.drop(columns=["id", "attrition"])
X_test = test.drop(columns=["id"])
y = (train["attrition"] == "Yes").astype(np.float32).values

X["uses_ai_tools_at_work"] = X["uses_ai_tools_at_work"].astype(int)
X_test["uses_ai_tools_at_work"] = X_test["uses_ai_tools_at_work"].astype(int)

orig_cols = X.columns.tolist()
cat_cols = X.select_dtypes(include="object").columns.tolist()
num_cols = X.select_dtypes(exclude="object").columns.tolist()


class MLP(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(X))
test_preds = np.zeros(len(X_test))

for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y), 1):
    X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
    X_val, y_val = X.iloc[val_idx], y[val_idx]

    te = TargetEncoder(
        target_type="binary",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        smooth="auto",
    )
    te_scaler = StandardScaler()
    tr_te = te_scaler.fit_transform(te.fit_transform(X_tr[orig_cols], y_tr))
    val_te = te_scaler.transform(te.transform(X_val[orig_cols]))
    tst_te = te_scaler.transform(te.transform(X_test[orig_cols]))

    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    tr_base = prep.fit_transform(X_tr)
    val_base = prep.transform(X_val)
    tst_base = prep.transform(X_test)


    X_tr_mat = np.hstack([tr_base, tr_te]).astype(np.float32)
    X_val_mat = np.hstack([val_base, val_te]).astype(np.float32)
    X_tst_mat = np.hstack([tst_base, tst_te]).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr_mat), torch.tensor(y_tr)),
        batch_size=2048,
        shuffle=True,
    )
    X_val_t = torch.tensor(X_val_mat)
    X_tst_t = torch.tensor(X_tst_mat)

    model = MLP(X_tr_mat.shape[1])
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_auc, best_val_p, best_tst_p, wait = 0, None, None, 0
    for epoch in range(1, 21):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_p = torch.sigmoid(model(X_val_t)).numpy()
        auc = roc_auc_score(y_val, val_p)
        print(f"  Fold {fold} | Epoch {epoch:2d} | val AUC: {auc:.5f}")

        if auc > best_auc:
            best_auc = auc
            best_val_p = val_p
            with torch.no_grad():
                best_tst_p = torch.sigmoid(model(X_tst_t)).numpy()
            wait = 0
        else:
            wait += 1
            if wait >= 3:
                break

    oof[val_idx] = best_val_p
    test_preds += best_tst_p / 5
    print(f"--> Fold {fold} BEST ROC-AUC: {best_auc:.5f}\n")

print(f"PyTorch MLP OOF ROC-AUC: {roc_auc_score(y, oof):.5f}")

np.save("oof_mlp.npy", oof)
np.save("test_mlp.npy", test_preds)
pd.DataFrame({"id": test["id"], "attrition": test_preds}).to_csv(
    "submission_mlp.csv", index=False
)
print("Saved submission_mlp.csv!")
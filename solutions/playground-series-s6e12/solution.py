import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

BASE = '/kaggle/input/competitions/playground-series-s6e12'
train = pd.read_csv(f'{BASE}/train.csv')
test = pd.read_csv(f'{BASE}/test.csv')
sample = pd.read_csv(f'{BASE}/sample_submission.csv')

# target = column in train absent from test
target = [c for c in train.columns if c not in test.columns][0]
print('target:', target)

y = train[target].astype(str).str.strip().str.lower().map({'yes': 1, 'no': 0})
if y.isna().any():
    y = train[target].astype('category').cat.codes
y = y.astype(int).values
print('class balance:', np.bincount(y) / len(y))

id_col = test.columns[0]
print('id col:', id_col)

feats = [c for c in test.columns if c != id_col]
X = train[feats].copy()
X_test = test[feats].copy()

# align dtypes: categoricals as category with shared categories
for c in feats:
    if str(X[c].dtype) == 'object' or str(X[c].dtype) == 'category':
        cats = pd.Index(sorted(set(X[c].astype(str)) | set(X_test[c].astype(str))))
        X[c] = pd.Categorical(X[c].astype(str), categories=cats)
        X_test[c] = pd.Categorical(X_test[c].astype(str), categories=cats)

print('n features:', len(feats))

params = dict(
    objective='binary',
    metric='auc',
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=50,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    n_jobs=-1,
    verbose=-1,
    seed=42,
)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(X))
pred = np.zeros(len(X_test))
folds = []

for i, (tr, va) in enumerate(skf.split(X, y)):
    dtr = lgb.Dataset(X.iloc[tr], y[tr])
    dva = lgb.Dataset(X.iloc[va], y[va])
    m = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
    pred += m.predict(X_test, num_iteration=m.best_iteration) / 5
    a = roc_auc_score(y[va], oof[va])
    folds.append(a)
    print(f'fold {i+1}: auc={a:.6f} best_iter={m.best_iteration}')

cv = roc_auc_score(y, oof)
print('fold aucs:', [round(f, 6) for f in folds])
print(f'FINAL_OOF: roc_auc {cv:.6f}')

sub = pd.DataFrame({id_col: test[id_col], target: pred})
sub.to_csv('submission.csv', index=False)
print(sub.head())
print('submission shape:', sub.shape)

import os, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import xgboost as xgb

BASE = '/kaggle/input/competitions/playground-series-s6e12'
train = pd.read_csv(f'{BASE}/train.csv')
test = pd.read_csv(f'{BASE}/test.csv')

target = [c for c in train.columns if c not in test.columns][0]
print('target:', target)

y = train[target].map({'Yes': 1, 'No': 0})
if y.isna().any():
    raise ValueError(f'unmapped target values: {train.loc[y.isna(), target].unique()}')
y = y.astype(int).values
print('positive rate:', y.mean())

X = train.drop(columns=[target]).copy()
X_test = test.copy()
for c in list(X.columns):
    if c.lower() in ('id', 'index') or c == test.columns[0]:
        X = X.drop(columns=[c])
        X_test = X_test.drop(columns=[c])
        print('dropped id col:', c)

print('shape:', X.shape, 'test shape:', X_test.shape)
cat_cols = [c for c in X.columns if X[c].dtype == object]
print('cat cols:', cat_cols)
for c in cat_cols:
    X[c] = X[c].astype('category')
    X_test[c] = X_test[c].astype('category')

# ---- top features from the importance report ----
TOP_NUM = ['burnout_score', 'engagement_score', 'salary_hike_percent',
           'overtime_hours_per_week', 'manager_support_score',
           'work_life_balance_score', 'commute_minutes']
TOP_NUM = [c for c in TOP_NUM if c in X.columns]
TOP_CAT = [c for c in ['job_role', 'work_mode', 'company_size', 'remote_work'] if c in X.columns]
print('TOP_NUM:', TOP_NUM)
print('TOP_CAT:', TOP_CAT)

# ---- engineered features built from the top raw features ----
def add_engineered(d):
    d = d.copy()
    if 'engagement_score' in d and 'burnout_score' in d:
        d['f_eng_minus_burnout'] = d['engagement_score'] - d['burnout_score']
        d['f_eng_over_burnout'] = d['engagement_score'] / (d['burnout_score'] + 1.0)
        d['f_eng_x_burnout'] = d['engagement_score'] * d['burnout_score']
    if 'burnout_score' in d and 'overtime_hours_per_week' in d:
        d['f_burnout_x_overtime'] = d['burnout_score'] * d['overtime_hours_per_week']
    if 'engagement_score' in d and 'manager_support_score' in d and 'work_life_balance_score' in d:
        d['f_wellbeing_sum'] = (d['engagement_score'] + d['manager_support_score']
                                + d['work_life_balance_score'])
        d['f_wellbeing_mean'] = d['f_wellbeing_sum'] / 3.0
    if 'salary_hike_percent' in d and 'overtime_hours_per_week' in d:
        d['f_hike_per_overtime'] = d['salary_hike_percent'] / (d['overtime_hours_per_week'] + 1.0)
    if 'commute_minutes' in d:
        d['f_zero_commute'] = (d['commute_minutes'] == 0).astype(int)
    if 'work_mode' in d and 'overtime_hours_per_week' in d:
        d['f_overtime_x_onsite'] = d['overtime_hours_per_week'] * (d['work_mode'] == 'Onsite').astype(int)
    if 'burnout_score' in d and 'work_mode' in d:
        d['f_burnout_x_onsite'] = d['burnout_score'] * (d['work_mode'] == 'Onsite').astype(int)
    # extra features from top raw features
    if 'burnout_score' in d and 'work_life_balance_score' in d:
        d['f_burnout_over_wlb'] = d['burnout_score'] / (d['work_life_balance_score'] + 1.0)
        d['f_burnout_x_wlb'] = d['burnout_score'] * d['work_life_balance_score']
    if 'engagement_score' in d and 'manager_support_score' in d:
        d['f_eng_x_support'] = d['engagement_score'] * d['manager_support_score']
        d['f_eng_over_support'] = d['engagement_score'] / (d['manager_support_score'] + 1.0)
    if 'salary_hike_percent' in d and 'burnout_score' in d:
        d['f_hike_x_burnout'] = d['salary_hike_percent'] * d['burnout_score']
    if 'commute_minutes' in d and 'overtime_hours_per_week' in d:
        d['f_commute_x_overtime'] = d['commute_minutes'] * d['overtime_hours_per_week']
    if 'commute_minutes' in d and 'burnout_score' in d:
        d['f_commute_x_burnout'] = d['commute_minutes'] * d['burnout_score']
    if 'manager_support_score' in d and 'work_life_balance_score' in d:
        d['f_support_x_wlb'] = d['manager_support_score'] * d['work_life_balance_score']
    if 'engagement_score' in d and 'salary_hike_percent' in d:
        d['f_eng_x_hike'] = d['engagement_score'] * d['salary_hike_percent']
    if 'overtime_hours_per_week' in d and 'work_life_balance_score' in d:
        d['f_overtime_over_wlb'] = d['overtime_hours_per_week'] / (d['work_life_balance_score'] + 1.0)
    return d

X = add_engineered(X)
X_test = add_engineered(X_test)
print('shape after engineered:', X.shape, 'test:', X_test.shape)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(X, y))

def make_model():
    # params copied EXACTLY from the current solution - unchanged
    return xgb.XGBClassifier(
        max_depth=2, learning_rate=0.1, n_estimators=300,
        tree_method='hist', n_jobs=-1, eval_metric='auc',
        enable_categorical=True, random_state=42
    )

def te_fit_transform(Xtr, ytr, Xva, cols, smooth=20.0):
    prior = ytr.mean()
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for c in cols:
        oof_enc = np.full(len(Xtr), np.nan)
        for itr, iva in inner.split(Xtr, ytr):
            g = pd.DataFrame({'k': Xtr[c].astype(str).values[itr], 'y': ytr[itr]}) \
                  .groupby('k')['y'].agg(['sum', 'count'])
            enc = (g['sum'] + prior * smooth) / (g['count'] + smooth)
            oof_enc[iva] = pd.Series(Xtr[c].astype(str).values[iva]).map(enc).values
        oof_enc = np.where(np.isnan(oof_enc), prior, oof_enc)
        Xtr[f'te_{c}'] = oof_enc

        g = pd.DataFrame({'k': Xtr[c].astype(str).values, 'y': ytr}) \
              .groupby('k')['y'].agg(['sum', 'count'])
        enc = (g['sum'] + prior * smooth) / (g['count'] + smooth)
        Xva[f'te_{c}'] = pd.Series(Xva[c].astype(str).values).map(enc).fillna(prior).values
    return Xtr, Xva

def run_cv(df, label, te_cols=None):
    aucs = []
    for tr, va in folds:
        Xtr, Xva = df.iloc[tr].copy(), df.iloc[va].copy()
        ytr, yva = y[tr], y[va]
        if te_cols:
            Xtr, Xva = te_fit_transform(Xtr, ytr, Xva, te_cols)
        model = make_model()
        model.fit(Xtr, ytr, verbose=False)
        p = model.predict_proba(Xva)[:, 1]
        aucs.append(roc_auc_score(yva, p))
    aucs = np.array(aucs)
    print(f'{label}: folds={np.round(aucs,6).tolist()} mean={aucs.mean():.6f}')
    return aucs

print('\n=== BASELINE (current solution features, unchanged params) ===')
base_aucs = run_cv(X, 'baseline')

print('\n=== ENGINEERED + TARGET ENCODING (full feature set) ===')
full_aucs = run_cv(X, 'eng+TE', te_cols=TOP_CAT)

print('\n=== SHUFFLED-LABEL CONTROL (engineered + TE) ===')
y_orig = y.copy()
rng = np.random.RandomState(0)
y = rng.permutation(y)
ctrl_aucs = run_cv(X, 'control', te_cols=TOP_CAT)
y = y_orig

print('\n=== SUMMARY ===')
d = full_aucs - base_aucs
print(f'baseline mean={base_aucs.mean():.6f}')
print(f'eng+TE   mean={full_aucs.mean():.6f} delta={d.mean():+.6f} '
      f'folds_improved={int((d>0).sum())}/5')
print('control mean AUC (should be ~0.5): %.6f' % ctrl_aucs.mean())

# ---- final model on full train -> submission ----
print('\n=== FINAL FIT ON FULL TRAIN ===')
Xf, Xtf = X.copy(), X_test.copy()
Xf, Xtf = te_fit_transform(Xf, y, Xtf, TOP_CAT)
final = make_model()
final.fit(Xf, y, verbose=False)
preds = final.predict_proba(Xtf)[:, 1]

sub = pd.DataFrame({'id': test[test.columns[0]].values, target: preds})
sub.to_csv('submission.csv', index=False)
print('submission written:', sub.shape)
print(sub.head())
print('pred mean: %.6f' % preds.mean())
print('FINAL_OOF: AUC %.6f' % full_aucs.mean())

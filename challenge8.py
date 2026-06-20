"""
Icosnet Churn — The 0.97+ Redemption Pipeline
Restoring the rich feature engineering, Target Encoding, and native CatBoost
features, wrapped in a strict 5-Fold Stratified CV to push past 0.97.
"""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier

CAT_COLS = ['payant','produit_icosnet','catégorie_client','classification_client',
            'nature_compte_client','tarifs_commande','devise','type_abonnement_commande',
            'période_de_facturation','raison_création_commande']
TE_COLS = ['produit_icosnet','catégorie_client','classification_client',
           'nature_compte_client','tarifs_commande','raison_création_commande']

# ---------- Parsing & Engineering ----------
def parse_num(s):
    return pd.to_numeric(s.astype(str).str.replace('\xa0','',regex=False).str.replace(' ','',regex=False)
                         .str.replace(',','.',regex=False).str.strip(),errors='coerce')
def parse_date(s):
    d = pd.to_datetime(s,format='%Y-%m-%d',errors='coerce')
    d = d.fillna(pd.to_datetime(s,format='%m/%d/%Y',errors='coerce'))
    return d.fillna(pd.to_datetime(s,errors='coerce'))
def parse_dt(s):
    return pd.to_datetime(s,errors='coerce')
def billing_months(val):
    v = str(val).lower().strip(); toks=[t for t in v.split() if t.replace(',','').replace('.','').isdigit()]
    if not toks: return np.nan
    n = float(toks[0].replace(',','.')); return n*12 if 'an' in v else n

def fe_base(df, REF):
    d = {}
    for c in ['total_annuel','montant_ht_commande','montant_ttc_commande','remise']:
        d[c] = parse_num(df[c]).values
    d['remise'] = np.where(np.isnan(d['remise']), 0, d['remise'])
    eps = 1e-6
    
    # Financials
    d['tax_ratio'] = d['montant_ttc_commande']/(d['montant_ht_commande']+eps)
    d['has_remise'] = (d['remise']>0).astype(int)
    d['discount_rate'] = d['remise']/(d['montant_ht_commande']+eps)
    d['annual_per_ht'] = d['total_annuel']/(d['montant_ht_commande']+eps)
    d['net_amount'] = d['montant_ht_commande']-d['remise']
    d['high_discount'] = (d['discount_rate']>0.15).astype(int)
    d['tax_amount'] = d['montant_ttc_commande'] - d['montant_ht_commande']
    
    # Time Features
    db = parse_date(df['date_début_contrat']); de = parse_date(df['date_fin_contrat'])
    cc = parse_dt(df['créé_le_compte_client']); oc = parse_dt(df['créé_de_la_commande'])
    d['contract_len_days'] = (de-db).dt.days.values
    d['has_fin'] = de.notna().astype(int).values
    d['acct_age_days'] = (oc-cc).dt.days.values
    d['order_to_start'] = (db-oc).dt.days.values
    d['days_until_end'] = (de-oc).dt.days.values
    d['days_since_order'] = (REF-oc).dt.days.values
    
    # Golden Interactions
    d['value_per_day'] = d['total_annuel'] / (np.clip(d['contract_len_days'], 1, None))
    d['discount_per_day'] = d['remise'] / (np.clip(d['contract_len_days'], 1, None))
    d['time_to_order_ratio'] = d['acct_age_days'] / (np.clip(d['days_since_order'], 1, None))
    
    for c in ['total_annuel','montant_ht_commande','montant_ttc_commande','net_amount']:
        d['log_'+c] = np.log1p(np.clip(d[c],0,None))
    
    d['debut_month'] = db.dt.month.values; d['debut_dow'] = db.dt.dayofweek.values
    d['order_month'] = oc.dt.month.values
    
    for col,p in [('debut_month',12),('order_month',12),('debut_dow',7)]:
        d[col+'_sin'] = np.sin(2*np.pi*d[col]/p); d[col+'_cos'] = np.cos(2*np.pi*d[col]/p)
        
    dur = d['contract_len_days']
    d['dur_lt1m'] = ((dur>=0)&(dur<30)).astype(int); d['dur_1_3m'] = ((dur>=30)&(dur<90)).astype(int)
    d['is_new_acct'] = (np.nan_to_num(d['acct_age_days'],nan=9999)<30).astype(int)
    d['billing_months'] = df['période_de_facturation'].apply(billing_months).values
    
    for c in CAT_COLS:
        d[c] = df[c].astype(str).str.strip().str.lower().values
    return pd.DataFrame(d, index=df.index)

def smooth_te(tr_vals, tr_y, apply_vals, alpha=25):
    gm = tr_y.mean()
    s = pd.DataFrame({'v':tr_vals,'t':tr_y}).groupby('v')['t'].agg(['mean','count'])
    enc = ((s['mean']*s['count']+alpha*gm)/(s['count']+alpha)).to_dict()
    return np.array([enc.get(v,gm) for v in apply_vals],dtype=float)

def clean_num(df): return df.replace([np.inf,-np.inf],np.nan)

# ---------- Load & Prepare ----------
try:
    BASE = '/kaggle/input/competitions/customer-churn-prediction-ai-fest-icosnet-challenge/dataset/'
    
    tr = pd.read_csv(BASE+'train.csv'); te = pd.read_csv(BASE+'test.csv')
except:
    tr = pd.read_csv('train.csv'); te = pd.read_csv('test.csv')

y = tr['churn'].values; test_ids = te['id'].values
REF = pd.concat([parse_dt(tr['créé_de_la_commande']),parse_dt(te['créé_de_la_commande'])]).max()+pd.Timedelta(days=30)
base_tr = fe_base(tr, REF); base_te = fe_base(te, REF)

for c in ['total_annuel','montant_ht_commande','montant_ttc_commande']: 
    lo, hi = base_tr[c].quantile(0.01), base_tr[c].quantile(0.99)
    base_tr[c] = base_tr[c].clip(lo, hi); base_te[c] = base_te[c].clip(lo, hi)

maps = {c:{k:i for i,k in enumerate(np.unique(np.concatenate([base_tr[c].values, base_te[c].values])))} for c in CAT_COLS}

def apply_le(df):
    df = df.copy()
    for c in CAT_COLS: df[c] = df[c].map(maps[c]).fillna(-1).astype(float)
    return clean_num(df)

def apply_cat(df):
    df = df.copy()
    for c in CAT_COLS: df[c] = df[c].replace([np.inf,-np.inf],np.nan).fillna('-999')
    return df

X_tr_le = apply_le(base_tr); X_te_le = apply_le(base_te)
X_tr_cat = apply_cat(base_tr); X_te_cat = apply_cat(base_te)
cidx = [X_tr_cat.columns.tolist().index(c) for c in CAT_COLS]

# Apply OOF Target Encoding to prevent leakage
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for col in TE_COLS:
    X_tr_le[col+'_te'] = 0; X_tr_cat[col+'_te'] = 0
    for tr_idx, va_idx in skf.split(X_tr_le, y):
        te_vals = smooth_te(base_tr[col].iloc[tr_idx].values, y[tr_idx], base_tr[col].iloc[va_idx].values)
        X_tr_le.loc[X_tr_le.index[va_idx], col+'_te'] = te_vals
        X_tr_cat.loc[X_tr_cat.index[va_idx], col+'_te'] = te_vals
        
    te_te = smooth_te(base_tr[col].values, y, base_te[col].values)
    X_te_le[col+'_te'] = te_te; X_te_cat[col+'_te'] = te_te

# ---------- 5-Fold Training ----------
print("Starting 5-Fold CV Training...")
test_lgb = np.zeros(len(te)); test_xgb = np.zeros(len(te)); test_cat = np.zeros(len(te))
oof_lgb = np.zeros(len(tr)); oof_xgb = np.zeros(len(tr)); oof_cat = np.zeros(len(tr))

for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr_le, y)):
    print(f"--- Fold {fold+1} ---")
    
    # Data splits
    X_t_le, y_t = X_tr_le.iloc[tr_idx], y[tr_idx]
    X_v_le, y_v = X_tr_le.iloc[va_idx], y[va_idx]
    X_t_c, X_v_c = X_tr_cat.iloc[tr_idx], X_tr_cat.iloc[va_idx]
    
    # LGBM
    ml = lgb.LGBMClassifier(objective='binary', metric='auc', learning_rate=0.015, n_estimators=2000,
                            num_leaves=31, subsample=0.8, colsample_bytree=0.7, random_state=42+fold, n_jobs=-1)
    ml.fit(X_t_le, y_t, eval_set=[(X_v_le, y_v)], callbacks=[lgb.early_stopping(100, verbose=False)])
    oof_lgb[va_idx] = ml.predict_proba(X_v_le)[:,1]
    test_lgb += ml.predict_proba(X_te_le)[:,1] / 5
    
    # XGB
    mx = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.015, max_depth=5, subsample=0.8,
                           colsample_bytree=0.7, verbosity=0, random_state=42+fold, eval_metric='auc', early_stopping_rounds=100)
    mx.fit(X_t_le, y_t, eval_set=[(X_v_le, y_v)], verbose=False)
    oof_xgb[va_idx] = mx.predict_proba(X_v_le)[:,1]
    test_xgb += mx.predict_proba(X_te_le)[:,1] / 5
    
    # CAT
    mc = CatBoostClassifier(iterations=2000, learning_rate=0.02, depth=6, l2_leaf_reg=5,
                            cat_features=cidx, random_seed=42+fold, verbose=0, eval_metric='AUC')
    mc.fit(X_t_c, y_t, eval_set=(X_v_c, y_v), early_stopping_rounds=100)
    oof_cat[va_idx] = mc.predict_proba(X_v_c)[:,1]
    test_cat += mc.predict_proba(X_te_cat)[:,1] / 5

# Rank Blend based on CV
def rk(p): return rankdata(p)/len(p)
final_oof = (rk(oof_lgb) * 0.4) + (rk(oof_cat) * 0.4) + (rk(oof_xgb) * 0.2)
print(f"\nFinal CV OOF AUC: {roc_auc_score(y, final_oof):.5f}")

# Generate Submission
final_test = (rk(test_lgb) * 0.4) + (rk(test_cat) * 0.4) + (rk(test_xgb) * 0.2)
pd.DataFrame({'id': test_ids, 'churn': final_test}).to_csv('submission.csv', index=False)
print("submission.csv saved and ready for the leaderboard.")
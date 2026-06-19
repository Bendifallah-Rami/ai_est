"""
Icosnet Churn — The Apex Optimizer (Safe Weights)
Includes Golden Interactions, chronological holdout, and a strictly bounded 
Grid Search to find the mathematically optimal blend without breaking probabilities.
"""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier

CAT_COLS = ['payant','produit_icosnet','catégorie_client','classification_client',
            'nature_compte_client','tarifs_commande','devise','type_abonnement_commande',
            'période_de_facturation','raison_création_commande']
TE_COLS = ['produit_icosnet','catégorie_client','classification_client',
           'nature_compte_client','tarifs_commande','raison_création_commande']

# ---------- Parsing ----------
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

# ---------- Apex Features (v7 + Golden Interactions) ----------
def fe_base(df, REF):
    d = {}
    for c in ['total_annuel','montant_ht_commande','montant_ttc_commande','remise']:
        d[c] = parse_num(df[c]).values
    d['remise'] = np.where(np.isnan(d['remise']), 0, d['remise'])
    eps = 1e-6
    
    # Base Financials
    d['tax_ratio'] = d['montant_ttc_commande']/(d['montant_ht_commande']+eps)
    d['has_remise'] = (d['remise']>0).astype(int)
    d['discount_rate'] = d['remise']/(d['montant_ht_commande']+eps)
    d['annual_per_ht'] = d['total_annuel']/(d['montant_ht_commande']+eps)
    d['net_amount'] = d['montant_ht_commande']-d['remise']
    d['high_discount'] = (d['discount_rate']>0.15).astype(int)
    
    # Time Features
    db = parse_date(df['date_début_contrat']); de = parse_date(df['date_fin_contrat'])
    cc = parse_dt(df['créé_le_compte_client']); oc = parse_dt(df['créé_de_la_commande'])
    d['contract_len_days'] = (de-db).dt.days.values
    d['has_fin'] = de.notna().astype(int).values
    d['acct_age_days'] = (oc-cc).dt.days.values
    d['order_to_start'] = (db-oc).dt.days.values
    d['days_until_end'] = (de-oc).dt.days.values
    d['days_since_order'] = (REF-oc).dt.days.values
    d['contract_years'] = d['contract_len_days']/365
    
    # Golden Interactions (Business Logic)
    d['value_per_day'] = d['total_annuel'] / (np.clip(d['contract_len_days'], 1, None))
    d['discount_per_day'] = d['remise'] / (np.clip(d['contract_len_days'], 1, None))
    d['time_to_order_ratio'] = d['acct_age_days'] / (np.clip(d['days_since_order'], 1, None))
    d['tax_per_day'] = (d['montant_ttc_commande'] - d['montant_ht_commande']) / (np.clip(d['contract_len_days'], 1, None))
    
    for c in ['total_annuel','montant_ht_commande','montant_ttc_commande','net_amount']:
        d['log_'+c] = np.log1p(np.clip(d[c],0,None))
    
    d['debut_month'] = db.dt.month.values; d['debut_dow'] = db.dt.dayofweek.values
    d['order_month'] = oc.dt.month.values; d['order_year'] = oc.dt.year.values
    
    for col,p in [('debut_month',12),('order_month',12),('debut_dow',7)]:
        d[col+'_sin'] = np.sin(2*np.pi*d[col]/p); d[col+'_cos'] = np.cos(2*np.pi*d[col]/p)
        
    dur = d['contract_len_days']
    d['dur_lt1m'] = ((dur>=0)&(dur<30)).astype(int); d['dur_1_3m'] = ((dur>=30)&(dur<90)).astype(int)
    d['dur_6_1y'] = ((dur>=180)&(dur<365)).astype(int); d['dur_1_2y'] = ((dur>=365)&(dur<730)).astype(int)
    d['is_new_acct'] = (np.nan_to_num(d['acct_age_days'],nan=9999)<30).astype(int)
    d['billing_months'] = df['période_de_facturation'].apply(billing_months).values
    d['is_paid'] = (df['payant'].astype(str).str.upper().str.strip()=='OUI').astype(int).values
    
    cmd = df['commande'].astype(str).str.lower().str.strip()
    d['cmd_len'] = cmd.str.len().values; d['cmd_nwords'] = cmd.str.split().str.len().values
    
    for c in CAT_COLS:
        d[c] = df[c].astype(str).str.strip().str.lower().values
    return pd.DataFrame(d, index=df.index)

# ---------- Target Encoding (Time-Safe) ----------
def smooth_te(tr_vals, tr_y, apply_vals, alpha=25):
    gm = tr_y.mean()
    s = pd.DataFrame({'v':tr_vals,'t':tr_y}).groupby('v')['t'].agg(['mean','count'])
    enc = ((s['mean']*s['count']+alpha*gm)/(s['count']+alpha)).to_dict()
    return np.array([enc.get(v,gm) for v in apply_vals],dtype=float)

def clean_num(df): return df.replace([np.inf,-np.inf],np.nan)

# ══════════════════════════════════════════════════════════════════
# LOAD & CHRONOLOGICAL PREP
# ══════════════════════════════════════════════════════════════════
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

db = parse_date(tr['date_début_contrat'])
order = db.sort_values().index
cut = int(len(tr) * 0.8)
TRI, VAI = order[:cut].tolist(), order[cut:].tolist()

maps = {c:{k:i for i,k in enumerate(np.unique(np.concatenate([base_tr[c].values, base_te[c].values])))} for c in CAT_COLS}
def apply_le(df):
    df = df.copy()
    for c in CAT_COLS: df[c] = df[c].map(maps[c]).fillna(-1).astype(float)
    return clean_num(df)

def apply_cat(df):
    df = df.copy()
    for c in CAT_COLS: df[c] = df[c].replace([np.inf,-np.inf],np.nan).fillna('-999')
    return df

X_tr_base = base_tr.iloc[TRI].copy(); y_tr = y[TRI]
X_va_base = base_tr.iloc[VAI].copy(); y_va = y[VAI]

X_tr_le = apply_le(X_tr_base); X_va_le = apply_le(X_va_base); X_te_le = apply_le(base_te)
X_tr_cat = apply_cat(X_tr_base); X_va_cat = apply_cat(X_va_base); X_te_cat = apply_cat(base_te)
cidx = [X_tr_cat.columns.tolist().index(c) for c in CAT_COLS]

for col in TE_COLS:
    past_vals = X_tr_base[col].values
    tr_te = smooth_te(past_vals, y_tr, past_vals)
    va_te = smooth_te(past_vals, y_tr, X_va_base[col].values)
    te_te = smooth_te(past_vals, y_tr, base_te[col].values)
    
    X_tr_le[col+'_te'] = tr_te; X_va_le[col+'_te'] = va_te; X_te_le[col+'_te'] = te_te
    X_tr_cat[col+'_te'] = tr_te; X_va_cat[col+'_te'] = va_te; X_te_cat[col+'_te'] = te_te

# ══════════════════════════════════════════════════════════════════
# STAGE 1: CALIBRATION & SAFE GRID SEARCH OPTIMIZATION
# ══════════════════════════════════════════════════════════════════
LGB_P = dict(objective='binary',metric='auc',learning_rate=0.015,num_leaves=31,
           subsample=0.8,colsample_bytree=0.7,n_jobs=-1,random_state=42)

ml = lgb.LGBMClassifier(**LGB_P, n_estimators=5000)
ml.fit(X_tr_le, y_tr, eval_set=[(X_va_le, y_va)], callbacks=[lgb.early_stopping(200, verbose=False)])

mx = xgb.XGBClassifier(n_estimators=5000,learning_rate=0.015,max_depth=5,subsample=0.8,
                       colsample_bytree=0.7,verbosity=0,random_state=42,eval_metric='auc', early_stopping_rounds=200)
mx.fit(X_tr_le, y_tr, eval_set=[(X_va_le, y_va)], verbose=False)

mc = CatBoostClassifier(iterations=5000,learning_rate=0.02,depth=6,l2_leaf_reg=5,
                        cat_features=cidx,random_seed=42,verbose=0,eval_metric='AUC')
mc.fit(X_tr_cat, y_tr, eval_set=(X_va_cat, y_va), early_stopping_rounds=200)

def rk(p): return rankdata(p)/len(p)
pl = rk(ml.predict_proba(X_va_le)[:,1])
px = rk(mx.predict_proba(X_va_le)[:,1])
pc = rk(mc.predict_proba(X_va_cat)[:,1])

# --- SAFE GRID SEARCH FOR OPTIMAL BLEND ---
best_auc = 0
best_w = [1/3, 1/3, 1/3]

for w_lgb in np.linspace(0, 1, 21):
    for w_xgb in np.linspace(0, 1, 21):
        w_cat = 1.0 - w_lgb - w_xgb
        if w_cat >= -1e-6: # Prevent negative weights entirely
            blend = (w_lgb * pl) + (w_xgb * px) + (w_cat * pc)
            score = roc_auc_score(y_va, blend)
            if score > best_auc:
                best_auc = score
                best_w = [w_lgb, w_xgb, w_cat]

w = best_w
print(f"\n--- SAFE OPTIMAL WEIGHTS ---")
print(f"LGB Weight: {w[0]:.3f} | XGB Weight: {w[1]:.3f} | CAT Weight: {w[2]:.3f}")
print(f"GRID BLEND AUC: {best_auc:.4f}")

best_lgb = int(ml.best_iteration_ * 1.15)
best_xgb = int(mx.best_iteration * 1.15)
best_cat = int(mc.get_best_iteration() * 1.15)

# ══════════════════════════════════════════════════════════════════
# STAGE 2: 10-SEED RETRAIN & WEIGHTED SUBMISSION
# ══════════════════════════════════════════════════════════════════
print(f"\nRetraining 10-seed ensemble and applying safe optimal weights...")

X_full_le = apply_le(base_tr); X_full_cat = apply_cat(base_tr)

for col in TE_COLS:
    full_vals = base_tr[col].values
    tr_te = smooth_te(full_vals, y, full_vals)
    te_te = smooth_te(full_vals, y, base_te[col].values)
    X_full_le[col+'_te'] = tr_te; X_te_le[col+'_te'] = te_te
    X_full_cat[col+'_te'] = tr_te; X_te_cat[col+'_te'] = te_te

test_lgb = np.zeros(len(te)); test_xgb = np.zeros(len(te)); test_cat = np.zeros(len(te))
SEEDS = [42, 7, 2024, 1337, 99, 888, 123, 777, 2023, 404]

for s in SEEDS:
    m = lgb.LGBMClassifier(**{**LGB_P, 'n_estimators':best_lgb, 'random_state':s})
    m.fit(X_full_le, y); test_lgb += rk(m.predict_proba(X_te_le)[:,1]) / len(SEEDS)
    
    m = xgb.XGBClassifier(n_estimators=best_xgb,learning_rate=0.015,max_depth=5,subsample=0.8,
                          colsample_bytree=0.7,verbosity=0,random_state=s,eval_metric='auc')
    m.fit(X_full_le, y); test_xgb += rk(m.predict_proba(X_te_le)[:,1]) / len(SEEDS)
    
    m = CatBoostClassifier(iterations=best_cat,learning_rate=0.02,depth=6,l2_leaf_reg=5,
                           cat_features=cidx,random_seed=s,verbose=0,eval_metric='AUC')
    m.fit(X_full_cat, y); test_cat += rk(m.predict_proba(X_te_cat)[:,1]) / len(SEEDS)

# Apply discovered safe weights to final submission
final = (w[0]*rk(test_lgb)) + (w[1]*rk(test_xgb)) + (w[2]*rk(test_cat))

pd.DataFrame({'id':test_ids, 'churn':final}).to_csv('submission.csv', index=False)
print(f"submission.csv saved | min {final.min():.3f} | mean {final.mean():.3f} | max {final.max():.3f}")
"""
Icosnet Churn — v7 (evidence-based cleanup of v6)

What changed vs v6, and WHY (each verified on a contract-start time holdout — the axis
test was actually carved out on; v6 validated on order-creation date, the wrong axis):

  FIXED  Categorical bug: v6 turned every cat column into -1 in val/test. Fixed with a
         consistent train-fitted label encoding. (Impact small: TE/freq already carry it.)
  FIXED  REF date computed separately for train vs test in v6 -> days_since_order on
         inconsistent scales. Now one shared REF from combined order dates.
  FIXED  CV axis: split by contract-start date (real test boundary), not order-creation.
  DROPPED  Interaction TEs — verified to HURT (blend -0.019/-0.006/+0.003 over 3 cuts).
  DROPPED  Pseudo-labeling — unvalidatable here and risky for ROC-AUC under churn-rate shift
           (train 57% vs recent ~29%); its supposed benefit was never demonstrable.
  KEPT  Target + frequency encoding (helps CatBoost ~+0.006; neutral-to-slightly-+ overall),
        seed averaging, rank blend of LGB/XGB/CatBoost.

NOTE ON SCORES: the test set is 558 rows. SE(AUC) ~= 0.013 on full test, ~0.02 on a public
subset, so a 0.01 leaderboard move (e.g. 0.93 -> 0.94) is ~0.4 std-errors = NOISE. Trust the
printed time-holdout AUC and aim for robustness, not single-submission deltas.

Run:  python churn_model_v7.py   (train.csv, test.csv in same folder, or edit BASE below)
Out:  submission.csv
"""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier

SEED=42; np.random.seed(SEED)
CAT_COLS=['payant','produit_icosnet','catégorie_client','classification_client',
          'nature_compte_client','tarifs_commande','devise','type_abonnement_commande',
          'période_de_facturation','raison_création_commande']
TE_COLS=['produit_icosnet','catégorie_client','classification_client',
         'nature_compte_client','tarifs_commande','raison_création_commande']

# ---------- parsing ----------
def parse_num(s):
    return pd.to_numeric(s.astype(str).str.replace('\xa0','',regex=False).str.replace(' ','',regex=False)
                         .str.replace(',','.',regex=False).str.strip(),errors='coerce')
def parse_date(s):  # contract dates: YYYY-MM-DD or M/D/YYYY
    d=pd.to_datetime(s,format='%Y-%m-%d',errors='coerce')
    d=d.fillna(pd.to_datetime(s,format='%m/%d/%Y',errors='coerce'))
    return d.fillna(pd.to_datetime(s,errors='coerce'))
def parse_dt(s):  # créé_* timestamps are M/D/YY (dayfirst=False verified: '3/30/23' has no day-30)
    return pd.to_datetime(s,errors='coerce')
def billing_months(val):
    v=str(val).lower().strip(); toks=[t for t in v.split() if t.replace(',','').replace('.','').isdigit()]
    if not toks: return np.nan
    n=float(toks[0].replace(',','.')); return n*12 if 'an' in v else n

# ---------- feature engineering (shared REF passed in -> consistent across train/test) ----------
def fe_base(df, REF):
    d={}
    for c in ['total_annuel','montant_ht_commande','montant_ttc_commande','remise']:
        d[c]=parse_num(df[c]).values
    d['remise']=np.where(np.isnan(d['remise']),0,d['remise'])
    eps=1e-6
    d['tax_ratio']=d['montant_ttc_commande']/(d['montant_ht_commande']+eps)
    d['has_remise']=(d['remise']>0).astype(int)
    d['discount_rate']=d['remise']/(d['montant_ht_commande']+eps)
    d['annual_per_ht']=d['total_annuel']/(d['montant_ht_commande']+eps)
    d['ttc_minus_annual']=d['montant_ttc_commande']-d['total_annuel']
    d['net_amount']=d['montant_ht_commande']-d['remise']
    d['tax_amount']=d['montant_ttc_commande']-d['montant_ht_commande']
    d['high_discount']=(d['discount_rate']>0.15).astype(int)
    for c in ['total_annuel','montant_ht_commande','montant_ttc_commande','net_amount']:
        d['log_'+c]=np.log1p(np.clip(d[c],0,None))
    db=parse_date(df['date_début_contrat']); de=parse_date(df['date_fin_contrat'])
    cc=parse_dt(df['créé_le_compte_client']); oc=parse_dt(df['créé_de_la_commande'])
    d['contract_len_days']=(de-db).dt.days.values
    d['has_fin']=de.notna().astype(int).values
    d['acct_age_days']=(oc-cc).dt.days.values
    d['order_to_start']=(db-oc).dt.days.values
    d['days_until_end']=(de-oc).dt.days.values
    d['days_since_order']=(REF-oc).dt.days.values
    d['contract_years']=d['contract_len_days']/365
    d['debut_month']=db.dt.month.values; d['debut_dow']=db.dt.dayofweek.values
    d['debut_year']=db.dt.year.values; d['debut_quarter']=db.dt.quarter.values
    d['order_month']=oc.dt.month.values; d['order_year']=oc.dt.year.values
    d['order_dow']=oc.dt.dayofweek.values; d['order_quarter']=oc.dt.quarter.values
    d['fin_month']=de.dt.month.values; d['fin_year']=de.dt.year.values
    d['acct_year']=cc.dt.year.values
    for col,p in [('debut_month',12),('order_month',12),('debut_dow',7),('order_dow',7)]:
        d[col+'_sin']=np.sin(2*np.pi*d[col]/p); d[col+'_cos']=np.cos(2*np.pi*d[col]/p)
    dur=d['contract_len_days']
    d['dur_lt1m']=((dur>=0)&(dur<30)).astype(int); d['dur_1_3m']=((dur>=30)&(dur<90)).astype(int)
    d['dur_3_6m']=((dur>=90)&(dur<180)).astype(int); d['dur_6_1y']=((dur>=180)&(dur<365)).astype(int)
    d['dur_1_2y']=((dur>=365)&(dur<730)).astype(int); d['dur_gt2y']=(dur>=730).astype(int)
    d['is_new_acct']=(np.nan_to_num(d['acct_age_days'],nan=9999)<30).astype(int)
    d['is_late_order']=(np.nan_to_num(d['order_to_start'],nan=0)>30).astype(int)
    d['billing_months']=df['période_de_facturation'].apply(billing_months).values
    d['billing_cycles_yr']=12/(pd.Series(d['billing_months']).replace(0,np.nan).values)
    d['is_paid']=(df['payant'].astype(str).str.upper().str.strip()=='OUI').astype(int).values
    d['daily_revenue']=d['total_annuel']/(np.where(d['contract_len_days']==0,np.nan,d['contract_len_days'])+eps)
    cmd=df['commande'].astype(str).str.lower().str.strip()
    d['cmd_len']=cmd.str.len().values; d['cmd_nwords']=cmd.str.split().str.len().values
    d['cmd_renew']=cmd.str.contains(r'ren|renouv',regex=True).astype(int).values
    d['cmd_new']=cmd.str.contains(r'nouv|new|creat|créat',regex=True).astype(int).values
    d['cmd_modif']=cmd.str.contains(r'modif|chang',regex=True).astype(int).values
    d['cmd_has_num']=cmd.str.contains(r'\d',regex=True).astype(int).values
    for c in CAT_COLS:
        d[c]=df[c].astype(str).str.strip().str.lower().values
    return pd.DataFrame(d,index=df.index)

# ---------- encoders ----------
def smooth_te(tr_vals,tr_y,apply_vals,alpha=25):
    gm=tr_y.mean()
    s=pd.DataFrame({'v':tr_vals,'t':tr_y}).groupby('v')['t'].agg(['mean','count'])
    enc=((s['mean']*s['count']+alpha*gm)/(s['count']+alpha)).to_dict()
    return np.array([enc.get(v,gm) for v in apply_vals],dtype=float)

def make_label_encoder(train_base):
    maps={c:{k:i for i,k in enumerate(pd.Categorical(train_base[c].astype(str)).categories)} for c in CAT_COLS}
    def apply(df):
        df=df.copy()
        for c in CAT_COLS: df[c]=df[c].astype(str).map(maps[c]).fillna(-1).astype(float)
        return df
    return apply

def add_te_freq(X_tr,y_tr,others,n_oof=5):
    """OOF target+freq encoding on train; full-train means applied to others. No interactions."""
    X_tr=X_tr.reset_index(drop=True).copy()
    outs=[o.reset_index(drop=True).copy() for o in others]
    skf=StratifiedKFold(n_oof,shuffle=True,random_state=1)
    for col in TE_COLS:
        oof=np.full(len(X_tr),np.nan)
        for ti,vi in skf.split(X_tr,y_tr):
            oof[vi]=smooth_te(X_tr[col].values[ti],y_tr[ti],X_tr[col].values[vi])
        X_tr[col+'_te']=oof
        for o in outs: o[col+'_te']=smooth_te(X_tr[col].values,y_tr,o[col].values)
        fr=pd.Series(X_tr[col].values).value_counts(normalize=True).to_dict()
        X_tr[col+'_freq']=pd.Series(X_tr[col].values).map(fr).fillna(0).values
        for o in outs: o[col+'_freq']=pd.Series(o[col].values).map(fr).fillna(0).values
    return X_tr, outs

def rk(p): return rankdata(p)/len(p)
def clean_num(df): return df.replace([np.inf,-np.inf],np.nan)
def cat_strs(df):
    df=df.copy()
    for c in df.columns:
        if c not in CAT_COLS: df[c]=df[c].replace([np.inf,-np.inf],np.nan).fillna(-999)
    return df

LGB_P=dict(objective='binary',metric='auc',learning_rate=0.02,num_leaves=31,min_child_samples=20,
           subsample=0.8,subsample_freq=1,colsample_bytree=0.7,reg_alpha=1.0,reg_lambda=2.0,
           n_estimators=4000,verbose=-1,n_jobs=-1)
def xgb_model(n): return xgb.XGBClassifier(n_estimators=n,learning_rate=0.02,max_depth=5,subsample=0.8,
           colsample_bytree=0.7,reg_alpha=1,reg_lambda=2,verbosity=0)
def cat_model(n,cidx,seed=SEED): return CatBoostClassifier(iterations=n,learning_rate=0.03,depth=6,
           l2_leaf_reg=5,cat_features=cidx,random_seed=seed,verbose=0,train_dir='/tmp/cat')

# ══════════════════════════════════════════════════════════════════
# LOAD
# ══════════════════════════════════════════════════════════════════
try:
    BASE='/kaggle/input/customer-churn-prediction-ai-fest-icosnet-challenge/'
    tr=pd.read_csv(BASE+'train.csv'); te=pd.read_csv(BASE+'test.csv')
except FileNotFoundError:
    import glob
    f=glob.glob('/kaggle/input/**/train.csv',recursive=True)
    if f:
        BASE=f[0].rsplit('/',1)[0]+'/'
        tr=pd.read_csv(BASE+'train.csv'); te=pd.read_csv(BASE+'test.csv')
    else:
        tr=pd.read_csv('train.csv'); te=pd.read_csv('test.csv')

y=tr['churn'].values; test_ids=te['id'].values
print(f"Train {tr.shape}  Test {te.shape}  Churn {y.mean():.2%}")

REF=pd.concat([parse_dt(tr['créé_de_la_commande']),parse_dt(te['créé_de_la_commande'])]).max()+pd.Timedelta(days=30)
base_tr=fe_base(tr,REF); base_te=fe_base(te,REF)
for c in ['total_annuel','montant_ht_commande','montant_ttc_commande']:   # winsorize on train pctiles
    lo,hi=base_tr[c].quantile(0.01),base_tr[c].quantile(0.99)
    base_tr[c]=base_tr[c].clip(lo,hi); base_te[c]=base_te[c].clip(lo,hi)

# honest holdout: contract-start date
db=parse_date(tr['date_début_contrat']); order=db.sort_values().index
cut=int(len(tr)*0.8); TRI,VAI=order[:cut].tolist(),order[cut:].tolist()

# ══════════════════════════════════════════════════════════════════
# TIME-HOLDOUT: honest AUC + iteration calibration
# ══════════════════════════════════════════════════════════════════
ytr,yva=y[TRI],y[VAI]
Xtr,(Xva,)=add_te_freq(base_tr.iloc[TRI],ytr,[base_tr.iloc[VAI]])
enc=make_label_encoder(Xtr); Xtr_e=clean_num(enc(Xtr)); Xva_e=clean_num(enc(Xva))
cidx=[Xtr.columns.tolist().index(c) for c in CAT_COLS]

ml=lgb.LGBMClassifier(**LGB_P,random_state=SEED)
ml.fit(Xtr_e,ytr,eval_set=[(Xva_e,yva)],callbacks=[lgb.early_stopping(200,verbose=False)])
mx=xgb_model(3000); mx.set_params(eval_metric='auc',early_stopping_rounds=200)
mx.fit(Xtr_e,ytr,eval_set=[(Xva_e,yva)],verbose=False)
mc=cat_model(3000,cidx); mc.set_params(eval_metric='AUC',early_stopping_rounds=200)
mc.fit(cat_strs(Xtr),ytr,eval_set=(cat_strs(Xva),yva))
pl,px,pc=ml.predict_proba(Xva_e)[:,1],mx.predict_proba(Xva_e)[:,1],mc.predict_proba(cat_strs(Xva))[:,1]
print(f"\nTIME-HOLDOUT AUC  LGB={roc_auc_score(yva,pl):.4f}  XGB={roc_auc_score(yva,px):.4f}  CAT={roc_auc_score(yva,pc):.4f}")
print(f"TIME-HOLDOUT AUC  BLEND={roc_auc_score(yva,(rk(pl)+rk(px)+rk(pc))/3):.4f}   <- trust this, ~+-0.01 noise")
li=max(200,int(ml.best_iteration_*1.25)); xi=max(200,int(mx.best_iteration*1.25)); ci=max(200,int(mc.get_best_iteration()*1.25))
print(f"Calibrated iters  LGB={li} XGB={xi} CAT={ci}")

# ══════════════════════════════════════════════════════════════════
# FINAL: full-data OOF encoding, 4-seed average, rank blend
# ══════════════════════════════════════════════════════════════════
Xf,(Xf_te,)=add_te_freq(base_tr,y,[base_te])
enc=make_label_encoder(Xf); Xf_e=clean_num(enc(Xf)); Xf_te_e=clean_num(enc(Xf_te))
cidx=[Xf.columns.tolist().index(c) for c in CAT_COLS]
SEEDS=[42,7,2024,1337]
pL=np.zeros(len(te)); pX=np.zeros(len(te)); pC=np.zeros(len(te))
for s in SEEDS:
    m=lgb.LGBMClassifier(**{**LGB_P,'n_estimators':li,'random_state':s}); m.fit(Xf_e,y)
    pL+=m.predict_proba(Xf_te_e)[:,1]/len(SEEDS)
    m=xgb_model(xi); m.set_params(random_state=s); m.fit(Xf_e,y)
    pX+=m.predict_proba(Xf_te_e)[:,1]/len(SEEDS)
    m=cat_model(ci,cidx,seed=s); m.fit(cat_strs(Xf),y)
    pC+=m.predict_proba(cat_strs(Xf_te))[:,1]/len(SEEDS)

final=(rk(pL)+rk(pX)+rk(pC))/3
pd.DataFrame({'id':test_ids,'churn':final}).to_csv('submission.csv',index=False)
print(f"\nsubmission.csv saved | rows {len(final)} | min {final.min():.3f} mean {final.mean():.3f} max {final.max():.3f}")
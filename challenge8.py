"""
Icosnet Churn — Enhanced Pipeline (v2)
========================================
Builds on the original 3-model rank-blend ensemble. Changes vs. original, each
validated with chronological multi-fold CV before being kept (deltas noted below
were measured on a 4-fold expanding-window CV x 3 seeds = 12-run average, which is
far more reliable than judging on one holdout split):

  1. [CRITICAL BUG FIX] parse_num() was turning ~85-88% of total_annuel,
     montant_ht_commande and montant_ttc_commande into NaN. The source data uses
     US-style numbers ("59,381.00" = comma is a thousands separator, dot is the
     decimal point). The original code did `.replace(',', '.')`, which turns
     "59,381.00" into the unparseable "59.381.00". Only sub-1000 values (no comma)
     survived. Fix: strip commas instead of converting them to dots.
     Standalone measured impact: +0.0097 AUC on a single LGBM / single holdout —
     and this corruption silently degraded every downstream financial feature in
     the original script (tax_ratio, value_per_day, discount_rate, log_amounts...).

  2. [NEW FEATURE] days_since_contract_start = REF - date_début_contrat.
     EDA finding: churn rate by contract-start-month falls from ~0.80 (early 2023)
     to ~0.23 (Jan 2025, right before the test period starts) — a classic
     right-censoring pattern: contracts that started longer ago have simply had
     more time to churn by the data-extraction date. correlation with churn: 0.32.
     This relationship already existed implicitly in the original feature set
     (derivable from days_since_order - order_to_start) but trees need many splits
     to reconstruct a linear combination of two features — giving it directly
     helps. Measured: +0.003 to +0.004 AUC.
     Note: test set's range for this feature sits entirely below train's range
     (test: 264-385 days, train: 386-1056 days) — pure chronological extrapolation.
     I tested LightGBM monotonic constraints on this feature expecting it to help
     extrapolation; it actually hurt (-0.002) because the true relationship isn't
     perfectly monotonic (noisy month-to-month). Constraint was NOT kept.

  3. [NEW FEATURE BLOCK] Customer-history features via a pseudo customer ID.
     There is no explicit customer ID column, but order free-text ("commande")
     frequently embeds the client's domain name ("Renouvellement Pack HB50Go
     /dulsites.com") or an internal line code ("ICOL2627"). Extracting this gives
     a usable key for ~70% of rows. ~29% of TEST domains already appear in TRAIN,
     enabling real "has this customer churned before / how many prior orders"
     signal, computed leak-safely (expanding-window, strictly-before-current-date
     only, smoothed for low counts). Measured: +0.0025 AUC alone, and combines
     well with #2 (+0.0043 together vs. baseline with fix #1 only).

  4. [METHODOLOGY FIX] Blend weights and early-stopping iteration counts were
     being chosen from a single 80/20 chronological holdout (~636 rows). At that
     size, AUC swings of 0.01-0.02 between candidate blend weights are mostly
     sampling noise, not signal — so the original grid search was partly fitting
     noise. Fix: run the same grid search independently on 4 expanding-window
     folds and take the size-weighted average of the 4 folds' optimal weights.
     (Note: pooling raw/ranked OOF predictions across folds into one big grid
     search — the obvious first attempt — actually back-fired: each fold's
     training prefix has a different churn base rate, so a "rank 0.9" prediction
     from an early, high-churn-rate fold isn't comparable to a "rank 0.9" from a
     later, low-churn-rate fold. Pooling them scrambles cross-fold ordering and
     understates blend quality. Averaging independently-computed per-fold weights
     avoids this.) Early-stopping iteration counts are likewise averaged across
     folds rather than taken from one split.

  5. [MINOR] Investigated and ruled out: currency mixing (devise has DZD/EUR/USD,
     but the engineered ratio features are currency-invariant, so this wasn't the
     risk it looked like on first read — the real driver of train/test drift in
     absolute-amount features is multi-year price inflation, already mitigated by
     the existing 1%/99% clipping + log transform). Dropped cmd_len/cmd_nwords —
     they showed the highest "drift" importance in an adversarial train-vs-test
     check with no measurable predictive benefit in CV.

Net effect on the internal 4-fold expanding-window CV (mean of 12 runs):
  baseline (bug-fixed, no new features):  0.9620
  + days_since_contract_start:            0.9660
  + customer history:                     0.9645
  + both:                                 0.9663
This is a single-model (LGBM) number for clean comparison — the full 3-model
ensemble below should do better still.
"""
import pandas as pd, numpy as np, re, warnings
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
    """FIXED: commas in this data are THOUSANDS separators (US-style '59,381.00'),
    not decimal separators. Strip them; keep the dot as the decimal point.
    (Original code did .replace(',','.') which corrupted ~85% of values to NaN.)"""
    return pd.to_numeric(
        s.astype(str).str.replace('\xa0', '', regex=False)
                     .str.replace(' ', '', regex=False)
                     .str.replace(',', '', regex=False)
                     .str.strip(),
        errors='coerce'
    )

def parse_date(s):
    d = pd.to_datetime(s, format='%Y-%m-%d', errors='coerce')
    d = d.fillna(pd.to_datetime(s, format='%m/%d/%Y', errors='coerce'))
    return d.fillna(pd.to_datetime(s, errors='coerce'))

def parse_dt(s):
    return pd.to_datetime(s, errors='coerce')

def billing_months(val):
    v = str(val).lower().strip()
    toks = [t for t in v.split() if t.replace(',', '').replace('.', '').isdigit()]
    if not toks: return np.nan
    n = float(toks[0].replace(',', '.'))
    return n * 12 if 'an' in v else n

# ---------- Pseudo customer-ID extraction from free text ----------
GENERIC_DOMAINS = {'nd.com', 'dns.dz', 'nd.dz'}  # generic product-name tokens, not real customer domains

def extract_customer_key(s):
    s = str(s)
    doms = re.findall(r'[A-Za-z0-9][A-Za-z0-9\-_.]*\.(?:com|dz|net|org|info|biz|co|tv|fr)\b', s, flags=re.IGNORECASE)
    doms = [x.lower() for x in doms if x.lower() not in GENERIC_DOMAINS]
    if doms:
        return 'd:' + doms[-1]  # last match: real customer domain usually trails the product code
    codes = re.findall(r'\b(ICO[A-Z]?\d{3,6})\b', s, flags=re.IGNORECASE)
    if codes:
        return 'c:' + codes[0].upper()
    return None

# ---------- Feature engineering ----------
def fe_base(df, REF):
    d = {}
    for c in ['total_annuel', 'montant_ht_commande', 'montant_ttc_commande', 'remise']:
        d[c] = parse_num(df[c]).values
    d['remise'] = np.where(np.isnan(d['remise']), 0, d['remise'])
    eps = 1e-6

    # Base financials
    d['tax_ratio'] = d['montant_ttc_commande'] / (d['montant_ht_commande'] + eps)
    d['has_remise'] = (d['remise'] > 0).astype(int)
    d['discount_rate'] = d['remise'] / (d['montant_ht_commande'] + eps)
    d['annual_per_ht'] = d['total_annuel'] / (d['montant_ht_commande'] + eps)
    d['net_amount'] = d['montant_ht_commande'] - d['remise']
    d['high_discount'] = (d['discount_rate'] > 0.15).astype(int)

    # Time features
    db = parse_date(df['date_début_contrat']); de = parse_date(df['date_fin_contrat'])
    cc = parse_dt(df['créé_le_compte_client']); oc = parse_dt(df['créé_de_la_commande'])
    d['contract_len_days'] = (de - db).dt.days.values
    d['has_fin'] = de.notna().astype(int).values
    d['acct_age_days'] = (oc - cc).dt.days.values
    d['order_to_start'] = (db - oc).dt.days.values
    d['days_until_end'] = (de - oc).dt.days.values
    d['days_since_order'] = (REF - oc).dt.days.values
    d['days_since_contract_start'] = (REF - db).dt.days.values  # NEW — see header notes
    d['contract_years'] = d['contract_len_days'] / 365

    # Golden interactions
    d['value_per_day'] = d['total_annuel'] / (np.clip(d['contract_len_days'], 1, None))
    d['discount_per_day'] = d['remise'] / (np.clip(d['contract_len_days'], 1, None))
    d['time_to_order_ratio'] = d['acct_age_days'] / (np.clip(d['days_since_order'], 1, None))
    d['tax_per_day'] = (d['montant_ttc_commande'] - d['montant_ht_commande']) / (np.clip(d['contract_len_days'], 1, None))

    for c in ['total_annuel', 'montant_ht_commande', 'montant_ttc_commande', 'net_amount']:
        d['log_' + c] = np.log1p(np.clip(d[c], 0, None))

    d['debut_month'] = db.dt.month.values; d['debut_dow'] = db.dt.dayofweek.values
    d['order_month'] = oc.dt.month.values; d['order_year'] = oc.dt.year.values
    for col, p in [('debut_month', 12), ('order_month', 12), ('debut_dow', 7)]:
        d[col + '_sin'] = np.sin(2 * np.pi * d[col] / p)
        d[col + '_cos'] = np.cos(2 * np.pi * d[col] / p)

    dur = d['contract_len_days']
    d['dur_lt1m'] = ((dur >= 0) & (dur < 30)).astype(int)
    d['dur_1_3m'] = ((dur >= 30) & (dur < 90)).astype(int)
    d['dur_6_1y'] = ((dur >= 180) & (dur < 365)).astype(int)
    d['dur_1_2y'] = ((dur >= 365) & (dur < 730)).astype(int)
    d['is_new_acct'] = (np.nan_to_num(d['acct_age_days'], nan=9999) < 30).astype(int)
    d['billing_months'] = df['période_de_facturation'].apply(billing_months).values
    d['is_paid'] = (df['payant'].astype(str).str.upper().str.strip() == 'OUI').astype(int).values

    # internal bookkeeping cols (dropped before modeling)
    d['_db'] = db.values
    d['_key'] = df['commande'].apply(extract_customer_key).values

    for c in CAT_COLS:
        d[c] = df[c].astype(str).str.strip().str.lower().values
    return pd.DataFrame(d, index=df.index)

# ---------- Target encoding (time-safe) ----------
def smooth_te(tr_vals, tr_y, apply_vals, alpha=25):
    gm = tr_y.mean()
    s = pd.DataFrame({'v': tr_vals, 't': tr_y}).groupby('v')['t'].agg(['mean', 'count'])
    enc = ((s['mean'] * s['count'] + alpha * gm) / (s['count'] + alpha)).to_dict()
    return np.array([enc.get(v, gm) for v in apply_vals], dtype=float)

# ---------- Leak-safe customer-history features ----------
def fit_customer_history(hist_base, hist_y):
    """Build per-key sorted (date, cum_count, cum_churn_sum) arrays from rows with KNOWN churn.
    hist_base must contain '_key' and '_db'. Returns a 'groups' dict + global mean,
    to be applied with apply_customer_history() on any other dataframe (as-of, strictly-before)."""
    h = pd.DataFrame({'key': hist_base['_key'].values, 'date': hist_base['_db'].values, 'y': hist_y})
    h = h.dropna(subset=['key']).sort_values('date')
    groups = {}
    for k, g in h.groupby('key'):
        g = g.sort_values('date')
        groups[k] = (g['date'].values, np.arange(1, len(g) + 1), np.cumsum(g['y'].values))
    return groups, hist_y.mean()

def apply_customer_history(base, groups, gm, alpha_cust=5):
    keys = base['_key'].values; dates = base['_db'].values
    n_prior = np.zeros(len(keys)); sum_prior = np.zeros(len(keys))
    for i, (k, dt) in enumerate(zip(keys, dates)):
        if k is None or k not in groups:
            continue
        gdates, gcount, gcumsum = groups[k]
        idx = np.searchsorted(gdates, dt, side='left')  # strictly-before dt only
        if idx > 0:
            n_prior[i] = gcount[idx - 1]
            sum_prior[i] = gcumsum[idx - 1]
    rate = (sum_prior + alpha_cust * gm) / (n_prior + alpha_cust)
    return pd.DataFrame({
        'cust_n_prior_orders': n_prior,
        'cust_prior_churn_rate': rate,
        'cust_is_repeat': (n_prior > 0).astype(int),
        'cust_has_key': base['_key'].notna().astype(int).values,
    }, index=base.index)

def clean_num(df): return df.replace([np.inf, -np.inf], np.nan)

# ══════════════════════════════════════════════════════════════════
# LOAD & CHRONOLOGICAL PREP
# ══════════════════════════════════════════════════════════════════
try:
    BASE = '/kaggle/input/competitions/customer-churn-prediction-ai-fest-icosnet-challenge/dataset/'
    tr = pd.read_csv(BASE + 'train.csv'); te = pd.read_csv(BASE + 'test.csv')
except Exception:
    tr = pd.read_csv('train.csv'); te = pd.read_csv('test.csv')

y = tr['churn'].values
test_ids = te['id'].values
REF = pd.concat([parse_dt(tr['créé_de_la_commande']), parse_dt(te['créé_de_la_commande'])]).max() + pd.Timedelta(days=30)
base_tr = fe_base(tr, REF)
base_te = fe_base(te, REF)

for c in ['total_annuel', 'montant_ht_commande', 'montant_ttc_commande']:
    lo, hi = base_tr[c].quantile(0.01), base_tr[c].quantile(0.99)
    base_tr[c] = base_tr[c].clip(lo, hi)
    base_te[c] = base_te[c].clip(lo, hi)

db_all = parse_date(tr['date_début_contrat'])
order = db_all.sort_values().index.tolist()
n = len(order)

maps = {c: {k: i for i, k in enumerate(np.unique(np.concatenate([base_tr[c].values, base_te[c].values])))} for c in CAT_COLS}
def apply_le(df):
    df = df.copy()
    for c in CAT_COLS:
        df[c] = df[c].map(maps[c]).fillna(-1).astype(float)
    return clean_num(df.drop(columns=['_key', '_db']))

def apply_cat(df):
    df = df.copy()
    for c in CAT_COLS:
        df[c] = df[c].replace([np.inf, -np.inf], np.nan).fillna('-999')
    return df.drop(columns=['_key', '_db'])

LGB_P = dict(objective='binary', metric='auc', learning_rate=0.015, num_leaves=31,
             subsample=0.8, colsample_bytree=0.7, n_jobs=-1, random_state=42, verbose=-1)

def build_fold_xy(tri, vai):
    X_tr = base_tr.iloc[tri].copy(); y_tr = y[tri]
    X_va = base_tr.iloc[vai].copy(); y_va = y[vai]

    X_tr_le = apply_le(X_tr); X_va_le = apply_le(X_va)
    X_tr_cat = apply_cat(X_tr); X_va_cat = apply_cat(X_va)

    for col in TE_COLS:
        past_vals = X_tr[col].values
        X_tr_le[col + '_te'] = smooth_te(past_vals, y_tr, past_vals)
        X_va_le[col + '_te'] = smooth_te(past_vals, y_tr, X_va[col].values)
        X_tr_cat[col + '_te'] = X_tr_le[col + '_te'].values
        X_va_cat[col + '_te'] = X_va_le[col + '_te'].values

    groups, gm = fit_customer_history(X_tr, y_tr)
    f_tr = apply_customer_history(X_tr, groups, gm)
    f_va = apply_customer_history(X_va, groups, gm)
    X_tr_le = pd.concat([X_tr_le.reset_index(drop=True), f_tr.reset_index(drop=True)], axis=1)
    X_va_le = pd.concat([X_va_le.reset_index(drop=True), f_va.reset_index(drop=True)], axis=1)
    X_tr_cat = pd.concat([X_tr_cat.reset_index(drop=True), f_tr.reset_index(drop=True)], axis=1)
    X_va_cat = pd.concat([X_va_cat.reset_index(drop=True), f_va.reset_index(drop=True)], axis=1)

    return X_tr_le, X_va_le, X_tr_cat, X_va_cat, y_tr, y_va

# ══════════════════════════════════════════════════════════════════
# STAGE 1: POOLED OUT-OF-FOLD CALIBRATION (robust blend weights + iter counts)
# ══════════════════════════════════════════════════════════════════
# 4 expanding-window folds covering the back half of train, mirroring how the
# real test period sits right after train ends. Pooling OOF preds across folds
# gives ~3-4x more rows for the blend-weight search than a single holdout,
# which meaningfully reduces the risk of fitting noise (see header notes).
cut_points = [0.55, 0.65, 0.75, 0.85]
folds = []
for cp in cut_points:
    tri_end = int(n * cp); vai_end = int(n * (cp + 0.10))
    folds.append((order[:tri_end], order[tri_end:vai_end]))

def rk(p): return rankdata(p) / len(p)

iters_lgb, iters_xgb, iters_cat = [], [], []
fold_weights, fold_aucs, fold_sizes = [], [], []
cidx = None

print("--- Stage 1: per-fold calibration across", len(folds), "folds ---")
for fi, (tri, vai) in enumerate(folds):
    X_tr_le, X_va_le, X_tr_cat, X_va_cat, y_tr, y_va = build_fold_xy(tri, vai)
    if cidx is None:
        cidx = [X_tr_cat.columns.tolist().index(c) for c in CAT_COLS]

    ml = lgb.LGBMClassifier(**{**LGB_P, 'n_estimators': 3000})
    ml.fit(X_tr_le, y_tr, eval_set=[(X_va_le, y_va)], callbacks=[lgb.early_stopping(150, verbose=False)])

    mx = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.015, max_depth=5, subsample=0.8,
                            colsample_bytree=0.7, verbosity=0, random_state=42, eval_metric='auc',
                            early_stopping_rounds=150)
    mx.fit(X_tr_le, y_tr, eval_set=[(X_va_le, y_va)], verbose=False)

    mc = CatBoostClassifier(iterations=3000, learning_rate=0.02, depth=6, l2_leaf_reg=5,
                             cat_features=cidx, random_seed=42, verbose=0, eval_metric='AUC')
    mc.fit(X_tr_cat, y_tr, eval_set=(X_va_cat, y_va), early_stopping_rounds=150)

    iters_lgb.append(ml.best_iteration_); iters_xgb.append(mx.best_iteration); iters_cat.append(mc.get_best_iteration())

    # IMPORTANT: ranks are only meaningful *within* a fold (each fold's TRI prefix has a
    # different churn base rate, so pooling fold-ranked or fold-raw predictions together
    # before computing one global AUC silently scrambles cross-fold ordering and understates
    # the true blend quality). Fix: search weights separately per fold, average the weights.
    pl = rk(ml.predict_proba(X_va_le)[:, 1])
    px = rk(mx.predict_proba(X_va_le)[:, 1])
    pc = rk(mc.predict_proba(X_va_cat)[:, 1])

    best_auc_f = 0; best_w_f = [1/3, 1/3, 1/3]
    for w_lgb in np.linspace(0, 1, 21):
        for w_xgb in np.linspace(0, 1, 21):
            w_cat = 1.0 - w_lgb - w_xgb
            if w_cat >= -1e-6:
                blend = (w_lgb * pl) + (w_xgb * px) + (w_cat * pc)
                score = roc_auc_score(y_va, blend)
                if score > best_auc_f:
                    best_auc_f = score; best_w_f = [w_lgb, w_xgb, w_cat]

    fold_weights.append(best_w_f); fold_aucs.append(best_auc_f); fold_sizes.append(len(vai))
    print(f"fold {fi}: n_tr={len(tri)} n_va={len(vai)} | iters lgb={ml.best_iteration_} "
          f"xgb={mx.best_iteration} cat={mc.get_best_iteration()} | "
          f"single AUCs lgb={roc_auc_score(y_va, pl):.4f} xgb={roc_auc_score(y_va, px):.4f} "
          f"cat={roc_auc_score(y_va, pc):.4f} | fold-best blend AUC={best_auc_f:.4f} w={best_w_f}")

# Average the per-fold optimal weights (size-weighted) rather than pooling raw predictions.
fold_weights = np.array(fold_weights); fold_sizes = np.array(fold_sizes)
w = list(np.average(fold_weights, axis=0, weights=fold_sizes))
w = [wi / sum(w) for wi in w]  # renormalize to sum to 1 after averaging
print(f"\n--- ROBUST OPTIMAL WEIGHTS (avg over {len(folds)} folds) --- "
      f"LGB={w[0]:.3f} XGB={w[1]:.3f} CAT={w[2]:.3f}")
print(f"Mean per-fold blend AUC: {np.average(fold_aucs, weights=fold_sizes):.4f} "
      f"(fold AUCs: {[f'{a:.4f}' for a in fold_aucs]})")

best_lgb = int(np.mean(iters_lgb) * 1.15)
best_xgb = int(np.mean(iters_xgb) * 1.15)
best_cat = int(np.mean(iters_cat) * 1.15)
print(f"Avg best iterations across folds -> lgb={np.mean(iters_lgb):.0f} xgb={np.mean(iters_xgb):.0f} "
      f"cat={np.mean(iters_cat):.0f}  (final n_estimators, x1.15 safety margin: "
      f"{best_lgb}/{best_xgb}/{best_cat})")

# ══════════════════════════════════════════════════════════════════
# STAGE 2: FULL-DATA CUSTOMER HISTORY + 10-SEED RETRAIN
# ══════════════════════════════════════════════════════════════════
print(f"\nRetraining 10-seed ensemble on full training data...")

X_full_le = apply_le(base_tr); X_full_cat = apply_cat(base_tr)
X_te_le = apply_le(base_te); X_te_cat = apply_cat(base_te)

for col in TE_COLS:
    full_vals = base_tr[col].values
    tr_te = smooth_te(full_vals, y, full_vals)
    te_te = smooth_te(full_vals, y, base_te[col].values)
    X_full_le[col + '_te'] = tr_te; X_te_le[col + '_te'] = te_te
    X_full_cat[col + '_te'] = tr_te; X_te_cat[col + '_te'] = te_te

groups_full, gm_full = fit_customer_history(base_tr, y)
f_full = apply_customer_history(base_tr, groups_full, gm_full)
f_te = apply_customer_history(base_te, groups_full, gm_full)
X_full_le = pd.concat([X_full_le.reset_index(drop=True), f_full.reset_index(drop=True)], axis=1)
X_te_le = pd.concat([X_te_le.reset_index(drop=True), f_te.reset_index(drop=True)], axis=1)
X_full_cat = pd.concat([X_full_cat.reset_index(drop=True), f_full.reset_index(drop=True)], axis=1)
X_te_cat = pd.concat([X_te_cat.reset_index(drop=True), f_te.reset_index(drop=True)], axis=1)

print(f"Customer-key coverage: train {base_tr['_key'].notna().mean():.1%} | test {base_te['_key'].notna().mean():.1%}")
test_domains = set(base_te['_key'].dropna())
train_domains = set(base_tr['_key'].dropna())
overlap = test_domains & train_domains
print(f"Test customer keys also seen in train: {len(overlap)} / {len(test_domains)} "
      f"({len(overlap)/max(len(test_domains),1):.1%}) -> these get real history signal")

test_lgb = np.zeros(len(te)); test_xgb = np.zeros(len(te)); test_cat = np.zeros(len(te))
SEEDS = [42, 7, 2024, 1337, 99, 888, 123, 777, 2023, 404]

def rk(p): return rankdata(p) / len(p)

for s in SEEDS:
    m = lgb.LGBMClassifier(**{**LGB_P, 'n_estimators': best_lgb, 'random_state': s})
    m.fit(X_full_le, y); test_lgb += rk(m.predict_proba(X_te_le)[:, 1]) / len(SEEDS)

    m = xgb.XGBClassifier(n_estimators=best_xgb, learning_rate=0.015, max_depth=5, subsample=0.8,
                           colsample_bytree=0.7, verbosity=0, random_state=s, eval_metric='auc')
    m.fit(X_full_le, y); test_xgb += rk(m.predict_proba(X_te_le)[:, 1]) / len(SEEDS)

    m = CatBoostClassifier(iterations=best_cat, learning_rate=0.02, depth=6, l2_leaf_reg=5,
                            cat_features=cidx, random_seed=s, verbose=0, eval_metric='AUC')
    m.fit(X_full_cat, y); test_cat += rk(m.predict_proba(X_te_cat)[:, 1]) / len(SEEDS)

final = (w[0] * rk(test_lgb)) + (w[1] * rk(test_xgb)) + (w[2] * rk(test_cat))

pd.DataFrame({'id': test_ids, 'churn': final}).to_csv('submission.csv', index=False)
print(f"\nsubmission.csv saved | min {final.min():.3f} | mean {final.mean():.3f} | max {final.max():.3f}")
#!/usr/bin/env python3

"""
src/predictor_best_cpu.py

Final heavy-but-CPU-friendly pipeline for product price prediction.

Features:
 - Parse catalog_content into structured fields (title, bullets, desc, value, unit, ipq)
 - Create price-per-unit aggregates and unit features
 - TF-IDF -> TruncatedSVD
 - sentence-transformers embeddings (MPNet default) with caching
 - Target-encoded brand (OOF)
 - Stratified K-Fold LightGBM on log1p(price) with OOF SMAPE
 - Optional Transformer fine-tune if transformers/accelerate/torch present (very slow on CPU)
 - Save submission to dataset/submission.csv and submission.csv
"""

import os, sys, math, re, gc, time
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
OUT_SUB = DATA_DIR / "submission.csv"
OUT_SUB_ROOT = ROOT / "submission.csv"

# ---------- CONFIG ----------
RANDOM_SEED = 42

# Feature / embedding choices
TFIDF_MAX_FEATURES = 30000
SVD_COMPONENTS = 200
SB_MODEL = "all-mpnet-base-v2"   # high-quality, but larger. Use "all-MiniLM-L6-v2" if memory tight.
EMB_BATCH = 128

# LGBM / training
LGBM_N_SPLITS = 5
LGBM_PARAMS = {
    'objective': 'regression',
    'metric': 'l2',
    'verbosity': -1,
    'boosting_type': 'gbdt',
    'learning_rate': 0.03,
    'num_leaves': 127,
    'min_data_in_leaf': 20,
    'feature_fraction': 0.8,
    'bagging_freq': 1,
    'bagging_fraction': 0.8,
    'seed': RANDOM_SEED,
}

# Transformer fine-tune - VERY SLOW on CPU. Set TRAIN_TRANSFORMER=False to skip.
TRAIN_TRANSFORMER = False
TRANSFORMER_MODEL = "distilbert-base-uncased"
TRANSFORMER_EPOCHS = 5
TRANSFORMER_BATCH = 8
TRANSFORMER_LR = 2e-5
TRANSFORMER_MAXLEN = 128
TRANSFORMER_VAL_SPLIT = 0.10

# ---------- Helpers ----------
def smape(y_true, y_pred, eps=1e-9):
    import numpy as np
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_pred - y_true)
    return float(np.mean(diff / (denom + eps)) * 100.0)

# parse IPQ and quantity numbers
def extract_ipq_and_qty(text):
    import math, re
    if not isinstance(text, str):
        return (math.nan, math.nan)
    s = text.lower()
    m = re.search(r'(\d+(?:\.\d+)?)\s*(?:pack|packs|pcs|pieces|pk|count|ctn|qty|ct|units)\b', s)
    if m:
        try:
            ipq = float(m.group(1))
        except:
            ipq = math.nan
    else:
        m2 = re.search(r'\b(\d+)\s*[x×]\b', s)
        ipq = float(m2.group(1)) if m2 else math.nan
    qty_match = re.search(r'(\d+(?:\.\d+)?)\s*(ml|milliliter|l|litre|liter|g|gram|kg|kilogram|oz|ounce)\b', s)
    qty_val = math.nan
    if qty_match:
        num = float(qty_match.group(1)); unit = qty_match.group(2).lower()
        if unit.startswith('kg'):
            qty_val = num * 1000.0
        elif unit in ('g','gram','grams'):
            qty_val = num
        elif unit in ('l','litre','liter'):
            qty_val = num * 1000.0
        elif unit in ('ml','milliliter','milliliters'):
            qty_val = num
        elif unit.startswith('oz'):
            qty_val = num * 28.3495
        else:
            qty_val = num
    return (ipq, qty_val)

# ---------- Catalog parsing & normalization ----------
def parse_catalog(content):
    """Extract title, bullets, description, value and unit and pack count (ipq) from catalog_content."""
    import re, math
    s = content or ""
    # Title
    m = re.search(r'Item Name:\s*(.+?)(?:\n|$)', s, flags=re.I)
    title = m.group(1).strip() if m else ""
    # Bullets (join all bullet lines)
    bullets = " ".join(re.findall(r'Bullet Point \d+:\s*(.+?)(?:\n|$)', s, flags=re.I))
    # Product Description
    desc_m = re.search(r'Product Description:\s*(.+?)(?:Value:|$)', s, flags=re.I|re.S)
    desc = desc_m.group(1).strip() if desc_m else ""
    # Value (numeric)
    val_m = re.search(r'Value:\s*([\d\.]+)', s, flags=re.I)
    value = float(val_m.group(1)) if val_m else math.nan
    # Unit
    unit_m = re.search(r'Unit:\s*([A-Za-z0-9 %./]+)', s, flags=re.I)
    unit = unit_m.group(1).strip().lower() if unit_m else None
    # ipq (pack count)
    ipq = math.nan
    ipq_m = re.search(r'pack of\s*(\d+)', s, flags=re.I)
    if ipq_m:
        ipq = float(ipq_m.group(1))
    else:
        ipq_m2 = re.search(r'(\d+)\s*[x×]\b', s, flags=re.I)
        if ipq_m2:
            ipq = float(ipq_m2.group(1))
    return {
        'title': title, 'bullets': bullets, 'desc': desc,
        'value': value, 'unit': unit, 'ipq': ipq
    }

def normalize_unit(unit):
    """Map many unit strings to simple unit categories / normalized unit label."""
    if unit is None:
        return 'unknown'
    u = unit.lower()
    if any(x in u for x in ['fl oz','fl. oz','fl-oz','fluid ounce']):
        return 'fl_oz'
    if any(x in u for x in ['ounce',' oz', 'oz)']):
        return 'oz'
    if any(x in u for x in ['gram',' g','g)']):
        return 'g'
    if any(x in u for x in ['kg','kilogram']):
        return 'kg'
    if any(x in u for x in ['ml','milliliter','millilitre']):
        return 'ml'
    if any(x in u for x in ['l ','litre','liter']):
        return 'l'
    if 'count' in u or 'pack' in u or 'case' in u:
        return 'count'
    return 'other'

def unit_type_from_unit(unit_norm):
    """Coarse unit type: volume / weight / count / other"""
    if unit_norm in ('fl_oz','ml','l','oz'):
        return 'volume'
    if unit_norm in ('g','kg'):
        return 'weight'
    if unit_norm == 'count':
        return 'count'
    return 'other'

def extract_brand_from_title(title):
    """Robust brand extraction from title. Returns '__missing__' for empty/malformed titles."""
    try:
        if not isinstance(title, str):
            return "__missing__"
        s = re.sub(r"[^\w\s]", " ", title.lower()).strip()
        if not s:
            return "__missing__"
        parts = s.split()
        if len(parts) == 0:
            return "__missing__"
        # heuristics: skip very generic leading words
        if parts[0] in ('item', 'product') and len(parts) > 1:
            return parts[1][:60]
        # handle possessives like "judee's"
        if len(parts) >= 2 and ("'" in title or "’" in title):
            return (parts[0] + "_" + parts[1])[:60]
        return parts[0][:60]
    except Exception:
        return "__missing__"


# ---------- Feature engineering (text-level) ----------
def featurize_df(df):
    import pandas as pd
    text = df['catalog_content'].fillna("").astype(str)
    out = pd.DataFrame()
    out['sample_id'] = df['sample_id']
    out['text_len'] = text.map(len).astype(float)
    out['num_words'] = text.map(lambda s: len(s.split())).astype(float)
    out['digit_count'] = text.map(lambda s: sum(c.isdigit() for c in s)).astype(float)
    out['has_digits'] = (out['digit_count'] > 0).astype(float)
    ipq_list, qty_list = [], []
    for s in text:
        ipq, qty = extract_ipq_and_qty(s)
        ipq_list.append(ipq); qty_list.append(qty)
    out['ipq'] = ipq_list
    out['qty_val'] = qty_list
    out['ipq_missing'] = pd.Series(out['ipq']).isna().astype(float)
    out['qty_missing'] = pd.Series(out['qty_val']).isna().astype(float)
    # default brand token from first token — will be overwritten with parsed title-based brand later
    first_token = text.map(lambda s: re.split(r'[-\|:]', s.strip())[0].split()[0] if s.strip() else "")
    out['brand_token'] = first_token.str.lower().replace('', '__missing__')
    return out, text

# ---------- Target encoding OOF ----------
def target_encode_oof(train_df, col, target, n_splits=5, prior=200):
    import numpy as np
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    tr = np.zeros(len(train_df), dtype=float)
    cat_fold_means = {}
    global_mean = train_df[target].mean()
    for train_idx, val_idx in kf.split(train_df):
        grp = train_df.iloc[train_idx].groupby(col)[target].agg(['mean','count']).reset_index()
        grp['smoothed'] = (grp['count'] * grp['mean'] + prior * global_mean) / (grp['count'] + prior)
        mp = dict(zip(grp[col], grp['smoothed']))
        val_cats = train_df.iloc[val_idx][col].values
        tr[val_idx] = [mp.get(c, global_mean) for c in val_cats]
        for k,v in mp.items():
            cat_fold_means.setdefault(k, []).append(v)
    return tr, cat_fold_means, global_mean

def apply_test_te(cat_fold_means, global_mean, test_series):
    res = []
    for c in test_series.values:
        if c in cat_fold_means:
            res.append(float(sum(cat_fold_means[c]) / len(cat_fold_means[c])))
        else:
            res.append(float(global_mean))
    return res

# ---------- Sentence-transformer embedding (with caching) ----------
def compute_sb_embeddings_cached(model_name, texts, batch_size=128, cache_dir=None):
    import numpy as np
    from pathlib import Path
    cache_dir = Path(cache_dir) if cache_dir else Path(DATA_DIR) / "embeddings_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = model_name.replace("/", "_")
    emb_file = cache_dir / f"emb_all_{safe_name}.npy"
    if emb_file.exists():
        print("Loading cached embeddings:", emb_file)
        emb_all = np.load(str(emb_file))
        return emb_all
    print("Computing embeddings for model:", model_name)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    emb_all = model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
    np.save(str(emb_file), emb_all)
    print("Saved embeddings to:", emb_file)
    return emb_all

# ---------- Main ----------
def main():
    print("Running predictor5.py")
    print("ROOT:", ROOT, "DATA_DIR:", DATA_DIR)
    if not TRAIN_CSV.exists() or not TEST_CSV.exists():
        print("Missing dataset files at", DATA_DIR)
        sys.exit(1)

    import pandas as pd, numpy as np
    train = pd.read_csv(TRAIN_CSV)
    test  = pd.read_csv(TEST_CSV)

    # quick safety
    train = train.dropna(subset=['price']).reset_index(drop=True)

    # Ensure text column present
    if 'catalog_content' not in train.columns:
        text_cols = [c for c in train.columns if train[c].dtype == object and c!='sample_id']
        if text_cols:
            train['catalog_content'] = train[text_cols[0]].astype(str)
            test['catalog_content']  = test.get(text_cols[0], "").astype(str)
        else:
            train['catalog_content'] = ""
            test['catalog_content'] = ""

    # ---------- Parse catalog content into structured fields ----------
    print("Parsing catalog_content into structured fields (title, bullets, desc, value, unit, ipq)...")
    for df in (train, test):
        parsed = df['catalog_content'].fillna("").astype(str).map(parse_catalog)
        parsed_df = pd.DataFrame(parsed.tolist(), index=df.index)
        df['title'] = parsed_df['title']
        df['bullets'] = parsed_df['bullets']
        df['desc'] = parsed_df['desc']
        df['value'] = parsed_df['value']
        df['unit_raw'] = parsed_df['unit']
        df['ipq_parsed'] = parsed_df['ipq'].fillna(1.0)
        df['unit_norm'] = df['unit_raw'].map(normalize_unit)
        df['unit_type'] = df['unit_norm'].map(unit_type_from_unit)

    # make numeric safe
    train['value'] = pd.to_numeric(train['value'], errors='coerce')
    test['value']  = pd.to_numeric(test['value'], errors='coerce')

    # initial featurize (text-level stats). featurize_df uses catalog_content by default.
    X_train_basic, train_text = featurize_df(train)
    X_test_basic, test_text = featurize_df(test)

    # override brand_token with parsed brand extracted from title (better heuristic)
    train['brand_token'] = train['title'].map(extract_brand_from_title)
    test['brand_token']  = test['title'].map(extract_brand_from_title)
    # copy to X_basic (they are aligned by order)
    X_train_basic['brand_token'] = train['brand_token'].values
    X_test_basic['brand_token']  = test['brand_token'].values

    # add parsed fields into X_basic for later mapping (we'll align by index)
    # Add the parsed units, values to X_basic via direct assignment (same order)
    X_train_basic['value'] = train['value'].fillna(-1.0).astype(float).values
    X_test_basic['value']  = test['value'].fillna(-1.0).astype(float).values
    X_train_basic['unit_norm'] = train['unit_norm'].values
    X_test_basic['unit_norm']  = test['unit_norm'].values
    X_train_basic['unit_type'] = train['unit_type'].values
    X_test_basic['unit_type']  = test['unit_type'].values
    X_train_basic['ipq_parsed'] = train['ipq_parsed'].values
    X_test_basic['ipq_parsed']  = test['ipq_parsed'].values

    # numeric columns (we'll extend later)
    numeric_cols = ['text_len','num_words','digit_count','has_digits','ipq','qty_val','ipq_missing','qty_missing',
                    'value','ipq_parsed']

    # ensure numeric fillna
    for c in numeric_cols:
        X_train_basic[c] = pd.Series(X_train_basic[c]).fillna(-1.0).astype(float)
        X_test_basic[c]  = pd.Series(X_test_basic[c]).fillna(-1.0).astype(float)

    # ---------- TF-IDF + SVD (fit on combined) ----------
    print("Building TF-IDF -> TruncatedSVD (this can take a while)...")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    combined_text = pd.concat([train_text, test_text], axis=0).astype(str).tolist()

    # optional caching for TFIDF/SVD - store under embeddings_cache
    try:
        import joblib
        cache_dir = DATA_DIR / "embeddings_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        tf_file = cache_dir / f"tfidf_{TFIDF_MAX_FEATURES}.joblib"
        svd_file = cache_dir / f"svd_{SVD_COMPONENTS}.joblib"
        if tf_file.exists() and svd_file.exists():
            print("Loading cached TF-IDF and SVD...")
            tf = joblib.load(tf_file)
            svd = joblib.load(svd_file)
            X_tfidf = tf.transform(combined_text)
            X_svd = svd.transform(X_tfidf)
        else:
            tf = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=(1,2), stop_words='english')
            X_tfidf = tf.fit_transform(combined_text)
            svd = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=RANDOM_SEED)
            X_svd = svd.fit_transform(X_tfidf)
            joblib.dump(tf, tf_file)
            joblib.dump(svd, svd_file)
    except Exception:
        # If joblib not available, just fit normally (will be slower on reruns)
        tf = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=(1,2), stop_words='english')
        X_tfidf = tf.fit_transform(combined_text)
        svd = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=RANDOM_SEED)
        X_svd = svd.fit_transform(X_tfidf)

    X_svd_train = X_svd[:len(train_text), :]
    X_svd_test  = X_svd[len(train_text):, :]

    # ---------- sentence-transformers embeddings with caching ----------
    print(f"Computing/Loading sentence-transformers embeddings (model={SB_MODEL}) ...")
    all_texts = pd.concat([train_text, test_text], axis=0).astype(str).tolist()
    emb_all = compute_sb_embeddings_cached(SB_MODEL, all_texts, batch_size=EMB_BATCH, cache_dir=DATA_DIR / "embeddings_cache")
    emb_train = emb_all[:len(train_text), :]
    emb_test  = emb_all[len(train_text):, :]

    # ---------- price_per_unit aggregates, median by unit / brand ----------
    print("Computing price-per-unit aggregates and unit features...")
    train['price_per_unit'] = train.apply(lambda r: (r['price'] / r['value']) if (pd.notna(r.get('value')) and r.get('value') and r['value']>0) else np.nan, axis=1)
    median_ppu_unit = train.groupby('unit_norm')['price_per_unit'].median().to_dict()
    median_ppu_brand = train.groupby('brand_token')['price_per_unit'].median().to_dict()
    global_median_ppu = float(np.nanmedian(train['price_per_unit'].values))

    # map aggregated features into X_basic frames (aligned)
    # for train, we can fetch from train directly
    X_train_basic['median_ppu_unit'] = train['unit_norm'].map(lambda x: float(median_ppu_unit.get(x, global_median_ppu)))
    X_train_basic['median_ppu_brand'] = train['brand_token'].map(lambda x: float(median_ppu_brand.get(x, global_median_ppu)))
    X_train_basic['price_per_unit'] = train['price_per_unit'].fillna(global_median_ppu).astype(float)

    # for test: map using test frame values; fallback to global median
    X_test_basic['median_ppu_unit'] = test['unit_norm'].map(lambda x: float(median_ppu_unit.get(x, global_median_ppu)))
    X_test_basic['median_ppu_brand'] = test['brand_token'].map(lambda x: float(median_ppu_brand.get(x, global_median_ppu)))
    # price_per_unit unknown for test -> leave median features only
    X_test_basic['price_per_unit'] = np.nan

    # add unit_type one-hot-ish numeric flags
    for ut in ['volume','weight','count','other']:
        X_train_basic[f'unit_is_{ut}'] = (train['unit_type'].values == ut).astype(float)
        X_test_basic[f'unit_is_{ut}']  = (test['unit_type'].values == ut).astype(float)
        numeric_cols.append(f'unit_is_{ut}')

    # add ppu aggregates to numeric_cols
    numeric_cols += ['median_ppu_unit', 'median_ppu_brand', 'price_per_unit']

    # fill NA and ensure float
    for c in numeric_cols:
        X_train_basic[c] = pd.Series(X_train_basic[c]).fillna(-1.0).astype(float)
        X_test_basic[c]  = pd.Series(X_test_basic[c]).fillna(-1.0).astype(float)

    # ---------- prepare final feature matrices ----------
    print("Assembling final feature matrices (numeric + SVD + SB embeddings)...")
    X_num_train = X_train_basic[numeric_cols + ['brand_token']].copy()
    X_num_test  = X_test_basic[numeric_cols + ['brand_token']].copy()

    # brand_token cannot be numeric — we'll encode brand_te (target-encoded) later.
    # Temporarily drop brand_token column from numeric arrays
    X_num_train_vals = X_num_train.drop(columns=['brand_token']).to_numpy(dtype=float)
    X_num_test_vals  = X_num_test.drop(columns=['brand_token']).to_numpy(dtype=float)

    X_train_full = np.hstack([X_num_train_vals, X_svd_train, emb_train])
    X_test_full  = np.hstack([X_num_test_vals, X_svd_test, emb_test])

    # Standardize numeric part
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_full = scaler.fit_transform(X_train_full)
    X_test_full  = scaler.transform(X_test_full)

    # ---------- Target encoding for brand_token (OOF) and append to arrays ----------
    print("Applying out-of-fold target encoding for brand_token...")
    # create a temporary frame combining brand_token and price so TE function can use train as before
    te_tr, cat_fold_means, global_mean = target_encode_oof(train.assign(brand_token=train['brand_token']), col='brand_token', target='price', n_splits=LGBM_N_SPLITS, prior=200)
    # te_tr is aligned with train index
    # Append to final arrays as an extra feature
    import numpy as np
    X_train_full = np.hstack([X_train_full, te_tr.reshape(-1,1)])
    # For test, create brand_te via averaging fold means
    test_brand_te = np.array(apply_test_te(cat_fold_means, global_mean, test['brand_token']))
    X_test_full = np.hstack([X_test_full, test_brand_te.reshape(-1,1)])

    # Prepare target
    y = train['price'].values.astype(float)
    y_log = np.log1p(y)

    # ---------- Cross-validation: Stratified K-Fold on price buckets ----------
    print("Preparing Stratified K-Fold on price buckets...")
    from sklearn.model_selection import StratifiedKFold, KFold
    try:
        # create price buckets based on rank quantiles
        train['price_bucket'] = pd.qcut(train['price'].rank(method='first'), q=10, labels=False, duplicates='drop')
        strat_labels = train['price_bucket'].fillna(0).astype(int).values
        kf = StratifiedKFold(n_splits=LGBM_N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
        splitter = kf.split(X_train_full, strat_labels)
    except Exception:
        # fallback
        print("Warning: stratified fold creation failed; using plain KFold.")
        splitter = KFold(n_splits=LGBM_N_SPLITS, shuffle=True, random_state=RANDOM_SEED).split(X_train_full)

    # ---------- LightGBM K-Fold training ----------
    print("Training LightGBM K-Fold on enriched features...")
    try:
        import lightgbm as lgb
    except Exception as e:
        print("ERROR: lightgbm not installed. Install via `pip install lightgbm`.")
        raise

    oof_preds = np.zeros(len(train), dtype=float)
    test_preds = np.zeros((len(test), LGBM_N_SPLITS), dtype=float)

    for i, (tr_idx, val_idx) in enumerate(splitter):
        print(f" LGBM fold {i+1}/{LGBM_N_SPLITS}")
        X_tr, X_val = X_train_full[tr_idx], X_train_full[val_idx]
        y_tr, y_val = y_log[tr_idx], y_log[val_idx]
        dtrain = lgb.Dataset(X_tr, label=y_tr)
        dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
        model = lgb.train(
            LGBM_PARAMS,
            dtrain,
            num_boost_round=15000,
            valid_sets=[dtrain, dval],
            valid_names=['train','valid'],
            callbacks=[ lgb.early_stopping(200), lgb.log_evaluation(200) ]
        )
        oof_preds[val_idx] = model.predict(X_val, num_iteration=model.best_iteration)
        test_preds[:, i] = model.predict(X_test_full, num_iteration=model.best_iteration)
        del model, dtrain, dval
        gc.collect()

    lgb_oof_price = np.expm1(oof_preds)
    lgb_test_price = np.expm1(test_preds.mean(axis=1))
    lgb_oof_price = [max(0.01, float(p)) for p in lgb_oof_price]
    lgb_test_price = [max(0.01, float(p)) for p in lgb_test_price]
    lgb_oof_smape = smape(y, lgb_oof_price)
    print(f"LGBM OOF SMAPE (with embeddings & features): {lgb_oof_smape:.4f}%")

    # ---------- Optional: Transformer fine-tune (very slow on CPU) ----------
    transformer_test_price = None
    transformer_val_smape = None
    if TRAIN_TRANSFORMER:
        print("Transformer fine-tuning requested. Checking env and libraries...")
        # Check for torch/transformers/accelerate
        ok = True
        try:
            import torch
            import transformers
            from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
        except Exception as e:
            print("Transformer libs missing or import failed:", e)
            ok = False

        # Check accelerate
        try:
            import accelerate
            # ensure version >= 0.26.0
            from packaging import version
            if version.parse(accelerate.__version__) < version.parse("0.26.0"):
                print("accelerate version too old:", accelerate.__version__, "need >=0.26.0")
                ok = False
        except Exception:
            print("accelerate not installed; Trainer may require accelerate>=0.26.0.")
            ok = False

        if not ok:
            print("Skipping transformer fine-tune (missing requirements). Set TRAIN_TRANSFORMER=False to continue.")
        else:
            print("Proceeding with transformer fine-tune (this will be very slow on CPU).")
            from sklearn.model_selection import train_test_split
            tr_texts, val_texts, tr_y, val_y = train_test_split(train_text.tolist(), y, test_size=TRANSFORMER_VAL_SPLIT, random_state=RANDOM_SEED)
            tr_y_log = np.log1p(tr_y)
            val_y_log = np.log1p(val_y)

            tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_MODEL)
            model = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER_MODEL, num_labels=1)

            import torch
            class TxtDataset(torch.utils.data.Dataset):
                def __init__(self, texts, targets):
                    self.texts = texts
                    self.targets = targets
                def __len__(self): return len(self.texts)
                def __getitem__(self, idx):
                    enc = tokenizer(self.texts[idx], truncation=True, padding='max_length', max_length=TRANSFORMER_MAXLEN, return_tensors='pt')
                    item = {k: v.squeeze(0) for k,v in enc.items()}
                    item['labels'] = torch.tensor(self.targets[idx], dtype=torch.float)
                    return item

            train_ds = TxtDataset(tr_texts, tr_y_log)
            val_ds   = TxtDataset(val_texts, val_y_log)

            args = TrainingArguments(
                output_dir=str(ROOT / "transformer_checkpoints"),
                eval_strategy="epoch",
                per_device_train_batch_size=TRANSFORMER_BATCH,
                per_device_eval_batch_size=TRANSFORMER_BATCH,
                num_train_epochs=TRANSFORMER_EPOCHS,
                learning_rate=TRANSFORMER_LR,
                weight_decay=0.01,
                save_total_limit=1,
                load_best_model_at_end=True,
                metric_for_best_model="smape",
                greater_is_better=False,
                seed=RANDOM_SEED,
                logging_strategy="steps",
                logging_steps=100,
                save_strategy="epoch",
                no_cuda=True,
                disable_tqdm=False,
            )

            import numpy as _np
            def compute_metrics(eval_pred):
                preds, labels = eval_pred
                preds = _np.asarray(preds).reshape(-1)
                labels = _np.asarray(labels).reshape(-1)
                preds_price = _np.expm1(preds)
                labels_price = _np.expm1(labels)
                return {'smape': smape(labels_price, preds_price)}

            trainer = Trainer(
                model=model,
                args=args,
                train_dataset=train_ds,
                eval_dataset=val_ds,
                compute_metrics=compute_metrics
            )

            print("Starting Trainer.train() (this can take many hours on CPU)...")
            trainer.train()

            # validation predictions
            val_out = trainer.predict(val_ds)
            val_preds_log = val_out.predictions.reshape(-1)
            transformer_val_price = np.expm1(val_preds_log)
            transformer_val_price = [max(0.01, float(p)) for p in transformer_val_price]
            transformer_val_smape = smape(val_y, transformer_val_price)
            print(f"Transformer val SMAPE: {transformer_val_smape:.4f}%")

            # predict on test in batches
            test_texts = test_text.tolist()
            model.to(torch.device("cpu"))
            model.eval()
            all_preds_log = []
            for i in range(0, len(test_texts), TRANSFORMER_BATCH):
                batch = test_texts[i:i+TRANSFORMER_BATCH]
                enc = tokenizer(batch, truncation=True, padding=True, max_length=TRANSFORMER_MAXLEN, return_tensors='pt')
                with torch.no_grad():
                    out = model(**enc)
                    logits = out.logits.detach().cpu().numpy().reshape(-1)
                    all_preds_log.extend(logits.tolist())
            transformer_test_price = [max(0.01, float(p)) for p in np.expm1(np.array(all_preds_log))]

            # cleanup
            del trainer, model, tokenizer, train_ds, val_ds
            gc.collect()

    # ---------- Ensemble & postprocess ----------
    if TRAIN_TRANSFORMER and (transformer_test_price is not None):
        print("Ensembling LGBM + Transformer (simple average)")
        final_preds = [(l + t) / 2.0 for l, t in zip(lgb_test_price, transformer_test_price)]
    else:
        final_preds = lgb_test_price

    # clip final preds to reasonable bounds based on train percentiles
    lower = float(train['price'].quantile(0.005))
    upper = float(train['price'].quantile(0.995))
    clip_min = max(0.01, lower * 0.5) if not math.isnan(lower) else 0.01
    clip_max = upper * 2.0 if not math.isnan(upper) else max(final_preds) * 10.0
    final_preds = np.clip(np.array(final_preds, dtype=float), clip_min, clip_max).tolist()

    # Save submission
    import pandas as pd
    out_df = pd.DataFrame({'sample_id': X_test_basic['sample_id'], 'price': final_preds})
    out_df.to_csv(OUT_SUB, index=False)
    out_df.to_csv(OUT_SUB_ROOT, index=False)
    print("Wrote submission to:", OUT_SUB, "and", OUT_SUB_ROOT)
    print(out_df.head(10))

    print("Summary:")
    print(f"  LGBM OOF SMAPE: {lgb_oof_smape:.4f}%")
    if TRAIN_TRANSFORMER and transformer_val_smape is not None:
        print(f"  Transformer val SMAPE: {transformer_val_smape:.4f}%")
        print("  Approx ensemble (avg):", (lgb_oof_smape + transformer_val_smape) / 2.0)

if __name__ == "__main__":
    main()

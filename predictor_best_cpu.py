#!/usr/bin/env python3
"""
src/predictor_best_cpu.py

Heavy (but CPU-compatible) pipeline for product price prediction.

Stages:
 A) Compute sentence-transformers embeddings + TF-IDF->SVD + numeric features
    -> Train LightGBM with K-Fold (fast-ish, high ROI)
 B) (Optional) Fine-tune a Transformer regressor via Trainer (very slow on CPU)
    -> Ensemble LGBM + Transformer predictions (average)

Usage:
  - Edit flags at the top to enable/disable heavy parts.
  - Run from project root:
      python src/predictor_best_cpu.py

Important:
  - If TRAIN_TRANSFORMER=True you must have `transformers`, `datasets`, `accelerate>=0.26.0` and `torch` installed.
  - This script logs OOF SMAPE for LGBM and (if enabled) the validation SMAPE for the Transformer.
"""
import os, sys, math, time, gc, random, re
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
TFIDF_MAX_FEATURES = 30000      # larger TF-IDF for more signal
SVD_COMPONENTS = 200            # larger SVD
SB_MODEL = "all-mpnet-base-v2"  # high-quality SB embedding (big ~400MB) - good on CPU
EMB_BATCH = 128                 # embedding batch size (reduce if memory tight)
LGBM_N_SPLITS = 5

# Transformer fine-tune options (very slow on CPU)
TRAIN_TRANSFORMER = True        # set False to skip heavy fine-tune
TRANSFORMER_MODEL = "roberta-base"  # or "distilbert-base-uncased"
TRANSFORMER_EPOCHS = 5         # increase for better results (slow)
TRANSFORMER_BATCH = 8          # small for CPU
TRANSFORMER_LEARNING_RATE = 2e-5
TRANSFORMER_MAXLEN = 128
TRANSFORMER_VAL_SPLIT = 0.10   # fraction of train for val for transformer

# LightGBM params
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

# ---------- Utilities ----------
def smape(y_true, y_pred, eps=1e-9):
    import numpy as np
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_pred - y_true)
    return float(np.mean(diff / (denom + eps)) * 100.0)

def extract_ipq_and_qty(text):
    import math, re
    if not isinstance(text, str):
        return (math.nan, math.nan)
    s = text.lower()
    m = re.search(r'(\d+(?:\.\d+)?)\s*(?:pack|packs|pcs|pieces|pk|count|ctn|qty|ct|units)\b', s)
    if m:
        try: ipq = float(m.group(1))
        except: ipq = math.nan
    else:
        m2 = re.search(r'\b(\d+)\s*[x×]\b', s)
        ipq = float(m2.group(1)) if m2 else math.nan
    qty_match = re.search(r'(\d+(?:\.\d+)?)\s*(ml|milliliter|l|litre|liter|g|gram|kg|kilogram|oz|ounce)\b', s)
    qty_val = math.nan
    if qty_match:
        num = float(qty_match.group(1)); unit = qty_match.group(2)
        unit = unit.lower()
        if unit.startswith('kg'): qty_val = num * 1000.0
        elif unit in ('g','gram','grams'): qty_val = num
        elif unit in ('l','litre','liter'): qty_val = num * 1000.0
        elif unit in ('ml','milliliter'): qty_val = num
        elif unit.startswith('oz'): qty_val = num * 28.3495
        else: qty_val = num
    return (ipq, qty_val)

# ---------- Feature engineering ----------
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
    first_token = text.map(lambda s: re.split(r'[-\|:]', s.strip())[0].split()[0] if s.strip() else "")
    out['brand_token'] = first_token.str.lower().replace('', '__missing__')
    return out, text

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

# ---------- Sentence-transformer embedding (CPU) ----------
def compute_sb_embeddings(model_name, texts, batch_size=128):
    from sentence_transformers import SentenceTransformer
    import numpy as np
    model = SentenceTransformer(model_name)
    emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
    return emb

# ---------- Main ----------
def main():
    print("Running predictor_best_cpu.py")
    print("ROOT:", ROOT, "DATA_DIR:", DATA_DIR)
    if not TRAIN_CSV.exists() or not TEST_CSV.exists():
        print("Missing dataset files at", DATA_DIR)
        sys.exit(1)

    import pandas as pd, numpy as np
    train = pd.read_csv(TRAIN_CSV)
    test  = pd.read_csv(TEST_CSV)
    train = train.dropna(subset=['price']).reset_index(drop=True)

    if 'catalog_content' not in train.columns:
        txt_cols = [c for c in train.columns if train[c].dtype == object and c!='sample_id']
        if txt_cols:
            train['catalog_content'] = train[txt_cols[0]].astype(str)
            test['catalog_content'] = test.get(txt_cols[0], "").astype(str)
        else:
            train['catalog_content'] = ""
            test['catalog_content'] = ""

    # Featurize
    print("Featurizing...")
    X_train_basic, train_text = featurize_df(train)
    X_test_basic, test_text = featurize_df(test)
    train['brand_token'] = X_train_basic['brand_token'].values
    test['brand_token']  = X_test_basic['brand_token'].values

    numeric_cols = ['text_len','num_words','digit_count','has_digits','ipq','qty_val','ipq_missing','qty_missing']
    for c in numeric_cols:
        X_train_basic[c] = pd.Series(X_train_basic[c]).fillna(-1.0).astype(float)
        X_test_basic[c]  = pd.Series(X_test_basic[c]).fillna(-1.0).astype(float)

    # TF-IDF + SVD
    print("Building TF-IDF -> SVD (this may take time)...")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    tf = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=(1,2), stop_words='english')
    combined_text = pd.concat([train_text, test_text], axis=0).astype(str).tolist()
    X_tfidf = tf.fit_transform(combined_text)
    svd = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=RANDOM_SEED)
    X_svd = svd.fit_transform(X_tfidf)
    X_svd_train = X_svd[:len(train_text), :]
    X_svd_test  = X_svd[len(train_text):, :]

    # SB embeddings (heavy but high-quality)
    print(f"Computing sentence-transformers embeddings (model={SB_MODEL}) ...")
    all_texts = pd.concat([train_text, test_text], axis=0).astype(str).tolist()
    emb_all = compute_sb_embeddings(SB_MODEL, all_texts, batch_size=EMB_BATCH)
    emb_train = emb_all[:len(train_text), :]
    emb_test  = emb_all[len(train_text):, :]

    # Target-encode brand_token (OOF)
    print("Target-encoding brand_token (OOF)...")
    te_tr, cat_fold_means, global_mean = target_encode_oof(train, col='brand_token', target='price', n_splits=LGBM_N_SPLITS, prior=200)
    X_train_basic['brand_te'] = te_tr
    X_test_basic['brand_te'] = apply_test_te(cat_fold_means, global_mean, X_test_basic['brand_token'])

    # Build final feature matrices
    X_num_train = X_train_basic[numeric_cols + ['brand_te']].to_numpy(dtype=float)
    X_num_test  = X_test_basic[numeric_cols + ['brand_te']].to_numpy(dtype=float)
    X_train_full = np.hstack([X_num_train, X_svd_train, emb_train])
    X_test_full  = np.hstack([X_num_test, X_svd_test, emb_test])

    # Standardize
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_full = scaler.fit_transform(X_train_full)
    X_test_full  = scaler.transform(X_test_full)

    # Target
    y = train['price'].values.astype(float)
    y_log = np.log1p(y)

    # ---------- LightGBM K-Fold ----------
    print("Training LightGBM (K-Fold)...")
    try:
        import lightgbm as lgb
    except Exception as e:
        print("Install lightgbm: pip install lightgbm")
        raise

    from sklearn.model_selection import KFold
    kf = KFold(n_splits=LGBM_N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    oof_preds = np.zeros(len(train), dtype=float)
    test_preds = np.zeros((len(test), LGBM_N_SPLITS), dtype=float)

    for i, (tr_idx, val_idx) in enumerate(kf.split(X_train_full)):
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
    lgb_test_price = [max(0.01, float(p)) for p in lgb_test_price]
    lgb_oof_price = [max(0.01, float(p)) for p in lgb_oof_price]
    lgb_oof_smape = smape(y, lgb_oof_price)
    print(f"LGBM OOF SMAPE (with SB embeddings): {lgb_oof_smape:.4f}%")

    # ---------- Optional: fine-tune transformer (very slow on CPU) ----------
    transformer_test_price = None
    transformer_val_smape = None
    if TRAIN_TRANSFORMER:
        print("Transformer fine-tuning enabled. This will be very slow on CPU.")
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
        except Exception as e:
            print("Transformer libs missing. Install with: pip install transformers datasets accelerate torch")
            raise

        # Prepare a small train/val split for Transformer (no K-Fold here to limit runtime)
        from sklearn.model_selection import train_test_split
        tr_texts, val_texts, tr_y, val_y = train_test_split(train_text.tolist(), y, test_size=TRANSFORMER_VAL_SPLIT, random_state=RANDOM_SEED)
        tr_y_log = np.log1p(tr_y)
        val_y_log = np.log1p(val_y)

        tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER_MODEL, num_labels=1)

        # Torch dataset wrapper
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

        # TrainingArguments (compatible with your transformers)
        args = TrainingArguments(
            output_dir=str(ROOT / "transformer_checkpoints"),
            eval_strategy="epoch",
            per_device_train_batch_size=TRANSFORMER_BATCH,
            per_device_eval_batch_size=TRANSFORMER_BATCH,
            num_train_epochs=TRANSFORMER_EPOCHS,
            learning_rate=TRANSFORMER_LEARNING_RATE,
            weight_decay=0.01,
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="smape",
            greater_is_better=False,
            seed=RANDOM_SEED,
            logging_strategy="steps",
            logging_steps=100,
            save_strategy="epoch",
            no_cuda=True,           # force CPU (Trainer will try to use cpu)
            disable_tqdm=False,
        )

        # compute_metrics using SMAPE on price scale
        import numpy as np
        def compute_metrics(eval_pred):
            preds, labels = eval_pred
            preds = np.asarray(preds).reshape(-1)
            labels = np.asarray(labels).reshape(-1)
            preds_price = np.expm1(preds)
            labels_price = np.expm1(labels)
            return {'smape': smape(labels_price, preds_price)}

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics
        )

        print("Starting Trainer.train() (this will take a long time on CPU)...")
        trainer.train()

        # Validation predictions
        val_out = trainer.predict(val_ds)
        val_preds_log = val_out.predictions.reshape(-1)
        transformer_val_price = np.expm1(val_preds_log)
        transformer_val_price = [max(0.01, float(p)) for p in transformer_val_price]
        transformer_val_smape = smape(val_y, transformer_val_price)
        print(f"Transformer val SMAPE: {transformer_val_smape:.4f}%")

        # Predict on test set using tokenization in batches to avoid memory issues
        test_texts = test_text.tolist()
        all_preds_log = []
        model.to(torch.device("cpu"))
        model.eval()
        batch_size = TRANSFORMER_BATCH
        for i in range(0, len(test_texts), batch_size):
            batch = test_texts[i:i+batch_size]
            enc = tokenizer(batch, truncation=True, padding=True, max_length=TRANSFORMER_MAXLEN, return_tensors='pt')
            with torch.no_grad():
                out = model(**enc)
                logits = out.logits.detach().cpu().numpy().reshape(-1)
                all_preds_log.extend(logits.tolist())
        transformer_test_price = [max(0.01, float(p)) for p in np.expm1(np.array(all_preds_log))]

        # cleanup
        del trainer, model, tokenizer, train_ds, val_ds
        gc.collect()

    # ---------- Ensemble & submission ----------
    if TRAIN_TRANSFORMER and transformer_test_price is not None:
        print("Averaging LGBM + Transformer predictions (simple ensemble)")
        final_preds = [ (l + t)/2.0 for l,t in zip(lgb_test_price, transformer_test_price) ]
    else:
        final_preds = lgb_test_price

    import pandas as pd
    out_df = pd.DataFrame({'sample_id': X_test_basic['sample_id'], 'price': final_preds})
    out_df.to_csv(OUT_SUB, index=False)
    out_df.to_csv(OUT_SUB_ROOT, index=False)
    print("Wrote submission to:", OUT_SUB, "and", OUT_SUB_ROOT)
    print("LGBM OOF SMAPE:", lgb_oof_smape)
    if TRAIN_TRANSFORMER and transformer_val_smape is not None:
        print("Transformer val SMAPE:", transformer_val_smape)
        print("Approx ensemble (avg of LGBM OOF & transformer val):", (lgb_oof_smape + transformer_val_smape)/2.0)

if __name__ == "__main__":
    main()

# ================================================================
# ARABIC NER MASKING — v4 MAXIMUM PERFORMANCE (FIXED ALIGNMENT)
# Key improvements:
#   1. Perfected BIO alignment (fixed char-offset literal matching)
#   2. Removed catastrophic substring dictionary matching
#   3. Added word-boundary snapping for NER predictions
#   4. Tuned thresholds and overlap removal
# ================================================================

# ── CELL 1: Install ──────────────────────────────────────────
import subprocess
subprocess.run(["pip", "install", "-q", "seqeval", "accelerate"], check=True)
print("✓ packages ready")

# ── CELL 2: Imports ──────────────────────────────────────────
import re, os, json, warnings
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional
warnings.filterwarnings("ignore")

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification,
    TrainingArguments, Trainer, DataCollatorForTokenClassification,
    EarlyStoppingCallback, pipeline,
)
import transformers
from seqeval.metrics import f1_score as seq_f1
from tqdm.auto import tqdm

DEVICE = 0 if torch.cuda.is_available() else -1
print(f"Device : {'GPU ✓' if DEVICE==0 else 'CPU'}")
print(f"Torch  : {torch.__version__}")
print(f"HF     : {transformers.__version__}")

# ── CELL 3: Config ───────────────────────────────────────────
TRAIN_PATH  = "/kaggle/input/datasets/bendifallahrami/aifest/train (2).csv"
TEST_PATH   = "/kaggle/input/datasets/bendifallahrami/aifest/test (2).csv"
SUBMIT_PATH = "/kaggle/working/submission.csv"
MODEL_DIR   = "/kaggle/working/ner_model"

BASE_MODEL  = "aubmindlab/bert-base-arabertv02-twitter"

ENTITY_TYPES = ["PERSON","LOC","ORG","DATE","TIME","NUM",
                "HANDLE","URL","EMAIL","PHONE","ID"]
LABELS   = ["O"] + [f"B-{t}" for t in ENTITY_TYPES] + [f"I-{t}" for t in ENTITY_TYPES]
L2I      = {l:i for i,l in enumerate(LABELS)}
I2L      = {i:l for l,i in L2I.items()}
N_LABELS = len(LABELS)
print(f"Labels: {N_LABELS}")

THRESHOLDS = {
    "PERSON": 0.75, "LOC": 0.75, "ORG": 0.75,
    "DATE":   0.70, "TIME": 0.70, "NUM": 0.80,
    "HANDLE": 0.50, "URL": 0.50, "EMAIL": 0.50,
    "PHONE":  0.60, "ID":  0.60,
}

# ── CELL 4: Load Data ────────────────────────────────────────
train_df = pd.read_csv(TRAIN_PATH)
test_df  = pd.read_csv(TEST_PATH)
print(f"Train: {train_df.shape} | Test: {test_df.shape}")

PLACEHOLDER_RE = re.compile(
    r'\[(PERSON|LOC|ORG|DATE|TIME|NUM|HANDLE|URL|EMAIL|PHONE|ID)_(\d+)\]'
)

# ── CELL 5: CORRECT Span Extraction (FIXED BUG) ──────────────
def extract_spans(original: str, masked: str) -> List[Tuple[int,int,str]]:
    if pd.isna(masked): return []
    original = str(original)
    masked   = str(masked)
    if original == masked: return []

    spans  = []
    oi = 0   
    mi = 0   

    while mi < len(masked):
        ph = PLACEHOLDER_RE.match(masked, mi)
        if ph:
            label   = ph.group(1)
            ph_end  = ph.end()
            scan = ph_end
            
            while scan < len(masked):
                inner = PLACEHOLDER_RE.match(masked, scan)
                if inner: scan = inner.end()
                else: break
            
            # Find the EXACT literal string before the next placeholder
            next_ph = PLACEHOLDER_RE.search(masked, scan)
            if next_ph:
                literal = masked[scan:next_ph.start()]
            else:
                literal = masked[scan:]
            
            if literal:
                next_in_orig = original.find(literal, oi)
                if next_in_orig == -1: next_in_orig = oi + 1
            else:
                next_in_orig = len(original)

            if next_in_orig > oi:
                spans.append((oi, next_in_orig, label))
            oi = next_in_orig
            mi = ph_end

        elif oi < len(original) and masked[mi] == original[oi]:
            oi += 1
            mi += 1
        else:
            mi += 1

    return spans

_tests = [
    ("زار أحمد يوسف في الرياض", "زار [PERSON_1] في [LOC_1]", [(4,13,"PERSON"),(17,24,"LOC")]),
    ("اتصل بـ 0555123456 اليوم", "اتصل بـ [PHONE_1] اليوم", [(8,18,"PHONE")]),
    ("واللي يدرسون بأمريكا", "واللي يدرسون ب[LOC_1]", [(15,21,"LOC")]),
]
print("\n=== Extractor validation ===")
all_ok = True
for orig, masked, expected in _tests:
    got = extract_spans(orig, masked)
    ok  = got == expected
    all_ok = all_ok and ok
    status = "✓" if ok else "✗"
    print(f"  {status} got={got}  expected={expected}")
print(f"  All OK: {all_ok}\n")

# ── CELL 6: Build BIO Training Data ─────────────────────────
def spans_to_bio(original: str, spans: List[Tuple[int,int,str]]) -> Tuple[List[str],List[str]]:
    char_lbl = ['O'] * len(original)
    for (s, e, label) in spans:
        for ci in range(s, min(e, len(original))):
            char_lbl[ci] = label

    tokens, bio = [], []
    pos = 0
    for tok in original.split():
        idx = original.find(tok, pos)
        if idx == -1:
            tokens.append(tok); bio.append('O')
            pos += len(tok) + 1
            continue
        end = idx + len(tok)
        tok_lbls = [c for c in char_lbl[idx:end] if c != 'O']
        if not tok_lbls:
            bio.append('O')
        else:
            dominant = Counter(tok_lbls).most_common(1)[0][0]
            prev_lbl = char_lbl[idx-1] if idx > 0 else 'O'
            is_begin = (prev_lbl != dominant)
            bio.append(f"{'B' if is_begin else 'I'}-{dominant}")

        tokens.append(tok)
        pos = end + 1

    return tokens, bio

print("Building BIO dataset...")
bio_data = []
for _, row in tqdm(train_df.iterrows(), total=len(train_df)):
    orig   = str(row['original_text'])
    masked = str(row.get('masked_text', orig))
    spans  = extract_spans(orig, masked)
    toks, labs = spans_to_bio(orig, spans)
    bio_data.append({'tokens': toks, 'labels': labs, 'spans': spans})

# ── CELL 7: Tokenizer ────────────────────────────────────────
print(f"\nLoading tokenizer: {BASE_MODEL}")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
print("  ✓ loaded")

MAX_LEN = 128

def tokenize_and_align(sample: Dict) -> Dict:
    enc = tokenizer(
        sample['tokens'], is_split_into_words=True,
        truncation=True, max_length=MAX_LEN, padding=False,
    )
    word_ids  = enc.word_ids()
    label_ids = []
    prev_wid  = None
    word_lbls = [L2I.get(l, 0) for l in sample['labels']]
    for wid in word_ids:
        if wid is None:
            label_ids.append(-100)
        elif wid != prev_wid:
            label_ids.append(word_lbls[wid])
        else:
            cur = word_lbls[wid]
            cur_str = I2L[cur]
            if cur_str.startswith('B-'):
                label_ids.append(L2I[f"I-{cur_str[2:]}"])
            else:
                label_ids.append(-100)
        prev_wid = wid
    enc['labels'] = label_ids
    return enc

class NERDataset(Dataset):
    def __init__(self, data):
        self.items = [tokenize_and_align(d) for d in tqdm(data, desc="Tokenizing", leave=False)]
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        return {k: torch.tensor(v) for k, v in self.items[i].items()}

np.random.seed(42)
has_entity = [i for i,d in enumerate(bio_data) if any(l!='O' for l in d['labels'])]
no_entity  = [i for i,d in enumerate(bio_data) if all(l=='O' for l in d['labels'])]
np.random.shuffle(has_entity); np.random.shuffle(no_entity)

val_ent  = has_entity[:int(0.1*len(has_entity))]
val_none = no_entity[:int(0.1*len(no_entity))]
val_idx  = set(val_ent + val_none)
train_idx = [i for i in range(len(bio_data)) if i not in val_idx]
val_idx   = list(val_idx)

train_data = [bio_data[i] for i in train_idx]
val_data   = [bio_data[i] for i in val_idx]
print(f"\nTrain: {len(train_data)} | Val: {len(val_data)}")

train_ds = NERDataset(train_data)
val_ds   = NERDataset(val_data)

# ── CELL 8: Load Model ───────────────────────────────────────
print(f"\nLoading model: {BASE_MODEL}")
model = AutoModelForTokenClassification.from_pretrained(
    BASE_MODEL, num_labels=N_LABELS, id2label=I2L,
    label2id=L2I, ignore_mismatched_sizes=True,
)
print("  ✓ loaded")

# ── CELL 9: Metrics ──────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    true_seqs, pred_seqs = [], []
    for p_row, l_row in zip(preds, labels):
        ts, ps = [], []
        for p, l in zip(p_row, l_row):
            if l == -100: continue
            ts.append(I2L[int(l)])
            ps.append(I2L[int(p)])
        true_seqs.append(ts)
        pred_seqs.append(ps)
    return {"f1": seq_f1(true_seqs, pred_seqs)}

# ── CELL 10: Training ────────────────────────────────────────
collator = DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8)
total_steps  = (len(train_ds) // 16) * 6
warmup_steps = int(0.1 * total_steps)

args = TrainingArguments(
    output_dir                  = MODEL_DIR,
    num_train_epochs            = 6,
    per_device_train_batch_size = 16,
    per_device_eval_batch_size  = 64,
    learning_rate               = 2e-5,
    weight_decay                = 0.01,
    warmup_steps                = warmup_steps,
    lr_scheduler_type           = "cosine",
    eval_strategy               = "epoch",
    save_strategy               = "epoch",
    load_best_model_at_end      = True,
    metric_for_best_model       = "f1",
    greater_is_better           = True,
    logging_steps               = 30,
    fp16                        = (DEVICE == 0),
    report_to                   = "none",
    save_total_limit            = 1,
    seed                        = 42,
    dataloader_num_workers      = 2,
)

_kw = dict(
    model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
    data_collator=collator, compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)
_ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
_kw["processing_class" if _ver>=(4,46) else "tokenizer"] = tokenizer

trainer = Trainer(**_kw)

print("\n" + "="*55)
print("  FINE-TUNING  (≈15-25 min on T4 GPU)")
print("="*55)
trainer.train()

best_f1 = trainer.state.best_metric
print(f"\n✓ Best validation F1: {best_f1:.4f}")
trainer.save_model(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)
print(f"✓ Model saved → {MODEL_DIR}")

# ── CELL 11: Load Fine-Tuned Pipeline ────────────────────────
ner_pipe = pipeline(
    "ner", model=MODEL_DIR, tokenizer=MODEL_DIR,
    aggregation_strategy="simple", device=DEVICE,
)
print("✓ Inference pipeline ready")

# ── CELL 12: Regex Rules ─────────────────────────────────────
REGEX_RULES: List[Tuple[str,str]] = [
    (r'https?://[^\s\u0600-\u06FF][^\s]*',   'URL'),
    (r'www\.[^\s]+',                          'URL'),
    (r'[\w.+-]+@[\w-]+\.[\w.-]+',            'EMAIL'),
    (r'@[\w._]+',                            'HANDLE'),
    (r'(?<!\d)(?:\+?[0-9][\d\s\-().]{6,}[0-9])(?!\d)', 'PHONE'),
    (r'(?<!\d)\d{9,}(?!\d)',                  'ID'),
    (r'\b\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}\b', 'DATE'),
    (r'\b(?:1[4-9]\d{2}|20[0-2]\d)\b',       'DATE'),
    (r'(?<!\w)\d+(?:[.,]\d+)*(?!\w)',         'NUM'),
]

LABEL_MAP = {
    'PER':'PERSON','PERS':'PERSON','PERSON':'PERSON',
    'LOC':'LOC','GPE':'LOC','FAC':'LOC','LOCATION':'LOC',
    'ORG':'ORG','ORGANIZATION':'ORG',
    'DATE':'DATE','TIME':'TIME',
    'CARDINAL':'NUM','QUANTITY':'NUM','NUM':'NUM','NUMP':'NUM','NUMBER':'NUM',
    'PHONE':'PHONE','URL':'URL','EMAIL':'EMAIL',
    'HANDLE':'HANDLE','ID':'ID',
    'MISC':None,'O':None,
}

def norm_label(raw: str) -> Optional[str]:
    return LABEL_MAP.get(raw.upper().replace('B-','').replace('I-','').strip())

def regex_spans(text: str) -> List[Dict]:
    out = []
    for pat, lbl in REGEX_RULES:
        for m in re.finditer(pat, text):
            out.append({'start':m.start(),'end':m.end(),'label':lbl,'score':2.0,'text':m.group()})
    return out

# ── CELL 13: NER Spans (WITH BOUNDARY SNAPPING) ──────────────
def ner_spans(text: str) -> List[Dict]:
    try: results = ner_pipe(text)
    except: return []
    out = []
    for ent in results:
        lbl   = norm_label(ent['entity_group'])
        score = float(ent['score'])
        if not lbl: continue
        thr = THRESHOLDS.get(lbl, 0.75)
        if score < thr: continue
        
        start = ent['start']
        end = ent['end']
        
        # Snap outward to complete partial words
        while start > 0 and text[start - 1].isalnum():
            start -= 1
        while end < len(text) and text[end].isalnum():
            end += 1
            
        out.append({'start': start, 'end': end,
                    'label': lbl, 'score': score,
                    'text': text[start:end]})
    return out

# ── CELL 14: Overlap Removal ─────────────────────────────────
def remove_overlaps(spans: List[Dict]) -> List[Dict]:
    spans = sorted(spans, key=lambda s:(-s.get('score',1.), s['start']))
    kept, used = [], set()
    for s in spans:
        pos = set(range(s['start'], s['end']))
        if pos & used: continue
        kept.append(s); used |= pos
    return sorted(kept, key=lambda s:s['start'])

# ── CELL 15: Build Masked Text ───────────────────────────────
def build_masked(original: str, spans: List[Dict]) -> str:
    if not spans: return original
    counter: Dict[str,int]     = defaultdict(int)
    emap:    Dict[Tuple,str]   = {}
    result = []; prev = 0
    for sp in sorted(spans, key=lambda s:s['start']):
        s, e, lbl = sp['start'], sp['end'], sp['label']
        if s < prev or s >= e or e > len(original): continue
        result.append(original[prev:s])
        key = (lbl, original[s:e].strip())
        if key not in emap:
            counter[lbl] += 1
            emap[key] = f"[{lbl}_{counter[lbl]}]"
        result.append(emap[key])
        prev = e
    result.append(original[prev:])
    return ''.join(result)

# ── CELL 16: Full Predict Function (NO DICTIONARY) ───────────
def predict(text: str) -> str:
    if pd.isna(text) or not str(text).strip(): return str(text)
    text = str(text)
    # Using only strictly defined Regex + AI Context Predictions
    all_spans = regex_spans(text) + ner_spans(text)
    clean     = remove_overlaps(all_spans)
    return build_masked(text, clean)

# ── CELL 17: Validation on Train ─────────────────────────────
print("\n=== VALIDATION SAMPLE ===")
sample  = train_df.sample(min(12, len(train_df)), random_state=7)
exact   = 0
tp=fp=fn=0
for _, row in sample.iterrows():
    orig = str(row['original_text'])
    gold = str(row['masked_text'])
    pred = predict(orig)
    if pred == gold: exact += 1
    ok = '✓' if pred==gold else '~'
    
    g_sp = set(extract_spans(orig, gold))
    p_sp = set((sp['start'],sp['end'],sp['label']) for sp in remove_overlaps(regex_spans(orig)+ner_spans(orig)))
    tp += len(g_sp & p_sp)
    fp += len(p_sp - g_sp)
    fn += len(g_sp - p_sp)
    
    print(f"\n{ok} GOLD: {gold[:80]}")
    print(f"   PRED: {pred[:80]}")

f1 = 2*tp/(2*tp+fp+fn+1e-9)
print(f"\nExact match : {exact}/{len(sample)}")
print(f"Span F1     : {f1:.4f}  TP={tp} FP={fp} FN={fn}")

# ── CELL 18: Generate Submission ─────────────────────────────
preds = []
for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Predicting"):
    preds.append({'id': row['id'], 'masked_text': predict(row['original_text'])})

sub = pd.DataFrame(preds)
sub.to_csv(SUBMIT_PATH, index=False, encoding='utf-8-sig')
print(f"\n✓ Saved {len(sub)} rows → {SUBMIT_PATH}")

# ── CELL 19: Sanity Check ────────────────────────────────────
_s = pd.read_csv(SUBMIT_PATH)
assert list(_s.columns)==['id','masked_text'], "WRONG COLUMNS"
assert len(_s)==len(test_df), f"ROW MISMATCH {len(_s)} vs {len(test_df)}"
print(f"\n✓ Submission valid — {len(_s)} rows, columns {list(_s.columns)}")

# ── CELL 20: Full Local F1 on All Train ──────────────────────
print("\nComputing full local F1 on 500 train samples...")
tp=fp=fn=0
sample500 = train_df.sample(min(500, len(train_df)), random_state=0)
for _, row in tqdm(sample500.iterrows(), total=len(sample500), leave=False):
    orig = str(row['original_text'])
    gold = str(row['masked_text'])
    g_sp = set(extract_spans(orig, gold))
    p_sp = set((sp['start'],sp['end'],sp['label']) for sp in remove_overlaps(regex_spans(orig)+ner_spans(orig)))
    
    tp += len(g_sp & p_sp)
    fp += len(p_sp - g_sp)
    fn += len(g_sp - p_sp)

f1 = 2*tp/(2*tp+fp+fn+1e-9)
prec = tp/(tp+fp+1e-9)
rec  = tp/(tp+fn+1e-9)
print(f"\n{'='*40}")
print(f"Local Span F1        : {f1:.4f}")
print(f"Precision            : {prec:.4f}")
print(f"Recall               : {rec:.4f}")
print(f"TP={tp}  FP={fp}  FN={fn}")
print(f"{'='*40}")
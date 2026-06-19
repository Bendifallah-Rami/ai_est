# ================================================================
# ARABIC NER MASKING — v7 FIXED
# Same as v7 but uses standard AutoModelForTokenClassification
# with a custom Trainer for weighted loss — no custom model class
# ================================================================

import subprocess
subprocess.run(["pip", "install", "-q", "seqeval", "accelerate"], check=True)
print("✓ packages ready")

import re, warnings
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification,
    TrainingArguments, Trainer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
)
import transformers
from seqeval.metrics import f1_score as seq_f1, classification_report as seq_report
from tqdm.auto import tqdm

DEVICE = 0 if torch.cuda.is_available() else -1
print(f"Device: {'GPU ✓' if DEVICE==0 else 'CPU'}")
print(f"Transformers: {transformers.__version__}")

# ── CONFIG ───────────────────────────────────────────────────
TRAIN_PATH  = "/kaggle/input/datasets/bendifallahrami/aifest/train (2).csv"
TEST_PATH   = "/kaggle/input/datasets/bendifallahrami/aifest/test (2).csv"
SUBMIT_PATH = "/kaggle/working/submission.csv"
MODEL_DIR   = "/kaggle/working/ner_v7"

BASE_MODEL  = "aubmindlab/bert-base-arabertv02-twitter"  # keep what worked at 0.82

ENTITY_TYPES = ["PERSON","LOC","ORG","DATE","TIME","NUM",
                "HANDLE","URL","EMAIL","PHONE","ID"]
LABELS   = ["O"] + [f"B-{t}" for t in ENTITY_TYPES] + [f"I-{t}" for t in ENTITY_TYPES]
L2I      = {l:i for i,l in enumerate(LABELS)}
I2L      = {i:l for l,i in L2I.items()}
N_LABELS = len(LABELS)
print(f"Labels: {N_LABELS}")

# Lower thresholds → better recall
THRESHOLDS = {
    "PERSON":0.60, "LOC":0.60, "ORG":0.60,
    "DATE":0.55,   "TIME":0.55,"NUM":0.70,
    "HANDLE":0.40, "URL":0.40, "EMAIL":0.40,
    "PHONE":0.50,  "ID":0.50,
}

# ── LOAD DATA ────────────────────────────────────────────────
train_df = pd.read_csv(TRAIN_PATH)
test_df  = pd.read_csv(TEST_PATH)
print(f"Train: {train_df.shape} | Test: {test_df.shape}")

PLACEHOLDER_RE = re.compile(
    r'\[(PERSON|LOC|ORG|DATE|TIME|NUM|HANDLE|URL|EMAIL|PHONE|ID)_(\d+)\]'
)

# ── SPAN EXTRACTOR (same as 0.82) ────────────────────────────
def extract_spans(original: str, masked: str) -> List[Tuple[int,int,str]]:
    if pd.isna(masked): return []
    original = str(original); masked = str(masked)
    if original == masked: return []
    spans = []; oi = mi = 0
    while mi < len(masked):
        ph = PLACEHOLDER_RE.match(masked, mi)
        if ph:
            label = ph.group(1); ph_end = ph.end(); scan = ph_end
            while scan < len(masked):
                inner = PLACEHOLDER_RE.match(masked, scan)
                if inner: scan = inner.end()
                else: break
            next_ph = PLACEHOLDER_RE.search(masked, scan)
            literal = masked[scan:next_ph.start()] if next_ph else masked[scan:]
            if literal:
                nxt = original.find(literal, oi)
                if nxt == -1: nxt = oi + 1
            else:
                nxt = len(original)
            if nxt > oi: spans.append((oi, nxt, label))
            oi = nxt; mi = ph_end
        elif oi < len(original) and mi < len(masked) and masked[mi] == original[oi]:
            oi += 1; mi += 1
        else:
            mi += 1
    return spans

# ── BIO CONVERSION (same as 0.82) ────────────────────────────
def spans_to_bio(original: str, spans: List[Tuple[int,int,str]]) -> Tuple[List[str],List[str]]:
    char_lbl = ['O'] * len(original)
    for (s, e, label) in spans:
        for ci in range(s, min(e, len(original))): char_lbl[ci] = label
    tokens, bio = [], []; pos = 0
    for tok in original.split():
        idx = original.find(tok, pos)
        if idx == -1:
            tokens.append(tok); bio.append('O'); pos += len(tok)+1; continue
        end = idx + len(tok)
        tok_lbls = [c for c in char_lbl[idx:end] if c != 'O']
        if not tok_lbls:
            bio.append('O')
        else:
            dominant = Counter(tok_lbls).most_common(1)[0][0]
            prev_lbl = char_lbl[idx-1] if idx > 0 else 'O'
            bio.append(f"{'B' if prev_lbl!=dominant else 'I'}-{dominant}")
        tokens.append(tok); pos = end + 1
    return tokens, bio

# ── DATA AUGMENTATION ────────────────────────────────────────
NAMES = ["محمد","أحمد","يوسف","سارة","فاطمة","عمر","خالد","مريم",
         "عبدالله","نور","ليلى","حسن","زينب","علي","هند","إبراهيم",
         "رامي","أمين","سلمى","ياسمين","بلال","دينا","كريم","رنا"]
LOCS  = ["الجزائر","وهران","قسنطينة","الرياض","القاهرة","بغداد",
         "دمشق","عمان","تونس","الدار البيضاء","بيروت","الكويت",
         "دبي","أبو ظبي","مسقط","الخرطوم","الدوحة","طرابلس"]
ORGS  = ["شركة أرامكو","بنك مصر","اتحاد كرة القدم","وزارة التعليم",
         "جامعة القاهرة","البنك المركزي","شركة الاتصالات",
         "مستشفى الملك فيصل","هيئة الأوراق المالية"]

TEMPLATES = [
    ("زار {N} مقر {O} في {L}", "زار [PERSON_1] مقر [ORG_1] في [LOC_1]"),
    ("تواصل مع {N} في {L}",    "تواصل مع [PERSON_1] في [LOC_1]"),
    ("يعمل {N} في {O}",        "يعمل [PERSON_1] في [ORG_1]"),
    ("سافر {N} إلى {L}",       "سافر [PERSON_1] إلى [LOC_1]"),
    ("{N} من مواليد {L}",       "[PERSON_1] من مواليد [LOC_1]"),
    ("افتتحت {O} فرعها في {L}","افتتحت [ORG_1] فرعها في [LOC_1]"),
    ("قال {N} إن {O} ستفتح في {L}", "قال [PERSON_1] إن [ORG_1] ستفتح في [LOC_1]"),
    ("التقى {N} بـ{N2} في {L}", "التقى [PERSON_1] بـ[PERSON_2] في [LOC_1]"),
]

def make_aug(n=500):
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        orig_t, masked_t = TEMPLATES[rng.integers(len(TEMPLATES))]
        name  = NAMES[rng.integers(len(NAMES))]
        name2 = NAMES[rng.integers(len(NAMES))]
        loc   = LOCS[rng.integers(len(LOCS))]
        org   = ORGS[rng.integers(len(ORGS))]
        orig   = orig_t.replace('{N}',name).replace('{N2}',name2)\
                        .replace('{L}',loc).replace('{O}',org)
        masked = masked_t
        spans  = extract_spans(orig, masked)
        toks, labs = spans_to_bio(orig, spans)
        if toks: out.append({'tokens':toks,'labels':labs,'spans':spans})
    return out

print("Building BIO dataset...")
bio_data = []
for _, row in tqdm(train_df.iterrows(), total=len(train_df), leave=False):
    orig   = str(row['original_text'])
    masked = str(row.get('masked_text', orig))
    spans  = extract_spans(orig, masked)
    toks, labs = spans_to_bio(orig, spans)
    bio_data.append({'tokens':toks,'labels':labs,'spans':spans})

aug_data = make_aug(500)
bio_aug  = bio_data + aug_data
print(f"Real: {len(bio_data)} + Aug: {len(aug_data)} = {len(bio_aug)}")

all_labs = [l for d in bio_data for l in d['labels']]
ec = Counter(l[2:] for l in all_labs if l.startswith('B-'))
print(f"Entities: {dict(ec.most_common())}")

# ── CLASS WEIGHTS ────────────────────────────────────────────
label_counts = Counter(l for d in bio_data for l in d['labels'])
total = sum(label_counts.values())
class_weights = torch.ones(N_LABELS)
for label, idx in L2I.items():
    count = max(label_counts.get(label, 1), 1)
    if label == 'O':
        class_weights[idx] = 1.0
    else:
        class_weights[idx] = min(total / (N_LABELS * count), 15.0)

print("Class weights:")
for l in ['O','B-PERSON','B-LOC','B-ORG','B-NUM','B-PHONE','B-ID']:
    print(f"  {l:12s}: {class_weights[L2I[l]]:.2f}")

# ── WEIGHTED LOSS TRAINER ────────────────────────────────────
class WeightedTrainer(Trainer):
    """Standard Trainer but with weighted CrossEntropy loss."""
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels  = inputs.pop("labels")
        outputs = model(**inputs)
        logits  = outputs.logits
        weights = self._class_weights.to(logits.device) if self._class_weights is not None else None
        loss_fct = nn.CrossEntropyLoss(weight=weights, ignore_index=-100)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

# ── TOKENIZER ────────────────────────────────────────────────
print(f"\nLoading tokenizer: {BASE_MODEL}")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
print("  ✓ loaded")

def tokenize_and_align(sample: Dict) -> Dict:
    enc = tokenizer(
        sample['tokens'], is_split_into_words=True,
        truncation=True, max_length=128, padding=False,
    )
    word_ids = enc.word_ids(); label_ids = []; prev_wid = None
    word_lbls = [L2I.get(l, 0) for l in sample['labels']]
    for wid in word_ids:
        if wid is None:
            label_ids.append(-100)
        elif wid != prev_wid:
            label_ids.append(word_lbls[wid])
        else:
            cur_str = I2L[word_lbls[wid]]
            label_ids.append(L2I[f"I-{cur_str[2:]}"] if cur_str.startswith('B-') else -100)
        prev_wid = wid
    enc['labels'] = label_ids
    return enc

class NERDataset(Dataset):
    def __init__(self, data):
        self.items = [tokenize_and_align(d) for d in
                      tqdm(data, desc="Tokenizing", leave=False)]
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        return {k: torch.tensor(v) for k, v in self.items[i].items()}

# Stratified split
np.random.seed(42)
has_ent = [i for i,d in enumerate(bio_data) if any(l!='O' for l in d['labels'])]
no_ent  = [i for i,d in enumerate(bio_data) if all(l=='O' for l in d['labels'])]
np.random.shuffle(has_ent); np.random.shuffle(no_ent)
val_set  = set(has_ent[:int(.1*len(has_ent))] + no_ent[:int(.1*len(no_ent))])
trn_set  = [i for i in range(len(bio_data)) if i not in val_set]

train_data_p1 = [bio_data[i] for i in trn_set] + aug_data
val_data      = [bio_data[i] for i in val_set]

print(f"Phase1 train: {len(train_data_p1)} | Val: {len(val_data)}")
train_ds_p1 = NERDataset(train_data_p1)
val_ds      = NERDataset(val_data)
full_ds     = NERDataset(bio_aug)

# ── MODEL FACTORY ────────────────────────────────────────────
def make_model():
    print(f"Loading: {BASE_MODEL}")
    m = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL, num_labels=N_LABELS,
        id2label=I2L, label2id=L2I,
        ignore_mismatched_sizes=True,
    )
    print("  ✓ loaded")
    return m

# ── METRICS ──────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    true_seqs, pred_seqs = [], []
    for p_row, l_row in zip(preds, labels):
        ts, ps = [], []
        for p, l in zip(p_row, l_row):
            if l == -100: continue
            ts.append(I2L[int(l)]); ps.append(I2L[int(p)])
        true_seqs.append(ts); pred_seqs.append(ps)
    return {"f1": seq_f1(true_seqs, pred_seqs)}

# ── TRAINER FACTORY ──────────────────────────────────────────
def make_trainer(model, train_ds, val_ds, out_dir, epochs, lr=2e-5):
    collator     = DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8)
    total_steps  = (len(train_ds) // 16) * epochs
    warmup_steps = int(0.1 * total_steps)
    has_val      = val_ds is not None
    args = TrainingArguments(
        output_dir=out_dir, num_train_epochs=epochs,
        per_device_train_batch_size=16, per_device_eval_batch_size=64,
        learning_rate=lr, weight_decay=0.01,
        warmup_steps=warmup_steps, lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        eval_strategy="epoch" if has_val else "no",
        save_strategy="epoch" if has_val else "no",
        load_best_model_at_end=has_val,
        metric_for_best_model="f1" if has_val else None,
        greater_is_better=True,
        logging_steps=30, fp16=(DEVICE==0),
        report_to="none", save_total_limit=1, seed=42,
        dataloader_num_workers=2,
    )
    _kw = dict(
        model=model, args=args, train_dataset=train_ds,
        eval_dataset=val_ds, data_collator=collator,
        compute_metrics=compute_metrics if has_val else None,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)] if has_val else [],
        class_weights=class_weights,
    )
    _ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    _kw["processing_class" if _ver>=(4,46) else "tokenizer"] = tokenizer
    return WeightedTrainer(**_kw)

# ── PHASE 1: FIND BEST EPOCH ─────────────────────────────────
print("\n" + "="*55)
print("  PHASE 1 — FINE-TUNE WITH VALIDATION")
print("="*55)
model_p1 = make_model()
trainer1 = make_trainer(model_p1, train_ds_p1, val_ds,
                        MODEL_DIR+"_p1", epochs=6)
trainer1.train()
best_f1 = trainer1.state.best_metric
print(f"\n✓ Best val F1: {best_f1:.4f}")

best_ep = 6
for log in trainer1.state.log_history:
    if abs(log.get("eval_f1",-1) - best_f1) < 1e-6:
        best_ep = max(1, int(log.get("epoch", 6)))
        break
print(f"  Best epoch: {best_ep}")

# ── PHASE 2: RETRAIN ON 100% DATA ────────────────────────────
print("\n" + "="*55)
print(f"  PHASE 2 — 100% DATA FOR {best_ep} EPOCHS")
print("="*55)
model_p2 = make_model()
trainer2 = make_trainer(model_p2, full_ds, None,
                        MODEL_DIR, epochs=best_ep, lr=2e-5)
trainer2.train()
trainer2.save_model(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)
print(f"✓ Saved → {MODEL_DIR}")

# ── INFERENCE PIPELINE ───────────────────────────────────────
from transformers import pipeline as hf_pipeline
ner_pipe = hf_pipeline(
    "ner", model=MODEL_DIR, tokenizer=MODEL_DIR,
    aggregation_strategy="simple", device=DEVICE,
)
print("✓ Inference pipeline ready")

# ── REGEX ────────────────────────────────────────────────────
REGEX_RULES: List[Tuple[str,str]] = [
    (r'https?://[^\s\u0600-\u06FF][^\s]*', 'URL'),
    (r'www\.[^\s]+',                        'URL'),
    (r'[\w.+-]+@[\w-]+\.[\w.-]+',          'EMAIL'),
    (r'@[\w._]+',                           'HANDLE'),
    (r'(?<!\d)(?:\+?[0-9][\d\s\-().]{6,}[0-9])(?!\d)', 'PHONE'),
    (r'(?<!\d)\d{9,}(?!\d)',                'ID'),
    (r'\b\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}\b', 'DATE'),
    (r'\b(?:1[4-9]\d{2}|20[0-2]\d)\b',     'DATE'),
    (r'(?<!\w)\d+(?:[.,]\d+)*(?!\w)',       'NUM'),
]
LABEL_MAP = {
    'PER':'PERSON','PERS':'PERSON','PERSON':'PERSON',
    'LOC':'LOC','GPE':'LOC','FAC':'LOC','LOCATION':'LOC',
    'ORG':'ORG','ORGANIZATION':'ORG',
    'DATE':'DATE','TIME':'TIME',
    'CARDINAL':'NUM','QUANTITY':'NUM','NUM':'NUM','NUMP':'NUM',
    'PHONE':'PHONE','URL':'URL','EMAIL':'EMAIL',
    'HANDLE':'HANDLE','ID':'ID','MISC':None,'O':None,
}
def norm_label(raw):
    return LABEL_MAP.get(raw.upper().replace('B-','').replace('I-','').strip())

def regex_spans(text):
    out = []
    for pat, lbl in REGEX_RULES:
        for m in re.finditer(pat, text):
            out.append({'start':m.start(),'end':m.end(),'label':lbl,'score':2.0})
    return out

# ── MULTI-WORD DICTIONARY ────────────────────────────────────
print("\nBuilding multi-word dictionary...")
surf_dict: Dict[str,str] = {}
WORD_BOUND = re.compile(r'[\u0600-\u06FF\w]')
for _, row in train_df.iterrows():
    orig   = str(row['original_text'])
    masked = str(row.get('masked_text',''))
    for (s, e, label) in extract_spans(orig, masked):
        sf = orig[s:e].strip()
        if sf and len(sf.split()) >= 2 and label in ('PERSON','LOC','ORG'):
            surf_dict[sf] = label
surf_items = sorted(surf_dict.items(), key=lambda x:-len(x[0]))
print(f"Multi-word entries: {len(surf_dict)}")

def dict_spans(text):
    out = []
    for sf, lbl in surf_items:
        p = 0
        while True:
            i = text.find(sf, p)
            if i == -1: break
            b_ok = (i==0 or not WORD_BOUND.match(text[i-1]))
            a_ok = (i+len(sf)>=len(text) or not WORD_BOUND.match(text[i+len(sf)]))
            if b_ok and a_ok:
                out.append({'start':i,'end':i+len(sf),'label':lbl,'score':1.95})
            p = i+1
    return out

# ── NER SPANS ────────────────────────────────────────────────
def ner_spans(text):
    try: results = ner_pipe(text)
    except: return []
    out = []
    for ent in results:
        lbl   = norm_label(ent['entity_group'])
        score = float(ent['score'])
        if not lbl: continue
        if score < THRESHOLDS.get(lbl, 0.60): continue
        start, end = ent['start'], ent['end']
        while start > 0 and text[start-1].isalnum(): start -= 1
        while end < len(text) and text[end].isalnum(): end += 1
        out.append({'start':start,'end':end,'label':lbl,'score':score})
    return out

# ── OVERLAP + BUILD ──────────────────────────────────────────
def remove_overlaps(spans):
    spans = sorted(spans, key=lambda s:(-s.get('score',1.), s['start']))
    kept, used = [], set()
    for s in spans:
        pos = set(range(s['start'], s['end']))
        if pos & used: continue
        kept.append(s); used |= pos
    return sorted(kept, key=lambda s:s['start'])

def build_masked(original, spans):
    if not spans: return original
    counter: Dict[str,int]   = defaultdict(int)
    emap:    Dict[Tuple,str] = {}
    result, prev = [], 0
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

def predict(text):
    if pd.isna(text) or not str(text).strip(): return str(text)
    text = str(text)
    clean = remove_overlaps(regex_spans(text) + dict_spans(text) + ner_spans(text))
    return build_masked(text, clean)

# ── PER-ENTITY VALIDATION ────────────────────────────────────
print("\n=== PER-ENTITY VALIDATION (200 samples) ===")
sample200 = train_df.sample(min(200,len(train_df)), random_state=42)
true_all, pred_all = [], []
exact = 0
for _, row in tqdm(sample200.iterrows(), total=len(sample200), leave=False):
    orig = str(row['original_text'])
    gold = str(row['masked_text'])
    pred = predict(orig)
    if pred == gold: exact += 1
    g_spans = extract_spans(orig, gold)
    p_spans = [(sp['start'],sp['end'],sp['label'])
               for sp in remove_overlaps(
                   regex_spans(orig)+dict_spans(orig)+ner_spans(orig))]
    _, g_bio = spans_to_bio(orig, g_spans)
    _, p_bio = spans_to_bio(orig, p_spans)
    if len(g_bio) == len(p_bio):
        true_all.append(g_bio); pred_all.append(p_bio)

print(f"Exact match: {exact}/{len(sample200)}")
if true_all:
    try:
        print(seq_report(true_all, pred_all, digits=3))
    except: pass

# ── SUBMIT ───────────────────────────────────────────────────
preds = []
for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Predicting"):
    preds.append({'id':row['id'],'masked_text':predict(row['original_text'])})

sub = pd.DataFrame(preds)
sub.to_csv(SUBMIT_PATH, index=False, encoding='utf-8-sig')
_s = pd.read_csv(SUBMIT_PATH)
assert list(_s.columns)==['id','masked_text']
assert len(_s)==len(test_df)
print(f"\n✓ Submission valid — {len(_s)} rows")
print(_s.head(5).to_string())

# ── LOCAL F1 ─────────────────────────────────────────────────
print("\nLocal F1 on 500 samples...")
tp=fp=fn=0
for _, row in tqdm(train_df.sample(min(500,len(train_df)),random_state=0).iterrows(),
                   total=500, leave=False):
    orig=str(row['original_text']); gold=str(row['masked_text'])
    g_sp=set(extract_spans(orig,gold))
    p_sp=set((sp['start'],sp['end'],sp['label'])
             for sp in remove_overlaps(
                 regex_spans(orig)+dict_spans(orig)+ner_spans(orig)))
    tp+=len(g_sp&p_sp); fp+=len(p_sp-g_sp); fn+=len(g_sp-p_sp)

f1=2*tp/(2*tp+fp+fn+1e-9)
prec=tp/(tp+fp+1e-9); rec=tp/(tp+fn+1e-9)
print(f"\n{'='*45}")
print(f"Local Span F1  : {f1:.4f}")
print(f"Precision      : {prec:.4f}")
print(f"Recall         : {rec:.4f}")
print(f"TP={tp}  FP={fp}  FN={fn}")
print(f"{'='*45}")
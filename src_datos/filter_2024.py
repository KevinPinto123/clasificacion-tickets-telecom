"""
filter_2024.py
Filter dataset_clean.csv to created_at >= 2024-01-01, redo split + SMOTE,
save dataset_clean_2024.csv / train_2024.csv / test_2024.csv,
and print a full report.
"""

import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from imblearn.over_sampling import SMOTE

OUTPUT_DIR  = Path("output")
RANDOM_SEED = 42
CUTOFF      = pd.Timestamp("2024-01-01")

# ---------------------------------------------------------------------------
# Load & filter
# ---------------------------------------------------------------------------

print("=" * 64)
print("FILTER 2024+ PIPELINE")
print("=" * 64)

df_full = pd.read_csv(
    OUTPUT_DIR / "dataset_clean.csv",
    encoding="utf-8-sig",
    low_memory=False,
    parse_dates=["created_at", "closed_at", "updated_at", "accept_time", "arrive_time"],
)
print(f"\nLoaded dataset_clean.csv  : {len(df_full):,} records")

df = df_full[df_full["created_at"] >= CUTOFF].copy().reset_index(drop=True)
dropped = len(df_full) - len(df)
print(f"Records >= 2024-01-01     : {len(df):,}  (dropped {dropped:,} older records)")

# ---------------------------------------------------------------------------
# Per-category minimum check before split
# ---------------------------------------------------------------------------

cat_counts = df["category"].value_counts()
singleton_cats = cat_counts[cat_counts < 2].index.tolist()
if singleton_cats:
    print(f"\nWARNING: {len(singleton_cats)} category/ies with < 2 records "
          f"(will go to train only): {singleton_cats}")

# ---------------------------------------------------------------------------
# Train / Test split  80/20  stratified by category
# ---------------------------------------------------------------------------

stratifiable = cat_counts[cat_counts >= 2].index
df_ok    = df[df["category"].isin(stratifiable)].copy()
df_small = df[~df["category"].isin(stratifiable)].copy()

train_df, test_df = train_test_split(
    df_ok,
    test_size=0.2,
    random_state=RANDOM_SEED,
    stratify=df_ok["category"],
)

if len(df_small):
    train_df = pd.concat([train_df, df_small], ignore_index=True)

print(f"\nTrain : {len(train_df):,}   Test : {len(test_df):,}")

# ---------------------------------------------------------------------------
# TF-IDF + SMOTE on train only
# ---------------------------------------------------------------------------

tfidf = TfidfVectorizer(
    max_features=5_000,
    min_df=2,
    ngram_range=(1, 2),
    sublinear_tf=True,
)
X_tr   = tfidf.fit_transform(train_df["text_for_nlp"])
y_tr   = train_df["category"].values

label_counts  = pd.Series(y_tr).value_counts()
min_count     = int(label_counts.min())
k_neighbors   = min(5, min_count - 1)

if k_neighbors < 1:
    print("SMOTE skipped -- a category has only 1 sample in train.")
    X_res, y_res = X_tr, y_tr
else:
    smote = SMOTE(random_state=RANDOM_SEED, k_neighbors=k_neighbors)
    X_res, y_res = smote.fit_resample(X_tr, y_tr)
    unique_cls, cls_counts = np.unique(y_res, return_counts=True)
    smote_total = int(X_res.shape[0])
    print(f"\nSMOTE k_neighbors        : {k_neighbors}")
    print(f"Train before SMOTE       : {X_tr.shape[0]:,}")
    print(f"Train after  SMOTE       : {smote_total:,}")
    print(f"TF-IDF features          : {len(tfidf.vocabulary_):,}")
    print(f"Balanced class size      : {cls_counts.min():,} - {cls_counts.max():,}")

# ---------------------------------------------------------------------------
# Save CSVs
# ---------------------------------------------------------------------------

df.to_csv(       OUTPUT_DIR / "dataset_clean_2024.csv", index=False, encoding="utf-8-sig")
train_df.to_csv( OUTPUT_DIR / "train_2024.csv",         index=False, encoding="utf-8-sig")
test_df.to_csv(  OUTPUT_DIR / "test_2024.csv",          index=False, encoding="utf-8-sig")

print(f"\nSaved --> output/dataset_clean_2024.csv  ({len(df):,} rows)")
print(f"Saved --> output/train_2024.csv          ({len(train_df):,} rows)")
print(f"Saved --> output/test_2024.csv           ({len(test_df):,} rows)")

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

sep  = "=" * 70
dash = "-" * 70

lines = [
    sep,
    "DATASET REPORT 2024+ -- IEEE PAPER",
    f"Generated  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    f"Filter     : created_at >= {CUTOFF.date()}",
    sep,
    "",
    "TABLE 1 -- DATASET SUMMARY",
    dash,
    f"  {'Split':<12} {'Records':>9}  {'Pct':>7}",
    dash,
    f"  {'Full (all)':<12} {len(df_full):>9,}",
    f"  {'Filtered':<12} {len(df):>9,}  ({len(df)/len(df_full)*100:.1f}% of full)",
    f"  {'Train':<12} {len(train_df):>9,}  ({len(train_df)/len(df)*100:.1f}%)",
    f"  {'Test':<12} {len(test_df):>9,}  ({len(test_df)/len(df)*100:.1f}%)",
    dash,
    "",
    "TABLE 2 -- DISTRIBUTION BY TICKET TYPE",
    dash,
    f"  {'Type':<8} {'Count':>9}  {'Pct':>7}",
    dash,
]
for t, c in df["ticket_type"].value_counts().items():
    lines.append(f"  {str(t):<8} {c:>9,}  {c/len(df)*100:>6.1f}%")

lines += [
    dash,
    "",
    "TABLE 3 -- DISTRIBUTION BY PRIORITY",
    dash,
    f"  {'Priority':<14} {'Count':>9}  {'Pct':>7}",
    dash,
]
for p, c in df["priority"].value_counts(dropna=False).items():
    pname = str(p) if (p == p and p is not None) else "(null)"
    lines.append(f"  {pname:<14} {c:>9,}  {c/len(df)*100:>6.1f}%")

lines += [
    dash,
    "",
    "TABLE 4 -- DISTRIBUTION BY CATEGORY",
    dash,
    f"  {'Category':<42} {'Train':>7}  {'Test':>7}  {'Total':>7}  {'Pct':>6}",
    dash,
]
tr_cat = train_df["category"].value_counts()
te_cat = test_df["category"].value_counts()
for cat, c in df["category"].value_counts(dropna=False).items():
    cname = str(cat)[:41]
    n_tr  = tr_cat.get(cat, 0)
    n_te  = te_cat.get(cat, 0)
    lines.append(f"  {cname:<42} {n_tr:>7,}  {n_te:>7,}  {c:>7,}  {c/len(df)*100:>5.1f}%")

lines += [
    dash,
    "",
    "TABLE 5 -- SMOTE SUMMARY",
    dash,
]
if k_neighbors >= 1:
    lines += [
        f"  k_neighbors              : {k_neighbors}",
        f"  Train before SMOTE       : {X_tr.shape[0]:,}",
        f"  Train after  SMOTE       : {smote_total:,}",
        f"  TF-IDF features          : {len(tfidf.vocabulary_):,}",
        f"  Classes                  : {len(unique_cls)}",
        f"  Balanced class size      : {cls_counts.min():,} (each class)",
    ]
else:
    lines += ["  SMOTE skipped."]

lines += [
    dash,
    "",
    "TABLE 6 -- NULL RATES (key fields)",
    dash,
    f"  {'Field':<22} {'Null %':>8}",
    dash,
]
for col in ["category", "subcategory", "priority",
            "text_for_nlp", "region", "assignment_group", "fault_type"]:
    pct = df[col].isna().sum() / len(df) * 100
    lines.append(f"  {col:<22} {pct:>7.1f}%")

lines += [dash, "", sep]

report_text = "\n".join(lines)

report_path = OUTPUT_DIR / "dataset_report_2024.txt"
report_path.write_text(report_text, encoding="utf-8")

print("\n" + report_text)
print(f"\nSaved --> {report_path}")
print("=" * 64)
print("DONE")
print("=" * 64)

"""Audit exact-text leakage and evaluate an exact-text-grouped category split."""
from pathlib import Path
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


OUT = Path("output/audit_grouped_split")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv("output/dataset_clean_2024.csv", low_memory=False)
df["text_for_nlp"] = df["text_for_nlp"].fillna("").astype(str)
df["category"] = df["category"].astype(str)
groups = pd.util.hash_pandas_object(df["text_for_nlp"], index=False).astype(str)

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr_idx, te_idx = next(splitter.split(df, df["category"], groups=groups))
tr, te = df.iloc[tr_idx], df.iloc[te_idx]

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=50_000, ngram_range=(1, 2),
                               sublinear_tf=True, min_df=2,
                               strip_accents="unicode", analyzer="word")),
    ("clf", LinearSVC(C=1.0, max_iter=3000, random_state=42)),
])
t0 = time.perf_counter()
pipe.fit(tr["text_for_nlp"], tr["category"])
train_seconds = time.perf_counter() - t0
t0 = time.perf_counter()
pred = pipe.predict(te["text_for_nlp"])
infer_seconds = time.perf_counter() - t0

summary = pd.DataFrame([{
    "split": "exact_text_grouped_80_20",
    "train_rows": len(tr),
    "test_rows": len(te),
    "train_unique_texts": tr["text_for_nlp"].nunique(),
    "test_unique_texts": te["text_for_nlp"].nunique(),
    "text_overlap": len(set(tr["text_for_nlp"]) & set(te["text_for_nlp"])),
    "accuracy": accuracy_score(te["category"], pred),
    "f1_weighted": f1_score(te["category"], pred, average="weighted", zero_division=0),
    "f1_macro": f1_score(te["category"], pred, average="macro", zero_division=0),
    "cohen_kappa": cohen_kappa_score(te["category"], pred),
    "train_time_s": train_seconds,
    "inference_time_s": infer_seconds,
}])
summary.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
report = pd.DataFrame(classification_report(
    te["category"], pred, output_dict=True, zero_division=0
)).T
report.to_csv(OUT / "per_class_metrics.csv", encoding="utf-8-sig")
print(summary.to_string(index=False))

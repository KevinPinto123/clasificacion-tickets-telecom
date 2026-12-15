"""
run_validacion_estadistica.py
Statistical analisis_complementario for the IEEE paper.

Outputs  (output/validacion_estadistica/):
  mcnemar_test.txt                -- McNemar test LinearSVC vs LogisticRegression
  hyperparam_sensitivity.csv      -- LinearSVC C in [0.001,0.01,0.1,1,10,100]
  top20_features_per_class.csv    -- top-20 TF-IDF terms x 5 most frequent categories
"""

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import chi2 as scipy_chi2

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score, cohen_kappa_score

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths & shared constants
# ---------------------------------------------------------------------------
OUTPUT_DIR  = Path("output")
VALIDACION_DIR = OUTPUT_DIR / "validacion_estadistica"
VALIDACION_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

TFIDF_PARAMS = dict(
    max_features=50_000,
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=2,
    strip_accents="unicode",
    analyzer="word",
)

# ---------------------------------------------------------------------------
# 0.  Load shared data
# ---------------------------------------------------------------------------
print("=" * 64)
print("RUN EXTRAS 2")
print("=" * 64)

print("\n[0] Loading train / test sets ...")
train_df = pd.read_csv(OUTPUT_DIR / "train_2024.csv", encoding="utf-8-sig",
                       low_memory=False)
test_df  = pd.read_csv(OUTPUT_DIR / "test_2024.csv",  encoding="utf-8-sig",
                       low_memory=False)

train_df = train_df.dropna(subset=["text_for_nlp", "category"]).reset_index(drop=True)
test_df  = test_df.dropna(subset=["text_for_nlp", "category"]).reset_index(drop=True)

X_train = train_df["text_for_nlp"].astype(str)
y_train = train_df["category"].astype(str)
X_test  = test_df["text_for_nlp"].astype(str)
y_test  = test_df["category"].astype(str)

print(f"  Train : {len(X_train):,}  |  Test : {len(X_test):,}  |  Classes : {y_train.nunique()}")

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def build_svc(C=1.0):
    return Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("clf",   LinearSVC(C=C, max_iter=3000, random_state=RANDOM_SEED)),
    ])


def build_lr():
    return Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("clf",   LogisticRegression(
                      C=1.0, solver="lbfgs",
                      max_iter=2000, n_jobs=-1, random_state=RANDOM_SEED)),
    ])


# ---------------------------------------------------------------------------
# 1.  McNemar test  (trains both models)
# ---------------------------------------------------------------------------
print("\n[1/3] McNemar test: LinearSVC vs LogisticRegression ...")

print("  Training LinearSVC ...")
t0 = time.perf_counter()
pipe_svc = build_svc(C=1.0)
pipe_svc.fit(X_train, y_train)
t_svc = time.perf_counter() - t0
y_pred_svc = pipe_svc.predict(X_test)
print(f"  Done in {t_svc:.1f}s  | F1={f1_score(y_test, y_pred_svc, average='weighted', zero_division=0):.4f}")

print("  Training LogisticRegression ...")
t0 = time.perf_counter()
pipe_lr = build_lr()
pipe_lr.fit(X_train, y_train)
t_lr = time.perf_counter() - t0
y_pred_lr = pipe_lr.predict(X_test)
print(f"  Done in {t_lr:.1f}s   | F1={f1_score(y_test, y_pred_lr, average='weighted', zero_division=0):.4f}")

# Contingency table
y_true_arr   = np.array(y_test)
correct_svc  = (y_pred_svc == y_true_arr)
correct_lr   = (y_pred_lr  == y_true_arr)

n11 = int(np.sum( correct_svc &  correct_lr))   # both right
n10 = int(np.sum( correct_svc & ~correct_lr))   # SVC right, LR wrong
n01 = int(np.sum(~correct_svc &  correct_lr))   # SVC wrong, LR right
n00 = int(np.sum(~correct_svc & ~correct_lr))   # both wrong
n   = len(y_true_arr)

# McNemar chi-squared with continuity correction (Yates)
b, c = n10, n01
if b + c == 0:
    chi2_stat, p_asymp = 0.0, 1.0
else:
    chi2_stat = (abs(b - c) - 1.0) ** 2 / (b + c)
    p_asymp   = float(scipy_chi2.sf(chi2_stat, df=1))   # survival = 1-CDF

# Exact two-tailed binomial p-value (recommended when b+c < 25)
try:
    from scipy.stats import binomtest
    exact_res = binomtest(min(b, c), b + c, p=0.5, alternative="two-sided")
    p_exact   = exact_res.pvalue
    exact_method = "scipy.stats.binomtest"
except ImportError:                         # scipy < 1.7
    from scipy.stats import binom_test      # deprecated but present
    p_exact = binom_test(min(b, c), b + c, 0.5)
    exact_method = "scipy.stats.binom_test"

alpha = 0.05
sig   = p_asymp < alpha
conclusion = (
    f"LinearSVC is statistically {'better' if n10 > n01 else 'worse'} than "
    f"LogisticRegression (p < {alpha})."
    if sig else
    f"No statistically significant difference at alpha={alpha}."
)

# Accuracy / F1 for both (for the report)
acc_svc = accuracy_score(y_test, y_pred_svc)
acc_lr  = accuracy_score(y_test, y_pred_lr)
f1_svc  = f1_score(y_test, y_pred_svc, average="weighted", zero_division=0)
f1_lr   = f1_score(y_test, y_pred_lr,  average="weighted", zero_division=0)
kap_svc = cohen_kappa_score(y_test, y_pred_svc)
kap_lr  = cohen_kappa_score(y_test, y_pred_lr)

report_lines = [
    "=" * 60,
    "McNemar Test: LinearSVC vs LogisticRegression",
    "=" * 60,
    "",
    "Dataset",
    f"  Test set size      : {n:,} samples",
    f"  Number of classes  : {y_train.nunique()}",
    "",
    "Model performance (test set)",
    f"  {'Model':<22} {'Accuracy':>9} {'F1(w)':>7} {'Kappa':>8}",
    f"  {'-'*50}",
    f"  {'LinearSVC':<22} {acc_svc:>9.4f} {f1_svc:>7.4f} {kap_svc:>8.4f}",
    f"  {'LogisticRegression':<22} {acc_lr:>9.4f} {f1_lr:>7.4f} {kap_lr:>8.4f}",
    "",
    "Contingency table",
    f"  {'':30} LR correct   LR wrong",
    f"  {'SVC correct':30} {n11:>10,}  {n10:>9,}",
    f"  {'SVC wrong':30} {n01:>10,}  {n00:>9,}",
    "",
    f"  b  (SVC correct, LR wrong) : {b:,}",
    f"  c  (SVC wrong,  LR correct): {c:,}",
    f"  b + c (discordant pairs)   : {b+c:,}",
    "",
    "McNemar statistic (chi-squared with Yates continuity correction)",
    f"  chi2 = {chi2_stat:.4f}  (df=1)",
    f"  p-value (asymptotic) = {p_asymp:.6f}",
    f"  p-value (exact binomial, {exact_method}) = {p_exact:.6f}",
    "",
    f"Significance threshold: alpha = {alpha}",
    f"Result: {'SIGNIFICANT' if sig else 'NOT SIGNIFICANT'}",
    "",
    "Interpretation",
    f"  {conclusion}",
    "=" * 60,
]

report_text = "\n".join(report_lines)
(VALIDACION_DIR / "mcnemar_test.txt").write_text(report_text, encoding="utf-8")
print(report_text)
print(f"\n  Saved --> output/validacion_estadistica/mcnemar_test.txt")

# ---------------------------------------------------------------------------
# 2.  Hyperparameter sensitivity  (C sweep, LinearSVC)
# ---------------------------------------------------------------------------
print("\n[2/3] Hyperparameter sensitivity (C sweep) ...")

C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
rows_hs  = []

for C in C_VALUES:
    t0   = time.perf_counter()
    pipe = build_svc(C=C)
    pipe.fit(X_train, y_train)
    t_train = time.perf_counter() - t0

    t1     = time.perf_counter()
    y_pred = pipe.predict(X_test)
    t_inf  = time.perf_counter() - t1

    f1_w   = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    acc    = accuracy_score(y_test, y_pred)
    kappa  = cohen_kappa_score(y_test, y_pred)

    rows_hs.append({
        "C"               : C,
        "Accuracy"        : round(acc,   4),
        "F1_w"            : round(f1_w,  4),
        "Cohen_Kappa"     : round(kappa, 4),
        "Train_time_s"    : round(t_train, 2),
        "Inference_time_s": round(t_inf,   3),
    })
    marker = " <-- default" if C == 1.0 else ""
    print(f"  C={C:<8}  F1={f1_w:.4f}  Acc={acc:.4f}  Kappa={kappa:.4f}"
          f"  t={t_train:.1f}s{marker}")

hs_df = pd.DataFrame(rows_hs)
hs_df.to_csv(VALIDACION_DIR / "hyperparam_sensitivity.csv", index=False, encoding="utf-8-sig")
print(f"  Saved --> output/validacion_estadistica/hyperparam_sensitivity.csv")

# ---------------------------------------------------------------------------
# 3.  Top-20 TF-IDF features per class  (5 most frequent categories)
# ---------------------------------------------------------------------------
print("\n[3/3] Top-20 TF-IDF features for top-5 categories ...")

# Identify top-5 categories by training-set frequency
top5_cats = train_df["category"].value_counts().head(5).index.tolist()
print(f"  Top-5 categories: {top5_cats}")

# Use the already-trained LinearSVC (C=1.0) from step 1 (pipe_svc)
vectorizer    = pipe_svc.named_steps["tfidf"]
classifier    = pipe_svc.named_steps["clf"]
feature_names = np.array(vectorizer.get_feature_names_out())
classes       = list(classifier.classes_)       # list of class labels (sorted)
coef_matrix   = classifier.coef_               # shape: (n_classes, n_features)

rows_feat = []
for cat in top5_cats:
    if cat not in classes:
        print(f"  WARNING: '{cat}' not in classifier classes -- skipping")
        continue
    idx   = classes.index(cat)
    coefs = coef_matrix[idx]                    # OvR coefficients for this class
    top20_idx = np.argsort(coefs)[::-1][:20]   # top 20 by descending coefficient

    for rank, feat_idx in enumerate(top20_idx, start=1):
        rows_feat.append({
            "category"   : cat,
            "rank"       : rank,
            "term"       : feature_names[feat_idx],
            "coefficient": round(float(coefs[feat_idx]), 6),
        })

feat_df = pd.DataFrame(rows_feat)
feat_df.to_csv(VALIDACION_DIR / "top20_features_per_class.csv", index=False, encoding="utf-8-sig")
print(f"  Saved --> output/validacion_estadistica/top20_features_per_class.csv  ({len(feat_df)} rows)")

# Console preview -- top 10 per category
for cat in top5_cats:
    sub = feat_df[feat_df["category"] == cat].head(10)
    if sub.empty:
        continue
    print(f"\n  [{cat}]")
    print(f"    {'Rank':>4}  {'Term':<35}  {'Coefficient':>12}")
    print(f"    {'-'*58}")
    for _, r in sub.iterrows():
        print(f"    {int(r['rank']):>4}  {str(r['term']):<35}  {r['coefficient']:>12.6f}")

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
print("\n" + "=" * 64)
print("DONE  --  all outputs saved to output/validacion_estadistica/")
print("=" * 64)

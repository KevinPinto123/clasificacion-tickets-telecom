"""
run_validacion_estadistica_parte2.py
Generates two additional outputs for output/validacion_estadistica/:

  cross_validation_results.csv  -- 5-fold stratified CV, LinearSVC, F1 mean/std
  fig4_top_features.png         -- horizontal bars, top-10 terms for 5 categories
                                   (RADIO, ENERGIA, Mantenimiento preventivo,
                                    Inspeccion, TRANSPORTE) -- IEEE style, 300 DPI
"""

import warnings
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold, cross_val_score

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
OUTPUT_DIR  = Path("output")
VALIDACION_DIR = OUTPUT_DIR / "validacion_estadistica"
VALIDACION_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
DPI = 300

TFIDF_PARAMS = dict(
    max_features=50_000,
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=2,
    strip_accents="unicode",
    analyzer="word",
)

TARGET_CATS = [
    "RADIO",
    "ENERGIA",
    "Mantenimiento preventivo",
    "Inspeccion",
    "TRANSPORTE",
]

# IEEE-compatible rcParams (matches generate_figures.py)
plt.rcParams.update({
    "font.family"       : "serif",
    "font.serif"        : ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size"         : 8,
    "axes.labelsize"    : 8,
    "axes.titlesize"    : 9,
    "xtick.labelsize"   : 7,
    "ytick.labelsize"   : 7,
    "legend.fontsize"   : 7,
    "axes.linewidth"    : 0.7,
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
    "xtick.direction"   : "out",
    "ytick.direction"   : "out",
    "xtick.major.width" : 0.7,
    "ytick.major.width" : 0.7,
    "figure.facecolor"  : "white",
    "axes.facecolor"    : "white",
    "savefig.facecolor" : "white",
    "grid.linewidth"    : 0.4,
    "grid.color"        : "#cccccc",
    "pdf.fonttype"      : 42,
    "ps.fonttype"       : 42,
})

# Category colour palette (colour-blind-friendly)
CAT_COLORS = {
    "RADIO"                   : "#1a6faf",
    "ENERGIA"                 : "#d95f02",
    "Mantenimiento preventivo": "#1b9e77",
    "Inspeccion"              : "#7570b3",
    "TRANSPORTE"              : "#e7298a",
}

# ---------------------------------------------------------------------------
# Load train data
# ---------------------------------------------------------------------------
print("=" * 64)
print("RUN EXTRAS2 PART 2 -- CV + top features figure")
print("=" * 64)

print("\n[0] Loading train set ...")
train_df = pd.read_csv(
    OUTPUT_DIR / "train_2024.csv",
    encoding="utf-8-sig",
    low_memory=False,
)
train_df = train_df.dropna(subset=["text_for_nlp", "category"]).reset_index(drop=True)

# Normalise category strings: collapse non-breaking spaces and other
# Unicode whitespace variants to regular ASCII space so string comparisons work.
train_df["category"] = (
    train_df["category"]
    .astype(str)
    .str.replace("\xa0", " ", regex=False)   # non-breaking space → space
    .str.replace(r"\s+", " ", regex=True)    # collapse runs of whitespace
    .str.strip()
)

X_train = train_df["text_for_nlp"].astype(str)
y_train = train_df["category"].astype(str)

cats_in_data = set(y_train.unique())
active_cats  = [c for c in TARGET_CATS if c in cats_in_data]
missing      = [c for c in TARGET_CATS if c not in cats_in_data]
if missing:
    print(f"  WARNING: categories absent from train: {missing}")
print(f"  Train : {len(X_train):,}  |  Classes : {y_train.nunique()}")
print(f"  Target categories found: {active_cats}")

# ---------------------------------------------------------------------------
# 1. 5-fold stratified CV
# ---------------------------------------------------------------------------
print("\n[1/2] 5-fold stratified CV (LinearSVC, C=1.0) ...")

pipe_cv = Pipeline([
    ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
    ("clf",   LinearSVC(C=1.0, max_iter=3000, random_state=RANDOM_SEED)),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

t0     = time.perf_counter()
scores = cross_val_score(
    pipe_cv, X_train, y_train,
    cv=cv,
    scoring="f1_weighted",
    n_jobs=-1,
)
elapsed = time.perf_counter() - t0

f1_mean = float(scores.mean())
f1_std  = float(scores.std())

print(f"  Done in {elapsed:.1f}s")
for i, s in enumerate(scores, 1):
    print(f"  Fold {i}: F1 = {s:.6f}")
print(f"  Mean = {f1_mean:.6f}  |  Std = {f1_std:.6f}")

# Build CSV: one row per fold + summary rows
rows_cv = [{"fold": i, "F1_weighted": round(float(s), 6)}
           for i, s in enumerate(scores, 1)]
rows_cv.append({"fold": "mean", "F1_weighted": round(f1_mean, 6)})
rows_cv.append({"fold": "std",  "F1_weighted": round(f1_std,  6)})

cv_df = pd.DataFrame(rows_cv)
cv_path = VALIDACION_DIR / "cross_validation_results.csv"
cv_df.to_csv(cv_path, index=False, encoding="utf-8-sig")
print(f"  Saved --> {cv_path}")

# ---------------------------------------------------------------------------
# 2. Train full model for feature extraction
# ---------------------------------------------------------------------------
print("\n[2/2] Training final LinearSVC for feature extraction ...")
pipe_feat = Pipeline([
    ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
    ("clf",   LinearSVC(C=1.0, max_iter=3000, random_state=RANDOM_SEED)),
])

t0 = time.perf_counter()
pipe_feat.fit(X_train, y_train)
print(f"  Done in {time.perf_counter() - t0:.1f}s")

vectorizer    = pipe_feat.named_steps["tfidf"]
classifier    = pipe_feat.named_steps["clf"]
feature_names = np.array(vectorizer.get_feature_names_out())
classes       = list(classifier.classes_)
coef_matrix   = classifier.coef_

# Extract top-10 per target category
feat_data = {}
for cat in active_cats:
    if cat not in classes:
        print(f"  WARNING: '{cat}' not in classifier -- skipping")
        continue
    idx      = classes.index(cat)
    coefs    = coef_matrix[idx]
    top_idx  = np.argsort(coefs)[::-1][:10]
    feat_data[cat] = {
        "terms" : [feature_names[i] for i in top_idx],
        "values": [float(coefs[i])   for i in top_idx],
    }
    print(f"  [{cat}] top term: '{feat_data[cat]['terms'][0]}'  "
          f"coef={feat_data[cat]['values'][0]:.4f}")

# ---------------------------------------------------------------------------
# Figure 4: horizontal bar charts (IEEE style, 300 DPI)
# ---------------------------------------------------------------------------
print("\n  Building fig4_top_features.png ...")

n_cats = len(feat_data)
ncols  = 3
nrows  = (n_cats + ncols - 1) // ncols   # ceil division

fig, axes = plt.subplots(nrows, ncols, figsize=(11.5, 4.2 * nrows))
# Ensure axes is always 2D
if nrows == 1:
    axes = axes.reshape(1, ncols)

cat_order = [c for c in active_cats if c in feat_data]

for plot_idx, cat in enumerate(cat_order):
    r, c = divmod(plot_idx, ncols)
    ax = axes[r, c]

    terms  = feat_data[cat]["terms"]
    values = feat_data[cat]["values"]

    # Reverse so highest-coefficient term is at the TOP of the horizontal chart
    terms_disp  = [t[:32] for t in reversed(terms)]
    values_disp = list(reversed(values))
    color = CAT_COLORS.get(cat, "#1a6faf")

    bars = ax.barh(
        terms_disp, values_disp,
        color=color, height=0.65,
        edgecolor="white", linewidth=0.3, alpha=0.85,
    )

    x_max = max(values_disp)
    for bar, val in zip(bars, values_disp):
        ax.text(
            val + x_max * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center", ha="left", fontsize=6, color="#333333",
        )

    ax.set_title(cat, fontsize=8.5, fontweight="bold", pad=4)
    ax.set_xlabel("SVM Coefficient", fontsize=7, labelpad=3)
    ax.set_xlim(0, x_max * 1.25)
    ax.tick_params(axis="y", length=0, labelsize=6.5)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

# Hide any unused subplot cells
for unused_idx in range(n_cats, nrows * ncols):
    r, c = divmod(unused_idx, ncols)
    axes[r, c].set_visible(False)

fig.suptitle(
    "Fig. 4 — Top 10 TF-IDF Terms per Category (LinearSVC OvR Coefficients)",
    fontsize=9, y=1.005,
)
fig.tight_layout()

fig4_path = VALIDACION_DIR / "fig4_top_features.png"
fig.savefig(fig4_path, dpi=DPI, bbox_inches="tight")
plt.close(fig)
print(f"  Saved --> {fig4_path}")

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
print("\n" + "=" * 64)
print("DONE  --  outputs in output/validacion_estadistica/")
print("  cross_validation_results.csv")
print("  fig4_top_features.png")
print("=" * 64)

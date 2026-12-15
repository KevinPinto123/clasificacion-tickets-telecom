"""
run_per_class_all_models.py
Per-class metrics (precision, recall, F1, support) and macro averages for the
three classifiers compared in OE3.

Completes OE3: the existing output/analisis_complementario/per_class_metrics.csv covers LinearSVC
only, so the per-category comparison promised by the objective was executed for
one model out of three.

Reuses the exact configuration of train_classical_models.py: same partition
files, same TF-IDF parameters, same hyperparameters, same seed.

Outputs (output/metricas_por_categoria/):
  per_class_all_models.csv  -- long format: model, category, precision, recall, f1, support
  macro_summary.csv         -- one row per model: weighted/macro F1, accuracy, kappa
"""

import time
import warnings
from pathlib import Path

import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    classification_report,
    f1_score,
)

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path("output")
POR_CATEGORIA_DIR = OUTPUT_DIR / "metricas_por_categoria"
POR_CATEGORIA_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

TFIDF_PARAMS = dict(
    max_features=50_000,
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=2,
    strip_accents="unicode",
    analyzer="word",
)

MODELS = [
    ("LinearSVC",
     LinearSVC(C=1.0, max_iter=3000, random_state=RANDOM_SEED)),
    ("LogisticRegression",
     LogisticRegression(C=1.0, solver="lbfgs",
                        max_iter=2000, n_jobs=-1, random_state=RANDOM_SEED)),
    ("RandomForest",
     RandomForestClassifier(n_estimators=100, max_depth=None, n_jobs=-1,
                            random_state=RANDOM_SEED)),
]


def main() -> None:
    train_df = pd.read_csv(OUTPUT_DIR / "train_2024.csv", encoding="utf-8-sig",
                           low_memory=False)
    test_df = pd.read_csv(OUTPUT_DIR / "test_2024.csv", encoding="utf-8-sig",
                          low_memory=False)

    X_train = train_df["text_for_nlp"].astype(str)
    y_train = train_df["category"].astype(str)
    X_test = test_df["text_for_nlp"].astype(str)
    y_test = test_df["category"].astype(str)

    print(f"  Train: {len(X_train):,}  Test: {len(X_test):,}  "
          f"Classes: {y_train.nunique()}")

    per_class_rows = []
    summary_rows = []

    for name, clf in MODELS:
        print(f"\n  {name} ...")
        pipe = Pipeline([("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
                         ("clf", clf)])

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        infer_s = time.perf_counter() - t0

        report = classification_report(y_test, y_pred, output_dict=True,
                                       zero_division=0)
        for label, vals in report.items():
            if label in ("accuracy", "macro avg", "weighted avg"):
                continue
            per_class_rows.append({
                "model": name,
                "category": label,
                "precision": round(vals["precision"], 4),
                "recall": round(vals["recall"], 4),
                "f1_score": round(vals["f1-score"], 4),
                "support": int(vals["support"]),
            })

        summary_rows.append({
            "model": name,
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "f1_weighted": round(f1_score(y_test, y_pred, average="weighted",
                                          zero_division=0), 4),
            "f1_macro": round(f1_score(y_test, y_pred, average="macro",
                                       zero_division=0), 4),
            "cohen_kappa": round(cohen_kappa_score(y_test, y_pred), 4),
            "gap_weighted_minus_macro": round(
                f1_score(y_test, y_pred, average="weighted", zero_division=0)
                - f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "train_time_s": round(train_s, 2),
            "inference_time_s": round(infer_s, 3),
        })
        s = summary_rows[-1]
        print(f"    F1(w)={s['f1_weighted']}  F1(macro)={s['f1_macro']}  "
              f"brecha={s['gap_weighted_minus_macro']}  kappa={s['cohen_kappa']}")

    pd.DataFrame(per_class_rows).to_csv(
        POR_CATEGORIA_DIR / "per_class_all_models.csv", index=False,
        encoding="utf-8-sig")
    pd.DataFrame(summary_rows).to_csv(
        POR_CATEGORIA_DIR / "macro_summary.csv", index=False, encoding="utf-8-sig")

    # Tabla de F1 por categoria (tabla 19), ordenada por soporte en prueba.
    pc = pd.DataFrame(per_class_rows)
    tabla = pc.pivot(index="category", columns="model", values="f1_score")
    tabla["n"] = pc.groupby("category")["support"].first()
    tabla = tabla.sort_values("n", ascending=False)
    print(f"\n  F1 por categoria en el conjunto de prueba (n = {len(X_test):,})")
    print(f"  {'#':>2}  {'Categoria':<36} {'n':>6} {'LinearSVC':>10} {'Reg.Log.':>9} {'RForest':>8}")
    for i, (cat, r) in enumerate(tabla.iterrows(), 1):
        print(f"  {i:>2}  {cat[:36]:<36} {int(r['n']):>6,} {r['LinearSVC']:>10.4f} "
              f"{r['LogisticRegression']:>9.4f} {r['RandomForest']:>8.4f}")

    print(f"\n  Saved -> {POR_CATEGORIA_DIR / 'per_class_all_models.csv'}")
    print(f"  Saved -> {POR_CATEGORIA_DIR / 'macro_summary.csv'}")


if __name__ == "__main__":
    main()

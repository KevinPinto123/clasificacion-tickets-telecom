"""
run_ablation_a1.py
Prueba A1 -- ablacion de la cadena de la etiqueta.

Comprueba que "el desempeno de LinearSVC no depende exclusivamente de la
aparicion literal del nombre de la categoria en el texto de entrada."

El diagnostico del OE1 establecio que 159 798 registros (95,85 %) contienen
literalmente el nombre de su propia categoria dentro del texto de entrada.
Este script suprime esa cadena y reentrena bajo condiciones identicas.

Diseno: el control NO es el experimento original, sino el mismo texto sometido
a la misma normalizacion canonica pero conservando la etiqueta. De ese modo la
unica diferencia entre ambas condiciones es la presencia de la cadena, y no el
preprocesamiento.

Condiciones evaluadas:
  1. Particion estratificada  -- control / ablacion
  2. Particion agrupada       -- control / ablacion   (solapamiento exacto = 0)

Salidas (output/ablation_a1/):
  summary.csv            -- una fila por condicion
  per_class_metrics.csv  -- metricas por clase en cada condicion
  removal_stats.csv      -- cuantos textos contenian la cadena y cuantos quedaron vacios
"""

import re
import time
import unicodedata
import warnings
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

OUT = Path("output/ablation_a1")
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

TFIDF_PARAMS = dict(
    max_features=50_000,
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=2,
    strip_accents="unicode",
    analyzer="word",
)

_RE_NON_ALNUM = re.compile(r"[^0-9a-z]+")
_RE_SPACES = re.compile(r" {2,}")

# Clases de equivalencia para tolerar acentos al buscar la etiqueta dentro del
# texto crudo, que conserva la grafia original del operador.
_ACCENT_CLASSES = {
    "a": "[aáàäâ]", "e": "[eéèëê]", "i": "[iíìïî]",
    "o": "[oóòöô]", "u": "[uúùüû]", "n": "[nñ]", "c": "[cç]",
}
_LETTER = "0-9a-zA-ZáéíóúüñÁÉÍÓÚÜÑ"
_SEP = f"[^{_LETTER}]+"


def build_label_pattern(cat_canon: str):
    """Regex que localiza el nombre de la categoria dentro del texto crudo.

    Tolera las variantes de grafia observadas en el corpus: guion bajo, guion
    largo, espacio de no separacion y vocales acentuadas.
    """
    if not cat_canon:
        return None
    words = cat_canon.split()
    parts = ["".join(_ACCENT_CLASSES.get(ch, re.escape(ch)) for ch in w)
             for w in words]
    body = _SEP.join(parts)
    return re.compile(rf"(?<![{_LETTER}]){body}(?![{_LETTER}])", re.IGNORECASE)


def canon(text: str) -> str:
    """Forma canonica: minusculas, sin acentos, sin puntuacion, espacios simples.

    Neutraliza las variantes notacionales del corpus (guion bajo, guion largo,
    espacio de no separacion U+00A0) para que la comparacion entre el nombre de
    la categoria y el texto sea insensible a la grafia.
    """
    t = unicodedata.normalize("NFKD", str(text))
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.lower()
    t = _RE_NON_ALNUM.sub(" ", t)
    t = _RE_SPACES.sub(" ", t)
    return t.strip()


def strip_label(text_canon: str, cat_canon: str) -> str:
    """Elimina del texto todas las apariciones de la cadena de la categoria."""
    if not cat_canon:
        return text_canon
    out = re.sub(rf"\b{re.escape(cat_canon)}\b", " ", text_canon)
    return _RE_SPACES.sub(" ", out).strip()


def evaluate(X_tr, y_tr, X_te, y_te, condition: str,
             per_class_rows: list) -> dict:
    pipe = Pipeline([("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
                     ("clf", LinearSVC(C=1.0, max_iter=3000,
                                       random_state=RANDOM_SEED))])
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    train_s = time.perf_counter() - t0
    y_pred = pipe.predict(X_te)

    report = classification_report(y_te, y_pred, output_dict=True,
                                   zero_division=0)
    for label, vals in report.items():
        if label in ("accuracy", "macro avg", "weighted avg"):
            continue
        per_class_rows.append({
            "condition": condition,
            "category": label,
            "precision": round(vals["precision"], 4),
            "recall": round(vals["recall"], 4),
            "f1_score": round(vals["f1-score"], 4),
            "support": int(vals["support"]),
        })

    res = {
        "condition": condition,
        "train_rows": len(X_tr),
        "test_rows": len(X_te),
        "accuracy": round(accuracy_score(y_te, y_pred), 4),
        "f1_weighted": round(f1_score(y_te, y_pred, average="weighted",
                                      zero_division=0), 4),
        "f1_macro": round(f1_score(y_te, y_pred, average="macro",
                                   zero_division=0), 4),
        "cohen_kappa": round(cohen_kappa_score(y_te, y_pred), 4),
        "train_time_s": round(train_s, 2),
    }
    print(f"    {condition:34s} F1(w)={res['f1_weighted']:.4f}  "
          f"F1(macro)={res['f1_macro']:.4f}  kappa={res['cohen_kappa']:.4f}")
    return res


def main() -> None:
    df = pd.read_csv("output/dataset_clean_2024.csv", low_memory=False)
    df["text_for_nlp"] = df["text_for_nlp"].fillna("").astype(str)
    df["category"] = df["category"].astype(str)

    print(f"  Corpus: {len(df):,} registros, {df['category'].nunique()} categorias")

    df["cat_canon"] = df["category"].map(canon)

    # -- Ablacion sobre el texto CRUDO: directamente comparable con el
    #    experimento principal, que emplea text_for_nlp sin alterar.
    patterns = {c: build_label_pattern(canon(c))
                for c in df["category"].unique()}
    df["text_raw_abl"] = [
        _RE_SPACES.sub(" ", patterns[cat].sub(" ", txt)).strip()
        if patterns[cat] else txt
        for txt, cat in zip(df["text_for_nlp"], df["category"])
    ]

    # -- Ablacion ESTRICTA: suprime los nombres de las 26 categorias de todos
    #    los textos. Evita la asimetria de la ablacion simple, en la que el
    #    nombre de una categoria permanece en los textos de las demas y puede
    #    operar como indicador negativo.
    all_pats = list(patterns.values())

    def strip_all(txt: str) -> str:
        for p in all_pats:
            if p is not None:
                txt = p.sub(" ", txt)
        return _RE_SPACES.sub(" ", txt).strip()

    df["text_raw_abl_all"] = df["text_for_nlp"].map(strip_all)

    # -- Ablacion sobre el texto NORMALIZADO: control de robustez frente a las
    #    variantes notacionales (guion bajo, guion largo, espacio duro).
    df["text_canon"] = df["text_for_nlp"].map(canon)
    df["text_canon_abl"] = [strip_label(t, c)
                            for t, c in zip(df["text_canon"], df["cat_canon"])]

    rows = []
    for tag, base, abl in [("crudo", "text_for_nlp", "text_raw_abl"),
                           ("crudo_total", "text_for_nlp", "text_raw_abl_all"),
                           ("normalizado", "text_canon", "text_canon_abl")]:
        contains = (df[base] != df[abl])
        empty_after = (df[abl].str.strip() == "")
        rows.append({
            "regimen_texto": tag,
            "registros": len(df),
            "contienen_la_etiqueta": int(contains.sum()),
            "pct_contienen": round(100 * contains.mean(), 2),
            "vacios_tras_ablacion": int(empty_after.sum()),
            "pct_vacios": round(100 * empty_after.mean(), 2),
        })
        print(f"  [{tag}] contienen la etiqueta: "
              f"{rows[-1]['contienen_la_etiqueta']:,} "
              f"({rows[-1]['pct_contienen']} %)  |  vacios tras ablacion: "
              f"{rows[-1]['vacios_tras_ablacion']:,}")
    pd.DataFrame(rows).to_csv(OUT / "removal_stats.csv", index=False,
                              encoding="utf-8-sig")

    summary, per_class = [], []

    # ---- Particion estratificada 80/20, semilla 42 -------------------------
    print("\n  [1/2] Particion estratificada")
    tr, te = train_test_split(df, test_size=0.20, random_state=RANDOM_SEED,
                              stratify=df["category"])
    for tag, base, abl in [("crudo", "text_for_nlp", "text_raw_abl"),
                           ("crudoTotal", "text_for_nlp", "text_raw_abl_all"),
                           ("normalizado", "text_canon", "text_canon_abl")]:
        summary.append(evaluate(tr[base], tr["category"],
                                te[base], te["category"],
                                f"estratificada_{tag}_control", per_class))
        summary.append(evaluate(tr[abl], tr["category"],
                                te[abl], te["category"],
                                f"estratificada_{tag}_ablacion", per_class))

    # ---- Particion agrupada por texto identico ----------------------------
    print("\n  [2/2] Particion agrupada por texto identico")
    groups = pd.util.hash_pandas_object(df["text_for_nlp"],
                                        index=False).astype(str)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2,
                                 random_state=RANDOM_SEED)
    tr_idx, te_idx = next(splitter.split(df, df["category"], groups=groups))
    gtr, gte = df.iloc[tr_idx], df.iloc[te_idx]
    for tag, base, abl in [("crudo", "text_for_nlp", "text_raw_abl"),
                           ("crudoTotal", "text_for_nlp", "text_raw_abl_all"),
                           ("normalizado", "text_canon", "text_canon_abl")]:
        summary.append(evaluate(gtr[base], gtr["category"],
                                gte[base], gte["category"],
                                f"agrupada_{tag}_control", per_class))
        summary.append(evaluate(gtr[abl], gtr["category"],
                                gte[abl], gte["category"],
                                f"agrupada_{tag}_ablacion", per_class))

    sdf = pd.DataFrame(summary)
    sdf.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_class).to_csv(OUT / "per_class_metrics.csv", index=False,
                                   encoding="utf-8-sig")

    print("\n  --- Variacion por ablacion ---")
    pairs = [(f"{p}_{t}_control", f"{p}_{t}_ablacion")
             for p in ("estratificada", "agrupada")
             for t in ("crudo", "crudoTotal", "normalizado")]
    for base, abl in pairs:
        b = sdf[sdf.condition == base].iloc[0]
        a = sdf[sdf.condition == abl].iloc[0]
        print(f"  {base.replace('_control',''):28s} "
              f"F1(w) {b.f1_weighted:.4f} -> {a.f1_weighted:.4f} "
              f"({a.f1_weighted - b.f1_weighted:+.4f})   "
              f"F1(macro) {b.f1_macro:.4f} -> {a.f1_macro:.4f} "
              f"({a.f1_macro - b.f1_macro:+.4f})")

    print(f"\n  Saved -> {OUT}")


if __name__ == "__main__":
    main()

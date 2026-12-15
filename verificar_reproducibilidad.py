"""
verificar_reproducibilidad.py
Evidencia de la tabla 16 (3.4.6). Comprueba, sin suponer nada, las cuatro
condiciones de reproducibilidad del OE2 y deja el resultado en
evidencias/08_oe2_reproducibilidad.log.

  V1  Semilla unica: la particion 80/20 regenerada con semilla 42 es identica,
      fila por fila, a los archivos train_2024.csv y test_2024.csv usados.
  V2  Ajuste solo con entrenamiento: el vocabulario y los pesos IDF del
      Pipeline coinciden con un TF-IDF ajustado solo con train y difieren de
      uno ajustado con todo el corpus. Dos entrenamientos dan las mismas
      predicciones.
  V3  Completitud del texto: ningun ticket de train o test tiene texto vacio.
  V4  Trazabilidad: 168 646 - 1 909 - 22 = 166 715 = 133 372 + 33 343.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

OUT = Path("output")
LOG = Path("evidencias") / "08_oe2_reproducibilidad.log"
SEED = 42
TFIDF_PARAMS = dict(max_features=50_000, ngram_range=(1, 2), sublinear_tf=True,
                    min_df=2, strip_accents="unicode", analyzer="word")

lineas = []
def p(s=""):
    print(s)
    lineas.append(s)

def ok(c):
    return "CUMPLE" if c else "NO CUMPLE"

p("=" * 64)
p("VERIFICACION DE REPRODUCIBILIDAD (OE2, tabla 16)")
p("=" * 64)

tr = pd.read_csv(OUT / "train_2024.csv", encoding="utf-8-sig", low_memory=False)
te = pd.read_csv(OUT / "test_2024.csv", encoding="utf-8-sig", low_memory=False)

# ---------------------------------------------------------------- V1
p("\n[V1] Semilla unica en particiones y clasificadores")
p("  Declaraciones de la semilla en el codigo:")
patron = re.compile(r"(RANDOM_SEED\s*=\s*42|random_state\s*=\s*(42|RANDOM_SEED))")
for f in ["src_datos/build_dataset.py", "src_datos/filter_2024.py",
          "train_classical_models.py", "run_validacion_estadistica.py",
          "audit_grouped_split.py", "run_ablation_a1.py"]:
    for n, l in enumerate(Path(f).read_text(encoding="utf-8").splitlines(), 1):
        if patron.search(l):
            p(f"    {f}:{n}: {l.strip()}")

full = pd.read_csv(OUT / "dataset_clean.csv", encoding="utf-8-sig",
                   low_memory=False, parse_dates=["created_at"])
df = full[full["created_at"] >= pd.Timestamp("2024-01-01")].reset_index(drop=True)
cc = df["category"].value_counts()
df_ok = df[df["category"].isin(cc[cc >= 2].index)]

def particion(semilla):
    a, b = train_test_split(df_ok, test_size=0.2, random_state=semilla,
                            stratify=df_ok["category"])
    return a, b

a42, b42 = particion(SEED)
a42b, _ = particion(SEED)
a7, _ = particion(7)
igual_tr = (a42["ticket_id"].astype(str).values == tr["ticket_id"].astype(str).values).all() \
    and (a42["text_for_nlp"].astype(str).values == tr["text_for_nlp"].astype(str).values).all()
igual_te = (b42["ticket_id"].astype(str).values == te["ticket_id"].astype(str).values).all() \
    and (b42["text_for_nlp"].astype(str).values == te["text_for_nlp"].astype(str).values).all()
repite = a42.index.equals(a42b.index)
otra = (a42.index.values != a7.index.values).mean()
p(f"  Particion regenerada con semilla 42: train {len(a42):,} / test {len(b42):,}")
p(f"  Igual fila por fila a train_2024.csv : {igual_tr}")
p(f"  Igual fila por fila a test_2024.csv  : {igual_te}")
p(f"  Dos ejecuciones con semilla 42 iguales: {repite}")
p(f"  Control: con semilla 7 la particion es otra ({otra:.1%} de posiciones distintas)")
v1 = igual_tr and igual_te and repite
p(f"  Resultado V1: {ok(v1)}")

# ---------------------------------------------------------------- V2
p("\n[V2] Ajuste de la representacion solo con entrenamiento")
Xtr, ytr = tr["text_for_nlp"].astype(str), tr["category"].astype(str)
Xte = te["text_for_nlp"].astype(str)

def pipe():
    return Pipeline([("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
                     ("clf", LinearSVC(C=1.0, max_iter=3000, random_state=SEED))])

pa = pipe().fit(Xtr, ytr)
v_pipe = pa.named_steps["tfidf"]
v_tr = TfidfVectorizer(**TFIDF_PARAMS).fit(Xtr)
v_all = TfidfVectorizer(**TFIDF_PARAMS).fit(pd.concat([Xtr, Xte]))

voc_igual_tr = v_pipe.vocabulary_ == v_tr.vocabulary_
idf_igual_tr = np.allclose(v_pipe.idf_, v_tr.idf_)
voc_dif_all = len(set(v_pipe.vocabulary_) ^ set(v_all.vocabulary_))
p(f"  Vocabulario del Pipeline = TF-IDF ajustado solo con train : {voc_igual_tr}")
p(f"  Pesos IDF del Pipeline   = TF-IDF ajustado solo con train : {idf_igual_tr}")
p(f"  Terminos distintos frente a un TF-IDF ajustado con todo el corpus: {voc_dif_all:,}")
p("    (si el Pipeline hubiera visto el test, esta cifra seria 0)")

pb = pipe().fit(Xtr, ytr)
pred_a, pred_b = pa.predict(Xte), pb.predict(Xte)
iguales = (pred_a == pred_b).all()
p(f"  Dos entrenamientos independientes, predicciones identicas: {iguales} "
  f"({(pred_a == pred_b).sum():,} de {len(pred_a):,})")
v2 = voc_igual_tr and idf_igual_tr and voc_dif_all > 0 and iguales
p(f"  Resultado V2: {ok(v2)}")

# ---------------------------------------------------------------- V3
p("\n[V3] Completitud del campo de entrada tras la limpieza")
vac_tr = (tr["text_for_nlp"].fillna("").astype(str).str.strip() == "").sum()
vac_te = (te["text_for_nlp"].fillna("").astype(str).str.strip() == "").sum()
cat_nul = tr["category"].isna().sum() + te["category"].isna().sum()
p(f"  Textos vacios en train: {vac_tr}   en test: {vac_te}")
p(f"  Categorias nulas: {cat_nul}")
p(f"  Registros conservados: {len(tr) + len(te):,}")
v3 = vac_tr == 0 and vac_te == 0 and cat_nul == 0
p(f"  Resultado V3: {ok(v3)}")

# ---------------------------------------------------------------- V4
p("\n[V4] Trazabilidad de la cadena de depuracion")
log = Path("evidencias/01_oe1_build_dataset.log").read_text(encoding="utf-8")
brutos = int(re.search(r"Total loaded : (\d+)", log).group(1))
calidad = int(re.search(r"dropped (\d+) with empty text", log).group(1))
prueba = int(re.search(r"Rows removed by DROP: (\d+)", log).group(1))
final = int(re.search(r"Rows after consolidation: (\d+)", log).group(1))
p(f"  Segun 01_oe1_build_dataset.log: {brutos:,} - {calidad:,} - {prueba:,} = {brutos - calidad - prueba:,}")
p(f"  Registros tras consolidacion en el log: {final:,}")
p(f"  Train + test en disco: {len(tr):,} + {len(te):,} = {len(tr) + len(te):,}")
v4 = brutos - calidad - prueba == final == len(tr) + len(te)
p(f"  Resultado V4: {ok(v4)}")

p("\n" + "=" * 64)
p(f"RESUMEN  V1 {ok(v1)} | V2 {ok(v2)} | V3 {ok(v3)} | V4 {ok(v4)}")
p("=" * 64)
LOG.write_text("\n".join(lineas) + "\n", encoding="utf-8")

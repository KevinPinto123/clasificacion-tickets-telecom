"""
verificar_oe1_corpus.py
Evidencia del OE1: caracterizacion del corpus y auditoria de duplicacion.
Imprime solo conteos y estadisticos; no muestra textos ni campos personales.
Salida: evidencias/02_oe1_caracterizacion.log

  C1  Origen de los 1 909 registros descartados (texto vacio / categoria nula)
  C2  Distribucion de las 26 categorias y razon de desbalance
  C3  Longitud del texto de entrada
  C4  Auditoria de duplicacion y solapamiento entre particiones
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src_datos")
import build_dataset as b  # noqa: E402

OUT = Path("output")
LOG = Path("evidencias") / "02_oe1_caracterizacion.log"
lineas = []


def p(s=""):
    print(s)
    lineas.append(s)


p("=" * 64)
p("CARACTERIZACION DEL CORPUS Y AUDITORIA DE DUPLICACION (OE1)")
p("=" * 64)

# ---------------------------------------------------------------- C1
p("\n[C1] Registros descartados por calidad")
raw = b.load_all_data(b.DATA_DIR)
vacio = raw["text_for_nlp"].fillna("").str.strip() == ""
nula = raw["category"].isna()
p(f"  Registros brutos                 : {len(raw):,}")
p(f"  Solo texto vacio                 : {(vacio & ~nula).sum():,}")
p(f"  Solo categoria nula              : {(~vacio & nula).sum():,}")
p(f"  Texto vacio y categoria nula     : {(vacio & nula).sum():,}")
p(f"  Total descartado                 : {(vacio | nula).sum():,}")
p(f"  Registros con categoria asignada : {(~nula).sum():,} ({(~nula).mean():.2%})")

# ---------------------------------------------------------------- C2
df = pd.read_csv(OUT / "dataset_clean_2024.csv", encoding="utf-8-sig", low_memory=False)
df["text_for_nlp"] = df["text_for_nlp"].fillna("").astype(str)
p(f"\n[C2] Distribucion de categorias (corpus final: {len(df):,} tickets)")
vc = df["category"].value_counts()
p(f"  {'#':>2}  {'Categoria':<38} {'n':>7} {'%':>7}")
for i, (c, n) in enumerate(vc.items(), 1):
    p(f"  {i:>2}  {c[:38]:<38} {n:>7,} {n / len(df):>7.2%}")
p(f"  Categorias: {len(vc)}")
p(f"  Mayor / menor: {vc.iloc[0]:,} / {vc.iloc[-1]:,} = razon {vc.iloc[0] / vc.iloc[-1]:,.1f}:1")
p(f"  Las 3 mayores concentran el {vc.iloc[:3].sum() / len(df):.2%} del corpus")

# ---------------------------------------------------------------- C3
p("\n[C3] Longitud del texto de entrada (titulo + descripcion)")
car = df["text_for_nlp"].str.len()
pal = df["text_for_nlp"].str.split().str.len()
p(f"  Caracteres : media {car.mean():.1f} | mediana {car.median():.0f} | min {car.min()} | max {car.max():,}")
p(f"  Palabras   : media {pal.mean():.1f} | mediana {pal.median():.0f}")

# ---------------------------------------------------------------- C4
p("\n[C4] Auditoria de duplicacion")
n = len(df)
distintos = df["text_for_nlp"].nunique()
conteo = df["text_for_nlp"].map(df["text_for_nlp"].value_counts())
rep_distintos = (df["text_for_nlp"].value_counts() > 1).sum()
filas_rep = (conteo > 1).sum()
identicas = df.duplicated(keep="first").sum()
p(f"  Registros del corpus                   : {n:,}")
p(f"  Textos distintos                       : {distintos:,} ({distintos / n:.2%})")
p(f"  Filas que no aportan texto nuevo       : {n - distintos:,} ({(n - distintos) / n:.2%})")
p(f"  Textos distintos que se repiten        : {rep_distintos:,}")
p(f"  Filas cuyo texto aparece mas de una vez: {filas_rep:,} ({filas_rep / n:.2%})")
p(f"  Filas identicas en todos sus campos    : {identicas:,} ({identicas / n:.2%})")
ids_rep = df[df.duplicated(keep=False)]["ticket_id"].astype(str)
p(f"  ... de ellas con ticket_id repetido    : {df[df.duplicated(keep='first')]['ticket_id'].astype(str).isin(ids_rep).mean():.2%}")

tr = pd.read_csv(OUT / "train_2024.csv", encoding="utf-8-sig", low_memory=False)
te = pd.read_csv(OUT / "test_2024.csv", encoding="utf-8-sig", low_memory=False)
en_train = te["text_for_nlp"].astype(str).isin(set(tr["text_for_nlp"].astype(str)))
p("\n  Particion estratificada 80/20 (semilla 42)")
p(f"  Filas de prueba con texto ya presente en entrenamiento: "
  f"{en_train.sum():,} de {len(te):,} ({en_train.mean():.2%})")

p("\n" + "=" * 64)
LOG.write_text("\n".join(lineas) + "\n", encoding="utf-8")

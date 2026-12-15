"""Evalúa LinearSVC sobre anonimizado/tickets_anonimizados.csv con los parámetros de la tesis."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

df = pd.read_csv("anonimizado/tickets_anonimizados.csv", keep_default_na=False)
tr, te = df[df.particion == "entrenamiento"], df[df.particion == "prueba"]
modelo = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), sublinear_tf=True,
                              min_df=2, strip_accents="unicode", analyzer="word")),
    ("clf", LinearSVC(C=1.0, max_iter=3000, random_state=42)),
]).fit(tr.texto, tr.categoria)
y, p = te.categoria, modelo.predict(te.texto)
print(f"Entrenamiento / prueba : {len(tr):,} / {len(te):,}")
print(f"Exactitud              : {accuracy_score(y, p):.4f}")
print(f"F1 ponderado           : {f1_score(y, p, average='weighted'):.4f}")
print(f"F1 macro               : {f1_score(y, p, average='macro'):.4f}")
print(f"Kappa de Cohen         : {cohen_kappa_score(y, p):.4f}")

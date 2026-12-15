"""
anonimizar_corpus.py
Genera la copia anonimizada del corpus mediante una lista de palabras permitidas.

Entrada : output/train_2024.csv, output/test_2024.csv   (privados)
          recursos/vocabulario_permitido.txt            palabras revisadas a mano
Salida  : anonimizado/tickets_anonimizados.csv
          anonimizado/verificacion.txt

En lugar de buscar qué borrar, se conserva solo lo que está en la lista. Todo lo demás se
elimina: números (teléfonos, IP, fechas, coordenadas, códigos), correos, enlaces, nombres de
personas, lugares y empresas, y cualquier sigla o palabra no revisada.

Campos: identificador nuevo, tipo (CM/PM/PLM), categoría, partición y texto.

Uso:  python anonimizar_corpus.py
"""
import re
import unicodedata
from pathlib import Path

import pandas as pd

OUT = Path("anonimizado")
VOCABULARIO = Path("recursos/vocabulario_permitido.txt")

permitidas = {
    w
    for linea in VOCABULARIO.read_text(encoding="utf-8").splitlines()
    if not linea.startswith("#")
    for w in linea.split()
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


# Primero se quitan completos los correos, los enlaces y los bloques con números.
RE_CORREO_URL = re.compile(r"https?://\S+|www\.\S+|\S+@\S+")
RE_CON_NUMERO = re.compile(r"[a-z0-9]*\d[a-z0-9]*")
RE_PALABRA = re.compile(r"[a-z]+")


def anonimizar(t: str) -> str:
    t = RE_CON_NUMERO.sub(" ", RE_CORREO_URL.sub(" ", norm(t)))
    return " ".join(w for w in RE_PALABRA.findall(t) if w in permitidas)


tr = pd.read_csv("output/train_2024.csv", low_memory=False)
te = pd.read_csv("output/test_2024.csv", low_memory=False)
tr["particion"], te["particion"] = "entrenamiento", "prueba"
df = pd.concat([tr, te], ignore_index=True)

OUT.mkdir(exist_ok=True)
texto = df["text_for_nlp"].fillna("").astype(str)
anon = texto.map(anonimizar)
salida = pd.DataFrame({
    "id": range(1, len(df) + 1),
    "tipo": df["ticket_type"].values,
    "categoria": df["category"].values,
    "particion": df["particion"].values,
    "texto": anon.values,
})
salida.to_csv(OUT / "tickets_anonimizados.csv", index=False, encoding="utf-8")

# ---------------------------------------------------------------- verificación sobre el archivo escrito
leido = pd.read_csv(OUT / "tickets_anonimizados.csv", dtype=str, keep_default_na=False)
usadas = {w for t in leido["texto"] for w in t.split()}
lineas = [
    "VERIFICACIÓN DE LA ANONIMIZACIÓN",
    f"Registros                            : {len(leido):,}",
    f"  entrenamiento / prueba             : {(leido.particion == 'entrenamiento').sum():,} / {(leido.particion == 'prueba').sum():,}",
    f"Campos                               : {', '.join(leido.columns)}",
    f"Palabras permitidas / usadas         : {len(permitidas):,} / {len(usadas):,}",
    f"Palabras fuera de la lista           : {len(usadas - permitidas):,}",
    f"Textos con algún número              : antes {int(texto.str.contains(r'[0-9]').sum()):,} | después {int(leido.texto.str.contains(r'[0-9]').sum()):,}",
    f"Textos con '@'                       : antes {int(texto.str.contains('@').sum()):,} | después {int(leido.texto.str.contains('@').sum()):,}",
    f"Textos vacíos tras anonimizar        : {int((leido.texto == '').sum()):,}",
]
(OUT / "verificacion.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
print("\n".join(lineas))

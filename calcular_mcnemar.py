"""
calcular_mcnemar.py
Contraste formal de McNemar (seccion 3.6.3). Lee la tabla de contingencia que
genero run_validacion_estadistica.py (mcnemar_test.txt) y muestra las
hipotesis, el estadistico y los valores p en notacion cientifica.
Salida: evidencias/05b_oe4_mcnemar_contraste.log
"""

import re
from pathlib import Path

from scipy.stats import binomtest, chi2

txt = Path("output/validacion_estadistica/mcnemar_test.txt").read_text(encoding="utf-8")
b = int(re.search(r"b\s+\(SVC correct, LR wrong\)\s*:\s*([\d,]+)", txt).group(1).replace(",", ""))
c = int(re.search(r"c\s+\(SVC wrong,\s+LR correct\)\s*:\s*([\d,]+)", txt).group(1).replace(",", ""))

estad = (abs(b - c) - 1) ** 2 / (b + c)
p_asin = chi2.sf(estad, df=1)
p_exac = binomtest(b, b + c, 0.5).pvalue
critico = chi2.ppf(0.95, df=1)

L = [
    "=" * 64,
    "CONTRASTE DE McNEMAR: LinearSVC frente a regresion logistica",
    "=" * 64,
    "H0: ambos clasificadores tienen la misma proporcion de error",
    "    (los pares discordantes se reparten por igual: b = c)",
    "H1: las proporciones de error son distintas (b != c)",
    "Nivel de significancia: alfa = 0.05",
    "",
    f"b (LinearSVC acierta, RL falla) : {b}",
    f"c (LinearSVC falla, RL acierta) : {c}",
    f"Pares discordantes b + c        : {b + c}",
    f"Razon b / c                     : {b / c:.1f}",
    "",
    "Estadistico con correccion de Yates:",
    f"  chi2 = (|b - c| - 1)^2 / (b + c) = ({abs(b - c) - 1})^2 / {b + c} = {estad:.2f}",
    f"  Valor critico chi2(1; 0.95)    : {critico:.2f}",
    f"  Valor p asintotico             : {p_asin:.2e}",
    f"  Valor p exacto (binomial)      : {p_exac:.2e}",
    "",
    "Decision: " + ("se rechaza H0" if p_asin < 0.05 else "no se rechaza H0")
    + f" (chi2 = {estad:.2f} > {critico:.2f}; p < 0.05)",
    "=" * 64,
]
print("\n".join(L))
Path("evidencias/05b_oe4_mcnemar_contraste.log").write_text("\n".join(L) + "\n", encoding="utf-8")

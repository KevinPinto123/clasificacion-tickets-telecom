"""
train_classical_models.py
Entrena y evalua tres clasificadores supervisados sobre la categoria del ticket.

Experimento principal del estudio. Los tres modelos comparten la misma
representacion TF-IDF y la misma particion, de modo que la unica variable es el
clasificador y las diferencias de desempeno son atribuibles a el.

    Entrada : output/train_2024.csv   133 372 registros
              output/test_2024.csv     33 343 registros
    Salida  : output/results_table3.csv
              output/confusion_matrix_best.png

No se aplica sobremuestreo: la evaluacion se hace sobre el conjunto de prueba
con su distribucion original, que es la del escenario operativo real.

Bibliotecas y para que se usa cada una:
    pandas        lectura de los CSV y manejo de las columnas del corpus
    scikit-learn  vectorizacion TF-IDF, los tres clasificadores y las metricas
    numpy         normalizacion por filas de la matriz de confusion
    matplotlib    render de la figura (backend 'Agg', sin ventana grafica)
    seaborn       mapa de calor de la matriz de confusion; opcional, hay
                  alternativa con matplotlib si no esta instalado

Ejecutar desde la raiz del proyecto:  python train_classical_models.py
"""

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend -- must be before pyplot import
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
    print("  [info] seaborn not found -- falling back to matplotlib for heatmap")

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# Representacion del texto. Identica para los tres modelos: es la condicion que
# permite atribuir las diferencias de la tabla al clasificador y no al preproceso.
#   max_features   techo del vocabulario; limita la dimensionalidad
#   ngram_range    unigramas y bigramas; los bigramas capturan terminos compuestos
#   sublinear_tf   aplica 1 + log(tf); amortigua las repeticiones dentro de un ticket
#   min_df         descarta terminos que aparecen en un solo documento (codigos, erratas)
#   strip_accents  unifica 'caida' y 'caída' en un mismo rasgo
TFIDF_PARAMS = dict(
    max_features=50_000,
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=2,
    strip_accents="unicode",
    analyzer="word",
)

# Cada modelo es un Pipeline de dos etapas: vectorizador y clasificador.
# Al ir el TfidfVectorizer dentro del Pipeline, 'fit' solo ve el conjunto de
# entrenamiento; sobre el de prueba se aplica unicamente 'transform'. El
# vocabulario y los pesos IDF del test nunca intervienen en el ajuste.
# Los tres usan random_state=42 y los hiperparametros por defecto de la
# biblioteca: no se ajustaron contra el conjunto de prueba.

MODELS = [
    (
        "LogisticRegression",
        Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            # scikit-learn >= 1.5 usa multinomial por defecto con solver lbfgs;
            # el parametro multi_class se elimina en 1.8. Omitirlo da el mismo
            # resultado y mantiene el script valido en versiones futuras.
            ("clf",   LogisticRegression(
                          C=1.0,
                          solver="lbfgs",
                          max_iter=2000,
                          n_jobs=-1,
                          random_state=42,
                      )),
        ]),
    ),
    (
        "LinearSVC",
        Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            ("clf",   LinearSVC(C=1.0, max_iter=3000, random_state=42)),
        ]),
    ),
    (
        "RandomForest",
        Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            ("clf",   RandomForestClassifier(
                          n_estimators=100,
                          max_depth=None,
                          n_jobs=-1,
                          random_state=42,
                      )),
        ]),
    ),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bar(width=64):
    return "=" * width

def _metrics(y_true, y_pred):
    """Metricas de la comparacion entre modelos.

    average='weighted' calcula la metrica por separado en cada una de las 26
    categorias y luego promedia esos valores ponderandolos por el soporte, es
    decir, por el numero de casos reales de cada categoria en el conjunto de
    prueba. No es un promedio simple: una categoria con 10 100 casos pesa mucho
    mas que una con 15. El promedio simple es average='macro' y se calcula en
    run_per_class_all_models.py.

    zero_division=0 fija en 0 la metrica de una categoria sin predicciones, en
    lugar de dejar una division por cero.
    """
    return {
        "Accuracy"    : accuracy_score(y_true, y_pred),
        "Precision_w" : precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall_w"    : recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1_w"        : f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "Cohen_Kappa" : cohen_kappa_score(y_true, y_pred),
    }


def plot_confusion_matrix(y_true, y_pred, model_name: str, metrics: dict,
                           out_path: Path, dpi: int = 300) -> None:
    labels     = sorted(set(y_true) | set(y_pred))
    cm         = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm    = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n          = len(labels)
    short_lbl  = [lb[:22] for lb in labels]

    fig, axes = plt.subplots(1, 2, figsize=(30, 14))
    cmap      = "Blues"
    annotate  = n <= 26     # always annotate (26 classes is borderline; small font)

    for ax, data, fmt, title_sfx in [
        (axes[0], cm,      "d",    "counts"),
        (axes[1], cm_norm, ".2f",  "row-normalised"),
    ]:
        if HAS_SEABORN:
            sns.heatmap(
                data, ax=ax,
                xticklabels=short_lbl, yticklabels=short_lbl,
                cmap=cmap, fmt=fmt, annot=annotate,
                annot_kws={"size": 6},
                linewidths=0.2, linecolor="#cccccc",
                vmin=(0 if fmt == ".2f" else None),
                vmax=(1 if fmt == ".2f" else None),
                cbar_kws={"shrink": 0.75},
            )
        else:
            im = ax.imshow(data, aspect="auto", cmap=cmap)
            plt.colorbar(im, ax=ax, shrink=0.75)
            if annotate:
                for r in range(n):
                    for c in range(n):
                        val = f"{data[r, c]:{fmt}}"
                        ax.text(c, r, val, ha="center", va="center", fontsize=5,
                                color="white" if data[r, c] > data.max() * 0.6 else "black")
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(short_lbl)
            ax.set_yticklabels(short_lbl)

        ax.set_xlabel("Predicted label", fontsize=11)
        ax.set_ylabel("True label",      fontsize=11)
        ax.set_title(f"Confusion Matrix ({title_sfx})\n{model_name}", fontsize=12, pad=8)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.tick_params(axis="y", rotation=0,  labelsize=7)

    fig.suptitle(
        f"Best model: {model_name}  |  "
        f"Accuracy={metrics['Accuracy']:.4f}  "
        f"F1(w)={metrics['F1_w']:.4f}  "
        f"Kappa={metrics['Cohen_Kappa']:.4f}",
        fontsize=13, y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(_bar())
    print("CLASSICAL MODELS TRAINING PIPELINE")
    print(_bar())

    # ------------------------------------------------------------------
    # STEP 1 -- Load
    # ------------------------------------------------------------------
    print("\n[1/4] Loading train_2024.csv and test_2024.csv ...")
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

    print(f"  Train : {len(X_train):>8,} samples  |  {y_train.nunique()} classes")
    print(f"  Test  : {len(X_test):>8,} samples")
    print(f"  NOTE  : RandomForest on sparse TF-IDF may take several minutes.")

    # ------------------------------------------------------------------
    # STEP 2 -- Train & evaluate
    # ------------------------------------------------------------------
    print("\n[2/4] Training and evaluating ...")
    results      = []
    trained_models = {}

    for name, pipeline in MODELS:
        print(f"\n  {'='*50}")
        print(f"  MODEL : {name}")
        print(f"  {'='*50}")

        # -- entrenamiento --
        # time.perf_counter() es el reloj monotono de mayor resolucion de
        # Python; no se ve afectado por cambios de hora del sistema. El tiempo
        # medido cubre el Pipeline completo: construir el vocabulario TF-IDF,
        # calcular los pesos IDF, transformar las 133 372 filas y ajustar el
        # clasificador. Es tiempo de pared sobre CPU, sin GPU.
        t_start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_time = time.perf_counter() - t_start
        print(f"  Train time     : {train_time:>8.2f} s")

        # -- inferencia --
        # Mide transformar las 33 343 filas de prueba con el vocabulario ya
        # ajustado y predecir su categoria. Es la latencia del lote completo,
        # no la de un ticket individual, y no equivale al tiempo de triaje.
        t_inf = time.perf_counter()
        y_pred = pipeline.predict(X_test)
        infer_time = time.perf_counter() - t_inf
        throughput = len(X_test) / infer_time
        print(f"  Inference time : {infer_time:>8.3f} s  ({throughput:,.0f} samples/s)")

        # -- metrics --
        m = _metrics(y_test, y_pred)
        print(f"  Accuracy       : {m['Accuracy']:>8.4f}")
        print(f"  Precision (w)  : {m['Precision_w']:>8.4f}")
        print(f"  Recall (w)     : {m['Recall_w']:>8.4f}")
        print(f"  F1 (w)         : {m['F1_w']:>8.4f}")
        print(f"  Cohen Kappa    : {m['Cohen_Kappa']:>8.4f}")

        # -- per-class classification report --
        print("\n  Per-class report:")
        report = classification_report(
            y_test, y_pred, zero_division=0,
            target_names=sorted(y_test.unique())
        )
        for line in report.splitlines():
            print(f"    {line}")

        results.append({
            "Model"           : name,
            "Accuracy"        : round(m["Accuracy"],    4),
            "Precision_w"     : round(m["Precision_w"], 4),
            "Recall_w"        : round(m["Recall_w"],    4),
            "F1_w"            : round(m["F1_w"],        4),
            "Cohen_Kappa"     : round(m["Cohen_Kappa"], 4),
            "Train_time_s"    : round(train_time,  2),
            "Inference_time_s": round(infer_time,  3),
        })
        trained_models[name] = (pipeline, y_pred)

    # ------------------------------------------------------------------
    # STEP 3 -- Save results CSV + console table
    # ------------------------------------------------------------------
    print(f"\n[3/4] Saving results_table3.csv ...")
    results_df = pd.DataFrame(results).sort_values("F1_w", ascending=False)
    results_df.to_csv(OUTPUT_DIR / "results_table3.csv", index=False, encoding="utf-8-sig")
    print(f"  --> output/results_table3.csv")

    w = [22, 9, 10, 9, 8, 8, 11, 11]
    header = (f"  {'Model':<{w[0]}} {'Accuracy':>{w[1]}} {'Prec(w)':>{w[2]}}"
              f" {'Rec(w)':>{w[3]}} {'F1(w)':>{w[4]}} {'Kappa':>{w[5]}}"
              f" {'Train(s)':>{w[6]}} {'Infer(s)':>{w[7]}}")
    print("\n  TABLE 3 -- MODEL COMPARISON")
    print(f"  {'-'*90}")
    print(header)
    print(f"  {'-'*90}")
    for _, row in results_df.iterrows():
        print(
            f"  {row['Model']:<{w[0]}}"
            f" {row['Accuracy']:>{w[1]}.4f}"
            f" {row['Precision_w']:>{w[2]}.4f}"
            f" {row['Recall_w']:>{w[3]}.4f}"
            f" {row['F1_w']:>{w[4]}.4f}"
            f" {row['Cohen_Kappa']:>{w[5]}.4f}"
            f" {row['Train_time_s']:>{w[6]}.2f}"
            f" {row['Inference_time_s']:>{w[7]}.3f}"
        )
    print(f"  {'-'*90}")

    # ------------------------------------------------------------------
    # STEP 4 -- Confusion matrix for best model (highest F1_w)
    # ------------------------------------------------------------------
    print(f"\n[4/4] Confusion matrix for best model ...")
    best_name = results_df.iloc[0]["Model"]
    best_row  = results_df.iloc[0].to_dict()
    _, y_pred_best = trained_models[best_name]

    print(f"  Best model : {best_name}  (F1_w={best_row['F1_w']:.4f})")

    cm_path = OUTPUT_DIR / "confusion_matrix_best.png"
    plot_confusion_matrix(
        y_test, y_pred_best,
        model_name=best_name,
        metrics={k: best_row[k] for k in ("Accuracy", "F1_w", "Cohen_Kappa")},
        out_path=cm_path,
        dpi=300,
    )
    print(f"  --> {cm_path}  (300 DPI)")

    print("\n" + _bar())
    print(f"DONE  --  Best: {best_name}  |  F1(w)={best_row['F1_w']:.4f}"
          f"  Kappa={best_row['Cohen_Kappa']:.4f}")
    print(_bar())


if __name__ == "__main__":
    main()

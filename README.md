# Clasificación automática de tickets de incidencias de telecomunicaciones

Código y copia anonimizada del corpus de la tesis *Clasificación automática de categorías de
tickets de incidencias de telecomunicaciones mediante aprendizaje automático supervisado*,
de Kevin Eduardo Pinto Acevedo.

## Resultados de la tesis (33 343 tickets de prueba, 26 categorías)

| Modelo | Exactitud | F1 ponderado | F1 macro | κ de Cohen |
|---|---|---|---|---|
| LinearSVC | 0.9908 | 0.9901 | 0.9224 | 0.9889 |
| Regresión logística | 0.9849 | 0.9830 | 0.8552 | 0.9818 |
| Random Forest | 0.9837 | 0.9816 | 0.8656 | 0.9804 |

## Cómo ejecutarlo

Requiere Python 3.13.

```
pip install -r requirements.txt
python verificar_copia_anonimizada.py
```

Con la copia anonimizada, LinearSVC obtiene un F1 ponderado de 0.9954. No coincide con el 0.9901
de la tesis porque el texto está más depurado (ver `anonimizado/LEEME.md`).

## Scripts

| Script | Qué hace |
|---|---|
| `src_datos/build_dataset.py` | Depura los registros y consolida las categorías |
| `src_datos/filter_2024.py` | Corte desde 2024 y partición estratificada 80/20, semilla 42 |
| `verificar_oe1_corpus.py` | Distribución, longitud y duplicación del corpus |
| `verificar_reproducibilidad.py` | Semilla, ajuste solo con entrenamiento y trazabilidad |
| `train_classical_models.py` | Entrena y compara los tres clasificadores |
| `run_per_class_all_models.py` | Métricas por categoría |
| `run_validacion_estadistica_parte2.py` | Validación cruzada de 5 pliegues |
| `run_validacion_estadistica.py` | Tabla de contingencia de McNemar |
| `calcular_mcnemar.py` | Contraste formal de McNemar |
| `audit_grouped_split.py` | Partición agrupada por texto idéntico |
| `run_ablation_a1.py` | Ablación del nombre de la categoría |
| `anonimizar_corpus.py` | Genera la copia anonimizada |
| `verificar_copia_anonimizada.py` | Evalúa LinearSVC sobre la copia anonimizada |

Salvo el último, los scripts leen el corpus original (`Data/` y `output/`), que es confidencial y
no está en este repositorio. Se incluyen para que se pueda revisar el procedimiento.

## Uso

Solo con fines educativos y de investigación.

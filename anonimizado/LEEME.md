# Corpus anonimizado

`tickets_anonimizados.csv` contiene 166 715 tickets, uno por fila:

| Campo | Descripción |
|---|---|
| id | Identificador nuevo, sin relación con el ticket original |
| tipo | CM (correctivo), PM (preventivo) o PLM (planificado) |
| categoria | Categoría operativa (26 categorías) |
| particion | entrenamiento (133 372) o prueba (33 343), igual que en la tesis |
| texto | Texto reducido a las palabras de una lista revisada a mano |

El texto conserva solo las palabras de `recursos/vocabulario_permitido.txt`. Se eliminó todo lo
demás: números (teléfonos, IP, fechas, coordenadas y códigos), correos, enlaces, nombres de
personas, lugares y empresas operadoras o contratistas. Se mantienen las marcas de equipos y las
palabras que forman parte del nombre de una categoría. 1 017 tickets quedan con el texto vacío.

| LinearSVC | Exactitud | F1 ponderado | F1 macro | κ de Cohen |
|---|---|---|---|---|
| Copia anonimizada | 0.9954 | 0.9954 | 0.9701 | 0.9945 |
| Corpus original (tesis) | 0.9908 | 0.9901 | 0.9224 | 0.9889 |

Los valores de la copia no reemplazan los de la tesis: el texto está más depurado, así que la
tarea es algo más fácil.

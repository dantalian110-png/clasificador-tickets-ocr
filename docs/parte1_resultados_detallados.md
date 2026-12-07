# Parte 1 — Clasificación de líneas de tickets

## Objetivo y alcance

Clasificar cada línea en `company`, `date`, `address`, `total` u `otro`. La entrada de esta parte es el texto anotado de `box` de SROIE; todavía no es texto extraído por Tesseract. Las etiquetas son débiles: se derivan de `entities` y de reglas espaciales, no de una anotación manual completa por línea.

## Datos y archivos

- Train: 626 tickets, 33,626 líneas originales.
- CSV: `outputs/sroie_train_lines_v1.csv`, con ticket, índice de línea, texto X, etiqueta y, grupo de empresa y bandera de ignorada.
- Script de reglas y generación: `audit_v1.py`.
- Script de experimentos de CV y errores: `week1_diagnostics.py`.

Tras excluir 117 líneas ignoradas quedan 33,509 ejemplos: `otro` 29,525; `company` 720; `address` 1,643; `date` 764; `total` 857. `otro` representa 88.1 %; por eso accuracy solo no describe el rendimiento por clase.

## Reglas débiles y límites conocidos

- `company`: coincidencia aproximada o fragmentos de empresa en la zona superior (39.7 %); se permiten nombres repartidos en ventanas espaciales.
- `date`: coincidencia con formatos numéricos o de mes delimitados. Una fecha puede etiquetar más de una línea si se repite en el ticket.
- `address`: fragmentos normalizados de al menos cuatro caracteres dentro de la dirección, hasta 50 % de la altura. En una muestra aleatoria de 15 líneas de la franja nueva, 15 eran partes reales de direcciones; la muestra no demuestra precisión perfecta.
- `total`: un importe de `entities` es positivo si comparte fila con un marcador fiable. Si el ticket no tiene fila fiable, se ignoran sus líneas candidatas. Si existe una línea fiable, otros candidatos del importe quedan como `otro`.
- Ocho conflictos `company`/`address` se ignoran. También hay un ticket con total vacío.
- Una muestra aleatoria de 10 líneas candidatas marcadas `otro` detectó una etiqueta errónea: `X51005806678`, línea 50, `7,838.80` está bajo el encabezado `TOTAL(RM)`. La regla de misma fila no reconoce encabezados de columna. Las métricas de `total` reflejan este ruido.
- En total, se ignoran 109 candidatos de 51 tickets sin fila fiable, más los 8 conflictos.

## Validación por empresa

Usamos `GroupKFold(n_splits=5)` con 226 grupos derivados del nombre de empresa normalizado. Los folds tienen tamaños desiguales:

| Fold | Tickets | Grupos | Líneas evaluadas | Líneas company |
|---:|---:|---:|---:|---:|
| 1 | 105 | 43 | 6,705 | 112 |
| 2 | 122 | 46 | 6,703 | 132 |
| 3 | 157 | 46 | 6,708 | 182 |
| 4 | 125 | 46 | 6,707 | 164 |
| 5 | 117 | 45 | 6,686 | 130 |

`TfidfVectorizer` está dentro del `Pipeline`, así el vocabulario y el IDF se ajustan solo con el train de cada fold. El mejor modelo se eligió entre seis candidatos en estos mismos folds, por lo que su resultado puede tener sesgo de selección; el test oficial se informa como una sola evaluación final.

## Comparación de modelos

Los números son media ± desviación estándar muestral del F1 en cinco folds. `Macro sin total` promedia `company`, `date`, `address` y `otro`.

| Vectorizador | Clasificador | F1 macro | Macro sin total | Company | Date | Address | Total | Otro |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Palabras | LogisticRegression | .6796 ± .0160 | .8477 ± .0176 | .6273 ± .0992 | .9487 ± .0265 | .8458 ± .0847 | .0071 ± .0113 | .9691 ± .0034 |
| Palabras | LinearSVC | .6995 ± .0279 | .8734 ± .0366 | .7130 ± .1104 | .9445 ± .0443 | .8656 ± .0888 | .0037 ± .0082 | .9706 ± .0054 |
| Palabras | ComplementNB | .4898 ± .0601 | .5997 ± .0735 | .6889 ± .1210 | .5328 ± .0530 | .3682 ± .0961 | .0503 ± .0226 | .8091 ± .0436 |
| `char_wb` (2,5) | LogisticRegression | .6892 ± .0254 | .8610 ± .0321 | .6756 ± .0997 | .9423 ± .0547 | .8568 ± .0926 | .0019 ± .0042 | .9694 ± .0052 |
| `char_wb` (2,5) | LinearSVC | **.7327 ± .0453** | **.8977 ± .0487** | .7748 ± .1330 | .9613 ± .0406 | .8838 ± .0990 | .0724 ± .0382 | .9710 ± .0065 |
| `char_wb` (2,5) | ComplementNB | .6479 ± .0256 | .8079 ± .0290 | .6705 ± .0559 | .8147 ± .0379 | .7896 ± .1019 | .0079 ± .0176 | .9568 ± .0085 |

`char_wb` + `LinearSVC` superó a palabras + `LinearSVC` en los cinco folds; las diferencias de F1 macro fueron +.0068, +.0263, +.0230, +.0461 y +.0638. Gana 5/5, pero no es significativo al 5 %: la prueba de signos bilateral da p = 2/32 = .0625; además, el primer fold solo gana +.0068. El modelo se eligió entre seis candidatos en los mismos folds, lo que añade sesgo de selección.

Con `class_weight="balanced"`, `char_wb` + `LinearSVC` obtuvo F1 macro .7678 ± .0422 y macro sin total .8990 ± .0480. El recall medio por fold de `company` subió de .7513 a .7887 y su precision bajó de .8143 a .7854; para `address`, recall .9123 a .9219 y precision .8694 a .8630. Para `total`, recall pasó de .0457 a .3205, con precision .1810 a .1985.

## Diagnóstico de total

En 621 de 857 líneas `total` (72.46 %), el texto normalizado también aparece como `otro`. Entre todas las apariciones de esos 282 textos, 621/2,216 = 28.02 % son `total`. La mayoría estricta de la etiqueta por texto en todo el conjunto sería `total` para 388 líneas; hay otras 109 líneas empatadas, por lo que un desempate favorable llega a 497/857 (58.0 %).

Ese conteo global no representa lo que ve un fold. En el lookup de mayoría de texto aprendido solo en train, el recall de `total` por fold fue 2.59 %, 1.46 %, 3.43 %, 3.29 % y 1.68 %. El modelo `char_wb` + `LinearSVC` obtuvo 2.59 %, 2.91 %, 2.94 %, 6.58 % y 7.82 %. El lookup exacto es una referencia, no un techo teórico: el modelo puede generalizar n-gramas a textos distintos.

La regresión logística de palabras dio recall de `total` 0.35 %; `class_weight="balanced"` elevó el recall a costa de precisión. El límite central es que la etiqueta `total` depende de contexto de fila que no forma parte de X. Añadir el marcador de fila a X sería un experimento aparte y debería evaluarse contra líneas revisadas manualmente para no medir únicamente cuánto reproduce la heurística de etiquetado.

## Errores de company

Con `char_wb` + `LinearSVC` sin pesos, 180 de 720 líneas `company` fueron falsos negativos. Su longitud mediana normalizada fue 17 caracteres; 12.2 % tenían ocho caracteres o menos. El 92.2 % estaba en la zona superior, así que el error no se explica solo por fragmentos cortos. Aparecen nombres de comercios poco vistos, variantes entre marca y razón social, y algunos nombres en el pie del ticket.

## Test oficial

Se entrenó una vez el modelo elegido (`TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5))` + `LinearSVC(C=1.0, max_iter=5000)`) con train y se evaluó una vez en los 347 tickets oficiales. Se omitió una línea vacía de box y se reemplazó texto con bytes inválidos durante la lectura. La evaluación conservó 18,655 líneas de 18,705 tras excluir 50 ignoradas.

| Clase | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| company | .9353 | .9060 | .9204 | 383 |
| date | .9902 | .9878 | .9890 | 411 |
| address | .9586 | .9607 | .9596 | 891 |
| total | .6115 | .2152 | .3184 | 446 |
| otro | .9747 | .9924 | .9834 | 16,524 |
| **Macro F1** |  |  | **.8342** | 18,655 |

Con nombres de empresa normalizados y comparación difusa ≥ .9, 258/347 tickets de test comparten empresa con train. Con igualdad de la clave normalizada son 253; el conteo depende del criterio de alias. Por ello, este test no mide rendimiento en comercios completamente nuevos. Además, la evaluación usa texto anotado de `box`, no OCR de Tesseract.

## Próxima etapa

En Semana 2 se aplicará OpenCV y Tesseract. La evaluación importante será medir la caída al pasar del texto anotado de `box` al texto OCR y volver a medir CER/WER y el efecto en el clasificador. El contexto de fila para `total` queda como experimento posterior.

## Resultado por empresa compartida en el test oficial

La clasificación difusa de nombres (ratio de `SequenceMatcher` ≥ .9 contra un comercio de train) separa 258 tickets compartidos y 89 no compartidos. Se entrenó una sola vez con todo train; las métricas siguientes usan las mismas predicciones y etiquetas débiles, separadas después por subconjunto. La primera fila es la más representativa de comercios no vistos.

| Subconjunto | Tickets | Líneas evaluadas | F1 macro | F1 company | F1 date | F1 address | F1 total | F1 otro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Comercio no compartido | 89 | 4,880 | .7577 | .7845 | .9668 | .9102 | .1488 | .9781 |
| Comercio compartido | 258 | 13,775 | .8568 | .9634 | .9967 | .9778 | .3610 | .9854 |
| Test completo | 347 | 18,655 | .8342 | .9204 | .9890 | .9596 | .3184 | .9834 |

El split fuzzy se definió con ratio ≥ .9. Si se exige igualdad de la clave normalizada, comparten empresa 253 tickets, así que el recuento depende de cómo se agrupen alias.

## Límites conocidos

- Las etiquetas son débiles y se derivan de `entities` y la geometría de `box`; no son una verdad de referencia manual completa.
- En train, 51 tickets no tienen una fila fiable donde el monto comparta fila con `TOTAL`; un ticket tiene `total` vacío. En total, 52/626 tickets no aportan una etiqueta positiva `total` fiable y se ignoran 109 líneas candidatas.
- La regla de misma fila falla con encabezados de columna. En la revisión apareció `X51005806678`, línea 50, importe `7,838.80` bajo `TOTAL(RM)`, etiquetado incorrectamente como `otro`.
- El texto de `box` es anotación/transcripción de SROIE, no la salida de Tesseract. El rendimiento actual no mide OCR.
- `total` no es confiable con texto de línea solamente: GroupKFold da F1 de `total` .0724 ± .0382 para el modelo elegido, y texto idéntico puede corresponder a total o precio.
- 258 de 347 tickets de test comparten empresa según la comparación difusa. El F1 .8342 del test oficial sobrestima lo esperable en comercios nuevos; en los 89 no compartidos el F1 macro fue .7577.
- El test contiene una línea vacía en `X51006328967` y una línea con dos bytes no UTF-8 en `X51006619503`, línea 8 (`KEPONG BARU` seguido por bytes `A3 AC`). Los bytes `A3 AC` se decodifican como un carácter de coma de ancho completo (`，`) en GBK/GB2312. El primer análisis los sustituyó por dos caracteres de reemplazo, así que esa línea pudo cambiar en esa ejecución.
- El mejor de seis modelos se seleccionó con los mismos cinco folds, por lo que su puntuación de CV tiene un sesgo de selección pequeño. El test oficial se usó una sola vez como evaluación final, pero comparte empresas y también usa etiquetas débiles.


El lookup de mayoría de texto, aprendido por separado dentro del train de cada fold, obtuvo recall `total` de 2.59 %, 1.46 %, 3.43 %, 3.29 % y 1.68 %. `char_wb` + `LinearSVC` obtuvo 2.59 %, 2.91 %, 2.94 %, 6.58 % y 7.82 %; el lookup sirve como referencia de memorización exacta, no como cota superior de un modelo que generaliza n-gramas.

Con `class_weight="balanced"`, `char_wb` + `LinearSVC` dio F1 macro .7678 ± .0422, macro sin `total` .8990 ± .0480 y F1 `total` .2433 ± .0533. En la muestra OOF de falsos negativos de `company`, hubo 180 líneas de 64 grupos de empresa; las cinco mayores aportan 83/180 (46.1 %): SANYU (36), AEON (17), POPULAR BOOK (12), KEDAI PAPAN YEW CHUAN (12) y YAM FRESH (6).

La revisión de dos errores muestra ruido de etiqueta además de errores del modelo. En `X51006502531`, `entities.company` es `FAMILYMART`, pero la línea 42 `WW.FAMILYMART.COM.MY` es el sitio web del pie del ticket; en `X51006619780`, `entities.company` es `YAM FRESH`, pero la línea 10 `208 YAM FRESH SIGNATURE-C` es un producto. Ambas líneas se etiquetaron como `company` por contener el nombre, aunque no son líneas de empresa.

- La rama de empresa `ratio >= .9 or company in texto` no limita coincidencias a la zona superior. De las 601 líneas que entraron por esa rama, 37 (6.2 %) están fuera de la zona; esas 37 también quedaron como etiquetas `company` finales. Algunas son menciones de pie o de producto, no el encabezado de empresa.

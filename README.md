# OCR de tickets y clasificación de líneas

Proyecto de tres semanas para recorrer un flujo de documentos: imagen → OpenCV → Tesseract → clasificador scikit-learn. Se usó SROIE 2019, con etiquetas débiles derivadas de las anotaciones `box` y `entities`.

## Resultado en una mirada

1. **Clasificación desde texto anotado:** `char_wb` (n-gramas 2–5) + `LinearSVC` obtuvo F1 macro **0.7327 ± 0.0453** en cinco folds `GroupKFold` agrupados por comercio. El F1 macro sin `total` fue 0.8977 ± 0.0487.
2. **Test oficial con texto `box`:** F1 macro **0.8342** en 347 tickets, pero 258 comparten empresa con train. En los 89 tickets de comercios no compartidos fue **0.7577**; esa cifra es más relevante para comercios nuevos. Las etiquetas siguen siendo débiles.
3. **Texto OCR alineado a la misma referencia `box`:** F1 macro **0.8329** para imagen original y **0.8275** para adaptativa (101,15). La diferencia pareada fue −0.0054, con IC bootstrap por ticket al 95 % [−0.0243, 0.0141]. El F1 solo cuenta líneas OCR alineadas: de 446 cajas `total`, solo 56 tuvieron cobertura en OCR original (12.6 %), así que ese F1 no representa extracción completa.

La validación inicial por empresa exacta usó `GroupKFold` determinista y dio 0.7327 ± 0.0453. En un control posterior se compararon grupos exactos (226) con fuzzy de ratio ≥ 0.9 y componentes conectados (220), usando `StratifiedGroupKFold` con 50 semillas pareadas: F1 macro medio 0.7387 exacto y 0.7333 fuzzy; Δ fuzzy−exacto −0.0054, IC t pareado del 95 % [−0.0073, −0.0036]. El intervalo no incluye cero bajo este diseño, y fuzzy quedó por debajo en 35 de 50 semillas. Estas cifras no se comparan directamente con 0.7327 porque usan otro splitter; el Δ también recoge los cambios de partición que induce la agrupación fuzzy. Los métodos por ancla y por componentes dieron los mismos grupos en estos datos, sin grupos de más de dos nombres; se eligieron componentes porque garantizan que todo par con ratio ≥ 0.9 permanezca junto.

## Flujo y decisiones

### 1. Datos y etiquetas débiles

SROIE tiene 626 tickets de train y 347 de test; cada ticket incluye imagen, `box` y `entities`. `box` contiene texto y coordenadas de cada anotación; `entities` contiene empresa, fecha, dirección y total. Las líneas se etiquetaron como `company`, `date`, `address`, `total` u `otro` con reglas de coincidencia textual y geometría.

En train había 33,626 líneas; 117 se ignoraron por ambigüedad o falta de una etiqueta fiable. Entre las 33,509 etiquetadas, `otro` representa 88.1 %, por lo que accuracy sola sería engañosa. La división para validación se hizo por empresa, no por línea: tickets del mismo comercio comparten formato y texto, y repartirlos entre train y validación filtraría información.

Las etiquetas son aproximadas, no una anotación manual completa. `total` es especialmente ambiguo: el mismo texto como `9.00` puede ser un precio de producto o el monto total, y su etiqueta depende de contexto que el clasificador de la primera versión no recibe.

### 2. OCR y OpenCV

Configuración OCR: Tesseract 5.4.0.20240606, idioma `eng`, `--psm 3`; `pytesseract` 0.3.13 es el puente de Python. OpenCV se usó para gris, Otsu, umbral adaptativo y deskew experimental.

El preprocesamiento no mejoró de forma consistente. Otsu empeoró más recibos de los que mejoró en las tres muestras pareadas. La adaptativa tuvo resultados mixtos; la configuración elegida en una rejilla, `blockSize=101, C=15`, empeoró en la muestra nueva de 2029: CER medio 0.1821 frente a 0.1523 sin preprocesar, con 10 mejoras y 20 empeoramientos. La adaptativa sí rescató algunos casos sin palabras OCR, pero una política que la activa cuando la imagen original devuelve cero palabras no elevó el F1 en el test alineado (0.8305 frente a 0.8329).

La confianza de Tesseract es un puntaje sobre palabras que el motor decidió reconocer; no mide directamente cuántos caracteres son correctos y no penaliza por sí sola texto omitido. Por eso se midió también CER frente a `box`, manteniendo la misma referencia al comparar variantes. `box` tiene errores propios, así que CER absoluto se interpreta con cautela.

### 3. Clasificación sobre OCR

El clasificador se entrenó con texto `box` y se aplicó a líneas OCR. Para fijar una referencia común, se etiquetaron primero las cajas `box`; cada línea OCR heredó la etiqueta de la caja con mayor intersección dividida entre el área OCR, siempre que el solapamiento llegara a 50 %. Una caja `box` ignorada también excluye la línea OCR; sin match, se asignó `otro`.

| Métrica por clase | Original F1 (soporte) | Adaptativa F1 (soporte) |
|---|---:|---:|
| company | .8711 (344) | .8567 (351) |
| date | .5939 (166) | .6189 (179) |
| address | .9377 (825) | .9135 (845) |
| total | .7863 (56) | .7748 (51) |
| otro | .9752 (8,483) | .9735 (9,069) |
| **F1 macro** | **.8329** | **.8275** |

La diferencia adaptativa − original fue −0.0054, IC bootstrap pareado por ticket (2,000 remuestreos) [−0.0243, 0.0141]. El intervalo incluye cero. Además del F1, se reporta cuántas cajas positivas no tuvieron cobertura OCR:

| Clase de caja | Positivos | Sin cobertura original | Sin cobertura adaptativa |
|---|---:|---:|---:|
| company | 383 | 44 | 34 |
| date | 411 | 247 | 232 |
| address | 891 | 74 | 51 |
| total | 446 | 390 | 395 |

El alto F1 condicional de `total` no implica buen recall de extracción completa: 87.4 % de cajas `total` no tuvo cobertura original. Una auditoría posterior halló que 321 de esas 390 cajas sí intersectan una línea OCR ancha que el umbral de 50 % sobre el área OCR rechaza; otras 66 no tienen intersección. La alineación por palabra recuperó centros OCR dentro de 312 de las 390 cajas, pero eso es cobertura geométrica y no garantiza que el monto se haya leído correctamente. La política de línea mixta y la evaluación completa por caja quedan como refinamiento pendiente.

## Límites y lectura correcta

- Las etiquetas de referencia proceden de reglas sobre `box` y `entities`; errores de etiqueta pueden afectar el F1.
- El test oficial comparte 258 de 347 comercios con train. Para generalización a comercios nuevos, la validación por empresa y el subconjunto de 89 comercios no compartidos son más informativos.
- El resultado OCR alineado es condicional a las líneas con cobertura; la cobertura, sobre todo de `date` y `total`, es baja. No se debe leer el F1 de `total` como desempeño extremo a extremo.
- La alineación usa cajas rectangulares y un umbral fijo. Las líneas OCR pueden fusionar varias anotaciones; el análisis por palabra aún no se ha usado para una evaluación final del clasificador.
- OpenCV no mejoró el OCR de forma general en estas muestras. El deskew se probó con giros sintéticos y un conjunto pequeño; no está validado como solución universal.
- La comparación de modelos se hizo en cinco folds y se eligió el mejor entre seis candidatos sobre esos mismos folds, lo que añade un sesgo de selección pequeño.
- El experimento opcional de entrenar el clasificador con texto OCR del train no se realizó.

## Scripts

Los ejecutables y módulos están bajo `scripts/`, agrupados por etapa:

| Etapa | Archivos | Uso |
|---|---|---|
| Etiquetas | `audit_v1.py` (módulo: funciones de etiquetado y geometría, sin efectos al importarse), `build_train_table.py` (genera `outputs/sroie_train_lines_v1.csv`), `dataset_paths.py` (lee `SROIE_ROOT`) | Construir la tabla de líneas con etiquetas débiles. |
| Evaluación del texto | `week1_diagnostics.py`, `eval_official_split.py`, `company_grouping.py`, `audit_company_groups.py`, `compare_fuzzy_groups_cv.py` | Validación por grupos de empresa, test oficial (compartidos vs. no compartidos), agrupación fuzzy y control de 50 semillas. |
| OCR y OpenCV | `ocr_baseline.py`, `ocr_cer.py`, `ocr_preprocess.py`, `ocr_preprocess_audit.py`, `ocr_adaptive_grid.py`, `ocr_deskew_audit.py` | Medir OCR, CER, binarización y deskew. |
| Clasificador sobre OCR | `week3_align_ocr.py` | Evaluación principal con etiquetas transferidas desde cajas `box`. |
| Auditorías exploratorias | `ocr_line_labels.py` (votación por palabra, pura y con pruebas), `week3_ocr_generalization.py`, `week3_alignment_diagnostic.py`, `week3_uncovered_categories.py`, `week3_word_coverage.py`, `week3_ocr_line_conflicts.py`, `week3_partial_ignored.py` | Diagnósticos de alineación y líneas mixtas; no reemplazan la métrica principal documentada arriba. |

Todo script que lee el dataset obtiene su ubicación de la variable de entorno `SROIE_ROOT` (ver abajo). Los scripts `week3_*` y `eval_official_split.py` dependen de la tabla que genera `build_train_table.py`.

## Reproducibilidad

Entorno usado: Python 3.14.4. Dependencias Python fijadas en `requirements.txt`; Tesseract es un ejecutable externo y debe instalarse aparte, con inglés disponible y `tesseract.exe` en `PATH`.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

El conjunto SROIE no se incluye. Descárgalo aparte y apunta `SROIE_ROOT` a su carpeta raíz, que debe contener `train/` y `test/`:

```powershell
$env:SROIE_ROOT = "C:\ruta\a\SROIE2019"
```

Si la variable falta, los scripts terminan con un mensaje que lo indica. Ejecuta los comandos desde la raíz del proyecto:

```powershell
python scripts/build_train_table.py
python scripts/week1_diagnostics.py
python scripts/ocr_baseline.py
python scripts/ocr_preprocess_audit.py
python scripts/week3_align_ocr.py
```

`build_train_table.py` genera la tabla de train en `outputs/`; la evaluación y el alineamiento OCR la requieren. Los CSV e imágenes generados se conservan localmente y están excluidos del control de versiones. Los informes completos de cada etapa quedaron como notas en `docs/`.

### Pruebas

Las pruebas no necesitan el dataset ni Tesseract (las de `label_ocr_line` y de agrupación solo usan la biblioteca estándar):

```powershell
python -m unittest discover -s tests -v
```

Cubren la votación por palabra de las líneas OCR (`ocr_line_labels.py`), la agrupación fuzzy de comercios, que `audit_v1` se importe sin dataset ni efectos secundarios, y el mensaje de error de `build_train_table.py` cuando falta `SROIE_ROOT`.

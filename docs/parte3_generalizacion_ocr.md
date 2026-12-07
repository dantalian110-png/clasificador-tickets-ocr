# Parte 3 — Generalización de `box` a OCR

## Protocolo

- Se entrenó una sola vez con las 33,509 líneas elegibles de `outputs/sroie_train_lines_v1.csv`, que vienen del texto anotado en `box`.
- Modelo fijo: `TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5))` + `LinearSVC(C=1.0, max_iter=5000)`.
- Evaluación: 347 tickets oficiales de test; 258 empresas se comparten con train y 89 se consideran no vistas con la misma regla de similitud de nombres.
- Se hicieron dos pasadas OCR: imagen original y binarización adaptativa gaussiana `blockSize=101, C=15`, elegida antes en la rejilla de 2026+2027. Ambas usan Tesseract 5.4.0.20240606, `eng`, `--psm 3`.
- El texto de `image_to_data` se reconstruyó en líneas por `(page_num, block_num, par_num, line_num)`, uniendo palabras de izquierda a derecha y conservando cajas.
- `label_ticket` generó las etiquetas de evaluación separadamente para cada variante usando `entities` y geometría OCR; las líneas marcadas `ignored` se excluyeron.

## Resultado inicial con etiquetas regeneradas por OCR

| Variante | Líneas OCR | Ignoradas | Evaluadas | F1 macro | Accuracy |
|---|---:|---:|---:|---:|---:|
| Original | 9,878 | 79 | 9,799 | .7594 | .9309 |
| Adaptativa 101/15 | 10,500 | 82 | 10,418 | .7189 | .9184 |

| Clase | Original P / R / F1 (soporte) | Adaptativa P / R / F1 (soporte) |
|---|---:|---:|
| company | .7372 / .8683 / .7974 (281) | .7291 / .8724 / .7943 (290) |
| date | .8298 / .9613 / .8907 (284) | .7749 / .9577 / .8567 (284) |
| address | .6935 / .9702 / .8088 (604) | .5820 / .9628 / .7255 (538) |
| total | .8852 / .2109 / .3407 (256) | .7167 / .1629 / .2654 (264) |
| otro | .9674 / .9512 / .9592 (8,374) | .9672 / .9381 / .9524 (9,042) |

La F1 macro por empresa compartida fue .7775 en original y .7313 en adaptativa. Para las 89 empresas no vistas fue .6799 y .6650, respectivamente. El conjunto tiene 347 tickets; esas particiones se basan en similitud difusa de nombres y sirven como diagnóstico, no como una división aleatoria por línea.

## Interpretación y límites

En este test, el OCR original supera a la adaptativa en F1 macro por .0405. La adaptativa produce más líneas (10,500 vs 9,878) y cambia también la segmentación; por eso `label_ticket` asigna etiquetas y marcas `ignored` distintas, y los soportes de clase no son idénticos entre variantes. El resultado compara el pipeline completo de OCR, segmentación y etiquetado débil, no a un clasificador medido sobre una única referencia de líneas constante.

Estas no son etiquetas humanas independientes: `label_ticket` usa los mismos `entities` que motivaron la regla y las cajas OCR de cada variante. El F1 es una medida de consistencia con esas etiquetas débiles, no una evaluación certificada de extracción correcta. El recall de `total` sigue bajo porque el clasificador recibe el texto de cada línea sin el contexto de sus vecinas.

Además, los soportes cambian mucho entre raw y adaptativa, así que esos macro F1 no sirven para aislar el efecto del OCR. En esas etiquetas regeneradas, 252/256 líneas OCR `total` contienen `TOTAL` (98.4 %), pero solo 49/446 líneas `total` de `box` contienen esa palabra (11.0 %): la regla etiqueta de forma distinta cuando OCR fusiona el rótulo y el monto.

## Reevaluación alineada con etiquetas de `box`

Para cada ticket, se etiquetaron primero las líneas anotadas de `box` con `label_ticket`. Cada línea OCR hereda la etiqueta de la caja `box` con mayor intersección dividida entre el área de la caja OCR, siempre que cubra al menos 50 %; si no hay match se marca `otro`. Las líneas OCR que corresponden a cajas `box` ignoradas también se excluyen. Esto fija la fuente de las etiquetas entre variantes; los positivos de `box` que no encuentran OCR se cuentan aparte.

| Variante | Líneas OCR | Ignoradas | Evaluadas | F1 macro | Accuracy | Tickets sin palabras OCR |
|---|---:|---:|---:|---:|---:|---:|
| Original | 9,878 | 4 | 9,874 | .8329 | .9578 | 13/347 |
| Adaptativa 101/15 | 10,500 | 5 | 10,495 | .8275 | .9546 | 0/347 |

La diferencia pareada `adaptativa − original` en F1 macro fue −.0054; bootstrap pareado por ticket, 2,000 remuestreos y semilla 2026: IC 95 % [−.0243, +.0141]. El intervalo contiene cero. La estimación se hace sobre las líneas OCR que quedaron, con etiquetas transferidas desde `box`; por eso se reporta además la cobertura de los positivos fuente:

| Clase de caja `box` distinta de `otro` | Positivos `box` | Sin cobertura OCR raw | Sin cobertura OCR adaptativa |
|---|---:|---:|---:|
| company | 383 | 44 | 34 |
| date | 411 | 247 | 232 |
| address | 891 | 74 | 51 |
| total | 446 | 390 | 395 |

Como proporción de los positivos fuente, la cobertura OCR fue: `company` 88.5 % raw / 91.1 % adaptativa, `date` 39.9 % / 43.6 %, `address` 91.7 % / 94.3 % y `total` 12.6 % / 11.4 %. Las cajas sin cobertura no aparecen como falsos negativos en el F1 de líneas OCR, por lo que se reporta este recuento junto al F1.

Entre las líneas OCR alineadas, F1 por clase raw / adaptativa: `company` .8711 / .8567, `date` .5939 / .6189, `address` .9377 / .9135, `total` .7863 / .7748 y `otro` .9752 / .9735. El alto F1 de `total` se calcula sobre pocos positivos alineados (56 raw y 51 adaptativa); además, 87–89 % de las cajas `total` no tuvieron cobertura OCR, así que no debe interpretarse como recall alto de extracción completa.

La política “usar adaptativa solo cuando raw devuelve cero palabras” se activó en 13 tickets; la adaptativa obtuvo líneas en los 13. Con estas etiquetas alineadas, su F1 macro fue .8305 frente a .8329 raw. No mejoró la métrica en este test.

En los subconjuntos de comercios, con las etiquetas alineadas, F1 macro raw/adaptativa fue .8493/.8477 para 258 tickets compartidos y .6453/.6227 para 89 no compartidos.

Los conteos de cobertura por clase, alineación y predicciones por ticket están en `outputs/sroie_test_ocr_raw_box_aligned.csv`, `outputs/sroie_test_ocr_adaptive_101_15_box_aligned.csv` y `outputs/sroie_test_ocr_zero_fallback_box_aligned.csv`. El script reproducible está en `week3_align_ocr.py`; el primer experimento queda en `week3_ocr_generalization.py` y sus CSV `*_labeled.csv`.

# Parte 2 — Línea base de OCR (sin preprocesamiento)

## Configuración reproducible

- Imágenes: 30 de `train/img`, muestreadas de la lista ordenada con `random.Random(2026)`.
- Entrada: imagen original, sin OpenCV ni binarización externa.
- `cv2.__version__`: 5.0.0 (`opencv-python` 5.0.0.93).
- `pytesseract`: 0.3.13; motor Tesseract: 5.4.0.20240606.
- Idioma: `eng`; configuración: `--psm 3`.
- Código: `ocr_baseline.py` y `ocr_cer.py`.

## Confianza y fallos

Se descartan las filas `conf=-1`, texto vacío/blanco y valores no convertibles; las palabras con `conf=0` sí se conservan y se cuentan. En 29 de las 30 imágenes hubo palabras válidas: la media de las medias por imagen es 73.6548, sobre esas 29. El promedio agrupado por palabra es 71.5413 sobre 3,789 palabras. `X51008142034` es un fallo sin palabras válidas; no se le asigna confianza cero.

La imagen `X51008142034` mide 884×1854 (ancho×alto), gris mínimo 0, máximo 255, media 230.7471 y umbral de Otsu 133.0. Es vertical y se ve derecha; por tanto, la hipótesis de giro de 90° no se sostiene. `--psm 0` con `osd` falla con “Too few characters”, así que OSD no determina orientación. Esto concuerda con la imagen, cuyo texto es muy claro y tiene bordes negros irregulares.

Tesseract ya binariza internamente con Otsu según la [documentación oficial de Tesseract](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html); las versiones 5 incorporan también opciones de Adaptive Otsu y Sauvola. El umbral externo puede ayudar o empeorar según el papel y el contraste, por lo que se debe medir y no asumir mejora.

## Texto de referencia y CER

El texto de `box` se ordena por filas usando la regla `same_row` y luego por `x_min`. El texto de OCR se reconstruye desde `image_to_data` agrupando `block_num`, `par_num` y `line_num`, conservando las cajas y ordenando por geometría. Después se concatena el ticket completo, se pasa a mayúsculas y se colapsa el espacio en blanco; se conservan signos. Se compara el ticket completo porque las segmentaciones de líneas de Tesseract y `box` pueden partir o fusionar líneas de forma distinta.

La distancia Levenshtein se divide entre el número de caracteres de referencia. `TOTAL: 9.00` frente a `T0TAL 9.00` da dos operaciones (sustitución `O→0`, borrado de `:`), por lo que CER=2/11=.1818; se verificó con RapidFuzz 3.14.6. `X51008142034` tiene CER=1.0 porque la referencia no está vacía y el OCR devuelve vacío.

En la muestra, Spearman entre confianza media y CER fue ρ=-.8207 en 29 imágenes con confianza definida (p=.0000000499). Es un diagnóstico de esta muestra; no implica que la confianza sea exactitud. El OCR con menor confianza fue `X51007846302` (45.1344; CER=.8115), mientras que el fallo `X51008142034` tuvo CER=1.0 y se excluye de la correlación por no tener confianza.

El texto de referencia `box` tiene errores del anotador, como `D.T.Y.`, `DWNER` y `BND`, así que el CER absoluto se infla. Es útil para comparar variantes contra la misma referencia.

## Experimento inicial de preprocesamiento

Funciones reproducibles: `to_gray`, `binarize_otsu`, `binarize_adaptive(blockSize=31, C=10)`, `rotate` y el estimador experimental de deskew están en `ocr_preprocess.py`. El estimador de ángulo usa líneas de Hough y está validado solo para giros pequeños; no debe tomarse como robusto para cualquier escaneo.

Predicción registrada antes de medir: para `X51006913028` (CER=.0379), Otsu y adaptativa probablemente no mejorarían el CER; para `X51007846302` (.8115), alguna variante podía ayudar si dominaba el contraste desigual. En esos dos ejemplos, los CER fueron .0379 → .0362 (Otsu) → .0362 (adaptativa), y .8115 → .8054 → .7907, respectivamente. Estos dos casos puntuales no anticiparon el resultado general.

La pasada de comparación se repitió con la base de color RGB original. La pasada anterior había convertido también la base a gris; eso explica que su CER medio (.2215) difiriera del baseline publicado (.2202). Las muestras 2026 y 2027 usan IDs disjuntos, pero la 2027 ya se inspeccionó y no se considera un holdout limpio para cambios nuevos. La tercera muestra 2028 quedó reservada para evaluar una sola regla de respaldo.

| Muestra | Variante | Con palabras | CER medio | Confianza media en pares con palabras en ambas | CER mejora/empeora/igual | Recuperadas desde 0 palabras |
|---|---|---:|---:|---:|---:|---:|
| Muestra | Variante | Con palabras | CER medio | Confianza media en pares con palabras en ambas | Palabras por imagen, media | CER mejora/empeora/igual | Recuperadas desde 0 palabras |
|---|---|---:|---:|---:|---:|---:|---:|
| Ajuste 2026 (30) | Base RGB | 29/30 | .2202 | — | 126.3 | — | — |
| Ajuste 2026 (30) | Otsu | 29/30 | .2348 | 73.65 → 69.78 | 124.9 | 11/18/1 | 0 |
| Ajuste 2026 (30) | Adaptativa 31/10 | 30/30 | .2528 | 73.65 → 67.62 | 136.0 | 9/21/0 | 1 |
| Muestra vista 2027 (30) | Base RGB | 29/30 | .1848 | — | 122.2 | — | — |
| Muestra vista 2027 (30) | Otsu | 29/30 | .2134 | 75.82 → 70.63 | 122.5 | 7/20/3 | 0 |
| Muestra vista 2027 (30) | Adaptativa 31/10 | 30/30 | .1826 | 75.82 → 70.38 | 136.3 | 11/18/1 | 1 |
| Muestra nueva 2028 (30) | Base RGB | 30/30 | .2494 | — | 130.5 | — | — |
| Muestra nueva 2028 (30) | Otsu | 30/30 | .2744 | 76.05 → 70.60 | 129.7 | 7/21/2 | 0 |
| Muestra nueva 2028 (30) | Adaptativa 31/10 | 30/30 | .3280 | 76.05 → 67.36 | 136.4 | 7/23/0 | 0 |

La adaptativa recuperó `X51008142034`: pasa de cero palabras y CER=1.0 a 145 palabras, confianza media 54.55 y CER=.3086. Otsu no la recupera. En la muestra vista 2027, la media adaptativa baja solo .0022; la diferencia pareada tiene mediana +.0232 y error estándar .0378, con 11 mejoras, 18 empeoramientos y 1 empate. Las 3 mayores mejoras son `X51006392122` (−.7473), `X51006392273` (−.6164) y `X51006556815` (−.1290); los 3 mayores empeoramientos son `X51006913054` (+.2514), `X51005447853` (+.2459) y `X51006414718` (+.2315). La gran bajada de los dos fallos recuperados compensa empeoramientos en otros tickets. Otsu empeora en las tres muestras.

En ajuste, la diferencia adaptativa menos base es +.0325, mediana +.0263 y error estándar .0323; hubo 9 mejoras, 21 empeoramientos y ningún empate. Quitando `X51008142034`, el CER medio sube de .1933 a .2509, alrededor de .0576. Es el efecto que la media de los 30 suaviza al incluir el rescate de ese fallo.

La confianza emparejada se calculó solo en imágenes con palabras en ambas condiciones; las recuperadas no entran en esa media. Los CSV `outputs/ocr_preprocess_tuning_2026.csv`, `outputs/ocr_preprocess_previous_holdout_2027.csv` y `outputs/ocr_preprocess_third_sample_2028.csv` guardan por ticket y variante el CER, la confianza, el número de palabras y la cantidad de palabras con confianza cero.

`blockSize=31, C=10` fue una configuración provisional, no el resultado de una rejilla de esos parámetros; no afirmo que sea óptima. Sí se probó una rejilla de umbral de confianza para la regla de respaldo: con umbrales 45/50/55/60/65/70/75/80, el CER de ajuste fue .1972/.1965/.1965/.1961/.2141/.2276/.2227/.2288. Se eligió 60 solo para medir una regla candidata: usar adaptativa si la base devuelve cero palabras o confianza <60. Se activó en 3/30 tickets de ajuste y dio CER medio .1961 frente a .2202 base. En la muestra nueva 2028 se activó en 3/30 y empeoró los tres: CER medio de la política .2921 frente a .2494 base. Por tanto, no se adopta esa regla. Las muestras son pequeñas y la caída de ajuste no generalizó.

Para `X51008142034`, el umbral Otsu es 133; en las otras 29 imágenes de ajuste va de 62 a 213, con mediana 138. Otsu deja negro el 2.0624 % de sus píxeles frente a .8051 % en `X51006913028`; esas proporciones incluyen bordes y no son medidas puras de tinta. CLAHE seguido de Otsu recupera 110 palabras (confianza 67.18, CER .3231), mejor que Otsu solo (cero palabras, CER 1), mientras la adaptativa reconoce 145 (CER .3086). Esto apoya que el contraste local puede ayudar a esta imagen, sin demostrar la causa de su fallo.

### Prueba sintética de deskew

Se rotó `X51006913028` con fondo blanco. Su CER base fue .0379. La columna “estimado” es el ángulo total que calculó Hough (incluye la inclinación original); el estimador quedó a unos 1.6° del giro aplicado. La rotación de corrección es el negativo de ese estimado.

| Giro aplicado | Estimado | CER tras solo girar | CER tras deskew |
|---:|---:|---:|---:|
| −8° | −6.40° | .3241 | .0310 |
| −3° | −1.40° | .0328 | .0276 |
| +3° | +4.64° | .1017 | .0276 |
| +8° | +9.57° | .4000 | .0414 |

El estimador usa Canny y `HoughLinesP`, y toma la mediana de los ángulos de segmentos casi horizontales; no usa rectángulo mínimo ni perfil de proyección. Ahora devuelve `(angle, segment_count)`: `segment_count=0` indica que usó el respaldo de 0°. En el ticket fácil sin giro estima +1.52°; en `X51007846302`, +.15°. En el ticket fácil, los ángulos estimados para giros −8°, −3°, +3° y +8° son −6.40°, −1.40°, +4.64° y +9.57°; en `X51007846302` son −7.84°, −2.77°, +3.23° y +8.18°. Al restar el estimado nativo, las diferencias quedan ≤.12° en los ocho giros. La resolución angular del acumulador Hough es .1°, así que no se interpreta como precisión física mejor que esa.

La función `rotate` amplía el lienzo para no recortar y rellena las esquinas expuestas con blanco (`255`); usa interpolación lineal. Restar el estimado de la imagen sin girar deja errores incrementales ≤.12° en los ocho giros sintéticos: la inclinación original desplaza el estimado absoluto, pero el cambio aplicado se recupera con precisión en estas pruebas.

En un control de cinco imágenes, repetir Tesseract sobre los mismos bytes dio CER idéntico en las cinco. Girar solo .1° cambió el CER entre −.0306 y +.0534 en las cuatro con texto; la quinta siguió en 1.0. Es sensibilidad a la interpolación y a cambios mínimos de imagen, no variación aleatoria de Tesseract.

Repetí deskew en las 30 imágenes con entrada BGR consistente en base y variante; la comparación anterior había mezclado la conversión RGB de la base con BGR para deskew. Al comparar los mismos 30 recibos, RGB frente a BGR cambió el CER en 12; la entrada en gris también dio 12 diferencias respecto a RGB. Por eso las medias base .2202 (RGB), .2215 (gris) y .2220 (BGR) corresponden a rutas de entrada distintas. Las tablas pareadas de Otsu/adaptativa usan la base RGB (.2202); el deskew usa BGR para ambas condiciones (.2220). Las 16 imágenes cuyo ángulo mediano es 0.00 sí tienen segmentos Hough usados; ninguna cayó en el respaldo por falta de segmentos. Con la ruta consistente hay 17 empates: las 16 transformaciones identidad y `X51008142034`, que sigue con CER=1 aunque su ángulo estimado sea +1.34°. Siete imágenes tienen |ángulo| >1°. El CER medio pasa de .2220 a .2103; Δ medio −.0116, mediana 0, error estándar .0059, con 9 mejoras, 4 empeoramientos y 17 empates. La imagen sin palabras sigue sin palabras. No hay validación en una muestra nueva.

## Estadística pareada de binarización

ΔCER = CER de variante − CER base; negativo significa mejora. El error estándar es la desviación muestral de las diferencias dividida entre √n. “Sin fallos” excluye pares donde base o variante devolvieron cero palabras. La correlación es Pearson entre ΔCER y Δconfianza solo en imágenes con confianza definida en ambas condiciones.

| Muestra | Variante | Mejora/empeora/empate | ΔCER medio (incluye fallos) | Mediana | EE | ΔCER medio sin fallos | Correlación ΔCER/Δconf |
|---|---|---:|---:|---:|---:|---:|---:|
| 2026 | Otsu | 11/18/1 | +.0146 | +.0025 | .0083 | +.0151 (n=29) | −.63 |
| 2026 | Adaptativa | 9/21/0 | +.0325 | +.0263 | .0323 | +.0575 (n=29) | −.73 |
| 2027 | Otsu | 7/20/3 | +.0285 | +.0126 | .0080 | +.0295 (n=29) | −.64 |
| 2027 | Adaptativa | 11/18/1 | −.0022 | +.0232 | .0378 | +.0189 (n=29) | −.76 |
| 2028 | Otsu | 7/21/2 | +.0251 | +.0089 | .0096 | +.0251 (n=30) | −.87 |
| 2028 | Adaptativa | 7/23/0 | +.0786 | +.0241 | .0327 | +.0786 (n=30) | −.53 |

La correlación negativa significa que, dentro de estas parejas, cuando el CER sube la confianza tiende a bajar. No sustituye al análisis de texto ni muestra causalidad. El patrón también confirma que una media de confianza no basta: hay que inspeccionar las diferencias por ticket.

Una regla que activa adaptativa solo cuando la base devuelve cero palabras cambia 2/90 tickets: recupera `X51008142034` (CER 1→.3086) y `X51006392273` (1→.3836); deja intactos los otros 88. El CER medio de esos 90 pasa de .2181 a .2036. Su alcance queda limitado a los casos activados, pero la magnitud del CER no está acotada por 1 si el OCR inserta mucho texto. En la muestra nueva 2029 no hubo fallos base, así que la regla no se activaría allí y esa muestra no informa sobre su tasa de rescate.

En los 90 pares con texto para ambas variantes, Spearman entre ΔCER y Δconfianza fue −.683 para Otsu y −.649 para adaptativa. Al quitar las tres mayores mejoras, fue −.728 y −.651. En 120 imágenes y excluyendo pares sin confianza, las correlaciones fueron −.692 para Otsu y −.631 para adaptativa; al quitar las tres mayores mejoras, −.729 y −.629. Hubo 4 casos Otsu y 3 adaptativa donde subieron a la vez confianza y CER. La confianza es informativa, pero no decide sin error.

Sobre 120 imágenes, seleccionar por imagen la variante con mayor confianza produjo CER medio .1734 frente a .2017 base: 24 mejoras, 6 empeoramientos y 90 empates. Exigir también al menos 80 % de las palabras de base no cambió ninguna selección. El oráculo que elige retrospectivamente el CER mínimo dio .1639 (55 mejoras y 65 empates), una referencia que requiere etiquetas de verdad. Es un análisis exploratorio sobre imágenes ya inspeccionadas, no una evaluación limpia de una política nueva. Resultados por ticket en `outputs/ocr_confidence_selection_120.csv`.

Con las cuentas agregadas, la prueba exacta bilateral de signos (`scipy.stats.binomtest`, descartando empates) da p=.000266 para Otsu (25 mejoras, 59 empeoramientos) y p=.0000453 para adaptativa (37 mejoras, 82 empeoramientos). La cuenta adaptativa mezcla 31/10 en 2026–2028 con la ganadora 101/15 en 2029, así que no contrasta una configuración idéntica. Los signos sugieren que estas variantes empeoraron más imágenes de las que mejoraron; no prueban independencia entre tickets de los mismos comercios ni generalización de magnitud.

Para `ADAPTIVE_THRESH_MEAN_C`, el umbral del píxel es la media local del vecindario menos C; para `THRESH_BINARY`, el píxel se vuelve negro si su intensidad es menor o igual a ese umbral y blanco si es mayor. En el ejemplo 3×3, la media es 197.56: con C=10 el umbral es 187.56 y el centro 170 sale negro (0); con C=40 el umbral es 157.56 y el centro sale blanco (255). Al subir C baja el umbral y se quitan píxeles oscuros, lo que puede eliminar textura, pero un C excesivo también puede borrar tinta tenue y romper letras.

## Rejilla adaptativa y evaluación nueva

Se ajustaron las nueve combinaciones con 2026+2027; selección por menor CER medio por imagen en los 60 recibos. La configuración (101,15) ganó en ajuste/validación combinados, pero perdió en la muestra nueva 2029, que excluye las muestras 2026, 2027 y 2028.

| blockSize | C | CER 2026 | CER 2027 | CER pooled |
|---:|---:|---:|---:|---:|
| 31 | 5 | .4077 | .3023 | .3550 |
| 31 | 10 | .2528 | .1826 | .2177 |
| 31 | 15 | .2167 | .1713 | .1940 |
| 51 | 5 | .3802 | .2944 | .3373 |
| 51 | 10 | .2494 | .1710 | .2102 |
| 51 | 15 | .2047 | .1523 | .1785 |
| 101 | 5 | .3403 | .2623 | .3013 |
| 101 | 10 | .2476 | .1649 | .2062 |
| 101 | 15 | **.2096** | **.1380** | **.1738** |

En la nueva muestra 2029, (101,15) dio CER .1821 frente a .1523 base; mejoró 10 tickets y empeoró 20. La confianza media en las mismas 30 imágenes bajó de 77.29 a 73.78. La rejilla, elegida sobre solo 60 recibos y con parámetros seleccionados, no generalizó; no se adopta como preprocesamiento general. El CSV con todas las celdas por ticket está en `outputs/ocr_adaptive_grid_2026_2027.csv`; la prueba final por ticket, en `outputs/ocr_adaptive_winner_test_2029.csv`. Los pares de deskew y su conteo de segmentos están en `outputs/ocr_deskew_audit_consistent.csv`.

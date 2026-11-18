# Cómo funciona Project-Logos

> **Logos-Cortex:** este documento se escribió para Project-Logos V6. Las tablas, el puente, el modelo de palabras, la mezcla y la evaluación siguen igual; el enjambre caótico, el estado HDC de 8192 dimensiones, los nodos conceptuales, las fuerzas vitales y la GPU densa ya no existen. Los sustituye el Córtex Latente: ver [DISENO_CORTEX.md](DISENO_CORTEX.md).

Este documento explica cada pieza del sistema, por qué está así y qué se midió. Las cifras son de `logos evaluar --semilla 1 --muestras 30` salvo que se diga otra cosa.

---

## 1. Qué es, en una frase

Un **predictor de bytes** que, leyendo texto byte a byte, aprende *qué byte suele venir después de cada contexto* (los últimos 1, 2, 4, 7, 12, 24 y 48 bytes, y las palabras de la pregunta) y combina esas predicciones con una mezcla aprendida. Para generar texto, predice un byte, lo emite, lo añade al contexto y repite.

No usa redes neuronales profundas, ni atención, ni tokenizador, ni backpropagation. La familia técnica más cercana son los **compresores de mezcla de contextos** (PPM, PAQ) y los **modelos de n-gramas**, con añadidos propios: un estado hiperdimensional, un enjambre caótico y un puente palabra → respuesta.

---

## 2. El protocolo de bytes

Todos los datasets se convierten a dos formas:

- Conversación: `P: <pregunta> R: <respuesta>` seguido del byte `0x03` (fin de muestra).
- Texto libre (cuentos, código): `<texto>` seguido de `0x03`.

El modelo aprende también cuándo emitir `0x03`: así sabe terminar una respuesta. Mientras lee `P: …` recoge las palabras de la pregunta; desde ` R: ` hasta `0x03` está *dentro de una respuesta*, y solo ahí aprende y usa el puente (sección 6).

Al generar, la respuesta termina cuando el modelo emite `0x03` o cuando escribe ` R: ` o ` P: `: eso es empezar otro turno, y el marcador no forma parte de la respuesta. Antes de este corte, el 19 % de las respuestas seguían con un « R: » y otra respuesta inventada.

**Cómo se elige cada byte al generar.** Por defecto, *voraz*: el byte de mayor potencial, menos una penalización si ya siguió al mismo contexto de 12 bytes, más una pequeña interferencia de fase de las 10 cadenas (±0.35). Con `--temperatura T` mayor que 0 se elige al azar con probabilidad proporcional a exp(potencial / T); el número aleatorio sale de las fases de las cadenas, así que es determinista. Medido a 20 MB (ver sección 11): con la temperatura ajustada (≈1.5) las respuestas se llenan de bytes raros y UTF-8 roto; con la mitad, apenas cambia respecto a voraz. Por eso el valor por defecto sigue siendo voraz.

Las muestras repetidas exactas se eliminan al cargar los JSON. En oasst1 cada rama de una conversación repite los turnos anteriores: el 34 % de las muestras reservadas para evaluar estaban también en el entrenamiento y la evaluación salía inflada. Tras deduplicar quedan 50 704 muestras de las 65 203.

---

## 3. El ciclo de espejo (un paso por byte)

Cada byte del flujo pasa por [`step_mirror_cycle`](../src/trainer.rs):

1. **Predecir (escribir).** Se calculan 13 puntuaciones por cada uno de los 256 bytes posibles (sección 5) y se mezclan en 256 *potenciales*. El enjambre caótico elige el byte emitido a partir de esos potenciales.
2. **Re-lectura hipotética.** Se calcula qué estado interno produciría el byte emitido, para compararlo luego con el real.
3. **Leer.** La mezcla aprende con el byte real (sección 7); después el byte real entra en el estado hiperdimensional y en los historiales.
4. **Fuerzas vitales.** Se calculan tres números entre 0 y 1:
   - **Fricción** $\mathcal{L}_{\text{fric}}$: cuánto se equivocó (byte distinto, estado interno distinto del real, sintaxis incoherente).
   - **Curiosidad** $R_{\text{cur}}$: cuánto sorprendió el byte real y cuánto ayudó a comprimir.
   - **Sincronía** $R_{\text{sync}}$: cuánto se pusieron de acuerdo las 10 cadenas (orden de Kuramoto).
5. **Plasticidad local.** Las tablas suman al byte real una cantidad `0.45 + 0.85·curiosidad + 1.15·sincronía` (entre 0.1 y 2.5). Si el byte emitido fue otro, se le resta una parte proporcional a la fricción. Es aprendizaje local, sin gradientes que se propaguen.

---

## 4. El enjambre caótico y la No-Drop Law

[`chaos_engine.rs`](../src/chaos_engine.rs) ejecuta **10 trayectorias deterministas** que acoplan los mapas de Lorenz, logístico y tienda (*tent*), alimentadas por la entropía del propio flujo; no se usa la crate `rand`. Cada cadena propone un byte a partir de los potenciales más su propia perturbación caótica, y el colapso por interferencia de fase elige uno.

**No-Drop Law:** los estados de las 9 cadenas que no ganan no se tiran: se atenúan y se suman al `global_inertial_field` ($D = 8192$), que a su vez alimenta el estado del que lee la componente `hdc`. Lo mismo ocurre con los bytes candidatos descartados y, al terminar un entrenamiento en paralelo, con los estados de todos los lectores.

Medido con honestidad: en la evaluación, el byte que elige el enjambre coincide casi siempre con el de mayor potencial (las columnas *argmax* y *enjambre* de `evaluar` difieren en ±0.2 %). El poder predictivo está sobre todo en las tablas de contexto.

---

## 5. Las 13 componentes de la predicción

[`component_scores`](../src/hdc_memory.rs) da, para cada byte candidato, estas puntuaciones (casi todas son log-probabilidades):

| # | Nombre | De dónde sale |
| :-- | :-- | :-- |
| 0 | `hdc` | Lectura del estado hiperdimensional (8192 dimensiones) con la proyección aprendida `write_projection`. |
| 1–7 | `1B` … `48B` | Tablas de contexto de 1, 2, 4, 7, 12, 24 y 48 bytes (sección 6). |
| 8 | `puente` | Lo que predicen las palabras de la pregunta para la respuesta (sección 6). |
| 9 | `sintaxis` | Equilibrio de llaves, paréntesis y corchetes (penaliza cerrar lo que no está abierto). |
| 10 | `habituación` | Frecuencia global de cada byte (se resta: evita repetir siempre los bytes comunes). |
| 11 | `pal2` | Modelo de palabras: las dos últimas palabras completas y la palabra a medias (sección 6). |
| 12 | `palP` | Modelo de palabras ligado a la pregunta: la palabra más rara de la pregunta, la última palabra y la palabra a medias. Solo dentro de una respuesta. |

---

## 6. Las tablas de contexto (formato V6)

Cada tabla responde a la pregunta *"después de este contexto, ¿qué bytes vinieron y cuántas veces?"*. Están en [`context_tables.rs`](../src/context_tables.rs).

### Por qué se rehicieron

Las tablas anteriores (V5) eran densas: cada fila guardaba 256 números (1 KB), así que los 415 MB del cerebro daban solo ~400 000 filas para todos los contextos. Medido en 8.3 MB de datos ya había 4.2 millones de contextos distintos de 12 bytes, 7 de 24 y 7.7 de 48: cada fila mezclaba decenas de contextos sin relación. A partir de ~20 MB el chat y el código dejaban de mejorar.

### Cómo son ahora

| Contexto | Estructura | Bytes siguientes por contexto | Capacidad (8.2 GiB en total) |
| :-- | :-- | :-- | --: |
| 1 byte | densa y exacta, 256 filas | los 256 | 256 |
| 2 bytes | densa y exacta, 65 536 filas | los 256 | 65 536 |
| 4 bytes | dispersa, cubetas de 64 B, 2 por conjunto, 128 MiB | 20 | 2.0 M |
| 7 bytes | dispersa, cubetas de 32 B, 2 por línea de caché, 512 MiB | 9 | 16.3 M |
| 12 bytes | dispersa, cubetas de 16 B, 4 por línea de caché, 1.5 GiB | 4 | 94.8 M |
| 24 bytes | igual, 1.5 GiB | 4 | 94.8 M |
| 48 bytes | igual, 1.5 GiB | 4 | 94.8 M |
| puente (palabra + 3 bytes) | igual, 1 GiB | 4 | 63.2 M |
| `pal2` (2 palabras + palabra a medias) | como 7 bytes, 1 GiB | 9 | 32.5 M |
| `palP` (palabra rara de la pregunta + última palabra + palabra a medias) | como 7 bytes, 1 GiB | 9 | 32.5 M |

El reparto sale de lo medido a 235 MB con el reparto anterior de 4 GiB: 24 y 48 bytes estaban al 100 %, el puente al 98 % y 12 bytes al 79 %, mientras 4 bytes usaba el 19 % y 7 bytes el 27 %. La memoria pasó de los órdenes cortos a los largos y a las tablas de palabras.

Por qué esos números de bytes siguientes: en los datos reales, los 19 bytes más frecuentes cubren el 99.3 % de lo que sigue a un contexto de 4 bytes; 9 cubren el 98.4 % tras 7 bytes, y 4 cubren el 98.6–100 % tras 12, 24 o 48.

Cada cubeta dispersa guarda:

- una **huella** de 16 bits del contexto, para distinguir un acierto real de una colisión (falsos positivos: ~1 de cada 16 000 búsquedas);
- hasta N pares **(byte, conteo)** en enteros de 16 bits, en unidades de 1/16;
- una **masa de escape**: lo que sumaban los bytes que se expulsaron de la cubeta. Se reparte entre los bytes no listados, así la probabilidad sigue sumando 1.

Si un contexto no está en la tabla, esa componente da la distribución uniforme: no aporta información, en vez de aportar ruido de otro contexto.

### El modelo de palabras

Las tablas de bytes exigen que el contexto coincida byte a byte: «el gato ne» y «El,  GATO ne» son contextos distintos. Las dos tablas de palabras parten el texto en palabras (letras, dígitos y bytes UTF-8, con las mayúsculas ASCII pasadas a minúsculas) e ignoran lo que hay entre ellas. Su clave es:

- `pal2`: las dos palabras anteriores + la palabra que se está escribiendo (o, si no hay ninguna a medias, el separador que acaba de salir);
- `palP`: la palabra de la pregunta con mayor IDF + la palabra anterior + la palabra a medias.

Medido a 20 MB, casi no cambian el BPB (1.546 / 1.780 frente a 1.543 / 1.784: el puente y las tablas de bytes ya predicen esos bytes cuando el texto es el de entrenamiento). Lo que mejoran es la **generación**: el F1 de palabras en común con la respuesta real pasa de 0.017 a 0.042 y las respuestas que terminan solas, del 40 % al 44 %. Cuando el modelo genera texto propio, los contextos de bytes dejan de coincidir antes que los de palabras. Apagando cada una al generar (`--apagar`): sin `pal2` el F1 baja a 0.023, sin `palP` a 0.037; aporta sobre todo `pal2`, y las dos juntas son lo mejor.

### Probado y descartado: vectores de palabra (Random Indexing)

Se probó dar a cada palabra un vector de 8192 dimensiones aprendido por coocurrencia (Kanerva: cada palabra suma el vector índice ternario disperso de sus vecinas a ±2 palabras de contenido), y usarlo de dos formas: un **tema** de la pregunta (suma de los vectores de sus palabras, convertida en uno de 64–1024 temas con SimHash) que entraba en una tabla junto a la última palabra, y un **puente semántico** por grupo de palabras parecidas.

Los vectores sí aprenden parecidos razonables (a 20 MB: «number» → list, integer, given, value; «return» → len, str, usize, print). Pero no mejoraron al modelo de palabras: 1.546 / 1.780 BPB y F1 0.046 (36 % terminan solas) en la primera versión; 1.547 / 1.785 y F1 0.038 en la segunda, con filas sin colisiones y 64 temas. El puente exacto ya encuentra el contexto en el 96–99 % de los bytes de respuesta, y un tema de pregunta no dice qué byte viene. El código está en la rama `experimento-kanerva`.

### Probado y descartado: esqueleto episódico (plan de palabras clave)

Se probó planificar cada respuesta antes de escribirla, sin guardar texto:
- al final de cada respuesta de entrenamiento, sus 6 palabras más raras, en orden, se convertían en transiciones `(palabra o par de palabras de la pregunta, clave anterior) → clave siguiente`;
- al leer ` R: ` se seguían las transiciones más votadas para formar un plan;
- una componente `objetivo` empujaba los bytes de las palabras del plan aún no escritas, y otra, `fin`, empujaba `0x03` al agotarlo;
- además, un puente por pares de palabras de la pregunta (`puente2`) y una mezcla con 4 estados del plan.

Medido a 20 MB con 300 preguntas:
- **El plan acierta poco:** precisión 0.18 y recall 0.17 frente a las palabras clave de la respuesta real; 0.18 / 0.18 eligiendo por voto × rareza. Con ~12 000 conversaciones, las transiciones más votadas son las palabras que siguen a casi cualquier pregunta.
- **`objetivo` y `fin` empeoran:** solo se escribe el 3–5 % del plan, ninguna respuesta lo agota, y el cierre baja del 39 % al 30 % con +0.009 BPB en respuestas. `puente2` aporta +0.006 BPB en respuestas.
- **Un efecto indirecto:** los cerebros *entrenados* con el plan y que generan sin `objetivo` ni `fin` dan F1 0.051–0.054 con dos semillas, frente a 0.036–0.041 de la referencia. Pero el cierre (39–42 % frente a 36–44 %) y el idioma (73–75 % frente a 73–77 %) no mejoran, y el BPB empeora (+0.010 en respuestas). La mezcla por estados sola no lo explica (F1 0.033). No compensa 1.5 GiB de tablas más un mecanismo que no se entiende.

**Ruido entre semillas:** la misma configuración con otra semilla cambia el cierre en ±4 puntos y el F1 en ±0.005; el BPB solo en ±0.002. Las diferencias en generación más pequeñas que eso no son concluyentes. El código está en la rama `experimento-plan`.

### Qué contexto se queda cuando no hay sitio (admisión TinyLFU)

El 76–96 % de los contextos de 12 bytes o más aparecen **una sola vez**. Si cada contexto nuevo echara a otro, los repetidos (los útiles) se perderían constantemente. Por eso cada tabla lleva un contador aproximado de 4 bits por contexto (dos hashes, se queda el mínimo, y se divide a la mitad cada cierto tiempo para olvidar lo viejo). Un contexto nuevo **solo entra** si se ha visto más veces de las que suma el contexto más débil de su conjunto. Así, los vistos una sola vez nunca desplazan a los que se repiten (Einziger et al., *TinyLFU*, 2017).

### Límite de conteo

Una fila densa se divide a la mitad al pasar de 65 536; una cubeta dispersa, al pasar de ~4 096. Medido a 20 MB con las tablas densas: límite 1024 → 2.245 BPB, 8192 → 2.182 y 65 536 → 2.162. Un límite alto olvida menos.

### El puente por palabra

Mientras lee una respuesta, cada **palabra con contenido** de la pregunta aprende qué byte sigue a los últimos 3 bytes de la respuesta. La clave es exacta (palabra, 3 bytes). Al responder, las palabras cuya clave existe votan, ponderadas por su **rareza aprendida** (IDF): las frecuentes pesan poco y las raras mucho. Las que no tienen la clave no votan, y si no la tiene ninguna, el puente es uniforme.

Así, `"hola, ¿qué hace un gato?"` aprovecha lo aprendido para `gato` aunque esa frase exacta nunca se haya visto. Solo se filtran a mano las palabras gramaticales (artículos, preposiciones, pronombres) y las fórmulas de cortesía, en español e inglés.

Antes del V6 el puente era un Count-Min de 131 072 filas densas: con 235 MB, cada fila mezclaba miles de claves y el puente **restaba** (−0.06 BPB). Con claves exactas **suma**: +0.09 BPB en respuestas a 20 MB.

---

## 7. La mezcla aprendida

Los 11 componentes se combinan con una suma ponderada: potencial(b) = Σ peso_i · puntuación_i(b). Los pesos se aprenden en línea con **regresión logística de una sola capa** sobre el byte real: cada peso se mueve hacia las componentes que puntuaron el byte real mejor que su media. No hay gradientes hacia ninguna otra parte.

Modos (`--mezcla`, se elige al crear el cerebro):

| Modo | Vectores de pesos | Medido a 20 MB (total / respuestas) |
| :-- | :-- | :-- |
| **`confianza`** (por defecto) | 60: los 12 de `orden` × cuánto fiarse del contexto más largo encontrado (visto menos de 2 veces; de 2 a 7 veces con varios o un solo byte siguiente; 8 o más con varios o uno) | **1.543 / 1.784** |
| `tramo` (probado y descartado) | 120: `confianza` × si es el primer byte de la respuesta, los bytes 1–7 o los siguientes | 1.551 / 1.789; en generación, idioma correcto 68 % frente a 80 % |
| `orden` | 12: según el contexto más largo encontrado en las tablas (ninguno, 4, 7, 12, 24, 48 bytes) × dentro o fuera de una respuesta | 1.584 / 1.832 (1.568 / 1.808 con 2 vueltas a los datasets pequeños) |
| `unica` | 1 para todo | 1.679 / 1.925 |
| `concepto` | 1 por nodo conceptual (64) | (con tablas V5 a 2 MB rendía peor que `unica`) |
| `fija` | los pesos originales escritos a mano, sin aprender | (V5 a 2 MB: 2.791 frente a 2.328 de `unica`) |

`orden` gana a `unica` porque la mezcla puede, por ejemplo, fiarse casi del todo de la tabla de 48 bytes cuando ese contexto existe y bajar el peso del puente o de los contextos cortos.

`confianza` añade lo que hacen los compresores PAQ: un contexto de 48 bytes visto una vez y uno visto 20 veces siempre con el mismo byte siguiente no merecen el mismo peso. Mejora en los 7 datasets (de −0.03 a −0.05 BPB; medido con la misma semilla y los mismos datos que `orden`). Sigue siendo una sola capa: solo cambia qué vector de pesos se usa.

---

## 8. Estado hiperdimensional y nodos conceptuales

- `active_context` es un vector de 8192 dimensiones que resume lo leído (superposición de las bases de cada byte, con decaimiento). `ngram_trace` hace lo mismo a escala de n-grama.
- 64 **nodos conceptuales** compiten por representar el contexto **centrado** (se resta la media móvil `context_mean`). Una penalización por frecuencia de victoria (*conciencia*, DeSieno 1988) evita que gane siempre el mismo: sin ella, el nodo 0 ganaba el 100 % de las veces.
- La componente `hdc` lee este estado con una proyección plástica (`write_projection`, 256 × 1024).

Aporte medido: quitar `hdc` empeora de +0.02 a +0.06 BPB según el tamaño. Es un aporte real pero pequeño frente a las tablas.

---

## 9. Entrenamiento en paralelo

`entrenar` usa por defecto **un lector por núcleo físico**. Cada ronda funciona así:

1. A cada lector le tocan exactamente 2 KB (`--ronda-bytes`, por defecto 2048). Si su muestra no cabe, la sigue en la ronda siguiente.
2. Todos leen a la vez. Las tablas de contexto (8 GiB) se **comparten en solo lectura**: cada lector apunta sus cambios en una lista (contexto, byte, cantidad).
3. Al terminar la ronda, las listas se aplican **en orden fijo** (lector 0, 1, 2…), un hilo por tabla. El resultado no depende de qué hilo fue más rápido: con `--semilla` es reproducible.
4. El resto de lo aprendido se junta así: la proyección y las frecuencias de palabras suman sus cambios; las medias promedian. La mezcla y los nodos suman sus cambios escalados por **1 / mín(N, máx(8, ronda / 16 KB))**: con 8 lectores o menos es la media de siempre. Con más lectores, promediar haría que la mezcla aprendiera N veces más despacio por byte leído, y sumar sin escala la hacía divergir (8.65 BPB).

**Muchos lectores** (medido a 20 MB con rondas de 1 KB, 300 preguntas; con 8 lectores: 1.573 / 1.775 BPB y 36 % de respuestas que terminan solas):

| Lectores | Promediando | Escala 1/8 | Escala con tope (actual) |
| --: | :-- | :-- | :-- |
| 64 | 1.592 / 1.795, cierre 11 % | **1.575 / 1.776, cierre 33 %** | igual (escala 1/8) |
| 256 | 1.674 / 1.873, cierre 10 % | 1.812 / 2.162, cierre 37 % (se pasa) | **1.587 / 1.791, cierre 27 %** (escala 1/24) |

Promediando, la mezcla casi no aprendía y el modelo dejaba de saber cuándo terminar una respuesta. Con 256 lectores y rondas de ~1 KB queda una diferencia de +0.014 BPB: las tablas van una ronda (~384 KB) por detrás y la mezcla aprende 3 veces más despacio que con 8.

**Rondas cortas (`--ronda-bytes N`):** cada lector lee exactamente N bytes por ronda y sigue su muestra en la ronda siguiente. Es lo más parecido a cómo trabajaría la GPU, con todos los flujos sincronizados. Con 256 lectores y rondas de 64 bytes (cada fusión cubre ~16 KB) se iguala a 8 lectores en BPB y se genera mejor: **1.569 / 1.773 BPB, 50 % de respuestas que terminan solas, idioma 83 %, F1 0.058** con la semilla 1, y 1.569 / 1.772, 60 %, 83 %, F1 0.039 con la semilla 2 (8 lectores con rondas de 16 KB: 1.573 / 1.775, 36 %, 73 %, 0.036). En la CPU es más lento (9 200 B/s, la fusión se lleva el 23 % del tiempo), porque cada fusión copia la proyección y los nodos de los 256 lectores; en la GPU ese coste no existe.

**Entrenamiento híbrido con la GPU (`entrenar --gpu`).** 256 flujos avanzan sincronizados, un byte por paso. La GPU hace la parte densa: lectura de la proyección, las 10 cadenas, el colapso, la absorción No-Drop, los 64 nodos y la plasticidad de la proyección; el código está en `src/gpu_kernels.cu` y está verificado frente a la CPU. La CPU hace, con todos sus hilos, las tablas, los puentes, el modelo de palabras, la mezcla y el estado de texto de cada flujo. Cada 64 pasos se aplican los cambios de las tablas y se funde la mezcla. A 20 MB: **1.569 / 1.772 BPB, 50 % de respuestas que terminan solas, idioma 83 %, a ~102 000 B/s** (los 20 MB en 3.3 min), lo mismo que la emulación en CPU (`--hilos 256 --ronda-bytes 64`, ~9 000 B/s). Con **512 flujos** (el valor por defecto): 1.569 / 1.772, cierre 56 %, idioma 83 %, **123 000 B/s** (20 MB en 2.7 min).

**Solapar CPU y GPU** (`--solapar`: dos mitades, la GPU calcula una mientras la CPU prepara la otra) resultó más lento: 80 000 frente a 106 000 B/s con 256 flujos, y 106 000 frente a 123 000 con 512. La CPU solo ocupa ~13 % del paso, y partirlo en dos llamadas duplica el trabajo fijo de la GPU en cada una (~0.37 ms: actualizar los 64 nodos y leer la matriz de la proyección). Las tablas (8.2 GiB) se quedan en la RAM porque no caben en los 8 GB de la GPU.

**Con 8 lectores** (20 MB, semillas 1 y 2): rondas de 2 KB dan 1.570 / 1.772–1.773 BPB, cierre 36–37 %, idioma 80–81 %, F1 0.041–0.045 y ~41 000 B/s; rondas de 1 KB, 1.569–1.570 / 1.773, cierre 41 %, idioma 81–82 %, F1 0.031–0.034; las rondas antiguas de 16 KB de muestras enteras, 1.571–1.573 / 1.774–1.775, cierre 36–44 %, idioma 73–77 %, F1 0.036–0.041 y ~43 000 B/s. **Rondas de 2 KB son el valor por defecto:** mejoran el idioma y algo el F1 casi sin coste. El salto de cierre y F1 de 256 lectores no se reproduce con 8: viene sobre todo de mezclar muchas muestras distintas a la vez.

Historia: antes cada lector tenía su propia copia del cerebro y se sumaban las diferencias. Cuando una fila se dividía a la mitad en varios lectores a la vez, la suma la dejaba en cero y se borraban justo los contextos más frecuentes. Corregirlo bajó el BPB a 20 MB de 2.437 a 2.246. Con 4 GB, nueve copias habrían sido 36 GB de RAM; con listas de cambios basta con ~4.5 GB.

Coste: un lector no ve sus propios cambios de tablas hasta el final de su ronda de 16 KB.

**Velocidad.** Un lector tarda ~121 µs/byte (unos 8 000 B/s); 8 lectores, 25 000–35 000 B/s según la carga de la máquina. Juntar lo aprendido ocupa ~1 % del tiempo. Lo más caro por byte: el enjambre de 10 cadenas con la proyección (~67 µs) y la lectura con los 64 nodos (~42 µs).

---

## 10. Cómo se reparten los datos

- `datasets.json` define cada dataset con su `peso` (muestras por turno de mezcla) y `max_vueltas` (cuántas veces como máximo se recorre; por defecto **1**).
- **Por qué una sola vuelta:** la segunda no enseña ningún contexto nuevo, solo duplica los conteos. El modelo se vuelve más seguro sin saber más y falla con más confianza en texto nuevo. Medido con alpaca-es sola: 1.368 BPB tras una vuelta y 1.508 tras dos, con los mismos contextos encontrados (69 % de los de 12 bytes) y la temperatura de 1.60 a 2.04.
- Con `--bytes` o `--minutos`, cada dataset con límite **reparte sus bytes a lo largo de toda la sesión** en vez de gastarlos al principio. Así la mezcla es la misma del primer byte al último. Sin esto, los datasets pequeños desaparecían a mitad y el cerebro los olvidaba (rust-explicado pasó de 2.8 a 5.2 BPB).
- 1 de cada 50 muestras de cada dataset (`HOLDOUT_EVERY`) se reserva para `evaluar` y nunca se entrena.

---

## 11. Cómo se evalúa

`evaluar` lee las muestras reservadas sin aprender y mide:

- **BPB (bits por byte):** cuántos bits haría falta para codificar cada byte real con la probabilidad que le dio el modelo. 8 = no sabe nada; menos es mejor. Las probabilidades salen de un softmax de los potenciales con una **temperatura** ajustada en otra mitad de las muestras reservadas. Una temperatura muy alta indica un modelo muy confiado y muy equivocado: el V4 llegó a 30.
- **deflate -9** de cada muestra por separado, como referencia que no sabe nada del entrenamiento.
- **Ablación:** se apaga cada componente y se vuelve a medir. Un Δ positivo significa que la componente aportaba.
- **Ocupación** de cada tabla dispersa y **contextos encontrados:** qué porcentaje de los bytes de cada dataset tenía su contexto en cada tabla.
- **Generación:** responde cada pregunta reservada (hasta 400 bytes) de forma voraz y con muestreo a la mitad de la temperatura ajustada, y compara con la respuesta real:
  - cómo terminó: byte de fin, otro turno o límite;
  - si está en el mismo idioma (contando palabras gramaticales en español y en inglés; esa lista solo la usa la medición);
  - F1 de las palabras de contenido en común;
  - trigramas de palabras repetidos;
  - longitud.

  También imprime una respuesta de ejemplo por dataset. Sirve para comparar versiones, no como nota absoluta.

  Referencia con el cerebro `confianza` de 20 MB, en voraz: el 40 % termina solo (21 % con `0x03`, 19 % al empezar otro turno), el 80 % en el idioma correcto, **F1 0.017** y 0.3 % de repetición. Un F1 tan bajo significa que las respuestas casi no comparten palabras con la real: el modelo escribe frases plausibles pero de otro tema. Es lo que deben subir el modelo de palabras y los vectores de tema.

---

## 12. Resultados medidos (semilla 1, 30 muestras por dataset)

| Cerebro | BPB total | BPB respuestas | Nota |
| :-- | --: | --: | :-- |
| V4, 235 MB (tablas con tope) | 3.523 | 3.775 | tablas saturadas, temperatura 30 |
| V5, 235 MB (conteos, fusión rota) | 2.725 | 3.395 | |
| V5, 235 MB (fusión corregida) | 2.222 | 2.644 | peor que V5 a 20 MB: tablas llenas |
| V5, 20 MB | 2.162 | 2.489 | oasst1 con duplicados (inflado) |
| **V6, 2 MB** (`referencia_2mb.bin`) | **1.906** | **2.159** | sin duplicados |
| **V6, 20 MB** | **1.568** | **1.808** | sin duplicados |
| V6, 235 MB, 2 vueltas | 1.550 | 1.896 | cuentos 1.19, pero chat peor que a 20 MB por la segunda vuelta |
| V6, 235 MB, 1 vuelta, `orden`, 4 GiB | 1.498 | 1.785 | código Rust peor que a 20 MB (ver abajo) |
| **V6, 235 MB, `confianza` + palabras + 8.2 GiB** | **1.432** | **1.697** | mejora en los 7 datasets; 91 min en la CPU |
| **V6, 235 MB, lo mismo entrenado en la GPU (512 flujos)** | **1.430** | **1.698** | igual calidad en 33.8 min (116 000 B/s) |

Detalle de V6 a 20 MB por dataset: alpaca-es 1.415 · alpaca-gpt4-es 1.517 · oasst1 1.661 · rust-explicado 2.212 · humaneval-rust 2.206 · tinystories-valid 1.375 · tinystories-train 1.302 (deflate: 3.8–4.8).

Detalle de V6 a 235 MB con 1 vuelta: alpaca-es 1.317 · alpaca-gpt4-es 1.341 · oasst1 1.656 · rust-explicado 2.612 · humaneval-rust 2.328 · tinystories-valid 1.201 · tinystories-train 1.150. Ablación: el puente aporta +0.125 en respuestas y los horizontes de 12–48 B +0.32; el estado HDC +0.02. Las tablas de 24 B y 48 B quedan al 100 % y el puente al 98 %. El código Rust empeora respecto a 20 MB: son 0.4 MB entre 235, y en tablas llenas sus contextos compiten con los de TinyStories, que se ven muchas más veces.

Detalle del cerebro actual (235 MB, mezcla `confianza`, modelo de palabras, tablas de 8.2 GiB; 90.9 min de entrenamiento): alpaca-es 1.238 · alpaca-gpt4-es 1.259 · oasst1 1.555 · rust-explicado 2.453 · humaneval-rust 2.297 · tinystories-valid 1.163 · tinystories-train 1.118. Ocupación: 24 B 97 %, 48 B 99.5 %, `pal2` 92 %, `palP` 90 %, puente 78 %, 12 B 54 %. Generación (voraz, 150 preguntas): idioma correcto 85 % (el cerebro anterior, 73 %), F1 0.038 (antes 0.018), terminan solas 38 % (antes 45 %), repetición 0.6 %.

---

## 13. El checkpoint

`checkpoints\logos_brain.bin`, formato `LOGOS_V6`, ~8.7 GB. Guarda:

- los contadores (bytes entrenados, estados absorbidos);
- el estado hiperdimensional y los 64 nodos;
- la proyección y los historiales;
- las 10 tablas de contexto, volcadas tal cual están en memoria, con sus contadores de admisión (las dos de palabras, en un bloque opcional al final: los cerebros guardados antes cargan sin ellas);
- las frecuencias de palabras;
- el modo y los pesos de la mezcla.

Se escribe en un `.tmp` y se renombra, para no corromper el cerebro si se corta a mitad. Los formatos V2–V5 se rechazan con un mensaje: las tablas cambiaron de forma y no se pueden convertir.

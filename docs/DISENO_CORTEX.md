# Diseño de Logos-Cortex

Estado: **implementado y medido** (17 de noviembre de 2026). Las secciones 1–8 son el diseño previo a los kernels; la 9 tiene lo que se midió después. Las cifras salen de `D = 512`, 512 flujos y ventanas de 64 pasos. Los MB son decimales (10⁶ bytes).

## 1. Qué se queda, qué se va y qué se añade

| | V6 (Project-Logos) | Logos-Cortex |
|---|---|---|
| Tablas dispersas TinyLFU (1, 2, 4, 7, 12, 24, 48 B, `pal2`, `palP`, `puente`), 8.2 GiB | CPU, conteo exacto | **igual** |
| Léxico (`word_df`, IDF, `prompt_top_word`) | CPU | **igual** |
| Bucle de 512 flujos con fusión cada 64 bytes (`TableLog`, `apply_logs`) | CPU + GPU | **igual** (las tablas siguen fusionándose cada 64 pasos) |
| Enjambre de 10 cadenas caóticas, Dinámica Vital | GPU | **se elimina** |
| Estado HDC de 8192 dimensiones, proyección, campo inercial (No-Drop) | GPU | **se elimina** |
| 64 nodos conceptuales hebbianos | GPU | **se elimina** |
| Mezcla `confianza` (60 vectores de regresión logística) | CPU | **la sustituye** la cabeza de compuertas del Córtex |
| Córtex Latente recurrente con BPTT truncado | — | **nuevo, en la GPU** |

**Consecuencia clave:** sin enjambre ni fuerzas vitales, lo que leen las tablas en una ventana no depende de nada que calcule la GPU. La CPU puede preparar las 64 entradas de la ventana siguiente mientras la GPU entrena la actual. Ya no hay que sincronizar en cada paso, como hace hoy `hybrid.rs` cuatro veces por byte.

## 2. Modelo

Notación: `B` = 512 flujos, `T` = 64 pasos, `N = B·T` = 32 768 posiciones por ventana, `D` = 512, `K` = 10 tablas, `V` = 256 bytes.

### Entrada por paso

- `e_t = Emb[b_t]`: embedding del byte, 128 valores.
- `f_t`: resumen compacto de las tablas, `F` = 64 valores.
  - Por cada tabla `k` (10 × 5 = 50): `log P_k` del byte más probable, entropía de `P_k`, `log2(1 + n_k)` (masa del contexto), si el contexto se encontró y la fracción de escape.
  - Además: código de confianza de 5 niveles del contexto más largo (`Slot::confidence`, como one-hot), si estamos dentro de una respuesta, `log2` de los bytes desde el inicio del segmento, profundidad de delimitadores (`sintaxis`) y `habituación`.
  - El resto, hasta 64, son ceros.
- `x_t = [e_t ; f_t]`: 192 valores.

### Vector de la pregunta `q`

- Media de la salida de la última capa `y^L_t` sobre los bytes del segmento `P: …` (de `P: ` a ` R: `).
- Durante la respuesta se suma al primer nivel: `u_t = W_in x_t + b_in + W_q q`.
- Se pone a cero al leer `0x03`. Pasa de una ventana a la siguiente sin gradiente, como el estado recurrente.

### Capas (`L` = 3, GRU con residual y LayerNorm previa)

```
a^l_t = LN_l(y^{l-1}_t)                         (y^0_t = u_t)
[z r n]_x = W_x^l a^l_t + b_x^l                 (1536 = 3·512)
[z r n]_h = W_h^l s^l_{t-1} + b_h^l
z = σ(z_x + z_h),  r = σ(r_x + r_h),  n = tanh(n_x + r ⊙ n_h)
s^l_t = (1 − z) ⊙ n + z ⊙ s^l_{t-1}
y^l_t = y^{l-1}_t + s^l_t
```

Variante **MinGRU**: `z` y `ñ` dependen solo de `a^l_t`, sin `W_h`. Así `s_t = (1 − z) ⊙ ñ + z ⊙ s_{t-1}` es lineal en `s` y se calcula con un *scan* paralelo.

### Salida

```
h_t = LN_out(y^L_t)
g_t = softplus(W_g h_t + b_g)                   (K = 10 compuertas ≥ 0)
Logits_t = W_out h_t + b_out + Σ_k g_{t,k} · log P_k(·)
```

- `log P_k` es la distribución suavizada de cada tabla, con la masa de escape repartida de forma uniforme, así que siempre es finita. Si el contexto no está, la distribución es uniforme.
- **Inicialización:** `W_out = 0` y `b_g` tal que `g` reproduzca la mezcla fija `DEFAULT_MIX`. El primer paso ya predice como las tablas, unos 1.6–1.9 BPB y no 8.
- El BPB sale de la softmax del Córtex, sin la temperatura ajustada de V6. El ajuste se queda como diagnóstico.

### Entrenamiento

- Entropía cruzada con el byte real en las 32 768 posiciones de la ventana.
- Backward por BPTT truncado a 64 pasos.
- Norma del gradiente recortada a 1.0 y un paso de AdamW por ventana: 7 170 actualizaciones por cada 235 MB.
- Al leer `0x03`, el estado recurrente vuelve a cero.
- Pesos iniciales con SplitMix64 y semilla (sin la crate `rand`).

## 3. Dimensiones exactas (GRU, L = 3)

| Matriz | Forma | Parámetros |
|---|---|---:|
| `Emb` | 256 × 128 | 32 768 |
| `W_in`, `b_in` | 512 × 192, 512 | 98 816 |
| `W_q` | 512 × 512 | 262 144 |
| `W_x^l`, `b_x^l` (×3) | 1536 × 512, 1536 | 2 363 904 |
| `W_h^l`, `b_h^l` (×3) | 1536 × 512, 1536 | 2 363 904 |
| LayerNorm (3 + salida) | 2 × 512 cada una | 4 096 |
| `W_out`, `b_out` | 256 × 512, 256 | 131 328 |
| `W_g`, `b_g` | 10 × 512, 10 | 5 130 |
| **Total** | | **5 262 090** |

- **Pesos:** 21.0 MB en fp32. Con gradientes y los dos momentos de AdamW, 84.2 MB.
- **Por posición:** 5.22 M multiplicaciones-suma hacia delante. El 45 % son recurrentes (`W_h`).
- **Por ventana:** forward + backward ≈ 3 × forward = **1.025 TFLOP**, de ellos 0.464 en `W_h`.

**Orden de cálculo por ventana:** capa a capa.

1. LN y `W_x` de las 64 posiciones a la vez: una GEMM de 32 768 × 512 × 1536, eficiente.
2. Luego, 64 pasos secuenciales de `W_h`: GEMM de 512 × 512 × 1536 y kernel de compuertas fusionado.
3. En el backward solo son secuenciales `dS = dG · W_h`. Los gradientes de los pesos (`dW_h = Σ_t dG_tᵀ s_{t-1}`, `dW_x`, `dW_out`…) se acumulan con una GEMM grande al final de la ventana.

## 4. VRAM de las activaciones para el backward (512 flujos × 64 pasos)

**Se guarda por posición:**
- por capa, 6·D = 3 072 valores: salida de LN, `z`, `r`, `n`, `n_h` y `s`;
- además, `x_t`, `u_t`, `q`, la salida de `LN_out`, las probabilidades (256), `g` (10) y `log P_k` (10 × 256 en fp16).

| Configuración | Activaciones fp32 | fp16 (pesos maestros fp32) |
|---|---:|---:|
| GRU L = 2 | 1 234 MB | 701 MB |
| **GRU L = 3** | **1 637 MB** | **902 MB** |
| GRU L = 4 | 2 040 MB | 1 104 MB |
| MinGRU L = 3 | 1 436 MB | 802 MB |

Cada capa GRU son 403 MB en fp32. `log P_k` son 168 MB por ventana. El resto de la base (entradas, salida, probabilidades) son 261 MB.

**Total en la GPU con GRU L = 3 en fp32, unos 2.4 GB:**
- activaciones: 1 637 MB;
- segundo búfer de `log P_k` para la ventana siguiente: 168 MB;
- pesos, gradientes y AdamW: 84 MB;
- gradientes de trabajo (`dY` por capa, `dG` por paso): unos 150 MB;
- espacio de cuBLAS y contexto CUDA: unos 350 MB.

La RTX 3070 tiene 8 GB, de los que el escritorio usa ~1.2. Cabe con margen: se podría subir a 1 024 flujos (unos 4 GB) o a ventanas de 128 pasos.

## 5. Transferencia CPU → GPU

**Plan A (simple):** se envían los `log P_k` completos en fp16, más `f_t` y los bytes.
- Son 168 + 4 + 0.03 MB por ventana.
- PCIe 4.0 x16 los pasa en ~8–14 ms con memoria fijada, en un *stream* aparte, solapado con el cómputo de la ventana anterior (~130–200 ms). No limita.

**Plan B (si hiciera falta):** se envían las cubetas dispersas (≤ 20 pares por tabla) y las filas de 1 B y 2 B, y la GPU reconstruye `log P_k`. Son unos 30 MB por ventana.

**Coste en la CPU por ventana:**
- lectura de tablas y plasticidad de 32 768 posiciones con 16 hilos: ~37 ms (medido en `hybrid.rs`: ~1.1 µs por posición, incluida la mezcla que desaparece);
- `apply_logs`: ~13 ms.

En total ~50 ms, solapados. La CPU limitaría por encima de ~650 000 B/s.

## 6. Velocidad estimada (RTX 3070)

**Picos:** TF32 20.3 TFLOPS densos; FP16 con acumulación fp32, 40.6.

| Parte (GRU L = 3, TF32) | Trabajo | Eficiencia supuesta | Tiempo |
|---|---|---|---:|
| GEMM por lotes (`W_in`, `W_q`, `W_x`, `W_out`, `W_g`, forward + backward) | 0.561 TFLOP | ~11 TFLOPS | ~51 ms |
| `W_h` secuencial (forward y `dS`) | 0.309 TFLOP | ~8 TFLOPS (GEMM pequeña) | ~39 ms |
| `dW_h` acumulada al final | 0.155 TFLOP | ~11 TFLOPS | ~14 ms |
| Kernels de elementos (LN, compuertas, softmax-CE, combinación con `log P_k`) | ~6–7 GB de tráfico | ~380 GB/s | ~17 ms |
| Lanzamientos (~800 por ventana; CUDA Graphs los reduciría) y AdamW | | | ~7 ms |
| **Total** | | | **~130–200 ms** |

| Configuración | Velocidad estimada |
|---|---:|
| **GRU L = 3, TF32** | **~165 000–250 000 B/s** |
| GRU L = 3, FP16 mixto (escalado de pérdida) | ~300 000–450 000 B/s, la CPU empieza a limitar |
| MinGRU L = 3, TF32 | ~500 000–650 000 B/s, limita la CPU |
| GRU L = 2, TF32 | ~230 000–330 000 B/s |
| Referencia V6 en la GPU | 116 000–123 000 B/s |

Con GRU L = 3 en TF32, 235 MB serían ~16–24 min, frente a 33.8 de V6.

**Inferencia** (`chat`, B = 1): 5.2 M multiplicaciones-suma por byte.
- En la GPU es GEMV limitada por memoria: 21 MB de pesos por byte, más lanzamientos, ~0.1–0.2 ms por byte.
- En la CPU, ~2–3 ms por byte.
- En ambos casos, una respuesta de 300 bytes tarda menos de un segundo.

## 7. Riesgos y preguntas abiertas

- **Pocas actualizaciones:** un paso de AdamW por ventana de 32 768 bytes son ~7 200 pasos por 235 MB. Es comparable al entrenamiento clásico de LSTM de caracteres en enwik8, pero quizá haga falta más de una vuelta para el Córtex.
  - `max_vueltas = 1` existe porque una segunda vuelta empeora las tablas, porque duplica sus conteos.
  - Opción: congelar las tablas en la segunda vuelta y seguir entrenando solo el Córtex.
- **Nueva línea base:** sin fuerzas vitales, las tablas aprenden con incremento constante. Antes del Córtex hay que medir «tablas + mezcla `confianza`, sin HDC ni enjambre» a 20 MB. Esa es la cifra que el Córtex debe batir, además de V6: 1.569 / 1.772 a 20 MB y 1.430 / 1.698 a 235 MB.
- **Determinismo:** cuBLAS puede elegir algoritmos con sumas en otro orden. Se fija `CUBLAS_WORKSPACE_CONFIG` y se comprueba con una prueba de gradiente frente a una referencia en CPU con tamaños pequeños (diferencias finitas).
- **La generación** sigue siendo el problema de fondo: un recurrente de 512 con BPTT de 64 pasos ve más allá de 48 bytes, pero no se sabe si basta para construir frases. Se mide con las métricas de generación de `evaluar` (cierre, idioma, F1) y dos semillas.

## 8. Orden de implementación propuesto

1. Línea base sin HDC ni enjambre (solo tablas y mezcla `confianza`) a 20 MB.
2. Productor de ventanas en la CPU: 512 flujos × 64 bytes, `f_t` y `log P_k` en búferes fijados dobles, y fusión de tablas cada ventana.
3. Forward del Córtex en la GPU y BPB en evaluación, con una referencia en CPU para comprobarlo.
4. Backward, recorte y AdamW, con la prueba de gradiente por diferencias finitas. Entrenamiento a 20 MB y comparación.
5. Checkpoint `LOGOS_C1`: tablas, pesos del Córtex y estado de AdamW.
6. Generación y `chat` con B = 1.
7. Velocidad: CUDA Graphs, FP16 mixto, MinGRU como variante medida.

## 9. Resultados

### Implementación

- `src/cortex.rs` (parámetros, inicialización, entradas, paso en CPU), `src/cortex_gpu.rs` + `src/cortex_kernels.cu` (forward, backward y AdamW en la GPU) y `src/cortex_train.rs` (bucle).
- Como se pidió tras ver este diseño: cada ventana de 512 flujos × 64 pasos se entrena en **4 micro-lotes de 128 flujos**, con un paso de AdamW cada uno (8 192 posiciones por paso). Son 2 561 pasos en 20 MB. La VRAM de las activaciones baja a la cuarta parte: el proceso usa **~1 GB** en total.
- El **vector de la pregunta** es la media de los estados de la **primera** capa sobre la pregunta, sumada a la entrada de la segunda capa en los pasos de la respuesta. Usar la última capa, como decía la sección 2, obligaría a calcular todas las capas paso a paso: así la GEMM de `W_x` de cada capa se sigue haciendo con las 64 posiciones a la vez.
- **Abandono de tablas:** en el 15 % de los pasos, el Córtex ve las tablas de 24 y 48 B como no encontradas, con su distribución uniforme (`--abandono`). **Pérdida auxiliar** sobre `W_out h` opcional (`--aux`, 0 por defecto).
- La mezcla lineal `confianza` sigue aprendiendo en la CPU durante el entrenamiento, así que el mismo cerebro trae su propia referencia de «solo tablas».
- **Comprobado:** la pérdida de la GPU coincide con el paso en CPU (error relativo < 10⁻⁴). El gradiente de la GPU coincide con diferencias finitas centradas en 88 parámetros de todos los tensores, incluidos el camino de la pregunta y los reinicios de muestra; el peor caso está en el 32 % de la tolerancia (`cortex_gpu::tests::gradient_matches_finite_differences`).

### Velocidad (RTX 3070, 512 flujos, TF32)

- **~180 000 B/s** mientras entrena (estimado: 165 000–250 000). La GPU está ocupada el 92 % del tiempo y la CPU, solapada, el 28 %.
- 20 MB tardan 2.6 min, contando ~45 s de guardar el cerebro de 8.6 GB.
- La parte de solo tablas en la CPU, sin enjambre, va a ~650 000 B/s con 8 lectores: no limita.

### Calidad a 20 MB (30 muestras reservadas por dataset; generación con 150 preguntas)

| Modelo | BPB total | BPB respuestas | Cierre | Idioma | F1 |
|---|---:|---:|---:|---:|---:|
| V6 (HDC + enjambre), 8 lectores | 1.570 | 1.772 | 36–37 % | 80–81 % | 0.041–0.045 |
| Solo tablas + `confianza` (línea base) | 1.577 | 1.818 | 36 % | 84 % | 0.054 |
| **Córtex, semilla 1** | **1.338** | **1.549** | 73 % | 92 % | 0.092 |
| **Córtex, semilla 2** | **1.342** | **1.561** | 98 % | 92 % | 0.056 |
| (V6 a 235 MB, referencia) | 1.430 | 1.698 | 41 % | 84 % | 0.034 |

- Sin el enjambre, el modelo de tablas ya no depende de la semilla: con la 1 y con la 2 da exactamente lo mismo. La semilla cambia los pesos iniciales del Córtex.
- **El Córtex baja 0.24 BPB en total y 0.27 en respuestas**, y mejora en los 7 datasets. Por ejemplo, oasst1 pasa de 1.632 a 1.344, rust-explicado de 2.358 a 2.168 y TinyStories de 1.309 a 1.109. A 20 MB ya supera al V6 entrenado con 235 MB.
- Termina sola casi siempre (73–98 % frente a 36 %) y en el idioma correcto (92 %). Entre semillas, el BPB varía ±0.004, pero la generación mucho más (cierre 73–98 %, F1 0.056–0.092).
- Ablación dentro del mismo cerebro:
  - quitarle las tablas de 24/48 B cuesta +0.02 BPB;
  - su cabeza propia sola (`W_out h`, sin tablas) da 5.6 BPB. Sin pérdida auxiliar, el Córtex aprende a corregir a las tablas, no a sustituirlas.
- **Ablación de las medidas contra copiar a las tablas** (20 MB, semilla 1):
  - sin abandono de tablas: 1.337 / 1.554, cierre 95 %, idioma 100 %, F1 0.068. Neutro dentro del ruido, aunque quitar las tablas largas cuesta algo más (+0.025 frente a +0.019); se mantiene el 15 % por defecto, y conviene decidirlo a 235 MB, donde las tablas largas están llenas;
  - con pérdida auxiliar 0.2: 1.354 / 1.601, cierre 88 %, F1 0.034. **Peor**; la cabeza propia sola mejora mucho (5.6 → 2.1 BPB), pero el modelo completo pierde. Queda en 0.
- Las respuestas son frases bien formadas y terminan, pero todavía no responden a la pregunta: «¿Cuántos minutos hay en 24 horas?» → «El número de teléfono del cliente.».

### Calidad a 235 MB (una vuelta, semilla 1; 23.4 min, 28 800 pasos de AdamW)

| Modelo | BPB total | BPB respuestas | Cierre | Idioma | F1 |
|---|---:|---:|---:|---:|---:|
| V6 en la GPU (HDC + enjambre) | 1.430 | 1.698 | 41 % | 84 % | 0.034 |
| Mezcla lineal (mismo cerebro) | 1.463 | 1.740 | — | — | — |
| **Córtex** | **1.122** | **1.365** | 34 % | 91 % | 0.076 |
| Córtex a 20 MB (semilla 1) | 1.338 | 1.549 | 73 % | 92 % | 0.092 |

- **−0.31 BPB en total y −0.33 en respuestas frente a V6**, y mejora en los 7 datasets:

  | Dataset | BPB |
  |---|---:|
  | alpaca-es | 0.954 |
  | alpaca-gpt4-es | 0.983 |
  | oasst1 | 1.215 |
  | rust-explicado | 2.138 |
  | humaneval-rust | 1.901 |
  | TinyStories (validación) | 0.864 |
  | TinyStories (entrenamiento) | 0.819 |

- Las tablas de 24 y 48 B se llenan (97–99.5 %). Quitárselas al Córtex cuesta ahora +0.042 (a 20 MB, +0.019), así que el abandono del 15 % sigue teniendo sentido.
- Velocidad: ~185 000–191 000 B/s mientras entrena; 167 600 B/s de media contando los guardados.
- **El cierre cae del 73–98 % al 34 %**: dos de cada tres respuestas llegan al límite de 400 bytes. Pasó lo mismo en V6 de 20 a 235 MB (50–56 % → 41 %). Las respuestas a las preguntas de código salen en prosa inglesa, no en Rust: TinyStories domina la mezcla.
- Siguen sin responder a la pregunta: «¿Cuántos minutos hay en 24 horas?» → «La fuerza de 24 horas es el tiempo que tenemos…».

### Por qué cae el cierre a 235 MB: la mezcla de datos

`evaluar` mide ahora tres cosas más: si el byte de fin es el más probable justo al final de cada respuesta real (con el texto real delante), la longitud de las respuestas reales (mediana 204 bytes, media 374; el 33 % pasa de 400) y el cierre por dataset. `--largo` cambia el límite de generación.

| Cerebro | Chat en la mezcla | Fin = byte más probable | p(fin) | Cierre (400 / 1 200) | Longitud generada (400 / 1 200) | BPB total / resp. |
|---|---:|---:|---:|---|---|---|
| 20 MB | ~64 % | 79 % | 0.65 | 73 % / 93 % | 246 / 325 B | 1.338 / 1.549 |
| **140 MB** | **~64 %** | **85 %** | **0.69** | **97 %** / — | 169 B / — | 1.144 / **1.369** |
| 235 MB | ~38 % | 47 % | 0.47 | 34 % / 86 % | 340 / 584 B | 1.122 / 1.365 |

- Los datasets de chat y de código dan una sola vuelta (89 MB y 0.4 MB). Con `--bytes 235000000`, TinyStories-train rellena el resto:
  - el chat baja del 64 % al 38 % de la mezcla;
  - el código, del 1.8 % al 0.15 %.
- Con 140 MB el chat vuelve al 64 %, con 7 veces más datos de chat que con 20 MB:
  - el byte de fin vuelve a ser el más probable (85 %) y el 97 % de las respuestas termina sola;
  - las respuestas a preguntas de código vuelven a terminar;
  - el BPB en respuestas es el mismo que a 235 MB (1.369 frente a 1.365) y los datasets de chat mejoran un poco (alpaca-es 0.927 frente a 0.954, oasst1 1.198 frente a 1.215).
- Lo que se pierde con 140 MB es TinyStories (0.889–0.940 frente a 0.819–0.864), por eso el BPB total sube 0.022.
- **Conclusión:** la caída del cierre no es por tener más datos sino por la proporción: el modelo aprende a terminar como terminan los cuentos. A 140 MB las respuestas salen cortas (169 B, frente a una media real de 374) y el F1 baja a 0.051, aunque el F1 varía mucho entre semillas.

### Cómo llega la pregunta a la respuesta (`logos diagnosticar`)

Sin entrenar, sobre las 150 preguntas reservadas: BPB de los bytes de la respuesta con su pregunta, y cuánto empeora con la pregunta de otra muestra, sin vector de pregunta y sin las tablas de la pregunta (puente y palP), por tramo de la respuesta.

| Cerebro de 140 MB | 0–15 B | 16–63 | 64–127 | 128+ | todo |
|---|---:|---:|---:|---:|---:|
| su pregunta | 1.893 | 1.196 | 1.507 | 1.345 | 1.370 |
| pregunta de otra muestra | +0.602 | +0.167 | +0.101 | +0.149 | +0.164 |
| sin `q` | +0.215 | +0.080 | +0.161 | +0.069 | +0.087 |
| sin puente ni palP | +0.523 | +0.228 | +0.176 | +0.174 | +0.195 |

- La pregunta sí llega, sobre todo por las tablas de la pregunta. La compuerta de palP es la más alta en las respuestas (1.22).
- `q` ya era la media de los estados de la primera capa sobre toda la pregunta, no el último estado.
- Con BPTT de 64 pasos, solo el 7.4 % de los bytes de respuesta comparte ventana con algún byte de su pregunta (111 bytes de media).
- La pregunta es el 24 % de los bytes de conversación (BPB 1.086); la respuesta, el 76 % (1.370).
- **Respuestas cortas:**
  - tras un `.`, `!` o `?` que no es el final, el byte de fin tiene p = 0.19 y gana el 20 % de las veces; al parar, p = 0.63 de media;
  - reglas de decodificación: «no antes de 250 bytes» da 308 bytes, cierre 85 % y F1 0.056 (sin regla: 169 bytes, 97 %, 0.051); «p(fin) ≥ 0.7» da 285 bytes y cierre 52 %;
  - alargarlas apenas sube el F1: el problema es el contenido.

**Probado y descartado (20 MB, semilla 1):** `q` en las 3 capas (cada una con su `W_q,l`, `--q-capas 3`) y ventanas más largas (`--ventana 128 --micro 64`, `--ventana 256 --micro 32`, con los mismos pasos de AdamW):

| Variante | BPB total / resp. | Otra pregunta | Sin `q` | Cierre | Idioma | F1 | B/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `q` en 1 capa, ventana 64 (por defecto) | 1.338 / 1.549 | +0.155 | +0.033 | 73 % | 92 % | 0.092 | ~180 000 |
| `q` en 3, ventana 64 | 1.347 / 1.565 | +0.166 | +0.047 | 100 % | 84 % | 0.046 | ~163 000 |
| `q` en 3, ventana 128 | 1.342 / 1.569 | +0.139 | +0.050 | 90 % | 91 % | 0.057 | ~166 000 |
| `q` en 3, ventana 256 | 1.334 / 1.563 | +0.173 | +0.053 | 92 % | 84 % | 0.037 | ~117 000 |

El modelo se apoya algo más en `q`, pero la dependencia total de la pregunta no sube, y el BPB en respuestas empeora un poco (+0.014–0.020, en el borde del ruido entre semillas). Con ventanas de 256, el 25.6 % de los bytes de respuesta comparte ventana con su pregunta (frente al 7.4 %) sin ganar nada: el cuello de botella no era el camino del gradiente.

**Pesos en la pérdida** (`--peso-respuesta x --tramo-respuesta N`, `--peso-pregunta y`; normalizada por la suma de pesos), 20 MB, semilla 1:

| Variante | BPB total / resp. | Resp. 0–15 B | 16–63 B | Pregunta | Otra pregunta | Cierre | Idioma | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sin pesos (referencia) | 1.338 / 1.549 | 1.922 | 1.311 | 1.271 | +0.155 | 73 % | 92 % | 0.092 |
| primeros 64 B de `R:` ×3 | 1.346 / 1.567 | 1.910 | 1.348 | 1.262 | +0.164 | 93 % | 92 % | 0.041 |
| bytes de `P:` ×0.25 | 1.336 / 1.552 | 1.834 | 1.326 | 1.276 | +0.165 | 97 % | 99 % | 0.081 |

- **Dar más peso al principio de la respuesta empeora:** apenas mejora los primeros 16 bytes y estropea los siguientes (+0.037). Descartado.
- **Quitarle peso a la pregunta es casi gratis:**
  - la pregunta solo empeora +0.005;
  - los primeros 16 bytes de la respuesta mejoran 0.088;
  - el modelo usa más `q` (+0.072 frente a +0.033).
- **Confirmado con la semilla 2:** 1.342 / 1.561 → **1.327 / 1.540**; primeros 16 bytes 1.926 → 1.855; dependencia de la pregunta igual (+0.155); cierre 98 % → 89 %, F1 0.056 → 0.059.
- En las dos semillas mejora el principio de la respuesta (−0.07 a −0.09) y el total no empeora (−0.002 y −0.015), así que **es el valor por defecto desde ahora** (`--peso-pregunta 0.25`). El cerebro de 140 MB se entrenó antes, con peso 1.
- **Conclusión de los tres puntos:** ni más capas para `q`, ni más gradiente hacia la pregunta, ni reponderar la pérdida aumentan cuánto depende la respuesta de su pregunta (+0.14–0.17 BPB en todos los casos). La pregunta llega sobre todo por las tablas de palabras. Que el Córtex aprenda a sacar de ella el contenido de la respuesta parece pedir más datos de conversación (hoy 89 MB) o más capacidad, no otro camino para la información.

### Guía por contraste al decodificar (cerebro de 140 MB, sin reentrenar)

`logos diagnosticar`, sección 4. Dos estados avanzan con los mismos bytes: uno leyó `P: <pregunta> R: ` y el otro `P:  R: ` (sin pregunta: sin puente ni palP, con `q` vacío). En cada paso, voraz sobre `(1+α)·logits(con) − α·logits(sin)`, con la penalización antibucle de siempre. En la variante «palabra» la guía solo actúa al empezar cada palabra.

| Decodificación | Cierre | Bytes | Idioma | F1 |
|---|---:|---:|---:|---:|
| normal (α = 0) | 97 % | 169 | 92 % | 0.051 |
| α = 0.5 | 82 % | 175 | 83 % | 0.062 |
| α = 1 | 97 % | 127 | 94 % | **0.077** |
| α = 2 | 86 % | 127 | 83 % | 0.061 |
| α = 4 | 73 % | 154 | 48 % | 0.010 |
| α = 1, al empezar palabra | 98 % | 122 | 99 % | 0.061 |
| α = 2, al empezar palabra | 89 % | 147 | 97 % | 0.061 |
| α = 4, al empezar palabra | 87 % | 163 | 87 % | 0.059 |

- La guía pega las respuestas al tema. Ante una pregunta de Rust, α = 1 escribe código (`let y = loop { x += x; if x > 10; }`), donde la normal escribe prosa sobre canicas. Ante el resumen de un artículo sobre internet, α = 2 «palabra» escribe «El internet ha revolucionado la forma en que interactuamos con la tecnología…».
- En todos los bytes, α ≥ 1 rompe palabras («artirón», «redució»): dentro de una palabra lo que cuenta es la ortografía, y la guía la deforma. Solo al empezar palabra, las palabras salen enteras (idioma 97–99 %), pero el F1 sube menos (0.051 → 0.061).
- **Conclusión:** la información de la pregunta está en el modelo y la guía la saca a la superficie, pero no alcanza para responder bien: el F1 sigue en 0.06–0.08. Es una mejora de decodificación modesta, no un arreglo.

**Integrada en `chat`, `preguntar` y `evaluar` (`--guia α`), con decaimiento en los 3 primeros bytes de cada palabra:** `a = α`, `α/2` y `α/4`, y 0 desde el cuarto byte. Así la guía elige la raíz temática y el modelo escribe la terminación. Cerebro de 140 MB, 150 preguntas:

| `--guia` | Cierre | Bytes | Idioma | F1 |
|---:|---:|---:|---:|---:|
| 0 | 97 % | 169 | 92 % | 0.051 |
| 1 | 96 % | 118 | 99 % | 0.061 |
| **2** | 91 % | 130 | 97 % | **0.072** |
| 4 | 74 % | 184 | 86 % | 0.062 |

- Es el mejor equilibrio medido: casi el F1 de la guía en todos los bytes (0.077), pero sin romper palabras.
- «¿Cuántos minutos hay en 24 horas?» → «Hay 144 y 65 días hay 1440 minutos.»: el dato correcto aparece por primera vez.
- **Por defecto, `--guia 2` en `chat` y `preguntar`**. En `evaluar` es 0, salvo que se pida, para que las cifras sigan siendo comparables.
- El límite de respuesta en `chat` y `preguntar` sube a 2 000 bytes (`--largo` o `--max-bytes`).
- La guía duplica el cálculo por byte: dos pasos del Córtex en la CPU.

**Fase 1 del plan de escalado: foco y selección al decodificar** (cerebro de 140 MB, 150 preguntas, `--guia 2`):

| Variante | Cierre | Idioma | F1 | «¿Cuántos minutos hay en 24 horas?» |
|---|---:|---:|---:|---|
| decaimiento en 3 bytes (1, .5, .25, 0) | 91 % | 97 % | 0.072 | «Hay 144 y 65 días hay 1440 minutos.» |
| **cola larga (1, .6, .35, .2, luego .1 hasta acabar la palabra)** | **97 %** | **97 %** | **0.090** | **«Hay 1440 minutos en 24 horas.»** |
| cola + relectura de palabra (2 ramas) | 97 % | 88 % | 0.074 | «Hay 1440 minutos en 24 horas.» |
| cola + relectura 2 + inhibición de retorno 0.5 | 98 % | 81 % | 0.075 | igual |
| cola + relectura 3 + inhibición 0.5 | 95 % | 88 % | 0.109 | igual |
| decaimiento en 3 bytes + relectura 2 + inhibición 0.5 | 81 % | 81 % | 0.057 | «Hay 144 pulgadas cuadradas…» |

- **Relectura** (`--releer N`): al empezar palabra, si las dos primeras letras candidatas están reñidas (la segunda tiene ≥ 30 % de la probabilidad de la primera), completa la palabra por las N mejores ramas y elige la de mayor log-probabilidad media.
- **Inhibición de retorno** (`--inhibir x`): resta `x` a las ramas que repiten una palabra de 4 letras o más ya escrita en la respuesta; con `x` > 0 se relee en cada inicio de palabra.
- La **cola larga** mejora todo y es el valor por defecto con la guía (`--guia-corta` vuelve a la anterior).
- La relectura y la inhibición dan el F1 más alto (0.109), pero el idioma correcto baja al 81–88 %. Quedan como opciones, apagadas.

### Fase 2: más diálogo y tablas de 11.2 GiB

- **Lector `instrucciones_jsonl`:** registros línea a línea en ShareGPT (`conversations`), `instruction/input/output`, `instruction/context/response` (Dolly) o `problem/solution` (Magicoder).
- **`max_mb` por dataset:** bytes de entrenamiento máximos por sesión.
- **Límites de muestra:** las preguntas suben de 600 a 2 000 bytes y las respuestas de 2 000 a 4 000 (Magicoder pasa de 40 a 157 MB útiles). Esto **cambia las muestras reservadas** de los datasets antiguos (ver la Fase 3).
- **Datasets nuevos:** evol-instruct-es, sharegpt-es, dolly-en, slimorca-en (tope de 250 MB) y magicoder-oss. TinyStories-train lleva un tope de 60 MB.
- **Mezcla resultante** (`logos estado --detalles`), 760 MB de texto (los JSONL de instrucciones cuentan su texto real al abrirse, no el tamaño del archivo):
  - español: 215 MB (alpaca-es 20.8, alpaca-gpt4-es 42.6, evol-instruct-es 125.7, sharegpt-es 25.5);
  - oasst1: 47 MB;
  - inglés: 259 MB (slimorca-en 250, dolly-en 8.8);
  - código: 157 MB (magicoder-oss);
  - cuentos: 82 MB.

  El 89 % es diálogo (antes, a 235 MB, el 38 %).
- **Tablas:** `SPARSE_BUDGET_MIB` = [128, 512, 2048, 1536, 1536, 2048] y `WORD_BUDGET_MIB` = [1536, 2048]. Respecto a antes: puente +1 GiB, palP +1, 12 B +0.5 y pal2 +0.5. En total 11.2 GiB; el cerebro ocupará unos 12 GB en disco. Los cerebros anteriores se cargan con sus tamaños.

### Fase 3: 760 MB con tablas de 11.2 GiB (`cx760.bin`)

- **Entrenamiento:** `logos entrenar --cortex --desde-cero --bytes 760000000 --semilla 1 --guardar-cada 30`: 759.3 MB en 76.6 min (165 000 B/s), 92 853 pasos de AdamW; cerebro de 11.8 GB.
- **Mezcla uniforme hasta el final:** la telemetría imprime cada 50 MB qué parte de su presupuesto lleva cada dataset. Todos siguieron a la sesión: al 79 / 92 / 99 % de la sesión iban al 80 / 93 / 100 %; slimorca-en, 3 puntos por detrás. Los dos datasets de Rust son diminutos y no cuentan.
- **Tablas llenas:** 24 B y 48 B al 100 %, puente 99.3 %, pal2 y palP 99.9 %, 12 B 93 %.
- **Reservas desplazadas:** la reserva es 1 de cada 50 muestras *que pasan el filtro de longitud*. Al subir los límites, la numeración cambia y el cerebro de 140 MB se evaluaba sobre muestras que había entrenado (oasst1 0.266 BPB, «Hay 67.62804511 onzas en dos litros.»). `evaluar` y `diagnosticar` aceptan ahora:
  - `--reserva-limites P,R`: la reserva que tenía un cerebro entrenado con esos límites (antes de la Fase 2, `600,2000`);
  - `--reserva-filtro P,R`: la reserva actual, solo con las muestras que caben en esos límites (misma población);
  - `--reserva-comun P,R`: reservada con los dos límites a la vez. Es casi vacía (8, 5 y 8 muestras en alpaca-es, alpaca-gpt4-es y oasst1), así que no sirve.
- **Comparación limpia** en los datasets comunes, cada cerebro con su reserva (`--reserva-limites 600,2000` y `--reserva-filtro 600,2000`; muestras distintas, 30 por dataset, ±0.03 BPB de ruido por dataset):

| BPB | 140 MB / 8.2 GiB | 760 MB / 11.2 GiB |
|---|---:|---:|
| alpaca-es | 0.926 | 0.945 |
| alpaca-gpt4-es | 0.975 | 0.972 |
| oasst1 | 1.199 | 1.178 |
| tinystories-valid / train | 0.940 / 0.889 | 0.976 / 0.933 |
| total / respuestas | 0.997 / 1.174 | 1.017 / 1.118 |
| voraz: cierre, idioma, F1 | 93 %, 100 %, 0.077 | 88 %, 92 %, 0.066 |
| `--guia 2`: cierre, idioma, F1 | 95 %, 95 %, 0.088 | 79 %, 87 %, 0.057 |

  En el chat en español empatan: con las tablas llenas, 5 veces más datos no mejoran estos datasets, y TinyStories empeora un poco (pesa menos en la mezcla). Lo que dan los 760 MB son los dominios nuevos, que el de 140 MB nunca vio: slimorca-en 2.00 → 1.00 BPB, magicoder-oss 2.01 → 1.05, dolly-en 2.01 → 1.53, sharegpt-es 1.64 → 1.19, evol-instruct-es 1.21 → 1.02.
- **cx760 en todos los datasets** (reserva actual, 300 preguntas): 1.120 / 1.181 BPB; voraz: cierre 78 %, idioma 92 %, F1 0.072 (magicoder solo termina el 13 %: su código pasa de 400 bytes). Quitar el vector de pregunta cuesta +0.084 en respuestas (140 MB: +0.039).
- **Restricción de plausibilidad de la guía** (Li et al., *Contrastive Decoding*; `--plausibilidad`, por defecto 0.05): la guía solo se aplica a los bytes con al menos el 5 % de la probabilidad del mejor; los demás quedan por debajo de todos ellos, en su orden. Sin ella, en cx760 un byte raro de la cola (inicio UTF-8 de árabe o urdu) ganaba por el cociente entre dos probabilidades minúsculas («Yשییی…»). En el diagnóstico de cx760:

| α | idioma sin → con restricción | F1 sin → con |
|---|---:|---:|
| 2 | 74 % → 81 % | 0.054 → 0.055 |
| 4 | 55 % → 78 % | 0.024 → 0.045 |

  Ya no hay bytes rotos, pero **la guía sigue sin ayudar a cx760**: con la cola larga, F1 0.072 → 0.054 (α = 2) y 0.071 (α = 1), cierre 78 → 68–69 %; quedan bucles ASCII (comillas simples repetidas) y mezcla de idiomas en oasst1. En el cerebro de 140 MB la guía con restricción sí mejora (0.077 → 0.088). Con el α = 0 del diagnóstico cambia un poco la penalización antibucle (la cola se recoloca): 0.072 → 0.074.
- **Conclusión:** el cerebro por defecto para conversar en español sigue siendo el de 140 MB (`logos_brain.bin`, con `--guia 2`). `cx760.bin` sirve para inglés y código, mejor con `--guia 0`.


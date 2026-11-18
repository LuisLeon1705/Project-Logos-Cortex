# Diseño de Logos-Cortex

Estado: **propuesta**. Todavía no hay kernels: este documento fija las dimensiones, la memoria y la velocidad esperada antes de escribirlos. Las cifras salen de `D = 512`, 512 flujos y ventanas de 64 pasos. Los MB son decimales (10⁶ bytes).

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

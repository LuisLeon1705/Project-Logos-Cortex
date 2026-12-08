# Logos-Cortex

Continuación de Project-Logos en **Rust (edición 2024)**: aprende a leer y escribir texto **byte a byte**, sin Transformers. **No es un LLM:**

- **Sin atención $O(N^2)$** y sin llamadas a modelos externos. El Córtex es recurrente (GRU apiladas de coste lineal $O(N)$ y estado fijo).
- **Sin tokenizadores ni pesos pre-entrenados:** todo entra y sale como bytes crudos (`u8` en `0..=255`) y se aprende desde cero.
- **Sin respuestas escritas a mano:** toda salida se genera byte a byte desde lo aprendido, con freno anti-bucles de corto alcance (1–4 B) y de dodecagramas (12 B).

Dos subsistemas simbióticos:

1. **Tablas de contexto en la CPU (`11.2 GiB`, admisión TinyLFU):** horizontes de 1, 2, 4, 7, 12, 24 y 48 bytes, modelo de palabras (`pal2`, `palP`) y puente conversacional por palabra. Aprenden exclusivamente por **conteo exacto** (sin gradiente).
2. **Córtex Latente `CRT3` en la GPU (`4 capas GRU × dim 1024`, `26.8M` parámetros):** conexiones residuales y LayerNorm, vector de características ampliado (`feat[64]`), transferencia PCIe de `logp` en IEEE-754 `f16` con kernels CUDA 64-bit (`cvt.f32.f16`) y compuertas aprendidas sobre las tablas. Se entrena por **BPTT truncado** (64 pasos) con AdamW y escala μP; es el único sitio del proyecto con retropropagación. Admite protocolo de contexto externo `[MEMORIA] ... [PREGUNTA] ... [RESPUESTA]` (`--memoria`).

## Documentación

| Documento | Contenido |
| :--- | :--- |
| [docs/COMANDOS.md](docs/COMANDOS.md) | **Todos los comandos, opciones y recetas** actualizados para `CRT3`. |
| [docs/DISENO_CORTEX.md](docs/DISENO_CORTEX.md) | **Diseño del Córtex**: dimensiones, memoria, velocidad estimada y medida, evolución histórica. |
| [docs/EXPLICACION.md](docs/EXPLICACION.md) | Cómo funcionan las tablas, el puente, la mezcla y la evaluación (base heredada de V6). |
| [docs/POTENCIAL.md](docs/POTENCIAL.md) | Potencial y fallas esperadas (base heredada de V6). |
| [AGENTS.md](AGENTS.md) | Reglas del proyecto y contexto técnico para agentes y desarrolladores. |
| [colab_train_crt3.ipynb](colab_train_crt3.ipynb) | Notebook listo para entrenar el Córtex `CRT3` en Colab y acoplarlo a las tablas locales. |

## Inicio rápido (Windows / PowerShell)

El cerebro principal por defecto es `checkpoints/logos_brain.bin` (**`CRT3 26.8M` en 2 fases + tablas `11.2 GiB`**). El lanzador `.\logos` compila/ejecuta el binario CPU en modo `--release` (suficiente para `estado`, `evaluar`, `chat`, `preguntar`, `acoplar` y entrenamiento solo-tablas); para entrenar el Córtex en GPU se compila con `--features gpu`.

```powershell
# 1. Descargar datasets (~3.8 GB, una vez)
.\logos descargar

# 2. Inspeccionar, evaluar y conversar con el cerebro principal (checkpoints/logos_brain.bin)
.\logos estado
.\logos evaluar --semilla 1 --guia 2
.\logos chat                                             # voraz + guía 2 (por defecto)
.\logos chat --temp 0.6 --min-p 0.05 --top-p 0.9         # muestreo controlado + anti-bucles 1-4 B
.\logos preguntar "¿Qué arquitectura usa?" --memoria "Logos-Cortex usa GRU recurrente y tablas TinyLFU de 11.2 GiB."
```

## Arquitectura `CRT3` y entrenamiento en 2 fases

El entrenamiento definitivo de `CRT3` (`4×1024`, `26.8M` params) separa el aprendizaje semántico del Córtex del acoplamiento con las tablas de `11.2 GiB` para evitar el colapso de la cabeza propia:

1. **Tablas completas (`11.2 GiB`, una vez):** entrenadas sobre los `760 MB` de corpus en CPU (`logos entrenar --desde-cero --bytes 760000000 --semilla 1 --telemetria 50000000 --cerebro checkpoints/tablas_760mb.bin`, o reutilizando un checkpoint existente con tablas completas).
2. **Fase 1 — Pre-entrenamiento Córtex Puro (`--tablas-mb 0`, 100 % GPU):** entrena `760 MB` sin tablas con tasa μP (`--lr 0.0008 --warmup 600`), generando un checkpoint ligero de `0.36 GiB` (`checkpoints/crt3_26m_puro_760mb.bin`).
3. **Fase 2 — Acoplamiento *zero-init* + calibración anti-olvido:** `logos acoplar` injerta el Córtex puro sobre las tablas de `11.2 GiB` plegando la línea base constante de las entradas de tabla en `b_in` e inicializando las compuertas residuales en `g_k = 0.03` (cero choque de pérdida), seguido de un ajuste fino de `30 MB` (`--lr 0.0002 --warmup 300 --aux 0.1 --abandono 0.30`) → `checkpoints/logos_brain.bin` (`11.27 GiB`).

```powershell
# Compilar binario GPU (NVIDIA + CUDA 12-13)
cargo build --release --features gpu --target-dir target-gpu

# Fase 1: Córtex puro CRT3 26.8M (760 MB, 100 % GPU, ~0.36 GiB en disco)
.\target-gpu\release\logos.exe entrenar --cortex --desde-cero --capas 4 --dim 1024 --tablas-mb 0 `
  --bytes 760000000 --lr 0.0008 --warmup 600 --semilla 1 --telemetria 50000000 `
  --cerebro checkpoints/crt3_26m_puro_760mb.bin

# Fase 2: Acoplar sobre tablas de 11.2 GiB hacia el cerebro principal y calibrar 30 MB
.\target-gpu\release\logos.exe acoplar --cerebro checkpoints/tablas_760mb.bin `
  --cortex-de checkpoints/crt3_26m_puro_760mb.bin --salida checkpoints/logos_brain.bin
.\target-gpu\release\logos.exe entrenar --cortex --bytes 30000000 --lr 0.0002 --warmup 300 `
  --aux 0.1 --abandono 0.30 --semilla 1 --cerebro checkpoints/logos_brain.bin
```

Sin GPU: `.\logos entrenar --desde-cero --bytes 760000000 --semilla 1 --telemetria 50000000` entrena solo las tablas con la mezcla lineal `confianza` en CPU.

## Resultados medidos (`logos evaluar --semilla 1`)

Evaluación sobre **349 541 bytes reservados** (1 de cada 50 muestras nunca vistas durante el entrenamiento):

| Modelo / Checkpoint | Arquitectura | BPB total / resp. | Argmax | Cabeza propia (sin tablas) | Voraz (`F1` / idioma / `0x03`) | Voraz + guía 2 (`F1` / idioma) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`CRT3` 26.8M — Principal** (`checkpoints/logos_brain.bin`) | `4×1024` + `11.2 GiB` tablas | **1.081 / 1.138** | **78.4 %** | **1.283 / 1.347** (`72.6 %`) | **0.081** / **96 %** / 36 % | **0.098** / 90 % |
| `CRT3` 26.8M puro (`crt3_26m_puro_760mb.bin`) | `4×1024` sin tablas (`0.36 GiB`) | 1.234 *(entrenando, 750 MB)* | 74.0 % | 1.234 *(sin tablas)* | — | — |
| `CRT2` 5.26M (`logos_brain_crt2_5m.bin`, respaldo) | `3×512` + `11.2 GiB` tablas | 1.112 / 1.171 | 76.8 % | 5.806 / 5.801 | 0.067 / 92 % / 75 % | 0.075 / 90 % |
| Solo tablas (`mezcla confianza`, mismo cerebro) | `11.2 GiB` TinyLFU | 1.548 / 1.624 | 71.6 % | — | — | — |

- **Simbiosis verificada en `CRT3`:** sobre el mismo cerebro (`checkpoints/logos_brain.bin`), las tablas aportan **+0.202 BPB** encima de la cabeza propia (`1.283 → 1.081`) y el Córtex aporta **+0.466 BPB** encima de las tablas solas (`1.548 → 1.081`).
- **Muestreo controlado (`--temp`, `--top-p`, `--min-p`):** en `evaluar` (`T = 0.64`), el muestreo sube el cierre `0x03` al **42 %** con **95 %** de idioma y solo **0.2 %** de repetición (`F1 0.070`). En `chat` se combina con el freno anti-bucles de 1–4 bytes y 12 bytes sin interferir con el cierre `0x03` bajo `--guia`.

## Datasets

Se configuran en [`datasets.json`](datasets.json) (`max_vueltas`, `max_mb` y `peso` por dataset). `logos estado --detalles` muestra cuántos MB da cada uno en una sesión.

| Grupo | Datasets | MB por sesión |
| :--- | :--- | ---: |
| Chat en español | alpaca-es, alpaca-gpt4-es, evol-instruct-es, sharegpt-es | 192 |
| Chat multilingüe | oasst1 | 46 |
| Chat en inglés | slimorca-en (tope de 250 de 986), dolly-en | 263 |
| Código | magicoder-oss (varios lenguajes), humaneval-rust, rust-explicado | 157 |
| Cuentos | tinystories-train (tope de 60), tinystories-valid | 82 |

En total **760 MB** de texto por sesión, el **89 %** de diálogo `P:/R:`. Las muestras de conversación admiten preguntas de hasta 2 000 bytes y respuestas de hasta 4 000.

## Código

| Archivo | Rol |
| :--- | :--- |
| [`src/main.rs`](src/main.rs) | CLI en español (`descargar`, `entrenar`, `acoplar`, `estado`, `evaluar`, `chat`, `preguntar`, `continuar`, `diagnosticar`, `medir`) y tests. |
| [`src/datasets.rs`](src/datasets.rs) | Registro, descarga con `hf-hub`, lectura en streaming, deduplicación y protocolo de bytes. |
| [`src/memory.rs`](src/memory.rs) | Tablas, léxico, puente, estado del flujo (`P:/R:` y `[MEMORIA]/[PREGUNTA]/[RESPUESTA]`), mezcla lineal y checkpoint `LOGOS_C1` con lectura O(1) del bloque Córtex. |
| [`src/context_tables.rs`](src/context_tables.rs) | Tablas de contexto densas y dispersas, admisión TinyLFU y listas de cambios. |
| [`src/trainer.rs`](src/trainer.rs) | Entrenamiento de tablas, evaluación, generación guiada, freno anti-bucles (1–4 B + 12 B) y muestreo controlado (`--temp`, `--top-p`, `--min-p`). |
| [`src/cortex.rs`](src/cortex.rs) | Parámetros `CRT2`/`CRT3`, inicialización determinista, `prepare_for_table_graft`, `feat[64]` y paso en CPU. |
| [`src/cortex_gpu.rs`](src/cortex_gpu.rs), [`src/cortex_kernels.cu`](src/cortex_kernels.cu) | Forward, backward y AdamW en la GPU (cuBLAS + kernels NVRTC 64-bit con `logp` en `f16`). |
| [`src/cortex_train.rs`](src/cortex_train.rs) | Bucle de entrenamiento GPU solapado con CPU, escala μP y calentamiento `--warmup`. |
| [`src/diagnose.rs`](src/diagnose.rs) | Diagnóstico de dependencia pregunta→respuesta, compuertas y cierre `0x03`. |

## Requisitos

- Rust ≥ 1.85 (edición 2024).
- **~14 GB de RAM** para entrenar o conversar con tablas completas de `11.2 GiB` (o **< 2 GB** en modo Córtex puro `--tablas-mb 0`).
- Disco: ~3.8 GB para los datasets, más **~24 GB** para un cerebro completo (~11.3 GiB, más copia temporal al guardar) o **~0.4 GiB** para el Córtex puro.
- **Córtex:** GPU NVIDIA con CUDA 12–13 (probado en RTX 3070 de 8 GB; `CRT3` `4×1024` usa ~1.9 GiB de VRAM en entrenamiento con `logp` en `f16`).



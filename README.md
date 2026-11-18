# Logos-Cortex

Continuación de Project-Logos en **Rust (edición 2024)**: aprende a leer y escribir texto **byte a byte**, sin Transformers. **No es un LLM:**

- **Sin atención $O(N^2)$** y sin llamadas a modelos externos. El Córtex es recurrente (GRU).
- **Sin tokenizadores ni pesos pre-entrenados:** todo entra y sale como bytes crudos (`u8`) y se aprende desde cero.
- **Sin respuestas escritas a mano:** toda salida se genera byte a byte desde lo aprendido.

Dos partes que aprenden a la vez:

1. **Tablas de contexto en la CPU** (11.2 GiB en los cerebros nuevos; 8.2 en los anteriores): qué byte sigue a los últimos 1, 2, 4, 7, 12, 24 y 48 bytes, a las dos palabras anteriores, a la palabra más rara de la pregunta y a cada palabra de la pregunta (puente). Aprenden por **conteo exacto**.
2. **Córtex Latente en la GPU:** 3 capas GRU de 512 con conexiones residuales y LayerNorm (5.26 M parámetros). En cada paso lee el byte anterior y un resumen de lo que predicen las tablas, y combina su propia salida con las distribuciones de las tablas mediante compuertas aprendidas. Se entrena por **BPTT truncado** (64 pasos) con AdamW; es el único sitio del proyecto con retropropagación.

## Documentación

| Documento | Contenido |
| :--- | :--- |
| [docs/DISENO_CORTEX.md](docs/DISENO_CORTEX.md) | **Diseño del Córtex**: dimensiones, memoria, velocidad estimada y medida, resultados. |
| [docs/COMANDOS.md](docs/COMANDOS.md) | **Todos los comandos y opciones**, recetas y archivos que se crean. |
| [docs/EXPLICACION.md](docs/EXPLICACION.md) | Cómo funcionan las tablas, el puente, la mezcla y la evaluación (escrito para V6: las partes del enjambre y del estado HDC ya no existen). |
| [docs/POTENCIAL.md](docs/POTENCIAL.md) | Potencial y fallas esperadas (escrito para V6). |
| [AGENTS.md](AGENTS.md) | Reglas del proyecto y contexto técnico para quien siga desarrollándolo. |

## Inicio rápido (Windows / PowerShell)

```powershell
.\logos descargar                                     # datasets (~2.4 GB, una vez)
.\entrenar_cortex_140mb.bat                           # Córtex + tablas, 140 MB (~15 min, NVIDIA)
.\target-gpu\release\logos.exe evaluar --semilla 1    # bits por byte en datos no vistos
.\target-gpu\release\logos.exe chat                   # conversar
```

Sin GPU: `.\logos entrenar --desde-cero --bytes 235000000 --semilla 1 --telemetria 20000000` entrena solo las tablas con la mezcla lineal (`entrenar_235mb.bat`). `logos.cmd` compila sin GPU; el Córtex necesita `cargo build --release --features gpu --target-dir target-gpu`. El chat y `evaluar` con Córtex corren en la CPU.

## Estado (noviembre de 2026)

- **Formato `LOGOS_C1`:** tablas, léxico, mezcla lineal y, si lo hay, el bloque del Córtex (pesos y estado de AdamW). Los cerebros V6 no se cargan.
- **Línea base, solo tablas + mezcla `confianza`** (20 MB, semilla 1): **1.577 / 1.818 BPB** (total / respuestas); generación voraz: cierre 36 %, idioma 84 %, F1 0.054. En V6, con el estado HDC y el enjambre: 1.570 / 1.772. Sin el enjambre la CPU es 6 veces más rápida (~250 000 B/s con 8 lectores).
- **Córtex:** a 20 MB, 1.338–1.342 / 1.549–1.561 BPB. **A 235 MB, 1.122 / 1.365** (V6: 1.430 / 1.698), en 23 minutos con una RTX 3070. Las respuestas salen en el idioma correcto (91 %), pero solo un 34 % termina sola y todavía no responden a la pregunta. Con 140 MB, el chat vuelve a ser el 64 % de la mezcla: el BPB en respuestas es el mismo (1.369) y el 97 % de las respuestas termina sola, así que **la receta por defecto es de 140 MB**. Detalles en [docs/DISENO_CORTEX.md](docs/DISENO_CORTEX.md#9-resultados).

## Datasets

Se configuran en [`datasets.json`](datasets.json) (`max_vueltas`, `max_mb` y `peso` por dataset). `logos estado --detalles` muestra cuántos MB da cada uno en una sesión.

| Grupo | Datasets | MB por sesión |
| :--- | :--- | ---: |
| Chat en español | alpaca-es, alpaca-gpt4-es, evol-instruct-es, sharegpt-es | 192 |
| Chat multilingüe | oasst1 | 46 |
| Chat en inglés | slimorca-en (tope de 250 de 986), dolly-en | 263 |
| Código | magicoder-oss (varios lenguajes), humaneval-rust, rust-explicado | 157 |
| Cuentos | tinystories-train (tope de 60), tinystories-valid | 82 |

En total 760 MB de texto, el 89 % de diálogo `P:/R:`. Las muestras de conversación admiten preguntas de hasta 2 000 bytes y respuestas de hasta 4 000. El cerebro de 760 MB (`cx760.bin`, Fase 3) no supera al de 140 MB en el chat en español; ver `docs/DISENO_CORTEX.md`.

## Código

| Archivo | Rol |
| :--- | :--- |
| [`src/main.rs`](src/main.rs) | Comandos en español y tests. |
| [`src/datasets.rs`](src/datasets.rs) | Registro, descarga con `hf-hub`, lectura en streaming, deduplicación y protocolo de bytes. |
| [`src/memory.rs`](src/memory.rs) | Tablas, léxico, puente, estado del flujo, mezcla lineal y checkpoint. |
| [`src/context_tables.rs`](src/context_tables.rs) | Tablas de contexto densas y dispersas, admisión TinyLFU y listas de cambios. |
| [`src/trainer.rs`](src/trainer.rs) | Entrenamiento de las tablas (secuencial y en paralelo), evaluación y generación. |
| [`src/cortex.rs`](src/cortex.rs) | Parámetros del Córtex, inicialización determinista, entradas desde las tablas y paso en CPU. |
| [`src/cortex_gpu.rs`](src/cortex_gpu.rs), [`src/cortex_kernels.cu`](src/cortex_kernels.cu) | Forward, backward y AdamW en la GPU (cuBLAS + kernels NVRTC). |
| [`src/cortex_train.rs`](src/cortex_train.rs) | Bucle de entrenamiento: ventanas en la CPU solapadas con la GPU. |

## Requisitos

- Rust ≥ 1.85 (edición 2024).
- **~14 GB de RAM** para entrenar o conversar (las tablas ocupan 11.2 GiB; 8.2 en los cerebros anteriores).
- Disco: ~3.8 GB para los datasets, más **~24 GB** para el cerebro (~12 GB, más otro tanto temporal al guardar).
- **Córtex:** GPU NVIDIA con CUDA 12–13 (probado en una RTX 3070 de 8 GB; usa ~1 GB de VRAM).

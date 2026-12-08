# Comandos de Logos-Cortex

Todos los comandos se escriben en **PowerShell** dentro de la carpeta del proyecto (`E:\Project-Logos-Cortex`). `.\logos` es el lanzador [`logos.cmd`](../logos.cmd): compila en modo `--release` (CPU) si hace falta y ejecuta. Para entrenar el Córtex en GPU NVIDIA se usa el binario compilado con `--features gpu` (`.\target-gpu\release\logos.exe`).

---

## 1. Receta principal (`CRT3 26.8M` en 2 fases + tablas `11.2 GiB`)

El cerebro principal por defecto vive en `checkpoints\logos_brain.bin` (`CRT3` `4×1024`, `26.8M` parámetros + `11.2 GiB` de tablas TinyLFU).

```powershell
# Compilar con soporte GPU (CUDA 12-13)
cargo build --release --features gpu --target-dir target-gpu

# (Una vez) Tablas completas de 11.2 GiB en CPU si no existe un cerebro base con tablas
.\logos entrenar --desde-cero --bytes 760000000 --semilla 1 --telemetria 50000000 --cerebro checkpoints\tablas_760mb.bin

# Fase 1: Pre-entrenar Córtex puro CRT3 26.8M (760 MB, 100 % GPU, ~0.36 GiB en disco)
.\target-gpu\release\logos.exe entrenar --cortex --desde-cero --capas 4 --dim 1024 --tablas-mb 0 `
  --bytes 760000000 --lr 0.0008 --warmup 600 --semilla 1 --telemetria 50000000 `
  --cerebro checkpoints\crt3_26m_puro_760mb.bin

# Fase 2: Acoplar con injerto residual zero-init (g_k=0.03) hacia el cerebro principal y calibrar 30 MB
.\target-gpu\release\logos.exe acoplar --cerebro checkpoints\tablas_760mb.bin `
  --cortex-de checkpoints\crt3_26m_puro_760mb.bin --salida checkpoints\logos_brain.bin
.\target-gpu\release\logos.exe entrenar --cortex --bytes 30000000 --lr 0.0002 --warmup 300 `
  --aux 0.1 --abandono 0.30 --semilla 1 --cerebro checkpoints\logos_brain.bin

# Evaluar y conversar
.\logos evaluar --semilla 1 --guia 2
.\logos chat
```

- **Memoria y disco:** con tablas completas usa **~14 GB de RAM** y escribe `checkpoints\logos_brain.bin` (**~11.27 GiB**, más copia `.tmp` al guardar). En modo Córtex puro (`--tablas-mb 0`) usa **< 2 GB de RAM** y **~0.36 GiB** en disco (~1.9 GiB de VRAM en RTX 3070).
- `--semilla 1` garantiza resultados reproducibles y comparables con la documentación.
- **Ctrl+C** guarda y sale. Para reanudar una sesión interrumpida, repite el comando **sin** `--desde-cero`.
- Para un entrenamiento rápido de prueba (`CRT2` 5.26M, 140 MB, ~15 min en RTX 3070) sigue disponible [`entrenar_cortex_140mb.bat`](../entrenar_cortex_140mb.bat).

---

## 2. Todos los comandos

| Comando | Qué hace |
| :--- | :--- |
| `.\logos ayuda` | Muestra la ayuda completa con todas las opciones. |
| `.\logos descargar` | Descarga los datasets activos de [`datasets.json`](../datasets.json) a la caché de Hugging Face (`~\.cache\huggingface\hub`, ~3.8 GB la primera vez). |
| `.\logos entrenar` | Entrena tablas en CPU o Córtex + tablas en GPU (`--cortex`). Para con Ctrl+C, `--minutos N` o `--bytes N`. Guarda cada 10 minutos y al salir. |
| `.\logos acoplar` | Injerta el Córtex (`CRT2`/`CRT3`) de `--cortex-de` sobre las tablas completas de `--cerebro` y guarda en `--salida` sin duplicar RAM. Si el Córtex es puro (`--tablas-mb 0`), aplica plegado constante e inicialización residual *zero-init* (`g_k = 0.03`). |
| `.\logos evaluar` | Mide BPB y argmax en muestras reservadas nunca entrenadas (1 de cada 50), ablación (incluida la cabeza propia sin tablas), ocupación de tablas, cierre `0x03` y métricas de generación (`voraz`, `voraz+guía` si `--guia > 0`, y muestreo). No modifica el cerebro. |
| `.\logos diagnosticar` | Con Córtex: mide dependencia pregunta→respuesta por tramo, compuertas medias `g_k`, falsos finales y efecto de `--guia`. |
| `.\logos medir` | Mide la velocidad (µs por byte de cada fase) con un cerebro nuevo. No toca el guardado. |
| `.\logos chat` | Conversación interactiva byte a byte con freno anti-bucles (1–4 B + 12 B). Soporta `/continuar <texto>` y `salir`. |
| `.\logos preguntar "texto"` | Responde una sola pregunta y sale (admite `--memoria "<contexto>"`). |
| `.\logos continuar "texto"` | Continúa un texto libre (cuento, código) sin protocolo pregunta/respuesta. |
| `.\logos estado` | Inspección O(1) del cerebro guardado (formato `CRT2`/`CRT3`, capas, dim, parámetros, paso de AdamW), datasets y progreso. Con `--detalles` lista los MB por sesión de cada dataset. |

---

## 3. Opciones principales

| Opción | Para qué comandos | Qué hace |
| :--- | :--- | :--- |
| `--grupo <nombre>` | descargar, entrenar, evaluar | Filtra por grupo: `chat`, `codigo` o `cuentos`. |
| `--solo <nombre>` | descargar, entrenar, evaluar | Usa solo ese dataset (p. ej. `alpaca-es`). |
| `--archivo <ruta>` | entrenar, evaluar | Usa un archivo local en lugar de `datasets.json`. |
| `--formato <formato>` | con `--archivo` | Formato del archivo local (`.json` → `instrucciones_json`, `.jsonl` → `jsonl_texto`, otro → `texto`). |
| `--minutos <N>` / `--bytes <N>` | entrenar | Límite de duración o bytes de la sesión (reparte los datasets con `max_vueltas` a lo largo de la sesión). |
| `--desde-cero` | entrenar | Crea un cerebro nuevo ignorando el checkpoint y el progreso previos. |
| `--guardar-cada <min>` | entrenar | Minutos entre guardados automáticos (por defecto 10). |
| `--telemetria <bytes>` | entrenar | Bytes entre informes en consola (por defecto 20 000; recomendado `20000000` o `50000000`). |
| `--hilos <N>` | entrenar (solo tablas) | Lectores paralelos en CPU (por defecto núcleos físicos; `1` = secuencial). |
| `--ronda-bytes <N>` / `--ronda <KB>` | entrenar (solo tablas) | Bytes por lector antes de fusionar (por defecto 2048 B; `--ronda <KB>` usa muestras enteras). |
| `--semilla <N>` | entrenar, evaluar, chat | Semilla determinista (pesos, abandono de tablas y muestreo sin crate `rand`). |
| `--mezcla <modo>` / `--mezcla-lr <x>` | entrenar (cerebro nuevo) | Mezcla lineal de tablas: `confianza` (defecto), `orden`, `unica` o `fija`; LR por defecto `0.005`. |
| `--cortex` | entrenar (GPU) | Activa el Córtex Latente en GPU: `--capas N` (3; `4` en `CRT3`), `--dim N` (512; `1024` en `CRT3`), `--tablas-mb N` (`0` = Córtex puro, omitido = `11.2 GiB`), `--flujos N` (512), `--micro N` (128), `--ventana N` (64), `--lr x` (`0.002`; `0.0008` en `CRT3` `4×1024`), `--warmup N` (escala proporcional a `--dim` si se omite), `--aux x` (peso de cabeza propia, `0`), `--abandono x` (`0.15`), `--sin-tf32`, `--q-capas N` (`1`), `--peso-pregunta y` (`0.25`), `--peso-respuesta x` / `--tramo-respuesta N` (`1` y `64`). |
| `--cortex-de <ruta>` | acoplar, evaluar, chat, preguntar | Carga el bloque Córtex (`CRT2`/`CRT3`) desde otro checkpoint en O(1) sobre las tablas de `--cerebro`. |
| `--salida <ruta>` | acoplar | Ruta del checkpoint fusionado de salida. |
| `--memoria <texto>` | preguntar | Inyecta contexto externo con protocolo `[MEMORIA] <texto> [PREGUNTA] <q> [RESPUESTA] `. |
| `--temp <x>`, `--temperatura <x>` | chat, preguntar, continuar | `0` = voraz (defecto); `> 0` = muestreo determinista por temperatura (p. ej. `0.6`). |
| `--top-p <p>` | chat, preguntar, continuar, evaluar | Corte núcleo en `(0, 1]` con `--temp > 0` (por defecto `1.0` = apagado; p. ej. `0.9`). |
| `--min-p <p>` | chat, preguntar, continuar, evaluar | Umbral mínimo relativo al mejor byte en `[0, 1]` con `--temp > 0` (por defecto `0.0`; p. ej. `0.05`). |
| `--guia <α>` | chat, preguntar, evaluar | Guía por contraste con la pregunta (`2` por defecto en `chat`/`preguntar`, `0` en `evaluar`). Se combina con `--plausibilidad x` (`0.05` por defecto), `--guia-corta`, `--releer N` e `--inhibir x`. |
| `--largo <N>`, `--max-bytes <N>` | chat, preguntar, continuar, evaluar | Bytes máximos de respuesta (`chat`/`preguntar`: 2000; `continuar`/`evaluar`: 400). |
| `--muestras <N>` | evaluar, diagnosticar | Muestras reservadas por dataset (por defecto 30). |
| `--reserva-limites P,R` / `--reserva-filtro P,R` / `--reserva-comun P,R` | evaluar, diagnosticar | Compatibilidad de división de reserva con cerebros anteriores a Fase 2 (`600,2000`). |
| `--apagar <a,b>` | evaluar, chat, preguntar, continuar | Apaga componentes en la mezcla lineal de tablas (`1B..48B`, `puente`, `pal2`, `palP`, etc.). |
| `--detalles` | chat, preguntar, estado | Muestra palabras clave reconocidas (o MB por sesión en `estado`). |
| `--ejecutar-rust` | chat, preguntar | Compila y ejecuta bloques ```` ```rust ```` con `fn main` en `generado\` (apagado por defecto por seguridad). |
| `--cerebro <ruta>` | todos | Ruta del checkpoint (por defecto `checkpoints\logos_brain.bin`). |
| `--datasets <ruta>` | todos | Registro de datasets (por defecto `datasets.json`). |

---

## 4. Recetas rápidas

**Conversar con muestreo controlado y freno anti-bucles**

```powershell
.\logos chat --temp 0.6 --min-p 0.05 --top-p 0.9
```

**Preguntar con memoria externa (`[MEMORIA]`)**

```powershell
.\logos preguntar "¿Cuál es el puerto?" --memoria "El servicio escucha en el puerto 8080 con TLS." --detalles
```

**Evaluar otro checkpoint sin tocar el principal**

```powershell
.\logos evaluar --semilla 1 --guia 2 --cerebro checkpoints\logos_brain_crt2_5m.bin
```

**Entrenar con un archivo local propio**

```powershell
.\logos entrenar --archivo datos\mis_textos.txt --formato texto --minutos 30 --cerebro checkpoints\propio.bin
```

Formatos soportados: `instrucciones_json`, `instrucciones_jsonl`, `explicacion_codigo_json`, `humaneval_jsonl`, `cuentos_endoftext`, `texto`, `jsonl_texto`.

---

## 5. Archivos que crea

| Ruta | Qué es |
| :--- | :--- |
| `checkpoints\logos_brain.bin` | Cerebro principal (`LOGOS_C1` + `CRT3` `4×1024`, ~11.27 GiB). |
| `checkpoints\crt3_26m_puro_760mb.bin` | Córtex puro Fase 1 (`--tablas-mb 0`, ~0.36 GiB). |
| `checkpoints\logos_brain_crt2_5m.bin` | Respaldo del cerebro anterior `CRT2` (`3×512`, ~11.03 GiB). |
| `checkpoints\progreso.json` | Muestras consumidas por dataset del cerebro principal (para reanudar). |
| `checkpoints\logos_progress.log` | Registro de informes de entrenamiento del cerebro principal. |
| `generado\` | Programas Rust compilados cuando se usa `--ejecutar-rust`. |

---

## 6. Desarrollo y verificación

```powershell
cargo test                                                        # 37 tests CPU (0 warnings)
cargo test --features gpu --target-dir target-gpu                 # 41 tests GPU (incluye gradientes finitos f16/CRT3)
cargo build --release                                             # binario CPU optimizado
cargo build --release --features gpu --target-dir target-gpu      # binario GPU optimizado
.\logos medir                                                     # velocidad por fase en CPU
```

Cada cambio al modelo se mide con `evaluar` antes y después (ver [AGENTS.md](../AGENTS.md)).



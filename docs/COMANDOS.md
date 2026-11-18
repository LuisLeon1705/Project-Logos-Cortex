# Comandos de Logos-Cortex

Todos los comandos se escriben en **PowerShell** dentro de la carpeta del proyecto (`E:\Project-Logos-Cortex`). `.\logos` es el lanzador [`logos.cmd`](../logos.cmd): compila en modo release si hace falta y ejecuta. Equivale a `cargo run --release -- <comando>`.

---

## 1. Receta para entrenar el cerebro completo (lo de mañana)

**Con el Córtex (GPU NVIDIA):** doble clic en `entrenar_cortex_140mb.bat`. Compila con la feature `gpu`, entrena con 140 MB el Córtex Latente en la GPU y las tablas en la CPU, y deja la evaluación en `checkpoints\evaluacion_cortex_140mb.txt`. Son 140 MB y no 235 porque los datasets de chat dan una sola vuelta (89 MB): con 235, TinyStories ocupa dos tercios de la mezcla y solo el 34 % de las respuestas termina sola; con 140, el 97 %, con el mismo BPB en respuestas (ver DISENO_CORTEX.md, sección 9). Unos 15 minutos con una RTX 3070. Equivale a:

```powershell
cargo build --release --features gpu --target-dir target-gpu
.\target-gpu\release\logos.exe entrenar --cortex --desde-cero --bytes 140000000 --semilla 1 --telemetria 20000000
.\target-gpu\release\logos.exe evaluar --semilla 1
```

**Solo tablas (sin GPU):** doble clic en `entrenar_235mb.bat`. Entrena desde cero las tablas con la mezcla lineal, evalúa y guarda la evaluación en `checkpoints\evaluacion_235mb.txt`. Si ya hay un cerebro, pregunta antes de sustituirlo. Hace exactamente lo mismo que los comandos de abajo.

```powershell
.\logos entrenar --desde-cero --bytes 235000000 --semilla 1 --telemetria 20000000
.\logos evaluar --semilla 1
```

- Solo tablas: unos 250 000 bytes/s con 8 lectores (20 MB en 1.3 min). Con el Córtex: unos 175 000 bytes/s con una RTX 3070.
- Usa **unos 9 GB de RAM** y escribe `checkpoints\logos_brain.bin` (**~8.7 GB**) cada 10 minutos y al terminar. Al guardar necesita otros ~8.7 GB libres de forma temporal (escribe un `.tmp` y luego lo renombra).
- `--semilla 1` hace que el resultado sea reproducible y comparable con las cifras de la documentación.
- `--telemetria 20000000` imprime un informe cada 20 MB. El valor por defecto (20 000 bytes) llena la pantalla.
- **Ctrl+C** guarda y sale. Para continuar, repite el comando **sin** `--desde-cero`: retoma el cerebro guardado y el progreso de cada dataset.

Si prefieres limitar por tiempo en vez de por bytes:

```powershell
.\logos entrenar --desde-cero --minutos 180 --semilla 1 --telemetria 20000000
```

Para seguir entrenando un cerebro que ya existe (más datos, otra sesión):

```powershell
.\logos entrenar --bytes 500000000 --telemetria 20000000
```

---

## 2. Todos los comandos

| Comando | Qué hace |
| :--- | :--- |
| `.\logos ayuda` | Muestra la ayuda con todas las opciones. |
| `.\logos descargar` | Descarga los datasets activos de [`datasets.json`](../datasets.json) a la caché de Hugging Face (`~\.cache\huggingface\hub`, ~2.4 GB la primera vez). Si alguno falla, lo dice. |
| `.\logos entrenar` | Entrena con los datasets descargados. Para con Ctrl+C, `--minutos N` o `--bytes N`. Guarda cada 10 minutos y al salir. |
| `.\logos evaluar` | Mide bits por byte (BPB) en muestras reservadas que nunca se entrenan (1 de cada 50), por dataset, con ablación por componente, ocupación de las tablas y deflate -9 como referencia. Después responde las preguntas reservadas y mide las respuestas (cómo terminan, idioma, palabras en común con la real, repeticiones). No modifica el cerebro. |
| `.\logos medir` | Mide la velocidad (µs por byte de cada fase) con un cerebro nuevo. No toca el guardado. |
| `.\logos chat` | Conversación interactiva. Escribe `/continuar <texto>` para continuar un texto libre y `salir` para terminar. |
| `.\logos preguntar "texto"` | Hace una sola pregunta y sale. |
| `.\logos continuar "texto"` | Continúa un texto libre (cuento, código) sin el formato pregunta/respuesta. |
| `.\logos estado` | Muestra el cerebro guardado, los datasets descargados y cuántas muestras se leyeron de cada uno. Con `--detalles`, además, los MB de entrenamiento que da cada dataset en una sesión (con `max_vueltas` y `max_mb`). |

---

## 3. Todas las opciones

| Opción | Para qué comandos | Qué hace |
| :--- | :--- | :--- |
| `--grupo <nombre>` | descargar, entrenar, evaluar | Solo los datasets de ese grupo: `chat`, `codigo` o `cuentos`. |
| `--solo <nombre>` | descargar, entrenar, evaluar | Solo el dataset con ese nombre (por ejemplo `alpaca-es`). |
| `--archivo <ruta>` | entrenar, evaluar | Usa un archivo local en vez de `datasets.json`. |
| `--formato <formato>` | con `--archivo` | Formato del archivo local. Por defecto según la extensión: `.json` → `instrucciones_json`, `.jsonl` → `jsonl_texto`, otra → `texto`. |
| `--minutos <N>` | entrenar | Entrena N minutos y para. |
| `--bytes <N>` | entrenar | Entrena N bytes y para. Los datasets con límite de vueltas reparten sus bytes a lo largo de la sesión. |
| `--desde-cero` | entrenar | Empieza un cerebro nuevo: ignora el guardado y el progreso (los sobrescribe). |
| `--guardar-cada <min>` | entrenar | Minutos entre guardados automáticos (por defecto 10). |
| `--telemetria <bytes>` | entrenar | Bytes entre informes (por defecto 20 000; recomendado 20 000 000). |
| `--hilos <N>` | entrenar | Lectores en paralelo (por defecto: núcleos físicos, 8 en un 5800X). `1` = entrenamiento secuencial. |
| `--ronda <KB>` | entrenar | Modo anterior: cada lector lee muestras enteras hasta unos KB antes de juntar lo aprendido (antes, 16 por defecto). |
| `--semilla <N>` | entrenar, evaluar | Semilla fija: pesos iniciales del Córtex, abandono de tablas y muestreo. Sin Córtex, el entrenamiento ya es determinista. |
| `--mezcla <modo>` | entrenar (cerebro nuevo) | Cómo se combinan los componentes en la mezcla lineal: `confianza` (por defecto), `orden`, `unica` o `fija`. Un cerebro ya entrenado conserva el modo con que se creó. Ver [EXPLICACION.md](EXPLICACION.md#7-la-mezcla-aprendida). |
| `--mezcla-lr <x>` | entrenar (cerebro nuevo) | Tasa de aprendizaje de la mezcla (por defecto 0.005). |
| `--muestras <N>` | evaluar | Muestras reservadas por dataset (por defecto 30). |
| `--largo <N>` | chat, preguntar, continuar | Bytes máximos de respuesta (chat/preguntar 2 000, continuar y evaluar 400). Termina antes si el modelo emite su fin de turno o empieza otro (` R: ` o ` P: `). |
| `--apagar <a,b>` | evaluar, chat, preguntar, continuar | Apaga componentes al predecir, para medir cuánto aportan (nombres: 1B, 2B, 4B, 7B, 12B, 24B, 48B, puente, sintaxis, habituacion, pal2, palP). Afecta a la mezcla lineal, no al Córtex. |
| `--cortex` | entrenar | Entrena el Córtex Latente en la GPU junto con las tablas (binario compilado con `--features gpu`). `--flujos N` flujos (512), `--micro N` flujos por paso de AdamW (128: 4 pasos por ventana), `--ventana N` pasos de BPTT (64), `--lr x` (0.002, con calentamiento de 200 pasos y bajada lineal al 10 % si hay límite), `--aux x` peso de la pérdida de la cabeza propia del Córtex (0), `--abandono x` probabilidad de ocultarle las tablas de 24/48 B en un paso (0.15), `--sin-tf32` GEMM en FP32, `--q-capas N` capas que reciben el vector de la pregunta (1), `--peso-pregunta y` peso de la pérdida en los bytes de la pregunta (0.25), `--peso-respuesta x --tramo-respuesta N` peso de los primeros N bytes de cada respuesta (1 y 64). |
| `--ronda-bytes <N>` | entrenar | Bytes que lee cada lector antes de fusionar (**por defecto 2048**); continúa su muestra en la ronda siguiente. Con muchos lectores (`--hilos 256 --ronda-bytes 64`) emula el entrenamiento sincronizado de la GPU. |
| `--guia <α>` | chat, preguntar, evaluar | Con Córtex: guía por contraste con la pregunta en los 3 primeros bytes de cada palabra (α, α/2, α/4). Por defecto 2 en chat y preguntar, 0 en evaluar. |
| `--max-bytes <N>` | chat, preguntar, continuar, evaluar | Igual que `--largo`. |
| `--temperatura <x>` | chat, preguntar, continuar | 0 (por defecto) = siempre el byte más probable. Mayor que 0 = elige al azar, de forma determinista, según la probabilidad. Valores útiles: 0.5–0.8; desde ~1.5 sale texto roto. |
| `--detalles` | chat, preguntar | Muestra qué palabras de la pregunta reconoció y cuánto pesa cada una. |
| `--cerebro <ruta>` | todos | Archivo del cerebro (por defecto `checkpoints\logos_brain.bin`). Su progreso se guarda al lado como `<nombre>.progreso.json`. |
| `--datasets <ruta>` | todos | Registro de datasets (por defecto `datasets.json`). |

---

## 4. Recetas

**Primera vez en una máquina nueva**

```powershell
.\logos descargar
.\logos entrenar --desde-cero --bytes 235000000 --semilla 1 --telemetria 20000000
.\logos evaluar --semilla 1
.\logos chat
```

**Prueba rápida de que todo funciona (1–2 minutos)**

```powershell
.\logos entrenar --desde-cero --bytes 2000000 --semilla 1 --cerebro checkpoints\prueba.bin
.\logos evaluar --semilla 1 --cerebro checkpoints\prueba.bin
```

**Comparar un cambio de código contra la referencia**

```powershell
.\logos evaluar --semilla 1 --muestras 30 --cerebro checkpoints\referencia_2mb.bin
```

Para cambios que afecten a la escala, compara también con 20 MB (unos 13 minutos):

```powershell
.\logos entrenar --desde-cero --bytes 20000000 --semilla 1 --cerebro checkpoints\prueba_20mb.bin
.\logos evaluar --semilla 1 --cerebro checkpoints\prueba_20mb.bin
```

**Entrenar solo con un tipo de datos**

```powershell
.\logos entrenar --grupo chat --minutos 60
.\logos entrenar --solo alpaca-es --bytes 20000000
```

**Entrenar con un archivo propio**

```powershell
.\logos entrenar --archivo C:\datos\mis_textos.txt --formato texto --minutos 30
```

Formatos: `instrucciones_json`, `explicacion_codigo_json`, `humaneval_jsonl`, `cuentos_endoftext`, `texto` (párrafos separados por línea en blanco), `jsonl_texto` (JSONL con campo `text`, `story` o `content`).

**Preguntar mostrando qué palabras reconoció**

```powershell
.\logos preguntar "¿Qué es la fotosíntesis?" --detalles
.\logos continuar "Once upon a time" --largo 300
```

---

## 5. Archivos que crea

| Ruta | Qué es |
| :--- | :--- |
| `checkpoints\logos_brain.bin` | El cerebro (formato `LOGOS_V6`, ~8.7 GB). |
| `checkpoints\evaluacion_235mb.txt` | La evaluación que deja `entrenar_235mb.bat`. |
| `checkpoints\progreso.json` | Cuántas muestras se leyeron de cada dataset (para continuar). |
| `checkpoints\logos_progress.log` | Registro de los informes de entrenamiento. |
| `checkpoints\referencia_2mb.bin` | Cerebro de 2 MB con semilla 1 para comparar cambios (1.906 BPB). |
| `generado\` | Programas Rust que el chat intenta compilar cuando su respuesta contiene `fn main`. |

Los cerebros de formatos antiguos (`logos_brain_v4_235mb.bin`, `logos_brain_v5a_235mb.bin`, `logos_brain_v5b_235mb.bin`) **ya no se pueden cargar** con esta versión. Se conservan solo como registro y se pueden borrar para liberar ~1.2 GB.

---

## 6. Desarrollo

```powershell
cargo build --release          # compila
cargo test --release           # 12 tests (tablas dispersas, admisión, fusión, checkpoint, puente...)
.\logos medir                  # velocidad por fase
```

Cada cambio al modelo se mide con `evaluar` antes y después (ver [AGENTS.md](../AGENTS.md)).

### Guía y reservas (Fase 3)

- `--plausibilidad x`: la guía (`--guia`) solo actúa sobre los bytes con al menos `x` veces la probabilidad del mejor. Por defecto 0.05; 0 la quita.
- `--reserva-limites P,R` (`evaluar`, `diagnosticar`): mide con las muestras reservadas que tenía un cerebro entrenado con preguntas de hasta P bytes y respuestas de hasta R. Para los cerebros anteriores a la Fase 2, `600,2000`.
- `--reserva-filtro P,R`: la reserva actual, solo con las muestras que caben en P,R; sirve para comparar un cerebro nuevo con uno medido con `--reserva-limites P,R`.
- `--reserva-comun P,R`: solo las muestras reservadas con los dos límites (suele haber muy pocas).


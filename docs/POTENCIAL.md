# Potencial, usos y fallas esperadas

> **Logos-Cortex:** este documento se escribió para Project-Logos V6. Las tablas, el puente, el modelo de palabras, la mezcla y la evaluación siguen igual; el enjambre caótico, el estado HDC de 8192 dimensiones, los nodos conceptuales, las fuerzas vitales y la GPU densa ya no existen. Los sustituye el Córtex Latente: ver [DISENO_CORTEX.md](DISENO_CORTEX.md).

Una valoración honesta de qué puede llegar a ser Project-Logos, para qué sirve hoy y qué va a fallar, con el porqué de cada cosa.

---

## 1. Qué es realmente (para poner expectativas)

Project-Logos es un **modelo estadístico de contexto**: aprende qué bytes siguen a qué contextos y mezcla esas predicciones. Es pariente de los compresores PPM/PAQ y de los modelos de n-gramas, con un estado hiperdimensional, un enjambre caótico y un puente palabra → respuesta añadidos.

Lo que esto implica:

- **Sí puede:** reproducir con mucha fidelidad el estilo, el vocabulario y las estructuras frecuentes de lo que leyó, y recombinar fragmentos según las palabras de la pregunta.
- **No puede:** razonar, seguir una instrucción nueva, mantener un tema más allá de unas decenas de bytes ni saber si algo es verdad. No tiene ningún mecanismo para eso. No es un defecto de entrenamiento que se arregle con más datos: es la arquitectura.

Comparado con un LLM pequeño entrenado con los mismos datos, Logos predice peor el siguiente byte en texto nuevo y no generaliza a conceptos. A cambio, aprende en una sola pasada, en CPU, sin backpropagation, y todo lo que sabe se puede inspeccionar: son conteos.

---

## 2. Potencial

### Lo que ya tiene a favor (medido)

- **Aprende rápido con pocos datos.** Con 20 MB llega a 1.57 bits por byte y con 235 MB a 1.50 en texto que nunca vio, frente a 4.2 de deflate. Un compresor de mezcla de contextos clásico se mueve en ese mismo orden en texto parecido.
- **Escala con los datos, por fin.** Con las tablas dispersas pasa de 1.906 BPB (2 MB) a 1.568 (20 MB) y 1.432 (235 MB). Antes empeoraba al crecer.
- **Aprende en línea.** No hay separación entre entrenar y usar: cada byte leído actualiza el modelo al momento. Ningún LLM hace esto de forma barata.
- **Todo en CPU**, con ~9 GB de RAM, a 25 000–35 000 bytes/s en un Ryzen de 8 núcleos.
- **Interpretable.** Se puede preguntar "¿qué vino después de este contexto y cuántas veces?" y obtener la respuesta exacta.
- **Determinista y reproducible** con `--semilla`.

### Hacia dónde puede crecer

1. **Compresor de propósito específico.** Si se añade un codificador aritmético, el modelo ya es un compresor: 1.57 BPB frente a 4.2 de deflate en el tipo de texto con el que se entrenó. Es el uso más directo y medible.
2. **Más capacidad.** Con 235 MB y 4 GiB, las tablas de 24 y 48 bytes se llenaban al 100 % y el puente al 98 %. Ahora son 8.2 GiB, repartidos hacia los órdenes largos; la máquina tiene 48 GB, así que aún se puede subir más si vuelven a llenarse.
3. **Aprender durante el chat.** Activar el aprendizaje mientras conversa: el modelo se adaptaría al vocabulario y estilo de cada usuario sin reentrenar.
4. **Más etapas de mezcla.** Lo estándar en PAQ: un segundo mezclador o una corrección final de probabilidades (SSE/APM). Normalmente vale 3–8 % más.
5. **Más y mejores datos en español.** Ahora la mayoría es inglés (oasst1, TinyStories) y hay muy poco código Rust (0.6 MB).
6. **GPU.** Hay un prototipo verificado (`logos medir-gpu`, feature `gpu`): calcula lo mismo que la CPU y, con 256–4 096 flujos a la vez, entrenaría unas 3 veces más rápido (~105 000–125 000 B/s). Pero entrenar con tantos flujos empeora el modelo: con 256, +0.10 BPB y solo el 10 % de las respuestas terminan solas. Antes de usarla hay que conseguir que entrenar con muchos flujos no pierda calidad. Los tensor cores apenas ayudan (1–5 %): el cuello de botella es el ancho de banda de memoria, no las multiplicaciones de matrices.

---

## 3. Usos realistas

| Uso | ¿Encaja? | Por qué |
| :-- | :-- | :-- |
| **Compresión de texto de un dominio** (logs, documentos de una empresa, chats) | **Sí, el mejor** | Es exactamente lo que optimiza: bits por byte. Falta el codificador aritmético. |
| **Autocompletado** de frases y plantillas repetitivas (correos tipo, formularios, código con mucha estructura) | Sí | Los contextos largos y exactos predicen muy bien lo que se repite. |
| **Detección de anomalías** en logs o texto | Sí | Los bits por byte de cada línea dicen lo "rara" que es respecto a lo aprendido. Una línea con muchos bits es inusual. |
| **Identificar idioma, estilo o fuente** de un texto | Sí | Comparar los BPB de varios cerebros, uno por estilo, sobre el mismo texto. |
| **Generar texto con el estilo** de un corpus (cuentos infantiles, frases de un dominio) | Parcial | Imita bien el estilo a nivel local; la coherencia global es pobre. |
| **Investigación y docencia** sobre aprendizaje sin backpropagation, mezcla de contextos y computación hiperdimensional | Sí | Código pequeño, medible y con ablaciones. |
| **Asistente conversacional** | **No** | Recombina fragmentos de respuestas parecidas; no entiende la pregunta. |
| **Responder preguntas de datos** | **No** | No distingue lo verdadero de lo frecuente y puede mezclar dos respuestas. |
| **Generar código Rust que compile** | **No** | Muy pocos datos de Rust y ningún modelo de la sintaxis más allá del equilibrio de llaves. |

---

## 4. Fallas que espero, y por qué

### En las respuestas

1. **Respuestas que empiezan bien y se desvían.** El contexto más largo es de 48 bytes y el puente solo mira 3 bytes de la respuesta más las palabras de la pregunta. Pasada una frase, nada mantiene el tema.
2. **Mezcla de idiomas.** Los datos son mitad inglés (TinyStories, oasst1) y mitad español (alpaca). Si un contexto corto es común a los dos idiomas, puede saltar de uno a otro. La mezcla `orden` lo reduce cuando hay coincidencia larga, pero no lo evita.
3. **Copiar texto de entrenamiento casi literal.** Con contextos exactos de 48 bytes y un límite de conteo alto, si un contexto apareció una o dos veces, la siguiente frase sale tal cual. Es memorización, no comprensión.
4. **Datos falsos dichos con seguridad.** El modelo sigue el camino más frecuente. Si dos respuestas comparten contexto, puede empezar una y acabar la otra ("La capital de Francia es Madrid").
5. **Preguntas con palabras no vistas o sinónimos.** El puente solo vota con palabras que vio en preguntas de entrenamiento. Con sinónimos o palabras nuevas da una respuesta genérica, guiada solo por las tablas de contexto.
6. **Bucles y repeticiones.** Hay una penalización por repetir el mismo byte tras el mismo contexto de 12 bytes, pero las repeticiones con contextos más largos pueden escaparse.
7. **Respuestas cortadas o demasiado largas.** El fin de respuesta (`0x03`) también se predice; si no aparece, la respuesta se corta en `--largo` bytes.
8. **Código que no compila.** Hay 0.6 MB de Rust en total; rust-explicado tiene solo 0.1 MB de texto real. Además, el chat mezcla código con texto.

### En el entrenamiento y la escala

9. **Las tablas se llenan.** Con 20 MB la tabla de 48 bytes está al 57 % y el puente al 46 %; con 235 MB, 24 y 48 bytes al 100 % y el puente al 98 %, y la admisión rechaza casi todo lo nuevo. Aún mejora (1.568 → 1.498 BPB), pero cada vez menos, y pierden los datasets pequeños: el código Rust empeoró de 2.21 a 2.61 BPB porque sus contextos se ven pocas veces y no superan a los de TinyStories. La solución es más presupuesto de RAM.
10. **TinyStories pesa mucho.** Con 2.2 GB, es casi todo lo que queda cuando los datasets pequeños terminan sus vueltas. Si se entrena mucho más de 235 MB, el modelo se irá pareciendo cada vez más a un generador de cuentos en inglés. Se ajusta con `peso` en `datasets.json`. Subir `max_vueltas` no es la solución: repetir datos empeora la evaluación (ver EXPLICACION.md, sección 10).
11. **Lento para datasets grandes.** A ~30 000 B/s, TinyStories completo tardaría ~20 horas. El enjambre de 10 cadenas y los 64 nodos se llevan el 90 % del tiempo y aportan poco a la predicción.
12. **Los lectores no ven sus propios cambios en la ronda.** Durante sus 16 KB cada lector predice con las tablas del principio de la ronda. Se esperaba un efecto pequeño; no se midió por separado.
13. **Checkpoints grandes.** 8.7 GB cada 10 minutos, más otros 8.7 GB temporales al guardar. En un disco lento, guardar tarda varios segundos.
14. **Cerebros incompatibles entre versiones.** Cada cambio de formato de las tablas (V4 → V5 → V6) obliga a entrenar desde cero.

### En la medición

15. **El BPB es algo optimista.** Se quitan las muestras duplicadas exactas, pero no las casi iguales. Alpaca tiene paráfrasis, TinyStories es muy formulaico, y las fuentes que se leen por streaming no se deduplican.
16. **30 muestras por dataset dan ruido** de ±0.02–0.05 BPB. Las diferencias más pequeñas no son concluyentes; para decidir, sube `--muestras`.
17. **BPB bajo no significa buenas respuestas.** Predecir bien el siguiente byte de un texto humano no es lo mismo que generar un texto con sentido. La métrica mide lo primero.

### Del diseño (lo que la especificación pedía y aporta poco)

18. **El enjambre caótico casi no cambia la predicción:** en la evaluación coincide con el byte de mayor potencial salvo en ±0.2 %. Cuesta ~45 µs por byte.
19. **El estado hiperdimensional y los nodos conceptuales aportan entre 0.02 y 0.06 BPB.** Es real pero pequeño frente a las tablas de contexto, que llevan casi todo el peso.
20. **La No-Drop Law no cubre las tablas.** Las divisiones a la mitad y las expulsiones de contextos descartan conteos. Lo que la especificación protege son los estados caóticos y los bytes candidatos, y eso sí se cumple.

---

## 5. Resumen

Hoy Project-Logos es un **buen modelo de contexto en CPU** que aprende en línea y supera con holgura a deflate en el texto que conoce. Su uso natural es la **compresión, el autocompletado y la detección de anomalías** en dominios concretos. Como **asistente conversacional** va a decepcionar siempre que se le pida entender, y eso no cambia con más entrenamiento: necesitaría otra arquitectura.

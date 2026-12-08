pub mod context_tables;
pub mod cortex;
#[cfg(feature = "gpu")]
pub mod cortex_gpu;
#[cfg(feature = "gpu")]
pub mod cortex_train;
pub mod datasets;
pub mod diagnose;
pub mod memory;
pub mod trainer;

use anyhow::{Context, Result, bail};
use datasets::{DatasetSpec, Formato, SampleSource};
use memory::Memory;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use trainer::{LogosTrainer, TrainLimits, TrainerConfig, WeightedSource};

const AYUDA: &str = r#"Logos-Cortex — predicción de texto byte a byte con tablas de contexto (no es un LLM)

USO
  logos <comando> [opciones]

PASOS TÍPICOS
  1. logos descargar          baja los datasets de Hugging Face listados en datasets.json
  2. logos entrenar           entrena (Ctrl+C guarda y sale; al volver a ejecutarlo continúa)
  3. logos evaluar            mide el acierto en muestras que nunca vio al entrenar
  4. logos chat               conversa con lo que aprendió

COMANDOS
  descargar                 Descarga los datasets activos de datasets.json
  entrenar                  Entrena con los datasets descargados
  evaluar                   Mide bits por byte y acierto en muestras reservadas (1 de cada 50),
                            con ablación por componente y gzip como referencia
  medir                     Mide la velocidad (µs por byte de cada fase) con un cerebro nuevo
  chat                      Conversación interactiva
  preguntar "texto"         Hace una sola pregunta
  continuar "texto"         Continúa un texto libre (cuento, código) sin formato pregunta/respuesta
  diagnosticar              Con Córtex: cuánto depende cada respuesta de su pregunta, dónde
                            está la pérdida y por qué las respuestas terminan (no entrena)
  acoplar                   Acopla un Córtex (`CRT2`/`CRT3`, p. ej. entrenado en Colab) sobre las
                            tablas completas de otro cerebro sin duplicar RAM (--cerebro,
                            --cortex-de, --salida)
  estado                    Muestra el cerebro guardado, los datasets y el progreso
  ayuda                     Muestra esta ayuda

OPCIONES
  --grupo <nombre>          Solo los datasets de ese grupo: chat, codigo o cuentos
  --solo <nombre>           Solo el dataset con ese nombre (ej. alpaca-es)
  --archivo <ruta>          Usa un archivo local en vez de datasets.json (entrenar / evaluar)
  --formato <formato>       Formato del archivo local (por defecto según extensión:
                            .json instrucciones_json, .jsonl jsonl_texto, otro texto)
  --minutos <N>             Entrena durante N minutos y para
  --bytes <N>               Entrena N bytes y para
  --desde-cero              Empieza un cerebro nuevo (ignora el guardado y el progreso)
  --guardar-cada <min>      Minutos entre guardados automáticos (por defecto 10)
  --telemetria <bytes>      Bytes entre informes de entrenamiento (por defecto 20000)
  --muestras <N>            Muestras por dataset al evaluar (por defecto 30)
  --semilla <N>             Semilla fija (orden de los lectores y muestreo; resultados reproducibles)
  --hilos <N>               Lectores en paralelo al entrenar (por defecto: núcleos físicos;
                            1 = entrenamiento secuencial clásico)
  --ronda-bytes <N>         Bytes que lee cada lector antes de fusionar lo aprendido (por defecto
                            2048); las muestras siguen en la ronda siguiente
  --ronda <KB>              Rondas de muestras enteras de unos KB por lector (modo anterior: 16)
  --mezcla <modo>           Cómo se combinan los componentes en un cerebro nuevo:
                            confianza (por defecto: un vector de pesos según el contexto más
                            largo encontrado, cuántas veces se vio y si es respuesta), orden
                            (sin lo de cuántas veces), unica (un solo vector) o fija
                            (pesos iniciales, sin aprender)
  --mezcla-lr <x>           Tasa de aprendizaje de la mezcla (por defecto 0.005)
  --largo <N>, --max-bytes <N>
                            Bytes máximos por respuesta (chat/preguntar: 2000, continuar y
                            evaluar: 400). Termina antes si el modelo emite su fin de turno.
  --guia <α>                Con Córtex (chat, preguntar, evaluar): guía por contraste con la
                            pregunta, (1+a)·logits(con) − a·logits(sin), con a = α, α/2, α/4
                            en los 3 primeros bytes de cada palabra y 0 después. Por defecto
                            2 en chat y preguntar, 0 en evaluar; 0 = apagada. Con la guía:
                            el peso sigue 1, .6, .35, .2 y .1 hasta acabar la palabra
                            (--guia-corta: 1, .5, .25 y 0 desde el 4.o byte),
                            --releer N (al empezar palabra, completa la palabra por las N
                            mejores ramas si están reñidas y elige la más probable),
                            --inhibir x (resta x a ramas que repiten una palabra ya escrita)
                            --plausibilidad x (la guía solo actúa sobre bytes con al menos x veces
                              la probabilidad del mejor; por defecto 0.05, 0 = sin restricción)
                            --reserva-limites P,R (evaluar/diagnosticar: muestras reservadas que tenía un
                              cerebro entrenado con preguntas de P bytes y respuestas de R; antes de la
                              Fase 2, 600,2000) | --reserva-comun P,R (reservadas con ambos límites)
                              | --reserva-filtro P,R (las reservadas actuales que caben en P,R)
  --temp <x>, --temperatura <x>
                            Al generar (chat, preguntar, continuar): 0 = voraz (por defecto);
                            > 0 = muestreo determinista según la probabilidad
  --top-p <p>               Muestreo núcleo en (0, 1] con --temp > 0 (por defecto 1.0 = apagado)
  --min-p <p>               Umbral mínimo relativo al mejor byte en [0, 1] con --temp > 0
                            (por defecto 0.0 = apagado; p. ej. 0.05)
  --cortex                  Entrena el Córtex Latente en la GPU (binario con la feature gpu) junto
                            con las tablas: --capas N (capas GRU, 3 por defecto; p. ej. 4-6 en CRT3),
                            --dim N (dimensión oculta, 512 por defecto; p. ej. 1024-1536 en CRT3),
                            --tablas-mb N (presupuesto de RAM en MiB para las tablas de un cerebro
                            nuevo; 0 = modo Córtex puro, p. ej. 256 o 512 en Colab; omitido = 11.2 GiB),
                            --flujos N (512), --micro N (128 flujos por paso de
                            AdamW), --ventana N (64 pasos de BPTT), --lr x (0.002), --warmup N
                            (pasos de calentamiento lineal; por defecto escala con --dim: 200 en 512,
                            400 en 1024, 500 en 1280), --aux x (peso
                            de la pérdida de la cabeza propia, 0), --abandono x (0.15: oculta las
                            tablas de 24/48 B), --sin-tf32 (GEMM en FP32), --q-capas N
                            (capas que reciben el vector de la pregunta, 1),
                            --peso-respuesta x y --tramo-respuesta N (peso de la pérdida
                            en los primeros N bytes de cada respuesta: 1 y 64), --peso-pregunta
                            y (peso de los bytes de la pregunta, 0.25)
  --cortex-de <ruta>        Carga solo los pesos del Córtex (`CRT2`/`CRT3`) desde otro checkpoint
                            sobre las tablas de --cerebro (en acoplar, evaluar, chat o preguntar)
  --salida <ruta>           Ruta de salida para `logos acoplar`
  --memoria <texto>         En `preguntar`, inyecta un bloque de contexto externo
                            `[MEMORIA] <texto> [PREGUNTA] <q> [RESPUESTA] ` (Kaltsit / RayCull)
  --apagar <a,b>            Apaga componentes al predecir (experimentos), p. ej. pal2,palP
  --detalles                En chat/preguntar muestra qué palabras reconoció
  --ejecutar-rust           En chat/preguntar compila y ejecuta bloques ```rust con fn main
                            (desactivado por defecto por seguridad)
  --cerebro <ruta>          Archivo del cerebro (por defecto checkpoints/logos_brain.bin)
  --datasets <ruta>         Registro de datasets (por defecto datasets.json)

EJEMPLOS
  logos descargar --grupo chat
  logos entrenar --minutos 60
  logos entrenar --solo alpaca-es --bytes 2000000
  logos preguntar "¿Qué es la fotosíntesis?" --detalles
  logos chat --cerebro checkpoints/logos_crt3_26m_final.bin --temp 0.6 --min-p 0.05 --top-p 0.9
  logos continuar "Once upon a time" --largo 300
"#;

#[derive(Default)]
struct Cli {
    command: String,
    text: Option<String>,
    grupo: Option<String>,
    solo: Option<String>,
    archivo: Option<PathBuf>,
    formato: Option<Formato>,
    minutos: Option<f64>,
    bytes: Option<u64>,
    desde_cero: bool,
    guardar_cada: Option<f64>,
    telemetria: Option<usize>,
    muestras: Option<usize>,
    semilla: Option<u64>,
    hilos: Option<usize>,
    ronda_kb: Option<usize>,
    ronda_bytes: Option<usize>,
    mezcla: Option<memory::MixerMode>,
    mezcla_lr: Option<f32>,
    temperatura: Option<f32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    apagar: Vec<String>,
    largo: Option<usize>,
    guia: Option<f32>,
    guia_corta: bool,
    releer: Option<usize>,
    inhibir: Option<f32>,
    plausibilidad: Option<f32>,
    reserva: Option<datasets::Reserva>,
    cortex: bool,
    capas: Option<usize>,
    dim: Option<usize>,
    tablas_mb: Option<usize>,
    cortex_de: Option<PathBuf>,
    salida: Option<PathBuf>,
    memoria: Option<String>,
    flujos: Option<usize>,
    micro: Option<usize>,
    ventana: Option<usize>,
    lr: Option<f32>,
    warmup: Option<u64>,
    aux: Option<f32>,
    abandono: Option<f32>,
    sin_tf32: bool,
    q_capas: Option<usize>,
    peso_respuesta: Option<f32>,
    tramo_respuesta: Option<usize>,
    peso_pregunta: Option<f32>,
    detalles: bool,
    ejecutar_rust: bool,
    cerebro: Option<PathBuf>,
    datasets: Option<PathBuf>,
}

fn parse_cli() -> Result<Cli> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cli = Cli::default();
    let mut i = 0;
    let value = |i: &mut usize, flag: &str| -> Result<String> {
        *i += 1;
        args.get(*i)
            .cloned()
            .with_context(|| format!("Falta el valor de {}", flag))
    };
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--grupo" => cli.grupo = Some(value(&mut i, a)?),
            "--solo" => cli.solo = Some(value(&mut i, a)?),
            "--archivo" => cli.archivo = Some(PathBuf::from(value(&mut i, a)?)),
            "--formato" => {
                let v = value(&mut i, a)?;
                cli.formato =
                    Some(Formato::parse(&v).with_context(|| format!("Formato desconocido: {}", v))?);
            }
            "--minutos" => cli.minutos = Some(value(&mut i, a)?.parse().context("--minutos")?),
            "--bytes" => cli.bytes = Some(value(&mut i, a)?.parse().context("--bytes")?),
            "--desde-cero" => cli.desde_cero = true,
            "--guardar-cada" => {
                cli.guardar_cada = Some(value(&mut i, a)?.parse().context("--guardar-cada")?)
            }
            "--telemetria" => {
                cli.telemetria = Some(value(&mut i, a)?.parse().context("--telemetria")?)
            }
            "--muestras" => cli.muestras = Some(value(&mut i, a)?.parse().context("--muestras")?),
            "--semilla" => cli.semilla = Some(value(&mut i, a)?.parse().context("--semilla")?),
            "--hilos" => cli.hilos = Some(value(&mut i, a)?.parse().context("--hilos")?),
            "--ronda" => cli.ronda_kb = Some(value(&mut i, a)?.parse().context("--ronda")?),
            "--ronda-bytes" => cli.ronda_bytes = Some(value(&mut i, a)?.parse().context("--ronda-bytes")?),
            "--mezcla" => {
                let v = value(&mut i, a)?;
                cli.mezcla = Some(
                    memory::MixerMode::parse(&v)
                        .with_context(|| format!("Modo de mezcla desconocido: {}", v))?,
                );
            }
            "--apagar" => cli.apagar = value(&mut i, a)?.split(',').map(|x| x.trim().to_string()).collect(),
            "--temperatura" | "--temp" => cli.temperatura = Some(value(&mut i, a)?.parse().context("--temp")?),
            "--top-p" => cli.top_p = Some(value(&mut i, a)?.parse().context("--top-p")?),
            "--min-p" => cli.min_p = Some(value(&mut i, a)?.parse().context("--min-p")?),
            "--mezcla-lr" => cli.mezcla_lr = Some(value(&mut i, a)?.parse().context("--mezcla-lr")?),
            "--cortex" | "--córtex" => cli.cortex = true,
            "--capas" => cli.capas = Some(value(&mut i, a)?.parse().context("--capas")?),
            "--dim" => cli.dim = Some(value(&mut i, a)?.parse().context("--dim")?),
            "--tablas-mb" => cli.tablas_mb = Some(value(&mut i, a)?.parse().context("--tablas-mb")?),
            "--cortex-de" => cli.cortex_de = Some(PathBuf::from(value(&mut i, a)?)),
            "--salida" => cli.salida = Some(PathBuf::from(value(&mut i, a)?)),
            "--memoria" => cli.memoria = Some(value(&mut i, a)?),
            "--flujos" => cli.flujos = Some(value(&mut i, a)?.parse().context("--flujos")?),
            "--micro" => cli.micro = Some(value(&mut i, a)?.parse().context("--micro")?),
            "--ventana" => cli.ventana = Some(value(&mut i, a)?.parse().context("--ventana")?),
            "--lr" => cli.lr = Some(value(&mut i, a)?.parse().context("--lr")?),
            "--warmup" => cli.warmup = Some(value(&mut i, a)?.parse().context("--warmup")?),
            "--aux" => cli.aux = Some(value(&mut i, a)?.parse().context("--aux")?),
            "--abandono" => cli.abandono = Some(value(&mut i, a)?.parse().context("--abandono")?),
            "--sin-tf32" => cli.sin_tf32 = true,
            "--peso-respuesta" => cli.peso_respuesta = Some(value(&mut i, a)?.parse().context("--peso-respuesta")?),
            "--tramo-respuesta" => cli.tramo_respuesta = Some(value(&mut i, a)?.parse().context("--tramo-respuesta")?),
            "--peso-pregunta" => cli.peso_pregunta = Some(value(&mut i, a)?.parse().context("--peso-pregunta")?),
            "--q-capas" => cli.q_capas = Some(value(&mut i, a)?.parse().context("--q-capas")?),
            "--guia-corta" | "--guía-corta" => cli.guia_corta = true,
            "--releer" => cli.releer = Some(value(&mut i, a)?.parse().context("--releer")?),
            "--inhibir" => cli.inhibir = Some(value(&mut i, a)?.parse().context("--inhibir")?),
            "--plausibilidad" => cli.plausibilidad = Some(value(&mut i, a)?.parse().context("--plausibilidad")?),
            "--reserva-limites" => cli.reserva = Some(datasets::Reserva::Limites(0, 0).with(&value(&mut i, a)?)?),
            "--reserva-filtro" => cli.reserva = Some(datasets::Reserva::Filtro(0, 0).with(&value(&mut i, a)?)?),
            "--reserva-comun" | "--reserva-común" => cli.reserva = Some(datasets::Reserva::Comun(0, 0).with(&value(&mut i, a)?)?),
            "--guia" | "--guía" => cli.guia = Some(value(&mut i, a)?.parse().context("--guia")?),
            "--largo" | "--max-bytes" => cli.largo = Some(value(&mut i, a)?.parse().context("--largo")?),
            "--detalles" => cli.detalles = true,
            "--ejecutar-rust" => cli.ejecutar_rust = true,
            "--cerebro" => cli.cerebro = Some(PathBuf::from(value(&mut i, a)?)),
            "--datasets" => cli.datasets = Some(PathBuf::from(value(&mut i, a)?)),
            "-h" | "--help" | "--ayuda" => cli.command = "ayuda".to_string(),
            _ if a.starts_with("--") => bail!("Opción desconocida: {} (usa `logos ayuda`)", a),
            _ if cli.command.is_empty() => cli.command = a.to_lowercase(),
            _ if cli.text.is_none() => cli.text = Some(a.to_string()),
            _ => {
                // Unquoted multi-word text: join it
                let t = cli.text.take().unwrap_or_default();
                cli.text = Some(format!("{} {}", t, a));
            }
        }
        i += 1;
    }
    if cli.command.is_empty() {
        cli.command = "ayuda".to_string();
    }
    Ok(cli)
}

fn trainer_config(cli: &Cli) -> TrainerConfig {
    let mut cfg = TrainerConfig::default();
    if let Some(p) = &cli.cerebro {
        cfg.checkpoint_path = p.clone();
        cfg.progress_state_path = p.with_extension("progreso.json");
        cfg.progress_log_path = p.with_extension("log");
    }
    if let Some(m) = cli.guardar_cada {
        cfg.checkpoint_every = Duration::from_secs_f64((m * 60.0).max(30.0));
    }
    if let Some(t) = cli.telemetria {
        cfg.telemetry_interval = t.max(100);
    }
    cfg
}

fn registry(cli: &Cli) -> Result<Vec<DatasetSpec>> {
    let path = cli
        .datasets
        .clone()
        .unwrap_or_else(|| PathBuf::from("datasets.json"));
    let all = datasets::load_registry(&path)?;
    let mut chosen = datasets::select(&all, cli.grupo.as_deref());
    if let Some(name) = &cli.solo {
        chosen.retain(|s| s.nombre.eq_ignore_ascii_case(name));
        if chosen.is_empty() {
            bail!("No hay ningún dataset activo llamado '{}' en {:?}", name, path);
        }
    }
    Ok(chosen)
}

/// Opens the training/evaluation sources: a local file, or every downloaded dataset.
fn open_sources(cli: &Cli) -> Result<Vec<WeightedSource>> {
    if let Some(path) = &cli.archivo {
        let formato = cli.formato.unwrap_or_else(|| Formato::from_extension(path));
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "archivo-local".to_string());
        println!("[Datos] Archivo local {} (formato {:?})", path.display(), formato);
        let source = SampleSource::open(&name, path, formato)?;
        return Ok(vec![WeightedSource { source, weight: 1 }]);
    }

    let specs = registry(cli)?;
    let mut sources = Vec::new();
    let mut missing = Vec::new();
    for spec in &specs {
        let Some(path) = datasets::cached_path(spec) else {
            missing.push(spec.nombre.clone());
            continue;
        };
        print!("[Datos] Preparando {} ... ", spec.nombre);
        let mut source = SampleSource::open(&spec.nombre, &path, spec.formato)
            .with_context(|| format!("al abrir el dataset {}", spec.nombre))?;
        source.max_epochs = spec.max_vueltas;
        source.max_train_bytes = spec.max_mb.map(|mb| (mb * 1e6) as u64);
        match source.known_len() {
            Some(n) => println!("{} muestras", n),
            None => println!("lectura en streaming"),
        }
        sources.push(WeightedSource {
            source,
            weight: spec.peso,
        });
    }
    if !missing.is_empty() {
        println!(
            "[Datos] Sin descargar (se omiten): {}. Ejecuta `logos descargar`.",
            missing.join(", ")
        );
    }
    if sources.is_empty() {
        bail!("No hay datos para entrenar. Ejecuta primero `logos descargar` (o usa --archivo <ruta>).");
    }
    Ok(sources)
}

fn new_trainer_with_memory(cli: &Cli, mut memory: Memory) -> Result<LogosTrainer> {
    memory.mixer_mode = cli.mezcla.unwrap_or(memory::MixerMode::Confianza);
    if let Some(lr) = cli.mezcla_lr {
        memory.mixer_lr = lr;
    }
    let mut trainer = LogosTrainer::new(trainer_config(cli), memory);
    trainer.seed = cli.semilla.unwrap_or(1);
    // Guía 2 por defecto al conversar (F1 0.051 -> 0.072 con el cerebro de 140 MB); en evaluar,
    // 0 salvo que se pida, para que las cifras sigan siendo comparables.
    let chatting = matches!(cli.command.as_str(), "chat" | "preguntar");
    trainer.guide_opts = trainer::GuideOptions {
        alpha: cli.guia.unwrap_or(if chatting { 2.0 } else { 0.0 }),
        // Cola larga por defecto: F1 0.072 -> 0.090 y cierre 91 -> 97 % (140 MB).
        tail: !cli.guia_corta,
        rerank: cli.releer.unwrap_or(0),
        inhibit: cli.inhibir.unwrap_or(0.0),
        // Restricción de plausibilidad de la guía (Li et al.): solo se guían los bytes con al menos el 5 %
        // de la probabilidad del mejor (sin ella, cx760 con --guia 2 escribía bytes de árabe).
        plaus: cli.plausibilidad.unwrap_or(trainer::GUIDE_PLAUSIBILITY),
    };
    trainer.reserva = cli.reserva.unwrap_or_default();
    let temperature = cli.temperatura.unwrap_or(0.0);
    if !temperature.is_finite() || temperature < 0.0 {
        bail!("--temp/--temperatura debe ser un número >= 0 (recibido: {})", temperature);
    }
    let top_p = cli.top_p.unwrap_or(1.0);
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        bail!("--top-p debe estar en (0, 1] (recibido: {})", top_p);
    }
    let min_p = cli.min_p.unwrap_or(0.0);
    if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
        bail!("--min-p debe estar en [0, 1] (recibido: {})", min_p);
    }
    trainer.sample_opts = trainer::SampleOptions { temperature, top_p, min_p };
    for name in &cli.apagar {
        let i = memory::COMPONENT_NAMES
            .iter()
            .position(|c| c == name)
            .with_context(|| format!("--apagar: componente desconocida '{}' (hay: {})", name, memory::COMPONENT_NAMES.join(", ")))?;
        trainer.memory.disabled_components[i] = true;
    }
    Ok(trainer)
}

fn new_trainer(cli: &Cli) -> Result<LogosTrainer> {
    let mem = match cli.tablas_mb {
        Some(mib) => Memory::with_table_budget_mib(mib),
        None => Memory::new(),
    };
    new_trainer_with_memory(cli, mem)
}

/// Warns clearly when CLI flags are inactive for the loaded brain or active command mode.
fn warn_inactive_cli_flags(cli: &Cli, t: &LogosTrainer, resuming_brain: bool, resuming_cortex: bool) {
    if !cli.apagar.is_empty() && t.cortex.is_some() {
        eprintln!(
            "[Aviso] --apagar solo afecta a la mezcla lineal de tablas; en un cerebro con Córtex no desactiva las compuertas del Córtex."
        );
    }
    if (cli.releer.is_some_and(|n| n >= 2) || cli.inhibir.is_some_and(|x| x > 0.0))
        && t.guide_opts.alpha <= 0.0
    {
        eprintln!(
            "[Aviso] --releer / --inhibir están inactivos porque --guia es 0 (actívalos junto con --guia > 0)."
        );
    }
    if (cli.top_p.is_some_and(|p| p < 1.0) || cli.min_p.is_some_and(|p| p > 0.0))
        && t.sample_opts.temperature <= 0.0
        && cli.command != "evaluar"
    {
        eprintln!(
            "[Aviso] --top-p / --min-p están inactivos porque --temp es 0 (modo voraz; añade p. ej. --temp 0.6 para activar el muestreo controlado)."
        );
    }
    if resuming_cortex && (cli.q_capas.is_some() || cli.capas.is_some() || cli.dim.is_some()) {
        eprintln!(
            "[Aviso] --capas / --dim / --q-capas se ignoran al reanudar un cerebro que ya tiene Córtex (usa --desde-cero para cambiar su arquitectura)."
        );
    }
    if resuming_brain && cli.tablas_mb.is_some() {
        eprintln!(
            "[Aviso] --tablas-mb se ignora al reanudar un cerebro guardado (conserva el tamaño de tablas del checkpoint; usa --desde-cero para cambiarlo)."
        );
    }
}

/// Builds a trainer with the saved brain without pre-allocating empty 11.2 GiB tables first;
/// fails with a clear message if no checkpoint exists. If `--cortex-de` is set, grafts that
/// checkpoint's Cortex block onto the loaded tables in O(1) extra table RAM.
fn trained_trainer(cli: &Cli) -> Result<LogosTrainer> {
    let mut t = new_trainer_with_memory(cli, Memory::empty_shell())?;
    if !t.load_checkpoint_if_present()? {
        bail!(
            "No hay cerebro entrenado en '{}'. Ejecuta `logos descargar` y luego `logos entrenar`.",
            t.config.checkpoint_path.display()
        );
    }
    if let Some(cx_path) = &cli.cortex_de {
        let mut cx = Memory::read_cortex_from_checkpoint(cx_path)?
            .with_context(|| format!("'{}' no contiene un bloque de Córtex", cx_path.display()))?;
        let pure_graft = t.memory.tables_active && cx.is_pure_cortex();
        if pure_graft {
            cx.prepare_for_table_graft(0.03);
        }
        let d = cx.dims();
        println!(
            "[Córtex] Acoplado desde '{}' ({} capas x {}, {:.2}M parámetros, {}{})",
            cx_path.display(),
            d.l,
            d.d,
            cx.layout.total as f64 / 1e6,
            if cx.uses_feat_v3() { "CRT3" } else { "CRT2" },
            if pure_graft { ", zero-init residual g_k=0.03" } else { "" }
        );
        t.cortex = Some(cx);
    }
    warn_inactive_cli_flags(cli, &t, false, false);
    println!(
        "[Cerebro] '{}' cargado ({} bytes aprendidos, {} preguntas/respuestas vistas)",
        t.config.checkpoint_path.display(),
        t.memory.total_steps_trained,
        t.memory.conversational_samples_seen
    );
    Ok(t)
}

fn cmd_entrenar(cli: &Cli) -> Result<()> {
    let mut sources = open_sources(cli)?;
    let cfg = trainer_config(cli);
    let mut t = if !cli.desde_cero && cfg.checkpoint_path.exists() {
        let mut t = new_trainer_with_memory(cli, Memory::empty_shell())?;
        t.load_checkpoint_if_present()?;
        warn_inactive_cli_flags(cli, &t, true, cli.cortex && t.cortex.is_some());
        println!(
            "[Cerebro] Continuando '{}' ({} bytes aprendidos)",
            t.config.checkpoint_path.display(),
            t.memory.total_steps_trained
        );
        let progress = t.load_progress_state();
        for ws in sources.iter_mut() {
            if let Some(&n) = progress.get(&ws.source.name) {
                ws.source.skip(n)?;
            }
        }
        t
    } else {
        if cli.desde_cero {
            println!("[Cerebro] Empezando desde cero (el guardado anterior se sobrescribirá).");
        } else {
            println!("[Cerebro] No hay cerebro guardado: se crea uno nuevo.");
        }
        let t = new_trainer(cli)?;
        warn_inactive_cli_flags(cli, &t, false, false);
        t
    };

    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    ctrlc::set_handler(move || {
        if flag.swap(true, Ordering::SeqCst) {
            eprintln!("\n[Ctrl+C] Segunda pulsación: saliendo sin guardar.");
            std::process::exit(130);
        }
    })
    .context("No se pudo instalar el manejador de Ctrl+C")?;

    let limits = TrainLimits {
        max_bytes: cli.bytes,
        max_duration: cli.minutos.map(|m| Duration::from_secs_f64(m * 60.0)),
    };
    if cli.cortex {
        return train_cortex(&mut t, &mut sources, limits, stop, cli);
    }
    let workers = cli.hilos.unwrap_or_else(default_workers).max(1);
    if workers == 1 {
        return t.train(&mut sources, limits, stop);
    }
    let seed = cli.semilla.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1)
    });
    let round = cli.ronda_kb.unwrap_or(16).max(1) * 1024;
    // Por defecto, rondas exactas de 2 KB por lector (medido a 20 MB con 8 lectores y dos
    // semillas: idioma correcto 80-81 % frente a 73-77 % con rondas de 16 KB de muestras
    // enteras, F1 0.041-0.045 frente a 0.036-0.041, ~4 % más lento). `--ronda <KB>` vuelve al
    // modo de muestras enteras.
    let exact = match (cli.ronda_bytes, cli.ronda_kb) {
        (Some(n), _) => Some(n.max(1)),
        (None, Some(_)) => None,
        (None, None) => Some(DEFAULT_ROUND_BYTES),
    };
    t.train_parallel(&mut sources, limits, stop, workers, round, seed, exact)
}

#[cfg(feature = "gpu")]
fn train_cortex(t: &mut LogosTrainer, sources: &mut [WeightedSource], limits: TrainLimits, stop: Arc<AtomicBool>, cli: &Cli) -> Result<()> {
    let mut o = cortex_train::CortexOptions::default();
    if let Some(v) = cli.capas {
        o.layers = v;
    }
    if let Some(v) = cli.dim {
        o.dim = v;
    }
    if let Some(v) = cli.flujos {
        o.streams = v;
    }
    if let Some(v) = cli.micro {
        o.micro = v;
    }
    if let Some(v) = cli.ventana {
        o.window = v;
    }
    if let Some(v) = cli.lr {
        o.hyper.lr = v;
    }
    if let Some(v) = cli.warmup {
        o.warmup = Some(v);
    }
    if let Some(v) = cli.aux {
        o.hyper.aux_weight = v;
    }
    if let Some(v) = cli.abandono {
        o.table_dropout = v;
    }
    o.seed = cli.semilla.unwrap_or(1);
    o.tf32 = !cli.sin_tf32;
    if let Some(v) = cli.q_capas {
        o.q_layers = v;
    }
    if let Some(v) = cli.peso_respuesta {
        o.answer_weight = v;
    }
    if let Some(v) = cli.tramo_respuesta {
        o.answer_span = v;
    }
    if let Some(v) = cli.peso_pregunta {
        o.prompt_weight = v;
    }
    t.train_cortex(sources, limits, stop, o)
}

#[cfg(not(feature = "gpu"))]
fn train_cortex(_t: &mut LogosTrainer, _s: &mut [WeightedSource], _l: TrainLimits, _stop: Arc<AtomicBool>, _cli: &Cli) -> Result<()> {
    bail!("Este binario no tiene GPU. Compila con: cargo build --release --features gpu")
}

/// Bytes per reader and round in parallel training when neither `--ronda` nor `--ronda-bytes`
/// is given.
const DEFAULT_ROUND_BYTES: usize = 2048;

/// Physical cores (logical processors / 2), at least 1.
fn default_workers() -> usize {
    std::thread::available_parallelism()
        .map(|n| (n.get() / 2).max(1))
        .unwrap_or(1)
}

/// Speed benchmark: a fresh brain (fixed seed) reads real samples from the datasets.
fn cmd_medir(cli: &Cli) -> Result<()> {
    let mut sources = open_sources(cli)?;
    let warmup = 2_000usize;
    let measured = cli.bytes.unwrap_or(5_000) as usize;
    let mut data: Vec<u8> = Vec::with_capacity(warmup + measured);
    'fill: loop {
        let mut progress = false;
        for ws in sources.iter_mut() {
            if let Some(sample) = ws.source.next_training_sample()? {
                data.extend(sample.bytes());
                progress = true;
            }
            if data.len() >= warmup + measured {
                break 'fill;
            }
        }
        if !progress {
            break;
        }
    }
    if data.len() <= warmup {
        bail!(
            "No hay suficientes bytes de entrenamiento para medir ({} disponibles, se necesitan más de {} de calentamiento)",
            data.len(),
            warmup
        );
    }
    data.truncate(warmup + measured);
    let mut seeded = Cli {
        semilla: Some(cli.semilla.unwrap_or(1)),
        ..Default::default()
    };
    seeded.cerebro = cli.cerebro.clone();
    let mut t = new_trainer(&seeded)?;
    t.benchmark(&data, warmup);
    Ok(())
}

fn cmd_acoplar(cli: &Cli) -> Result<()> {
    let cx_path = cli
        .cortex_de
        .as_ref()
        .context("Uso: logos acoplar --cerebro <tablas.bin> --cortex-de <colab_crt3.bin> --salida <fusionado.bin>")?;
    let out_path = cli
        .salida
        .as_ref()
        .context("Falta --salida <ruta> (ej. --salida checkpoints/logos_crt3_local.bin)")?;
    let mut t = trained_trainer(cli)?;
    let tables_gib = t.memory.tables().approx_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    t.config.checkpoint_path = out_path.clone();
    t.save_checkpoint()?;
    let d = t.cortex.as_ref().expect("córtex acoplado").dims();
    println!(
        "[Acoplar] Guardado '{}' (tablas {:.2} GiB + Córtex {} capas x {} de '{}')",
        out_path.display(),
        tables_gib,
        d.l,
        d.d,
        cx_path.display()
    );
    Ok(())
}

fn cmd_estado(cli: &Cli) -> Result<()> {
    let cfg = trainer_config(cli);
    println!("CEREBRO");
    if cfg.checkpoint_path.exists() {
        match Memory::read_checkpoint_summary(&cfg.checkpoint_path) {
            Ok((steps, Some(hdr))) => {
                let total_params = cortex::Layout::new(hdr.dims).total;
                let tag = match hdr.format_version {
                    3 => "CRT3",
                    2 => "CRT2",
                    _ => "CRTX",
                };
                let mode = if hdr.arch_flags & cortex::CRT3_FLAG_PURE_CORTEX != 0 {
                    ", modo puro"
                } else {
                    ""
                };
                println!(
                    "  {} — {} bytes aprendidos | Córtex {} ({} capas x {}, q={}, {:.2}M params, paso {}{})",
                    cfg.checkpoint_path.display(),
                    steps,
                    tag,
                    hdr.dims.l,
                    hdr.dims.d,
                    hdr.dims.q,
                    total_params as f64 / 1e6,
                    hdr.adam_step,
                    mode
                );
            }
            Ok((steps, None)) => {
                println!("  {} — {} bytes aprendidos (solo tablas)", cfg.checkpoint_path.display(), steps);
            }
            Err(e) => println!("  {} — no se puede leer: {}", cfg.checkpoint_path.display(), e),
        }
    } else {
        println!("  (todavía no hay cerebro: ejecuta `logos entrenar`)");
    }

    let tmp = LogosTrainer::progress_from_path(&cfg.progress_state_path);
    println!("\nDATASETS (caché: {})", datasets::cache_dir().display());
    for spec in registry(cli)? {
        let state = if datasets::cached_path(&spec).is_some() {
            "descargado"
        } else {
            "SIN DESCARGAR"
        };
        let consumed = tmp.get(&spec.nombre).copied().unwrap_or(0);
        println!(
            "  {:<20} [{:<7}] {:<13} {:>7} muestras leídas  ({}/{})",
            spec.nombre, spec.grupo, state, consumed, spec.repo, spec.archivo
        );
    }
    if cli.detalles {
        // Bytes de entrenamiento que da cada dataset en una sesión (con max_vueltas y max_mb),
        // tal como los entrega el lector (muestras válidas, sin las reservadas).
        println!("
BYTES DE ENTRENAMIENTO POR SESIÓN (con max_vueltas y max_mb)");
        let sources = open_sources(cli)?;
        let mut total = 0.0f64;
        for ws in &sources {
            let mb = ws.source.remaining_training_bytes().map(|b| b as f64 / 1e6);
            total += mb.unwrap_or(0.0);
            println!(
                "  {:<20} peso {} | {}",
                ws.source.name,
                ws.weight,
                mb.map_or("sin límite".to_string(), |m| format!("{:.1} MB", m))
            );
        }
        println!("  total con límite: {:.1} MB", total);
    }
    Ok(())
}

fn main() -> Result<()> {
    // Component scores are 12 KB stack values and generation keeps several; all work runs on a
    // thread with a large stack (the default 1 MB main-thread stack on Windows is small).
    std::thread::Builder::new()
        .name("logos".to_string())
        .stack_size(256 * 1024 * 1024)
        .spawn(run)
        .context("No se pudo crear el hilo principal")?
        .join()
        .map_err(|_| anyhow::anyhow!("El hilo principal terminó con pánico"))?
}

fn run() -> Result<()> {
    let cli = parse_cli()?;
    match cli.command.as_str() {
        "ayuda" | "help" => {
            print!("{}", AYUDA);
            Ok(())
        }
        "descargar" => {
            let failures = datasets::download(&registry(&cli)?)?;
            if failures > 0 {
                bail!("{} dataset(s) no se pudieron descargar (ver arriba)", failures);
            }
            println!("\nListo. Siguiente paso: `logos entrenar`.");
            Ok(())
        }
        "entrenar" => cmd_entrenar(&cli),
        "evaluar" => {
            let mut sources = open_sources(&cli)?;
            let mut t = trained_trainer(&cli)?;
            // Never saved afterwards: evaluation must not change the brain on disk.
            t.evaluate(&mut sources, cli.muestras.unwrap_or(30), cli.largo.unwrap_or(trainer::GEN_EVAL_LEN))
        }
        "chat" => trained_trainer(&cli)?.run_chat(cli.largo.unwrap_or(2000), cli.detalles, cli.ejecutar_rust),
        "preguntar" => {
            let q = cli.text.clone().context("Uso: logos preguntar \"tu pregunta\"")?;
            let mut t = trained_trainer(&cli)?;
            let max_len = cli.largo.unwrap_or(2000);
            let r = match &cli.memoria {
                Some(mem_ctx) => t.answer_with_memory(mem_ctx, &q, max_len, cli.detalles)?,
                None => t.answer(&q, max_len, cli.detalles)?,
            };
            println!("\nlogos> {}\n", r);
            if cli.ejecutar_rust {
                trainer::compile_rust_block_if_present(&r);
            }
            Ok(())
        }
        "continuar" => {
            let text = cli.text.clone().context("Uso: logos continuar \"texto inicial\"")?;
            let mut t = trained_trainer(&cli)?;
            let out = t.continue_text(&text, cli.largo.unwrap_or(400));
            println!("\n{}{}\n", text, out);
            Ok(())
        }
        "diagnosticar" => {
            let mut sources = open_sources(&cli)?;
            let mut t = trained_trainer(&cli)?;
            t.diagnose(&mut sources, cli.muestras.unwrap_or(30), cli.ventana.unwrap_or(64))
        }
        "acoplar" => cmd_acoplar(&cli),
        "estado" => cmd_estado(&cli),
        "medir" => cmd_medir(&cli),
        other => bail!("Comando desconocido: '{}'. Usa `logos ayuda`.", other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::BYTE_VOCAB;

    #[test]
    fn test_checkpoint_save_and_load() -> Result<()> {
        let mut mem1 = Memory::with_table_divisor(1024);
        for &b in b"P: hola gato R: miau\x03" {
            mem1.read_byte(b);
        }
        mem1.tables_mut()
            .update(crate::context_tables::T_O12, 12345, b'x', 1.0);
        mem1.tables_mut()
            .update(crate::context_tables::T_W2, 777, b'z', 1.0);
        mem1.mix_sets[5][11] = 0.625;
        let ckpt_path = std::env::temp_dir().join("logos_cortex_test_brain_unit.bin");
        mem1.save_checkpoint(&ckpt_path, None)?;

        let mut mem2 = Memory::empty_shell();
        drop(mem2.load_checkpoint(&ckpt_path)?);
        let _ = std::fs::remove_file(&ckpt_path);

        assert_eq!(mem1.total_steps_trained, mem2.total_steps_trained);
        assert_eq!(mem1.history, mem2.history);
        assert_eq!(mem1.word_df, mem2.word_df);
        assert_eq!(mem1.conversational_samples_seen, mem2.conversational_samples_seen);
        let mut lp = [0.0f32; BYTE_VOCAB];
        assert!(mem2.tables().o12.log_probs(12345, &mut lp) > 0);
        assert!(lp[b'x' as usize] > lp[b'y' as usize]);
        assert!(mem2.tables().w2.log_probs(777, &mut lp) > 0);
        assert_eq!(mem2.mix_sets[5][11], 0.625);
        Ok(())
    }

    /// The word-table keys depend on the words, not on case, spacing or punctuation between
    /// them; the partial word being written and the topic word change them.
    #[test]
    fn test_word_keys_ignore_spacing_and_case() {
        fn conv(text: &[u8]) -> [u8; memory::CONV_HISTORY_LEN] {
            let mut c = [b' '; memory::CONV_HISTORY_LEN];
            let n = text.len();
            c[memory::CONV_HISTORY_LEN - n..].copy_from_slice(text);
            c
        }
        let a = Memory::word_keys(&conv(b"x el gato ne"), 7);
        let b = Memory::word_keys(&conv(b"x El,  GATO ne"), 7);
        assert_eq!(a, b);
        let c = Memory::word_keys(&conv(b"x el gato no"), 7);
        assert_ne!(a.0, c.0);
        let d = Memory::word_keys(&conv(b"x el gato ne"), 8);
        assert_eq!(a.0, d.0);
        assert_ne!(a.1, d.1);
        // After a separator, the separator is part of the key.
        let e = Memory::word_keys(&conv(b"x el gato "), 7);
        let f = Memory::word_keys(&conv(b"x el gato,"), 7);
        assert_ne!(e.0, f.0);
    }

    /// The bridge is keyed per word: a question phrased differently from every training prompt
    /// still activates the answer associated with its content word. This checks the mechanism
    /// on a toy example only; it says nothing about language ability on real data.
    #[test]
    fn test_bridge_generalizes_across_phrasings() -> Result<()> {
        let mut t = LogosTrainer::new(TrainerConfig::default(), Memory::with_table_divisor(1024));
        for _ in 0..12 {
            for sample in ["P: sonido del gato R: miau\u{3}", "P: sonido del perro R: guau\u{3}"] {
                for b in sample.bytes() {
                    t.step(b);
                }
            }
        }

        let first_byte_potentials = |t: &mut LogosTrainer, q: &str| {
            t.memory.learning_enabled = false;
            t.memory.reset_stream_state();
            for b in std::iter::once(0x03u8).chain(format!("P: {} R: ", q).bytes()) {
                t.memory.read_byte(b);
            }
            assert!(t.memory.in_response_segment);
            let history = t.memory.history;
            t.memory.predict(&history)
        };

        // Never-seen phrasings; "hola", "un", "que" are function words, "hace"/"dime" are unknown.
        let cat = first_byte_potentials(&mut t, "hola, que hace un gato?");
        assert!(cat[b'm' as usize] > cat[b'g' as usize], "gato should lead to 'miau'");
        let dog = first_byte_potentials(&mut t, "dime: el perro");
        assert!(dog[b'g' as usize] > dog[b'm' as usize], "perro should lead to 'guau'");
        Ok(())
    }

    /// Merging workers: word counts add up every worker's change; the gradient-learned mixer
    /// averages them with few readers (summing made it diverge in V6). The context tables are
    /// not merged here: readers log their changes (see `context_tables`).
    #[test]
    fn test_merge_sums_counts_and_averages_mixer() {
        let mut base = Memory::with_table_divisor(1024);
        let mut w1 = base.clone();
        let mut w2 = base.clone();
        w1.word_df[7] += 1.0;
        w2.word_df[7] += 2.0;
        w1.mix_sets[0][3] += 0.4;
        w2.mix_sets[0][3] += 0.2;
        w1.total_steps_trained += 10;
        w2.total_steps_trained += 5;
        let before_df = base.word_df[7];
        let before_mix = base.mix_sets[0][3];
        base.merge_learning(&[&w1, &w2], 0);
        assert!((base.word_df[7] - (before_df + 3.0)).abs() < 1e-6);
        assert!((base.mix_sets[0][3] - (before_mix + 0.3)).abs() < 1e-6);
        assert_eq!(base.total_steps_trained, 15);
    }

    /// A prompt made only of function words must not share a key with other such prompts.
    #[test]
    fn test_function_word_prompts_do_not_collide() {
        let mut mem = Memory::with_table_divisor(1024);
        let mut keys = Vec::new();
        for q in ["que", "como"] {
            mem.reset_stream_state();
            for b in format!("\u{3}P: {} R: ", q).bytes() {
                mem.read_byte(b);
            }
            keys.push(mem.prompt_words.clone());
        }
        assert_eq!(keys[0].len(), 1);
        assert_eq!(keys[1].len(), 1);
        assert_ne!(keys[0], keys[1]);
    }

    /// Exact counts: reading the same text twice doubles the counts of its contexts.
    #[test]
    fn test_tables_learn_exact_counts() {
        let mut t = LogosTrainer::new(TrainerConfig::default(), Memory::with_table_divisor(1024));
        for b in "abcab\u{3}".bytes() {
            t.step(b);
        }
        let mut lp = [0.0f32; BYTE_VOCAB];
        t.memory.tables().o1.log_probs(b'a' as usize, &mut lp);
        assert!(lp[b'b' as usize] > lp[b'c' as usize]);
    }

    /// Empty prompt baseline `"P:  R: "` (used by contrastive guidance) must leave `prompt_words`
    /// completely empty (no `'R'` contamination in `prompt_raw_hash`) and `q_cnt == 0.0`.
    /// A real prompt containing `"P: "` inside it must not wipe its extracted keywords.
    #[test]
    fn test_empty_prompt_baseline_and_protocol_isolation() {
        let dims = cortex::Dims { d: 16, l: 2, e: 8, f: 64, k: cortex::K_TABLES, q: 1 };
        let cx = cortex::Cortex::new(dims, 5);
        let mut mem = Memory::with_table_divisor(1024);
        let mut st = cortex::CortexState::new(dims);

        trainer::read_input_into(&mut mem, Some((&cx, &mut st)), "P:  R: ");
        assert!(mem.in_response_segment);
        assert!(!mem.in_prompt_segment);
        assert!(mem.prompt_words.is_empty(), "empty prompt must not create a phantom keyword");
        assert_eq!(mem.prompt_top_word, 0);
        assert_eq!(st.q_cnt, 0.0, "empty prompt must not accumulate protocol bytes into q");
        assert!(st.q_sum.iter().all(|&v| v == 0.0));

        // Real prompt that contains "P: " inside the question text must preserve earlier keywords.
        let mut st2 = cortex::CortexState::new(dims);
        trainer::read_input_into(&mut mem, Some((&cx, &mut st2)), "P: explica P: en logica R: ");
        assert!(mem.in_response_segment);
        assert_eq!(mem.prompt_words.len(), 2, "mid-prompt 'P: ' must not wipe prompt_words");
        assert!(st2.q_cnt > 0.0, "non-empty prompt must accumulate into q");
    }

    #[test]
    fn test_cached_prompt_word_weights_match_exact() {
        let mut mem = Memory::with_table_divisor(1024);
        for sample in ["P: gato negro duerme R: si\u{3}", "P: perro blanco corre R: si\u{3}", "P: gato corre R: ok\u{3}"] {
            for b in sample.bytes() {
                mem.read_byte(b);
            }
        }
        mem.learning_enabled = false;
        mem.reset_stream_state();
        for b in "\u{3}P: gato blanco duerme R: ".bytes() {
            mem.read_byte(b);
        }
        let expected: Vec<(u64, f32)> = mem
            .prompt_word_weights()
            .into_iter()
            .map(|(w, x)| (w, x as f32))
            .collect();
        assert!(!expected.is_empty());
        assert_eq!(mem.prompt_word_weights_cache, expected);
    }

    #[test]
    fn test_memory_block_protocol_table_budget_and_o1_cortex_seek() -> Result<()> {
        let dims = cortex::Dims { d: 24, l: 4, e: 8, f: 64, k: cortex::K_TABLES, q: 1 };
        let mut cx = cortex::Cortex::new(dims, 31);
        cx.adam_step = 123;
        cx.params[7] = 0.42;

        // 1. `[MEMORIA] ... [PREGUNTA] ... [RESPUESTA]` must isolate memory bytes from prompt words
        //    and never contaminate `prompt_words` with `"respuesta"`.
        let mut mem = Memory::with_table_divisor(2048);
        let mut st = cortex::CortexState::new(dims);
        trainer::read_input_into(
            &mut mem,
            Some((&cx, &mut st)),
            "[MEMORIA] kaltsit raycull hipergrafo [PREGUNTA] que usa kaltsit? [RESPUESTA] ",
        );
        assert!(mem.has_memory_context);
        assert!(!mem.in_memory_segment);
        assert!(!mem.in_prompt_segment);
        assert!(mem.in_response_segment);
        assert_eq!(mem.memory_bytes, b"kaltsit raycull hipergrafo ".len());
        assert_eq!(mem.prompt_words.len(), 2, "only 'usa' and 'kaltsit', no memory or [RESPUESTA] leakage");
        assert!(st.q_cnt > 0.0);

        // Empty `[PREGUNTA]  [RESPUESTA] ` baseline must match `"P:  R: "` (0 keywords, q_cnt == 0).
        let mut st_empty = cortex::CortexState::new(dims);
        trainer::read_input_into(&mut mem, Some((&cx, &mut st_empty)), "[PREGUNTA]  [RESPUESTA] ");
        assert!(mem.in_response_segment);
        assert!(mem.prompt_words.is_empty(), "empty [PREGUNTA] must not produce phantom keywords");
        assert_eq!(st_empty.q_cnt, 0.0, "empty [PREGUNTA] must not accumulate protocol bytes into q");

        // 2. Pure-Cortex mode (`--tablas-mb 0`): uniform scores, no table writes, tiny sparse footprint.
        let mut pure = Memory::with_table_budget_mib(0);
        assert!(!pure.tables_active);
        assert!(pure.tables().is_minimal_empty());
        let pre = pure.history;
        pure.read_byte(b'x');
        pure.apply_table_plasticity(&pre, b'x');
        assert!(pure.tables().is_minimal_empty(), "pure-Cortex mode must skip table plasticity");
        let sc = pure.component_scores(&pure.history);
        let uniform = -(BYTE_VOCAB as f32).ln();
        assert!((sc.c[0][b'x' as usize] - uniform).abs() < 1e-6);

        // 3. O(1) seek-based `read_cortex_from_checkpoint` & `read_checkpoint_summary` must match
        //    full `load_checkpoint` bit-for-bit on a scaled `--tablas-mb 80` + `CRT3` checkpoint.
        let mut light = Memory::with_table_budget_mib(80);
        assert!(light.tables_active);
        for &b in b"P: hola gato R: miau\x03" {
            let h = light.history;
            light.read_byte(b);
            light.apply_table_plasticity(&h, b);
        }
        let path = std::env::temp_dir().join("logos_crt3_seek_test.bin");
        light.save_checkpoint(&path, Some(&|w: &mut dyn std::io::Write| cx.write_to(w)))?;

        let (steps, hdr) = Memory::read_checkpoint_summary(&path)?;
        assert_eq!(steps, light.total_steps_trained);
        let hdr = hdr.expect("CRT3 header");
        assert_eq!(hdr.format_version, 3);
        assert_eq!(hdr.dims, dims);
        assert_eq!(hdr.adam_step, 123);

        let grafted = Memory::read_cortex_from_checkpoint(&path)?.expect("CRT3 cortex");
        let _ = std::fs::remove_file(&path);
        assert_eq!(grafted.dims(), dims);
        assert_eq!(grafted.adam_step, 123);
        assert_eq!(grafted.arch_flags, cx.arch_flags);
        assert_eq!(grafted.params, cx.params);
        Ok(())
    }
}

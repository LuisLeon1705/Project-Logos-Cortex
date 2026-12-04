//! # Module: `datasets`
//! Registro de datasets (`datasets.json`), descarga desde Hugging Face Hub (`hf-hub`) y lectura
//! de muestras de entrenamiento en streaming, sin cargar archivos grandes enteros en memoria.
//!
//! Cada muestra se convierte al protocolo de bytes que entiende [`crate::memory`]:
//! - Conversación: `P: <pregunta> R: <respuesta>` + [`END_OF_SAMPLE`].
//! - Texto plano (cuentos, código suelto): `<texto>` + [`END_OF_SAMPLE`].
//!
//! Una de cada [`HOLDOUT_EVERY`] muestras de cada dataset se reserva para `logos evaluar`
//! y nunca se usa para entrenar.

use crate::memory::END_OF_SAMPLE;
use anyhow::{Context, Result, bail};
use hf_hub::api::sync::ApiBuilder;
use hf_hub::{Cache, Repo, RepoType};
use serde::Deserialize;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Una de cada `HOLDOUT_EVERY` muestras queda reservada para evaluación.
pub const HOLDOUT_EVERY: u64 = 50;

/// Longitud máxima (bytes) de la pregunta de una muestra conversacional.
const MAX_PROMPT_BYTES: usize = 2000;
/// Longitud máxima (bytes) de la respuesta de una muestra conversacional.
const MAX_ANSWER_BYTES: usize = 4000;
/// Longitud máxima (bytes) de una muestra de texto plano.
const MAX_TEXT_BYTES: usize = 6000;

/// `true` si la muestra número `ordinal` (posición dentro del archivo) es de evaluación.
#[inline]
pub fn is_holdout(ordinal: u64) -> bool {
    ordinal % HOLDOUT_EVERY == HOLDOUT_EVERY - 1
}

/// Which held-out samples `evaluar` and `diagnosticar` use. The ordinal counts only the samples
/// that pass the length limits, so a brain trained with other limits had another split.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reserva {
    /// The split of the current limits.
    #[default]
    Actual,
    /// The split a brain trained with these limits (question, answer bytes) had.
    Limites(usize, usize),
    /// Held out both with the current limits and with these ones: clean for both brains.
    Comun(usize, usize),
    /// The current split, keeping only the samples that fit in these limits (the same
    /// population as `Limites` with these limits, for a brain trained with the current ones).
    Filtro(usize, usize),
}

impl Reserva {
    /// Same variant with the limits parsed from `P,R`.
    pub fn with(self, spec: &str) -> Result<Self> {
        let (p, a) = spec.split_once(',').with_context(|| format!("se esperaba P,R (bytes de pregunta y de respuesta): {}", spec))?;
        let (p, a): (usize, usize) = (p.trim().parse()?, a.trim().parse()?);
        Ok(match self {
            Reserva::Comun(..) => Reserva::Comun(p, a),
            Reserva::Filtro(..) => Reserva::Filtro(p, a),
            _ => Reserva::Limites(p, a),
        })
    }
}

/// `true` if a conversational sample fits in `max_prompt` / `max_answer` bytes (plain text always).
pub fn within_limits(sample: &str, max_prompt: usize, max_answer: usize) -> bool {
    let Some(rest) = sample.strip_prefix("P: ") else { return true };
    let Some(i) = rest.find(" R: ") else { return true };
    let answer = rest[i + 4..].trim_end_matches(char::from(END_OF_SAMPLE));
    i <= max_prompt && answer.len() <= max_answer
}

/// Decides, sample by sample in file order, whether a sample is held out under a [`Reserva`].
pub struct HoldoutScan {
    reserva: Reserva,
    alt_ordinal: u64,
}

impl HoldoutScan {
    pub fn new(reserva: Reserva) -> Self {
        Self { reserva, alt_ordinal: 0 }
    }

    /// `ord` is the sample's ordinal with the current limits (from `next_sample`).
    pub fn held(&mut self, ord: u64, sample: &str) -> bool {
        if ord == 0 {
            self.alt_ordinal = 0;
        }
        let (p, a, both) = match self.reserva {
            Reserva::Actual => return is_holdout(ord),
            Reserva::Limites(p, a) => (p, a, false),
            Reserva::Comun(p, a) => (p, a, true),
            Reserva::Filtro(p, a) => return is_holdout(ord) && within_limits(sample, p, a),
        };
        if !within_limits(sample, p, a) {
            return false;
        }
        let alt = self.alt_ordinal;
        self.alt_ordinal += 1;
        is_holdout(alt) && (!both || is_holdout(ord))
    }

    /// Samples to scan for `wanted` held-out ones: the usual margin, or a whole pass when
    /// the split is not the current one (a common one is much sparser).
    pub fn scan_limit(&self, wanted: usize) -> u64 {
        match self.reserva {
            Reserva::Actual => (2 * wanted as u64 + 2) * HOLDOUT_EVERY * 2,
            _ => 50_000_000,
        }
    }

    pub fn is_current(&self) -> bool {
        self.reserva == Reserva::Actual
    }
}

/// Collects disjoint calibration (`calib`) and report (`report`) held-out samples from `source`,
/// stopping after at most one full pass over the file (`ord == 0 && scanned > 1`) even in
/// `Reserva::Actual` so small datasets never wrap around and leak samples between sets.
pub fn collect_holdout_split(
    source: &mut SampleSource,
    reserva: Reserva,
    samples_per_source: usize,
) -> Result<(Vec<String>, Vec<String>, u64)> {
    let (mut c, mut r) = (Vec::new(), Vec::new());
    let mut scanned = 0u64;
    let mut scan = HoldoutScan::new(reserva);
    let scan_limit = scan.scan_limit(samples_per_source);
    while r.len() < samples_per_source && scanned < scan_limit {
        let (ord, sample) = source.next_sample()?;
        scanned += 1;
        if ord == 0 && scanned > 1 {
            break;
        }
        if !scan.held(ord, &sample) {
            continue;
        }
        if c.len() <= r.len() {
            c.push(sample);
        } else {
            r.push(sample);
        }
    }
    Ok((c, r, scanned))
}

/// Formato de un archivo de dataset.
#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Formato {
    /// JSON (array) con `instruction`/`input`/`output`, `conversations` (ShareGPT)
    /// o `input` con turnos `<human>:` / `<bot>:`.
    InstruccionesJson,
    /// JSON (array) donde `instruction` es el tema, `input` el código y `output` la explicación.
    ExplicacionCodigoJson,
    /// JSONL de HumanEval: `prompt` (docstring), `declaration` y `canonical_solution`.
    HumanevalJsonl,
    /// Texto con muestras separadas por líneas `<|endoftext|>` (TinyStories).
    CuentosEndoftext,
    /// Texto plano con muestras separadas por líneas en blanco.
    Texto,
    /// JSONL con un campo `text`, `story` o `content` por línea.
    JsonlTexto,
    /// JSONL con un registro de instrucciones por línea: ShareGPT (`conversations`),
    /// `instruction`/`input`/`output`, `instruction`/`context`/`response` (Dolly) o
    /// `problem`/`solution` (Magicoder). Se usa el primer par pregunta-respuesta de cada línea.
    InstruccionesJsonl,
}

impl Formato {
    /// Deduce el formato de un archivo local por su extensión.
    pub fn from_extension(path: &Path) -> Formato {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase()
            .as_str()
        {
            "json" => Formato::InstruccionesJson,
            "jsonl" => Formato::JsonlTexto,
            _ => Formato::Texto,
        }
    }

    /// Nombre tal como se escribe en `datasets.json`.
    pub fn parse(s: &str) -> Option<Formato> {
        serde_json::from_value(serde_json::Value::String(s.to_string())).ok()
    }
}

/// Una entrada de `datasets.json`.
#[derive(Deserialize, Clone, Debug)]
pub struct DatasetSpec {
    pub nombre: String,
    pub repo: String,
    pub archivo: String,
    pub formato: Formato,
    pub grupo: String,
    #[serde(default = "default_true")]
    pub activo: bool,
    #[serde(default = "default_peso")]
    pub peso: usize,
    #[serde(default)]
    pub tamano_mb: Option<f64>,
    /// Maximum passes over the file during training (0 = no limit). Without a limit the small
    /// datasets were read 200+ times in a 235 MB run (measured) and got memorized. A second
    /// pass already hurts: alpaca-es alone, held-out BPB 1.368 after one pass and 1.508 after
    /// two (same contexts found, only the counts doubled: the model got overconfident).
    #[serde(default = "default_vueltas")]
    pub max_vueltas: u64,
    /// Bytes de entrenamiento máximos por sesión, en MB (para tomar solo un tramo de un
    /// dataset grande). Sin límite si no se indica.
    #[serde(default)]
    pub max_mb: Option<f64>,
}

fn default_vueltas() -> u64 {
    1
}

fn default_true() -> bool {
    true
}
fn default_peso() -> usize {
    1
}

#[derive(Deserialize)]
struct Registry {
    datasets: Vec<DatasetSpec>,
}

/// Lee `datasets.json`.
pub fn load_registry(path: &Path) -> Result<Vec<DatasetSpec>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("No se pudo leer el registro de datasets {:?}", path))?;
    let reg: Registry = serde_json::from_str(&raw)
        .with_context(|| format!("{:?} no es un registro de datasets válido", path))?;
    Ok(reg.datasets)
}

/// Datasets activos, opcionalmente filtrados por grupo (`chat`, `codigo`, `cuentos`, ...).
pub fn select(specs: &[DatasetSpec], grupo: Option<&str>) -> Vec<DatasetSpec> {
    specs
        .iter()
        .filter(|s| s.activo && grupo.is_none_or(|g| s.grupo.eq_ignore_ascii_case(g)))
        .cloned()
        .collect()
}

/// Ruta del archivo en la caché local de Hugging Face, si ya fue descargado.
pub fn cached_path(spec: &DatasetSpec) -> Option<PathBuf> {
    Cache::from_env()
        .repo(Repo::new(spec.repo.clone(), RepoType::Dataset))
        .get(&spec.archivo)
}

/// Carpeta de la caché local de Hugging Face.
pub fn cache_dir() -> PathBuf {
    Cache::from_env().path().clone()
}

/// Descarga (o confirma que ya están en caché) los datasets indicados.
/// Devuelve el número de datasets que fallaron.
pub fn download(specs: &[DatasetSpec]) -> Result<usize> {
    if specs.is_empty() {
        bail!("No hay datasets activos que descargar (revisa datasets.json o el filtro --grupo)");
    }
    let api = ApiBuilder::from_env()
        .with_progress(true)
        .build()
        .context("No se pudo inicializar el cliente de Hugging Face")?;

    let total_mb: f64 = specs.iter().filter_map(|s| s.tamano_mb).sum();
    println!(
        "Descargando {} datasets (~{:.0} MB en total) a {}",
        specs.len(),
        total_mb,
        cache_dir().display()
    );

    let mut failures = 0usize;
    for (i, spec) in specs.iter().enumerate() {
        let size = spec
            .tamano_mb
            .map(|mb| format!("~{:.0} MB", mb))
            .unwrap_or_else(|| "tamaño desconocido".to_string());
        println!(
            "\n[{}/{}] {} — {}/{} ({})",
            i + 1,
            specs.len(),
            spec.nombre,
            spec.repo,
            spec.archivo,
            size
        );
        if let Some(p) = cached_path(spec) {
            println!("  ✓ ya estaba descargado: {}", p.display());
            continue;
        }
        let repo = api.repo(Repo::new(spec.repo.clone(), RepoType::Dataset));
        match repo.get(&spec.archivo) {
            Ok(p) => println!("  ✓ descargado: {}", p.display()),
            Err(e) => {
                failures += 1;
                println!("  ✗ ERROR al descargar: {}", e);
            }
        }
    }
    Ok(failures)
}

// ---------------------------------------------------------------------------------------------
// Conversión de registros a muestras
// ---------------------------------------------------------------------------------------------

/// Construye una muestra conversacional `P: ... R: ...` + fin de muestra.
/// Devuelve `None` si la pregunta o la respuesta están vacías o son demasiado largas.
pub fn format_pair(prompt: &str, answer: &str) -> Option<String> {
    let p = collapse_whitespace(prompt).replace(char::from(END_OF_SAMPLE), "");
    let p = p.trim();
    let a = normalize_text(answer);
    if p.is_empty() || a.is_empty() || p.len() > MAX_PROMPT_BYTES || a.len() > MAX_ANSWER_BYTES {
        return None;
    }
    Some(format!("P: {} R: {}{}", p, a, char::from(END_OF_SAMPLE)))
}

/// Construye una muestra de texto plano + fin de muestra.
pub fn format_text(text: &str) -> Option<String> {
    let t = normalize_text(text);
    if t.is_empty() || t.len() > MAX_TEXT_BYTES {
        return None;
    }
    Some(format!("{}{}", t, char::from(END_OF_SAMPLE)))
}

/// Normaliza saltos de línea, tabuladores y espacios finales, y elimina el byte de fin de muestra.
fn normalize_text(s: &str) -> String {
    let cleaned = s
        .replace("\r\n", "\n")
        .replace('\r', "\n")
        .replace('\t', "    ")
        .replace(char::from(END_OF_SAMPLE), "");
    let lines: Vec<&str> = cleaned.lines().map(|l| l.trim_end()).collect();
    let mut out = String::with_capacity(cleaned.len());
    let mut blank_run = 0;
    for line in lines {
        if line.is_empty() {
            blank_run += 1;
            if blank_run > 1 {
                continue;
            }
        } else {
            blank_run = 0;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(line);
    }
    out.trim().to_string()
}

/// Colapsa cualquier secuencia de espacios en blanco en un solo espacio.
pub fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[derive(Deserialize)]
struct ShareGptTurn {
    from: Option<String>,
    value: Option<String>,
}

#[derive(Deserialize)]
struct InstructionRecord {
    instruction: Option<String>,
    input: Option<String>,
    output: Option<String>,
    conversations: Option<Vec<ShareGptTurn>>,
    /// Dolly: `context` es la entrada y `response` la salida.
    context: Option<String>,
    response: Option<String>,
    /// Magicoder OSS-Instruct: `problem` y `solution`.
    problem: Option<String>,
    solution: Option<String>,
}

/// Convierte un registro de `instrucciones_json` en cero o más muestras.
fn instruction_record_samples(rec: InstructionRecord, out: &mut Vec<String>) {
    // 1. ShareGPT: pares humano -> asistente
    if let Some(convs) = rec.conversations {
        let mut last_human: Option<String> = None;
        for turn in convs {
            let role = turn.from.unwrap_or_default().to_lowercase();
            let val = turn.value.unwrap_or_default();
            if val.trim().is_empty() {
                continue;
            }
            match role.as_str() {
                "human" | "user" => last_human = Some(val),
                "gpt" | "assistant" | "bot" => {
                    if let Some(q) = last_human.take() {
                        out.extend(format_pair(&q, &val));
                    }
                }
                _ => {}
            }
        }
        return;
    }

    let instr = rec.instruction.or(rec.problem).unwrap_or_default();
    let input = rec.input.or(rec.context).unwrap_or_default();
    let output = rec.output.or(rec.response).or(rec.solution).unwrap_or_default();

    // 2. OpenAssistant (h2oai): `<human>: ... <bot>: ... <human>: ...`
    if instr.trim().is_empty() && output.trim().is_empty() && input.contains("<bot>:") {
        for chunk in input.split("<human>:").skip(1) {
            if let Some((q, a)) = chunk.split_once("<bot>:") {
                out.extend(format_pair(q, a));
            }
        }
        return;
    }

    // 3. Alpaca: instrucción (+ entrada) -> salida
    if instr.trim().is_empty() || output.trim().is_empty() {
        return;
    }
    let prompt = if input.trim().is_empty() {
        instr
    } else {
        format!("{} {}", instr, input)
    };
    out.extend(format_pair(&prompt, &output));
}

#[derive(Deserialize)]
struct HumanEvalRecord {
    prompt: Option<String>,
    declaration: Option<String>,
    canonical_solution: Option<String>,
    cannonical_solution: Option<String>,
}

#[derive(Deserialize)]
struct TextRecord {
    text: Option<String>,
    story: Option<String>,
    content: Option<String>,
}

/// Convierte una línea JSONL en muestra según el formato.
fn jsonl_line_sample(line: &str, formato: Formato) -> Option<String> {
    match formato {
        Formato::HumanevalJsonl => {
            let rec: HumanEvalRecord = serde_json::from_str(line).ok()?;
            let doc = rec
                .prompt?
                .replace("/*", " ")
                .replace("*\\", " ")
                .replace("*/", " ");
            let declaration = rec.declaration?;
            let decl: Vec<&str> = declaration
                .lines()
                .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with("use "))
                .collect();
            let sol = rec.canonical_solution.or(rec.cannonical_solution)?;
            format_pair(&doc, &format!("{}\n{}", decl.join("\n"), sol))
        }
        Formato::JsonlTexto => {
            let rec: TextRecord = serde_json::from_str(line).ok()?;
            format_text(&rec.text.or(rec.story).or(rec.content)?)
        }
        Formato::InstruccionesJsonl => {
            let rec: InstructionRecord = serde_json::from_str(line).ok()?;
            let mut out = Vec::new();
            instruction_record_samples(rec, &mut out);
            out.into_iter().next()
        }
        _ => None,
    }
}

/// Carga entero un archivo JSON (array) y lo convierte en muestras.
fn load_json_samples(path: &Path, formato: Formato) -> Result<Vec<String>> {
    let raw = fs::read_to_string(path).with_context(|| format!("No se pudo leer {:?}", path))?;
    let mut out = Vec::new();
    match formato {
        Formato::InstruccionesJson => {
            let records: Vec<InstructionRecord> = serde_json::from_str(&raw)
                .with_context(|| format!("{:?} no es un JSON de instrucciones válido", path))?;
            for rec in records {
                instruction_record_samples(rec, &mut out);
            }
        }
        Formato::ExplicacionCodigoJson => {
            let records: Vec<InstructionRecord> = serde_json::from_str(&raw)
                .with_context(|| format!("{:?} no es un JSON de código explicado válido", path))?;
            for rec in records {
                let tema = rec.instruction.unwrap_or_default();
                let code = rec.input.unwrap_or_default();
                let explain = rec.output.unwrap_or_default();
                out.extend(format_pair(&format!("{}: {}", tema.trim(), explain), &code));
            }
        }
        _ => bail!("El formato {:?} no es JSON", formato),
    }
    Ok(dedup_samples(out))
}

/// Quita las muestras repetidas exactas (se queda con la primera). En oasst1 cada rama de una
/// conversación repite los turnos anteriores: el 34 % de las muestras reservadas estaban
/// también en las de entrenamiento, y la evaluación de oasst1 salía inflada.
fn dedup_samples(samples: Vec<String>) -> Vec<String> {
    use std::collections::HashSet;
    use std::hash::{Hash, Hasher};
    let mut seen: HashSet<u64> = HashSet::with_capacity(samples.len());
    samples
        .into_iter()
        .filter(|s| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            seen.insert(h.finish())
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Fuentes de muestras
// ---------------------------------------------------------------------------------------------

enum SourceKind {
    /// Archivo JSON ya convertido en memoria.
    Memory(Vec<String>),
    /// Archivo de texto / JSONL leído línea a línea.
    Stream(Option<BufReader<File>>),
}

/// Fuente cíclica de muestras de un dataset (vuelve al principio al terminar).
pub struct SampleSource {
    pub name: String,
    path: PathBuf,
    formato: Formato,
    kind: SourceKind,
    /// Posición de la próxima muestra dentro del archivo (se reinicia al dar la vuelta).
    ordinal: u64,
    /// Muestras totales leídas desde el principio (incluidas vueltas y reservadas).
    pub consumed: u64,
    /// Número de vueltas completas al archivo.
    pub epochs: u64,
    /// Vueltas máximas para entrenar (0 = sin límite).
    pub max_epochs: u64,
    /// Bytes de texto de una vuelta completa (exacto en JSON; tamaño del archivo en streaming;
    /// calculado bajo demanda en `InstruccionesJsonl` para no leer ~1.2 GB al abrir).
    pass_bytes: OnceLock<u64>,
    /// Bytes leídos en la vuelta actual (permite calcular `done_in_pass` también en streaming).
    bytes_in_pass: u64,
    /// Bytes de entrenamiento entregados en esta sesión.
    pub session_bytes: u64,
    /// Límite de bytes de entrenamiento por sesión (`max_mb` de `datasets.json`).
    pub max_train_bytes: Option<u64>,
}

impl SampleSource {
    /// Abre un archivo como fuente de muestras.
    pub fn open(name: &str, path: &Path, formato: Formato) -> Result<Self> {
        let kind = match formato {
            Formato::InstruccionesJson | Formato::ExplicacionCodigoJson => {
                let samples = load_json_samples(path, formato)?;
                if samples.is_empty() {
                    bail!("{:?} no produjo ninguna muestra válida", path);
                }
                SourceKind::Memory(samples)
            }
            _ => SourceKind::Stream(None),
        };
        let pass_bytes = OnceLock::new();
        match &kind {
            SourceKind::Memory(v) => {
                let _ = pass_bytes.set(v.iter().map(|x| x.len() as u64).sum());
            }
            // JSONL of instructions carries metadata keys the samples drop: defer the full
            // byte count until `remaining_training_bytes()` is actually queried so `evaluar`,
            // `diagnosticar`, `medir`, and `estado` start without reading ~1.2 GB of JSONL.
            SourceKind::Stream(_) if formato == Formato::InstruccionesJsonl => {}
            SourceKind::Stream(_) => {
                let _ = pass_bytes.set(std::fs::metadata(path).map(|m| m.len()).unwrap_or(0));
            }
        }
        Ok(Self {
            name: name.to_string(),
            path: path.to_path_buf(),
            formato,
            kind,
            ordinal: 0,
            consumed: 0,
            epochs: 0,
            max_epochs: 0,
            pass_bytes,
            bytes_in_pass: 0,
            session_bytes: 0,
            max_train_bytes: None,
        })
    }

    /// Bytes de texto de una vuelta completa (calculado perezosamente en `InstruccionesJsonl`).
    fn pass_bytes(&self) -> u64 {
        *self.pass_bytes.get_or_init(|| {
            if self.formato == Formato::InstruccionesJsonl {
                if let Ok(f) = File::open(&self.path) {
                    let mut reader = BufReader::with_capacity(1 << 20, f);
                    let mut total = 0u64;
                    while let Ok(Some(s)) = read_stream_sample(&mut reader, self.formato) {
                        total += s.len() as u64;
                    }
                    return total;
                }
            }
            std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0)
        })
    }

    /// Número de muestras si se conoce de antemano (solo archivos JSON).
    pub fn known_len(&self) -> Option<usize> {
        match &self.kind {
            SourceKind::Memory(v) => Some(v.len()),
            SourceKind::Stream(_) => None,
        }
    }

    /// Siguiente muestra con su posición dentro del archivo. Da la vuelta al llegar al final.
    pub fn next_sample(&mut self) -> Result<(u64, String)> {
        for _attempt in 0..2 {
            if let Some(s) = self.read_one()? {
                let ord = self.ordinal;
                self.ordinal += 1;
                self.consumed += 1;
                self.bytes_in_pass += s.len() as u64;
                return Ok((ord, s));
            }
            // Fin del archivo: volver al principio
            self.ordinal = 0;
            self.bytes_in_pass = 0;
            self.epochs += 1;
            if let SourceKind::Stream(reader) = &mut self.kind {
                *reader = None;
            }
        }
        bail!("{:?} no contiene ninguna muestra válida", self.path)
    }

    /// Bytes de entrenamiento que le quedan por dar en sus vueltas permitidas (sin las
    /// muestras reservadas), o `None` si no tiene límite de vueltas.
    pub fn remaining_training_bytes(&self) -> Option<u64> {
        let cap_left = self.max_train_bytes.map(|c| c.saturating_sub(self.session_bytes));
        if self.max_epochs == 0 {
            return cap_left;
        }
        let done_in_pass = match self.known_len() {
            Some(len) if len > 0 => self.ordinal as f64 / len as f64,
            _ => {
                let pb = self.pass_bytes();
                if pb > 0 {
                    (self.bytes_in_pass as f64 / pb as f64).min(1.0)
                } else {
                    0.0
                }
            }
        };
        let passes_left = (self.max_epochs as f64 - self.epochs as f64 - done_in_pass).max(0.0);
        let train_share = 1.0 - 1.0 / HOLDOUT_EVERY as f64;
        let by_passes = (passes_left * self.pass_bytes() as f64 * train_share) as u64;
        Some(cap_left.map_or(by_passes, |c| c.min(by_passes)))
    }

    /// `true` cuando ya se dieron todas las vueltas permitidas para entrenar, o los bytes de
    /// `max_mb` de esta sesión.
    pub fn exhausted(&self) -> bool {
        (self.max_epochs > 0 && self.epochs >= self.max_epochs) || self.max_train_bytes.is_some_and(|c| self.session_bytes >= c)
    }

    /// Siguiente muestra de entrenamiento (salta las reservadas para evaluación), o `None`
    /// si el dataset ya dio todas sus vueltas permitidas. No incrementa `consumed` ni lee
    /// muestras de la vuelta siguiente una vez agotado.
    pub fn next_training_sample(&mut self) -> Result<Option<String>> {
        let mut wrapped = false;
        loop {
            if self.exhausted() {
                return Ok(None);
            }
            if let Some(s) = self.read_one()? {
                wrapped = false;
                let ord = self.ordinal;
                self.ordinal += 1;
                self.consumed += 1;
                self.bytes_in_pass += s.len() as u64;
                if !is_holdout(ord) {
                    self.session_bytes += s.len() as u64;
                    return Ok(Some(s));
                }
            } else {
                if wrapped {
                    bail!("{:?} no contiene ninguna muestra válida", self.path);
                }
                wrapped = true;
                self.ordinal = 0;
                self.bytes_in_pass = 0;
                self.epochs += 1;
                if let SourceKind::Stream(reader) = &mut self.kind {
                    *reader = None;
                }
            }
        }
    }

    /// Avanza `n` muestras sin usarlas (para reanudar donde se dejó).
    pub fn skip(&mut self, n: u64) -> Result<()> {
        if let Some(len) = self.known_len() {
            let len = len as u64;
            self.epochs = n / len;
            self.ordinal = n % len;
            self.consumed = n;
            return Ok(());
        }
        for _ in 0..n {
            self.next_sample()?;
        }
        Ok(())
    }

    /// Lee una muestra del archivo, o `None` al llegar al final.
    fn read_one(&mut self) -> Result<Option<String>> {
        let formato = self.formato;
        match &mut self.kind {
            SourceKind::Memory(v) => Ok(v.get(self.ordinal as usize).cloned()),
            SourceKind::Stream(reader_slot) => {
                if reader_slot.is_none() {
                    let f = File::open(&self.path)
                        .with_context(|| format!("No se pudo abrir {:?}", self.path))?;
                    *reader_slot = Some(BufReader::with_capacity(256 * 1024, f));
                }
                let reader = reader_slot.as_mut().expect("reader just opened");
                read_stream_sample(reader, formato)
            }
        }
    }
}

/// Lee la siguiente muestra válida de un archivo de texto o JSONL.
fn read_stream_sample(reader: &mut BufReader<File>, formato: Formato) -> Result<Option<String>> {
    let mut line = String::new();
    let mut acc = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        let at_eof = n == 0;
        let trimmed = line.trim();

        match formato {
            Formato::HumanevalJsonl | Formato::JsonlTexto | Formato::InstruccionesJsonl => {
                if at_eof {
                    return Ok(None);
                }
                if trimmed.is_empty() {
                    continue;
                }
                if let Some(s) = jsonl_line_sample(trimmed, formato) {
                    return Ok(Some(s));
                }
            }
            _ => {
                let is_separator = match formato {
                    Formato::CuentosEndoftext => trimmed == "<|endoftext|>",
                    _ => trimmed.is_empty(),
                };
                if at_eof || is_separator {
                    if !acc.trim().is_empty() {
                        if let Some(s) = format_text(&acc) {
                            return Ok(Some(s));
                        }
                        acc.clear();
                    }
                    if at_eof {
                        return Ok(None);
                    }
                    continue;
                }
                acc.push_str(&line);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_use_protocol_and_reject_empty() {
        let s = format_pair("¿Qué es   Rust?\n", "Un lenguaje.\r\nCompilado.").unwrap();
        assert_eq!(s, "P: ¿Qué es Rust? R: Un lenguaje.\nCompilado.\u{3}");
        assert!(format_pair("  ", "x").is_none());
        assert!(format_pair("x", "").is_none());
    }

    #[test]
    fn duplicates_are_removed_in_order() {
        let v = vec!["a".to_string(), "b".to_string(), "a".to_string(), "c".to_string()];
        assert_eq!(dedup_samples(v), vec!["a", "b", "c"]);
    }

    #[test]
    fn common_holdout_follows_both_orders() {
        assert!(within_limits("P: abc R: de\u{3}", 3, 2));
        assert!(!within_limits("P: abcd R: de\u{3}", 3, 2));
        assert!(!within_limits("P: abc R: def\u{3}", 3, 2));
        assert!(within_limits("texto libre\u{3}", 1, 1));
        // Every 10th sample is too long for the old limits: the old ordinal falls behind.
        let samples: Vec<String> = (0..5000).map(|i| if i % 10 == 3 { format!("P: {} R: x\u{3}", "q".repeat(50)) } else { "P: q R: x\u{3}".to_string() }).collect();
        let (mut cur, mut old, mut both) = (HoldoutScan::new(Reserva::Actual), HoldoutScan::new(Reserva::Limites(10, 10)), HoldoutScan::new(Reserva::Comun(10, 10)));
        let (mut nc, mut no, mut nb) = (0, 0, 0);
        for (i, s) in samples.iter().enumerate() {
            let (c, o, b) = (cur.held(i as u64, s), old.held(i as u64, s), both.held(i as u64, s));
            assert_eq!(b, c && o);
            nc += c as usize;
            no += o as usize;
            nb += b as usize;
        }
        assert_eq!(nc, 100);
        assert_eq!(no, 90);
        assert!(nb < no);
    }

    #[test]
    fn instruction_jsonl_lines_become_pairs() {
        let f = Formato::InstruccionesJsonl;
        let dolly = r#"{"instruction":"What is X?","context":"X is a letter.","response":"A letter.","category":"qa"}"#;
        assert_eq!(jsonl_line_sample(dolly, f).as_deref(), Some("P: What is X? X is a letter. R: A letter.\u{3}"));
        let magic = r#"{"problem":"Write add","solution":"fn add(a: i32, b: i32) -> i32 { a + b }","lang":"rust"}"#;
        assert!(jsonl_line_sample(magic, f).unwrap().starts_with("P: Write add R: fn add"));
        let orca = r#"{"conversations":[{"from":"system","value":"Be nice."},{"from":"human","value":"Hi?"},{"from":"gpt","value":"Hello."}]}"#;
        assert_eq!(jsonl_line_sample(orca, f).as_deref(), Some("P: Hi? R: Hello.\u{3}"));
    }

    #[test]
    fn holdout_is_one_in_fifty() {
        let held = (0..1000u64).filter(|&i| is_holdout(i)).count();
        assert_eq!(held, 20);
    }

    #[test]
    fn holdout_split_is_disjoint_and_never_wraps_small_datasets() -> Result<()> {
        use std::collections::HashSet;
        use std::io::Write;
        let path = std::env::temp_dir().join("logos_cortex_holdout_disjoint_test.jsonl");
        {
            let mut f = File::create(&path)?;
            // 150 unique samples -> exactly 3 held-out samples (ordinals 49, 99, 149).
            for i in 0..150 {
                writeln!(f, r#"{{"text":"muestra unica numero {}"}}"#, i)?;
            }
        }
        let mut src = SampleSource::open("small-test", &path, Formato::JsonlTexto)?;
        let (calib, report, _scanned) = collect_holdout_split(&mut src, Reserva::Actual, 30)?;
        let _ = fs::remove_file(&path);

        assert_eq!(calib.len(), 2, "must stop after 1 pass instead of wrapping");
        assert_eq!(report.len(), 1, "must stop after 1 pass instead of wrapping");
        let cset: HashSet<&String> = calib.iter().collect();
        let rset: HashSet<&String> = report.iter().collect();
        assert_eq!(cset.len(), calib.len(), "duplicate inside calib");
        assert_eq!(rset.len(), report.len(), "duplicate inside report");
        assert!(cset.is_disjoint(&rset), "calibration and report sets leaked into each other");
        Ok(())
    }

    #[test]
    fn instruction_formats_are_detected() {
        let mut out = Vec::new();
        let alpaca: InstructionRecord =
            serde_json::from_str(r#"{"instruction":"Suma","input":"2 y 2","output":"4"}"#).unwrap();
        instruction_record_samples(alpaca, &mut out);
        let oasst: InstructionRecord = serde_json::from_str(
            r#"{"input":"<human>: Hola<bot>: Buenas<human>: Adiós<bot>: Chao"}"#,
        )
        .unwrap();
        instruction_record_samples(oasst, &mut out);
        let sharegpt: InstructionRecord = serde_json::from_str(
            r#"{"conversations":[{"from":"human","value":"Hi"},{"from":"gpt","value":"Hey"}]}"#,
        )
        .unwrap();
        instruction_record_samples(sharegpt, &mut out);
        assert_eq!(
            out,
            vec![
                "P: Suma 2 y 2 R: 4\u{3}",
                "P: Hola R: Buenas\u{3}",
                "P: Adiós R: Chao\u{3}",
                "P: Hi R: Hey\u{3}",
            ]
        );
    }

    #[test]
    fn instrucciones_jsonl_pass_bytes_is_lazy() -> Result<()> {
        use std::io::Write;
        let path = std::env::temp_dir().join("logos_cortex_lazy_jsonl_test.jsonl");
        {
            let mut f = File::create(&path)?;
            writeln!(f, r#"{{"instruction":"Hola","output":"Mundo","extra":"{}"}}"#, "x".repeat(200))?;
            writeln!(f, r#"{{"instruction":"Dos","output":"Tres","extra":"{}"}}"#, "y".repeat(200))?;
        }
        let mut src = SampleSource::open("lazy-test", &path, Formato::InstruccionesJsonl)?;
        // Must NOT have scanned the file at open time.
        assert!(src.pass_bytes.get().is_none(), "InstruccionesJsonl scanned file eagerly in open()");
        src.max_epochs = 1;
        let rem = src.remaining_training_bytes().expect("budget with max_epochs=1");
        let _ = fs::remove_file(&path);
        // Exact sample lengths: "P: Hola R: Mundo\u{3}" (17) + "P: Dos R: Tres\u{3}" (15) = 32 bytes.
        assert_eq!(src.pass_bytes.get().copied(), Some(32));
        assert!(rem > 0 && rem <= 32);
        Ok(())
    }

    #[test]
    fn streaming_done_in_pass_and_exhausted_consumed_are_exact() -> Result<()> {
        use std::io::Write;
        let path = std::env::temp_dir().join("logos_cortex_stream_exhaust_test.jsonl");
        {
            let mut f = File::create(&path)?;
            for i in 0..10 {
                writeln!(f, r#"{{"instruction":"q{}","output":"respuesta {}"}}"#, i, i)?;
            }
        }
        let mut src = SampleSource::open("stream-test", &path, Formato::InstruccionesJsonl)?;
        src.max_epochs = 1;
        let initial_rem = src.remaining_training_bytes().unwrap();
        let mut count = 0u64;
        for _ in 0..5 {
            assert!(src.next_training_sample()?.is_some());
            count += 1;
        }
        let mid_rem = src.remaining_training_bytes().unwrap();
        assert!(mid_rem < initial_rem, "streaming remaining bytes must decrease mid-pass ({mid_rem} vs {initial_rem})");
        while src.next_training_sample()?.is_some() {
            count += 1;
        }
        let _ = fs::remove_file(&path);
        assert_eq!(count, 10);
        assert_eq!(src.consumed, 10, "consumed must not increment past exhausted pass");
        assert!(src.exhausted());
        assert!(src.next_training_sample()?.is_none());
        assert_eq!(src.consumed, 10, "repeated calls after exhaustion must not change consumed");
        Ok(())
    }
}

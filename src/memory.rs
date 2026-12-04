//! # Module: `memory`
//! What Logos-Cortex keeps on the CPU: the sparse context tables (1, 2, 4, 7, 12, 24 and 48
//! bytes), the word model (`pal2`, `palP`), the per-word conversational bridge, the learned
//! lexicon (`word_df`), the stream state (histories, prompt/answer segment) and the linear
//! `confianza` mixer used as the tables-only baseline.
//!
//! The tables learn by exact counts: every byte read adds one count to the context it
//! followed in each table. There is no chaotic swarm, no hyperdimensional state and no vital
//! forces any more (V6 history in AGENTS.md).
//!
//! Sample protocol on the byte stream:
//! - Conversational samples: `P: <prompt> R: <answer>` followed by [`END_OF_SAMPLE`].
//! - External-memory conversational samples (Kaltsit / RayCull):
//!   `[MEMORIA] <context> [PREGUNTA] <prompt> [RESPUESTA] <answer>` followed by [`END_OF_SAMPLE`].
//! - Plain text samples (stories, code): `<text>` followed by [`END_OF_SAMPLE`].

use crate::context_tables::{
    ContextTables, T_BRIDGE, T_O1, T_O2, T_O4, T_O7, T_O12, T_O24, T_O48, T_W2, T_WQ, TableLog,
    context_key,
};
use anyhow::{Context, Result};
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

pub use crate::context_tables::{COUNT_LIMIT, COUNT_PRIOR};

/// Byte vocabulary size (`u8` raw stream: 0..=255).
pub const BYTE_VOCAB: usize = 256;

/// Buckets of the learned word document-frequency table (used for rarity / IDF weights).
pub const WORD_DF_BUCKETS: usize = 65536;

/// Maximum number of distinct content words kept from a prompt.
pub const MAX_PROMPT_WORDS: usize = 16;

/// Number of trailing answer bytes that, together with each prompt word, key the bridge.
pub const BRIDGE_CONTEXT_BYTES: usize = 3;

/// Byte that terminates every training sample (ASCII ETX, "end of text").
pub const END_OF_SAMPLE: u8 = 0x03;

/// Rolling history window length (12 bytes).
pub const HISTORY_LEN: usize = 12;

/// Extended rolling conversational history window length (48 bytes).
pub const CONV_HISTORY_LEN: usize = 48;

/// Checkpoint format of Logos-Cortex (V6 brains, `LOGOS_V6`, are not loadable: they store
/// the hyperdimensional state before the tables).
const CHECKPOINT_MAGIC: &[u8; 8] = b"LOGOS_C1";

/// Count added to each table for every byte read (exact counts).
pub const TABLE_AMOUNT: f32 = 1.0;

/// Number of prediction components mixed into the byte potentials.
pub const NUM_COMPONENTS: usize = 12;

/// Names of the prediction components, in the order of [`ComponentScores::c`].
pub const COMPONENT_NAMES: [&str; NUM_COMPONENTS] = [
    "1B", "2B", "4B", "7B", "12B", "24B", "48B", "puente", "sintaxis", "habituacion", "pal2",
    "palP",
];

/// Index of each component in [`ComponentScores::c`].
pub const C_BRIDGE: usize = 7;
pub const C_SYNTAX: usize = 8;
pub const C_HABIT: usize = 9;
pub const C_W2: usize = 10;
pub const C_WQ: usize = 11;

/// Starting mixing weights. The context tables and the bridge give log-probabilities, so a
/// geometric mixture starts from small positive weights; habituation is subtracted.
pub const DEFAULT_MIX: [f32; NUM_COMPONENTS] =
    [0.10, 0.15, 0.20, 0.20, 0.20, 0.15, 0.15, 0.20, 1.0, -1.0, 0.15, 0.15];

/// Number of mixing vectors kept (enough for [`MixerMode::Confianza`]: 12 x 5).
pub const MIX_SETS: usize = 60;

/// Readers whose per-byte learning rate the merged mixer keeps when training with more
/// readers (see `merge_learning`).
pub const MERGE_REFERENCE_READERS: usize = 8;
/// Bytes per reference reader and merge (8 readers x 16 KB rounds).
pub const MERGE_REFERENCE_BYTES: usize = 16 * 1024;

/// How the prediction components are combined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerMode {
    /// Hand-tuned weights ([`DEFAULT_MIX`]), never updated.
    Fija,
    /// One weight vector learned online for every context.
    Unica,
    /// One weight vector per (longest context order found in the tables: none, 4, 7, 12, 24
    /// or 48 bytes) x (inside an answer or not): 12 vectors.
    Orden,
    /// Like `Orden`, times how much the longest context can be trusted (seen < 2 times, 2..8
    /// or 8+ times, with one or several next bytes): 60 vectors.
    Confianza,
}

impl MixerMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "fija" => Some(Self::Fija),
            "unica" | "única" => Some(Self::Unica),
            "orden" => Some(Self::Orden),
            "confianza" => Some(Self::Confianza),
            _ => None,
        }
    }
    fn to_byte(self) -> u8 {
        match self {
            Self::Fija => 0,
            Self::Unica => 1,
            Self::Orden => 3,
            Self::Confianza => 4,
        }
    }
    fn from_byte(b: u8) -> Self {
        match b {
            1 => Self::Unica,
            3 => Self::Orden,
            4 => Self::Confianza,
            _ => Self::Fija,
        }
    }
}

/// Default learning rate of the online mixer (normalized update, see `update_mixer`).
pub const DEFAULT_MIXER_LR: f32 = 0.005;

/// Per-component scores for each of the 256 candidate bytes.
#[derive(Clone)]
pub struct ComponentScores {
    pub c: [[f32; BYTE_VOCAB]; NUM_COMPONENTS],
    /// 2 x (longest order found: 0 = none, 1 = 4 B, 2 = 7 B, 3 = 12 B, 4 = 24 B, 5 = 48 B)
    /// + (1 inside an answer).
    pub order_set: usize,
    /// `order_set` x 5 + confidence of the longest context found (0..4, see
    /// [`crate::context_tables::SparseTable::log_probs`]).
    pub conf_set: usize,
    /// Confidence code (0 = not found, 1..5) of each sparse table: 4, 7, 12, 24, 48 B, the
    /// bridge (1 when any prompt word had it) and the two word tables.
    pub conf: [u8; 8],
    /// Whether each sparse table had the current context (same order as `conf`).
    pub hits: [bool; 8],
}

/// Initial value of the raw-prompt fallback hash (FNV-1a offset basis).
const RAW_PROMPT_SEED: u64 = 0xCBF2_9CE4_8422_2325;

/// Context tables, lexicon, stream state and mixer.
#[derive(Clone)]
pub struct Memory {
    /// Context tables (1..48 bytes, word tables and the per-word bridge). Shared with the
    /// parallel readers during a round (`None` while detached during merges or before loading a
    /// checkpoint, avoiding dummy allocations); see [`ContextTables`].
    pub tables: Option<Arc<ContextTables>>,
    /// When false (`--tablas-mb 0`, pure-Cortex mode), table lookups return uniform `-ln(256)`
    /// and table plasticity is skipped.
    pub tables_active: bool,
    /// While `Some`, learning writes table changes here instead of into `tables` (parallel
    /// readers; the log is applied after the round).
    pub table_log: Option<TableLog>,
    /// Learned document frequency of each prompt word (Count-Min-like hashed table).
    pub word_df: Vec<f32>,
    /// Buckets of `word_df` incremented since the last merge (`None` = not logged).
    pub word_df_log: Option<Vec<u32>>,
    /// Number of conversational samples (`P: ... R:`) whose words were counted in `word_df`.
    pub conversational_samples_seen: f64,
    /// When false (chat / evaluation) reading a prompt does not update `word_df`.
    pub learning_enabled: bool,
    /// Components switched off when predicting (`--apagar`, for experiments; not saved).
    pub disabled_components: [bool; NUM_COMPONENTS],
    /// Mixing weights, one vector per mixing context (see [`MixerMode`]).
    pub mix_sets: Vec<[f32; NUM_COMPONENTS]>,
    /// How the components are combined.
    pub mixer_mode: MixerMode,
    /// Learning rate of the online mixer.
    pub mixer_lr: f32,
    /// Rolling 12-byte history buffer (`history[11]` is the most recent byte).
    pub history: [u8; HISTORY_LEN],
    /// Rolling 48-byte conversational history buffer.
    pub conv_history: [u8; CONV_HISTORY_LEN],
    /// Pre-read snapshot of `conv_history` for causal table updates.
    pub prev_conv_history: [u8; CONV_HISTORY_LEN],
    /// True while reading an external `[MEMORIA] ...` context block (Kaltsit / RayCull).
    pub in_memory_segment: bool,
    /// True for the entire turn whenever an external `[MEMORIA]` block preceded the question.
    pub has_memory_context: bool,
    /// Content bytes read inside the current `[MEMORIA]` block.
    pub memory_bytes: usize,
    /// True while reading the prompt `P: ...` or `[PREGUNTA] ...` segment before the answer marker.
    pub in_prompt_segment: bool,
    /// Content bytes read inside the current prompt segment.
    pub prompt_bytes: usize,
    /// Snapshot of `prompt_bytes` before a candidate response marker (` R: ` or `[RESPUESTA]`).
    pub prompt_bytes_before_sep: usize,
    /// True while reading the answer `R: ...` or `[RESPUESTA] ...` segment, until [`END_OF_SAMPLE`].
    pub in_response_segment: bool,
    /// Pre-read snapshot of `in_response_segment` for causal table updates.
    pub prev_in_response: bool,
    /// Incremental accent-normalized lowercase word buffer for word hashing.
    pub word_buf: [u8; 24],
    pub word_len: usize,
    /// Distinct content-word hashes of the current prompt (empty-prompt fallback: raw hash).
    pub prompt_words: Vec<u64>,
    /// Snapshot of `prompt_words.len()` before a candidate response marker so `[RESPUESTA]`
    /// never leaves `"respuesta"` in `prompt_words`.
    pub prompt_words_len_before_sep: usize,
    /// FNV-1a hash of every normalized alphanumeric byte of the current prompt.
    pub prompt_raw_hash: u64,
    /// Snapshot of `prompt_raw_hash` taken right before a candidate `" R: "` or `"[RESPUESTA]"`
    /// separator, restored when the prompt closes so protocol bytes never contaminate it.
    pub prompt_raw_hash_before_sep: u64,
    /// Optional external retrieval metadata (Kaltsit 3D hypergraph / RayCull signals) fed into
    /// `CRT3` feature slots `60..64` (zero when unused).
    pub external_memory_meta: [f32; 4],
    /// True once at least one real (non-protocol, non-leading-space) prompt byte has been read.
    pub prompt_has_content: bool,
    /// The prompt word with the highest learned rarity (0 = none), for the `wq` word table.
    pub prompt_top_word: u64,
    /// Cached normalized IDF weights of `prompt_words`, computed once when ` R: ` closes the
    /// prompt (zero heap allocations per answer byte in [`Self::component_scores`]).
    pub prompt_word_weights_cache: Vec<(u64, f32)>,
    /// Structural code balance counters (`{}` braces, `()` parens, `[]` brackets).
    pub brace_depth: i32,
    pub paren_depth: i32,
    pub bracket_depth: i32,
    /// Recent byte distribution of the stream (exponential average, habituation component).
    pub empirical_byte_dist: [f32; BYTE_VOCAB],
    /// Cumulative number of byte steps trained across all sessions.
    pub total_steps_trained: u64,
    /// The last two read bytes.
    pub prev_byte: u8,
    pub prev2_byte: u8,
    /// Answer bytes read so far in the current answer (the offset of the next answer byte).
    pub answer_offset: usize,
}

impl Memory {
    /// Memory with full-size tables (11.2 GiB).
    pub fn new() -> Self {
        Self::with_table_divisor(1)
    }

    /// Empty shell without allocated context tables (`tables: None`), used before loading a
    /// checkpoint from disk so we never allocate 11.2 GiB just to discard it immediately.
    pub fn empty_shell() -> Self {
        Self::from_tables(None, true)
    }

    /// Memory whose sparse tables are 1/`divisor` of the real size (tests).
    pub fn with_table_divisor(divisor: usize) -> Self {
        Self::from_tables(Some(Arc::new(ContextTables::new(divisor))), true)
    }

    /// Memory whose context tables are scaled to fit in `total_mib` MiB. Passing `0` enables
    /// pure-Cortex mode (`tables_active = false`, minimal placeholder tables).
    pub fn with_table_budget_mib(total_mib: usize) -> Self {
        Self::from_tables(Some(Arc::new(ContextTables::with_budget_mib(total_mib))), total_mib > 0)
    }

    fn from_tables(tables: Option<Arc<ContextTables>>, tables_active: bool) -> Self {
        Self {
            tables,
            tables_active,
            table_log: None,
            word_df: vec![0.0f32; WORD_DF_BUCKETS],
            word_df_log: None,
            conversational_samples_seen: 0.0,
            learning_enabled: true,
            disabled_components: [false; NUM_COMPONENTS],
            mix_sets: vec![DEFAULT_MIX; MIX_SETS],
            mixer_mode: MixerMode::Confianza,
            mixer_lr: DEFAULT_MIXER_LR,
            history: [b' '; HISTORY_LEN],
            conv_history: [b' '; CONV_HISTORY_LEN],
            prev_conv_history: [b' '; CONV_HISTORY_LEN],
            in_memory_segment: false,
            has_memory_context: false,
            memory_bytes: 0,
            in_prompt_segment: false,
            prompt_bytes: 0,
            prompt_bytes_before_sep: 0,
            in_response_segment: false,
            prev_in_response: false,
            word_buf: [0u8; 24],
            word_len: 0,
            prompt_words: Vec::with_capacity(MAX_PROMPT_WORDS),
            prompt_words_len_before_sep: 0,
            prompt_raw_hash: RAW_PROMPT_SEED,
            prompt_raw_hash_before_sep: RAW_PROMPT_SEED,
            external_memory_meta: [0.0; 4],
            prompt_has_content: false,
            prompt_top_word: 0,
            prompt_word_weights_cache: Vec::with_capacity(MAX_PROMPT_WORDS),
            brace_depth: 0,
            paren_depth: 0,
            bracket_depth: 0,
            empirical_byte_dist: [1.0 / (BYTE_VOCAB as f32); BYTE_VOCAB],
            total_steps_trained: 0,
            prev_byte: b' ',
            prev2_byte: b' ',
            answer_offset: 0,
        }
    }

    /// Shared reference to the loaded context tables.
    #[inline]
    pub fn tables(&self) -> &ContextTables {
        self.tables
            .as_deref()
            .expect("las tablas de contexto no están cargadas")
    }

    /// Exclusive mutable reference to the context tables (requires no shared readers).
    #[inline]
    pub fn tables_mut(&mut self) -> &mut ContextTables {
        Arc::get_mut(
            self.tables
                .as_mut()
                .expect("las tablas de contexto no están cargadas"),
        )
        .expect("las tablas están compartidas con otro lector: activa un TableLog")
    }

    /// Keys of the seven context tables for the context that ends at the last byte of
    /// `history` / `conv`: exact row indices for 1 and 2 bytes, 64-bit hashes for 4..48 bytes.
    #[inline]
    pub fn context_keys(history: &[u8; HISTORY_LEN], conv: &[u8; CONV_HISTORY_LEN]) -> [u64; 7] {
        let prev1 = history[HISTORY_LEN - 1] as u64;
        let prev2 = history[HISTORY_LEN - 2] as u64;
        [
            prev1,
            (prev2 << 8) | prev1,
            context_key(&history[HISTORY_LEN - 4..], 0x0400_0000_0000_0004),
            context_key(&history[HISTORY_LEN - 7..], 0x0700_0000_0000_0007),
            context_key(&history[HISTORY_LEN - 12..], 0x0C00_0000_0000_000C),
            context_key(&conv[CONV_HISTORY_LEN - 24..], 0x1800_0000_0000_0018),
            context_key(&conv[CONV_HISTORY_LEN - 48..], 0x3000_0000_0000_0030),
        ]
    }

    /// SplitMix64 finalizer used by every 64-bit hash in the bridge.
    #[inline]
    fn mix64(z: u64) -> u64 {
        crate::context_tables::mix64(z)
    }

    /// Hash of the last [`BRIDGE_CONTEXT_BYTES`] bytes of `history`.
    #[inline]
    pub fn bridge_context_hash(history: &[u8; HISTORY_LEN]) -> u64 {
        let mut h = 0x9E37_79B9_7F4A_7C15_u64;
        for &b in &history[HISTORY_LEN - BRIDGE_CONTEXT_BYTES..] {
            h = Self::mix64(h ^ (b as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
        }
        h
    }

    /// Key of `(prompt word, answer context)` in the bridge table.
    #[inline]
    pub fn bridge_key(word: u64, ctx_hash: u64) -> u64 {
        Self::mix64(word ^ ctx_hash.rotate_left(17) ^ 0xA5A3_5625_E79F_B12D)
    }

    /// Records a change of table `t`: into the log while it is active (parallel readers),
    /// otherwise directly into the tables.
    #[inline]
    fn learn(&mut self, t: usize, key: u64, byte: u8, amount: f32) {
        match &mut self.table_log {
            Some(log) => log.entries[t].push((key, byte, amount)),
            None => self.tables_mut().update(t, key, byte, amount),
        }
    }

    /// Bucket of a word in the document-frequency table.
    #[inline]
    pub fn word_df_bucket(word: u64) -> usize {
        (Self::mix64(word ^ 0x5851_F42D_4C95_7F2D) as usize) & (WORD_DF_BUCKETS - 1)
    }

    /// Rarity weights of the current prompt words, normalized to sum 1.
    /// Words never seen during training get weight 0 (they carry no learned association).
    pub fn prompt_word_weights(&self) -> Vec<(u64, f64)> {
        let n = self.conversational_samples_seen;
        let mut weighted: Vec<(u64, f64)> = Vec::with_capacity(self.prompt_words.len());
        for &w in &self.prompt_words {
            let df = self.word_df[Self::word_df_bucket(w)] as f64;
            if df < 1.0 {
                continue;
            }
            let idf = ((n + 1.0) / (df + 0.5)).ln().max(0.05);
            weighted.push((w, idf));
        }
        let total: f64 = weighted.iter().map(|(_, x)| x).sum();
        if total > 0.0 {
            for item in weighted.iter_mut() {
                item.1 /= total;
            }
        }
        weighted
    }

    /// Flushes the current word in `self.word_buf[..self.word_len]` into `prompt_words`
    /// if it is a content word ($\ge 2$ chars, not a function word).
    #[inline]
    pub fn flush_topic_word(&mut self) {
        if self.word_len >= 2 {
            let w = &self.word_buf[..self.word_len];
            if !is_function_word(w) {
                let mut h = 0xCBF2_9CE4_8422_2325_u64;
                for &c in w {
                    h ^= c as u64;
                    h = h.wrapping_mul(0x1000_0000_01B3);
                }
                let h = Self::mix64(h);
                if self.prompt_words.len() < MAX_PROMPT_WORDS && !self.prompt_words.contains(&h) {
                    self.prompt_words.push(h);
                }
            }
        }
        self.word_len = 0;
    }

    /// Pushes one normalized prompt character into the word buffer and the raw prompt hash.
    #[inline]
    fn push_prompt_char(&mut self, ch: u8) {
        if self.word_len < self.word_buf.len() {
            self.word_buf[self.word_len] = ch;
            self.word_len += 1;
        }
        self.prompt_raw_hash = (self.prompt_raw_hash ^ ch as u64).wrapping_mul(0x1000_0000_01B3);
    }

    /// Recomputes `prompt_word_weights_cache` (reusing its allocation) and `prompt_top_word`
    /// from the current `prompt_words`, `word_df`, and `conversational_samples_seen`.
    fn refresh_prompt_word_weights(&mut self) {
        self.prompt_word_weights_cache.clear();
        let n = self.conversational_samples_seen;
        let mut raw = [(0u64, 0.0f64); MAX_PROMPT_WORDS];
        let mut len = 0usize;
        let mut total = 0.0f64;
        for &w in &self.prompt_words {
            let df = self.word_df[Self::word_df_bucket(w)] as f64;
            if df < 1.0 {
                continue;
            }
            let idf = ((n + 1.0) / (df + 0.5)).ln().max(0.05);
            if len < MAX_PROMPT_WORDS {
                raw[len] = (w, idf);
                len += 1;
                total += idf;
            }
        }
        let mut best_w = 0u64;
        let mut best_x = 0.0f64;
        if total > 0.0 {
            for &(w, idf) in &raw[..len] {
                let norm = idf / total;
                self.prompt_word_weights_cache.push((w, norm as f32));
                if norm > best_x {
                    best_x = norm;
                    best_w = w;
                }
            }
        }
        self.prompt_top_word = best_w;
    }

    /// Called when ` R: ` or `[RESPUESTA]` closes the prompt: restores `prompt_raw_hash`,
    /// `prompt_words`, and `prompt_bytes` to before the separator, applies the function-word-only
    /// fallback, counts each prompt word once in the document-frequency table while learning,
    /// and caches the normalized IDF weights once for the entire answer.
    fn close_prompt_segment(&mut self) {
        self.word_len = 0;
        self.prompt_words.truncate(self.prompt_words_len_before_sep);
        self.prompt_raw_hash = self.prompt_raw_hash_before_sep;
        self.prompt_bytes = self.prompt_bytes_before_sep;
        self.prompt_has_content = false;
        if self.prompt_words.is_empty() && self.prompt_raw_hash != RAW_PROMPT_SEED {
            // Prompt made only of function words (e.g. "que"): key it by its raw bytes
            // instead of a shared constant, so it cannot collide with other such prompts.
            self.prompt_words.push(Self::mix64(self.prompt_raw_hash));
        }
        if self.learning_enabled && !self.prompt_words.is_empty() {
            for &w in &self.prompt_words {
                let idx = Self::word_df_bucket(w);
                self.word_df[idx] += 1.0;
                if let Some(log) = self.word_df_log.as_mut() {
                    log.push(idx as u32);
                }
            }
            self.conversational_samples_seen += 1.0;
        }
        self.refresh_prompt_word_weights();
    }

    /// Keys of the two word tables for the context that ends at the last byte of `conv`:
    /// `(w2, wq)`. Words are runs of letters, digits and UTF-8 bytes, ASCII lowercased; the
    /// partial word being written is part of both keys (with the separator before the next
    /// byte when no word is in progress). `wq` adds `topic` (the prompt's rarest word).
    #[inline]
    pub fn word_keys(conv: &[u8; CONV_HISTORY_LEN], topic: u64) -> (u64, u64) {
        #[inline]
        fn letter(b: u8) -> bool {
            b.is_ascii_alphanumeric() || b >= 0x80
        }
        #[inline]
        fn take_word(conv: &[u8], i: &mut usize) -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325_u64;
            while *i > 0 && letter(conv[*i - 1]) {
                h = (h ^ conv[*i - 1].to_ascii_lowercase() as u64).wrapping_mul(0x1000_0000_01B3);
                *i -= 1;
            }
            h
        }
        let mut i = CONV_HISTORY_LEN;
        let last = conv[i - 1];
        let partial = take_word(conv, &mut i);
        let sep = if letter(last) { 0 } else { last as u64 + 1 };
        let mut words = [0u64; 2];
        for w in words.iter_mut() {
            while i > 0 && !letter(conv[i - 1]) {
                i -= 1;
            }
            *w = take_word(conv, &mut i);
        }
        let tail = Self::mix64(partial ^ sep.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let w2 = Self::mix64(Self::mix64(Self::mix64(0x5732_0000_0000_0002 ^ words[1]) ^ words[0]) ^ tail);
        let wq = Self::mix64(Self::mix64(Self::mix64(0x5751_0000_0000_0001 ^ topic) ^ words[0]) ^ tail);
        (w2, wq)
    }

    /// True when `conv_history` ends with `<tag> ` or `<tag>\n`.
    #[inline]
    fn ends_with_tag(conv: &[u8; CONV_HISTORY_LEN], tag: &[u8]) -> bool {
        let n = tag.len();
        let last = conv[CONV_HISTORY_LEN - 1];
        (last == b' ' || last == b'\n')
            && &conv[CONV_HISTORY_LEN - 1 - n..CONV_HISTORY_LEN - 1] == tag
    }

    /// True when `conv_history` ends with an incomplete prefix of a response marker
    /// (`" R"`, `" R:"`, or any prefix of `"[RESPUESTA]"`).
    #[inline]
    fn is_response_marker_prefix(conv: &[u8; CONV_HISTORY_LEN]) -> bool {
        if conv.ends_with(b" R") || conv.ends_with(b" R:") {
            return true;
        }
        const TAG: &[u8] = b"[RESPUESTA]";
        let last = conv[CONV_HISTORY_LEN - 1];
        if !TAG.contains(&last) {
            return false;
        }
        for len in 1..=TAG.len() {
            if conv[CONV_HISTORY_LEN - len..] == TAG[..len] {
                return true;
            }
        }
        false
    }

    /// Resets per-prompt accumulators when entering `P: ` or `[PREGUNTA]`.
    #[inline]
    fn begin_prompt_segment(&mut self) {
        self.in_prompt_segment = true;
        self.prompt_has_content = false;
        self.prompt_bytes = 0;
        self.prompt_bytes_before_sep = 0;
        self.word_len = 0;
        self.prompt_words.clear();
        self.prompt_words_len_before_sep = 0;
        self.prompt_word_weights_cache.clear();
        self.prompt_raw_hash = RAW_PROMPT_SEED;
        self.prompt_raw_hash_before_sep = RAW_PROMPT_SEED;
        self.prompt_top_word = 0;
    }

    /// True when the cortex's current input byte (`prev_byte`) belongs to real prompt content
    /// (excluding `"P: "`/`"[PREGUNTA]"`, leading spaces of an empty prompt, and `" R:"`/`"[RESPUESTA]"`).
    #[inline]
    pub fn in_prompt_content(&self) -> bool {
        self.in_prompt_segment
            && self.prompt_has_content
            && !Self::is_response_marker_prefix(&self.conv_history)
    }

    /// Updates `conv_history` and the memory/prompt/answer segment state with byte `x`.
    #[inline]
    pub fn update_conversational_topic_state(&mut self, prev_raw: u8, x: u8) {
        self.conv_history.copy_within(1..CONV_HISTORY_LEN, 0);
        self.conv_history[CONV_HISTORY_LEN - 1] = x;

        if x == END_OF_SAMPLE {
            self.in_memory_segment = false;
            self.has_memory_context = false;
            self.memory_bytes = 0;
            self.in_prompt_segment = false;
            self.prompt_bytes = 0;
            self.prompt_bytes_before_sep = 0;
            self.in_response_segment = false;
            self.prompt_has_content = false;
            self.prompt_words_len_before_sep = 0;
            self.prompt_word_weights_cache.clear();
            self.external_memory_meta = [0.0; 4];
            self.word_len = 0;
            return;
        }

        // Start of an external `[MEMORIA] ` / `[MEMORIA]\n` context block (Kaltsit / RayCull).
        if !self.in_memory_segment
            && !self.in_prompt_segment
            && !self.in_response_segment
            && Self::ends_with_tag(&self.conv_history, b"[MEMORIA]")
        {
            self.in_memory_segment = true;
            self.has_memory_context = true;
            self.memory_bytes = 0;
            self.word_len = 0;
            self.prompt_words.clear();
            self.prompt_words_len_before_sep = 0;
            self.prompt_word_weights_cache.clear();
            self.prompt_raw_hash = RAW_PROMPT_SEED;
            self.prompt_raw_hash_before_sep = RAW_PROMPT_SEED;
            self.prompt_has_content = false;
            self.prompt_bytes = 0;
            self.prompt_bytes_before_sep = 0;
            self.prompt_top_word = 0;
            return;
        }

        // Inside `[MEMORIA] ...`: transition to prompt on `[PREGUNTA] ` / `[PREGUNTA]\n` or `P: `.
        if self.in_memory_segment {
            if Self::ends_with_tag(&self.conv_history, b"[PREGUNTA]") {
                self.in_memory_segment = false;
                self.memory_bytes = self.memory_bytes.saturating_sub(b"[PREGUNTA]".len());
                self.begin_prompt_segment();
                return;
            }
            if &self.conv_history[CONV_HISTORY_LEN - 3..CONV_HISTORY_LEN] == b"P: " {
                self.in_memory_segment = false;
                self.memory_bytes = self.memory_bytes.saturating_sub(2);
                self.begin_prompt_segment();
                return;
            }
            self.memory_bytes += 1;
            return;
        }

        // Start of a `P: ` or `[PREGUNTA] ` prompt segment (never re-trigger mid-prompt or in answer)
        if !self.in_prompt_segment
            && !self.in_response_segment
            && (&self.conv_history[CONV_HISTORY_LEN - 3..CONV_HISTORY_LEN] == b"P: "
                || Self::ends_with_tag(&self.conv_history, b"[PREGUNTA]"))
        {
            self.begin_prompt_segment();
            return;
        }

        // Transition from prompt into the ` R: ` or `[RESPUESTA] ` answer segment
        if self.in_prompt_segment
            && (&self.conv_history[CONV_HISTORY_LEN - 4..CONV_HISTORY_LEN] == b" R: "
                || Self::ends_with_tag(&self.conv_history, b"[RESPUESTA]"))
        {
            self.in_prompt_segment = false;
            self.in_response_segment = true;
            self.close_prompt_segment();
            return;
        }

        if self.in_prompt_segment {
            let is_sep_prefix = Self::is_response_marker_prefix(&self.conv_history);
            if x != b' ' && x != b'\n' && !is_sep_prefix {
                self.prompt_has_content = true;
            }
            if self.prompt_has_content && !is_sep_prefix {
                self.prompt_bytes += 1;
            }
            // Snapshot prompt accumulators right before a candidate `" R: "` or `"[RESPUESTA]"`
            // separator so protocol bytes never contaminate `prompt_raw_hash` or `prompt_words`.
            if prev_raw == b' ' && x == b'R' {
                self.prompt_raw_hash_before_sep = self.prompt_raw_hash;
                self.prompt_words_len_before_sep = self.prompt_words.len();
                self.prompt_bytes_before_sep = self.prompt_bytes;
            } else if x == b'[' {
                self.flush_topic_word();
                self.prompt_raw_hash_before_sep = self.prompt_raw_hash;
                self.prompt_words_len_before_sep = self.prompt_words.len();
                self.prompt_bytes_before_sep = self.prompt_bytes;
                return;
            }
            // Normalize UTF-8 Spanish accents (`0xC3 0x..`) into ASCII lowercase letters
            if prev_raw == 0xC3 {
                let folded = match x {
                    0xA1 | 0x81 => Some(b'a'),
                    0xA9 | 0x89 => Some(b'e'),
                    0xAD | 0x8D => Some(b'i'),
                    0xB3 | 0x93 => Some(b'o'),
                    0xBA | 0x9A | 0xBC | 0x9C => Some(b'u'),
                    0xB1 | 0x91 => Some(b'n'),
                    _ => None,
                };
                if let Some(ch) = folded {
                    self.push_prompt_char(ch);
                    return;
                }
            }
            if x == 0xC3 {
                return;
            }
            if x.is_ascii_alphanumeric() {
                self.push_prompt_char(x.to_ascii_lowercase());
            } else {
                self.flush_topic_word();
            }
        }
    }

    /// Advances the conversational history during autonomous generation.
    #[inline]
    pub fn advance_generation_cursor(&mut self, emitted: u8) {
        self.conv_history.copy_within(1..CONV_HISTORY_LEN, 0);
        self.conv_history[CONV_HISTORY_LEN - 1] = emitted;
    }

    /// Resets the rolling histories and segment state before reading a new, independent input.
    pub fn reset_stream_state(&mut self) {
        self.history = [b' '; HISTORY_LEN];
        self.conv_history = [b' '; CONV_HISTORY_LEN];
        self.prev_conv_history = [b' '; CONV_HISTORY_LEN];
        self.in_memory_segment = false;
        self.has_memory_context = false;
        self.memory_bytes = 0;
        self.in_prompt_segment = false;
        self.prompt_bytes = 0;
        self.prompt_bytes_before_sep = 0;
        self.in_response_segment = false;
        self.prev_in_response = false;
        self.word_len = 0;
        self.prompt_words.clear();
        self.prompt_words_len_before_sep = 0;
        self.prompt_word_weights_cache.clear();
        self.prompt_raw_hash = RAW_PROMPT_SEED;
        self.prompt_raw_hash_before_sep = RAW_PROMPT_SEED;
        self.external_memory_meta = [0.0; 4];
        self.prompt_has_content = false;
        self.prompt_top_word = 0;
        self.brace_depth = 0;
        self.paren_depth = 0;
        self.bracket_depth = 0;
        self.prev_byte = b' ';
        self.prev2_byte = b' ';
        self.answer_offset = 0;
    }

    /// Updates structural delimiter balance (`{}`, `()`, `[]`) when a byte is read.
    #[inline]
    pub fn update_delimiter_depth(&mut self, b: u8) {
        match b {
            b'{' => self.brace_depth = (self.brace_depth + 1).min(32),
            b'}' => self.brace_depth = (self.brace_depth - 1).max(0),
            b'(' => self.paren_depth = (self.paren_depth + 1).min(32),
            b')' => self.paren_depth = (self.paren_depth - 1).max(0),
            b'[' => self.bracket_depth = (self.bracket_depth + 1).min(32),
            b']' => self.bracket_depth = (self.bracket_depth - 1).max(0),
            _ => {}
        }
    }

    /// Reads byte `x`: byte frequencies, prompt/answer state, histories and code depth.
    /// Does not learn the tables (see [`Self::apply_table_plasticity`]).
    pub fn read_byte(&mut self, x: u8) {
        for p in self.empirical_byte_dist.iter_mut() {
            *p *= 0.9995;
        }
        self.empirical_byte_dist[x as usize] += 0.0005;
        let raw_prev1 = self.prev_byte;
        self.prev_conv_history = self.conv_history;
        self.prev_in_response = self.in_response_segment;
        self.update_conversational_topic_state(raw_prev1, x);
        self.answer_offset = if !self.in_response_segment || !self.prev_in_response { 0 } else { self.answer_offset + 1 };
        self.history.copy_within(1..HISTORY_LEN, 0);
        self.history[HISTORY_LEN - 1] = x;
        if x == END_OF_SAMPLE {
            self.brace_depth = 0;
            self.paren_depth = 0;
            self.bracket_depth = 0;
        }
        self.prev2_byte = self.history[HISTORY_LEN - 2];
        self.prev_byte = x;
        self.update_delimiter_depth(x);
        self.total_steps_trained = self.total_steps_trained.wrapping_add(1);
    }

    /// Computes, for every candidate next byte, the score of each prediction component
    /// (see [`COMPONENT_NAMES`]): the log-probability given by each of the seven context
    /// horizons, the per-word bridge and the two word tables, syntax balance and habituation.
    /// An unseen context gives the same value to every byte, so it adds no information.
    /// `history` is the byte context (the stream's own, or a generation probe); the 24/48-byte
    /// and word contexts come from `conv_history`.
    pub fn component_scores(&self, history: &[u8; HISTORY_LEN]) -> ComponentScores {
        let mut c = [[0.0f32; BYTE_VOCAB]; NUM_COMPONENTS];
        let prev1 = history[HISTORY_LEN - 1];

        let (order_set, conf_set, conf) = if !self.tables_active {
            // Pure-Cortex mode (`--tablas-mb 0`): all 10 tables are uniform `-ln(256)` with zero
            // cache traffic or hashing overhead.
            let uniform = -(BYTE_VOCAB as f32).ln();
            for idx in [0, 1, 2, 3, 4, 5, 6, C_BRIDGE, C_W2, C_WQ] {
                c[idx] = [uniform; BYTE_VOCAB];
            }
            let os = self.in_response_segment as usize;
            (os, os * 5, [0u8; 8])
        } else {
            // Context tables, word model, and bridge: prefetch every sparse cache line up front
            // so DRAM latency overlaps with dense 1B/2B log-probability work.
            let keys = Self::context_keys(history, &self.conv_history);
            let t = self.tables();
            t.o4.prefetch(keys[2]);
            t.o7.prefetch(keys[3]);
            t.o12.prefetch(keys[4]);
            t.o24.prefetch(keys[5]);
            t.o48.prefetch(keys[6]);
            let topic = if self.in_response_segment { self.prompt_top_word } else { 0 };
            let (kw2, kwq) = Self::word_keys(&self.conv_history, topic);
            t.w2.prefetch(kw2);
            if topic != 0 {
                t.wq.prefetch(kwq);
            }
            let weights: &[(u64, f32)] = if self.in_response_segment {
                &self.prompt_word_weights_cache
            } else {
                &[]
            };
            let mut bkeys = [0u64; MAX_PROMPT_WORDS];
            if !weights.is_empty() {
                let ctx = Self::bridge_context_hash(history);
                for (slot, &(w, _)) in bkeys.iter_mut().zip(weights.iter()) {
                    let bk = Self::bridge_key(w, ctx);
                    *slot = bk;
                    t.bridge.prefetch(bk);
                }
            }
            t.o1.log_probs(keys[0] as usize, &mut c[0]);
            t.o2.log_probs(keys[1] as usize, &mut c[1]);
            let conf5 = [
                t.o4.log_probs(keys[2], &mut c[2]),
                t.o7.log_probs(keys[3], &mut c[3]),
                t.o12.log_probs(keys[4], &mut c[4]),
                t.o24.log_probs(keys[5], &mut c[5]),
                t.o48.log_probs(keys[6], &mut c[6]),
            ];
            let hits5 = conf5.map(|x| x > 0);
            let longest = hits5.iter().rposition(|&h| h).map_or(0, |i| i + 1);
            let order_set = 2 * longest + self.in_response_segment as usize;
            let longest_conf = if longest == 0 { 0 } else { conf5[longest - 1] as usize - 1 };
            let conf_set = order_set * 5 + longest_conf;
            let mut conf = [conf5[0], conf5[1], conf5[2], conf5[3], conf5[4], 0, 0, 0];

            // Per-word bridge: each prompt word that has been seen with the current answer
            // context (last BRIDGE_CONTEXT_BYTES bytes) predicts the next byte; the predictions
            // are averaged with the cached learned rarity as weight. Words whose (word, context)
            // key is not in the table add nothing; if no word has it, the bridge is uniform.
            let mut bridge_hit = false;
            if !weights.is_empty() {
                let mut mix = [0.0f32; BYTE_VOCAB];
                let mut weight_hit = 0.0f32;
                for (&bk, &(_, weight)) in bkeys.iter().zip(weights.iter()) {
                    if t.bridge.add_probs(bk, weight, &mut mix) {
                        weight_hit += weight;
                    }
                }
                if weight_hit > 0.0 {
                    bridge_hit = true;
                    conf[5] = 1;
                    for b in 0..BYTE_VOCAB {
                        c[C_BRIDGE][b] = (mix[b] / weight_hit).max(1e-12).ln();
                    }
                }
            }
            if !bridge_hit {
                c[C_BRIDGE] = [-(BYTE_VOCAB as f32).ln(); BYTE_VOCAB];
            }

            // Word model: two previous words, and previous word + the question's rarest word.
            conf[6] = t.w2.log_probs(kw2, &mut c[C_W2]);
            if topic != 0 {
                conf[7] = t.wq.log_probs(kwq, &mut c[C_WQ]);
            } else {
                c[C_WQ] = [-(BYTE_VOCAB as f32).ln(); BYTE_VOCAB];
            }
            (order_set, conf_set, conf)
        };

        let brace_d = self.brace_depth;
        let paren_d = self.paren_depth;
        let bracket_d = self.bracket_depth;
        for b in 0..BYTE_VOCAB {
            c[C_SYNTAX][b] = match b as u8 {
                b'}' if brace_d <= 0 => -1.5,
                b')' if paren_d <= 0 => -1.5,
                b']' if bracket_d <= 0 => -1.5,
                b'}' if brace_d > 0 && prev1 == b';' => 0.35,
                b')' if paren_d > 0 => 0.20,
                _ => 0.0,
            };
            c[C_HABIT][b] = (self.empirical_byte_dist[b] * 3.6).min(0.90);
        }
        let hits = conf.map(|x| x > 0);
        ComponentScores { c, order_set, conf_set, conf, hits }
    }

    /// Combines component scores with a weight vector into 256 byte potentials.
    pub fn mix_components(scores: &ComponentScores, weights: &[f32; NUM_COMPONENTS]) -> [f32; BYTE_VOCAB] {
        let mut potentials = [0.0f32; BYTE_VOCAB];
        for (comp, &w) in scores.c.iter().zip(weights.iter()) {
            if w == 0.0 {
                continue;
            }
            for (p, &v) in potentials.iter_mut().zip(comp.iter()) {
                *p += w * v;
            }
        }
        potentials
    }

    /// Index of the mixing vector for these scores.
    fn mix_set(&self, scores: &ComponentScores) -> usize {
        match self.mixer_mode {
            MixerMode::Orden => scores.order_set,
            MixerMode::Confianza => scores.conf_set,
            _ => 0,
        }
    }

    /// Mixing weights in use for these scores.
    pub fn active_mix(&self, scores: &ComponentScores) -> [f32; NUM_COMPONENTS] {
        let mut w = match self.mixer_mode {
            MixerMode::Fija => DEFAULT_MIX,
            _ => self.mix_sets[self.mix_set(scores)],
        };
        for (x, &off) in w.iter_mut().zip(self.disabled_components.iter()) {
            if off {
                *x = 0.0;
            }
        }
        w
    }

    /// Byte potentials of the tables-only model for the context `history`.
    pub fn predict(&self, history: &[u8; HISTORY_LEN]) -> [f32; BYTE_VOCAB] {
        let scores = self.component_scores(history);
        Self::mix_components(&scores, &self.active_mix(&scores))
    }

    /// Online mixer update (single-layer logistic regression on the true byte):
    /// softmax(potentials) is the predicted distribution, and each weight moves toward the
    /// components that scored the true byte higher than they scored on average.
    /// The step is normalized by the size of that difference so the rate does not depend
    /// on the scale of the tables.
    pub fn update_mixer(&mut self, scores: &ComponentScores, potentials: &[f32; BYTE_VOCAB], target: u8) {
        if self.mixer_mode == MixerMode::Fija || !self.learning_enabled {
            return;
        }
        let max = potentials.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
        let mut probs = [0.0f32; BYTE_VOCAB];
        let mut total = 0.0f32;
        for (p, &v) in probs.iter_mut().zip(potentials.iter()) {
            *p = (v - max).exp();
            total += *p;
        }
        let mut grad = [0.0f32; NUM_COMPONENTS];
        let mut norm = 1.0f32;
        for (i, comp) in scores.c.iter().enumerate() {
            let expected: f32 = comp.iter().zip(probs.iter()).map(|(c, p)| c * p).sum::<f32>() / total;
            grad[i] = comp[target as usize] - expected;
            norm += grad[i] * grad[i];
        }
        let set = self.mix_set(scores);
        let step = self.mixer_lr / norm;
        for (w, g) in self.mix_sets[set].iter_mut().zip(grad.iter()) {
            *w = (*w + step * g).clamp(-20.0, 20.0);
        }
    }

    /// Exact-count learning of the byte just read (call after [`Self::read_byte`]):
    /// `target_byte` gains [`TABLE_AMOUNT`] in the context it followed in every table, the word
    /// tables and (inside an answer) the bridge, under each prompt word.
    pub fn apply_table_plasticity(&mut self, pre_history: &[u8; HISTORY_LEN], target_byte: u8) {
        if !self.tables_active {
            return;
        }
        let amount = TABLE_AMOUNT;
        let keys = Self::context_keys(pre_history, &self.prev_conv_history);
        const TABLES: [usize; 7] = [T_O1, T_O2, T_O4, T_O7, T_O12, T_O24, T_O48];
        for (&t, &key) in TABLES.iter().zip(keys.iter()) {
            self.learn(t, key, target_byte, amount);
        }

        // Word model.
        let topic = if self.prev_in_response { self.prompt_top_word } else { 0 };
        let (kw2, kwq) = Self::word_keys(&self.prev_conv_history, topic);
        self.learn(T_W2, kw2, target_byte, amount);
        if topic != 0 {
            self.learn(T_WQ, kwq, target_byte, amount);
        }

        // Per-word conversational bridge, only while reading an answer (`R: ...`).
        if self.prev_in_response && !self.prompt_words.is_empty() {
            let ctx = Self::bridge_context_hash(pre_history);
            for i in 0..self.prompt_words.len() {
                let key = Self::bridge_key(self.prompt_words[i], ctx);
                self.learn(T_BRIDGE, key, target_byte, amount);
            }
        }
    }

    /// Saves the tables, lexicon, mixer and stream position atomically. `extra` is written at
    /// the end as an optional block (the cortex weights).
    pub fn save_checkpoint(&self, path: &Path, extra: Option<&dyn Fn(&mut dyn Write) -> Result<()>>) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp_path = path.with_extension("bin.tmp");
        {
            let file = File::create(&tmp_path)
                .with_context(|| format!("No se pudo crear {:?}", tmp_path))?;
            let mut w = BufWriter::with_capacity(1024 * 1024, file);
            w.write_all(CHECKPOINT_MAGIC)?;
            w.write_all(&self.total_steps_trained.to_le_bytes())?;
            w.write_all(&self.history)?;
            w.write_all(&self.conv_history)?;
            write_f32_slice(&mut w, &self.empirical_byte_dist)?;
            let t = self.tables();
            t.write_to(&mut w)?;
            t.write_word_tables(&mut w)?;
            write_f32_slice(&mut w, &self.word_df)?;
            w.write_all(&self.conversational_samples_seen.to_le_bytes())?;
            w.write_all(&[self.mixer_mode.to_byte()])?;
            w.write_all(&self.mixer_lr.to_le_bytes())?;
            w.write_all(&(self.mix_sets.len() as u32).to_le_bytes())?;
            for set in &self.mix_sets {
                write_f32_slice(&mut w, set)?;
            }
            if let Some(f) = extra {
                f(&mut w)?;
            }
            w.flush()?;
        }
        fs::rename(&tmp_path, path).with_context(|| format!("No se pudo terminar {:?}", path))?;
        Ok(())
    }

    /// Reads only the header of a checkpoint: bytes trained.
    pub fn read_checkpoint_header(path: &Path) -> Result<u64> {
        let mut r = BufReader::new(File::open(path).with_context(|| format!("No se pudo abrir {:?}", path))?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CHECKPOINT_MAGIC {
            anyhow::bail!("{:?} no es un cerebro de Logos-Cortex ({})", path, String::from_utf8_lossy(&magic));
        }
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    /// Opens `path`, verifies `LOGOS_C1`, seeks past all tables and mixer arrays without
    /// allocating them, and returns `(total_steps_trained, reader)` positioned at the optional
    /// trailing Cortex block.
    fn seek_to_cortex_block(path: &Path) -> Result<(u64, BufReader<File>)> {
        let file = File::open(path).with_context(|| format!("No se pudo abrir {:?}", path))?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CHECKPOINT_MAGIC {
            anyhow::bail!("{:?} no es un cerebro de Logos-Cortex ({})", path, String::from_utf8_lossy(&magic));
        }
        let mut u64_buf = [0u8; 8];
        r.read_exact(&mut u64_buf)?;
        let steps = u64::from_le_bytes(u64_buf);
        let pre_table_bytes = (HISTORY_LEN + CONV_HISTORY_LEN + BYTE_VOCAB * std::mem::size_of::<f32>()) as i64;
        r.seek(SeekFrom::Current(pre_table_bytes))?;
        ContextTables::skip_all_in(&mut r)?;
        // word_df (f32 * WORD_DF_BUCKETS) + conversational_samples_seen (f64) + mixer_mode (u8) + mixer_lr (f32)
        let post_table_bytes = (WORD_DF_BUCKETS * std::mem::size_of::<f32>() + 8 + 1 + 4) as i64;
        r.seek(SeekFrom::Current(post_table_bytes))?;
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let n_sets = u32::from_le_bytes(b4) as u64;
        let mix_bytes = n_sets
            .checked_mul((NUM_COMPONENTS * std::mem::size_of::<f32>()) as u64)
            .ok_or_else(|| anyhow::anyhow!("desbordamiento al saltar mix_sets"))?;
        r.seek(SeekFrom::Current(mix_bytes as i64))?;
        Ok((steps, r))
    }

    /// Reads the step count and optional Cortex header of a checkpoint in O(1) RAM/time
    /// (without loading the context tables).
    pub fn read_checkpoint_summary(path: &Path) -> Result<(u64, Option<crate::cortex::CortexHeader>)> {
        let (steps, mut r) = Self::seek_to_cortex_block(path)?;
        let hdr = crate::cortex::Cortex::read_header_from(&mut r)?;
        Ok((steps, hdr))
    }

    /// Loads ONLY the trailing Cortex block from a `LOGOS_C1` checkpoint in O(1) table RAM
    /// (used to graft a Colab-trained `CRT3` Cortex onto local 11.2 GiB tables).
    pub fn read_cortex_from_checkpoint(path: &Path) -> Result<Option<crate::cortex::Cortex>> {
        let (_steps, mut r) = Self::seek_to_cortex_block(path)?;
        crate::cortex::Cortex::read_from(&mut r)
    }

    /// Loads a `LOGOS_C1` checkpoint and returns the reader positioned at the optional block
    /// that follows (the cortex weights, if any).
    pub fn load_checkpoint(&mut self, path: &Path) -> Result<BufReader<File>> {
        let file = File::open(path).with_context(|| format!("No se pudo abrir el cerebro {:?}", path))?;
        let mut r = BufReader::with_capacity(1024 * 1024, file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CHECKPOINT_MAGIC {
            anyhow::bail!(
                "{:?} usa otro formato ({}): Logos-Cortex no carga cerebros V6. Entrena con `logos entrenar --desde-cero`",
                path,
                String::from_utf8_lossy(&magic)
            );
        }
        let mut u64_buf = [0u8; 8];
        r.read_exact(&mut u64_buf)?;
        // Free any previously held tables BEFORE allocating from checkpoint geometry to avoid
        // doubling peak RAM when loading brains with a different table budget.
        self.tables = None;
        self.prompt_word_weights_cache.clear();
        self.total_steps_trained = u64::from_le_bytes(u64_buf);
        r.read_exact(&mut self.history)?;
        self.prev2_byte = self.history[HISTORY_LEN - 2];
        self.prev_byte = self.history[HISTORY_LEN - 1];
        r.read_exact(&mut self.conv_history)?;
        read_f32_slice(&mut r, &mut self.empirical_byte_dist)?;
        let loaded_tables = ContextTables::read_all_from(&mut r)?;
        self.tables_active = !loaded_tables.is_minimal_empty();
        self.tables = Some(Arc::new(loaded_tables));
        read_f32_slice(&mut r, &mut self.word_df)?;
        r.read_exact(&mut u64_buf)?;
        self.conversational_samples_seen = f64::from_le_bytes(u64_buf);
        let mut mode = [0u8; 1];
        r.read_exact(&mut mode)?;
        self.mixer_mode = MixerMode::from_byte(mode[0]);
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        self.mixer_lr = f32::from_le_bytes(b4);
        r.read_exact(&mut b4)?;
        let n_sets = u32::from_le_bytes(b4) as usize;
        self.mix_sets = vec![DEFAULT_MIX; n_sets.max(MIX_SETS)];
        for set in self.mix_sets.iter_mut().take(n_sets) {
            read_f32_slice(&mut r, set)?;
        }
        Ok(r)
    }
}

impl Default for Memory {
    fn default() -> Self {
        Self::new()
    }
}

/// Multi-stream training support: several readers learn from different samples on their own
/// copy of the memory, then their learning is merged back into one brain.
impl Memory {
    /// Merges what `workers` learned since each of them was a copy of `self` (the tables are
    /// merged separately through their logs).
    /// - Word frequencies: the sum of every worker's change.
    /// - Mixer: the summed changes scaled by 1 / min(N, max(8, round / 16 KB)). Averaging made
    ///   it learn N times slower per byte with many readers; summing without scale diverged
    ///   (V6 measurements in AGENTS.md).
    /// - Byte distribution: the mean change. Counters: the sum of the increments.
    pub fn merge_learning(&mut self, workers: &[&Memory], round_bytes: u64) {
        if workers.is_empty() {
            return;
        }
        let n = workers.len() as f32;
        let others: Vec<&[f32]> = workers.iter().map(|w| w.word_df.as_slice()).collect();
        merge_slices(&mut self.word_df, &others, 1.0, 0.0, f32::MAX);
        let per_merge = (round_bytes as f32 / MERGE_REFERENCE_BYTES as f32).max(MERGE_REFERENCE_READERS as f32);
        let learned = 1.0 / n.min(per_merge);
        for s in 0..self.mix_sets.len() {
            let others: Vec<&[f32]> = workers.iter().map(|w| w.mix_sets[s].as_slice()).collect();
            merge_slices(&mut self.mix_sets[s], &others, learned, -20.0, 20.0);
        }
        let others: Vec<&[f32]> = workers.iter().map(|w| w.empirical_byte_dist.as_slice()).collect();
        merge_slices(&mut self.empirical_byte_dist, &others, 1.0 / n, 0.0, 1.0);
        let base_samples = self.conversational_samples_seen;
        let base_steps = self.total_steps_trained;
        for w in workers {
            self.conversational_samples_seen += w.conversational_samples_seen - base_samples;
            self.total_steps_trained =
                self.total_steps_trained.wrapping_add(w.total_steps_trained.wrapping_sub(base_steps));
        }
    }

    /// Many-stream `--cortex` training: merges what `workers` learned besides the tables, using
    /// the `word_df_log` of each worker (only the buckets it incremented) instead of whole slices.
    /// Skips the legacy linear mixer (`mix_sets`), which `--cortex` does not train.
    pub fn merge_stream_learning(&mut self, workers: &[&Memory]) {
        if workers.is_empty() {
            return;
        }
        let n = workers.len() as f32;
        for w in workers {
            for &i in w.word_df_log.as_deref().unwrap_or(&[]) {
                self.word_df[i as usize] += 1.0;
            }
        }
        let others: Vec<&[f32]> = workers.iter().map(|w| w.empirical_byte_dist.as_slice()).collect();
        merge_slices(&mut self.empirical_byte_dist, &others, 1.0 / n, 0.0, 1.0);
        let base_samples = self.conversational_samples_seen;
        let base_steps = self.total_steps_trained;
        for w in workers {
            self.conversational_samples_seen += w.conversational_samples_seen - base_samples;
            self.total_steps_trained =
                self.total_steps_trained.wrapping_add(w.total_steps_trained.wrapping_sub(base_steps));
        }
    }

    /// Many-stream `--cortex` training: copies the merged learning back into a stream's memory.
    /// `touched` = every `word_df` bucket any worker incremented in this round.
    pub fn copy_stream_learning_from(&mut self, src: &Memory, touched: &[u32]) {
        for &i in touched {
            self.word_df[i as usize] = src.word_df[i as usize];
        }
        if let Some(log) = self.word_df_log.as_mut() {
            log.clear();
        }
        self.empirical_byte_dist = src.empirical_byte_dist;
        self.conversational_samples_seen = src.conversational_samples_seen;
        self.total_steps_trained = src.total_steps_trained;
        if self.in_response_segment {
            self.refresh_prompt_word_weights();
        }
    }

    /// Copies every learned part from `src` except the context tables (shared through
    /// [`Memory::tables`]), keeping this memory's own stream state.
    pub fn copy_learning_from(&mut self, src: &Memory) {
        self.word_df.copy_from_slice(&src.word_df);
        self.mix_sets.clone_from(&src.mix_sets);
        self.empirical_byte_dist = src.empirical_byte_dist;
        self.conversational_samples_seen = src.conversational_samples_seen;
        self.total_steps_trained = src.total_steps_trained;
        if self.in_response_segment {
            self.refresh_prompt_word_weights();
        }
    }

    /// Takes over the stream state of `src` (histories, segment state), so a saved brain
    /// continues from a real stream position.
    pub fn adopt_stream_state(&mut self, src: &Memory) {
        self.history = src.history;
        self.conv_history = src.conv_history;
        self.prev_conv_history = src.prev_conv_history;
        self.in_memory_segment = src.in_memory_segment;
        self.has_memory_context = src.has_memory_context;
        self.memory_bytes = src.memory_bytes;
        self.in_prompt_segment = src.in_prompt_segment;
        self.prompt_bytes = src.prompt_bytes;
        self.prompt_bytes_before_sep = src.prompt_bytes_before_sep;
        self.in_response_segment = src.in_response_segment;
        self.prev_in_response = src.prev_in_response;
        self.word_buf = src.word_buf;
        self.word_len = src.word_len;
        self.prompt_words.clone_from(&src.prompt_words);
        self.prompt_words_len_before_sep = src.prompt_words_len_before_sep;
        self.prompt_word_weights_cache.clone_from(&src.prompt_word_weights_cache);
        self.prompt_raw_hash = src.prompt_raw_hash;
        self.prompt_raw_hash_before_sep = src.prompt_raw_hash_before_sep;
        self.external_memory_meta = src.external_memory_meta;
        self.prompt_has_content = src.prompt_has_content;
        self.prompt_top_word = src.prompt_top_word;
        self.brace_depth = src.brace_depth;
        self.paren_depth = src.paren_depth;
        self.bracket_depth = src.bracket_depth;
        self.prev_byte = src.prev_byte;
        self.prev2_byte = src.prev2_byte;
        self.answer_offset = src.answer_offset;
    }
}

/// `base[i] += scale * Σ_k (others[k][i] - base[i])`, clamped to `[lo, hi]`. Runs in parallel
/// over chunks; the sum over workers is always in the same order, so results are deterministic.
fn merge_slices(base: &mut [f32], others: &[&[f32]], scale: f32, lo: f32, hi: f32) {
    const CHUNK: usize = 1 << 16;
    base.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
        let off = ci * CHUNK;
        for (j, b) in chunk.iter_mut().enumerate() {
            let b0 = *b;
            let mut delta = 0.0f32;
            for o in others {
                delta += o[off + j] - b0;
            }
            *b = (b0 + scale * delta).clamp(lo, hi);
        }
    });
}

/// Spanish and English grammatical function words and courtesy formulas. They carry no
/// topic, so they are not used as bridge keys. Content words (verbs, nouns, ...) are kept
/// and weighted by their learned rarity instead of being filtered by hand.
#[inline]
fn is_function_word(w: &[u8]) -> bool {
    matches!(
        w,
        // Spanish: articles, prepositions, pronouns, conjunctions, auxiliaries, question words
        b"de" | b"la" | b"el" | b"en" | b"un" | b"es" | b"al" | b"lo" | b"se" | b"su"
            | b"sus" | b"mi" | b"mis" | b"tu" | b"tus" | b"si" | b"no" | b"ya" | b"me"
            | b"te" | b"le" | b"les" | b"nos" | b"ni" | b"yo" | b"que" | b"cual" | b"cuales"
            | b"como" | b"donde" | b"cuando" | b"quien" | b"cuanto" | b"por" | b"para"
            | b"con" | b"una" | b"uno" | b"unos" | b"unas" | b"los" | b"las" | b"del"
            | b"son" | b"fue" | b"era" | b"hay" | b"mas" | b"muy" | b"pero" | b"sin"
            | b"sobre" | b"entre" | b"hasta" | b"desde" | b"este" | b"esta" | b"estos"
            | b"estas" | b"ese" | b"esa" | b"eso" | b"esos" | b"esas" | b"ha" | b"he"
            // Spanish courtesy formulas
            | b"hola" | b"favor" | b"puedes" | b"podrias" | b"quiero" | b"necesito"
            | b"gracias" | b"porfa"
            // English
            | b"in" | b"on" | b"at" | b"to" | b"of" | b"is" | b"it" | b"as" | b"be"
            | b"by" | b"or" | b"an" | b"do" | b"if" | b"my" | b"so" | b"up" | b"we"
            | b"what" | b"which" | b"where" | b"when" | b"who" | b"how" | b"why" | b"the"
            | b"and" | b"for" | b"with" | b"from" | b"that" | b"this" | b"are" | b"was"
            | b"were" | b"have" | b"has" | b"had" | b"can" | b"could" | b"would"
            | b"should" | b"please" | b"hello" | b"hi" | b"you" | b"your"
    )
}

/// Dot product of two equal-length slices with 16 independent accumulators, which lets the
/// compiler use SIMD instead of one long serial chain of additions.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 16;
    let mut acc = [0.0f32; LANES];
    let ca = a.chunks_exact(LANES);
    let cb = b.chunks_exact(LANES);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..LANES {
            acc[i] += x[i] * y[i];
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        sum += x * y;
    }
    sum
}

pub(crate) fn write_f32_slice<W: Write + ?Sized>(w: &mut W, slice: &[f32]) -> std::io::Result<()> {
    let byte_len = std::mem::size_of_val(slice);
    let byte_slice = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, byte_len) };
    w.write_all(byte_slice)
}

pub(crate) fn read_f32_slice<R: Read + ?Sized>(r: &mut R, slice: &mut [f32]) -> std::io::Result<()> {
    let byte_len = std::mem::size_of_val(slice);
    let byte_slice = unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr() as *mut u8, byte_len) };
    r.read_exact(byte_slice)
}

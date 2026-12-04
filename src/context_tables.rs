//! # Module: `context_tables`
//! Context tables of Project-Logos: for each context (the last 1, 2, 4, 7, 12, 24 or 48 bytes,
//! or a prompt word + the last answer bytes for the bridge) they count which byte came next.
//!
//! - Orders 1 and 2 are **dense and exact**: one row of 256 counts per possible context
//!   (256 and 65 536 rows), so they never collide.
//! - Orders 4 and longer, and the bridge, are **sparse**: a set-associative hash table whose
//!   slots keep a 16-bit tag of the context (to tell real hits from collisions) and only the
//!   few next bytes that context really had, plus an *escape* count with the mass of the bytes
//!   that were pushed out of the slot. Measured on 8.3 MB of the training mix: 19 next bytes
//!   cover 99.3 % of what follows a 4-byte context, 9 cover 98.4 % after 7 bytes and 4 cover
//!   98.6–100 % after 12, 24 and 48 bytes.
//! - When a new context finds its set full it only replaces the weakest slot if it has been
//!   seen more often than that slot holds (TinyLFU admission, Einziger et al. 2017): 76–96 % of
//!   the contexts of 12 bytes or more appear only once, and without this every one of them
//!   would push out a context that repeats.
//!
//! The tables are shared by the parallel readers: during a round they only read them and
//! write their changes to a [`TableLog`], which is applied afterwards in a fixed order.

use anyhow::Result;
use rayon::prelude::*;
use std::io::{Read, Write};

/// Byte vocabulary size.
const VOCAB: usize = 256;

/// A row of a dense table is halved when its total exceeds this (measured at 20 MB: 1024 ->
/// 2.245 BPB, 8192 -> 2.182, 65536 -> 2.162).
pub const COUNT_LIMIT: f32 = 65536.0;

/// Additive prior of every count: an unseen context predicts every byte with 1/256.
pub const COUNT_PRIOR: f32 = 0.4;

/// Sparse counts are `u16` fixed point: one learning unit (a plasticity amount of 1.0) is
/// this many steps. The smallest amount (0.1) becomes 2 steps; a slot holds up to 4 096 units
/// before it is halved.
const COUNT_UNIT: f32 = 16.0;

/// Saturation value of the 4-bit admission counters.
const SKETCH_MAX: u8 = 15;

/// Number of tables in [`ContextTables`] (and per-table logs in a [`TableLog`]).
pub const NUM_TABLES: usize = 10;

/// Index of each table inside [`ContextTables`] and [`TableLog`].
pub const T_O1: usize = 0;
pub const T_O2: usize = 1;
pub const T_O4: usize = 2;
pub const T_O7: usize = 3;
pub const T_O12: usize = 4;
pub const T_O24: usize = 5;
pub const T_O48: usize = 6;
pub const T_BRIDGE: usize = 7;
pub const T_W2: usize = 8;
pub const T_WQ: usize = 9;

/// Memory given to each sparse table, in MiB: 4 B, 7 B, 12 B, 24 B, 48 B and bridge. Each
/// budget includes its admission counters. With the word tables and the 64 MiB dense 2-byte
/// table, 8.2 GiB. At 235 MB with the earlier 4 GiB split (256, 1024, 896, 768, 512, 512)
/// 24 B and 48 B were 100 % full, the bridge 98 % and 12 B 79 %, while 4 B used 19 % and
/// 7 B 27 %: the memory moved from the short orders to the long ones.
/// Logos-Cortex, for 600-800 MB of dialogue (11.2 GiB in total): the bridge 1 -> 2 GiB (77.5 %
/// full at 235 MB with 89 MB of chat; it only learns from answers) and 12 B 1.5 -> 2 GiB (54 %
/// at 235 MB; found in 60-90 % of held-out bytes). 24 and 48 B stay: they are full, but a
/// 48-byte context appears in only ~5 % of held-out bytes and hiding them from the cortex
/// costs +0.04 BPB. Brains keep the sizes they were saved with (`read_from`).
pub const SPARSE_BUDGET_MIB: [usize; 6] = [128, 512, 2048, 1536, 1536, 2048];

/// Memory of the two word tables, in MiB: last two words (`w2`) and last word + the prompt's
/// rarest word (`wq`). They are stored in an optional block at the end of the checkpoint.
/// Logos-Cortex: `w2` 1 -> 1.5 GiB and `wq` 1 -> 2 GiB (92 % and 90 % full at 235 MB; `wq`
/// carries the question into the answer).
pub const WORD_BUDGET_MIB: [usize; 2] = [1536, 2048];

// -------------------------------------------------------------------------------------------
// Dense tables (orders 1 and 2)
// -------------------------------------------------------------------------------------------

/// Dense count table: for each row (an exact context), counts of the 256 next bytes and their
/// total. Rows are halved when the total exceeds [`COUNT_LIMIT`].
#[derive(Clone)]
pub struct CountTable {
    pub cells: Vec<f32>,
    pub totals: Vec<f32>,
}

impl CountTable {
    pub fn new(rows: usize) -> Self {
        Self {
            cells: vec![0.0; rows * VOCAB],
            totals: vec![0.0; rows],
        }
    }

    /// Adds `amount` to `byte` in `row`, halving the row if its total grows past the limit.
    #[inline]
    pub fn add(&mut self, row: usize, byte: u8, amount: f32) {
        let cells = &mut self.cells[row * VOCAB..(row + 1) * VOCAB];
        cells[byte as usize] += amount;
        self.totals[row] += amount;
        if self.totals[row] > COUNT_LIMIT {
            for c in cells.iter_mut() {
                *c *= 0.5;
            }
            self.totals[row] *= 0.5;
        }
    }

    /// Log-probabilities of the 256 next bytes in `row`, with the additive prior.
    /// Returns `true` if the row has ever been seen.
    #[inline]
    pub fn log_probs(&self, row: usize, out: &mut [f32; VOCAB]) -> bool {
        let cells = &self.cells[row * VOCAB..(row + 1) * VOCAB];
        let denom = (self.totals[row] + VOCAB as f32 * COUNT_PRIOR).ln();
        let empty = COUNT_PRIOR.ln() - denom;
        for (o, &c) in out.iter_mut().zip(cells.iter()) {
            *o = if c > 0.0 { (c + COUNT_PRIOR).ln() - denom } else { empty };
        }
        self.totals[row] > 0.0
    }

    #[inline]
    fn update(&mut self, row: usize, byte: u8, amount: f32) {
        if amount > 0.0 {
            self.add(row, byte, amount);
        }
    }

    fn write_to(&self, w: &mut impl Write) -> Result<()> {
        write_f32s(w, &self.cells)?;
        write_f32s(w, &self.totals)
    }

    fn read_new(rows: usize, r: &mut impl Read) -> Result<Self> {
        let mut table = Self::new(rows);
        read_f32s(r, &mut table.cells)?;
        read_f32s(r, &mut table.totals)?;
        Ok(table)
    }

    fn skip_in<R: std::io::Seek>(rows: usize, r: &mut R) -> Result<()> {
        let bytes = ((rows * VOCAB + rows) * std::mem::size_of::<f32>()) as i64;
        r.seek(std::io::SeekFrom::Current(bytes))?;
        Ok(())
    }

    pub fn approx_bytes(&self) -> usize {
        (self.cells.len() + self.totals.len()) * std::mem::size_of::<f32>()
    }
}

// -------------------------------------------------------------------------------------------
// Sparse tables (orders 4..48 and the bridge)
// -------------------------------------------------------------------------------------------

/// One context in a sparse table: its tag, the escape mass and up to `N` (byte, count) pairs.
/// `P` padding bytes make the size a divisor of a cache line. Layout without implicit padding
/// (all `u16` first, then the `u8`), so it can be written to disk as raw bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Slot<const N: usize, const P: usize> {
    /// 16 bits of the context hash; 0 = empty slot.
    tag: u16,
    /// Mass (in [`COUNT_UNIT`] steps) of the next bytes pushed out of this slot.
    escape: u16,
    /// Count of each pair (0 = free pair).
    counts: [u16; N],
    /// Next byte of each pair.
    bytes: [u8; N],
    _pad: [u8; P],
}

impl<const N: usize, const P: usize> Slot<N, P> {
    const EMPTY: Self = Self {
        tag: 0,
        escape: 0,
        counts: [0; N],
        bytes: [0; N],
        _pad: [0; P],
    };

    /// Total mass in [`COUNT_UNIT`] steps.
    #[inline]
    fn total(&self) -> u32 {
        self.escape as u32 + self.counts.iter().map(|&c| c as u32).sum::<u32>()
    }

    /// Halves every count and the escape (pairs that reach 0 become free).
    fn halve(&mut self) {
        self.escape >>= 1;
        for c in self.counts.iter_mut() {
            *c >>= 1;
        }
    }

    /// Adds `units` to `byte`. If the byte has no pair and none is free, the weakest pair is
    /// replaced and its count goes to the escape mass.
    fn add(&mut self, byte: u8, units: u16) {
        if self.total() + units as u32 > u16::MAX as u32 {
            self.halve();
        }
        let mut free = None;
        let mut weakest = 0usize;
        for i in 0..N {
            if self.counts[i] > 0 && self.bytes[i] == byte {
                self.counts[i] = self.counts[i].saturating_add(units);
                return;
            }
            if self.counts[i] == 0 && free.is_none() {
                free = Some(i);
            }
            if self.counts[i] < self.counts[weakest] {
                weakest = i;
            }
        }
        let i = match free {
            Some(i) => i,
            None => {
                self.escape = self.escape.saturating_add(self.counts[weakest]);
                weakest
            }
        };
        self.bytes[i] = byte;
        self.counts[i] = units;
    }

    /// Log-probabilities of the 256 next bytes. The escape mass is spread evenly over the
    /// bytes that have no pair.
    fn log_probs(&self, out: &mut [f32; VOCAB]) {
        let mut listed = 0usize;
        let mut mass = self.escape as f32;
        for i in 0..N {
            if self.counts[i] > 0 {
                listed += 1;
                mass += self.counts[i] as f32;
            }
        }
        let denom = (mass / COUNT_UNIT + VOCAB as f32 * COUNT_PRIOR).ln();
        let other = self.escape as f32 / COUNT_UNIT / (VOCAB - listed).max(1) as f32;
        out.fill((other + COUNT_PRIOR).ln() - denom);
        for i in 0..N {
            if self.counts[i] > 0 {
                out[self.bytes[i] as usize] =
                    (self.counts[i] as f32 / COUNT_UNIT + COUNT_PRIOR).ln() - denom;
            }
        }
    }

    /// Confidence code of this context (see [`SparseTable::log_probs`]).
    fn confidence(&self) -> u8 {
        let n = self.total() as f32 / COUNT_UNIT;
        let listed = self.counts.iter().filter(|&&c| c > 0).count();
        let single = listed == 1 && self.escape == 0;
        if n < 2.0 {
            1
        } else if n < 8.0 {
            2 + single as u8
        } else {
            4 + single as u8
        }
    }

    /// Probability of each listed byte and of every unlisted byte: `(pairs, other)`.
    fn probs(&self) -> ([(u8, f32); N], usize, f32) {
        let mut pairs = [(0u8, 0.0f32); N];
        let mut n = 0usize;
        let mut mass = self.escape as f32;
        for i in 0..N {
            if self.counts[i] > 0 {
                mass += self.counts[i] as f32;
            }
        }
        let denom = mass / COUNT_UNIT + VOCAB as f32 * COUNT_PRIOR;
        for i in 0..N {
            if self.counts[i] > 0 {
                pairs[n] = (self.bytes[i], (self.counts[i] as f32 / COUNT_UNIT + COUNT_PRIOR) / denom);
                n += 1;
            }
        }
        let other = (self.escape as f32 / COUNT_UNIT / (VOCAB - n).max(1) as f32 + COUNT_PRIOR) / denom;
        (pairs, n, other)
    }
}

/// `W` slots that share a cache line (or two adjacent lines): one hash lookup reads them all.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct SlotSet<const N: usize, const P: usize, const W: usize> {
    ways: [Slot<N, P>; W],
}

/// Set-associative sparse table with TinyLFU admission.
#[derive(Clone)]
pub struct SparseTable<const N: usize, const P: usize, const W: usize> {
    sets: Vec<SlotSet<N, P, W>>,
    /// Admission counters (4-bit, two hashes, conservative update), aged by halving.
    sketch: Vec<u8>,
    sketch_mask: usize,
    sketch_adds: u64,
    /// Contexts that replaced another one (diagnostics, not saved).
    pub evictions: u64,
    /// New contexts that were not admitted (diagnostics, not saved).
    pub refusals: u64,
}

/// 4 B contexts: 20 next bytes per slot (64 B), 2 slots per set.
pub type Sparse20 = SparseTable<20, 0, 2>;
/// 7 B contexts: 9 next bytes per slot (32 B), 2 slots per set.
pub type Sparse9 = SparseTable<9, 1, 2>;
/// 12/24/48 B contexts and the bridge: 4 next bytes per slot (16 B), 4 slots per set.
pub type Sparse4 = SparseTable<4, 0, 4>;

impl<const N: usize, const P: usize, const W: usize> SparseTable<N, P, W> {
    const SLOT_BYTES: usize = 4 + 3 * N + P;

    /// Table that fits in `budget_bytes` (slots + admission counters).
    pub fn new(budget_bytes: usize) -> Self {
        assert_eq!(std::mem::size_of::<Slot<N, P>>(), Self::SLOT_BYTES);
        assert_eq!(
            std::mem::size_of::<SlotSet<N, P, W>>(),
            W * Self::SLOT_BYTES,
            "a slot set must fill whole cache lines"
        );
        let per_set = W * (Self::SLOT_BYTES + 1);
        let n_sets = (budget_bytes / per_set).max(1);
        Self::with_geometry(n_sets, prev_power_of_two(n_sets * W))
    }

    fn with_geometry(n_sets: usize, sketch_len: usize) -> Self {
        Self {
            sets: vec![SlotSet { ways: [Slot::EMPTY; W] }; n_sets],
            sketch: vec![0u8; sketch_len],
            sketch_mask: sketch_len - 1,
            sketch_adds: 0,
            evictions: 0,
            refusals: 0,
        }
    }

    /// Set index (from the high 48 bits) and tag (from the low 16 bits, never 0).
    #[inline]
    fn locate(&self, key: u64) -> (usize, u16) {
        let set = (((key >> 16) as u128 * self.sets.len() as u128) >> 48) as usize;
        let tag = (key as u16).max(1);
        (set, tag)
    }

    /// Asks the CPU to start loading the set of `key` (several lookups can then overlap).
    #[inline]
    pub fn prefetch(&self, key: u64) {
        let (set, _) = self.locate(key);
        prefetch_ptr(&self.sets[set] as *const _ as *const i8);
    }

    #[inline]
    fn find(&self, key: u64) -> Option<&Slot<N, P>> {
        let (set, tag) = self.locate(key);
        self.sets[set].ways.iter().find(|s| s.tag == tag)
    }

    /// Log-probabilities of the next byte after the context `key`, and how much the context
    /// can be trusted: 0 = not in the table (uniform distribution), 1 = seen less than 2
    /// times, 2/3 = 2..8 times with several / a single next byte, 4/5 = 8 or more times with
    /// several / a single next byte.
    #[inline]
    pub fn log_probs(&self, key: u64, out: &mut [f32; VOCAB]) -> u8 {
        match self.find(key) {
            Some(slot) => {
                slot.log_probs(out);
                slot.confidence()
            }
            None => {
                out.fill(-(VOCAB as f32).ln());
                0
            }
        }
    }

    /// Adds the probabilities of the context `key` times `weight` to `acc`. Returns `false`
    /// (and adds nothing) when the context is not in the table.
    #[inline]
    pub fn add_probs(&self, key: u64, weight: f32, acc: &mut [f32; VOCAB]) -> bool {
        let Some(slot) = self.find(key) else {
            return false;
        };
        let (pairs, n, other) = slot.probs();
        let base = weight * other;
        for a in acc.iter_mut() {
            *a += base;
        }
        for &(b, p) in &pairs[..n] {
            acc[b as usize] += weight * (p - other);
        }
        true
    }

    /// Learns that `byte` followed the context `key` (`amount` > 0).
    pub fn update(&mut self, key: u64, byte: u8, amount: f32) {
        if amount <= 0.0 {
            return;
        }
        let units = (amount * COUNT_UNIT).round().clamp(1.0, u16::MAX as f32) as u16;
        let (set, tag) = self.locate(key);
        if let Some(idx) = self.sets[set].ways.iter().position(|s| s.tag == tag) {
            self.sketch_touch(set, tag);
            self.sets[set].ways[idx].add(byte, units);
            return;
        }
        // New context: admit into a free slot, or compare candidate vs. weakest resident in
        // the SAME aged TinyLFU sketch domain (`(set, tag)` fingerprints).
        let (prev_seen, seen) = self.sketch_touch(set, tag);
        let free = self.sets[set].ways.iter().position(|s| s.tag == 0);
        let target = match free {
            Some(i) => i,
            None => {
                let mut best_i = 0usize;
                let mut best_est = self.sketch_estimate(set, self.sets[set].ways[0].tag);
                let mut best_tot = self.sets[set].ways[0].total();
                for i in 1..W {
                    let s = &self.sets[set].ways[i];
                    let est = self.sketch_estimate(set, s.tag);
                    let tot = s.total();
                    if est < best_est || (est == best_est && tot < best_tot) {
                        best_i = i;
                        best_est = est;
                        best_tot = tot;
                    }
                }
                if seen > best_est {
                    self.evictions += 1;
                    best_i
                } else if prev_seen == SKETCH_MAX && best_est == SKETCH_MAX {
                    // Both candidate and victim saturated the 4-bit counter: age the victim
                    // in buckets not shared with the candidate so cold saturated entries cannot
                    // freeze the set permanently.
                    let victim_tag = self.sets[set].ways[best_i].tag;
                    if self.sketch_decay_against(set, victim_tag, tag) {
                        self.refusals += 1;
                        return;
                    }
                    self.evictions += 1;
                    best_i
                } else {
                    self.refusals += 1;
                    return;
                }
            }
        };
        let slot = &mut self.sets[set].ways[target];
        *slot = Slot::EMPTY;
        slot.tag = tag;
        slot.add(byte, units);
    }

    /// Two hash positions of `(set, tag)` in the TinyLFU admission sketch. Keying by
    /// `(set, tag)` lets us estimate both candidate and resident victims in the same aged domain.
    #[inline]
    fn sketch_indices(&self, set: usize, tag: u16) -> (usize, usize) {
        let id = ((set as u64) << 16) | (tag as u64);
        let h = mix64(id ^ 0x2545_F491_4F6C_DD1D);
        ((h as usize) & self.sketch_mask, ((h >> 32) as usize) & self.sketch_mask)
    }

    #[inline]
    fn sketch_estimate(&self, set: usize, tag: u16) -> u8 {
        let (i1, i2) = self.sketch_indices(set, tag);
        self.sketch[i1].min(self.sketch[i2])
    }

    /// Decrements a saturated victim's sketch counters in buckets not shared with `cand_tag`.
    /// Returns `true` if at least one bucket was decremented, `false` if both buckets collided.
    fn sketch_decay_against(&mut self, set: usize, victim_tag: u16, cand_tag: u16) -> bool {
        let (v1, v2) = self.sketch_indices(set, victim_tag);
        let (c1, c2) = self.sketch_indices(set, cand_tag);
        let mut decayed = false;
        if v1 != c1 && v1 != c2 && self.sketch[v1] > 0 {
            self.sketch[v1] -= 1;
            decayed = true;
        }
        if v2 != v1 && v2 != c1 && v2 != c2 && self.sketch[v2] > 0 {
            self.sketch[v2] -= 1;
            decayed = true;
        }
        decayed
    }

    /// Counts one more sighting of `(set, tag)` in the admission counters and returns
    /// `(estimate_before, estimate_after)` in the post-aging epoch.
    fn sketch_touch(&mut self, set: usize, tag: u16) -> (u8, u8) {
        let (i1, i2) = self.sketch_indices(set, tag);
        let m = self.sketch[i1].min(self.sketch[i2]);
        if m < SKETCH_MAX {
            if self.sketch[i1] == m {
                self.sketch[i1] += 1;
            }
            if self.sketch[i2] == m {
                self.sketch[i2] += 1;
            }
        }
        let mut prev = m;
        let mut after = (m + 1).min(SKETCH_MAX);
        self.sketch_adds += 1;
        if self.sketch_adds >= 10 * self.sketch.len() as u64 {
            self.sketch.iter_mut().for_each(|c| *c >>= 1);
            self.sketch_adds = 0;
            after = self.sketch[i1].min(self.sketch[i2]);
            prev = after;
        }
        (prev, after)
    }

    /// `(slots in use, total slots)`.
    pub fn occupancy(&self) -> (u64, u64) {
        let used = self
            .sets
            .par_iter()
            .map(|s| s.ways.iter().filter(|w| w.tag != 0).count() as u64)
            .sum();
        (used, (self.sets.len() * W) as u64)
    }

    fn write_to(&self, w: &mut impl Write) -> Result<()> {
        w.write_all(&(self.sets.len() as u64).to_le_bytes())?;
        w.write_all(&(self.sketch.len() as u64).to_le_bytes())?;
        w.write_all(&self.sketch_adds.to_le_bytes())?;
        // SAFETY: `SlotSet` is `repr(C)` made of `u16`/`u8` arrays with no padding (checked in
        // `new`), so its memory is plain initialized bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self.sets.as_ptr() as *const u8,
                std::mem::size_of_val(self.sets.as_slice()),
            )
        };
        for chunk in bytes.chunks(64 << 20) {
            w.write_all(chunk)?;
        }
        w.write_all(&self.sketch)?;
        Ok(())
    }

    /// Reads geometry first from `r` and allocates the table once with its exact checkpoint size.
    fn read_new(r: &mut impl Read) -> Result<Self> {
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf)?;
        let n_sets = u64::from_le_bytes(buf) as usize;
        r.read_exact(&mut buf)?;
        let sketch_len = u64::from_le_bytes(buf) as usize;
        r.read_exact(&mut buf)?;
        let sketch_adds = u64::from_le_bytes(buf);
        anyhow::ensure!(
            n_sets > 0 && sketch_len.is_power_of_two(),
            "tabla dispersa con geometría inválida en el checkpoint"
        );
        let mut table = Self::with_geometry(n_sets, sketch_len);
        table.sketch_adds = sketch_adds;
        // SAFETY: see `write_to`; every bit pattern is a valid `u16`/`u8`.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                table.sets.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(table.sets.as_slice()),
            )
        };
        for chunk in bytes.chunks_mut(64 << 20) {
            r.read_exact(chunk)?;
        }
        r.read_exact(&mut table.sketch)?;
        Ok(table)
    }

    /// Skips a serialized sparse table without allocating its slots or sketch.
    fn skip_in<R: Read + std::io::Seek>(r: &mut R) -> Result<()> {
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf)?;
        let n_sets = u64::from_le_bytes(buf);
        r.read_exact(&mut buf)?;
        let sketch_len = u64::from_le_bytes(buf);
        r.read_exact(&mut buf)?;
        let _sketch_adds = u64::from_le_bytes(buf);
        anyhow::ensure!(
            n_sets > 0 && sketch_len.is_power_of_two(),
            "tabla dispersa con geometría inválida en el checkpoint"
        );
        let skip = n_sets
            .checked_mul(std::mem::size_of::<SlotSet<N, P, W>>() as u64)
            .and_then(|x| x.checked_add(sketch_len))
            .ok_or_else(|| anyhow::anyhow!("desbordamiento al saltar tabla dispersa"))?;
        r.seek(std::io::SeekFrom::Current(skip as i64))?;
        Ok(())
    }

    pub fn approx_bytes(&self) -> usize {
        std::mem::size_of_val(self.sets.as_slice()) + self.sketch.len()
    }

    pub fn num_sets(&self) -> usize {
        self.sets.len()
    }
}

// -------------------------------------------------------------------------------------------
// All tables together, and the per-reader change log
// -------------------------------------------------------------------------------------------

/// Every context table of a brain.
#[derive(Clone)]
pub struct ContextTables {
    /// 1 byte of context (exact, 256 rows).
    pub o1: CountTable,
    /// 2 bytes of context (exact, 65 536 rows).
    pub o2: CountTable,
    pub o4: Sparse20,
    pub o7: Sparse9,
    pub o12: Sparse4,
    pub o24: Sparse4,
    pub o48: Sparse4,
    /// Per-word bridge: key = hash(prompt word, last answer bytes).
    pub bridge: Sparse4,
    /// Word model: key = hash(two previous words, current partial word).
    pub w2: Sparse9,
    /// Word model tied to the question: key = hash(the prompt's rarest word, previous word,
    /// current partial word). Only inside an answer.
    pub wq: Sparse9,
}

/// Changes recorded by a parallel reader during a round, one list per table:
/// `(context key, next byte, amount)`.
#[derive(Clone, Default)]
pub struct TableLog {
    pub entries: [Vec<(u64, u8, f32)>; NUM_TABLES],
}

impl TableLog {
    pub fn clear(&mut self) {
        for e in self.entries.iter_mut() {
            e.clear();
        }
    }
}

impl ContextTables {
    /// Tables with the sparse budgets of [`SPARSE_BUDGET_MIB`] divided by `divisor`
    /// (1 = the real 11.2 GiB brain; tests use a small fraction).
    pub fn new(divisor: usize) -> Self {
        let mib = |i: usize| (SPARSE_BUDGET_MIB[i] << 20) / divisor.max(1);
        Self {
            o1: CountTable::new(VOCAB),
            o2: CountTable::new(VOCAB * VOCAB),
            o4: Sparse20::new(mib(0)),
            o7: Sparse9::new(mib(1)),
            o12: Sparse4::new(mib(2)),
            o24: Sparse4::new(mib(3)),
            o48: Sparse4::new(mib(4)),
            bridge: Sparse4::new(mib(5)),
            w2: Sparse9::new((WORD_BUDGET_MIB[0] << 20) / divisor.max(1)),
            wq: Sparse9::new((WORD_BUDGET_MIB[1] << 20) / divisor.max(1)),
        }
    }

    /// Tables scaled proportionally to fit within `total_mib` MiB (including the ~64.5 MiB
    /// dense 1B/2B tables required by `LOGOS_C1`). Passing `0` allocates minimal 1-set sparse
    /// tables (~1 KiB sparse overhead) for pure-Cortex training (e.g. Google Colab).
    pub fn with_budget_mib(total_mib: usize) -> Self {
        if total_mib == 0 {
            return Self {
                o1: CountTable::new(VOCAB),
                o2: CountTable::new(VOCAB * VOCAB),
                o4: Sparse20::new(0),
                o7: Sparse9::new(0),
                o12: Sparse4::new(0),
                o24: Sparse4::new(0),
                o48: Sparse4::new(0),
                bridge: Sparse4::new(0),
                w2: Sparse9::new(0),
                wq: Sparse9::new(0),
            };
        }
        const DENSE_MIB: usize = 65;
        let sparse_total_bytes = total_mib.saturating_sub(DENSE_MIB) << 20;
        let weight_sum: usize = SPARSE_BUDGET_MIB.iter().sum::<usize>() + WORD_BUDGET_MIB.iter().sum::<usize>();
        let alloc = |w: usize| -> usize {
            if sparse_total_bytes == 0 {
                64 << 10
            } else {
                ((sparse_total_bytes as u128 * w as u128) / weight_sum as u128).max(64 << 10) as usize
            }
        };
        Self {
            o1: CountTable::new(VOCAB),
            o2: CountTable::new(VOCAB * VOCAB),
            o4: Sparse20::new(alloc(SPARSE_BUDGET_MIB[0])),
            o7: Sparse9::new(alloc(SPARSE_BUDGET_MIB[1])),
            o12: Sparse4::new(alloc(SPARSE_BUDGET_MIB[2])),
            o24: Sparse4::new(alloc(SPARSE_BUDGET_MIB[3])),
            o48: Sparse4::new(alloc(SPARSE_BUDGET_MIB[4])),
            bridge: Sparse4::new(alloc(SPARSE_BUDGET_MIB[5])),
            w2: Sparse9::new(alloc(WORD_BUDGET_MIB[0])),
            wq: Sparse9::new(alloc(WORD_BUDGET_MIB[1])),
        }
    }

    /// True when tables are minimal 1-set placeholders with zero learned counts (pure-Cortex).
    pub fn is_minimal_empty(&self) -> bool {
        self.o4.num_sets() <= 1
            && self.o12.num_sets() <= 1
            && self.bridge.num_sets() <= 1
            && self.o1.totals.iter().all(|&t| t == 0.0)
    }

    /// Approximate heap memory occupied by all 10 tables, in bytes.
    pub fn approx_bytes(&self) -> usize {
        self.o1.approx_bytes()
            + self.o2.approx_bytes()
            + self.o4.approx_bytes()
            + self.o7.approx_bytes()
            + self.o12.approx_bytes()
            + self.o24.approx_bytes()
            + self.o48.approx_bytes()
            + self.bridge.approx_bytes()
            + self.w2.approx_bytes()
            + self.wq.approx_bytes()
    }

    /// Applies one change to table `t`.
    #[inline]
    pub fn update(&mut self, t: usize, key: u64, byte: u8, amount: f32) {
        match t {
            T_O1 => self.o1.update(key as usize, byte, amount),
            T_O2 => self.o2.update(key as usize, byte, amount),
            T_O4 => self.o4.update(key, byte, amount),
            T_O7 => self.o7.update(key, byte, amount),
            T_O12 => self.o12.update(key, byte, amount),
            T_O24 => self.o24.update(key, byte, amount),
            T_O48 => self.o48.update(key, byte, amount),
            T_BRIDGE => self.bridge.update(key, byte, amount),
            T_W2 => self.w2.update(key, byte, amount),
            _ => self.wq.update(key, byte, amount),
        }
    }

    /// Applies the logs of every reader, in reader order, one thread per table. The result
    /// does not depend on thread timing.
    pub fn apply_logs(&mut self, logs: &[&TableLog]) {
        fn run<F: FnMut(u64, u8, f32)>(logs: &[&TableLog], t: usize, mut f: F) {
            for log in logs {
                for &(k, b, a) in &log.entries[t] {
                    f(k, b, a);
                }
            }
        }
        let Self { o1, o2, o4, o7, o12, o24, o48, bridge, w2, wq } = self;
        rayon::scope(|s| {
            s.spawn(|_| run(logs, T_O1, |k, b, a| o1.update(k as usize, b, a)));
            s.spawn(|_| run(logs, T_O2, |k, b, a| o2.update(k as usize, b, a)));
            s.spawn(|_| run(logs, T_O4, |k, b, a| o4.update(k, b, a)));
            s.spawn(|_| run(logs, T_O7, |k, b, a| o7.update(k, b, a)));
            s.spawn(|_| run(logs, T_O12, |k, b, a| o12.update(k, b, a)));
            s.spawn(|_| run(logs, T_O24, |k, b, a| o24.update(k, b, a)));
            s.spawn(|_| run(logs, T_O48, |k, b, a| o48.update(k, b, a)));
            s.spawn(|_| run(logs, T_BRIDGE, |k, b, a| bridge.update(k, b, a)));
            s.spawn(|_| run(logs, T_W2, |k, b, a| w2.update(k, b, a)));
            s.spawn(|_| run(logs, T_WQ, |k, b, a| wq.update(k, b, a)));
        });
    }

    /// Occupancy of each sparse table: `(name, used, total, evictions, refusals)`.
    pub fn occupancy(&self) -> Vec<(&'static str, u64, u64, u64, u64)> {
        let mut v = Vec::new();
        let (u, t) = self.o4.occupancy();
        v.push(("4B", u, t, self.o4.evictions, self.o4.refusals));
        let (u, t) = self.o7.occupancy();
        v.push(("7B", u, t, self.o7.evictions, self.o7.refusals));
        for (name, tab) in [("12B", &self.o12), ("24B", &self.o24), ("48B", &self.o48), ("puente", &self.bridge)] {
            let (u, t) = tab.occupancy();
            v.push((name, u, t, tab.evictions, tab.refusals));
        }
        for (name, tab) in [("pal2", &self.w2), ("palP", &self.wq)] {
            let (u, t) = tab.occupancy();
            v.push((name, u, t, tab.evictions, tab.refusals));
        }
        v
    }

    pub fn write_to(&self, w: &mut impl Write) -> Result<()> {
        self.o1.write_to(w)?;
        self.o2.write_to(w)?;
        self.o4.write_to(w)?;
        self.o7.write_to(w)?;
        self.o12.write_to(w)?;
        self.o24.write_to(w)?;
        self.o48.write_to(w)?;
        self.bridge.write_to(w)
    }

    /// The word tables, written apart from the others so that brains saved before them load.
    pub fn write_word_tables(&self, w: &mut impl Write) -> Result<()> {
        self.w2.write_to(w)?;
        self.wq.write_to(w)
    }

    /// Reads all 10 tables (`o1..bridge` followed by `w2`, `wq`) in checkpoint order, reading
    /// each sparse table's geometry from the stream before allocating so no memory is wasted.
    pub fn read_all_from(r: &mut impl Read) -> Result<Self> {
        Ok(Self {
            o1: CountTable::read_new(VOCAB, r)?,
            o2: CountTable::read_new(VOCAB * VOCAB, r)?,
            o4: Sparse20::read_new(r)?,
            o7: Sparse9::read_new(r)?,
            o12: Sparse4::read_new(r)?,
            o24: Sparse4::read_new(r)?,
            o48: Sparse4::read_new(r)?,
            bridge: Sparse4::read_new(r)?,
            w2: Sparse9::read_new(r)?,
            wq: Sparse9::read_new(r)?,
        })
    }

    /// Seeks past all 10 serialized tables in `r` without allocating them (used to inspect or
    /// graft the trailing Cortex block in O(1) memory and time).
    pub fn skip_all_in<R: Read + std::io::Seek>(r: &mut R) -> Result<()> {
        CountTable::skip_in(VOCAB, r)?;
        CountTable::skip_in(VOCAB * VOCAB, r)?;
        Sparse20::skip_in(r)?;
        Sparse9::skip_in(r)?;
        Sparse4::skip_in(r)?;
        Sparse4::skip_in(r)?;
        Sparse4::skip_in(r)?;
        Sparse4::skip_in(r)?;
        Sparse9::skip_in(r)?;
        Sparse9::skip_in(r)?;
        Ok(())
    }
}

// -------------------------------------------------------------------------------------------
// Helpers
// -------------------------------------------------------------------------------------------

/// SplitMix64 finalizer.
#[inline]
pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// 64-bit hash of a byte context, distinct for each `seed` (one seed per order).
#[inline]
pub fn context_key(bytes: &[u8], seed: u64) -> u64 {
    let mut h = seed;
    for chunk in bytes.chunks(8) {
        let mut word = 0u64;
        for (i, &b) in chunk.iter().enumerate() {
            word |= (b as u64) << (8 * i);
        }
        h = mix64(h ^ word).wrapping_add(chunk.len() as u64);
    }
    mix64(h)
}

fn prev_power_of_two(n: usize) -> usize {
    if n <= 1 { 1 } else { 1usize << (usize::BITS - 1 - n.leading_zeros()) }
}

#[inline]
fn prefetch_ptr(p: *const i8) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: prefetching never faults, whatever the address.
        #[allow(unused_unsafe)]
        unsafe {
            std::arch::x86_64::_mm_prefetch(p, std::arch::x86_64::_MM_HINT_T0);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}

fn write_f32s(w: &mut impl Write, data: &[f32]) -> Result<()> {
    let mut buf = Vec::with_capacity(data.len().min(1 << 20) * 4);
    for chunk in data.chunks(1 << 20) {
        buf.clear();
        for v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

fn read_f32s(r: &mut impl Read, data: &mut [f32]) -> Result<()> {
    let mut buf = vec![0u8; data.len().min(1 << 20) * 4];
    for chunk in data.chunks_mut(1 << 20) {
        let bytes = &mut buf[..chunk.len() * 4];
        r.read_exact(bytes)?;
        for (v, b) in chunk.iter_mut().zip(bytes.chunks_exact(4)) {
            *v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_slot_learns_and_escapes() {
        let mut t = Sparse4::new(1 << 16);
        let key = context_key(b"hola mundo", 7);
        for _ in 0..10 {
            t.update(key, b'a', 1.0);
        }
        t.update(key, b'b', 1.0);
        let mut lp = [0.0f32; VOCAB];
        assert!(t.log_probs(key, &mut lp) > 0);
        assert!(lp[b'a' as usize] > lp[b'b' as usize]);
        assert!(lp[b'b' as usize] > lp[b'z' as usize]);
        // Five distinct next bytes in a 4-pair slot: the weakest goes to the escape mass.
        for b in [b'c', b'd', b'e'] {
            t.update(key, b, 1.0);
        }
        let slot = t.find(key).unwrap();
        assert!(slot.escape > 0);
        let sum: f32 = {
            let (pairs, n, other) = slot.probs();
            pairs[..n].iter().map(|p| p.1).sum::<f32>() + other * (VOCAB - n) as f32
        };
        assert!((sum - 1.0).abs() < 1e-4, "probabilities sum to {}", sum);
        // An unknown context is a miss with a uniform distribution.
        assert_eq!(t.log_probs(context_key(b"otra cosa", 7), &mut lp), 0);
        assert!((lp[0] + (VOCAB as f32).ln()).abs() < 1e-6);
    }

    #[test]
    fn admission_protects_repeated_contexts() {
        // One set with 4 ways: fill it with contexts seen 3 times, then a flood of contexts seen
        // once must not push them out.
        let mut t = SparseTable::<4, 0, 4>::with_geometry(1, 1 << 12);
        let keys: Vec<u64> = (0..4u64).map(|i| mix64(i + 1)).collect();
        for &k in &keys {
            for _ in 0..3 {
                t.update(k, b'x', 1.0);
            }
        }
        for i in 0..1000u64 {
            t.update(mix64(10_000 + i), b'y', 1.0);
        }
        for &k in &keys {
            assert!(t.find(k).is_some(), "a repeated context was evicted by singletons");
        }
        assert_eq!(t.evictions, 0);
        // A context seen more often than a resident one gets in.
        let newcomer = mix64(99_999);
        for _ in 0..5 {
            t.update(newcomer, b'z', 1.0);
        }
        assert!(t.find(newcomer).is_some());
    }

    #[test]
    fn admission_does_not_freeze_after_saturation() {
        // One set with 4 ways: saturate all 4 slots well past SKETCH_MAX (15), so the old
        // `seen <= weakest.total() / COUNT_UNIT` rule would have frozen the set permanently.
        let mut t = SparseTable::<4, 0, 4>::with_geometry(1, 1 << 12);
        let residents: Vec<u64> = (0..4u64).map(|i| mix64(100 + i)).collect();
        for &k in &residents {
            for _ in 0..30 {
                t.update(k, b'a', 1.0);
            }
        }
        // A flood of 60 distinct singletons must still be rejected (no thrashing).
        for i in 0..60u64 {
            t.update(mix64(20_000 + i), b'b', 1.0);
        }
        assert_eq!(t.evictions, 0, "singletons must not evict saturated residents");
        for &k in &residents {
            assert!(t.find(k).is_some());
        }
        // Now push >50 new repeated entries (and a hot newcomer) into the saturated set:
        // residents are cold, so admission must unfreeze and admit hot newcomers.
        for i in 0..55u64 {
            let k = mix64(50_000 + i);
            for _ in 0..18 {
                t.update(k, b'c', 1.0);
            }
        }
        let hot = mix64(999_999);
        for _ in 0..25 {
            t.update(hot, b'z', 1.0);
        }
        assert!(t.evictions > 0, "saturated set stayed permanently frozen");
        assert!(t.find(hot).is_some(), "hot newcomer was not admitted into saturated set");
    }

    #[test]
    fn logs_apply_like_direct_updates() {
        let mut direct = ContextTables::new(4096);
        let mut via_log = direct.clone();
        let mut logs = vec![TableLog::default(), TableLog::default()];
        for i in 0..2000u64 {
            let t = (i % NUM_TABLES as u64) as usize;
            let key = if t == T_O1 { i % 256 } else if t == T_O2 { i % 65536 } else { mix64(i % 97) };
            let amount = if i % 5 == 0 { 0.5 } else { 1.0 };
            let byte = (i % 7) as u8;
            direct.update(t, key, byte, amount);
            logs[(i / 1000) as usize].entries[t].push((key, byte, amount));
        }
        let refs: Vec<&TableLog> = logs.iter().collect();
        via_log.apply_logs(&refs);
        let mut a = [0.0f32; VOCAB];
        let mut b = [0.0f32; VOCAB];
        for i in 0..97u64 {
            let k = mix64(i);
            direct.o12.log_probs(k, &mut a);
            via_log.o12.log_probs(k, &mut b);
            assert_eq!(a, b);
        }
        assert_eq!(direct.o2.cells, via_log.o2.cells);
    }
}

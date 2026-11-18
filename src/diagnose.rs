//! `logos diagnosticar`: how the question reaches the answer in a brain with a cortex.
//!
//! On the held-out conversational samples (the same ones `evaluar` reports), without training:
//! 1. How much the answer depends on its question: answer BPB with its own question, with the
//!    question of another sample, with the question vector switched off, and without the
//!    question tables (bridge and palP), by stretch of the answer.
//! 2. Where the loss is: question bytes against answer bytes, and the mean table gates.
//! 3. Why answers are short: the end byte at false ends (after `.`/`!`/`?` inside an answer)
//!    and at the real end, its probability when generation stopped by itself, and greedy
//!    decoding with rules that hold the end byte back.

use anyhow::{Result, bail};
use rayon::prelude::*;

use crate::cortex::{Cortex, CortexState, K_TABLES, TABLE_NAMES};
use crate::datasets::HoldoutScan;
use crate::memory::{BYTE_VOCAB, ComponentScores, END_OF_SAMPLE, HISTORY_LEN, Memory};
use crate::trainer::{EndRule, GenAcc, LogosTrainer, StopReason, WeightedSource, ends_with_protocol_marker, generate_answer_rule, nll_at, read_input_into};

/// Answer stretches (bytes since ` R: `).
const BUCKETS: [(usize, usize); 4] = [(0, 16), (16, 64), (64, 128), (128, usize::MAX)];
const BUCKET_NAMES: [&str; 4] = ["0-15", "16-63", "64-127", "128+"];

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Own,
    Other,
    NoQ,
    NoQuestionTables,
}

/// One byte of a walked sample.
struct Rec {
    in_answer: bool,
    offset: usize,
    bits: f64,
    p_end: f64,
    end_argmax: bool,
    prev: u8,
    target: u8,
    gates: Vec<f32>,
}

/// The bridge and palP tables (the ones keyed by the question) count as not found.
fn drop_question_tables(scores: &mut ComponentScores) {
    let uniform = -(BYTE_VOCAB as f32).ln();
    scores.c[crate::memory::C_BRIDGE] = [uniform; BYTE_VOCAB];
    scores.c[crate::memory::C_WQ] = [uniform; BYTE_VOCAB];
    scores.conf[5] = 0;
    scores.conf[7] = 0;
    scores.hits[5] = false;
    scores.hits[7] = false;
}

/// Reads `P: <question> R: <answer>` + end byte and records every byte.
fn walk(base: &Memory, cx: &Cortex, question: &str, answer: &str, drop_q_tables: bool) -> Vec<Rec> {
    let mut mem = base.clone();
    mem.learning_enabled = false;
    mem.table_log = None;
    mem.reset_stream_state();
    mem.read_byte(END_OF_SAMPLE);
    let dims = cx.dims();
    let mut st = CortexState::new(dims);
    let mut feat = vec![0.0f32; dims.f];
    let mut logp = vec![0.0f32; dims.k * BYTE_VOCAB];
    let text = format!("P: {} R: {}", question, answer);
    let mut out = Vec::with_capacity(text.len() + 1);
    let mut offset = 0usize;
    for target in text.bytes().chain(std::iter::once(END_OF_SAMPLE)) {
        let in_answer = mem.in_response_segment;
        let mut scores = mem.component_scores(&mem.history);
        if drop_q_tables && in_answer {
            drop_question_tables(&mut scores);
        }
        let (prev, flags) = crate::cortex::step_inputs(&scores, &mem, &mut feat, &mut logp);
        let (logits, _, gates) = cx.step_diag(&mut st, prev, &feat, &logp, flags);
        let nll = nll_at(&logits, target, 1.0);
        let m = logits.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
        let z: f64 = logits.iter().map(|&v| ((v - m) as f64).exp()).sum();
        let p_end = ((logits[END_OF_SAMPLE as usize] - m) as f64).exp() / z;
        out.push(Rec {
            in_answer,
            offset,
            bits: nll / std::f64::consts::LN_2,
            p_end,
            end_argmax: logits[END_OF_SAMPLE as usize] >= m,
            prev,
            target,
            gates,
        });
        if in_answer {
            offset += 1;
        }
        mem.read_byte(target);
    }
    out
}

impl LogosTrainer {
    pub fn diagnose(&mut self, sources: &mut [WeightedSource], samples_per_source: usize, window: usize) -> Result<()> {
        let Some(cx) = self.cortex.clone() else {
            bail!("este cerebro no tiene Córtex: `diagnosticar` mide cómo llega la pregunta al Córtex");
        };
        self.memory.learning_enabled = false;
        // The same held-out samples `evaluar` reports (odd ones), conversational only.
        let mut qa: Vec<(String, String, String)> = Vec::new();
        for ws in sources.iter_mut() {
            let (mut c, mut r) = (0usize, Vec::new());
            let mut scanned = 0u64;
            let mut scan = HoldoutScan::new(self.reserva);
            let scan_limit = scan.scan_limit(samples_per_source);
            while r.len() < samples_per_source && scanned < scan_limit {
                let (ord, sample) = ws.source.next_sample()?;
                scanned += 1;
                if ord == 0 && scanned > 1 && !scan.is_current() {
                    break; // a whole pass (the usual split keeps its old behaviour: small
                           // datasets repeat their held-out samples, as in every earlier figure)
                }
                if !scan.held(ord, &sample) {
                    continue;
                }
                if c <= r.len() {
                    c += 1;
                } else {
                    r.push(sample);
                }
            }
            for smp in r {
                if let Some(i) = smp.find(" R: ") {
                    let q = smp[..i].trim_start_matches("P: ").to_string();
                    let a = smp[i + 4..].trim_end_matches(char::from(END_OF_SAMPLE)).to_string();
                    qa.push((ws.source.name.clone(), q, a));
                }
            }
        }
        if qa.len() < 2 {
            bail!("no hay muestras de conversación reservadas");
        }
        let n = qa.len();
        println!("==========================================================================================");
        println!("  DIAGNÓSTICO: cómo llega la pregunta a la respuesta ({} preguntas reservadas)", n);
        println!("==========================================================================================");

        // 1-2. Walks.
        let mut no_q = cx.clone();
        let lay = no_q.layout.clone();
        let d = no_q.dims().d;
        let nq = no_q.dims().q;
        no_q.params[lay.w_q..lay.w_q + nq * d * d].iter_mut().for_each(|x| *x = 0.0);
        let mem = &self.memory;
        let run = |mode: Mode| -> Vec<Vec<Rec>> {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let (_, q, a) = &qa[i];
                    match mode {
                        Mode::Own => walk(mem, &cx, q, a, false),
                        // The question of another sample of the same dataset when possible.
                        Mode::Other => {
                            let j = (1..n).map(|k| (i + k) % n).find(|&j| qa[j].0 == qa[i].0).unwrap_or((i + 1) % n);
                            walk(mem, &cx, &qa[j].1, a, false)
                        }
                        Mode::NoQ => walk(mem, &no_q, q, a, false),
                        Mode::NoQuestionTables => walk(mem, &cx, q, a, true),
                    }
                })
                .collect()
        };
        let own = run(Mode::Own);
        let other = run(Mode::Other);
        let noq = run(Mode::NoQ);
        let notab = run(Mode::NoQuestionTables);

        let bucket_bpb = |recs: &[Vec<Rec>]| -> Vec<(f64, u64)> {
            let mut acc = vec![(0.0f64, 0u64); BUCKETS.len() + 1];
            for r in recs.iter().flatten().filter(|r| r.in_answer) {
                for (b, &(lo, hi)) in BUCKETS.iter().enumerate() {
                    if r.offset >= lo && r.offset < hi {
                        acc[b].0 += r.bits;
                        acc[b].1 += 1;
                    }
                }
                acc[BUCKETS.len()].0 += r.bits;
                acc[BUCKETS.len()].1 += 1;
            }
            acc
        };
        println!("\n  1. ¿DEPENDE LA RESPUESTA DE SU PREGUNTA? BPB de los bytes de la respuesta, por tramo (bytes desde ' R: ')");
        print!("  {:<34}", "variante");
        for name in BUCKET_NAMES.iter() {
            print!(" {:>8}", name);
        }
        println!(" {:>8}", "todo");
        let base_b = bucket_bpb(&own);
        for (name, recs) in [
            ("su pregunta", &own),
            ("pregunta de otra muestra", &other),
            ("sin vector de pregunta (W_q = 0)", &noq),
            ("sin puente ni palP", &notab),
        ] {
            let b = bucket_bpb(recs);
            print!("  {:<34}", name);
            for (k, (bits, cnt)) in b.iter().enumerate() {
                let v = bits / (*cnt).max(1) as f64;
                if std::ptr::eq(recs, &own) {
                    print!(" {:>8.3}", v);
                } else {
                    print!(" {:>+8.3}", v - base_b[k].0 / base_b[k].1.max(1) as f64);
                }
            }
            println!();
        }
        println!("  (filas 2-4: diferencia respecto a «su pregunta»; positiva = esa información se usaba)");
        let counts: Vec<u64> = base_b.iter().map(|x| x.1).collect();
        println!(
            "  bytes de respuesta por tramo: {} | longitud media de la pregunta {:.0} bytes",
            counts.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(" / "),
            qa.iter().map(|x| x.1.len()).sum::<usize>() as f64 / n as f64
        );
        // Truncated BPTT: share of answer bytes that can share a 64-step window with at least
        // the last question byte (window phase uniform: 1 - distance / 64).
        let window = window as f64;
        let mut share = 0.0f64;
        let mut cnt = 0u64;
        for r in own.iter().flatten().filter(|r| r.in_answer) {
            let dist = (r.offset + 4) as f64;
            share += (1.0 - dist / window).max(0.0);
            cnt += 1;
        }
        println!(
            "  BPTT de {} pasos: el {:.1} % de los bytes de respuesta (en promedio) comparte ventana con algún byte de su pregunta;\n  el resto aprende a leer q, pero su error no llega a cómo se codifica la pregunta. Córtex: q en {} capa(s).",
            window,
            100.0 * share / cnt.max(1) as f64,
            cx.dims().q
        );

        println!("\n  2. ¿DÓNDE ESTÁ LA PÉRDIDA? (muestras de conversación, su pregunta)");
        let (mut qb, mut qn, mut ab, mut an) = (0.0f64, 0u64, 0.0f64, 0u64);
        let mut g_ans = vec![0.0f64; K_TABLES];
        let mut g_q = vec![0.0f64; K_TABLES];
        for r in own.iter().flatten() {
            if r.in_answer {
                ab += r.bits;
                an += 1;
                for (k, g) in r.gates.iter().enumerate() {
                    g_ans[k] += *g as f64;
                }
            } else {
                qb += r.bits;
                qn += 1;
                for (k, g) in r.gates.iter().enumerate() {
                    g_q[k] += *g as f64;
                }
            }
        }
        println!(
            "  bytes de pregunta: {:.0} % de los bytes de conversación, BPB {:.3} | bytes de respuesta: {:.0} %, BPB {:.3}",
            100.0 * qn as f64 / (qn + an).max(1) as f64,
            qb / qn.max(1) as f64,
            100.0 * an as f64 / (qn + an).max(1) as f64,
            ab / an.max(1) as f64
        );
        println!("  compuertas medias g_k (peso de cada tabla en la salida):");
        println!(
            "    {:<12} {}",
            "",
            TABLE_NAMES.iter().map(|t| format!("{:>7}", t)).collect::<Vec<_>>().join("")
        );
        println!("    {:<12} {}", "en pregunta", g_q.iter().map(|g| format!("{:>7.3}", g / qn.max(1) as f64)).collect::<Vec<_>>().join(""));
        println!("    {:<12} {}", "en respuesta", g_ans.iter().map(|g| format!("{:>7.3}", g / an.max(1) as f64)).collect::<Vec<_>>().join(""));

        println!("\n  3. ¿POR QUÉ SON CORTAS? (texto real delante)");
        let (mut fe_p, mut fe_n, mut fe_arg) = (0.0f64, 0u64, 0u64);
        let (mut any_p, mut any_n, mut any_arg) = (0.0f64, 0u64, 0u64);
        let (mut te_p, mut te_n, mut te_arg) = (0.0f64, 0u64, 0u64);
        for r in own.iter().flatten().filter(|r| r.in_answer) {
            if r.target == END_OF_SAMPLE {
                te_p += r.p_end;
                te_n += 1;
                te_arg += r.end_argmax as u64;
            } else {
                any_p += r.p_end;
                any_n += 1;
                any_arg += r.end_argmax as u64;
                if matches!(r.prev, b'.' | b'!' | b'?') {
                    fe_p += r.p_end;
                    fe_n += 1;
                    fe_arg += r.end_argmax as u64;
                }
            }
        }
        println!(
            "  final real:                          p(fin) media {:.3}, fin es el byte más probable en el {:.0} % ({} casos)",
            te_p / te_n.max(1) as f64,
            100.0 * te_arg as f64 / te_n.max(1) as f64,
            te_n
        );
        println!(
            "  tras . ! ? que NO son el final:      p(fin) media {:.3}, fin es el más probable en el {:.0} % ({} casos)",
            fe_p / fe_n.max(1) as f64,
            100.0 * fe_arg as f64 / fe_n.max(1) as f64,
            fe_n
        );
        println!(
            "  cualquier otro byte de la respuesta: p(fin) media {:.4}, fin es el más probable en el {:.2} % ({} casos)",
            any_p / any_n.max(1) as f64,
            100.0 * any_arg as f64 / any_n.max(1) as f64,
            any_n
        );

        // Greedy generation with end rules.
        let ref_len = qa.iter().map(|x| x.2.len()).sum::<usize>() as f64 / n as f64;
        println!("\n  Generación voraz (límite 400 bytes; longitud media real {:.0} bytes):", ref_len);
        println!(
            "  {:<32} {:>6} {:>8} {:>7} {:>7} {:>16}",
            "regla para el byte de fin", "cierre", "bytes", "idioma", "F1", "p(fin) al parar"
        );
        let rules: [(&str, EndRule); 6] = [
            ("ninguna (actual)", EndRule::default()),
            ("p(fin) >= 0.3", EndRule { min_prob: 0.3, min_len: 0 }),
            ("p(fin) >= 0.5", EndRule { min_prob: 0.5, min_len: 0 }),
            ("p(fin) >= 0.7", EndRule { min_prob: 0.7, min_len: 0 }),
            ("no antes de 150 bytes", EndRule { min_prob: 0.0, min_len: 150 }),
            ("no antes de 250 bytes", EndRule { min_prob: 0.0, min_len: 250 }),
        ];
        let mut low_stops = 0usize;
        let mut stops = 0usize;
        for (ri, (name, rule)) in rules.iter().enumerate() {
            let outs: Vec<(Vec<u8>, StopReason, f32)> = qa
                .par_iter()
                .map(|(_, q, _)| {
                    let mut m = self.memory.clone();
                    let mut st = CortexState::new(cx.dims());
                    read_input_into(&mut m, Some((&cx, &mut st)), &format!("P: {} R: ", q));
                    generate_answer_rule(&mut m, Some((&cx, &mut st)), 400, true, 0.0, self.seed, *rule, None)
                })
                .collect();
            let mut acc = GenAcc::default();
            let (mut pe, mut pen) = (0.0f64, 0u64);
            for ((_, _, a), (bytes, reason, p_end)) in qa.iter().zip(outs.iter()) {
                acc.add(&String::from_utf8_lossy(bytes), a, *reason);
                if *reason == StopReason::EndByte {
                    pe += *p_end as f64;
                    pen += 1;
                    if ri == 0 {
                        stops += 1;
                        low_stops += (*p_end < 0.5) as usize;
                    }
                }
            }
            println!(
                "  {:<32} {:>5.0}% {:>8.0} {:>6.0}% {:>7.3} {:>16.3}",
                name,
                100.0 * (acc.end_byte + acc.marker) as f64 / acc.n.max(1) as f64,
                acc.len_sum as f64 / acc.n.max(1) as f64,
                100.0 * acc.lang_ok as f64 / acc.lang_n.max(1) as f64,
                acc.f1_sum / acc.n.max(1) as f64,
                pe / pen.max(1) as f64
            );
        }
        println!(
            "  Sin regla, {} de {} respuestas que terminan con el byte de fin lo eligen con p(fin) < 0.5.",
            low_stops, stops
        );

        // 4. Contrastive guidance on the question.
        println!("\n  4. GUÍA POR CONTRASTE: (1+α)·logits(con la pregunta) − α·logits(sin pregunta), voraz, 400 bytes");
        println!("  («palabra» = la guía solo al empezar cada palabra; dentro de la palabra, el modelo sin guía)");
        println!(
            "  {:<12} {:>6} {:>8} {:>7} {:>7} {:>7}",
            "α", "cierre", "bytes", "idioma", "F1", "repet."
        );
        let mut examples: Vec<String> = Vec::new();
        let variants: [(f32, bool); 8] = [(0.0, false), (0.5, false), (1.0, false), (2.0, false), (4.0, false), (1.0, true), (2.0, true), (4.0, true)];
        for &(alpha, word_start) in &variants {
            let outs: Vec<(Vec<u8>, StopReason)> = qa
                .par_iter()
                .map(|(_, q, _)| {
                    let mut mc = self.memory.clone();
                    let mut sc = CortexState::new(cx.dims());
                    read_input_into(&mut mc, Some((&cx, &mut sc)), &format!("P: {} R: ", q));
                    let mut mu = self.memory.clone();
                    let mut su = CortexState::new(cx.dims());
                    read_input_into(&mut mu, Some((&cx, &mut su)), "P:  R: ");
                    generate_guided(&cx, &mut mc, &mut sc, &mut mu, &mut su, alpha, word_start, 400)
                })
                .collect();
            let mut acc = GenAcc::default();
            for (k, ((ds, q, a), (bytes, reason))) in qa.iter().zip(outs.iter()).enumerate() {
                let text = String::from_utf8_lossy(bytes).into_owned();
                acc.add(&text, a, *reason);
                // Three fixed questions from different datasets, for every α.
                if k % (n / 3).max(1) == 0 && k / (n / 3).max(1) < 3 {
                    let short: String = text.trim().chars().take(140).collect();
                    let qs: String = q.chars().take(60).collect();
                    let tag = if word_start { format!("α={} palabra", alpha) } else { format!("α={}", alpha) };
                    examples.push(format!("  [{}] {} | {}\n      → {}", tag, ds, qs, short.replace('\n', " ")));
                }
            }
            println!(
                "  {:<12} {:>5.0}% {:>8.0} {:>6.0}% {:>7.3} {:>6.1}%",
                if word_start { format!("{} palabra", alpha) } else { alpha.to_string() },
                100.0 * (acc.end_byte + acc.marker) as f64 / acc.n.max(1) as f64,
                acc.len_sum as f64 / acc.n.max(1) as f64,
                100.0 * acc.lang_ok as f64 / acc.lang_n.max(1) as f64,
                acc.f1_sum / acc.n.max(1) as f64,
                100.0 * acc.rep_sum / acc.n.max(1) as f64
            );
        }
        examples.sort_by_key(|e| e.split('|').nth(1).map(|x| x.to_string()));
        println!("\n  Ejemplos:");
        for e in &examples {
            println!("{}", e);
        }
        Ok(())
    }
}

/// Potentials of the cortex for the next byte after `history` (generation step; `mem` has the
/// conversation state, `st` the cortex state).
fn cortex_potentials(cx: &Cortex, mem: &Memory, st: &mut CortexState, history: &[u8; HISTORY_LEN], feat: &mut [f32], logp: &mut [f32]) -> [f32; BYTE_VOCAB] {
    let scores = mem.component_scores(history);
    crate::cortex::table_features(&scores, mem, feat);
    crate::cortex::table_logp(&scores, logp);
    let prev = history[HISTORY_LEN - 1];
    let mut flags = crate::cortex::FLAG_VALID;
    if prev == END_OF_SAMPLE {
        flags |= crate::cortex::FLAG_RESET;
    }
    if mem.in_prompt_segment {
        flags |= crate::cortex::FLAG_PROMPT;
    }
    if mem.in_response_segment {
        flags |= crate::cortex::FLAG_RESP;
    }
    cx.step(st, prev, feat, logp, flags)
}

/// Greedy generation guided by contrast with the question: each byte maximizes
/// `(1 + alpha) * logits(with the question) - alpha * logits(without it)` (minus the same
/// anti-loop penalty as normal generation). Both states read every chosen byte.
fn generate_guided(
    cx: &Cortex,
    mc: &mut Memory,
    sc: &mut CortexState,
    mu: &mut Memory,
    su: &mut CortexState,
    alpha: f32,
    word_start: bool,
    max_len: usize,
) -> (Vec<u8>, StopReason) {
    let dims = cx.dims();
    let mut feat = vec![0.0f32; dims.f];
    let mut logp = vec![0.0f32; dims.k * BYTE_VOCAB];
    let (mut hc, mut hu) = (mc.history, mu.history);
    let mut out: Vec<u8> = Vec::with_capacity(max_len);
    let mut recent: Vec<(usize, u8)> = Vec::new();
    for _ in 0..max_len {
        let lc = cortex_potentials(cx, mc, sc, &hc, &mut feat, &mut logp);
        let lu = if alpha != 0.0 { cortex_potentials(cx, mu, su, &hu, &mut feat, &mut logp) } else { [0.0f32; BYTE_VOCAB] };
        let prev = hc[HISTORY_LEN - 1];
        let at_word_start = !(prev.is_ascii_alphanumeric() || prev >= 0x80);
        let a = if word_start && !at_word_start { 0.0 } else { alpha };
        let pot = crate::trainer::contrast(&lc, &lu, a, crate::trainer::GUIDE_PLAUSIBILITY);
        let bucket = crate::context_tables::context_key(&hc, 0x0C00_0000_0000_000C) as usize;
        let max_p = pot.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
        let mean_p = pot.iter().sum::<f32>() / BYTE_VOCAB as f32;
        let penalty = 0.5 * (max_p - mean_p).max(1e-3);
        let mut best = (b' ', f32::NEG_INFINITY);
        for (b, &p) in pot.iter().enumerate() {
            let c = b as u8;
            if c < 0x20 && c != b'\n' && c != END_OF_SAMPLE {
                continue;
            }
            let mut w = p;
            if c != b' ' && c != b'\n' {
                w -= penalty * recent.iter().filter(|&&(pb, pc)| pb == bucket && pc == c).count() as f32;
            }
            if w > best.1 {
                best = (c, w);
            }
        }
        let c = best.0;
        if c == END_OF_SAMPLE {
            return (out, StopReason::EndByte);
        }
        for (m, h) in [(&mut *mc, &mut hc), (&mut *mu, &mut hu)] {
            m.update_delimiter_depth(c);
            m.advance_generation_cursor(c);
            h.copy_within(1..HISTORY_LEN, 0);
            h[HISTORY_LEN - 1] = c;
        }
        out.push(c);
        recent.push((bucket, c));
        if ends_with_protocol_marker(&out) {
            out.truncate(out.len() - 4);
            return (out, StopReason::Marker);
        }
    }
    (out, StopReason::Length)
}

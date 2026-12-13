//! Julia 1.0 Search Engine:
//! Persistent-State PVS Alpha-Beta + 4-Bucket Clustered TT + Continuation/Pawn/Capture/Correction History
//! + Staged Move Ordering + ProbCut + LMP + NMP + Clean LMR + Capped Singular Extensions + NodeTM + Safe Vote SMP.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::attacks::{bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks};
use crate::board::Board;
use crate::eval::{evaluator, EvalCache, JuliaEvaluator, PawnCache};
use crate::movegen::{generate_captures, generate_pseudo_legal, generate_quiets, is_pseudo_legal, MoveList};
use crate::see::{see_ge, SEE_VALUES};
use crate::tt::{score_from_tt, score_to_tt, Bound, TranspositionTable, INF, MATE_BOUND, MATE_SCORE};
use crate::types::{pop_lsb, Color, Move, PieceType};

pub const MAX_PLY: usize = 128;
const CORR_SIZE: usize = 16_384;
const CORR_MASK: usize = CORR_SIZE - 1;
const PAWN_HIST_SIZE: usize = 512;
const PAWN_HIST_MASK: usize = PAWN_HIST_SIZE - 1;
const PREV_MOVE_GAIN_MULT: i32 = 2;
const PREV_MOVE_GAIN_CAP: i32 = 600;

#[derive(Clone, Copy, Debug)]
pub struct SearchParams {
    pub rfp_mult: i32,
    pub rfp_imp: i32,
    pub razor_mult: i32,
    pub prob_margin: i32,
    pub fut_mult: i32,
    pub see_quiet: i32,
    pub see_cap: i32,
    pub hist_prune: i32,
    pub lmr_div_x100: i32,
    pub corr_div: i32,
}

impl Default for SearchParams {
    fn default() -> Self {
        Self {
            rfp_mult: 75,
            rfp_imp: 20,
            razor_mult: 240,
            prob_margin: 200,
            fut_mult: 115,
            see_quiet: 40,
            see_cap: 90,
            hist_prune: 4096,
            lmr_div_x100: 225,
            corr_div: 256,
        }
    }
}

fn build_lmr_table(div_x100: i32) -> [[i32; 64]; 64] {
    let div = (div_x100.max(50) as f64) / 100.0;
    let mut t = [[0i32; 64]; 64];
    for d in 1..64 {
        for m in 1..64 {
            t[d][m] = (768.0 + 1024.0 * (d as f64).ln() * (m as f64).ln() / div).round() as i32;
        }
    }
    t
}

pub struct SearchLimits {
    pub soft_ms: u64,
    pub hard_ms: u64,
    pub max_depth: i32,
    pub max_nodes: u64,
    pub params: SearchParams,
}

impl Default for SearchLimits {
    fn default() -> Self {
        Self {
            soft_ms: 60_000,
            hard_ms: 120_000,
            max_depth: 64,
            max_nodes: u64::MAX,
            params: SearchParams::default(),
        }
    }
}

/// Heap-allocated [12 * 64 * 6 * 64] i16 Continuation History (~589 KB per thread).
pub struct ContHist {
    data: Vec<i16>,
}

impl ContHist {
    fn new() -> Self {
        Self {
            data: vec![0i16; 12 * 64 * 6 * 64],
        }
    }

    fn clear(&mut self) {
        self.data.fill(0);
    }

    fn age(&mut self) {
        for v in &mut self.data {
            *v >>= 1;
        }
    }

    #[inline(always)]
    fn idx(prev_piece_idx: usize, prev_to: usize, cur_pt: usize, cur_to: usize) -> usize {
        (((prev_piece_idx * 64 + prev_to) * 6 + cur_pt) * 64) + cur_to
    }

    #[inline(always)]
    fn get(&self, prev_piece_idx: usize, prev_to: usize, cur_pt: usize, cur_to: usize) -> i32 {
        self.data[Self::idx(prev_piece_idx, prev_to, cur_pt, cur_to)] as i32
    }

    #[inline(always)]
    fn update(&mut self, prev_piece_idx: usize, prev_to: usize, cur_pt: usize, cur_to: usize, bonus: i32) {
        let idx = Self::idx(prev_piece_idx, prev_to, cur_pt, cur_to);
        let h = self.data[idx] as i32;
        let c = bonus.clamp(-16_384, 16_384);
        let next = h + c - (h * c.abs()) / 16_384;
        self.data[idx] = next.clamp(-16_384, 16_384) as i16;
    }
}

/// Heap-allocated [512 * 12 * 64] i16 Pawn-Hash History (~786 KB per thread).
pub struct PawnHist {
    data: Vec<i16>,
}

impl PawnHist {
    fn new() -> Self {
        Self {
            data: vec![0i16; PAWN_HIST_SIZE * 12 * 64],
        }
    }

    fn clear(&mut self) {
        self.data.fill(0);
    }

    fn age(&mut self) {
        for v in &mut self.data {
            *v >>= 1;
        }
    }

    #[inline(always)]
    fn idx(pawn_hash: u64, piece_idx: usize, to: usize) -> usize {
        ((((pawn_hash as usize) & PAWN_HIST_MASK) * 12 + piece_idx) * 64) + to
    }

    #[inline(always)]
    fn get(&self, pawn_hash: u64, piece_idx: usize, to: usize) -> i32 {
        self.data[Self::idx(pawn_hash, piece_idx, to)] as i32
    }

    #[inline(always)]
    fn update(&mut self, pawn_hash: u64, piece_idx: usize, to: usize, bonus: i32) {
        let idx = Self::idx(pawn_hash, piece_idx, to);
        let h = self.data[idx] as i32;
        let c = bonus.clamp(-16_384, 16_384);
        let next = h + c - (h * c.abs()) / 16_384;
        self.data[idx] = next.clamp(-16_384, 16_384) as i16;
    }
}

/// Per-thread persistent search tables reused across moves (eliminates 1.5MB/thread alloc & cold-start every move).
pub struct WorkerState {
    pub countermoves: [[Move; 64]; 12],
    pub history: Vec<[[[[i16; 2]; 2]; 64]; 64]>,
    pub cap_hist: [[[i32; 6]; 64]; 12],
    pub cont_hist: ContHist,
    pub pawn_hist: PawnHist,
    pub pawn_corr: Vec<[i16; CORR_SIZE]>,
    pub non_pawn_corr: Vec<[[i16; CORR_SIZE]; 2]>,
    pub minor_corr: Vec<[i16; CORR_SIZE]>,
    pub major_corr: Vec<[i16; CORR_SIZE]>,
    pub king_pawn_corr: Vec<[i16; CORR_SIZE]>,
    pub cont_corr: Vec<[[i16; 64]; 12]>,
    pub cont_corr_2: Vec<[[i16; 64]; 12]>,
    pub cont_corr_4: Vec<[[i16; 64]; 12]>,
    pub eval_cache: EvalCache,
    pub pawn_cache: PawnCache,
}

impl WorkerState {
    pub fn new() -> Self {
        Self {
            countermoves: [[Move::NULL; 64]; 12],
            history: vec![[[[[0i16; 2]; 2]; 64]; 64]; 2],
            cap_hist: [[[0i32; 6]; 64]; 12],
            cont_hist: ContHist::new(),
            pawn_hist: PawnHist::new(),
            pawn_corr: vec![[0i16; CORR_SIZE]; 2],
            non_pawn_corr: vec![[[0i16; CORR_SIZE]; 2]; 2],
            minor_corr: vec![[0i16; CORR_SIZE]; 2],
            major_corr: vec![[0i16; CORR_SIZE]; 2],
            king_pawn_corr: vec![[0i16; CORR_SIZE]; 2],
            cont_corr: vec![[[0i16; 64]; 12]; 2],
            cont_corr_2: vec![[[0i16; 64]; 12]; 2],
            cont_corr_4: vec![[[0i16; 64]; 12]; 2],
            eval_cache: EvalCache::new(),
            pawn_cache: PawnCache::new(),
        }
    }

    pub fn clear(&mut self) {
        self.countermoves = [[Move::NULL; 64]; 12];
        for side in &mut self.history {
            *side = [[[[0i16; 2]; 2]; 64]; 64];
        }
        self.cap_hist = [[[0i32; 6]; 64]; 12];
        self.cont_hist.clear();
        self.pawn_hist.clear();
        for c in &mut self.pawn_corr { c.fill(0); }
        for c in &mut self.non_pawn_corr {
            c[0].fill(0);
            c[1].fill(0);
        }
        for c in &mut self.minor_corr { c.fill(0); }
        for c in &mut self.major_corr { c.fill(0); }
        for c in &mut self.king_pawn_corr { c.fill(0); }
        for c in &mut self.cont_corr {
            for r in c.iter_mut() { r.fill(0); }
        }
        for c in &mut self.cont_corr_2 {
            for r in c.iter_mut() { r.fill(0); }
        }
        for c in &mut self.cont_corr_4 {
            for r in c.iter_mut() { r.fill(0); }
        }
        self.eval_cache.clear();
        self.pawn_cache.clear();
    }

    /// Gently age heuristic tables between moves while preserving warm correction history & eval caches.
    pub fn age_for_next_move(&mut self) {
        for side in &mut self.history {
            for f in 0..64 {
                for t in 0..64 {
                    for ft in 0..2 {
                        for tt in 0..2 {
                            side[f][t][ft][tt] >>= 1;
                        }
                    }
                }
            }
        }
        for p in 0..12 {
            for t in 0..64 {
                for v in 0..6 {
                    self.cap_hist[p][t][v] >>= 1;
                }
            }
        }
        self.cont_hist.age();
        self.pawn_hist.age();
        for c in &mut self.pawn_corr {
            for v in c.iter_mut() {
                *v = ((*v as i32 * 3) / 4) as i16;
            }
        }
        for c in &mut self.non_pawn_corr {
            for side in 0..2 {
                for v in c[side].iter_mut() {
                    *v = ((*v as i32 * 3) / 4) as i16;
                }
            }
        }
        for c in &mut self.minor_corr {
            for v in c.iter_mut() {
                *v = ((*v as i32 * 3) / 4) as i16;
            }
        }
        for c in &mut self.major_corr {
            for v in c.iter_mut() {
                *v = ((*v as i32 * 3) / 4) as i16;
            }
        }
        for c in &mut self.king_pawn_corr {
            for v in c.iter_mut() {
                *v = ((*v as i32 * 3) / 4) as i16;
            }
        }
        for c in &mut self.cont_corr {
            for r in c.iter_mut() {
                for v in r.iter_mut() {
                    *v = ((*v as i32 * 3) / 4) as i16;
                }
            }
        }
        for c in &mut self.cont_corr_2 {
            for r in c.iter_mut() {
                for v in r.iter_mut() {
                    *v = ((*v as i32 * 3) / 4) as i16;
                }
            }
        }
        for c in &mut self.cont_corr_4 {
            for r in c.iter_mut() {
                for v in r.iter_mut() {
                    *v = ((*v as i32 * 3) / 4) as i16;
                }
            }
        }
    }
}

pub struct SearchPool {
    workers: Vec<WorkerState>,
}

impl SearchPool {
    pub fn new(n_threads: usize) -> Self {
        let n = n_threads.clamp(1, 64);
        Self {
            workers: (0..n).map(|_| WorkerState::new()).collect(),
        }
    }

    pub fn resize(&mut self, n_threads: usize) {
        let n = n_threads.clamp(1, 64);
        if self.workers.len() != n {
            self.workers = (0..n).map(|_| WorkerState::new()).collect();
        }
    }

    pub fn clear(&mut self) {
        for w in &mut self.workers {
            w.clear();
        }
    }
}

pub struct Searcher<'a> {
    pub tt: &'a TranspositionTable,
    pub eval: &'a JuliaEvaluator,
    pub state: &'a mut WorkerState,
    pub stop: Arc<AtomicBool>,
    pub shared_nodes: &'a AtomicU64,
    pub thread_id: usize,
    pub tt_age: u8,
    pub start: Instant,
    pub limits: SearchLimits,
    pub nodes: u64,
    pub last_reported_nodes: u64,
    pub seldepth: usize,
    pub stopped: bool,
    pub killers: [[Move; 2]; MAX_PLY],
    pub piece_stack: [Option<(Color, PieceType)>; MAX_PLY],
    pub to_stack: [usize; MAX_PLY],
    pub move_stack: [Move; MAX_PLY],
    pub quiet_stack: [bool; MAX_PLY],
    pub eval_stack: [i32; MAX_PLY],
    pub pv_table: [[Move; MAX_PLY]; MAX_PLY],
    pub pv_len: [usize; MAX_PLY],
    pub root_nodes: [u64; 4096],
    pub rep_hashes: Vec<u64>,
    pub root_rep_len: usize,
    pub completed_depth: i32,
    lmr_table: [[i32; 64]; 64],
}

impl<'a> Searcher<'a> {
    pub fn new(
        tt: &'a TranspositionTable,
        state: &'a mut WorkerState,
        stop: Arc<AtomicBool>,
        shared_nodes: &'a AtomicU64,
        thread_id: usize,
        tt_age: u8,
        limits: SearchLimits,
        rep_hashes: Vec<u64>,
    ) -> Self {
        let lmr_table = build_lmr_table(limits.params.lmr_div_x100);
        let root_rep_len = rep_hashes.len();
        Self {
            tt,
            eval: evaluator(),
            state,
            stop,
            shared_nodes,
            thread_id,
            tt_age,
            start: Instant::now(),
            limits,
            nodes: 0,
            last_reported_nodes: 0,
            seldepth: 0,
            stopped: false,
            killers: [[Move::NULL; 2]; MAX_PLY],
            piece_stack: [None; MAX_PLY],
            to_stack: [0usize; MAX_PLY],
            move_stack: [Move::NULL; MAX_PLY],
            quiet_stack: [false; MAX_PLY],
            eval_stack: [-INF; MAX_PLY],
            pv_table: [[Move::NULL; MAX_PLY]; MAX_PLY],
            pv_len: [0usize; MAX_PLY],
            root_nodes: [0u64; 4096],
            rep_hashes,
            root_rep_len,
            completed_depth: 0,
            lmr_table,
        }
    }

    #[inline(always)]
    fn corr_extra_indices(board: &Board) -> (usize, usize, usize) {
        let k_mix = (board.pieces[0][5] ^ board.pieces[1][5].rotate_left(31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let min_h = (board.pieces[0][1]
            ^ board.pieces[0][2].rotate_left(11)
            ^ board.pieces[1][1].rotate_left(23)
            ^ board.pieces[1][2].rotate_left(37)
            ^ k_mix)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let maj_h = (board.pieces[0][3]
            ^ board.pieces[0][4].rotate_left(13)
            ^ board.pieces[1][3].rotate_left(29)
            ^ board.pieces[1][4].rotate_left(43)
            ^ k_mix)
            .wrapping_mul(0x94D0_49BB_1331_11EB);
        let kp_h = (board.pawn_hash ^ k_mix).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        (
            ((min_h >> 32) as usize) & CORR_MASK,
            ((maj_h >> 32) as usize) & CORR_MASK,
            ((kp_h >> 32) as usize) & CORR_MASK,
        )
    }

    #[inline(always)]
    fn eval_corr_offset(&self, board: &Board, ply: usize) -> i32 {
        let us = board.side.index();
        let (min_idx, maj_idx, kp_idx) = Self::corr_extra_indices(board);
        let mut corr = self.state.pawn_corr[us][(board.pawn_hash as usize) & CORR_MASK] as i32
            + self.state.non_pawn_corr[us][0][(board.non_pawn_hash[0] as usize) & CORR_MASK] as i32
            + self.state.non_pawn_corr[us][1][(board.non_pawn_hash[1] as usize) & CORR_MASK] as i32
            + self.state.minor_corr[us][min_idx] as i32
            + self.state.major_corr[us][maj_idx] as i32
            + self.state.king_pawn_corr[us][kp_idx] as i32;
        if ply >= 1 {
            if let Some((pc, pt)) = self.piece_stack[ply - 1] {
                corr += self.state.cont_corr[us][pc.index() * 6 + pt.index()][self.to_stack[ply - 1]] as i32;
            }
        }
        if ply >= 2 {
            if let Some((pc, pt)) = self.piece_stack[ply - 2] {
                corr += (self.state.cont_corr_2[us][pc.index() * 6 + pt.index()][self.to_stack[ply - 2]] as i32) / 2;
            }
        }
        if ply >= 4 {
            if let Some((pc, pt)) = self.piece_stack[ply - 4] {
                corr += (self.state.cont_corr_4[us][pc.index() * 6 + pt.index()][self.to_stack[ply - 4]] as i32) / 2;
            }
        }
        corr / self.limits.params.corr_div.max(64)
    }

    #[inline(always)]
    fn correct_eval(&self, board: &Board, raw_eval: i32, ply: usize) -> i32 {
        // Single clean 50-move rule damping (never double-decayed, raw_eval in TT stays pure!)
        let scaled = if board.halfmove >= 20 {
            (raw_eval * (200 - board.halfmove as i32).max(20)) / 200
        } else {
            raw_eval
        };
        (scaled + self.eval_corr_offset(board, ply)).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    #[inline(always)]
    fn update_corr_hist(
        &mut self,
        board: &Board,
        ply: usize,
        depth: i32,
        raw_eval: i32,
        corrected_eval: i32,
        best_score: i32,
        bound: Bound,
    ) {
        if raw_eval.abs() >= MATE_BOUND || best_score.abs() >= MATE_BOUND {
            return;
        }
        let agrees = match bound {
            Bound::Exact => true,
            Bound::Lower => best_score > corrected_eval,
            Bound::Upper => best_score < corrected_eval,
            Bound::None => false,
        };
        if !agrees {
            return;
        }
        let us = board.side.index();
        let w = (depth + 1).clamp(1, 14) * 3;
        let diff = (best_score - corrected_eval).clamp(-256, 256);
        let delta = (diff * w).clamp(-4096, 4096);

        let p_idx = (board.pawn_hash as usize) & CORR_MASK;
        let npw_idx = (board.non_pawn_hash[0] as usize) & CORR_MASK;
        let npb_idx = (board.non_pawn_hash[1] as usize) & CORR_MASK;
        let (min_idx, maj_idx, kp_idx) = Self::corr_extra_indices(board);

        let update_slot = |slot: &mut i16| {
            let old = *slot as i32;
            let next = old + delta - (old * delta.abs()) / 16_384;
            *slot = next.clamp(-16_384, 16_384) as i16;
        };

        update_slot(&mut self.state.pawn_corr[us][p_idx]);
        update_slot(&mut self.state.non_pawn_corr[us][0][npw_idx]);
        update_slot(&mut self.state.non_pawn_corr[us][1][npb_idx]);
        update_slot(&mut self.state.minor_corr[us][min_idx]);
        update_slot(&mut self.state.major_corr[us][maj_idx]);
        update_slot(&mut self.state.king_pawn_corr[us][kp_idx]);
        if ply >= 1 {
            if let Some((pc, pt)) = self.piece_stack[ply - 1] {
                update_slot(&mut self.state.cont_corr[us][pc.index() * 6 + pt.index()][self.to_stack[ply - 1]]);
            }
        }
        if ply >= 2 {
            if let Some((pc, pt)) = self.piece_stack[ply - 2] {
                update_slot(&mut self.state.cont_corr_2[us][pc.index() * 6 + pt.index()][self.to_stack[ply - 2]]);
            }
        }
        if ply >= 4 {
            if let Some((pc, pt)) = self.piece_stack[ply - 4] {
                update_slot(&mut self.state.cont_corr_4[us][pc.index() * 6 + pt.index()][self.to_stack[ply - 4]]);
            }
        }
    }

    #[inline(always)]
    fn count_node(&mut self) -> bool {
        // Only fixed-node searches need an exact reservation across all workers.
        let limit = self.limits.max_nodes;
        if limit != u64::MAX && self.shared_nodes.fetch_update(
            Ordering::Relaxed, Ordering::Relaxed, |n| (n < limit).then(|| n + 1),
        ).is_err() {
            self.stopped = true;
            self.stop.store(true, Ordering::Relaxed);
            return false;
        }
        self.nodes += 1;
        true
    }

    #[inline(always)]
    fn flush_nodes(&mut self) {
        if self.limits.max_nodes == u64::MAX && self.nodes != self.last_reported_nodes {
            self.shared_nodes.fetch_add(self.nodes - self.last_reported_nodes, Ordering::Relaxed);
            self.last_reported_nodes = self.nodes;
        }
    }

    #[inline(always)]
    fn check_time(&mut self) -> bool {
        if self.stopped {
            return true;
        }
        if (self.nodes & 1023) == 0 {
            self.flush_nodes();
            if self.stop.load(Ordering::Relaxed) {
                self.stopped = true;
                return true;
            }
            if self.thread_id == 0
                && self.start.elapsed() >= Duration::from_millis(self.limits.hard_ms)
            {
                self.stopped = true;
                self.stop.store(true, Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    /// Exact repetition detection that NEVER crosses a null move and distinguishes
    /// 2-fold inside the search tree vs 3-fold in pre-root game history.
    #[inline(always)]
    fn is_repetition(&self, hash: u64, halfmove: u16, plies_from_null: usize) -> bool {
        let len = self.rep_hashes.len();
        let max_back = (halfmove as usize).min(plies_from_null).min(len.saturating_sub(1));
        if max_back < 4 || len < 5 {
            return false;
        }
        let start = len - 1 - max_back;
        let mut idx = len - 5; // 4 plies ago (minimum possible real repetition)
        let mut game_hits = 0usize;
        loop {
            if self.rep_hashes[idx] == hash {
                if idx >= self.root_rep_len.saturating_sub(1) {
                    return true; // 2-fold inside search tree
                }
                game_hits += 1;
                if game_hits >= 2 {
                    return true; // 3-fold including pre-root game history
                }
            }
            if idx < start + 2 {
                break;
            }
            idx -= 2;
        }
        false
    }

    /// Full piece-hierarchy threat masks: (pawn_threats, minor_or_less, rook_or_less).
    /// `attacker` is the colour whose attacks are returned; the other colour is the mover.
    #[inline(always)]
    fn threat_masks_by(board: &Board, attacker: Color) -> (u64, u64, u64) {
        const FILE_A: u64 = 0x0101_0101_0101_0101;
        const FILE_H: u64 = 0x8080_8080_8080_8080;
        let att = attacker.index();
        let def = attacker.flip().index();
        let att_p = board.pieces[att][0];
        let t_pawn = if attacker == Color::White {
            ((att_p & !FILE_A) << 7) | ((att_p & !FILE_H) << 9)
        } else {
            ((att_p & !FILE_H) >> 7) | ((att_p & !FILE_A) >> 9)
        };
        // Only compute minor/rook attacks when we actually have rooks or queens!
        let def_rq = board.pieces[def][3] | board.pieces[def][4];
        if def_rq == 0 {
            return (t_pawn, t_pawn, t_pawn);
        }
        let occ = board.all_occ;
        let mut t_minor = t_pawn;
        let mut n = board.pieces[att][1];
        while n != 0 {
            t_minor |= knight_attacks(pop_lsb(&mut n));
        }
        let mut b = board.pieces[att][2];
        while b != 0 {
            t_minor |= bishop_attacks(pop_lsb(&mut b), occ);
        }
        if board.pieces[def][4] == 0 {
            return (t_pawn, t_minor, t_minor);
        }
        let mut t_rook = t_minor;
        let mut r = board.pieces[att][3];
        while r != 0 {
            t_rook |= rook_attacks(pop_lsb(&mut r), occ);
        }
        (t_pawn, t_minor, t_rook)
    }

    #[inline(always)]
    fn opp_threat_masks(board: &Board) -> (u64, u64, u64) {
        Self::threat_masks_by(board, board.side.flip())
    }

    #[inline(always)]
    fn threats_for_piece(moved_pt: usize, threats: (u64, u64, u64)) -> u64 {
        match moved_pt {
            1 | 2 => threats.0,
            3 => threats.1,
            4 => threats.2,
            _ => 0,
        }
    }

    #[inline(always)]
    fn quiet_history_score(&self, board: &Board, us: usize, mv: Move, moved_pt: usize, ply: usize, threats: (u64, u64, u64)) -> i32 {
        let tm = Self::threats_for_piece(moved_pt, threats);
        let ft = (((1u64 << mv.from()) & tm) != 0) as usize;
        let tt = (((1u64 << mv.to()) & tm) != 0) as usize;
        let mut s = self.state.history[us][mv.from()][mv.to()][ft][tt] as i32
            + self.state.pawn_hist.get(board.pawn_hash, us * 6 + moved_pt, mv.to()) / 2;
        for (back, div) in [(1usize, 1i32), (2, 1), (4, 1), (6, 2)] {
            if ply >= back {
                if let Some((pc, pt)) = self.piece_stack[ply - back] {
                    s += self.state.cont_hist.get(
                        pc.index() * 6 + pt.index(),
                        self.to_stack[ply - back],
                        moved_pt,
                        mv.to(),
                    ) / div;
                }
            }
        }
        s
    }

    #[inline(always)]
    fn update_quiet_histories(
        &mut self,
        board: &Board,
        us: usize,
        mv: Move,
        moved_pt: usize,
        ply: usize,
        bonus: i32,
        threats: (u64, u64, u64),
    ) {
        let clamped = bonus.clamp(-16_384, 16_384);
        let tm = Self::threats_for_piece(moved_pt, threats);
        let ft = (((1u64 << mv.from()) & tm) != 0) as usize;
        let tt = (((1u64 << mv.to()) & tm) != 0) as usize;
        let h_slot = &mut self.state.history[us][mv.from()][mv.to()][ft][tt];
        let h = *h_slot as i32;
        *h_slot = (h + clamped - (h * clamped.abs()) / 16_384).clamp(-16_384, 16_384) as i16;
        self.state.pawn_hist.update(board.pawn_hash, us * 6 + moved_pt, mv.to(), bonus);

        for (back, div) in [(1usize, 1i32), (2, 1), (4, 1), (6, 2)] {
            if ply >= back {
                if let Some((pc, pt)) = self.piece_stack[ply - back] {
                    self.state.cont_hist.update(
                        pc.index() * 6 + pt.index(),
                        self.to_stack[ply - back],
                        moved_pt,
                        mv.to(),
                        bonus / div,
                    );
                }
            }
        }
    }

    #[inline(always)]
    fn update_cap_history(&mut self, mover_idx: usize, to: usize, victim_idx: usize, bonus: i32) {
        let clamped = bonus.clamp(-16_384, 16_384);
        let h = &mut self.state.cap_hist[mover_idx][to][victim_idx];
        *h += clamped - (*h * clamped.abs()) / 16_384;
    }

    fn compute_check_and_dc(&self, board: &Board) -> ([u64; 6], u64) {
        let us = board.side;
        let them = us.flip();
        let xk = board.king_sq(them);
        let occ = board.all_occ;
        let chk_p = pawn_attacks(them, xk);
        let chk_n = knight_attacks(xk);
        let chk_b = bishop_attacks(xk, occ);
        let chk_r = rook_attacks(xk, occ);
        let chk_q = chk_b | chk_r;

        let u = us.index();
        let own_bq = board.pieces[u][2] | board.pieces[u][4];
        let own_rq = board.pieces[u][3] | board.pieces[u][4];
        let mut dc_blockers = 0u64;
        let mut tb = chk_b & board.occ[u];
        if tb != 0 && (bishop_attacks(xk, occ ^ tb) & own_bq) != 0 {
            while tb != 0 {
                let bsq = pop_lsb(&mut tb);
                let ray = bishop_attacks(xk, occ ^ (1u64 << bsq)) & !chk_b;
                if (ray & own_bq) != 0 {
                    dc_blockers |= 1u64 << bsq;
                }
            }
        }
        let mut tr = chk_r & board.occ[u];
        if tr != 0 && (rook_attacks(xk, occ ^ tr) & own_rq) != 0 {
            while tr != 0 {
                let rsq = pop_lsb(&mut tr);
                let ray = rook_attacks(xk, occ ^ (1u64 << rsq)) & !chk_r;
                if (ray & own_rq) != 0 {
                    dc_blockers |= 1u64 << rsq;
                }
            }
        }
        ([chk_p, chk_n, chk_b, chk_r, chk_q, 0], dc_blockers)
    }

    fn score_tacticals(
        &self,
        board: &Board,
        list: &MoveList,
        tt_move: Move,
        scores: &mut [i32; 256],
    ) {
        for i in 0..list.len {
            let mv = list.moves[i];
            if mv == tt_move {
                scores[i] = 2_000_000;
            } else if mv.is_capture() {
                let victim = if mv.flag() == Move::FLAG_EP {
                    PieceType::Pawn
                } else {
                    board.mailbox[mv.to()].map(|(_, p)| p).unwrap_or(PieceType::Pawn)
                };
                let (mc, attacker) = board.mailbox[mv.from()].unwrap_or((board.side, PieceType::Pawn));
                let ch = self.state.cap_hist[mc.index() * 6 + attacker.index()][mv.to()][victim.index()];
                let mvv_lva = SEE_VALUES[victim.index()] * 10 - SEE_VALUES[attacker.index()] + ch;
                if SEE_VALUES[victim.index()] >= SEE_VALUES[attacker.index()] - 20 {
                    scores[i] = 1_000_000 + mvv_lva;
                } else {
                    scores[i] = 600_000 + mvv_lva;
                }
            } else if mv.is_promotion() {
                scores[i] = 450_000 + SEE_VALUES[mv.promo_piece().index()];
            } else {
                scores[i] = 0;
            }
        }
    }

    /// Fast quiet move scoring using cached quiet history + pawn-threat escape bonus.
    fn score_remaining_quiets(
        &self,
        board: &Board,
        list: &MoveList,
        scores: &mut [i32; 256],
        qhists: &mut [i32; 256],
        ply: usize,
    ) {
        let threats = Self::opp_threat_masks(board);
        let us = board.side.index();
        for i in 0..list.len {
            let mv = list.moves[i];
            let moved_pt = board.mailbox[mv.from()].map(|(_, p)| p.index()).unwrap_or(0);
            let qh = self.quiet_history_score(board, us, mv, moved_pt, ply, threats);
            qhists[i] = qh;
            let mut q = qh;
            let tm = Self::threats_for_piece(moved_pt, threats);
            if tm != 0 {
                let fbit = 1u64 << mv.from();
                let tbit = 1u64 << mv.to();
                let (esc_bonus, into_pen) = match moved_pt {
                    4 => (24_000, 22_000),
                    3 => (18_000, 16_000),
                    _ => (12_000, 10_000),
                };
                if (fbit & tm) != 0 && (tbit & tm) == 0 {
                    q += esc_bonus;
                } else if (fbit & tm) == 0 && (tbit & tm) != 0 {
                    q -= into_pen;
                }
            }
            scores[i] = q;
        }
    }

    #[inline(always)]
    fn pick_best(list: &mut MoveList, scores: &mut [i32; 256], start: usize) -> (Move, i32, usize) {
        let mut best_i = start;
        let mut best_s = scores[start];
        for i in (start + 1)..list.len {
            if scores[i] > best_s {
                best_s = scores[i];
                best_i = i;
            }
        }
        list.moves.swap(start, best_i);
        scores.swap(start, best_i);
        (list.moves[start], best_s, best_i)
    }

    fn has_legal_move(board: &mut Board) -> bool {
        let mut list = MoveList::new();
        generate_pseudo_legal(board, &mut list);
        for i in 0..list.len {
            let mv = list.moves[i];
            if board.make_move(mv) {
                board.unmake_move(mv);
                return true;
            }
        }
        false
    }

    // Outside check, a pawn push cannot expose the king along its own file.
    // Exclude possible rank and diagonal pins before falling back to move generation.
    #[inline]
    fn is_stalemate(board: &mut Board) -> bool {
        let king = board.king_sq(board.side);
        let pawns = board.pieces[board.side.index()][PieceType::Pawn.index()];
        let blocked = if board.side == Color::White { board.all_occ >> 8 } else { board.all_occ << 8 };
        let king_rank = 0xffu64 << (king & 56);
        let pushes = pawns & !blocked & !king_rank;
        if pushes & !bishop_attacks(king, board.all_occ) != 0 {
            return false;
        }

        // Since the king isn't in check, vacating its square can't uncover a
        // slider attack on a neighboring square. No make/unmake is needed.
        let us = board.occ[board.side.index()];
        let mut targets = king_attacks(king) & !us;
        while targets != 0 {
            if !board.is_square_attacked(pop_lsb(&mut targets), board.side.flip()) {
                return false;
            }
        }
        us == 1u64 << king || !Self::has_legal_move(board)
    }

    fn qsearch(&mut self, board: &mut Board, mut alpha: i32, beta: i32, ply: usize, in_check: bool) -> i32 {
        if self.check_time() || !self.count_node() {
            return 0;
        }
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        if ply >= MAX_PLY - 1 {
            let raw = self.eval.evaluate_search_cached(board, &mut self.state.eval_cache, &mut self.state.pawn_cache);
            return self.correct_eval(board, raw, ply);
        }
        if ply > 0 && board.is_insufficient_material() {
            return 0;
        }

        let is_pv = beta - alpha > 1;
        if ply > 0 && board.halfmove >= 100 {
            if in_check && !Self::has_legal_move(board) {
                return -MATE_SCORE + ply as i32;
            }
            return 0;
        }

        let mut tt_move = Move::NULL;
        let mut tt_score = 0i32;
        let mut tt_bound = Bound::None;
        let mut cached_eval = None;
        let mut tt_was_pv = false;
        if let Some(tt_data) = self.tt.probe(board.hash) {
            tt_move = tt_data.best_move;
            tt_was_pv = tt_data.was_pv;
            tt_score = score_from_tt(tt_data.score, ply);
            tt_bound = tt_data.bound;
            if tt_data.static_eval.abs() < MATE_BOUND {
                cached_eval = Some(tt_data.static_eval);
            }
            if !is_pv && board.halfmove < 96 {
                match tt_bound {
                    Bound::Exact => return tt_score,
                    Bound::Lower if tt_score >= beta => return tt_score,
                    Bound::Upper if tt_score <= alpha => return tt_score,
                    _ => {}
                }
            }
        }
        let tt_pv = is_pv || tt_was_pv;

        // A stored move already proves this position has a legal continuation.
        if !in_check && tt_move == Move::NULL && Self::is_stalemate(board) {
            return 0;
        }

        let orig_alpha = alpha;
        let raw_eval = if in_check {
            -INF
        } else if let Some(ce) = cached_eval {
            ce
        } else {
            self.eval.evaluate_search_cached(board, &mut self.state.eval_cache, &mut self.state.pawn_cache)
        };
        let mut stand_pat = if in_check {
            -INF
        } else {
            self.correct_eval(board, raw_eval, ply)
        };
        if !in_check && tt_bound != Bound::None && tt_score.abs() < MATE_BOUND {
            if (tt_bound == Bound::Lower && tt_score > stand_pat)
                || (tt_bound == Bound::Upper && tt_score < stand_pat)
                || tt_bound == Bound::Exact
            {
                stand_pat = tt_score;
            }
        }

        if !in_check {
            if stand_pat >= beta {
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        let mut list = MoveList::new();
        if in_check {
            generate_pseudo_legal(board, &mut list);
        } else {
            generate_captures(board, &mut list);
        }
        let mut scores = [0i32; 256];
        self.score_tacticals(board, &list, tt_move, &mut scores);

        let mut legal_moves = 0;
        let mut best_score = stand_pat;
        let mut best_move = Move::NULL;
        for i in 0..list.len {
            let (mv, _, _) = Self::pick_best(&mut list, &mut scores, i);
            let moved_piece = board.mailbox[mv.from()];
            if !in_check && mv.is_capture() {
                if !mv.is_promotion() {
                    let cap_val = if mv.flag() == Move::FLAG_EP {
                        100
                    } else {
                        board.mailbox[mv.to()].map(|(_, p)| SEE_VALUES[p.index()]).unwrap_or(0)
                    };
                    if stand_pat + cap_val + 200 < alpha {
                        continue;
                    }
                }
                if !see_ge(board, mv, 0) {
                    continue;
                }
            }

            if !board.make_move(mv) {
                continue;
            }
            legal_moves += 1;
            self.piece_stack[ply] = moved_piece;
            self.to_stack[ply] = mv.to();
            let gives_check = board.in_check(board.side);
            let score = -self.qsearch(board, -beta, -alpha, ply + 1, gives_check);
            board.unmake_move(mv);

            if self.stopped {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = mv;
            }
            if score >= beta {
                self.tt.store(board.hash, mv, score_to_tt(score, ply), raw_eval, 0, Bound::Lower, tt_pv, self.tt_age);
                return score;
            }
            if score > alpha {
                alpha = score;
            }
        }

        if in_check && legal_moves == 0 {
            return -MATE_SCORE + ply as i32;
        }
        let bound = if best_score > orig_alpha { Bound::Exact } else { Bound::Upper };
        self.tt.store(board.hash, best_move, score_to_tt(best_score, ply), raw_eval, 0, bound, tt_pv, self.tt_age);
        best_score
    }

    #[allow(clippy::too_many_arguments)]
    fn pvs(
        &mut self,
        board: &mut Board,
        depth: i32,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        can_null: bool,
        cut_node: bool,
        excluded: Move,
        plies_from_null: usize,
        double_exts: i32,
        in_check: bool,
    ) -> i32 {
        debug_assert_eq!(in_check, board.in_check(board.side));
        if excluded == Move::NULL {
            self.pv_len[ply] = 0;
        }

        if self.check_time() {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            let raw = self.eval.evaluate_search_cached(board, &mut self.state.eval_cache, &mut self.state.pawn_cache);
            return self.correct_eval(board, raw, ply);
        }
        if ply > 0 && (self.is_repetition(board.hash, board.halfmove, plies_from_null) || board.is_insufficient_material()) {
            return (self.nodes as i32 & 2) - 1;
        }

        if ply > 0 && board.halfmove >= 100 {
            if in_check && !Self::has_legal_move(board) {
                return -MATE_SCORE + ply as i32;
            }
            return (self.nodes as i32 & 2) - 1;
        }
        let mut depth = if in_check && ply < MAX_PLY - 4 { depth + 1 } else { depth };
        if depth <= 0 {
            return self.qsearch(board, alpha, beta, ply, in_check);
        }
        if ply + 1 < MAX_PLY {
            self.killers[ply + 1] = [Move::NULL; 2];
        }

        if !self.count_node() {
            return 0;
        }
        if ply > self.seldepth {
            self.seldepth = ply;
        }

        let is_pv = beta - alpha > 1;
        let orig_alpha = alpha;

        let mut tt_move = Move::NULL;
        let mut tt_score = 0i32;
        let mut tt_depth = -1i32;
        let mut tt_bound = Bound::None;
        let mut cached_eval: Option<i32> = None;
        let mut tt_was_pv = false;

        if excluded == Move::NULL {
            if let Some(tt_data) = self.tt.probe(board.hash) {
                tt_move = tt_data.best_move;
                tt_score = score_from_tt(tt_data.score, ply);
                tt_depth = tt_data.depth;
                tt_bound = tt_data.bound;
                tt_was_pv = tt_data.was_pv;
                if tt_data.static_eval.abs() < MATE_BOUND {
                    cached_eval = Some(tt_data.static_eval);
                }
                if !is_pv && ply > 0 && board.halfmove < 96 && tt_depth >= depth {
                    match tt_bound {
                        Bound::Exact => return tt_score,
                        Bound::Lower if tt_score >= beta => return tt_score,
                        Bound::Upper if tt_score <= alpha => return tt_score,
                        _ => {}
                    }
                }
            }
        }
        let tt_pv = is_pv || tt_was_pv;

        // Non-PV pruning can return before the move loop detects stalemate.
        if !is_pv && !in_check && tt_move == Move::NULL && Self::is_stalemate(board) {
            return 0;
        }

        // Internal Iterative Reduction (IIR)
        if depth >= 3 && tt_move == Move::NULL && excluded == Move::NULL && (is_pv || cut_node) {
            depth -= 1;
        }

        // Lazy eval fast-path RFP cutoff using model's own learned material (+750cp safety band)
        if !is_pv
            && !tt_pv
            && !in_check
            && excluded == Move::NULL
            && cached_eval.is_none()
            && board.halfmove < 20
            && depth <= 6
        {
            let fast_est = (self.eval.base_mat_fast(board) + self.eval_corr_offset(board, ply))
                .clamp(-MATE_BOUND + 1, MATE_BOUND - 1);
            let margin = self.limits.params.rfp_mult * depth + 750;
            if fast_est.abs() < MATE_BOUND && fast_est - margin >= beta {
                return fast_est - margin;
            }
        }

        let raw_eval = if in_check {
            -INF
        } else if let Some(ce) = cached_eval {
            ce
        } else {
            self.eval.evaluate_search_cached(board, &mut self.state.eval_cache, &mut self.state.pawn_cache)
        };
        let static_eval = if in_check {
            -INF
        } else {
            self.correct_eval(board, raw_eval, ply)
        };
        self.eval_stack[ply] = static_eval;

        // Teach the previous move's quiet history from every node, not only from beta cutoffs.
        // static_eval is ours; eval_stack[ply-1] was the previous mover's, so their eval gain is
        // -(static_eval + eval_stack[ply-1]).
        if ply >= 1 && !in_check && self.quiet_stack[ply - 1] && self.eval_stack[ply - 1] != -INF {
            let prev = self.move_stack[ply - 1];
            if prev != Move::NULL {
                if let Some((_, p)) = self.piece_stack[ply - 1] {
                    let gain = -(static_eval + self.eval_stack[ply - 1]);
                    let bonus = (gain * PREV_MOVE_GAIN_MULT).clamp(-PREV_MOVE_GAIN_CAP, PREV_MOVE_GAIN_CAP);
                    let them = board.side.flip().index();
                    let threats = Self::threat_masks_by(board, board.side);
                    let tm = Self::threats_for_piece(p.index(), threats);
                    let ft = (((1u64 << prev.from()) & tm) != 0) as usize;
                    let tt = (((1u64 << prev.to()) & tm) != 0) as usize;
                    let slot = &mut self.state.history[them][prev.from()][prev.to()][ft][tt];
                    let h = *slot as i32;
                    *slot = (h + bonus - (h * bonus.abs()) / 16_384).clamp(-16_384, 16_384) as i16;
                }
            }
        }

        let mut eval = static_eval;
        if !in_check && tt_bound != Bound::None && tt_score.abs() < MATE_BOUND {
            if (tt_bound == Bound::Lower && tt_score > eval)
                || (tt_bound == Bound::Upper && tt_score < eval)
                || tt_bound == Bound::Exact
            {
                eval = tt_score;
            }
        }

        // Proper improving flag: checks ply-2 (or ply-4 if ply-2 was in check), never falsely penalizes root/ply 1!
        let improving = if in_check {
            false
        } else if ply >= 2 && self.eval_stack[ply - 2] != -INF {
            static_eval > self.eval_stack[ply - 2]
        } else if ply >= 4 && self.eval_stack[ply - 4] != -INF {
            static_eval > self.eval_stack[ply - 4]
        } else {
            true
        };
        let tt_capture = tt_move != Move::NULL && (tt_move.is_capture() || tt_move.is_promotion());

        // Reverse Futility Pruning (RFP)
        if !is_pv && !tt_pv && !in_check && excluded == Move::NULL && depth <= 7 && eval.abs() < MATE_BOUND {
            let margin = self.limits.params.rfp_mult * depth - if improving { self.limits.params.rfp_imp } else { 0 };
            if eval - margin >= beta {
                if cached_eval.is_none() {
                    self.tt.store(board.hash, Move::NULL, 0, raw_eval, 0, Bound::None, tt_pv, self.tt_age);
                }
                // Fail-soft, but blended towards beta: returning the full eval overstates the
                // certainty of a cutoff that was never searched.
                return (eval + beta) / 2;
            }
        }

        // Razoring near leaves
        if !is_pv && !tt_pv && !in_check && excluded == Move::NULL && depth <= 2 && eval + self.limits.params.razor_mult * depth < alpha {
            let q = self.qsearch(board, alpha, beta, ply, in_check);
            if q <= alpha {
                return q;
            }
        }

        // Null Move Pruning (resets plies_from_null to 0 so repetitions never cross null moves!)
        let mut mate_threat = false;
        if !is_pv
            && !in_check
            && can_null
            && excluded == Move::NULL
            && depth >= 3
            && eval >= beta
            && board.has_non_pawn_material(board.side)
        {
            let r = 3 + depth / 3 + ((eval - beta) / 180).min(3);
            let old_ep = board.make_null_move();
            self.piece_stack[ply] = None;
            self.to_stack[ply] = 0;
            self.rep_hashes.push(board.hash);
            let nmp_score = -self.pvs(
                board,
                (depth - r).max(0),
                -beta,
                -beta + 1,
                ply + 1,
                false,
                !cut_node,
                Move::NULL,
                0,
                double_exts,
                false,
            );
            self.rep_hashes.pop();
            board.unmake_null_move(old_ep);

            if self.stopped {
                return 0;
            }
            if nmp_score <= -MATE_BOUND {
                mate_threat = true;
            }
            if nmp_score >= beta {
                let verified = if depth < 12 {
                    true
                } else {
                    let vs = self.pvs(
                        board,
                        (depth - r).max(0),
                        beta - 1,
                        beta,
                        ply,
                        false,
                        cut_node,
                        Move::NULL,
                        plies_from_null,
                        double_exts,
                        in_check,
                    );
                    if self.stopped {
                        return 0;
                    }
                    vs >= beta
                };
                if verified {
                    if cached_eval.is_none() {
                        self.tt.store(board.hash, Move::NULL, 0, raw_eval, 0, Bound::None, tt_pv, self.tt_age);
                    }
                    return if nmp_score >= MATE_BOUND { beta } else { nmp_score };
                }
            }
        }

        let counter = if ply >= 1 {
            match self.piece_stack[ply - 1] {
                Some((c, p)) => self.state.countermoves[c.index() * 6 + p.index()][self.to_stack[ply - 1]],
                None => Move::NULL,
            }
        } else {
            Move::NULL
        };

        let mut quiets_tried = [Move::NULL; 64];
        let mut quiets_pt = [0usize; 64];
        let mut quiets_count = 0usize;

        let mut caps_tried: [(Move, usize, usize); 32] = [(Move::NULL, 0, 0); 32];
        let mut caps_count = 0usize;

        let mut best_score = -INF;
        let mut best_move = Move::NULL;
        let mut legal_moves = 0usize;

        let mut list = MoveList::new();
        let mut scores = [0i32; 256];
        let mut qhists = [0i32; 256];
        let mut bad_caps = [(Move::NULL, 0i32); 64];
        let mut bad_caps_len = 0usize;
        let mut tried_stage2 = [Move::NULL; 3];
        let mut tried_stage2_len = 0usize;
        let mut check_dc_cache: Option<([u64; 6], u64)> = None;
        let staged_tt = excluded == Move::NULL && tt_move != Move::NULL && is_pseudo_legal(board, tt_move);

        // True 4-Stage Move Generation:
        //   Stage 0: TT move
        //   Stage 1: Captures & Queen Promotions (+ ProbCut); defers SEE < -20 to bad_caps
        //   Stage 2: Killers[0], Killers[1], Countermove (via fast is_pseudo_legal, NO quiet movegen!)
        //   Stage 3: Quiet moves + underpromotions (generate_quiets) + bad_caps
        for stage in if staged_tt { 0u8 } else { 1u8 }..=3u8 {
            if stage == 0 {
                list.moves[0] = tt_move;
                list.len = 1;
                scores[0] = 2_000_000;
            } else if stage == 1 {
                generate_captures(board, &mut list);
                self.score_tacticals(board, &list, tt_move, &mut scores);

                // ProbCut on captures/promotions in MVV-LVA priority order (no quiet moves generated yet!)
                if !is_pv
                    && !in_check
                    && excluded == Move::NULL
                    && depth >= 5
                    && beta.abs() < MATE_BOUND
                    && list.len > 0
                    && (tt_depth < depth - 3 || tt_score >= beta + self.limits.params.prob_margin)
                {
                    let prob_beta = (beta + self.limits.params.prob_margin).min(MATE_BOUND - 1);
                    let see_thresh = (prob_beta - eval).max(1);
                    let mut cap_idx = [0usize; 64];
                    let mut cap_n = 0usize;
                    for i in 0..list.len {
                        let mv = list.moves[i];
                        if !(staged_tt && mv == tt_move) && cap_n < 64 {
                            cap_idx[cap_n] = i;
                            cap_n += 1;
                        }
                    }
                    for a in 0..cap_n {
                        let mut best_b = a;
                        for b in (a + 1)..cap_n {
                            if scores[cap_idx[b]] > scores[cap_idx[best_b]] {
                                best_b = b;
                            }
                        }
                        cap_idx.swap(a, best_b);
                        let mv = list.moves[cap_idx[a]];
                        if !see_ge(board, mv, see_thresh) {
                            continue;
                        }
                        let moved_piece = board.mailbox[mv.from()];
                        if !board.make_move(mv) {
                            continue;
                        }
                        self.piece_stack[ply] = moved_piece;
                        self.to_stack[ply] = mv.to();
                        self.rep_hashes.push(board.hash);

                        let gives_check = board.in_check(board.side);
                        let mut pc_score = -self.qsearch(board, -prob_beta, -prob_beta + 1, ply + 1, gives_check);
                        if pc_score >= prob_beta && !self.stopped {
                            pc_score = -self.pvs(
                                board,
                                depth - 4,
                                -prob_beta,
                                -prob_beta + 1,
                                ply + 1,
                                true,
                                !cut_node,
                                Move::NULL,
                                plies_from_null + 1,
                                double_exts,
                                gives_check,
                            );
                        }

                        self.rep_hashes.pop();
                        board.unmake_move(mv);

                        if self.stopped {
                            return 0;
                        }
                        if pc_score >= prob_beta {
                            self.tt.store(board.hash, mv, score_to_tt(pc_score, ply), raw_eval, depth - 3, Bound::Lower, tt_pv, self.tt_age);
                            return pc_score;
                        }
                    }
                }
            } else if stage == 2 {
                list.len = 0;
                let cands = [
                    (self.killers[ply][0], 300_000),
                    (self.killers[ply][1], 290_000),
                    (counter, 280_000),
                ];
                for &(cm, sc) in &cands {
                    if cm == Move::NULL || cm == excluded || (staged_tt && cm == tt_move) || cm.is_capture() || cm.is_promotion() {
                        continue;
                    }
                    if tried_stage2[..tried_stage2_len].contains(&cm) {
                        continue;
                    }
                    if is_pseudo_legal(board, cm) {
                        let idx = list.len;
                        list.push(cm);
                        scores[idx] = sc;
                        tried_stage2[tried_stage2_len] = cm;
                        tried_stage2_len += 1;
                    }
                }
            } else {
                generate_quiets(board, &mut list);
                self.score_remaining_quiets(board, &list, &mut scores, &mut qhists, ply);
                // Append deferred bad captures after quiet moves
                for b_i in 0..bad_caps_len {
                    let (bmv, bsc) = bad_caps[b_i];
                    let idx = list.len;
                    list.push(bmv);
                    scores[idx] = bsc;
                }
            }

            let mut cut_off = false;
            for i in 0..list.len {
                let (mv, mscore, qhist) = if stage == 0 || stage == 2 {
                    (list.moves[i], scores[i], 0)
                } else if stage == 1 {
                    let (cand, cs, _) = Self::pick_best(&mut list, &mut scores, i);
                    if cand == excluded || (staged_tt && cand == tt_move) {
                        continue;
                    }
                    if cs >= 500_000 && cs < 700_000 && !see_ge(board, cand, -20) {
                        if bad_caps_len < 64 {
                            bad_caps[bad_caps_len] = (cand, -100_000 + (cs - 600_000));
                            bad_caps_len += 1;
                        }
                        continue;
                    }
                    (cand, cs, 0)
                } else {
                    let (cand, cs, best_i) = Self::pick_best(&mut list, &mut scores, i);
                    qhists.swap(i, best_i);
                    if cand == excluded
                        || (staged_tt && cand == tt_move)
                        || tried_stage2[..tried_stage2_len].contains(&cand)
                    {
                        continue;
                    }
                    (cand, cs, qhists[i])
                };
                if mv == excluded {
                    continue;
                }

                let is_quiet = !mv.is_capture() && !mv.is_promotion();
                let moved_piece = board.mailbox[mv.from()];
                let cap_victim = if mv.is_capture() {
                    if mv.flag() == Move::FLAG_EP {
                        0
                    } else {
                        board.mailbox[mv.to()].map(|(_, p)| p.index()).unwrap_or(0)
                    }
                } else {
                    0
                };

                // Late Move Pruning (LMP), History Pruning, Futility, and Main-Search SEE Pruning
                // Properly guards checking moves and promotions, with LAZY check/dc mask computation!
                if !is_pv
                    && !in_check
                    && !mate_threat
                    && ply > 0
                    && legal_moves > 0
                    && depth <= 5
                    && best_score.abs() < MATE_BOUND
                {
                    let (chk_masks, dc_blockers) = *check_dc_cache.get_or_insert_with(|| self.compute_check_and_dc(board));
                    let is_check_cand = moved_piece
                        .map(|(_, p)| ((1u64 << mv.to()) & chk_masks[p.index()]) != 0)
                        .unwrap_or(false)
                        || ((dc_blockers & (1u64 << mv.from())) != 0)
                        || mv.is_promotion()
                        || matches!(mv.flag(), Move::FLAG_KING_CASTLE | Move::FLAG_QUEEN_CASTLE);
                    if !is_check_cand {
                        if is_quiet && mscore < 280_000 {
                            let lmp_limit = (3 + depth * depth) as usize / if improving { 1 } else { 2 };
                            if depth <= 4 && legal_moves >= lmp_limit {
                                continue;
                            }
                            if depth <= 3 && qhist < -self.limits.params.hist_prune * depth {
                                continue;
                            }
                            let fut_margin = self.limits.params.fut_mult * depth - if improving { 0 } else { 35 };
                            if eval.abs() < MATE_BOUND && eval + fut_margin <= alpha {
                                continue;
                            }
                            if !see_ge(board, mv, -self.limits.params.see_quiet * depth) {
                                continue;
                            }
                        } else if mv.is_capture() && !see_ge(board, mv, -self.limits.params.see_cap * depth) {
                            continue;
                        }
                    }
                }

                // Singular Extensions (computed BEFORE making mv to avoid redundant make/unmake!)
                let mut ext = 0i32;
                let mut next_double_exts = double_exts;
                if depth >= 8
                    && ply > 0
                    && excluded == Move::NULL
                    && mv == tt_move
                    && tt_depth >= depth - 3
                    && tt_bound != Bound::Upper
                    && tt_score.abs() < MATE_BOUND
                {
                    // First verify mv is legal before running singular verification
                    let mv_legal = if board.make_move(mv) {
                        board.unmake_move(mv);
                        true
                    } else {
                        false
                    };
                    if !mv_legal {
                        continue;
                    }
                    let singular_beta = (tt_score - 2 * depth).max(-MATE_BOUND + 1);
                    let saved_killers = self.killers[ply];
                    let s_score = self.pvs(
                        board,
                        (depth - 1) / 2,
                        singular_beta - 1,
                        singular_beta,
                        ply,
                        false,
                        cut_node,
                        mv,
                        plies_from_null,
                        double_exts,
                        in_check,
                    );
                    self.killers[ply] = saved_killers;
                    self.eval_stack[ply] = static_eval;
                    if self.stopped {
                        return 0;
                    }
                    if s_score < singular_beta {
                        if !is_pv && s_score < singular_beta - 50 && double_exts < 6 {
                            ext = 2;
                            next_double_exts += 1;
                        } else {
                            ext = 1;
                        }
                    } else if singular_beta >= beta {
                        return singular_beta; // Multi-Cut pruning
                    } else if tt_score >= beta {
                        ext = -2;
                    } else if cut_node {
                        ext = -1;
                    }
                } else if is_pv
                    && moved_piece.map(|(_, p)| p == PieceType::Pawn).unwrap_or(false)
                    && matches!(mv.to() / 8, 1 | 6)
                {
                    ext = 1;
                }

                if !board.make_move(mv) {
                    continue;
                }
                legal_moves += 1;
                let gives_check = board.in_check(board.side);
                let root_nodes_start = if ply == 0 && self.thread_id == 0 { self.nodes } else { 0 };
                self.piece_stack[ply] = moved_piece;
                self.to_stack[ply] = mv.to();
                self.move_stack[ply] = mv;
                self.quiet_stack[ply] = is_quiet;
                self.rep_hashes.push(board.hash);

                let new_depth = (depth - 1 + ext).max(0);

                let score = if legal_moves == 1 {
                    -self.pvs(
                        board,
                        new_depth,
                        -beta,
                        -alpha,
                        ply + 1,
                        true,
                        if is_pv { false } else { !cut_node },
                        Move::NULL,
                        plies_from_null + 1,
                        next_double_exts,
                        gives_check,
                    )
                } else {
                    let mut r = 0i32;
                    let lmr_min_moves = if is_pv { 3 } else { 2 };
                    if depth >= 2 && new_depth > 1 && legal_moves >= lmr_min_moves && !mate_threat {
                        let base_fp = self.lmr_table[(depth as usize).min(63)][legal_moves.min(63)];
                        if is_quiet {
                            let mut r_fp = base_fp;
                            if tt_pv {
                                r_fp -= 1024 + if tt_score > alpha { 768 } else { 0 };
                            }
                            if cut_node && !is_pv {
                                r_fp += 1024 + if tt_move == Move::NULL { 768 } else { 0 };
                            }
                            if tt_capture {
                                r_fp += 768;
                            }
                            if gives_check {
                                r_fp -= 896;
                            }
                            if mscore >= 280_000 {
                                r_fp -= 896;
                            }
                            if !improving && !in_check && ply >= 2 {
                                r_fp += 896;
                            }
                            r_fp -= (qhist * 1024) / 14_336;
                            r = ((r_fp + 512) >> 10).clamp(0, new_depth - 1);
                        } else if mv.is_capture() && !is_pv && !gives_check {
                            let mut r_fp = if mscore < 0 {
                                1024 + base_fp / 2 + if cut_node { 768 } else { 0 }
                            } else if legal_moves >= 4 && !tt_pv {
                                base_fp / 3
                            } else {
                                0
                            };
                            if !improving && !in_check && ply >= 2 && r_fp > 0 {
                                r_fp += 512;
                            }
                            r = ((r_fp + 512) >> 10).clamp(0, new_depth - 1);
                        }
                    }

                    let mut s = if r > 0 {
                        -self.pvs(
                            board,
                            new_depth - r,
                            -alpha - 1,
                            -alpha,
                            ply + 1,
                            true,
                            true,
                            Move::NULL,
                            plies_from_null + 1,
                            next_double_exts,
                            gives_check,
                        )
                    } else {
                        alpha + 1
                    };

                    if s > alpha && !self.stopped {
                        let re_depth = if r > 0 && best_score > -INF {
                            let do_deeper = s > best_score + 60 + 10 * new_depth;
                            let do_shallower = s < best_score + new_depth;
                            (new_depth + (do_deeper as i32) - (do_shallower as i32)).max(1)
                        } else {
                            new_depth
                        };
                        s = -self.pvs(
                            board,
                            re_depth,
                            -alpha - 1,
                            -alpha,
                            ply + 1,
                            true,
                            !cut_node,
                            Move::NULL,
                            plies_from_null + 1,
                            next_double_exts,
                            gives_check,
                        );
                        if s > alpha && s < beta && !self.stopped {
                            s = -self.pvs(
                                board,
                                re_depth,
                                -beta,
                                -alpha,
                                ply + 1,
                                true,
                                false,
                                Move::NULL,
                                plies_from_null + 1,
                                next_double_exts,
                                gives_check,
                            );
                        }
                    }
                    s
                };

                if ply == 0 && self.thread_id == 0 {
                    self.root_nodes[mv.from() * 64 + mv.to()] += self.nodes - root_nodes_start;
                }
                self.rep_hashes.pop();
                board.unmake_move(mv);

                if self.stopped {
                    return 0;
                }

                if score > best_score {
                    best_score = score;
                    best_move = mv;

                    if score > alpha {
                        alpha = score;

                        // Singular verification searches alternatives at the caller's ply.
                        // Its cutoff move must not overwrite the caller's saved line.
                        if excluded == Move::NULL {
                            self.pv_table[ply][0] = mv;
                            let child_len = self.pv_len[ply + 1].min(MAX_PLY - 1);
                            for k in 0..child_len {
                                self.pv_table[ply][1 + k] = self.pv_table[ply + 1][k];
                            }
                            self.pv_len[ply] = 1 + child_len;
                        }

                        if alpha >= beta {
                            let bonus = (depth * 220 - 140).clamp(16, 2200);
                            if is_quiet {
                                if self.killers[ply][0] != mv {
                                    self.killers[ply][1] = self.killers[ply][0];
                                    self.killers[ply][0] = mv;
                                }
                                if ply >= 1 {
                                    if let Some((pc, pt)) = self.piece_stack[ply - 1] {
                                        self.state.countermoves[pc.index() * 6 + pt.index()][self.to_stack[ply - 1]] = mv;
                                    }
                                }
                                let us = board.side.index();
                                let moved_pt = moved_piece.map(|(_, p)| p.index()).unwrap_or(0);
                                let threats = Self::opp_threat_masks(board);
                                self.update_quiet_histories(board, us, mv, moved_pt, ply, bonus, threats);
                                for q_idx in 0..quiets_count {
                                    self.update_quiet_histories(board, us, quiets_tried[q_idx], quiets_pt[q_idx], ply, -bonus, threats);
                                }
                            } else if mv.is_capture() {
                                let mover_idx = moved_piece.map(|(c, p)| c.index() * 6 + p.index()).unwrap_or(0);
                                self.update_cap_history(mover_idx, mv.to(), cap_victim, bonus);
                                for c_idx in 0..caps_count {
                                    let (cmv, cm_idx, cv_idx) = caps_tried[c_idx];
                                    self.update_cap_history(cm_idx, cmv.to(), cv_idx, -bonus);
                                }
                            }
                            cut_off = true;
                            break;
                        }
                    }
                }

                if is_quiet && quiets_count < 64 {
                    quiets_tried[quiets_count] = mv;
                    quiets_pt[quiets_count] = moved_piece.map(|(_, p)| p.index()).unwrap_or(0);
                    quiets_count += 1;
                } else if mv.is_capture() && caps_count < 32 {
                    let mover_idx = moved_piece.map(|(c, p)| c.index() * 6 + p.index()).unwrap_or(0);
                    caps_tried[caps_count] = (mv, mover_idx, cap_victim);
                    caps_count += 1;
                }
            }
            if cut_off {
                break;
            }
        }

        if legal_moves == 0 {
            return if excluded != Move::NULL {
                alpha
            } else if in_check {
                -MATE_SCORE + ply as i32
            } else {
                0
            };
        }

        if excluded == Move::NULL {
            let bound = if best_score >= beta {
                Bound::Lower
            } else if best_score > orig_alpha {
                Bound::Exact
            } else {
                Bound::Upper
            };
            if !in_check && (best_move == Move::NULL || (!best_move.is_capture() && !best_move.is_promotion())) {
                self.update_corr_hist(board, ply, depth, raw_eval, static_eval, best_score, bound);
            }
            self.tt.store(
                board.hash,
                best_move,
                score_to_tt(best_score, ply),
                raw_eval,
                depth,
                bound,
                tt_pv,
                self.tt_age,
            );
        }

        best_score
    }

    pub fn search(&mut self, board: &mut Board, verbose: bool) -> (Move, i32) {
        let mut best_move = Move::NULL;
        let mut best_score: i32 = 0;
        let mut prev_score: i32 = 0;
        let mut stability = 0u32;
        let in_check = board.in_check(board.side);

        let mut depth = 1i32;
        while depth <= self.limits.max_depth {
            // Lazy SMP thread depth diversity: stagger helper threads across complementary depths
            if self.thread_id > 0 && depth > 1 {
                let period = 2 + (self.thread_id % 3) as i32; // 2, 3, or 4
                let phase = (self.thread_id / 3) as i32;
                if (depth + phase) % period == 0 && depth < self.limits.max_depth {
                    depth += 1;
                    continue;
                }
            }

            self.seldepth = 0;
            if self.thread_id == 0 {
                self.root_nodes.fill(0);
            }
            let mut delta = 16 + ((self.thread_id as i32 & 3) * 3);
            let (mut alpha, mut beta) = if depth >= 4 && best_score.abs() < MATE_BOUND {
                (best_score - delta, best_score + delta)
            } else {
                (-INF, INF)
            };

            let score = loop {
                let s = self.pvs(board, depth, alpha, beta, 0, true, false, Move::NULL, 128, 0, in_check);
                if self.stopped {
                    break s;
                }
                if s <= alpha && alpha > -INF {
                    beta = (alpha + beta) / 2;
                    alpha = (s - delta).max(-INF);
                    delta += delta / 2 + 4;
                    if delta > 500 {
                        alpha = -INF;
                    }
                } else if s >= beta && beta < INF {
                    beta = (s + delta).min(INF);
                    delta += delta / 2 + 4;
                    if delta > 500 {
                        beta = INF;
                    }
                } else {
                    break s;
                }
            };

            if self.stopped {
                break;
            }

            if self.pv_len[0] > 0 {
                let new_best = self.pv_table[0][0];
                if new_best == best_move {
                    stability += 1;
                } else {
                    stability = 0;
                }
                prev_score = best_score;
                best_move = new_best;
                best_score = score;
                self.completed_depth = depth;
            }

            self.flush_nodes();

            if verbose && self.thread_id == 0 {
                let ms = self.start.elapsed().as_millis().max(1) as u64;
                let total_nodes = self.shared_nodes.load(Ordering::Relaxed);
                let nps = (total_nodes * 1000) / ms;
                let score_str = if best_score.abs() >= MATE_BOUND {
                    let mate_plies = MATE_SCORE - best_score.abs();
                    let mate_moves = (mate_plies + 1) / 2;
                    if best_score > 0 {
                        format!("mate {mate_moves}")
                    } else {
                        format!("mate -{mate_moves}")
                    }
                } else {
                    format!("cp {best_score}")
                };
                let mut pv_str = String::new();
                for k in 0..self.pv_len[0] {
                    if k > 0 {
                        pv_str.push(' ');
                    }
                    pv_str.push_str(&self.pv_table[0][k].to_uci());
                }
                println!(
                    "info depth {depth} seldepth {} score {score_str} nodes {total_nodes} nps {nps} time {ms} pv {pv_str}",
                    self.seldepth
                );
            }

            if self.thread_id == 0 {
                // Only stop early on a PROVEN WINNING forced mate (never abort defense search when getting mated!)
                if best_score >= MATE_BOUND && (MATE_SCORE - best_score) <= depth && depth >= 4 {
                    break;
                }
                let mut eff_soft = self.limits.soft_ms;
                if depth >= 5 && best_score < prev_score - 55 {
                    eff_soft = (eff_soft * 170 / 100).min(self.limits.hard_ms);
                } else if depth >= 5 && best_score < prev_score - 25 {
                    eff_soft = (eff_soft * 140 / 100).min(self.limits.hard_ms);
                } else if depth >= 6 && stability == 0 {
                    eff_soft = (eff_soft * 135 / 100).min(self.limits.hard_ms);
                } else if depth >= 8 && best_move != Move::NULL {
                    let tot_rn: u64 = self.root_nodes.iter().sum();
                    let best_rn = self.root_nodes[best_move.from() * 64 + best_move.to()];
                    if tot_rn > 0 {
                        let pct = (best_rn * 100) / tot_rn;
                        if stability >= 6 && pct >= 90 {
                            eff_soft = eff_soft * 55 / 100;
                        } else if stability >= 5 && pct >= 82 {
                            eff_soft = eff_soft * 68 / 100;
                        } else if stability >= 4 && pct >= 70 {
                            eff_soft = eff_soft * 82 / 100;
                        }
                    }
                }
                if self.start.elapsed() >= Duration::from_millis(eff_soft) {
                    break;
                }
            }
            depth += 1;
        }

        self.flush_nodes();
        if self.thread_id == 0 {
            self.stop.store(true, Ordering::Relaxed);
        }

        if self.thread_id == 0 && best_move == Move::NULL {
            let mut list = MoveList::new();
            generate_pseudo_legal(board, &mut list);
            for i in 0..list.len {
                let mv = list.moves[i];
                if board.make_move(mv) {
                    board.unmake_move(mv);
                    best_move = mv;
                    break;
                }
            }
        }

        (best_move, best_score)
    }
}

/// Run Lazy SMP multi-threaded search reusing persistent per-thread worker states across moves.
pub fn search_smp(
    tt: &TranspositionTable,
    pool: &mut SearchPool,
    board: &Board,
    stop: Arc<AtomicBool>,
    tt_age: u8,
    limits: SearchLimits,
    rep_hashes: &[u64],
    threads: usize,
    verbose: bool,
) -> (Move, i32, u64) {
    let n_threads = threads.clamp(1, 64);
    pool.resize(n_threads);
    for w in &mut pool.workers {
        w.age_for_next_move();
    }
    let shared_nodes = AtomicU64::new(0);

    if n_threads == 1 {
        let mut b = board.clone();
        let mut main_searcher = Searcher::new(
            tt,
            &mut pool.workers[0],
            Arc::clone(&stop),
            &shared_nodes,
            0,
            tt_age,
            limits,
            rep_hashes.to_vec(),
        );
        let (mv, sc) = main_searcher.search(&mut b, verbose);
        return (mv, sc, shared_nodes.load(Ordering::Relaxed));
    }

    std::thread::scope(|s| {
        let (first, rest) = pool.workers.split_first_mut().unwrap();
        let mut handles = Vec::with_capacity(n_threads - 1);
        for (idx, worker_state) in rest.iter_mut().enumerate() {
            let tid = idx + 1;
            let stop_c = Arc::clone(&stop);
            let sn = &shared_nodes;
            let mut hb = board.clone();
            let hrep = rep_hashes.to_vec();
            let hlim = SearchLimits {
                soft_ms: u64::MAX / 2,
                hard_ms: u64::MAX / 2,
                max_depth: limits.max_depth,
                max_nodes: limits.max_nodes,
                params: limits.params,
            };
            handles.push(s.spawn(move || {
                let mut helper = Searcher::new(tt, worker_state, stop_c, sn, tid, tt_age, hlim, hrep);
                let (mv, sc) = helper.search(&mut hb, false);
                (mv, sc, helper.completed_depth)
            }));
        }

        let mut mb = board.clone();
        let mut main_searcher = Searcher::new(
            tt,
            first,
            Arc::clone(&stop),
            &shared_nodes,
            0,
            tt_age,
            limits,
            rep_hashes.to_vec(),
        );
        let (main_mv, main_sc) = main_searcher.search(&mut mb, verbose);
        stop.store(true, Ordering::Relaxed);

        let mut candidates = Vec::with_capacity(n_threads);
        if main_mv != Move::NULL && main_searcher.completed_depth > 0 {
            candidates.push((main_mv, main_sc, main_searcher.completed_depth));
        }
        for h in handles {
            if let Ok((mv, sc, d)) = h.join() {
                if mv != Move::NULL && d > 0 {
                    candidates.push((mv, sc, d));
                }
            }
        }

        let (best_mv, best_sc, best_d) = if candidates.is_empty() || main_sc >= MATE_BOUND {
            (main_mv, main_sc, main_searcher.completed_depth)
        } else if candidates.len() == 1 {
            // A helper may be the only worker to finish a depth on a small budget.
            candidates[0]
        } else {
            // Safe depth-filtered weighted voting: shallow helper threads cannot override deeper refutations!
            let max_d = candidates.iter().map(|c| c.2).max().unwrap_or(1);
            let deep_cands: Vec<(Move, i32, i32)> = candidates
                .iter()
                .copied()
                .filter(|&(_, sc, d)| sc >= MATE_BOUND || d >= max_d - 1)
                .collect();
            let pool_cands = if deep_cands.is_empty() { &candidates } else { &deep_cands };

            let min_sc = pool_cands.iter().map(|c| c.1).min().unwrap_or(main_sc);
            let mut chosen_mv = main_mv;
            let mut chosen_sc = main_sc;
            let mut chosen_d = main_searcher.completed_depth;

            let vote_for = |target: Move| -> i64 {
                pool_cands
                    .iter()
                    .filter(|&&(mv, _, _)| mv == target)
                    .map(|&(_, sc, d)| {
                        // Clamp score diff so one outlier score can't swamp consensus; weight depth quadratically
                        let s_bonus = (sc - min_sc + 14).clamp(1, 200) as i64;
                        let d_w = (d.max(1) as i64) * (d.max(1) as i64);
                        s_bonus * d_w
                    })
                    .sum()
            };

            let mut best_vote = vote_for(chosen_mv);
            for &(mv, sc, d) in pool_cands {
                if sc >= MATE_BOUND && (chosen_sc < MATE_BOUND || sc > chosen_sc) {
                    chosen_mv = mv;
                    chosen_sc = sc;
                    chosen_d = d;
                    best_vote = vote_for(mv);
                } else if chosen_sc < MATE_BOUND && sc > -MATE_BOUND {
                    let v = vote_for(mv);
                    if v > best_vote || (v == best_vote && d > chosen_d) {
                        chosen_mv = mv;
                        chosen_sc = sc;
                        chosen_d = d;
                        best_vote = v;
                    }
                }
            }
            (chosen_mv, chosen_sc, chosen_d)
        };

        let total_nodes = shared_nodes.load(Ordering::Relaxed);
        if verbose && best_mv != main_mv && best_mv != Move::NULL {
            let ms = main_searcher.start.elapsed().as_millis().max(1) as u64;
            let nps = (total_nodes * 1000) / ms;
            let score_str = if best_sc.abs() >= MATE_BOUND {
                let mate_moves = (MATE_SCORE - best_sc.abs() + 1) / 2;
                if best_sc > 0 { format!("mate {mate_moves}") } else { format!("mate -{mate_moves}") }
            } else {
                format!("cp {best_sc}")
            };
            println!(
                "info depth {best_d} seldepth {} score {score_str} nodes {total_nodes} nps {nps} time {ms} pv {}",
                main_searcher.seldepth,
                best_mv.to_uci()
            );
        }

        (best_mv, best_sc, total_nodes)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_completed_pv_replays_legally() {
        let mut board = Board::from_fen("2rqkbnr/1p1bpppp/p1np4/8/4P2P/2NQ1N2/PPP1BPP1/R1B1K2R b KQk - 4 8").unwrap();
        let tt = TranspositionTable::new(64);
        let mut state = WorkerState::new();
        let nodes = AtomicU64::new(0);
        let stop = Arc::new(AtomicBool::new(false));
        let limits = SearchLimits { max_depth: 9, ..SearchLimits::default() };
        let mut searcher = Searcher::new(&tt, &mut state, stop, &nodes, 0, 1, limits, vec![board.hash]);
        let (best, _) = searcher.search(&mut board, false);
        let pv = &searcher.pv_table[0][..searcher.pv_len[0]];
        assert_eq!(pv.first(), Some(&best));
        for &mv in pv {
            let mut moves = MoveList::new();
            generate_pseudo_legal(&board, &mut moves);
            assert!(moves.as_slice().contains(&mv) && board.make_move(mv), "invalid PV move {}", mv.to_uci());
        }
    }

    #[test]
    fn test_node_limit_shared_across_workers() {
        let b = Board::startpos();
        let tt = TranspositionTable::new(1);
        let mut pool = SearchPool::new(4);
        for threads in [4, 1] {
            let lim = SearchLimits { max_nodes: 20_000, ..SearchLimits::default() };
            let stop = Arc::new(AtomicBool::new(false));
            let (mv, _, nodes) = search_smp(&tt, &mut pool, &b, stop, 1, lim, &[b.hash], threads, false);
            assert_eq!(nodes, 20_000, "{threads} threads");
            assert_ne!(mv, Move::NULL);
        }
    }

    #[test]
    fn test_stalemate_before_pruning() {
        // The b7 pawn appears mobile but is pinned to a8 by the queen.
        let mut b = Board::from_fen("kB6/1pK5/8/3Q4/8/8/8/8 b - - 0 1").unwrap();
        let tt = TranspositionTable::new(1);
        let mut state = WorkerState::new();
        let nodes = AtomicU64::new(0);
        let stop = Arc::new(AtomicBool::new(false));
        let mut searcher = Searcher::new(&tt, &mut state, stop, &nodes, 0, 1, SearchLimits::default(), vec![b.hash]);
        for depth in [0, 1] {
            let score = searcher.pvs(&mut b, depth, -2001, -2000, 1, true, true, Move::NULL, 1, 0, false);
            assert_eq!(score, 0, "depth {depth}");
        }
    }

    #[test]
    fn test_stalemate_at_search_horizon() {
        // Qxb6 stalemates; every other move reaches the 50-move draw.
        let b = Board::from_fen("k7/8/1r6/8/8/8/8/1Q5K w - - 99 80").unwrap();
        let tt = TranspositionTable::new(1);
        let mut pool = SearchPool::new(1);
        let lim = SearchLimits { max_depth: 1, ..SearchLimits::default() };
        let stop = Arc::new(AtomicBool::new(false));
        let (_, score, _) = search_smp(&tt, &mut pool, &b, stop, 1, lim, &[b.hash], 1, false);
        assert!(score.abs() <= 1, "Expected draw, got {score}");
    }

    #[test]
    fn test_search_depth7_smoke() {
        let _ = crate::attacks::tables();
        let tt = Arc::new(TranspositionTable::new(16));
        let mut pool = SearchPool::new(1);
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        for fen in fens {
            let b = Board::from_fen(fen).unwrap();
            let mut lim = SearchLimits::default();
            lim.max_depth = 7;
            let stop = Arc::new(AtomicBool::new(false));
            let (mv, _, _) = search_smp(&tt, &mut pool, &b, stop, 1, lim, &[b.hash], 1, false);
            assert_ne!(mv, Move::NULL);
        }
    }

    #[test]
    fn test_fifty_move_checkmate_takes_precedence_over_draw() {
        let _ = crate::attacks::tables();
        let tt = Arc::new(TranspositionTable::new(16));
        let mut pool = SearchPool::new(1);

        let mut b = Board::from_fen("7k/5Q2/6K1/8/8/8/8/8 w - - 99 1").unwrap();
        let mut lim = SearchLimits::default();
        lim.max_depth = 5;
        let stop = Arc::new(AtomicBool::new(false));
        let (mv, score, _) = search_smp(&tt, &mut pool, &b, stop, 1, lim, &[b.hash], 1, false);
        assert!(score >= MATE_BOUND, "Expected mate score on 50th-move checkmate, got {score} (move {})", mv.to_uci());
        assert!(b.make_move(mv));
        assert!(b.in_check(b.side));
        let mut list = MoveList::new();
        generate_pseudo_legal(&b, &mut list);
        let mut replies = 0;
        for i in 0..list.len {
            if b.make_move(list.moves[i]) {
                b.unmake_move(list.moves[i]);
                replies += 1;
            }
        }
        assert_eq!(replies, 0, "Expected mating move, got {}", mv.to_uci());

        tt.clear();
        pool.clear();
        let b_draw = Board::from_fen("7k/8/8/8/8/8/4Q3/4K3 w - - 99 1").unwrap();
        let mut lim2 = SearchLimits::default();
        lim2.max_depth = 5;
        let stop2 = Arc::new(AtomicBool::new(false));
        let (_, draw_score, _) = search_smp(&tt, &mut pool, &b_draw, stop2, 2, lim2, &[b_draw.hash], 1, false);
        assert!(draw_score.abs() <= 2, "Expected 50-move draw score, got {draw_score}");
    }

    #[test]
    fn test_insufficient_material_search_draws() {
        assert!(Board::from_fen("k7/8/8/8/8/8/4K3/8 w - - 0 1").unwrap().is_insufficient_material());
        assert!(Board::from_fen("k7/8/8/8/8/4B3/4K3/8 w - - 0 1").unwrap().is_insufficient_material());
        assert!(Board::from_fen("k7/8/8/8/8/4N3/4K3/8 w - - 0 1").unwrap().is_insufficient_material());
        assert!(Board::from_fen("k7/8/8/8/8/4B3/4K3/2b5 w - - 0 1").unwrap().is_insufficient_material());
        assert!(!Board::from_fen("k7/8/8/8/8/4B3/4K3/3b4 w - - 0 1").unwrap().is_insufficient_material());
        assert!(!Board::from_fen("k7/8/8/8/8/4N3/4K3/3n4 w - - 0 1").unwrap().is_insufficient_material());
        assert!(!Board::from_fen("k7/8/8/8/8/4N3/4K3/3b4 w - - 0 1").unwrap().is_insufficient_material());
        assert!(!Board::from_fen("k7/8/8/8/8/4P3/4K3/8 w - - 0 1").unwrap().is_insufficient_material());
        assert!(!Board::from_fen("k7/8/8/8/8/4R3/4K3/8 w - - 0 1").unwrap().is_insufficient_material());

        let _ = crate::attacks::tables();
        let tt = Arc::new(TranspositionTable::new(16));
        let mut pool = SearchPool::new(1);
        for fen in [
            "k7/8/8/8/8/4B3/4K3/8 w - - 0 1",
            "k7/8/8/8/8/4N3/4K3/8 w - - 0 1",
            "k7/8/8/8/8/4B3/4K3/2b5 w - - 0 1",
        ] {
            tt.clear();
            pool.clear();
            let b = Board::from_fen(fen).unwrap();
            let mut lim = SearchLimits::default();
            lim.max_depth = 6;
            let stop = Arc::new(AtomicBool::new(false));
            let (mv, score, _) = search_smp(&tt, &mut pool, &b, stop, 1, lim, &[b.hash], 1, false);
            assert_ne!(mv, Move::NULL);
            assert!(score.abs() <= 2, "Expected draw score for {fen}, got {score}");
        }
    }
}

//! Depth-first proof-number search. Cached results guide the search, but
//! every defense must pass a separate replay with the actual game history.
use crate::attacks::{bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks};
use crate::board::Board;
use crate::movegen::{MoveList, generate_pseudo_legal};
use crate::types::{Move, PieceType, pop_lsb};
use crate::zobrist::ZOBRIST;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

fn draw(b: &Board) -> bool {
    if b.halfmove >= 100 || b.is_insufficient_material() {
        return true;
    }
    if b.halfmove < 8 {
        return false;
    }
    // Ignoring EP rights can reject a proof, but cannot hide a repetition
    // when an uncapturable EP target was recorded.
    let strip_ep =
        |hash: u64, ep: Option<u8>| hash ^ ep.map_or(0, |sq| ZOBRIST.ep_file[usize::from(sq % 8)]);
    let current = strip_ep(b.hash, b.ep_sq);
    b.history
        .iter()
        .rev()
        .take(b.halfmove as usize)
        .skip(1)
        .step_by(2)
        .filter(|u| strip_ep(u.hash, u.ep_sq) == current)
        .nth(1)
        .is_some()
}

#[derive(Default)]
struct ZKey(u64);
impl Hasher for ZKey {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        self.0 = u64::from_ne_bytes(bytes.try_into().unwrap());
    }
    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}
fn key(hash: u64, left: u8) -> u64 {
    hash ^ u64::from(left).wrapping_mul(0x9e3779b97f4a7c15)
}

const INF: u32 = 1 << 29;
#[derive(Clone, Copy)]
struct Entry {
    p: u32,
    d: u32,
    best: Move,
}
const WIN: Entry = Entry {
    p: 0,
    d: INF,
    best: Move::NULL,
};
const LOSS: Entry = Entry {
    p: INF,
    d: 0,
    best: Move::NULL,
};
struct Search<'a> {
    map: HashMap<u64, Entry, BuildHasherDefault<ZKey>>,
    nodes: usize,
    limit: usize,
    max_entries: usize,
    mode: Mode,
    stop: &'a AtomicBool,
    deadline: Option<Instant>,
}
#[derive(Clone, Copy)]
enum Mode {
    Forcing(u8),
    Threats(u8),
    Open,
}
// Equivalent to asking is_square_attacked for each adjacent square.
// This is only a filter on the attacking side, never on legal replies.
fn confined(b: &Board) -> bool {
    let us = b.side.flip();
    let a = &b.pieces[us.index()];
    let mut free =
        king_attacks(b.king_sq(b.side)) & !(b.occ[b.side.index()] | king_attacks(b.king_sq(us)));
    if free.count_ones() <= 2 {
        return true;
    }
    let mut p = a[0];
    while p != 0 {
        free &= !pawn_attacks(us, pop_lsb(&mut p));
    }
    p = a[1];
    while p != 0 {
        free &= !knight_attacks(pop_lsb(&mut p));
    }
    p = a[2] | a[4];
    while p != 0 {
        free &= !bishop_attacks(pop_lsb(&mut p), b.all_occ);
    }
    p = a[3] | a[4];
    while p != 0 {
        free &= !rook_attacks(pop_lsb(&mut p), b.all_occ);
    }
    free.count_ones() <= 2
}
fn mobile(b: &mut Board) -> bool {
    let mut l = MoveList::new();
    generate_pseudo_legal(b, &mut l);
    for &m in l.as_slice() {
        if b.make_move(m) {
            b.unmake_move(m);
            return true;
        }
    }
    false
}
impl Search<'_> {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed) || self.deadline.is_some_and(|d| Instant::now() >= d)
    }
    fn visit(&mut self, b: &mut Board, left: u8, thp: u32, thd: u32) -> Entry {
        self.nodes += 1;
        if self.nodes % 32 == 0 && self.stopped() {
            self.limit = 0;
            return LOSS;
        }
        let attack = left % 2 == 1;
        let check = b.in_check(b.side);
        if left == 0 || draw(b) {
            return if !attack && check && !mobile(b) {
                WIN
            } else {
                LOSS
            };
        }
        let mut l = MoveList::new();
        generate_pseudo_legal(b, &mut l);
        let mut children = Vec::with_capacity(l.len);
        for &m in l.as_slice() {
            if !b.make_move(m) {
                continue;
            }
            let gives = attack && b.in_check(b.side);
            if attack && gives && !mobile(b) {
                b.unmake_move(m);
                return Entry { best: m, ..WIN };
            }
            if attack && left == 1 {
                b.unmake_move(m);
                continue;
            }
            if attack && !gives && !check {
                let skip = match self.mode {
                    Mode::Open => false,
                    Mode::Threats(cutoff) => left > cutoff && !m.is_promotion(),
                    Mode::Forcing(cutoff) if !m.is_promotion() => left > cutoff || !confined(b),
                    Mode::Forcing(_) => m.promo_piece() != PieceType::Queen,
                };
                if skip {
                    b.unmake_move(m);
                    continue;
                }
            }
            let key = key(b.hash, left - 1);
            b.unmake_move(m);
            let weight = if !attack || gives {
                1
            } else if check || m.is_promotion() {
                3
            } else {
                8
            };
            let e = self.map.get(&key).copied().unwrap_or(Entry {
                p: weight,
                d: 1,
                best: Move::NULL,
            });
            if !attack && e.d == 0 {
                return LOSS;
            }
            if attack && e.p == 0 {
                return Entry { best: m, ..WIN };
            }
            children.push((m, key, e));
        }
        if children.is_empty() {
            return if !attack && check { WIN } else { LOSS };
        }
        loop {
            let (mut low, mut next, mut sum, mut idx) = (INF, INF, 0u32, 0usize);
            for (i, (_, _, e)) in children.iter().enumerate() {
                let (a, c) = if attack { (e.p, e.d) } else { (e.d, e.p) };
                sum = (sum + c).min(INF);
                if a < low {
                    next = low;
                    low = a;
                    idx = i;
                } else {
                    next = next.min(a);
                }
            }
            let (p, d) = if attack { (low, sum) } else { (sum, low) };
            let (m, key, prev) = children[idx];
            if p >= thp
                || d >= thd
                || self.nodes >= self.limit
                || self.map.len() >= self.max_entries
            {
                return Entry { p, d, best: m };
            }
            let threshold = (next + next / 3 + 1).min(INF);
            let (cp, cd) = if attack {
                (thp.min(threshold), thd - sum + prev.d)
            } else {
                (thp - sum + prev.p, thd.min(threshold))
            };
            assert!(b.make_move(m));
            let entry = self.visit(b, left - 1, cp, cd);
            b.unmake_move(m);
            if left > 1 {
                self.map.insert(key, entry);
            }
            children[idx].2 = entry;
        }
    }
    fn replay(
        &self,
        b: &mut Board,
        left: u8,
        path: &mut Vec<Move>,
        leaves: &mut Vec<String>,
    ) -> bool {
        if leaves.len() >= 50000 || self.stopped() {
            return false;
        }
        if left % 2 == 0 && b.in_check(b.side) && !mobile(b) {
            leaves.push(
                path.iter()
                    .map(|m| m.to_uci())
                    .collect::<Vec<_>>()
                    .join(" "),
            );
            return true;
        }
        if left == 0 || draw(b) {
            return false;
        }
        let mut moves = MoveList::new();
        generate_pseudo_legal(b, &mut moves);
        let only = if left % 2 == 1 {
            let Some(e) = self.map.get(&key(b.hash, left)) else {
                return false;
            };
            Some(e.best)
        } else {
            None
        };
        let mut any = false;
        for &m in moves.as_slice() {
            if only.is_some_and(|v| v != m) || !b.make_move(m) {
                continue;
            }
            any = true;
            path.push(m);
            let ok = self.replay(b, left - 1, path, leaves);
            b.unmake_move(m);
            path.pop();
            if !ok {
                return false;
            }
        }
        any
    }
}

pub fn solve(
    board: &Board,
    depth: u8,
    limit: usize,
    stop: &AtomicBool,
    deadline: Option<Instant>,
) -> (usize, Vec<String>) {
    if depth % 2 == 0 || depth > 39 || limit == 0 || stop.load(Ordering::Relaxed) {
        return (0, vec![]);
    }
    // For deep requests start with three forcing turns; allow quiet net-building
    // moves later. Short studies can start with a quiet key.
    let mut s = Search {
        map: HashMap::default(),
        nodes: 0,
        limit,
        max_entries: if limit > 3_000_000 {
            7_200_000
        } else {
            1_800_000
        },
        mode: Mode::Forcing(if depth >= 21 { depth - 6 } else { depth }),
        stop,
        deadline,
    };
    let mut b = board.clone();
    let mut result = s.visit(&mut b, depth, INF, INF);
    for mode in [Mode::Threats(depth.saturating_sub(6)), Mode::Open] {
        if result.p == 0 || s.nodes >= limit || s.stopped() {
            break;
        }
        if depth < 21 && !matches!(mode, Mode::Open) {
            continue;
        }
        // Retain only winning candidates. Earlier misses may rely on the
        // narrower move filter; the final replay is still mandatory.
        s.map.retain(|_, e| e.p == 0);
        s.mode = mode;
        result = s.visit(&mut b, depth, INF, INF);
    }
    s.map.insert(key(b.hash, depth), result);
    let mut leaves = Vec::new();
    if result.p != 0 || !s.replay(&mut b, depth, &mut Vec::new(), &mut leaves) || s.stopped() {
        leaves.clear();
    }
    (s.nodes, leaves)
}

// A certificate belongs to one exact UCI game history. A transposition or a
// fresh FEN may have different repetition rights, so never reuse by board hash.
#[derive(Default)]
pub struct Strategy {
    root: String,
    lines: Vec<String>,
}
impl Strategy {
    pub fn probe(
        &mut self,
        board: &Board,
        key: &str,
        moves: u8,
        ms: u64,
        stop: &AtomicBool,
    ) -> (usize, Option<String>) {
        let depth = moves * 2 - 1;
        if let Some(line) = self
            .continuation(key)
            .filter(|s| s.split_whitespace().count() <= usize::from(depth))
        {
            return (0, Some(line.to_owned()));
        }
        if ms < 100 {
            return (0, None);
        }
        let deadline = Instant::now() + std::time::Duration::from_millis(ms.min(10_000) * 9 / 10);
        let (nodes, lines) = solve(board, depth, 3_000_000, stop, Some(deadline));
        if lines.is_empty() {
            return (nodes, None);
        }
        println!("info string verified {} mating lines", lines.len());
        self.remember(key.to_owned(), lines);
        (nodes, self.continuation(key).map(str::to_owned))
    }
    fn remember(&mut self, root: String, lines: Vec<String>) {
        self.root = root;
        self.lines = lines;
    }
    fn continuation(&self, position: &str) -> Option<&str> {
        if self.lines.is_empty() {
            return None;
        }
        let suffix = position.strip_prefix(&self.root)?;
        let moves = if suffix.is_empty() {
            ""
        } else {
            suffix.strip_prefix(' ')?
        };
        if moves.split_whitespace().count() % 2 != 0 {
            return None;
        }
        self.lines
            .iter()
            .filter_map(|line| {
                if moves.is_empty() {
                    Some(line.as_str())
                } else {
                    line.strip_prefix(moves)?.strip_prefix(' ')
                }
            })
            .max_by_key(|line| line.split_whitespace().count())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn certifies_mate_not_stalemate() {
        let stop = AtomicBool::new(false);
        for (fen, expected) in [
            ("8/6Pp/5K1k/7p/8/8/8/8 w - - 0 1", true),
            ("7k/5K2/6Q1/8/8/8/8/8 b - - 0 1", false),
            ("7k/8/5K2/8/8/8/8/Q7 w - - 98 1", false),
        ] {
            let b = Board::from_fen(fen).unwrap();
            assert_eq!(!solve(&b, 3, 10000, &stop, None).1.is_empty(), expected);
        }
    }
    #[test]
    fn strategy_is_history_scoped() {
        let mut s = Strategy::default();
        s.remember("startpos".into(), vec!["e2e4 e7e5 g1f3".into()]);
        assert_eq!(s.continuation("startpos e2e4 e7e5"), Some("g1f3"));
        assert!(s.continuation("startpos e2e4").is_none());
        assert!(s.continuation("startpos e2e4 c7c5").is_none());
        assert!(s.continuation("fen e2e4 e7e5").is_none());
    }
    #[test]
    fn interrupted_proof_is_unknown() {
        let b = Board::from_fen("8/6Pp/5K1k/7p/8/8/8/8 w - - 0 1").unwrap();
        assert!(
            solve(&b, 3, 10000, &AtomicBool::new(true), None)
                .1
                .is_empty()
        );
        assert!(
            solve(&b, 3, 10000, &AtomicBool::new(false), Some(Instant::now()))
                .1
                .is_empty()
        );
    }
    #[test]
    fn checkmate_precedes_fifty_move_draw() {
        let b = Board::from_fen("7k/8/5KQ1/8/8/8/8/8 w - - 99 1").unwrap();
        assert!(
            !solve(&b, 1, 1000, &AtomicBool::new(false), None)
                .1
                .is_empty()
        );
    }
}
pub fn report(board: &Board, tokens: &[&str]) {
    let Some(moves @ 1..=20) = tokens.get(1).and_then(|v| v.parse::<u8>().ok()) else {
        println!("info string forcing unknown: expected 1 to 20 moves");
        return;
    };
    let depth = moves * 2 - 1;
    let limit = if tokens.contains(&"extended") {
        10_000_000
    } else {
        3_000_000
    };
    let limit = tokens
        .iter()
        .find_map(|v| v.strip_prefix("nodes=")?.parse::<usize>().ok())
        .unwrap_or(limit)
        .clamp(1, limit);
    let (nodes, leaves) = solve(board, depth, limit, &AtomicBool::new(false), None);
    if let Some(pv) = leaves.iter().max_by_key(|s| s.split_whitespace().count()) {
        if tokens.contains(&"tree") {
            for line in &leaves {
                println!("info string leaf {line}");
            }
        }
        println!(
            "info string forcing verified nodes {} leaves {} pv {}",
            nodes,
            leaves.len(),
            pv
        );
    } else {
        println!("info string forcing unknown nodes {nodes}");
    }
}

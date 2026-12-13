//! Optional one-sided non-loss proof. Failure means unknown, never a loss.
use crate::attacks::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, queen_attacks, rook_attacks,
};
use crate::board::Board;
use crate::movegen::{MoveList, generate_pseudo_legal};
use crate::types::{Color, Move, pop_lsb};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

fn pawn_hits(mut p: u64, side: Color) -> u64 {
    let mut result = 0;
    while p != 0 {
        result |= pawn_attacks(side, pop_lsb(&mut p));
    }
    result
}

// Defender leaves all its pawns fixed and can wait indefinitely on two safe squares.
// Enemy mobile pieces are allowed to pass through one another and any loose defenders.
fn shelter(b: &Board, us: Color) -> Option<usize> {
    if b.castle != 0 || b.ep_sq.is_some() {
        return None;
    }
    let them = us.flip();
    let pawns = b.pieces[us.index()][0];
    let wall = b.pieces[them.index()][0];
    let pushes = if them == Color::White {
        wall << 8
    } else {
        wall >> 8
    };
    let mut danger = pawn_hits(wall, them);
    if wall == 0 || pushes & !(wall | pawns) != 0 || danger & b.occ[us.index()] != 0 {
        return None;
    }
    let defended = pawn_hits(pawns, us);
    for pt in 1..6 {
        let mut todo = b.pieces[them.index()][pt];
        let mut seen = todo;
        while todo != 0 {
            let sq = pop_lsb(&mut todo);
            let hits = match pt {
                1 => knight_attacks(sq),
                2 => bishop_attacks(sq, wall | pawns),
                3 => rook_attacks(sq, wall | pawns),
                4 => queen_attacks(sq, wall | pawns),
                _ => king_attacks(sq),
            };
            let reachable = if pt == 5 { hits & !defended } else { hits };
            if reachable & pawns != 0 {
                return None;
            }
            danger |= hits;
            let fresh = reachable & !(seen | wall | pawns);
            seen |= fresh;
            todo |= fresh;
        }
        danger |= seen;
    }
    let k = b.king_sq(us);
    let safe = king_attacks(k) & !(danger | b.all_occ);
    if danger & (1 << k) != 0 || safe == 0 {
        None
    } else {
        Some(safe.trailing_zeros() as usize)
    }
}

type State = ([[u64; 6]; 2], Color, Option<u8>);
struct Proof {
    line: Vec<Move>,
    end: &'static str,
    branches: Vec<String>,
}
impl Proof {
    fn leaf(end: &'static str) -> Self {
        Self {
            line: vec![],
            end,
            branches: vec![],
        }
    }
    fn prepend(mut self, m: Move) -> Self {
        self.line.insert(0, m);
        self
    }
    fn describe(&self) -> Vec<String> {
        let prefix = self
            .line
            .iter()
            .map(|m| m.to_uci())
            .collect::<Vec<_>>()
            .join(" ");
        if self.branches.is_empty() {
            vec![format!("{prefix} {}", self.end)]
        } else {
            self.branches
                .iter()
                .map(|s| format!("{prefix} {s}"))
                .collect()
        }
    }
}

struct Budget<'a> {
    left: usize,
    stop: &'a AtomicBool,
    until: Instant,
}

fn prove(
    b: &mut Board,
    us: Color,
    depth: usize,
    path: &mut Vec<State>,
    fuel: &mut Budget,
) -> Option<Proof> {
    if fuel.left == 0 || fuel.stop.load(Ordering::Relaxed) || Instant::now() >= fuel.until {
        return None;
    }
    fuel.left -= 1;
    let state = (b.pieces, b.side, b.ep_sq);
    if path.contains(&state) {
        return Some(Proof::leaf("cycle"));
    }
    if b.side != us && shelter(b, us).is_some() {
        return Some(Proof::leaf("wall"));
    }
    if depth == 0 {
        return None;
    }
    let mut list = MoveList::new();
    generate_pseudo_legal(b, &mut list);
    let mut branches = Vec::new();
    for &m in list.as_slice() {
        if !b.make_move(m) {
            continue;
        }
        let defending = b.side != us;
        // Only expand forcing checks and immediate transitions to a sealed wall.
        let result = if defending && !b.in_check(b.side) && shelter(b, us).is_none() {
            None
        } else {
            path.push(state);
            let r = prove(b, us, depth - 1, path, fuel);
            path.pop();
            r
        };
        b.unmake_move(m);
        if defending {
            if let Some(p) = result {
                return Some(p.prepend(m));
            }
        } else {
            let p = result?;
            branches.extend(p.prepend(m).describe());
        }
        if fuel.left == 0 {
            return None;
        }
    }
    if b.side == us {
        None
    } else if branches.is_empty() {
        Some(Proof::leaf("terminal"))
    } else {
        Some(Proof {
            line: vec![],
            end: "",
            branches,
        })
    }
}

fn solve(b: &Board, stop: &AtomicBool, ms: u64) -> (Option<Proof>, usize) {
    let mut fuel = Budget {
        left: 100_000,
        stop,
        until: Instant::now() + Duration::from_millis(ms),
    };
    if b.castle != 0 || b.ep_sq.is_some() || b.pieces[b.side.flip().index()][0] == 0 {
        return (None, 0);
    }
    let mut pos = b.clone();
    let mut proof = None;
    for depth in (1..=13).step_by(2) {
        proof = prove(&mut pos, b.side, depth, &mut vec![], &mut fuel);
        if proof.is_some()
            || fuel.left == 0
            || stop.load(Ordering::Relaxed)
            || Instant::now() >= fuel.until
        {
            break;
        }
    }
    (proof, 100_000 - fuel.left)
}
pub fn report(b: &Board) {
    let t = std::time::Instant::now();
    let (proof, n) = solve(b, &AtomicBool::new(false), 100);
    if let Some(p) = proof {
        for line in p.describe() {
            println!("info string proof {line}");
        }
        println!(
            "info string hold {} nodes {n} micros {}",
            p.line[0].to_uci(),
            t.elapsed().as_micros()
        );
    } else {
        println!("info string hold unknown nodes {n}");
    }
}

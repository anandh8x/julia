//! Stack-allocated pseudo-legal move generator.

use crate::attacks::{bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks};
use crate::board::Board;
use crate::types::{pop_lsb, Color, Move, PieceType, CASTLE_BK, CASTLE_BQ, CASTLE_WK, CASTLE_WQ};

pub struct MoveList {
    pub moves: [Move; 256],
    pub len: usize,
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            moves: [Move::NULL; 256],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.len < 256);
        self.moves[self.len] = mv;
        self.len += 1;
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

#[inline(always)]
fn push_promotions(list: &mut MoveList, from: u8, to: u8, is_cap: bool) {
    if is_cap {
        list.push(Move::new(from, to, Move::FLAG_PROMO_CAP_Q));
        list.push(Move::new(from, to, Move::FLAG_PROMO_CAP_R));
        list.push(Move::new(from, to, Move::FLAG_PROMO_CAP_B));
        list.push(Move::new(from, to, Move::FLAG_PROMO_CAP_N));
    } else {
        list.push(Move::new(from, to, Move::FLAG_PROMO_Q));
        list.push(Move::new(from, to, Move::FLAG_PROMO_R));
        list.push(Move::new(from, to, Move::FLAG_PROMO_B));
        list.push(Move::new(from, to, Move::FLAG_PROMO_N));
    }
}

pub fn generate_pseudo_legal(board: &Board, list: &mut MoveList) {
    list.len = 0;
    let us = board.side;
    let them = us.flip();
    let u = us.index();
    let own_occ = board.occ[u];
    let opp_occ = board.occ[them.index()];
    let empty = !board.all_occ;

    // 1. Pawns
    let mut pawns = board.pieces[u][PieceType::Pawn.index()];
    let promo_rank_from = if us == Color::White { 6 } else { 1 };
    let start_rank = if us == Color::White { 1 } else { 6 };

    while pawns != 0 {
        let from = pop_lsb(&mut pawns);
        let r = from / 8;
        let to_push = if us == Color::White { from + 8 } else { from - 8 };

        // Single push
        if ((empty >> to_push) & 1) != 0 {
            if r == promo_rank_from {
                push_promotions(list, from as u8, to_push as u8, false);
            } else {
                list.push(Move::new(from as u8, to_push as u8, Move::FLAG_QUIET));
                if r == start_rank {
                    let to_dbl = if us == Color::White { from + 16 } else { from - 16 };
                    if ((empty >> to_dbl) & 1) != 0 {
                        list.push(Move::new(from as u8, to_dbl as u8, Move::FLAG_DOUBLE_PUSH));
                    }
                }
            }
        }

        // Captures
        let mut caps = pawn_attacks(us, from) & opp_occ;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            if r == promo_rank_from {
                push_promotions(list, from as u8, to as u8, true);
            } else {
                list.push(Move::new(from as u8, to as u8, Move::FLAG_CAPTURE));
            }
        }

        // En passant
        if let Some(ep) = board.ep_sq {
            if (pawn_attacks(us, from) & (1u64 << ep)) != 0 {
                list.push(Move::new(from as u8, ep, Move::FLAG_EP));
            }
        }
    }

    // 2. Knights
    let mut knights = board.pieces[u][PieceType::Knight.index()];
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut att = knight_attacks(from) & !own_occ;
        while att != 0 {
            let to = pop_lsb(&mut att);
            let flag = if ((opp_occ >> to) & 1) != 0 { Move::FLAG_CAPTURE } else { Move::FLAG_QUIET };
            list.push(Move::new(from as u8, to as u8, flag));
        }
    }

    // 3. Bishops
    let mut bishops = board.pieces[u][PieceType::Bishop.index()];
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut att = bishop_attacks(from, board.all_occ) & !own_occ;
        while att != 0 {
            let to = pop_lsb(&mut att);
            let flag = if ((opp_occ >> to) & 1) != 0 { Move::FLAG_CAPTURE } else { Move::FLAG_QUIET };
            list.push(Move::new(from as u8, to as u8, flag));
        }
    }

    // 4. Rooks
    let mut rooks = board.pieces[u][PieceType::Rook.index()];
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut att = rook_attacks(from, board.all_occ) & !own_occ;
        while att != 0 {
            let to = pop_lsb(&mut att);
            let flag = if ((opp_occ >> to) & 1) != 0 { Move::FLAG_CAPTURE } else { Move::FLAG_QUIET };
            list.push(Move::new(from as u8, to as u8, flag));
        }
    }

    // 5. Queens
    let mut queens = board.pieces[u][PieceType::Queen.index()];
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let mut att = (bishop_attacks(from, board.all_occ) | rook_attacks(from, board.all_occ)) & !own_occ;
        while att != 0 {
            let to = pop_lsb(&mut att);
            let flag = if ((opp_occ >> to) & 1) != 0 { Move::FLAG_CAPTURE } else { Move::FLAG_QUIET };
            list.push(Move::new(from as u8, to as u8, flag));
        }
    }

    // 6. King & Castling
    let ksq = board.king_sq(us);
    let mut katt = king_attacks(ksq) & !own_occ;
    while katt != 0 {
        let to = pop_lsb(&mut katt);
        let flag = if ((opp_occ >> to) & 1) != 0 { Move::FLAG_CAPTURE } else { Move::FLAG_QUIET };
        list.push(Move::new(ksq as u8, to as u8, flag));
    }

    // Castling (must not be in check, path empty, king transition squares unattacked)
    if us == Color::White {
        if (board.castle & CASTLE_WK) != 0
            && (board.all_occ & ((1u64 << 5) | (1u64 << 6))) == 0
            && !board.is_square_attacked(4, Color::Black)
            && !board.is_square_attacked(5, Color::Black)
        {
            list.push(Move::new(4, 6, Move::FLAG_KING_CASTLE));
        }
        if (board.castle & CASTLE_WQ) != 0
            && (board.all_occ & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
            && !board.is_square_attacked(4, Color::Black)
            && !board.is_square_attacked(3, Color::Black)
        {
            list.push(Move::new(4, 2, Move::FLAG_QUEEN_CASTLE));
        }
    } else {
        if (board.castle & CASTLE_BK) != 0
            && (board.all_occ & ((1u64 << 61) | (1u64 << 62))) == 0
            && !board.is_square_attacked(60, Color::White)
            && !board.is_square_attacked(61, Color::White)
        {
            list.push(Move::new(60, 62, Move::FLAG_KING_CASTLE));
        }
        if (board.castle & CASTLE_BQ) != 0
            && (board.all_occ & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
            && !board.is_square_attacked(60, Color::White)
            && !board.is_square_attacked(59, Color::White)
        {
            list.push(Move::new(60, 58, Move::FLAG_QUEEN_CASTLE));
        }
    }
}

/// Fast qsearch move generator: captures, en passant, and Queen promotions only.
pub fn generate_captures(board: &Board, list: &mut MoveList) {
    list.len = 0;
    let us = board.side;
    let them = us.flip();
    let u = us.index();
    let opp_occ = board.occ[them.index()];
    let empty = !board.all_occ;

    // 1. Pawns: captures, EP, and quiet queen promotions
    let mut pawns = board.pieces[u][PieceType::Pawn.index()];
    let promo_rank_from = if us == Color::White { 6 } else { 1 };
    while pawns != 0 {
        let from = pop_lsb(&mut pawns);
        let r = from / 8;
        if r == promo_rank_from {
            let to_push = if us == Color::White { from + 8 } else { from - 8 };
            if ((empty >> to_push) & 1) != 0 {
                list.push(Move::new(from as u8, to_push as u8, Move::FLAG_PROMO_Q));
            }
            let mut caps = pawn_attacks(us, from) & opp_occ;
            while caps != 0 {
                let to = pop_lsb(&mut caps);
                list.push(Move::new(from as u8, to as u8, Move::FLAG_PROMO_CAP_Q));
            }
        } else {
            let mut caps = pawn_attacks(us, from) & opp_occ;
            while caps != 0 {
                let to = pop_lsb(&mut caps);
                list.push(Move::new(from as u8, to as u8, Move::FLAG_CAPTURE));
            }
            if let Some(ep) = board.ep_sq {
                if (pawn_attacks(us, from) & (1u64 << ep)) != 0 {
                    list.push(Move::new(from as u8, ep, Move::FLAG_EP));
                }
            }
        }
    }

    // 2. Knights
    let mut knights = board.pieces[u][PieceType::Knight.index()];
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut att = knight_attacks(from) & opp_occ;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from as u8, to as u8, Move::FLAG_CAPTURE));
        }
    }

    // 3. Bishops
    let mut bishops = board.pieces[u][PieceType::Bishop.index()];
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut att = bishop_attacks(from, board.all_occ) & opp_occ;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from as u8, to as u8, Move::FLAG_CAPTURE));
        }
    }

    // 4. Rooks
    let mut rooks = board.pieces[u][PieceType::Rook.index()];
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut att = rook_attacks(from, board.all_occ) & opp_occ;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from as u8, to as u8, Move::FLAG_CAPTURE));
        }
    }

    // 5. Queens
    let mut queens = board.pieces[u][PieceType::Queen.index()];
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let mut att = (bishop_attacks(from, board.all_occ) | rook_attacks(from, board.all_occ)) & opp_occ;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from as u8, to as u8, Move::FLAG_CAPTURE));
        }
    }

    // 6. King captures
    let ksq = board.king_sq(us);
    let mut katt = king_attacks(ksq) & opp_occ;
    while katt != 0 {
        let to = pop_lsb(&mut katt);
        list.push(Move::new(ksq as u8, to as u8, Move::FLAG_CAPTURE));
    }
}

/// Fast quiet-only move generator (exact disjoint complement of `generate_captures`:
/// quiet pushes/moves, castling, and minor underpromotions).
pub fn generate_quiets(board: &Board, list: &mut MoveList) {
    list.len = 0;
    let us = board.side;
    let them = us.flip();
    let u = us.index();
    let opp_occ = board.occ[them.index()];
    let empty = !board.all_occ;

    // 1. Pawns: quiet pushes, double pushes, and underpromotions (N/B/R)
    let mut pawns = board.pieces[u][PieceType::Pawn.index()];
    let promo_rank_from = if us == Color::White { 6 } else { 1 };
    let start_rank = if us == Color::White { 1 } else { 6 };
    while pawns != 0 {
        let from = pop_lsb(&mut pawns);
        let r = from / 8;
        let to_push = if us == Color::White { from + 8 } else { from - 8 };
        if ((empty >> to_push) & 1) != 0 {
            if r == promo_rank_from {
                list.push(Move::new(from as u8, to_push as u8, Move::FLAG_PROMO_R));
                list.push(Move::new(from as u8, to_push as u8, Move::FLAG_PROMO_B));
                list.push(Move::new(from as u8, to_push as u8, Move::FLAG_PROMO_N));
            } else {
                list.push(Move::new(from as u8, to_push as u8, Move::FLAG_QUIET));
                if r == start_rank {
                    let to_dbl = if us == Color::White { from + 16 } else { from - 16 };
                    if ((empty >> to_dbl) & 1) != 0 {
                        list.push(Move::new(from as u8, to_dbl as u8, Move::FLAG_DOUBLE_PUSH));
                    }
                }
            }
        }
        if r == promo_rank_from {
            let mut caps = pawn_attacks(us, from) & opp_occ;
            while caps != 0 {
                let to = pop_lsb(&mut caps);
                list.push(Move::new(from as u8, to as u8, Move::FLAG_PROMO_CAP_R));
                list.push(Move::new(from as u8, to as u8, Move::FLAG_PROMO_CAP_B));
                list.push(Move::new(from as u8, to as u8, Move::FLAG_PROMO_CAP_N));
            }
        }
    }

    // 2. Knights
    let mut knights = board.pieces[u][PieceType::Knight.index()];
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut att = knight_attacks(from) & empty;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from as u8, to as u8, Move::FLAG_QUIET));
        }
    }

    // 3. Bishops
    let mut bishops = board.pieces[u][PieceType::Bishop.index()];
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut att = bishop_attacks(from, board.all_occ) & empty;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from as u8, to as u8, Move::FLAG_QUIET));
        }
    }

    // 4. Rooks
    let mut rooks = board.pieces[u][PieceType::Rook.index()];
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut att = rook_attacks(from, board.all_occ) & empty;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from as u8, to as u8, Move::FLAG_QUIET));
        }
    }

    // 5. Queens
    let mut queens = board.pieces[u][PieceType::Queen.index()];
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let mut att = (bishop_attacks(from, board.all_occ) | rook_attacks(from, board.all_occ)) & empty;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from as u8, to as u8, Move::FLAG_QUIET));
        }
    }

    // 6. King quiet moves & castling
    let ksq = board.king_sq(us);
    let mut katt = king_attacks(ksq) & empty;
    while katt != 0 {
        let to = pop_lsb(&mut katt);
        list.push(Move::new(ksq as u8, to as u8, Move::FLAG_QUIET));
    }

    if us == Color::White {
        if (board.castle & CASTLE_WK) != 0
            && (board.all_occ & ((1u64 << 5) | (1u64 << 6))) == 0
            && !board.is_square_attacked(4, Color::Black)
            && !board.is_square_attacked(5, Color::Black)
        {
            list.push(Move::new(4, 6, Move::FLAG_KING_CASTLE));
        }
        if (board.castle & CASTLE_WQ) != 0
            && (board.all_occ & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
            && !board.is_square_attacked(4, Color::Black)
            && !board.is_square_attacked(3, Color::Black)
        {
            list.push(Move::new(4, 2, Move::FLAG_QUEEN_CASTLE));
        }
    } else {
        if (board.castle & CASTLE_BK) != 0
            && (board.all_occ & ((1u64 << 61) | (1u64 << 62))) == 0
            && !board.is_square_attacked(60, Color::White)
            && !board.is_square_attacked(61, Color::White)
        {
            list.push(Move::new(60, 62, Move::FLAG_KING_CASTLE));
        }
        if (board.castle & CASTLE_BQ) != 0
            && (board.all_occ & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
            && !board.is_square_attacked(60, Color::White)
            && !board.is_square_attacked(59, Color::White)
        {
            list.push(Move::new(60, 58, Move::FLAG_QUEEN_CASTLE));
        }
    }
}

/// Fast bitboard validation of a TT move before full move generation.
/// Falls back (`false`) on EP and castling so full movegen handles special legality cleanly.
pub fn is_pseudo_legal(board: &Board, mv: Move) -> bool {
    if mv == Move::NULL {
        return false;
    }
    let flag = mv.flag();
    if matches!(flag, Move::FLAG_EP | Move::FLAG_KING_CASTLE | Move::FLAG_QUEEN_CASTLE) {
        return false;
    }
    let from = mv.from();
    let to = mv.to();
    if from == to {
        return false;
    }
    let us = board.side;
    let Some((mc, pt)) = board.mailbox[from] else {
        return false;
    };
    if mc != us {
        return false;
    }
    let to_bit = 1u64 << to;
    if (board.occ[us.index()] & to_bit) != 0 {
        return false;
    }
    let opp_occ = board.occ[us.flip().index()];
    if mv.is_capture() {
        if (opp_occ & to_bit) == 0 || (board.pieces[us.flip().index()][PieceType::King.index()] & to_bit) != 0 {
            return false;
        }
    } else if (board.all_occ & to_bit) != 0 {
        return false;
    }

    match pt {
        PieceType::Pawn => {
            let r = from / 8;
            let promo_r = if us == Color::White { 6 } else { 1 };
            if (r == promo_r) != mv.is_promotion() {
                return false;
            }
            if mv.is_capture() {
                (pawn_attacks(us, from) & to_bit) != 0
            } else if flag == Move::FLAG_DOUBLE_PUSH {
                let start_r = if us == Color::White { 1 } else { 6 };
                if r != start_r || mv.is_promotion() {
                    return false;
                }
                let mid = if us == Color::White { from + 8 } else { from - 8 };
                let expected_to = if us == Color::White { from + 16 } else { from - 16 };
                to == expected_to && ((board.all_occ >> mid) & 1) == 0
            } else {
                let expected_to = if us == Color::White { from + 8 } else { from - 8 };
                to == expected_to
            }
        }
        PieceType::Knight => !mv.is_promotion() && flag != Move::FLAG_DOUBLE_PUSH && (knight_attacks(from) & to_bit) != 0,
        PieceType::Bishop => !mv.is_promotion() && flag != Move::FLAG_DOUBLE_PUSH && (bishop_attacks(from, board.all_occ) & to_bit) != 0,
        PieceType::Rook => !mv.is_promotion() && flag != Move::FLAG_DOUBLE_PUSH && (rook_attacks(from, board.all_occ) & to_bit) != 0,
        PieceType::Queen => !mv.is_promotion() && flag != Move::FLAG_DOUBLE_PUSH && ((bishop_attacks(from, board.all_occ) | rook_attacks(from, board.all_occ)) & to_bit) != 0,
        PieceType::King => !mv.is_promotion() && flag != Move::FLAG_DOUBLE_PUSH && (king_attacks(from) & to_bit) != 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_captures_plus_quiets_exact_partition() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ];
        for fen in fens {
            let b = Board::from_fen(fen).unwrap();
            let mut full = MoveList::new();
            let mut caps = MoveList::new();
            let mut quiets = MoveList::new();
            generate_pseudo_legal(&b, &mut full);
            generate_captures(&b, &mut caps);
            generate_quiets(&b, &mut quiets);
            let mut a: Vec<u16> = full.as_slice().iter().map(|m| m.0).collect();
            let mut c: Vec<u16> = caps.as_slice().iter().chain(quiets.as_slice().iter()).map(|m| m.0).collect();
            a.sort_unstable();
            c.sort_unstable();
            assert_eq!(a, c, "Partition mismatch on {fen}");
        }
    }
}

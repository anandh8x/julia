//! Julia UCI entrypoint: sub-1 KiB Zero-PST Fractal Neural Evaluator + PVS Lazy SMP Search.

mod attacks;
mod board;
mod eval;
mod forcing;
mod fortress;
mod movegen;
mod perft;
mod search;
mod see;
mod tt;
mod types;
mod zobrist;

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use board::{Board, STARTPOS_FEN};
use movegen::{generate_pseudo_legal, MoveList};
use perft::divide;
use search::{search_smp, SearchLimits, SearchParams, SearchPool};
use tt::TranspositionTable;
use types::Color;

fn parse_and_make_uci_move(board: &mut Board, uci: &str) -> bool {
    let mut list = MoveList::new();
    generate_pseudo_legal(board, &mut list);
    for i in 0..list.len {
        let mv = list.moves[i];
        if mv.to_uci() == uci && board.make_move(mv) {
            return true;
        }
    }
    false
}

fn handle_position(board: &mut Board, rep_hashes: &mut Vec<u64>, tokens: &[&str]) {
    if tokens.is_empty() {
        return;
    }
    let mut idx = 0;
    if tokens[0] == "startpos" {
        *board = Board::startpos();
        idx = 1;
    } else if tokens[0] == "fen" {
        idx = 1;
        let mut fen_parts = Vec::new();
        while idx < tokens.len() && tokens[idx] != "moves" {
            fen_parts.push(tokens[idx]);
            idx += 1;
        }
        if let Ok(b) = Board::from_fen(&fen_parts.join(" ")) {
            *board = b;
        }
    }

    rep_hashes.clear();
    rep_hashes.push(board.hash);

    if idx < tokens.len() && tokens[idx] == "moves" {
        for m in &tokens[(idx + 1)..] {
            if !parse_and_make_uci_move(board, m) {
                eprintln!("info string illegal move ignored: {m}");
                break;
            }
            rep_hashes.push(board.hash);
        }
    }
}

fn parse_go_limits(board: &Board, tokens: &[&str], params: SearchParams) -> SearchLimits {
    let mut limits = SearchLimits {
        params,
        ..SearchLimits::default()
    };
    let mut wtime = None::<u64>;
    let mut btime = None::<u64>;
    let mut winc = 0u64;
    let mut binc = 0u64;
    let mut movestogo = None::<u64>;
    let mut movetime = None::<u64>;
    let mut infinite = false;

    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "depth" if i + 1 < tokens.len() => {
                limits.max_depth = tokens[i + 1].parse().unwrap_or(64);
                i += 2;
            }
            "nodes" if i + 1 < tokens.len() => {
                limits.max_nodes = tokens[i + 1].parse().unwrap_or(u64::MAX);
                i += 2;
            }
            "movetime" if i + 1 < tokens.len() => {
                movetime = tokens[i + 1].parse().ok();
                i += 2;
            }
            "wtime" if i + 1 < tokens.len() => {
                wtime = tokens[i + 1].parse().ok();
                i += 2;
            }
            "btime" if i + 1 < tokens.len() => {
                btime = tokens[i + 1].parse().ok();
                i += 2;
            }
            "winc" if i + 1 < tokens.len() => {
                winc = tokens[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "binc" if i + 1 < tokens.len() => {
                binc = tokens[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "movestogo" if i + 1 < tokens.len() => {
                movestogo = Some(tokens[i + 1].parse().unwrap_or(30).max(1));
                i += 2;
            }
            "infinite" => {
                infinite = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    if let Some(mt) = movetime {
        limits.soft_ms = mt;
        limits.hard_ms = mt;
    } else if !infinite {
        let (time_left, inc) = if board.side == Color::White {
            (wtime, winc)
        } else {
            (btime, binc)
        };
        if let Some(t) = time_left {
            let overhead = 15u64.min(t / 3);
            let safe_t = t.saturating_sub(overhead).max(1);
            let np_cnt = (board.pieces[0][1] | board.pieces[0][2] | board.pieces[0][3] | board.pieces[0][4]
                | board.pieces[1][1] | board.pieces[1][2] | board.pieces[1][3] | board.pieces[1][4])
                .count_ones() as u64;
            let mtg = movestogo.unwrap_or_else(|| {
                if np_cnt <= 4 {
                    20
                } else if np_cnt <= 10 {
                    24
                } else {
                    28
                }
            });
            let alloc = (safe_t / mtg) + (inc * 4 / 5);
            limits.soft_ms = alloc.min(safe_t * 35 / 100).max(1);
            limits.hard_ms = (alloc * 5 / 2).min(safe_t * 60 / 100).max(limits.soft_ms).min(safe_t);
        }
    }

    limits
}

fn abort_active_search(handle: &mut Option<JoinHandle<()>>, stop: &Arc<AtomicBool>) {
    if let Some(h) = handle.take() {
        stop.store(true, Ordering::Relaxed);
        let _ = h.join();
    }
}

fn join_active_search(handle: &mut Option<JoinHandle<()>>) {
    if let Some(h) = handle.take() {
        let _ = h.join();
    }
}

fn dump_features_cli(in_path: &str, out_path: &str) {
    use std::io::Read;
    let _ = attacks::tables();
    let mut f = std::fs::File::open(in_path).expect("open input");
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).expect("read input");
    let rec_size = 65usize;
    let n = buf.len() / rec_size;
    let mut out = vec![0u8; n * eval::D_IN * 4];
    for idx in 0..n {
        let base = idx * rec_size;
        let mut b = Board::empty();
        for j in 0..32 {
            let v = u16::from_le_bytes([buf[base + j * 2], buf[base + j * 2 + 1]]) as usize;
            if v < 768 {
                let pc = v / 64;
                let c = pc / 6;
                let pt = pc % 6;
                let sq = v % 64;
                let bit = 1u64 << sq;
                b.pieces[c][pt] |= bit;
                b.occ[c] |= bit;
                b.all_occ |= bit;
            }
        }
        if b.pieces[0][5] == 0 { b.pieces[0][5] = 1; }
        if b.pieces[1][5] == 0 { b.pieces[1][5] = 1; }
        b.side = if buf[base + 64] == 1 { Color::White } else { Color::Black };
        let (x, _) = eval::extract_72_features(&b);
        let ob = idx * eval::D_IN * 4;
        for (fi, &val) in x.iter().enumerate() {
            out[ob + fi * 4..ob + fi * 4 + 4].copy_from_slice(&val.to_le_bytes());
        }
    }
    std::fs::write(out_path, &out).expect("write features");
    println!("Extracted {n} x 72 features to {out_path}");
}

fn filter_quiet_cli(in_path: &str, out_path: &str) {
    use std::io::Read;
    let _ = attacks::tables();
    let mut f = std::fs::File::open(in_path).expect("open input");
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).expect("read input");
    let rec_size = 65usize;
    let n = buf.len() / rec_size;
    let mut out = vec![0u8; n];
    let mut list = MoveList::new();
    let mut n_valid = 0usize;
    let mut n_q100 = 0usize;
    let mut n_q50 = 0usize;
    for idx in 0..n {
        let base = idx * rec_size;
        let mut b = Board::empty();
        let mut ok = true;
        for j in 0..32 {
            let v = u16::from_le_bytes([buf[base + j * 2], buf[base + j * 2 + 1]]) as usize;
            if v < 768 {
                let pc = v / 64;
                let c = pc / 6;
                let pt = pc % 6;
                let sq = v % 64;
                let bit = 1u64 << sq;
                if (b.all_occ & bit) != 0 {
                    ok = false;
                    break;
                }
                b.pieces[c][pt] |= bit;
                b.occ[c] |= bit;
                b.all_occ |= bit;
                b.mailbox[sq] = Some((
                    if c == 0 { Color::White } else { Color::Black },
                    types::PieceType::ALL[pt],
                ));
            }
        }
        if !ok || b.pieces[0][5].count_ones() != 1 || b.pieces[1][5].count_ones() != 1 {
            continue;
        }
        if ((b.pieces[0][0] | b.pieces[1][0]) & 0xFF00_0000_0000_00FFu64) != 0 {
            continue;
        }
        b.side = if buf[base + 64] == 1 { Color::White } else { Color::Black };
        if b.in_check(Color::White) || b.in_check(Color::Black) {
            continue;
        }
        n_valid += 1;
        generate_pseudo_legal(&b, &mut list);
        let mut has_legal = false;
        let mut has_see50 = false;
        let mut has_see100 = false;
        for i in 0..list.len {
            let mv = list.moves[i];
            if mv.is_capture() || mv.is_promotion() {
                if !has_see50 && see::see_ge(&b, mv, 50) {
                    if b.make_move(mv) {
                        b.unmake_move(mv);
                        has_legal = true;
                        has_see50 = true;
                        if see::see_ge(&b, mv, 100) {
                            has_see100 = true;
                        }
                    }
                } else if !has_see100 && see::see_ge(&b, mv, 100) {
                    if b.make_move(mv) {
                        b.unmake_move(mv);
                        has_legal = true;
                        has_see100 = true;
                    }
                } else if !has_legal && b.make_move(mv) {
                    b.unmake_move(mv);
                    has_legal = true;
                }
            } else if !has_legal && b.make_move(mv) {
                b.unmake_move(mv);
                has_legal = true;
            }
        }
        if !has_legal {
            continue;
        }
        if !has_see50 {
            out[idx] = 2;
            n_q50 += 1;
            n_q100 += 1;
        } else if !has_see100 {
            out[idx] = 1;
            n_q100 += 1;
        }
    }
    std::fs::write(out_path, &out).expect("write mask");
    println!("Filtered {n}: valid_noncheck={n_valid}, quiet_see100={n_q100}, quiet_see50={n_q50}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 4 && args[1] == "dumpfeats" {
        dump_features_cli(&args[2], &args[3]);
        return;
    }
    if args.len() == 4 && args[1] == "filterquiet" {
        filter_quiet_cli(&args[2], &args[3]);
        return;
    }

    let t0 = Instant::now();
    let _ = attacks::tables();
    let magic_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let ev = eval::evaluator();
    let synth_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let mut tt = Arc::new(TranspositionTable::new(64));
    let mut threads: usize = 1;
    let pool = Arc::new(Mutex::new(SearchPool::new(threads)));
    let mut tt_age: u8 = 0;
    let mut params = SearchParams::default();
    let mut study_mode = false;
    let mut position_key = String::from("startpos");
    let strategy = Arc::new(Mutex::new(forcing::Strategy::default()));
    let mut board = Board::startpos();
    let mut rep_hashes = vec![board.hash];
    let stop = Arc::new(AtomicBool::new(false));
    let mut active_search: Option<JoinHandle<()>> = None;

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();

        match tokens[0] {
            "uci" => {
                println!("id name Julia {} Symbolic{}", env!("CARGO_PKG_VERSION"), if cfg!(feature = "q4") { " Q4" } else { "" });
                println!("id author Julia");
                println!("option name Hash type spin default 64 min 1 max 4096");
                println!("option name Threads type spin default 1 min 1 max 64");
                println!("option name StudyMode type check default false");
                println!("option name RFP type spin default {} min 40 max 140", params.rfp_mult);
                println!("option name RFPImp type spin default {} min 0 max 60", params.rfp_imp);
                println!("option name Razor type spin default {} min 120 max 400", params.razor_mult);
                println!("option name ProbCut type spin default {} min 100 max 350", params.prob_margin);
                println!("option name Futility type spin default {} min 60 max 200", params.fut_mult);
                println!("option name SEEQ type spin default {} min 15 max 90", params.see_quiet);
                println!("option name SEEC type spin default {} min 40 max 160", params.see_cap);
                println!("option name HistPrune type spin default {} min 1500 max 8192", params.hist_prune);
                println!("option name LMRDiv type spin default {} min 140 max 320", params.lmr_div_x100);
                println!("option name CorrDiv type spin default {} min 128 max 512", params.corr_div);
                println!(
                    "info string init magic={magic_ms:.2}ms synth={synth_ms:.2}ms model={0}B (julia_{0}b.jnet)",
                    eval::MODEL_BYTES_LEN
                );
                println!("uciok");
            }
            "isready" => println!("readyok"),
            "setoption" => {
                if tokens.len() >= 5 && tokens[1] == "name" && tokens[3] == "value" {
                    let name = tokens[2].to_ascii_lowercase();
                    if name == "studymode" {
                        abort_active_search(&mut active_search, &stop);
                        study_mode = tokens[4].eq_ignore_ascii_case("true");
                        *strategy.lock().unwrap() = forcing::Strategy::default();
                    } else if name == "hash" {
                        abort_active_search(&mut active_search, &stop);
                        if let Ok(mb) = tokens[4].parse::<usize>() {
                            tt = Arc::new(TranspositionTable::new(mb));
                        }
                    } else if name == "threads" {
                        abort_active_search(&mut active_search, &stop);
                        if let Ok(t) = tokens[4].parse::<usize>() {
                            threads = t.clamp(1, 64);
                            pool.lock().unwrap().resize(threads);
                        }
                    } else if let Ok(v) = tokens[4].parse::<i32>() {
                        match name.as_str() {
                            "rfp" => params.rfp_mult = v.clamp(40, 140),
                            "rfpimp" => params.rfp_imp = v.clamp(0, 60),
                            "razor" => params.razor_mult = v.clamp(120, 400),
                            "probcut" => params.prob_margin = v.clamp(100, 350),
                            "futility" => params.fut_mult = v.clamp(60, 200),
                            "seeq" => params.see_quiet = v.clamp(15, 90),
                            "seec" => params.see_cap = v.clamp(40, 160),
                            "histprune" => params.hist_prune = v.clamp(1500, 8192),
                            "lmrdiv" => params.lmr_div_x100 = v.clamp(140, 320),
                            "corrdiv" => params.corr_div = v.clamp(128, 512),
                            _ => {}
                        }
                    }
                }
            }
            "ucinewgame" => {
                abort_active_search(&mut active_search, &stop);
                *strategy.lock().unwrap() = forcing::Strategy::default();
                position_key = String::from("startpos");
                board = Board::startpos();
                rep_hashes.clear();
                rep_hashes.push(board.hash);
                tt.clear();
                pool.lock().unwrap().clear();
            }
            "position" => {
                abort_active_search(&mut active_search, &stop);
                handle_position(&mut board, &mut rep_hashes, &tokens[1..]);
                position_key = tokens[1..].iter().copied().filter(|t| *t != "moves").collect::<Vec<_>>().join(" ");
            }
            "forcing" | "hold" => {
                abort_active_search(&mut active_search, &stop);
                if tokens[0] == "hold" {
                    fortress::report(&board);
                } else {
                    forcing::report(&board, &tokens);
                }
            }
            "d" => board.print_ascii(),
            "eval" => {
                let s = ev.evaluate(&board);
                println!("info string static eval (STM): {s} cp");
            }
            "evalbench" => {
                let mut acc = 0i64;
                let t = Instant::now();
                let iters = 1_000_000u64;
                for _ in 0..iters {
                    acc += ev.evaluate(&board) as i64;
                }
                let ns = t.elapsed().as_secs_f64() * 1e9 / (iters as f64);
                let mut f_acc = 0i64;
                let tf = Instant::now();
                for _ in 0..iters {
                    f_acc += ev.base_mat_fast(&board) as i64;
                }
                let f_ns = tf.elapsed().as_secs_f64() * 1e9 / (iters as f64);
                println!("evalbench: {iters} evals -> {ns:.1} ns/eval (sum={acc}), base_mat_fast -> {f_ns:.1} ns/eval (sum={f_acc})");
            }
            "go" => {
                abort_active_search(&mut active_search, &stop);
                if tokens.len() >= 3 && tokens[1] == "perft" {
                    let d: u32 = tokens[2].parse().unwrap_or(1);
                    let start = Instant::now();
                    let nodes = divide(&mut board, d);
                    let secs = start.elapsed().as_secs_f64().max(1e-9);
                    println!("info string {:.2} M nodes/sec ({:.3} s)", (nodes as f64 / 1e6) / secs, secs);
                } else {
                    stop.store(false, Ordering::Relaxed);
                    tt_age = tt_age.wrapping_add(1);
                    let age = tt_age;
                    let mut limits = parse_go_limits(&board, &tokens[1..], params);
                    // Only explicit study requests. Never spend game-clock or fixed-node budgets.
                    let study = match tokens.as_slice() {
                        ["go", "movetime", ms] if study_mode && ms.parse::<u64>().is_ok() => Some(15),
                        ["go", "mate", n] if study_mode => {
                            limits.soft_ms = 1_000;
                            limits.hard_ms = 10_000;
                            n.parse::<u8>().ok().filter(|n| (1..=20).contains(n))
                        }
                        _ => None,
                    };
                    let cache = Arc::clone(&strategy);
                    let request = study.map(|moves| (moves, position_key.clone()));
                    let tt_c = Arc::clone(&tt);
                    let pool_c = Arc::clone(&pool);
                    let stop_c = Arc::clone(&stop);
                    let b_c = board.clone();
                    let rep_c = rep_hashes.clone();
                    let n_threads = threads;
                    active_search = Some(std::thread::spawn(move || {
                        if let Some((moves, key)) = request {
                            let begin = Instant::now();
                            let (nodes, pv) = cache.lock().unwrap()
                                .probe(&b_c, &key, moves, limits.hard_ms, &stop_c);
                            let elapsed = begin.elapsed().as_micros().div_ceil(1000) as u64;
                            if let Some(line) = pv {
                                let plies = line.split_whitespace().count();
                                println!("info depth {plies} score mate {} lowerbound nodes {nodes} time {elapsed} pv {line}", plies.div_ceil(2));
                                println!("bestmove {}", line.split_whitespace().next().unwrap());
                                let _ = io::stdout().flush();
                                return;
                            }
                            println!("info string forcing unknown after {nodes} proof nodes; falling back to search");
                            limits.hard_ms = limits.hard_ms.saturating_sub(elapsed).max(1);
                            limits.soft_ms = limits.soft_ms.saturating_sub(elapsed).max(1);
                        }
                        let mut p_guard = pool_c.lock().unwrap();
                        let report_nodes = limits.max_nodes != u64::MAX;
                        let (best, _, nodes) = search_smp(&tt_c, &mut p_guard, &b_c, stop_c, age, limits, &rep_c, n_threads, true);
                        if report_nodes {
                            println!("info nodes {nodes}");
                        }
                        println!("bestmove {}", best.to_uci());
                        let _ = io::stdout().flush();
                    }));
                }
            }
            "bench" => {
                abort_active_search(&mut active_search, &stop);
                let start = Instant::now();
                let mut total_nodes = 0u64;
                let fens = [
                    STARTPOS_FEN,
                    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
                ];
                tt.clear();
                let mut p_guard = pool.lock().unwrap();
                p_guard.clear();
                for fen in fens {
                    let b = Board::from_fen(fen).unwrap();
                    let mut lim = SearchLimits {
                        params,
                        ..SearchLimits::default()
                    };
                    lim.max_depth = 11;
                    tt_age = tt_age.wrapping_add(1);
                    stop.store(false, Ordering::Relaxed);
                    let (_, _, nodes) = search_smp(&tt, &mut p_guard, &b, Arc::clone(&stop), tt_age, lim, &[b.hash], threads, false);
                    total_nodes += nodes;
                }
                let secs = start.elapsed().as_secs_f64().max(1e-9);
                println!(
                    "bench depth 11 ({threads}T, 3 pos): {total_nodes} nodes in {secs:.3}s ({:.2} MN/s)",
                    (total_nodes as f64 / 1e6) / secs
                );
            }
            "stop" => stop.store(true, Ordering::Relaxed),
            "quit" => {
                abort_active_search(&mut active_search, &stop);
                break;
            }
            _ => {}
        }
        let _ = stdout.flush();
    }
    join_active_search(&mut active_search);
}

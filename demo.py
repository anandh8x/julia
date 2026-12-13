#!/usr/bin/env python3
"""
Interactive browser demo for Julia.

Usage:
    uv run demo.py
    uv run demo.py --port 8080 --threads 4
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import chess.engine
import chess.svg

ROOT = Path(__file__).resolve().parent
ENGINE_DIR = ROOT / "engine"


def find_or_build_engine() -> Path:
    exe = "julia.exe" if os.name == "nt" else "julia"
    built = ENGINE_DIR / "target" / "release" / exe
    if built.is_file() and os.access(built, os.X_OK):
        return built

    if shutil.which("cargo") is None:
        raise RuntimeError(
            "Compiled Julia binary not found and `cargo` is not on PATH. "
            "Install Rust (https://rustup.rs) and run `cargo build --release` inside `engine/`."
        )
    print("Building Julia in release mode (one-time compile)...", flush=True)
    subprocess.run(["cargo", "build", "--release"], cwd=str(ENGINE_DIR), check=True)
    if not built.is_file():
        raise RuntimeError(f"Expected compiled engine at {built}")
    return built


def extract_piece_svgs() -> dict[str, str]:
    """Extract crisp inline Staunton SVG markup from python-chess (100% offline)."""
    return {
        sym: chess.svg.piece(chess.Piece.from_symbol(sym))
        for sym in ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]
    }


def board_material_info(board: chess.Board) -> dict:
    pvals = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    init_c = {chess.PAWN: 8, chess.KNIGHT: 2, chess.BISHOP: 2, chess.ROOK: 2, chess.QUEEN: 1}
    w_mat = sum(len(board.pieces(pt, chess.WHITE)) * v for pt, v in pvals.items())
    b_mat = sum(len(board.pieces(pt, chess.BLACK)) * v for pt, v in pvals.items())
    cap_by_w, cap_by_b = [], []
    for pt in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN]:
        cap_by_w.extend([chess.Piece(pt, chess.BLACK).symbol()] * max(0, init_c[pt] - len(board.pieces(pt, chess.BLACK))))
        cap_by_b.extend([chess.Piece(pt, chess.WHITE).symbol()] * max(0, init_c[pt] - len(board.pieces(pt, chess.WHITE))))
    return {"cap_by_w": cap_by_w, "cap_by_b": cap_by_b, "mat_diff": w_mat - b_mat}


class JuliaSession:
    def __init__(self, engine_path: Path, default_threads: int = 1):
        self.engine_path = engine_path
        self.lock = threading.Lock()
        self.engine = chess.engine.SimpleEngine.popen_uci(str(engine_path))
        self.threads = max(1, min(default_threads, os.cpu_count() or 1))
        self.engine.configure({"Hash": 64, "Threads": self.threads})

    def set_threads(self, n: int) -> None:
        n = max(1, min(n, os.cpu_count() or 1))
        if n != self.threads:
            self.engine.configure({"Threads": n})
            self.threads = n

    def best_move(self, moves_uci: list[str], movetime_ms: int, threads: int) -> dict:
        with self.lock:
            self.set_threads(threads)
            board = chess.Board()
            for u in moves_uci:
                board.push_uci(u)
            if board.is_game_over():
                return {"game_over": True, "outcome": board.result(), "move": None}

            lim = chess.engine.Limit(time=max(0.02, min(movetime_ms / 1000.0, 10.0)))
            info_dict: dict = {}
            with self.engine.analysis(board, lim) as analysis:
                for info in analysis:
                    if "pv" in info and info["pv"]:
                        info_dict = info
                result = analysis.wait()

            mv = result.move or (info_dict["pv"][0] if info_dict.get("pv") else next(iter(board.legal_moves)))
            san = board.san(mv)
            pv_san: list[str] = []
            pv_b = board.copy(stack=False)
            for pm in (info_dict.get("pv") or [mv])[:8]:
                if pm in pv_b.legal_moves:
                    pv_san.append(pv_b.san(pm))
                    pv_b.push(pm)
                else:
                    break

            score_obj = info_dict.get("score")
            cp_white = 0
            mate_white = None
            score_label = "0.0"
            if score_obj is not None:
                sc_w = score_obj.white()
                if sc_w.is_mate():
                    m = sc_w.mate() or 1
                    mate_white = m
                    cp_white = 10000 if m > 0 else -10000
                    score_label = f"M{abs(m)}"
                else:
                    cp_white = int(sc_w.score() or 0)
                    score_label = f"{abs(cp_white) / 100.0:.1f}"

            board.push(mv)
            return {
                "move": mv.uci(),
                "san": san,
                "fen": board.fen(),
                "depth": int(info_dict.get("depth", 0)),
                "seldepth": int(info_dict.get("seldepth", 0)),
                "nodes": int(info_dict.get("nodes", 0)),
                "nps": int(info_dict.get("nps", 0)),
                "cp_white": cp_white,
                "mate_white": mate_white,
                "score_label": score_label,
                "pv": " ".join(pv_san),
                "game_over": board.is_game_over(),
                "outcome": board.result() if board.is_game_over() else None,
                "in_check": board.is_check(),
            }

    def close(self) -> None:
        with self.lock:
            try:
                self.engine.quit()
            except Exception:
                pass


def build_html(piece_svgs: dict[str, str], model_bytes: int, max_threads: int, default_threads: int) -> str:
    pieces_json = json.dumps(piece_svgs)
    thread_opts = [t for t in [1, 2, 4, 6] if t <= max_threads]
    if default_threads not in thread_opts:
        thread_opts.append(default_threads)
        thread_opts.sort()
    thread_html = "".join(
        f'<option value="{t}"{" selected" if t == default_threads else ""}>{t}T</option>'
        for t in thread_opts
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Julia: {model_bytes}-Byte Neural Model</title>
<style>
  :root {{
    --bg: #302e2b;
    --panel: #262421;
    --panel-2: #211f1c;
    --line: #3d3a36;
    --ink: #f0f0f0;
    --muted: #9b9895;
    --sq-light: #eeeed2;
    --sq-dark: #769656;
    --sq-last-l: #f6f669;
    --sq-last-d: #baca2b;
    --sq-sel: #f6f669;
    --sq-chk: #d9483b;
    --green-btn: #81b64c;
    --green-btn-h: #95cc5c;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.4;
    -webkit-font-smoothing: antialiased;
  }}
  .page {{
    max-width: 980px;
    margin: 0 auto;
    padding: 20px 18px 28px;
    display: grid;
    grid-template-columns: minmax(300px, 600px) minmax(260px, 320px);
    gap: 20px;
    align-items: start;
  }}
  @media (max-width: 860px) {{
    .page {{ grid-template-columns: 1fr; max-width: 600px; }}
  }}
  .stage {{
    display: grid;
    grid-template-columns: 24px 1fr;
    grid-template-rows: auto 1fr auto;
    gap: 8px 10px;
  }}
  .player-bar {{
    grid-column: 2;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    min-height: 40px;
  }}
  .player-left {{
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }}
  .avatar {{
    width: 36px;
    height: 36px;
    border-radius: 3px;
    background: #46433f;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    padding: 4px;
  }}
  .avatar svg {{ width: 100%; height: 100%; }}
  .p-info {{
    display: flex;
    flex-direction: column;
    min-width: 0;
  }}
  .p-name {{
    font-size: 13.5px;
    font-weight: 700;
    color: var(--ink);
    display: flex;
    align-items: baseline;
    gap: 6px;
  }}
  .p-tag {{
    font-size: 12px;
    font-weight: 400;
    color: var(--muted);
  }}
  .caps {{
    display: flex;
    align-items: center;
    gap: 1px;
    height: 16px;
    margin-top: 1px;
  }}
  .caps .cp {{
    width: 14px;
    height: 14px;
    display: inline-flex;
  }}
  .caps .cp svg {{ width: 100%; height: 100%; }}
  .caps .diff {{
    font-size: 11px;
    font-weight: 700;
    color: var(--muted);
    margin-left: 4px;
  }}
  .clock-pill {{
    min-width: 84px;
    height: 34px;
    padding: 0 12px;
    border-radius: 4px;
    background: var(--panel);
    color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 14px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    font-variant-numeric: tabular-nums;
  }}
  .clock-pill.active {{
    background: #ffffff;
    color: #1f1e1c;
  }}
  .eval-col {{
    grid-column: 1;
    grid-row: 2;
    position: relative;
    background: #403d39;
    border-radius: 3px;
    overflow: hidden;
  }}
  .eval-white {{
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 50%;
    background: #ffffff;
    transition: height 240ms ease;
  }}
  .eval-col.flipped .eval-white {{
    bottom: auto;
    top: 0;
  }}
  .eval-num {{
    position: absolute;
    left: 0;
    right: 0;
    text-align: center;
    font-size: 9px;
    font-weight: 700;
    z-index: 2;
    font-variant-numeric: tabular-nums;
    pointer-events: none;
  }}
  .eval-num.bottom {{ bottom: 5px; }}
  .eval-num.top {{ top: 5px; }}

  .board-wrap {{
    grid-column: 2;
    grid-row: 2;
    position: relative;
    width: 100%;
    aspect-ratio: 1 / 1;
    border-radius: 3px;
    overflow: hidden;
    user-select: none;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.35);
  }}
  .board {{
    display: grid;
    grid-template-columns: repeat(8, 1fr);
    grid-template-rows: repeat(8, 1fr);
    width: 100%;
    height: 100%;
  }}
  .sq {{
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
  }}
  .sq.light {{ background: var(--sq-light); }}
  .sq.dark  {{ background: var(--sq-dark); }}
  .sq.last.light {{ background: var(--sq-last-l); }}
  .sq.last.dark  {{ background: var(--sq-last-d); }}
  .sq.sel {{ background: var(--sq-sel) !important; }}
  .sq.check {{ background: var(--sq-chk) !important; }}
  .sq .piece {{
    width: 90%;
    height: 90%;
    display: flex;
    align-items: center;
    justify-content: center;
    pointer-events: none;
  }}
  .sq .piece svg {{ width: 100%; height: 100%; display: block; }}
  .sq.hint::after {{
    content: "";
    position: absolute;
    width: 28%;
    height: 28%;
    border-radius: 50%;
    background: rgba(0, 0, 0, 0.16);
  }}
  .sq.hint.cap::after {{
    width: 88%;
    height: 88%;
    background: transparent;
    border: 5px solid rgba(0, 0, 0, 0.16);
  }}
  .coord {{
    position: absolute;
    font-size: 11px;
    font-weight: 700;
    pointer-events: none;
    line-height: 1;
  }}
  .coord.rank {{ top: 4px; left: 4px; }}
  .coord.file {{ bottom: 3px; right: 4px; }}
  .sq.light .coord {{ color: var(--sq-dark); }}
  .sq.dark  .coord {{ color: var(--sq-light); }}

  .sidebar {{
    background: var(--panel);
    border-radius: 5px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    border: 1px solid var(--line);
    min-height: 610px;
  }}
  .side-head {{
    padding: 14px 16px;
    background: var(--panel-2);
    border-bottom: 1px solid var(--line);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .side-head h1 {{
    margin: 0;
    font-size: 16px;
    font-weight: 700;
  }}
  .side-head .model-badge {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px;
    color: var(--muted);
  }}
  .side-body {{
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    flex: 1;
  }}
  .status {{
    font-size: 13.5px;
    font-weight: 600;
    color: var(--ink);
  }}
  .engine-stats {{
    background: var(--panel-2);
    border: 1px solid var(--line);
    border-radius: 4px;
    padding: 8px 10px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .engine-stats .pv {{
    margin-top: 4px;
    color: var(--ink);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .moves {{
    flex: 1;
    min-height: 220px;
    max-height: 280px;
    overflow-y: auto;
    background: var(--panel-2);
    border: 1px solid var(--line);
    border-radius: 4px;
    padding: 6px 0;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12.5px;
  }}
  .move-row {{
    display: grid;
    grid-template-columns: 36px 1fr 1fr;
    padding: 3px 10px;
  }}
  .move-row:nth-child(even) {{ background: rgba(255, 255, 255, 0.025); }}
  .move-row .num {{ color: var(--muted); }}
  .controls {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }}
  label.field {{
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 11px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  select, button {{
    font: inherit;
    font-size: 13px;
    color: var(--ink);
    background: #36332f;
    border: 1px solid #48443f;
    border-radius: 4px;
    padding: 7px 10px;
    cursor: pointer;
  }}
  button:hover, select:hover {{ background: #413e39; }}
  button.primary {{
    background: var(--green-btn);
    border-color: var(--green-btn);
    color: #ffffff;
    font-weight: 700;
  }}
  button.primary:hover {{ background: var(--green-btn-h); }}
  .btn-row {{
    display: grid;
    grid-template-columns: 1.2fr 1fr 1fr;
    gap: 8px;
  }}
  .side-foot {{
    padding: 10px 16px;
    border-top: 1px solid var(--line);
    font-size: 11.5px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
  }}
  .promo-backdrop {{
    position: absolute;
    inset: 0;
    background: rgba(0, 0, 0, 0.45);
    display: none;
    align-items: center;
    justify-content: center;
    z-index: 10;
  }}
  .promo-backdrop.open {{ display: flex; }}
  .promo-box {{
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 10px;
    display: flex;
    gap: 8px;
  }}
  .promo-box button {{
    width: 60px;
    height: 60px;
    padding: 4px;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .promo-box button svg {{ width: 100%; height: 100%; }}
</style>
</head>
<body>
<div class="page">
  <div class="stage">
    <div class="player-bar" id="topBar">
      <div class="player-left">
        <div class="avatar" id="topAvatar"></div>
        <div class="p-info">
          <div class="p-name"><span id="topName">Julia</span><span class="p-tag" id="topTag">({model_bytes} B)</span></div>
          <div class="caps" id="topCaps"></div>
        </div>
      </div>
      <div class="clock-pill" id="topClock">1T</div>
    </div>

    <div class="eval-col" id="evalCol" title="Engine evaluation">
      <div class="eval-white" id="evalWhite"></div>
      <div class="eval-num bottom" id="evalNum" style="color:#262421">0.0</div>
    </div>

    <div class="board-wrap">
      <div class="board" id="board"></div>
      <div class="promo-backdrop" id="promoModal">
        <div class="promo-box" id="promoBox"></div>
      </div>
    </div>

    <div class="player-bar" id="botBar">
      <div class="player-left">
        <div class="avatar" id="botAvatar"></div>
        <div class="p-info">
          <div class="p-name"><span id="botName">You</span><span class="p-tag" id="botTag">(White)</span></div>
          <div class="caps" id="botCaps"></div>
        </div>
      </div>
      <div class="clock-pill active" id="botClock">Move 1</div>
    </div>
  </div>

  <aside class="sidebar">
    <div class="side-head">
      <h1>Julia</h1>
      <span class="model-badge">{model_bytes} B &middot; julia_{model_bytes}b.jnet</span>
    </div>
    <div class="side-body">
      <div class="status" id="status">Your move (White)</div>

      <div class="engine-stats">
        <div id="searchMeta">depth - &middot; nodes - &middot; nps -</div>
        <div class="pv" id="pvLine">pv -</div>
      </div>

      <div class="moves" id="moveList"></div>

      <div class="controls">
        <label class="field">Play as
          <select id="playSide">
            <option value="w" selected>White</option>
            <option value="b">Black</option>
          </select>
        </label>
        <label class="field">Think time
          <select id="thinkTime">
            <option value="100">100 ms</option>
            <option value="300" selected>300 ms</option>
            <option value="1000">1.0 s</option>
            <option value="2500">2.5 s</option>
          </select>
        </label>
        <label class="field">Threads
          <select id="threads">{thread_html}</select>
        </label>
        <label class="field">Board
          <button id="flipBtn" type="button">Flip Board</button>
        </label>
      </div>

      <div class="btn-row">
        <button class="primary" id="newBtn" type="button">New Game</button>
        <button id="undoBtn" type="button">Undo</button>
        <button id="copyPgnBtn" type="button">Copy PGN</button>
      </div>
    </div>
    <div class="side-foot">
      <span>2897 Elo (1T) / 3082 (6T)</span>
      <span>Local UCI</span>
    </div>
  </aside>
</div>

<script>
const PIECES = {pieces_json};
const FILES = "abcdefgh";

let state = {{
  fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  moves: [],
  sans: [],
  legal: [],
  capByW: [],
  capByB: [],
  matDiff: 0,
  lastMove: null,
  inCheck: false,
  gameOver: false,
  outcome: null,
  playerSide: "w",
  flipped: false,
  selected: null,
  thinking: false,
  cpWhite: 0,
  mateWhite: null,
  scoreLabel: "0.0",
}};

function parseFenBoard(fen) {{
  const rows = fen.split(" ")[0].split("/");
  const grid = {{}};
  for (let r = 0; r < 8; r++) {{
    let f = 0;
    for (const ch of rows[r]) {{
      if (ch >= "1" && ch <= "8") f += parseInt(ch, 10);
      else {{ grid[FILES[f] + (8 - r)] = ch; f++; }}
    }}
  }}
  return grid;
}}

function turnOf(fen) {{ return fen.split(" ")[1]; }}

async function syncState() {{
  const res = await fetch("/api/state", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ moves: state.moves }}),
  }});
  const d = await res.json();
  state.fen = d.fen;
  state.legal = d.legal;
  state.sans = d.sans;
  state.capByW = d.cap_by_w;
  state.capByB = d.cap_by_b;
  state.matDiff = d.mat_diff;
  state.inCheck = d.in_check;
  state.gameOver = d.game_over;
  state.outcome = d.outcome;
  render();
}}

function renderEvalBar() {{
  const col = document.getElementById("evalCol");
  const whiteFill = document.getElementById("evalWhite");
  const numEl = document.getElementById("evalNum");
  col.classList.toggle("flipped", state.flipped);

  let whitePct = 50;
  if (state.mateWhite !== null) {{
    whitePct = state.mateWhite > 0 ? 100 : 0;
  }} else {{
    whitePct = 100 / (1 + Math.exp(-state.cpWhite / 320));
    whitePct = Math.max(4, Math.min(96, whitePct));
  }}
  whiteFill.style.height = whitePct.toFixed(1) + "%";

  const whiteAhead = state.mateWhite !== null ? state.mateWhite > 0 : state.cpWhite >= 0;
  // White side is at bottom when not flipped, at top when flipped
  const putBottom = state.flipped ? !whiteAhead : whiteAhead;
  numEl.className = "eval-num " + (putBottom ? "bottom" : "top");
  numEl.style.color = whiteAhead ? "#262421" : "#f0f0f0";
  numEl.textContent = state.scoreLabel;
}}

function renderCaps(el, pieces, adv) {{
  el.innerHTML = "";
  for (const sym of pieces) {{
    const s = document.createElement("span");
    s.className = "cp";
    s.innerHTML = PIECES[sym];
    el.appendChild(s);
  }}
  if (adv > 0) {{
    const d = document.createElement("span");
    d.className = "diff";
    d.textContent = "+" + adv;
    el.appendChild(d);
  }}
}}

function renderPlayerBars() {{
  const turn = turnOf(state.fen);
  const topIsWhite = state.flipped;
  const botIsWhite = !state.flipped;
  const juliaIsWhite = state.playerSide === "b";

  const topIsJulia = topIsWhite === juliaIsWhite;
  const botIsJulia = botIsWhite === juliaIsWhite;

  document.getElementById("topAvatar").innerHTML = PIECES[topIsWhite ? "Q" : "q"];
  document.getElementById("botAvatar").innerHTML = PIECES[botIsWhite ? "K" : "k"];
  document.getElementById("topName").textContent = topIsJulia ? "Julia" : "You";
  document.getElementById("topTag").textContent = topIsJulia ? "({model_bytes} B)" : (topIsWhite ? "(White)" : "(Black)");
  document.getElementById("botName").textContent = botIsJulia ? "Julia" : "You";
  document.getElementById("botTag").textContent = botIsJulia ? "({model_bytes} B)" : (botIsWhite ? "(White)" : "(Black)");

  renderCaps(document.getElementById("topCaps"), topIsWhite ? state.capByW : state.capByB, topIsWhite ? state.matDiff : -state.matDiff);
  renderCaps(document.getElementById("botCaps"), botIsWhite ? state.capByW : state.capByB, botIsWhite ? state.matDiff : -state.matDiff);

  const topActive = (turn === "w") === topIsWhite && !state.gameOver;
  const botActive = (turn === "w") === botIsWhite && !state.gameOver;
  const topClk = document.getElementById("topClock");
  const botClk = document.getElementById("botClock");
  topClk.classList.toggle("active", topActive);
  botClk.classList.toggle("active", botActive);
  const moveNum = Math.floor(state.moves.length / 2) + 1;
  topClk.textContent = topIsJulia ? (state.thinking ? "..." : document.getElementById("thinkTime").value + "ms") : ("Move " + moveNum);
  botClk.textContent = botIsJulia ? (state.thinking ? "..." : document.getElementById("thinkTime").value + "ms") : ("Move " + moveNum);
}}

function render() {{
  const grid = parseFenBoard(state.fen);
  const turn = turnOf(state.fen);
  const boardEl = document.getElementById("board");
  boardEl.innerHTML = "";

  const legalFromSel = state.selected ? state.legal.filter(u => u.slice(0, 2) === state.selected) : [];
  const targets = new Set(legalFromSel.map(u => u.slice(2, 4)));

  for (let dr = 0; dr < 8; dr++) {{
    for (let df = 0; df < 8; df++) {{
      const r = state.flipped ? dr + 1 : 8 - dr;
      const f = state.flipped ? 7 - df : df;
      const sq = FILES[f] + r;
      const isLight = (f + r) % 2 === 1;
      const el = document.createElement("div");
      el.className = "sq " + (isLight ? "light" : "dark");
      if (state.lastMove && (state.lastMove.slice(0, 2) === sq || state.lastMove.slice(2, 4) === sq)) {{
        el.classList.add("last");
      }}
      if (state.selected === sq) el.classList.add("sel");
      const pc = grid[sq];
      if (state.inCheck && ((turn === "w" && pc === "K") || (turn === "b" && pc === "k"))) {{
        el.classList.add("check");
      }}
      if (targets.has(sq)) {{
        el.classList.add("hint");
        if (pc) el.classList.add("cap");
      }}
      if (df === 0) {{
        const c = document.createElement("span");
        c.className = "coord rank";
        c.textContent = r;
        el.appendChild(c);
      }}
      if (dr === 7) {{
        const c = document.createElement("span");
        c.className = "coord file";
        c.textContent = FILES[f];
        el.appendChild(c);
      }}
      if (pc && PIECES[pc]) {{
        const wrap = document.createElement("div");
        wrap.className = "piece";
        wrap.innerHTML = PIECES[pc];
        el.appendChild(wrap);
      }}
      el.addEventListener("click", () => onSquareClick(sq));
      boardEl.appendChild(el);
    }}
  }}

  renderEvalBar();
  renderPlayerBars();

  const st = document.getElementById("status");
  if (state.gameOver) st.textContent = "Game over (" + state.outcome + ")";
  else if (state.thinking) st.textContent = "Julia is thinking...";
  else st.textContent = (turn === state.playerSide ? "Your move" : "Julia's move") + " (" + (turn === "w" ? "White" : "Black") + ")";

  const ml = document.getElementById("moveList");
  ml.innerHTML = "";
  for (let i = 0; i < state.sans.length; i += 2) {{
    const row = document.createElement("div");
    row.className = "move-row";
    row.innerHTML =
      '<span class="num">' + (i / 2 + 1) + '.</span>' +
      '<span>' + state.sans[i] + '</span>' +
      '<span>' + (state.sans[i + 1] || "") + '</span>';
    ml.appendChild(row);
  }}
  ml.scrollTop = ml.scrollHeight;
}}

function askPromotion(from, to, side) {{
  return new Promise(resolve => {{
    const modal = document.getElementById("promoModal");
    const box = document.getElementById("promoBox");
    box.innerHTML = "";
    const opts = side === "w" ? ["Q", "R", "B", "N"] : ["q", "r", "b", "n"];
    for (const sym of opts) {{
      const b = document.createElement("button");
      b.innerHTML = PIECES[sym];
      b.onclick = () => {{ modal.classList.remove("open"); resolve(from + to + sym.toLowerCase()); }};
      box.appendChild(b);
    }}
    modal.classList.add("open");
  }});
}}

async function onSquareClick(sq) {{
  if (state.thinking || state.gameOver) return;
  const turn = turnOf(state.fen);
  if (turn !== state.playerSide) return;

  const grid = parseFenBoard(state.fen);
  const pc = grid[sq];
  const isOwn = pc && ((turn === "w" && pc === pc.toUpperCase()) || (turn === "b" && pc === pc.toLowerCase()));

  if (state.selected) {{
    const matches = state.legal.filter(u => u.slice(0, 2) === state.selected && u.slice(2, 4) === sq);
    if (matches.length > 0) {{
      let chosen = matches[0];
      if (matches.length > 1) chosen = await askPromotion(state.selected, sq, turn);
      state.selected = null;
      state.moves.push(chosen);
      state.lastMove = chosen;
      await syncState();
      if (!state.gameOver) await engineTurn();
      return;
    }}
  }}
  state.selected = isOwn ? sq : null;
  render();
}}

async function engineTurn() {{
  state.thinking = true;
  render();
  try {{
    const res = await fetch("/api/move", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{
        moves: state.moves,
        movetime_ms: parseInt(document.getElementById("thinkTime").value, 10),
        threads: parseInt(document.getElementById("threads").value, 10),
      }}),
    }});
    const d = await res.json();
    if (d.move) {{
      state.moves.push(d.move);
      state.lastMove = d.move;
      state.cpWhite = d.cp_white;
      state.mateWhite = d.mate_white;
      state.scoreLabel = d.score_label;
      const npsStr = d.nps >= 1e6 ? (d.nps / 1e6).toFixed(2) + " MN/s" : Math.round(d.nps / 1e3) + " kN/s";
      document.getElementById("searchMeta").textContent =
        "depth " + d.depth + "/" + d.seldepth + " · nodes " + d.nodes.toLocaleString() + " · " + npsStr;
      document.getElementById("pvLine").textContent = "pv " + (d.pv || d.san);
    }}
  }} finally {{
    state.thinking = false;
    await syncState();
  }}
}}

async function startNewGame() {{
  state.playerSide = document.getElementById("playSide").value;
  state.flipped = state.playerSide === "b";
  state.moves = [];
  state.lastMove = null;
  state.selected = null;
  state.cpWhite = 0;
  state.mateWhite = null;
  state.scoreLabel = "0.0";
  document.getElementById("searchMeta").textContent = "depth - · nodes - · nps -";
  document.getElementById("pvLine").textContent = "pv -";
  await syncState();
  if (state.playerSide === "b") await engineTurn();
}}

document.getElementById("newBtn").onclick = startNewGame;
document.getElementById("playSide").onchange = startNewGame;
document.getElementById("flipBtn").onclick = () => {{ state.flipped = !state.flipped; render(); }};
document.getElementById("undoBtn").onclick = async () => {{
  if (state.thinking || state.moves.length === 0) return;
  const popN = state.moves.length >= 2 && turnOf(state.fen) === state.playerSide ? 2 : 1;
  state.moves.splice(-popN);
  state.lastMove = state.moves[state.moves.length - 1] || null;
  state.selected = null;
  await syncState();
}};
document.getElementById("copyPgnBtn").onclick = () => {{
  let txt = "";
  for (let i = 0; i < state.sans.length; i += 2) {{
    txt += (i / 2 + 1) + ". " + state.sans[i] + (state.sans[i + 1] ? " " + state.sans[i + 1] + " " : "");
  }}
  navigator.clipboard.writeText(txt.trim());
}};

syncState();
</script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Play Julia in your browser")
    ap.add_argument("--engine", type=Path, help="Path to a Julia 984 or Q4 executable")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    engine_path = args.engine.resolve(strict=True) if args.engine else find_or_build_engine()
    session = JuliaSession(engine_path, default_threads=args.threads)
    model_bytes = 512 if session.engine.id["name"].endswith(" Q4") else 984
    page_html = build_html(extract_piece_svgs(), model_bytes, os.cpu_count() or 1, session.threads).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a) -> None:
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send(200, page_html, "text/html; charset=utf-8")
            else:
                self._send(404, b"Not found", "text/plain")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8") or "{}")
            path = urllib.parse.urlparse(self.path).path

            if path == "/api/state":
                board = chess.Board()
                sans = []
                for u in req.get("moves", []):
                    mv = chess.Move.from_uci(u)
                    sans.append(board.san(mv))
                    board.push(mv)
                resp = {
                    "fen": board.fen(),
                    "sans": sans,
                    "legal": [m.uci() for m in board.legal_moves],
                    "in_check": board.is_check(),
                    "game_over": board.is_game_over(),
                    "outcome": board.result() if board.is_game_over() else None,
                    **board_material_info(board),
                }
                self._send(200, json.dumps(resp).encode("utf-8"), "application/json")
            elif path == "/api/move":
                resp = session.best_move(
                    req.get("moves", []),
                    int(req.get("movetime_ms", 300)),
                    int(req.get("threads", session.threads)),
                )
                self._send(200, json.dumps(resp).encode("utf-8"), "application/json")
            else:
                self._send(404, b"{}", "application/json")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"Julia demo running at {url}  (engine={engine_path.name}, model={model_bytes} B)", flush=True)
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

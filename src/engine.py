"""UCI chess engine wrapper (Stockfish) using python-chess."""

from __future__ import annotations

import math
import os
import platform
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import chess
import chess.engine

from .config import EngineConfig


class EngineNotFoundError(FileNotFoundError):
    """Raised when no local Stockfish binary can be found."""


@dataclass
class EngineEvaluation:
    fen: str
    best_move_uci: Optional[str]
    best_move_san: Optional[str]
    score_cp: Optional[int]  # Always from White's perspective
    mate_in: Optional[int]   # Positive = White mates, Negative = Black mates
    score_display: str
    win_probability: float   # 0.0 (Black winning) to 1.0 (White winning)
    pv_uci: list[str] = field(default_factory=list)
    pv_san: list[str] = field(default_factory=list)
    depth: int = 0
    elapsed_ms: float = 0.0


def find_stockfish_binary(configured_path: str = "") -> str:
    """Locate a local Stockfish executable across macOS, Linux, and Windows."""
    candidates: list[str] = []
    if configured_path:
        candidates.append(os.path.expanduser(configured_path))

    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path:
        candidates.append(os.path.expanduser(env_path))

    which_sf = shutil.which("stockfish")
    if which_sf:
        candidates.append(which_sf)

    system = platform.system()
    if system == "Darwin":
        candidates.extend([
            "/opt/homebrew/bin/stockfish",
            "/usr/local/bin/stockfish",
        ])
    elif system == "Linux":
        candidates.extend([
            "/usr/games/stockfish",
            "/usr/bin/stockfish",
            "/usr/local/bin/stockfish",
        ])
    elif system == "Windows":
        candidates.extend([
            "stockfish.exe",
            r"C:\Program Files\Stockfish\stockfish.exe",
        ])

    for candidate in candidates:
        p = Path(candidate)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)

    install_hint = (
        "Install Stockfish with: brew install stockfish"
        if system == "Darwin"
        else "Install Stockfish and set engine.stockfish_path in config/settings.json"
    )
    raise EngineNotFoundError(
        f"Stockfish binary not found. {install_hint}"
    )


def compute_win_probability(
    score_cp: Optional[int], mate_in: Optional[int]
) -> float:
    """Convert White-perspective centipawns or mate score to [0.0, 1.0] for eval bar."""
    if mate_in is not None:
        return 1.0 if mate_in > 0 else 0.0
    if score_cp is None:
        return 0.5
    clamped = max(-2000, min(2000, score_cp))
    return 1.0 / (1.0 + math.pow(10.0, -clamped / 400.0))


def format_score(score_cp: Optional[int], mate_in: Optional[int]) -> str:
    """Format score from White's perspective (e.g., '+0.42', '-1.20', '#3', '-#2')."""
    if mate_in is not None:
        return f"#{mate_in}" if mate_in > 0 else f"-#{abs(mate_in)}"
    if score_cp is None:
        return "0.00"
    pawns = score_cp / 100.0
    return f"{pawns:+.2f}"


class StockfishEngine:
    """Persistent UCI engine session for low-latency local analysis."""

    def __init__(self, config: Optional[EngineConfig] = None) -> None:
        self.config = config or EngineConfig()
        self._engine: Optional[chess.engine.SimpleEngine] = None
        self.binary_path: Optional[str] = None

    def start(self) -> None:
        if self._engine is not None:
            return
        self.binary_path = find_stockfish_binary(self.config.stockfish_path)
        self._engine = chess.engine.SimpleEngine.popen_uci(self.binary_path)

        uci_options: dict[str, int] = {}
        available = self._engine.options
        if "Threads" in available and self.config.threads:
            uci_options["Threads"] = int(self.config.threads)
        if "Hash" in available and self.config.hash_mb:
            uci_options["Hash"] = int(self.config.hash_mb)
        if uci_options:
            self._engine.configure(uci_options)

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except chess.engine.EngineTerminatedError:
                pass
            finally:
                self._engine = None

    def __enter__(self) -> "StockfishEngine":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def analyze(
        self,
        fen: str,
        movetime_ms: Optional[int] = None,
        depth: Optional[int] = None,
    ) -> EngineEvaluation:
        """Analyze a FEN position and return best move, evaluation, and PV."""
        if self._engine is None:
            self.start()
        assert self._engine is not None

        t0 = time.perf_counter()
        board = chess.Board(fen)

        if board.is_game_over():
            outcome = board.outcome()
            if outcome and outcome.winner is True:
                cp, mate, disp = None, 0, "1-0"
                win_p = 1.0
            elif outcome and outcome.winner is False:
                cp, mate, disp = None, 0, "0-1"
                win_p = 0.0
            else:
                cp, mate, disp = 0, None, "½-½"
                win_p = 0.5
            return EngineEvaluation(
                fen=board.fen(),
                best_move_uci=None,
                best_move_san=None,
                score_cp=cp,
                mate_in=mate,
                score_display=disp,
                win_probability=win_p,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        target_depth = depth if depth is not None else self.config.depth
        target_ms = (
            movetime_ms if movetime_ms is not None else self.config.movetime_ms
        )

        if target_depth is not None:
            limit = chess.engine.Limit(depth=int(target_depth))
        else:
            limit = chess.engine.Limit(time=max(0.05, target_ms / 1000.0))

        info = self._engine.analyse(board, limit)

        pv_moves: list[chess.Move] = list(info.get("pv", []))
        best_move: Optional[chess.Move] = pv_moves[0] if pv_moves else None
        best_move_uci = best_move.uci() if best_move else None
        best_move_san = board.san(best_move) if best_move else None

        pv_uci = [m.uci() for m in pv_moves[:8]]
        pv_san: list[str] = []
        tmp_board = board.copy(stack=False)
        for m in pv_moves[:8]:
            if m in tmp_board.legal_moves:
                pv_san.append(tmp_board.san(m))
                tmp_board.push(m)
            else:
                break

        score_obj = info.get("score")
        score_cp: Optional[int] = None
        mate_in: Optional[int] = None
        if score_obj is not None:
            white_score = score_obj.white()
            if white_score.is_mate():
                mate_in = white_score.mate()
            else:
                score_cp = white_score.score()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return EngineEvaluation(
            fen=board.fen(),
            best_move_uci=best_move_uci,
            best_move_san=best_move_san,
            score_cp=score_cp,
            mate_in=mate_in,
            score_display=format_score(score_cp, mate_in),
            win_probability=compute_win_probability(score_cp, mate_in),
            pv_uci=pv_uci,
            pv_san=pv_san,
            depth=int(info.get("depth", 0)),
            elapsed_ms=elapsed_ms,
        )


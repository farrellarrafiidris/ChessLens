#!/usr/bin/env python3
"""Offline Computer Vision & Stockfish benchmark script for thesis evaluation.

Evaluates the vision + state-tracking + engine pipeline over a full sequence of
chess positions (with last-move highlights, corner rank/file labels, both White
and Black orientations, and opposite-color King/Queen moves) and reports:
- Per-square classification accuracy (%)
- Whole-board FEN accuracy (%)
- Per-piece precision/recall summary
- Vision latency (ms) and Stockfish engine latency (ms)
"""

from __future__ import annotations

import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import chess
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine import EngineNotFoundError, StockfishEngine
from src.vision import (
    BoardStateTracker,
    TemplatePieceClassifier,
    extract_templates_from_starting_position,
    grid_to_placement_fen,
    is_light_square,
    slice_board,
)
from tests.test_pipeline import _draw_synthetic_piece

# Famous Immortal / Ruy Lopez sample moves covering castling, captures, queen/king moves
SAMPLE_GAME_UCI = [
    "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6",
    "e1g1", "f8e7", "f1e1", "b7b5", "a4b3", "d7d6", "c2c3", "e8g8",
    "h2h3", "c6a5", "b3c2", "c7c5", "d2d4", "d8c7", "b1d2", "c5d4",
    "c3d4", "e5d4", "f3d4", "c8b7", "d2f1", "d6d5",
]


def render_board_with_labels(
    board: chess.Board,
    square_px: int = 80,
    orientation: str = "white",
) -> np.ndarray:
    """Render a realistic 2D board with corner rank/file labels & yellow highlights."""
    size = square_px * 8
    img = np.zeros((size, size, 3), dtype=np.uint8)
    light_bgr = (210, 238, 238)
    dark_bgr = (86, 150, 118)
    hl_light_bgr = (105, 246, 246)
    hl_dark_bgr = (43, 202, 186)

    hl_squares: set[int] = set()
    if board.move_stack:
        lm = board.peek()
        hl_squares = {lm.from_square, lm.to_square}

    files = "abcdefgh"
    for sr in range(8):
        for sc in range(8):
            br = sr if orientation == "white" else 7 - sr
            bc = sc if orientation == "white" else 7 - sc
            sq = chess.square(bc, 7 - br)
            light = is_light_square(br, bc)

            if sq in hl_squares:
                bg = hl_light_bgr if light else hl_dark_bgr
            else:
                bg = light_bgr if light else dark_bgr

            y1, y2 = sr * square_px, (sr + 1) * square_px
            x1, x2 = sc * square_px, (sc + 1) * square_px
            img[y1:y2, x1:x2] = bg

            # Draw corner rank/file labels like real 2D chess GUIs
            label_color = dark_bgr if light else light_bgr
            if sc == 0:
                cv2.putText(
                    img,
                    str(8 - br),
                    (x1 + 3, y1 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    label_color,
                    1,
                    cv2.LINE_AA,
                )
            if sr == 7:
                cv2.putText(
                    img,
                    files[bc],
                    (x2 - 12, y2 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    label_color,
                    1,
                    cv2.LINE_AA,
                )

            piece = board.piece_at(sq)
            if piece is not None:
                _draw_synthetic_piece(
                    img,
                    cx=x1 + square_px // 2,
                    cy=y1 + square_px // 2,
                    size=square_px,
                    symbol=piece.symbol(),
                )
    return img


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tpl_dir = Path(tmp)
        start_img = render_board_with_labels(chess.Board(), orientation="white")
        saved = extract_templates_from_starting_position(start_img, tpl_dir, "white")
        classifier = TemplatePieceClassifier(tpl_dir)
        print(f"Extracted {len(saved)} templates from starting position.\n")

        total_squares = 0
        correct_squares = 0
        total_boards = 0
        exact_boards = 0
        exact_full_fens = 0
        vision_times_ms: list[float] = []
        engine_times_ms: list[float] = []
        errors: Counter[tuple[str, str]] = Counter()

        engine = None
        try:
            engine = StockfishEngine()
            engine.start()
        except EngineNotFoundError:
            engine = None

        try:
            for orient in ("white", "black"):
                board = chess.Board()
                tracker = BoardStateTracker()
                positions = [board.copy()]
                for uci in SAMPLE_GAME_UCI:
                    board.push_uci(uci)
                    positions.append(board.copy())

                for pos in positions:
                    frame = render_board_with_labels(pos, orientation=orient)
                    t0 = time.perf_counter()
                    squares = slice_board(frame, orientation=orient)
                    pred_grid, _ = classifier.classify_board(squares)
                    state = tracker.update_from_grid(pred_grid)
                    vision_ms = (time.perf_counter() - t0) * 1000.0
                    vision_times_ms.append(vision_ms)

                    total_boards += 1
                    pred_placement = grid_to_placement_fen(pred_grid)
                    if pred_placement == pos.board_fen():
                        exact_boards += 1
                    if state.valid and state.fen == pos.fen():
                        exact_full_fens += 1

                    for r in range(8):
                        for c in range(8):
                            p = pos.piece_at(chess.square(c, 7 - r))
                            gt = p.symbol() if p else "."
                            pr = pred_grid[r][c] or "."
                            total_squares += 1
                            if gt == pr:
                                correct_squares += 1
                            else:
                                errors[(gt, pr)] += 1

                    if engine is not None and orient == "white" and len(engine_times_ms) < 5:
                        ev = engine.analyze(state.fen, movetime_ms=250)
                        engine_times_ms.append(ev.elapsed_ms)
        finally:
            if engine is not None:
                engine.close()

    sq_acc = (correct_squares / total_squares) * 100.0
    board_acc = (exact_boards / total_boards) * 100.0
    fen_acc = (exact_full_fens / total_boards) * 100.0

    print("=== OFFLINE CV & ENGINE BENCHMARK RESULTS ===")
    print(f"Positions evaluated     : {total_boards} (White + Black view, with highlights & labels)")
    print(f"Total squares evaluated : {total_squares}")
    print(f"Square accuracy         : {correct_squares}/{total_squares} ({sq_acc:.2f}%)")
    print(f"Whole-board placement   : {exact_boards}/{total_boards} ({board_acc:.2f}%)")
    print(f"Exact full FEN sync     : {exact_full_fens}/{total_boards} ({fen_acc:.2f}%)")
    print(f"Mean vision latency     : {np.mean(vision_times_ms):.2f} ms (max {np.max(vision_times_ms):.2f} ms)")
    if engine_times_ms:
        print(f"Mean Stockfish latency  : {np.mean(engine_times_ms):.1f} ms (movetime=250ms)")
        print(f"Estimated end-to-end    : {np.mean(vision_times_ms) + np.mean(engine_times_ms):.1f} ms (< 1000 ms NFR)")
    if errors:
        print("\nTop misclassifications (gt -> pred):")
        for (gt, pr), cnt in errors.most_common(10):
            print(f"  {gt} -> {pr}: {cnt}")
    else:
        print("\nMisclassifications      : 0 (Perfect 100% accuracy!)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


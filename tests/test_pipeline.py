"""End-to-end unit & integration tests for Local Chess Vision & Analysis Assistant."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import chess
import cv2
import numpy as np
import pytest

from src.capture import FrameDiffer
from src.config import AppConfig, load_config, save_config
from src.engine import (
    EngineNotFoundError,
    StockfishEngine,
    compute_win_probability,
    find_stockfish_binary,
    format_score,
)
from src.ui import render_ascii_eval_bar, square_to_canvas_coords
from src.vision import (
    STARTING_GRID,
    BoardStateTracker,
    TemplatePieceClassifier,
    draw_grid_overlay,
    extract_templates_from_starting_position,
    grid_to_placement_fen,
    is_light_square,
    slice_board,
    validate_placement_grid,
)


def _draw_synthetic_piece(
    img: np.ndarray,
    cx: int,
    cy: int,
    size: int,
    symbol: str,
) -> None:
    """Draw a distinct geometric silhouette for each of the 12 chess pieces."""
    is_white = symbol.isupper()
    fill = (245, 245, 245) if is_white else (30, 30, 35)
    outline = (25, 25, 25) if is_white else (220, 220, 220)
    r = int(size * 0.28)
    kind = symbol.lower()

    if kind == "p":
        cv2.circle(img, (cx, cy - r // 3), r // 2, fill, -1)
        cv2.circle(img, (cx, cy - r // 3), r // 2, outline, 2)
        pts = np.array(
            [[cx - r // 2, cy + r], [cx + r // 2, cy + r], [cx, cy - r // 4]],
            np.int32,
        )
        cv2.fillPoly(img, [pts], fill)
        cv2.polylines(img, [pts], True, outline, 2)
    elif kind == "r":
        cv2.rectangle(
            img, (cx - r + 2, cy - r + 4), (cx + r - 2, cy + r), fill, -1
        )
        cv2.rectangle(
            img, (cx - r + 2, cy - r + 4), (cx + r - 2, cy + r), outline, 2
        )
        # Battlements
        for dx in (-r + 4, 0, r - 6):
            cv2.rectangle(
                img,
                (cx + dx - 2, cy - r - 2),
                (cx + dx + 4, cy - r + 5),
                fill,
                -1,
            )
    elif kind == "n":
        pts = np.array(
            [
                [cx - r, cy + r],
                [cx + r, cy + r],
                [cx + r // 2, cy - r],
                [cx - r, cy - r // 3],
                [cx - r // 4, cy],
            ],
            np.int32,
        )
        cv2.fillPoly(img, [pts], fill)
        cv2.polylines(img, [pts], True, outline, 2)
    elif kind == "b":
        pts = np.array(
            [
                [cx, cy - r - 2],
                [cx + r // 2 + 2, cy],
                [cx, cy + r],
                [cx - r // 2 - 2, cy],
            ],
            np.int32,
        )
        cv2.fillPoly(img, [pts], fill)
        cv2.polylines(img, [pts], True, outline, 2)
        cv2.line(img, (cx - 4, cy - 4), (cx + 4, cy + 4), outline, 2)
    elif kind == "q":
        pts = np.array(
            [
                [cx - r, cy + r],
                [cx - r, cy - r // 2],
                [cx - r // 3, cy],
                [cx, cy - r],
                [cx + r // 3, cy],
                [cx + r, cy - r // 2],
                [cx + r, cy + r],
            ],
            np.int32,
        )
        cv2.fillPoly(img, [pts], fill)
        cv2.polylines(img, [pts], True, outline, 2)
    elif kind == "k":
        cv2.rectangle(
            img, (cx - r + 2, cy - r // 3), (cx + r - 2, cy + r), fill, -1
        )
        cv2.rectangle(
            img, (cx - r + 2, cy - r // 3), (cx + r - 2, cy + r), outline, 2
        )
        # Cross on top
        cv2.line(img, (cx, cy - r - 3), (cx, cy - r // 3), outline, 4)
        cv2.line(img, (cx - 6, cy - r + 2), (cx + 6, cy - r + 2), outline, 4)


def _render_synthetic_board(
    board: chess.Board,
    square_px: int = 80,
    orientation: Literal["white", "black"] = "white",
    highlight_squares: Optional[set[chess.Square]] = None,
) -> np.ndarray:
    """Render a clean 2D chessboard BGR image from a python-chess Board."""
    size = square_px * 8
    img = np.zeros((size, size, 3), dtype=np.uint8)
    light_bgr = (217, 238, 240)  # cream
    dark_bgr = (99, 136, 181)    # brown-wood
    hl_light_bgr = (140, 240, 245)
    hl_dark_bgr = (100, 195, 205)

    for screen_r in range(8):
        for screen_c in range(8):
            board_r = screen_r if orientation == "white" else 7 - screen_r
            board_c = screen_c if orientation == "white" else 7 - screen_c
            sq_idx = chess.square(board_c, 7 - board_r)

            y1, y2 = screen_r * square_px, (screen_r + 1) * square_px
            x1, x2 = screen_c * square_px, (screen_c + 1) * square_px

            light = is_light_square(board_r, board_c)
            if highlight_squares and sq_idx in highlight_squares:
                color = hl_light_bgr if light else hl_dark_bgr
            else:
                color = light_bgr if light else dark_bgr
            img[y1:y2, x1:x2] = color

            piece = board.piece_at(sq_idx)
            if piece is not None:
                _draw_synthetic_piece(
                    img,
                    cx=x1 + square_px // 2,
                    cy=y1 + square_px // 2,
                    size=square_px,
                    symbol=piece.symbol(),
                )
    return img


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.board.x1, cfg.board.y1, cfg.board.x2, cfg.board.y2 = 10, 20, 650, 660
    cfg.board.orientation = "black"
    cfg_path = tmp_path / "settings.json"
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.board.x1 == 10
    assert loaded.board.y2 == 660
    assert loaded.board.orientation == "black"
    assert loaded.engine.movetime_ms == cfg.engine.movetime_ms


def test_template_extraction_and_100pct_classification(tmp_path: Path) -> None:
    start_board = chess.Board()
    start_img = _render_synthetic_board(start_board, square_px=80, orientation="white")

    saved = extract_templates_from_starting_position(
        board_bgr=start_img,
        output_dir=tmp_path,
        orientation="white",
    )
    assert len(saved) >= 14  # All 12 pieces (several with both tones) + empty light/dark

    classifier = TemplatePieceClassifier(tmp_path)
    assert classifier.has_templates

    # 1. Verify starting position on White orientation
    squares = slice_board(start_img, orientation="white")
    grid, conf = classifier.classify_board(squares)
    assert grid == STARTING_GRID
    assert conf > 0.85

    # 2. Play an opening sequence with yellow last-move highlights + Black orientation!
    board = chess.Board()
    moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1"]
    for uci in moves:
        m = chess.Move.from_uci(uci)
        board.push(m)

    last = board.peek()
    hl = {last.from_square, last.to_square}

    for orient in ("white", "black"):
        frame = _render_synthetic_board(
            board, square_px=80, orientation=orient, highlight_squares=hl
        )
        sq_grid = slice_board(frame, orientation=orient)
        detected, mean_conf = classifier.classify_board(sq_grid)
        assert grid_to_placement_fen(detected) == board.board_fen()
        assert mean_conf > 0.75

    # Verify overlay helper renders same dimensions
    overlay = draw_grid_overlay(start_img, "white", grid)
    assert overlay.shape == start_img.shape


def test_board_state_tracker_moves_castling_and_en_passant() -> None:
    tracker = BoardStateTracker()

    def board_to_grid(b: chess.Board) -> list[list[Optional[str]]]:
        g: list[list[Optional[str]]] = [[None] * 8 for _ in range(8)]
        for r in range(8):
            for c in range(8):
                p = b.piece_at(chess.square(c, 7 - r))
                g[r][c] = p.symbol() if p else None
        return g

    b = chess.Board()
    st0 = tracker.update_from_grid(board_to_grid(b))
    assert st0.valid and st0.fen == b.fen()

    # 1-ply: e2e4 flips turn to black
    b.push_uci("e2e4")
    st1 = tracker.update_from_grid(board_to_grid(b))
    assert st1.valid
    assert st1.last_move_uci == "e2e4"
    assert st1.fen.split()[:3] == [b.board_fen(), "b", "KQkq"]

    # Legal en passant test: 1. e4 a6 2. e5 d5 -> en passant square d6 is legal!
    ep_tracker = BoardStateTracker()
    ep_b = chess.Board()
    ep_tracker.update_from_grid(board_to_grid(ep_b))
    for uci in ("e2e4", "a7a6", "e4e5", "d7d5"):
        ep_b.push_uci(uci)
        ep_st = ep_tracker.update_from_grid(board_to_grid(ep_b))
        assert ep_st.valid and ep_st.synced_via_move
    assert ep_st.fen.split()[3] == "d6"

    # 2-ply jump: e7e5 and g1f3 happen between captures
    b.push_uci("e7e5")
    b.push_uci("g1f3")
    st2 = tracker.update_from_grid(board_to_grid(b))
    assert st2.valid
    assert st2.synced_via_move
    assert st2.fen.split()[:3] == [b.board_fen(), "b", "KQkq"]

    # Castling sequence: White castles kingside -> loses KQ rights, keeps kq
    for uci in ("b8c6", "f1c4", "g8f6", "e1g1"):
        b.push_uci(uci)
        st = tracker.update_from_grid(board_to_grid(b))
        assert st.valid
        assert st.synced_via_move
    assert st.fen.split()[2] == "kq"

    # Manual turn flip
    flipped = tracker.flip_turn()
    assert flipped is not None and flipped.split()[1] == "w"


def test_validate_placement_grid_rejects_illegal() -> None:
    bad = [[None] * 8 for _ in range(8)]
    valid, _ = validate_placement_grid(bad)
    assert not valid

    # Pawn on rank 8
    grid = [row[:] for row in STARTING_GRID]
    grid[0][0] = "P"
    valid, msg = validate_placement_grid(grid)
    assert not valid and "Pawn" in msg


def test_frame_differ_debounces_motion_and_skips_idle() -> None:
    differ = FrameDiffer(diff_threshold=4.0, stability_frames=2)

    b0 = _render_synthetic_board(chess.Board(), square_px=64)
    # First frame always triggers
    r0 = differ.update(b0)
    assert r0.ready_to_analyze

    # Identical idle frames do not trigger
    for _ in range(5):
        r = differ.update(b0)
        assert not r.ready_to_analyze
        assert not r.changed

    # Mid-move frame (changing) -> should not trigger yet
    b1 = chess.Board()
    b1.push_uci("e2e4")
    img1 = _render_synthetic_board(b1, square_px=64)
    r_change = differ.update(img1)
    assert r_change.changed and not r_change.ready_to_analyze

    # 1st stable frame -> still debouncing
    r_s1 = differ.update(img1)
    assert not r_s1.ready_to_analyze

    # 2nd stable frame -> triggers analysis!
    r_s2 = differ.update(img1)
    assert r_s2.ready_to_analyze

    # Subsequent identical frames -> idle again
    assert not differ.update(img1).ready_to_analyze


def test_engine_score_and_eval_bar_helpers() -> None:
    assert format_score(35, None) == "+0.35"
    assert format_score(-140, None) == "-1.40"
    assert format_score(None, 3) == "#3"
    assert format_score(None, -2) == "-#2"
    assert 0.49 < compute_win_probability(0, None) < 0.51
    assert compute_win_probability(None, 2) == 1.0
    assert compute_win_probability(None, -1) == 0.0
    assert len(render_ascii_eval_bar(0.5, width=20)) == 22


def test_mirrored_board_square_coordinates() -> None:
    # White orientation: a8 is top-left (0, 0), h1 is bottom-right (280, 280) on 320px board
    assert square_to_canvas_coords("a8", "white", 320) == (0.0, 0.0, 40.0, 40.0)
    assert square_to_canvas_coords("h1", "white", 320) == (280.0, 280.0, 320.0, 320.0)
    # Black orientation: flipped 180 degrees -> h1 is top-left, a8 is bottom-right
    assert square_to_canvas_coords("h1", "black", 320) == (0.0, 0.0, 40.0, 40.0)
    assert square_to_canvas_coords("a8", "black", 320) == (280.0, 280.0, 320.0, 320.0)


def test_runner_flip_player_color_and_orientation_publish_immediately(tmp_path: Path) -> None:
    from main import AssistantRunner

    cfg = AppConfig()
    cfg_path = tmp_path / "settings.json"
    published = []
    runner = AssistantRunner(cfg, published.append, config_path=cfg_path)

    # Flip player color: white -> black (auto-flips orientation too)
    runner.flip_player_color()
    assert runner.cfg.board.player_color == "black"
    assert runner.cfg.board.orientation == "black"
    assert len(published) == 1
    assert published[-1].player_color == "black"
    assert published[-1].orientation == "black"

    # Flip orientation independently: black -> white (keeps player_color=black)
    runner.flip_orientation()
    assert runner.cfg.board.orientation == "white"
    assert runner.cfg.board.player_color == "black"
    assert len(published) == 2
    assert published[-1].orientation == "white"
    assert published[-1].player_color == "black"


def test_stockfish_live_analysis_if_installed() -> None:
    try:
        find_stockfish_binary()
    except EngineNotFoundError:
        pytest.skip("Stockfish binary not installed locally")

    with StockfishEngine() as engine:
        ev = engine.analyze(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
            movetime_ms=150,
        )
        assert ev.best_move_uci is not None
        assert ev.best_move_san is not None
        assert ev.depth >= 1


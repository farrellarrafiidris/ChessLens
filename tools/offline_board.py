#!/usr/bin/env python3
"""Standalone local offline 2D chessboard for CV testing & thesis demonstrations.

Features:
- Pure local offline play (2-player click-to-move OR Play vs Local Stockfish Bot)
- Clean 2D board rendering with distinct piece silhouettes & last-move highlight
- Undo, Reset, Flip Orientation, and Theme switcher (Green / Wood / Blue)
"""

from __future__ import annotations

import argparse
import sys
import tkinter as tk
from pathlib import Path
from typing import Optional

import chess

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine import EngineNotFoundError, StockfishEngine
from src.ui import PIECE_GLYPHS

THEMES: dict[str, tuple[str, str, str, str]] = {
    # name: (light, dark, highlight_light, highlight_dark)
    "green": ("#eeeed2", "#769656", "#f6f669", "#baca2b"),
    "wood": ("#f0d9b5", "#b58863", "#f7ec74", "#dac34b"),
    "blue": ("#dee3e6", "#8ca2ad", "#b9e2f5", "#7ec4e6"),
}


class OfflineChessBoardApp:
    """Interactive offline 2D chessboard built with Tkinter + python-chess."""

    def __init__(self, board_px: int = 560, theme: str = "green") -> None:
        self.board = chess.Board()
        self.board_px = board_px
        self.orientation = "white"
        self.theme_name = theme if theme in THEMES else "green"
        self.selected_sq: Optional[chess.Square] = None
        self.vs_bot = False
        self.engine: Optional[StockfishEngine] = None

    def _ensure_engine(self) -> bool:
        if self.engine is not None:
            return True
        try:
            eng = StockfishEngine()
            eng.start()
            self.engine = eng
            return True
        except EngineNotFoundError:
            return False

    def run(self) -> None:
        root = tk.Tk()
        root.title("Offline Local Chessboard — CV Thesis Testbed")
        root.configure(bg="#181b22")
        root.resizable(False, False)

        is_aqua = root.tk.call("tk", "windowingsystem") == "aqua"
        btn_fg = "#0f172a" if is_aqua else "#f8fafc"

        container = tk.Frame(root, bg="#181b22", padx=14, pady=12)
        container.pack()

        status_var = tk.StringVar(
            value="Offline Local Board — White to move (Click a piece to move)"
        )
        bot_btn_var = tk.StringVar(value="Mode: 2-Player Local")

        tk.Label(
            container,
            textvariable=status_var,
            bg="#181b22",
            fg="#e2e8f0",
            font=("Helvetica", 11, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 8))

        canvas = tk.Canvas(
            container,
            width=self.board_px,
            height=self.board_px,
            highlightthickness=0,
            bd=0,
        )
        canvas.pack()

        ctrl = tk.Frame(container, bg="#181b22")
        ctrl.pack(fill=tk.X, pady=(10, 0))

        def redraw() -> None:
            canvas.delete("all")
            cell = self.board_px / 8.0
            light_c, dark_c, hl_light, hl_dark = THEMES[self.theme_name]

            last_sqs: set[int] = set()
            if self.board.move_stack:
                lm = self.board.peek()
                last_sqs = {lm.from_square, lm.to_square}

            legal_targets: set[int] = set()
            if self.selected_sq is not None:
                for m in self.board.legal_moves:
                    if m.from_square == self.selected_sq:
                        legal_targets.add(m.to_square)

            files = "abcdefgh"
            piece_font = ("Helvetica", int(cell * 0.68))
            coord_font = ("Helvetica", 10, "bold")

            for sr in range(8):
                for sc in range(8):
                    br = sr if self.orientation == "white" else 7 - sr
                    bc = sc if self.orientation == "white" else 7 - sc
                    sq = chess.square(bc, 7 - br)
                    is_light = (br + bc) % 2 == 0

                    if sq == self.selected_sq:
                        fill = "#facc15"
                    elif sq in last_sqs:
                        fill = hl_light if is_light else hl_dark
                    else:
                        fill = light_c if is_light else dark_c

                    x1, y1 = sc * cell, sr * cell
                    x2, y2 = x1 + cell, y1 + cell
                    canvas.create_rectangle(x1, y1, x2, y2, fill=fill, outline="")

                    coord_fg = dark_c if is_light else light_c
                    if sc == 0:
                        canvas.create_text(
                            x1 + 5,
                            y1 + 9,
                            text=str(8 - br),
                            fill=coord_fg,
                            font=coord_font,
                            anchor="w",
                        )
                    if sr == 7:
                        canvas.create_text(
                            x2 - 5,
                            y2 - 8,
                            text=files[bc],
                            fill=coord_fg,
                            font=coord_font,
                            anchor="e",
                        )

                    if sq in legal_targets:
                        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                        rad = cell * 0.14
                        canvas.create_oval(
                            cx - rad,
                            cy - rad,
                            cx + rad,
                            cy + rad,
                            fill="#334155",
                            outline="",
                        )

                    piece = self.board.piece_at(sq)
                    if piece is not None:
                        sym = piece.symbol()
                        glyph = PIECE_GLYPHS[sym]
                        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                        if piece.color == chess.WHITE:
                            for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                canvas.create_text(
                                    cx + ox,
                                    cy + oy,
                                    text=glyph,
                                    fill="#111827",
                                    font=piece_font,
                                )
                            canvas.create_text(
                                cx, cy, text=glyph, fill="#ffffff", font=piece_font
                            )
                        else:
                            canvas.create_text(
                                cx + 1,
                                cy + 1,
                                text=glyph,
                                fill="#e2e8f0",
                                font=piece_font,
                            )
                            canvas.create_text(
                                cx, cy, text=glyph, fill="#111827", font=piece_font
                            )

            if self.board.is_game_over():
                status_var.set(f"Game Over: {self.board.result()}")
            else:
                turn_txt = "White" if self.board.turn == chess.WHITE else "Black"
                chk = " (CHECK!)" if self.board.is_check() else ""
                status_var.set(f"Offline Local Board — {turn_txt} to move{chk}")

        def maybe_bot_reply() -> None:
            if not self.vs_bot or self.board.is_game_over():
                return
            if self.board.turn == chess.BLACK:
                if not self._ensure_engine():
                    status_var.set("Stockfish not found for local bot mode")
                    return
                assert self.engine is not None
                ev = self.engine.analyze(self.board.fen(), movetime_ms=200)
                if ev.best_move_uci:
                    self.board.push_uci(ev.best_move_uci)
                    redraw()

        def on_click(event) -> None:
            if self.board.is_game_over():
                return
            cell = self.board_px / 8.0
            sc = int(event.x // cell)
            sr = int(event.y // cell)
            if not (0 <= sr < 8 and 0 <= sc < 8):
                return
            br = sr if self.orientation == "white" else 7 - sr
            bc = sc if self.orientation == "white" else 7 - sc
            clicked_sq = chess.square(bc, 7 - br)

            if self.selected_sq is None:
                p = self.board.piece_at(clicked_sq)
                if p is not None and p.color == self.board.turn:
                    self.selected_sq = clicked_sq
                    redraw()
                return

            if clicked_sq == self.selected_sq:
                self.selected_sq = None
                redraw()
                return

            # Attempt legal move (auto-promote pawns to Queen)
            move = chess.Move(self.selected_sq, clicked_sq)
            if move not in self.board.legal_moves:
                promo = chess.Move(
                    self.selected_sq, clicked_sq, promotion=chess.QUEEN
                )
                if promo in self.board.legal_moves:
                    move = promo

            if move in self.board.legal_moves:
                self.board.push(move)
                self.selected_sq = None
                redraw()
                root.after(220, maybe_bot_reply)
            else:
                p = self.board.piece_at(clicked_sq)
                self.selected_sq = (
                    clicked_sq
                    if (p is not None and p.color == self.board.turn)
                    else None
                )
                redraw()

        def do_reset() -> None:
            self.board.reset()
            self.selected_sq = None
            redraw()

        def do_undo() -> None:
            if self.board.move_stack:
                self.board.pop()
                if self.vs_bot and self.board.move_stack and self.board.turn == chess.BLACK:
                    self.board.pop()
            self.selected_sq = None
            redraw()

        def do_flip() -> None:
            self.orientation = "black" if self.orientation == "white" else "white"
            redraw()

        def do_toggle_bot() -> None:
            self.vs_bot = not self.vs_bot
            bot_btn_var.set(
                "Mode: Vs Local Bot" if self.vs_bot else "Mode: 2-Player Local"
            )
            if self.vs_bot:
                root.after(200, maybe_bot_reply)

        def do_cycle_theme() -> None:
            names = list(THEMES.keys())
            idx = (names.index(self.theme_name) + 1) % len(names)
            self.theme_name = names[idx]
            redraw()

        def _btn(text_or_var, cmd, is_var: bool = False):
            kw = {
                "command": cmd,
                "bg": "#273043",
                "fg": btn_fg,
                "font": ("Helvetica", 9, "bold"),
                "padx": 8,
                "pady": 4,
                "relief": tk.FLAT,
            }
            if is_var:
                kw["textvariable"] = text_or_var
            else:
                kw["text"] = text_or_var
            return tk.Button(ctrl, **kw)

        _btn("Reset", do_reset).pack(side=tk.LEFT, padx=(0, 6))
        _btn("Undo", do_undo).pack(side=tk.LEFT, padx=(0, 6))
        _btn("Flip", do_flip).pack(side=tk.LEFT, padx=(0, 6))
        _btn("Theme", do_cycle_theme).pack(side=tk.LEFT, padx=(0, 6))
        _btn(bot_btn_var, do_toggle_bot, is_var=True).pack(side=tk.RIGHT)

        def on_close() -> None:
            if self.engine is not None:
                self.engine.close()
            root.destroy()

        canvas.bind("<Button-1>", on_click)
        root.protocol("WM_DELETE_WINDOW", on_close)
        redraw()
        root.mainloop()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Local offline 2D chessboard for CV testing & thesis demos"
    )
    parser.add_argument("--size", type=int, default=560, help="Board size in px")
    parser.add_argument(
        "--theme", choices=list(THEMES.keys()), default="green", help="Board color theme"
    )
    args = parser.parse_args()
    OfflineChessBoardApp(board_px=args.size, theme=args.theme).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


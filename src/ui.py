"""Visual output layer: Terminal dashboard and always-on-top Tkinter Mirrored Board HUD."""

from __future__ import annotations

import math
import queue
import time
from dataclasses import dataclass
from typing import Callable, Optional

import chess

from .config import UIConfig
from .engine import EngineEvaluation

# Unicode glyphs for crisp board rendering
PIECE_GLYPHS: dict[str, str] = {
    "K": "♔",
    "Q": "♕",
    "R": "♖",
    "B": "♗",
    "N": "♘",
    "P": "♙",
    "k": "♚",
    "q": "♛",
    "r": "♜",
    "b": "♝",
    "n": "♞",
    "p": "♟",
}


@dataclass
class AnalysisSnapshot:
    status: str
    fen: str = ""
    turn: str = "w"
    orientation: str = "white"
    player_color: str = "white"
    evaluation: Optional[EngineEvaluation] = None
    last_move: Optional[str] = None
    detected_grid: Optional[list[list[Optional[str]]]] = None
    total_latency_ms: float = 0.0
    confidence: float = 0.0
    paused: bool = False


def render_ascii_eval_bar(win_prob: float, width: int = 24) -> str:
    """Render a compact terminal eval bar (White left, Black right)."""
    clamped = max(0.0, min(1.0, win_prob))
    white_cells = int(round(clamped * width))
    black_cells = width - white_cells
    return f"[{'█' * white_cells}{'░' * black_cells}]"


def square_to_canvas_coords(
    sq_name: str,
    orientation: str,
    board_px: int,
) -> tuple[float, float, float, float]:
    """Convert algebraic square (e.g. 'e2') to (x1, y1, x2, y2) on a board canvas."""
    sq_idx = chess.parse_square(sq_name)
    file_idx = chess.square_file(sq_idx)  # 0=a .. 7=h
    rank_idx = chess.square_rank(sq_idx)  # 0=1 .. 7=8

    board_r = 7 - rank_idx
    board_c = file_idx
    screen_r = board_r if orientation == "white" else 7 - board_r
    screen_c = board_c if orientation == "white" else 7 - board_c

    cell = board_px / 8.0
    x1 = screen_c * cell
    y1 = screen_r * cell
    return x1, y1, x1 + cell, y1 + cell


class TerminalUI:
    """Lightweight terminal output for headless or low-overhead usage."""

    def __init__(self, show_pv: bool = True) -> None:
        self.show_pv = show_pv
        self._last_printed_key: str = ""

    def publish(self, snap: AnalysisSnapshot) -> None:
        ev = snap.evaluation
        key = f"{snap.status}|{snap.fen}|{ev.best_move_uci if ev else ''}|{snap.paused}"
        if key == self._last_printed_key:
            return
        self._last_printed_key = key

        turn_label = "White" if snap.turn == "w" else "Black"
        print("\n" + "─" * 58)
        print(
            f"Status: {snap.status} | Side: {turn_label} | View: {snap.orientation}"
        )
        if ev is not None:
            bar = render_ascii_eval_bar(ev.win_probability)
            move_str = (
                f"{ev.best_move_uci} ({ev.best_move_san})"
                if ev.best_move_uci
                else "Game Over"
            )
            print(f"Best Move : {move_str}")
            print(f"Eval      : {ev.score_display:>7}  {bar}  (d={ev.depth})")
            if self.show_pv and ev.pv_san:
                print(f"Line (PV) : {' '.join(ev.pv_san[:6])}")
            print(
                f"Latency   : {snap.total_latency_ms:.0f} ms "
                f"(engine {ev.elapsed_ms:.0f} ms) | Conf: {snap.confidence:.2f}"
            )
        if snap.fen:
            print(f"FEN       : {snap.fen}")


class HudUI:
    """Always-on-top Tkinter HUD with a live 2nd mirrored chessboard, visual best-move
    arrow, eval bar, and built-in calibration / template controls.

    Must be started on the main thread (required on macOS). Background worker
    threads push updates safely via `publish(snapshot)`.
    """

    def __init__(
        self,
        config: UIConfig,
        initial_orientation: str = "white",
        initial_player_color: str = "white",
        get_board_region: Optional[Callable[[], tuple[int, int, int, int]]] = None,
        on_calibrate: Optional[Callable[[object], None]] = None,
        on_extract_templates: Optional[Callable[[], None]] = None,
        on_flip_player_color: Optional[Callable[[], None]] = None,
        on_flip_orientation: Optional[Callable[[], None]] = None,
        on_flip_turn: Optional[Callable[[], None]] = None,
        on_toggle_pause: Optional[Callable[[], None]] = None,
        on_reset_game: Optional[Callable[[], None]] = None,
        on_close: Optional[Callable[[], None]] = None,
    ) -> None:
        self.config = config
        self._initial_orientation = initial_orientation
        self._initial_player_color = initial_player_color
        self._get_board_region = get_board_region
        self._on_calibrate = on_calibrate
        self._on_extract_templates = on_extract_templates
        self._on_flip_player_color = on_flip_player_color
        self._on_flip_orientation = on_flip_orientation
        self._on_flip_turn = on_flip_turn
        self._on_toggle_pause = on_toggle_pause
        self._on_reset_game = on_reset_game
        self._on_close = on_close
        self._queue: queue.Queue[AnalysisSnapshot] = queue.Queue(maxsize=32)

    def publish(self, snap: AnalysisSnapshot) -> None:
        try:
            self._queue.put_nowait(snap)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._queue.put_nowait(snap)

    def run(self) -> None:
        import tkinter as tk

        bg = "#14171f"
        card_bg = "#1d222e"
        fg = "#eef2f7"
        muted = "#94a3b8"
        accent = "#38bdf8"
        green = "#22c55e"
        light_sq = "#eae9d2"
        dark_sq = "#5d8252"
        last_move_light = "#f6f669"
        last_move_dark = "#baca2b"
        best_from_color = "#7dd3fc"
        best_to_color = "#34d399"

        board_px = 320
        bar_width = 24

        root = tk.Tk()
        root.title("Chess Vision — Mirrored Board & Engine Assistant")
        root.configure(bg=bg)
        root.resizable(False, False)
        if self.config.always_on_top:
            root.attributes("-topmost", True)
        try:
            root.attributes("-alpha", float(self.config.alpha))
        except tk.TclError:
            pass

        is_aqua = root.tk.call("tk", "windowingsystem") == "aqua"
        btn_fg = "#0f172a" if is_aqua else fg

        outer = tk.Frame(root, bg=bg, padx=12, pady=10)
        outer.pack(fill=tk.BOTH, expand=True)

        # Overlap warning banner (shown dynamically if HUD covers the board)
        overlap_var = tk.StringVar(value="")
        overlap_banner = tk.Label(
            outer,
            textvariable=overlap_var,
            bg="#b45309",
            fg="#fef3c7",
            font=("Helvetica", 10, "bold"),
            pady=4,
            padx=6,
            wraplength=board_px + bar_width + 10,
        )

        # Header card: Best move + Eval score
        header = tk.Frame(outer, bg=card_bg, padx=10, pady=8)
        header.pack(fill=tk.X, pady=(0, 10))

        move_title_var = tk.StringVar(value="BEST MOVE")
        move_var = tk.StringVar(value="—")
        score_var = tk.StringVar(value="0.00")
        pv_var = tk.StringVar(value="PV: —")
        meta_var = tk.StringVar(
            value=f"Playing as {self._initial_player_color.title()} • {self._initial_orientation} view"
        )
        status_var = tk.StringVar(value="Ready — Klik '1. Calibrate' lalu '2. Templates'")
        pause_btn_var = tk.StringVar(value="Pause")
        color_btn_var = tk.StringVar(
            value=(
                "Play as: ♚ Black"
                if self._initial_player_color == "black"
                else "Play as: ♔ White"
            )
        )
        view_btn_var = tk.StringVar(
            value=f"Flip View ({self._initial_orientation.title()})"
        )

        move_title_lbl = tk.Label(
            header,
            textvariable=move_title_var,
            bg=card_bg,
            fg=muted,
            font=("Helvetica", 9, "bold"),
        )
        move_title_lbl.grid(row=0, column=0, sticky="w")
        tk.Label(
            header,
            text="EVAL",
            bg=card_bg,
            fg=muted,
            font=("Helvetica", 9, "bold"),
        ).grid(row=0, column=1, sticky="e")

        move_lbl = tk.Label(
            header,
            textvariable=move_var,
            bg=card_bg,
            fg=green,
            font=("Menlo", 18, "bold"),
        )
        move_lbl.grid(row=1, column=0, sticky="w", pady=(2, 0))
        tk.Label(
            header,
            textvariable=score_var,
            bg=card_bg,
            fg=accent,
            font=("Menlo", 18, "bold"),
        ).grid(row=1, column=1, sticky="e", pady=(2, 0))

        header.columnconfigure(0, weight=1)
        header.columnconfigure(1, weight=1)

        # Middle section: Eval Bar + 2nd Mirrored 8x8 Board
        board_row = tk.Frame(outer, bg=bg)
        board_row.pack(fill=tk.X)

        eval_canvas = tk.Canvas(
            board_row,
            width=bar_width,
            height=board_px,
            bg="#262b36",
            highlightthickness=1,
            highlightbackground="#334155",
        )
        eval_canvas.pack(side=tk.LEFT, padx=(0, 10))

        black_rect = eval_canvas.create_rectangle(
            0, 0, bar_width, board_px // 2, fill="#22262e", outline=""
        )
        white_rect = eval_canvas.create_rectangle(
            0, board_px // 2, bar_width, board_px, fill="#f1f5f9", outline=""
        )
        mid_line = eval_canvas.create_line(
            0, board_px // 2, bar_width, board_px // 2, fill="#64748b"
        )

        board_canvas = tk.Canvas(
            board_row,
            width=board_px,
            height=board_px,
            bg="#1e222a",
            highlightthickness=1,
            highlightbackground="#334155",
        )
        board_canvas.pack(side=tk.LEFT)

        # Info section below board
        if self.config.show_pv:
            tk.Label(
                outer,
                textvariable=pv_var,
                bg=bg,
                fg=fg,
                font=("Menlo", 10),
                anchor="w",
                justify="left",
                wraplength=board_px + bar_width + 10,
            ).pack(fill=tk.X, pady=(8, 2))

        tk.Label(
            outer,
            textvariable=meta_var,
            bg=bg,
            fg=muted,
            font=("Helvetica", 10),
            anchor="w",
        ).pack(fill=tk.X, pady=(2, 2))

        tk.Label(
            outer,
            textvariable=status_var,
            bg=bg,
            fg="#cbd5e1",
            font=("Helvetica", 9),
            anchor="w",
            wraplength=board_px + bar_width + 10,
        ).pack(fill=tk.X, pady=(0, 8))

        def _make_btn(parent_frame, label_or_var, cmd, is_var: bool = False):
            kwargs = {
                "command": cmd,
                "bg": "#273043",
                "fg": btn_fg,
                "font": ("Helvetica", 9, "bold"),
                "padx": 7,
                "pady": 3,
                "relief": tk.FLAT,
            }
            if is_var:
                kwargs["textvariable"] = label_or_var
            else:
                kwargs["text"] = label_or_var
            return tk.Button(parent_frame, **kwargs)

        def handle_calibrate() -> None:
            if not self._on_calibrate:
                return
            # Temporarily make HUD transparent so it doesn't obstruct the screenshot
            try:
                root.attributes("-alpha", 0.0)
                root.update()
                time.sleep(0.15)
            except tk.TclError:
                pass
            try:
                self._on_calibrate(root)
            finally:
                try:
                    root.attributes("-alpha", float(self.config.alpha))
                    root.lift()
                except tk.TclError:
                    pass

        def handle_extract_templates() -> None:
            if not self._on_extract_templates:
                return
            try:
                root.attributes("-alpha", 0.0)
                root.update()
                time.sleep(0.12)
            except tk.TclError:
                pass
            try:
                self._on_extract_templates()
            finally:
                try:
                    root.attributes("-alpha", float(self.config.alpha))
                    root.lift()
                except tk.TclError:
                    pass

        # Row 1: Setup actions (2 equal buttons)
        setup_row = tk.Frame(outer, bg=bg)
        setup_row.pack(fill=tk.X, pady=(0, 5))
        if self._on_calibrate:
            _make_btn(setup_row, "1. Calibrate Grid", handle_calibrate).pack(
                side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6)
            )
        if self._on_extract_templates:
            _make_btn(
                setup_row, "2. Capture Templates", handle_extract_templates
            ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Row 2: Player Color & Board View (2 equal wide buttons — never cramped!)
        color_row = tk.Frame(outer, bg=bg)
        color_row.pack(fill=tk.X, pady=(0, 5))
        if self._on_flip_player_color:
            _make_btn(
                color_row, color_btn_var, self._on_flip_player_color, is_var=True
            ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        if self._on_flip_orientation:
            _make_btn(
                color_row, view_btn_var, self._on_flip_orientation, is_var=True
            ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Row 3: Live analysis controls (3 equal buttons)
        ctrl_row = tk.Frame(outer, bg=bg)
        ctrl_row.pack(fill=tk.X)
        if self._on_toggle_pause:
            _make_btn(
                ctrl_row, pause_btn_var, self._on_toggle_pause, is_var=True
            ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        if self._on_flip_turn:
            _make_btn(ctrl_row, "Flip Turn", self._on_flip_turn).pack(
                side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5)
            )
        if self._on_reset_game:
            _make_btn(ctrl_row, "Reset", self._on_reset_game).pack(
                side=tk.LEFT, fill=tk.X, expand=True
            )

        def update_eval_bar(win_prob: float) -> None:
            p = max(0.02, min(0.98, win_prob))
            split_y = int(round((1.0 - p) * board_px))
            eval_canvas.coords(black_rect, 0, 0, bar_width, split_y)
            eval_canvas.coords(white_rect, 0, split_y, bar_width, board_px)
            eval_canvas.coords(mid_line, 0, board_px // 2, bar_width, board_px // 2)

        def draw_arrow(
            from_sq: str,
            to_sq: str,
            orientation: str,
            is_my_turn: bool = True,
        ) -> None:
            fx1, fy1, fx2, fy2 = square_to_canvas_coords(
                from_sq, orientation, board_px
            )
            tx1, ty1, tx2, ty2 = square_to_canvas_coords(
                to_sq, orientation, board_px
            )
            cx1, cy1 = (fx1 + fx2) / 2.0, (fy1 + fy2) / 2.0
            cx2, cy2 = (tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0

            # Shorten slightly at ends so the arrow head sits cleanly on target square
            dx, dy = cx2 - cx1, cy2 - cy1
            dist = math.hypot(dx, dy)
            if dist < 1e-3:
                return
            ux, uy = dx / dist, dy / dist
            sx, sy = cx1 + ux * 6, cy1 + uy * 6
            ex, ey = cx2 - ux * 5, cy2 - uy * 5

            outer_col = "#064e3b" if is_my_turn else "#1e3a5f"
            inner_col = "#10b981" if is_my_turn else "#38bdf8"

            # Dark outline under arrow for crisp visibility over any piece
            board_canvas.create_line(
                sx,
                sy,
                ex,
                ey,
                fill=outer_col,
                width=9,
                arrow=tk.LAST,
                arrowshape=(15, 18, 8),
                capstyle=tk.ROUND,
            )
            board_canvas.create_line(
                sx,
                sy,
                ex,
                ey,
                fill=inner_col,
                width=5,
                arrow=tk.LAST,
                arrowshape=(13, 16, 6),
                capstyle=tk.ROUND,
            )

        last_board_state: dict[str, object] = {
            "fen": chess.STARTING_FEN,
            "orientation": self._initial_orientation,
            "last_move": None,
            "best_uci": None,
            "fallback_grid": None,
            "is_my_turn": True,
        }

        def draw_board(
            fen: str,
            orientation: str,
            last_move_uci: Optional[str],
            best_move_uci: Optional[str],
            fallback_grid: Optional[list[list[Optional[str]]]] = None,
            is_my_turn: bool = True,
        ) -> None:
            last_board_state["fen"] = fen
            last_board_state["orientation"] = orientation
            last_board_state["last_move"] = last_move_uci
            last_board_state["best_uci"] = best_move_uci
            last_board_state["fallback_grid"] = fallback_grid
            last_board_state["is_my_turn"] = is_my_turn

            board_canvas.delete("all")
            cell = board_px / 8.0

            last_sqs: set[str] = set()
            if last_move_uci and len(last_move_uci) >= 4:
                last_sqs = {last_move_uci[:2], last_move_uci[2:4]}

            best_from = (
                best_move_uci[:2]
                if best_move_uci and len(best_move_uci) >= 4
                else None
            )
            best_to = (
                best_move_uci[2:4]
                if best_move_uci and len(best_move_uci) >= 4
                else None
            )

            # Build 8x8 symbol grid from FEN or fallback_grid
            sym_grid: list[list[Optional[str]]] = [[None] * 8 for _ in range(8)]
            if fen:
                try:
                    b = chess.Board(fen)
                    for r in range(8):
                        for c in range(8):
                            p = b.piece_at(chess.square(c, 7 - r))
                            sym_grid[r][c] = p.symbol() if p else None
                except ValueError:
                    pass
            elif fallback_grid is not None:
                sym_grid = fallback_grid

            files = "abcdefgh"
            piece_font = ("Helvetica", int(cell * 0.68))
            coord_font = ("Helvetica", 8, "bold")

            for screen_r in range(8):
                for screen_c in range(8):
                    board_r = screen_r if orientation == "white" else 7 - screen_r
                    board_c = screen_c if orientation == "white" else 7 - screen_c
                    sq_name = f"{files[board_c]}{8 - board_r}"
                    is_light = (board_r + board_c) % 2 == 0

                    if sq_name in last_sqs:
                        fill = last_move_light if is_light else last_move_dark
                    else:
                        fill = light_sq if is_light else dark_sq

                    x1 = screen_c * cell
                    y1 = screen_r * cell
                    x2 = x1 + cell
                    y2 = y1 + cell
                    board_canvas.create_rectangle(
                        x1, y1, x2, y2, fill=fill, outline=""
                    )

                    # Subtle border highlight for recommended move squares
                    if sq_name == best_from:
                        board_canvas.create_rectangle(
                            x1 + 2,
                            y1 + 2,
                            x2 - 2,
                            y2 - 2,
                            outline=best_from_color,
                            width=2,
                        )
                    elif sq_name == best_to:
                        board_canvas.create_rectangle(
                            x1 + 2,
                            y1 + 2,
                            x2 - 2,
                            y2 - 2,
                            outline=best_to_color if is_my_turn else best_from_color,
                            width=2,
                        )

                    # Draw rank & file coordinates on edges
                    coord_fg = dark_sq if is_light else light_sq
                    if screen_c == 0:
                        board_canvas.create_text(
                            x1 + 4,
                            y1 + 7,
                            text=str(8 - board_r),
                            fill=coord_fg,
                            font=coord_font,
                            anchor="w",
                        )
                    if screen_r == 7:
                        board_canvas.create_text(
                            x2 - 4,
                            y2 - 6,
                            text=files[board_c],
                            fill=coord_fg,
                            font=coord_font,
                            anchor="e",
                        )

                    # Draw chess piece
                    sym = sym_grid[board_r][board_c]
                    if sym and sym in PIECE_GLYPHS:
                        glyph = PIECE_GLYPHS[sym]
                        cx = (x1 + x2) / 2.0
                        cy = (y1 + y2) / 2.0
                        if sym.isupper():
                            # Crisp dark outline + bright white glyph
                            for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                board_canvas.create_text(
                                    cx + ox,
                                    cy + oy,
                                    text=glyph,
                                    fill="#111827",
                                    font=piece_font,
                                )
                            board_canvas.create_text(
                                cx, cy, text=glyph, fill="#ffffff", font=piece_font
                            )
                        else:
                            board_canvas.create_text(
                                cx + 1,
                                cy + 1,
                                text=glyph,
                                fill="#e2e8f0",
                                font=piece_font,
                            )
                            board_canvas.create_text(
                                cx, cy, text=glyph, fill="#111827", font=piece_font
                            )

            if best_from and best_to:
                draw_arrow(best_from, best_to, orientation, is_my_turn=is_my_turn)

        # Render initial starting board preview immediately on startup
        draw_board(chess.STARTING_FEN, self._initial_orientation, None, None)

        def check_overlap() -> None:
            if not self._get_board_region:
                return
            bx1, by1, bx2, by2 = self._get_board_region()
            wx1 = root.winfo_rootx()
            wy1 = root.winfo_rooty()
            wx2 = wx1 + root.winfo_width()
            wy2 = wy1 + root.winfo_height()
            overlaps = not (wx2 <= bx1 or wx1 >= bx2 or wy2 <= by1 or wy1 >= by2)
            if overlaps:
                overlap_var.set(
                    "⚠ HUD menutupi papan! Geser jendela ini ke luar papan."
                )
                if not overlap_banner.winfo_ismapped():
                    overlap_banner.pack(fill=tk.X, before=header, pady=(0, 6))
            else:
                if overlap_banner.winfo_ismapped():
                    overlap_banner.pack_forget()

        def poll_queue() -> None:
            check_overlap()
            latest: Optional[AnalysisSnapshot] = None
            while True:
                try:
                    latest = self._queue.get_nowait()
                except queue.Empty:
                    break

            if latest is not None:
                pause_btn_var.set("Resume" if latest.paused else "Pause")
                color_btn_var.set(
                    "Play as: ♚ Black"
                    if latest.player_color == "black"
                    else "Play as: ♔ White"
                )
                view_btn_var.set(f"Flip View ({latest.orientation.title()})")
                status_var.set(latest.status)

                turn_color = "white" if latest.turn == "w" else "black"
                is_my_turn = turn_color == latest.player_color
                turn_txt = (
                    f"YOUR TURN ({turn_color.title()})"
                    if is_my_turn
                    else f"Opponent turn ({turn_color.title()})"
                )

                ev = latest.evaluation
                best_uci = ev.best_move_uci if ev is not None else None

                if latest.fen or latest.detected_grid is not None:
                    draw_board(
                        latest.fen,
                        latest.orientation,
                        latest.last_move,
                        best_uci,
                        fallback_grid=latest.detected_grid,
                        is_my_turn=is_my_turn,
                    )
                elif latest.orientation != last_board_state["orientation"]:
                    # Instant visual board flip even before next CV frame arrives
                    draw_board(
                        str(last_board_state["fen"]),
                        latest.orientation,
                        last_board_state["last_move"],  # type: ignore[arg-type]
                        last_board_state["best_uci"],  # type: ignore[arg-type]
                        fallback_grid=last_board_state["fallback_grid"],  # type: ignore[arg-type]
                        is_my_turn=is_my_turn,
                    )

                if ev is not None:
                    if is_my_turn:
                        move_title_var.set(f"YOUR BEST MOVE ({latest.player_color.upper()})")
                        move_title_lbl.configure(fg=green)
                        move_lbl.configure(fg=green)
                    else:
                        move_title_var.set(f"OPPONENT THREAT ({turn_color.upper()})")
                        move_title_lbl.configure(fg=accent)
                        move_lbl.configure(fg=accent)

                    if ev.best_move_uci:
                        src_sq, dst_sq = ev.best_move_uci[:2], ev.best_move_uci[2:4]
                        move_var.set(f"{src_sq} → {dst_sq} ({ev.best_move_san})")
                    else:
                        move_var.set("Game Over")
                    score_var.set(ev.score_display)
                    pv_var.set(
                        "PV: " + " ".join(ev.pv_san[:6])
                        if ev.pv_san
                        else "PV: —"
                    )
                    meta_var.set(
                        f"{turn_txt} • {latest.orientation} view • "
                        f"{latest.total_latency_ms:.0f} ms (d={ev.depth})"
                    )
                    update_eval_bar(ev.win_probability)
                else:
                    meta_var.set(f"{turn_txt} • {latest.orientation} view")

            root.after(60, poll_queue)

        def handle_close() -> None:
            if self._on_close:
                self._on_close()
            root.destroy()

        root.protocol("WM_DELETE_WINDOW", handle_close)
        root.after(60, poll_queue)
        root.mainloop()

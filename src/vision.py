"""Computer vision pipeline: 8x8 grid slicing, modular piece classification,
template extraction, FEN generation, and chess state tracking (castling & en passant).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import chess
import cv2
import numpy as np

from .config import VisionConfig

# Standard piece codes: file prefix -> FEN symbol
PIECE_TO_FEN: dict[str, str] = {
    "wP": "P",
    "wN": "N",
    "wB": "B",
    "wR": "R",
    "wQ": "Q",
    "wK": "K",
    "bP": "p",
    "bN": "n",
    "bB": "b",
    "bR": "r",
    "bQ": "q",
    "bK": "k",
}

FEN_TO_PIECE: dict[str, str] = {v: k for k, v in PIECE_TO_FEN.items()}

# Starting position mapping in standard board coordinates (row 0 = rank 8, col 0 = file a)
STARTING_GRID: list[list[Optional[str]]] = [
    ["r", "n", "b", "q", "k", "b", "n", "r"],  # Rank 8
    ["p", "p", "p", "p", "p", "p", "p", "p"],  # Rank 7
    [None] * 8,                                 # Rank 6
    [None] * 8,                                 # Rank 5
    [None] * 8,                                 # Rank 4
    [None] * 8,                                 # Rank 3
    ["P", "P", "P", "P", "P", "P", "P", "P"],  # Rank 2
    ["R", "N", "B", "Q", "K", "B", "N", "R"],  # Rank 1
]


def is_light_square(row: int, col: int) -> bool:
    """Return True if board square (row 0 = rank 8, col 0 = file a) is light.

    a8 (0, 0) is a light square; h1 (7, 7) is a light square.
    """
    return (row + col) % 2 == 0


def crop_inner_square(
    square_bgr: np.ndarray, margin_ratio: float = 0.08
) -> np.ndarray:
    """Trim outer margin of a square to remove grid borders and rank/file corner labels."""
    h, w = square_bgr.shape[:2]
    dy = int(round(h * margin_ratio))
    dx = int(round(w * margin_ratio))
    if h - 2 * dy < 8 or w - 2 * dx < 8:
        return square_bgr
    return square_bgr[dy : h - dy, dx : w - dx]


def slice_board(
    board_bgr: np.ndarray,
    orientation: Literal["white", "black"] = "white",
    inner_margin_ratio: float = 0.08,
) -> list[list[np.ndarray]]:
    """Slice a board image into an 8x8 grid ordered as standard chess coordinates.

    Output[row][col] always corresponds to:
      row 0..7 -> rank 8..1
      col 0..7 -> file a..h
    regardless of whether the screen shows White or Black at the bottom.
    """
    h, w = board_bgr.shape[:2]
    grid: list[list[np.ndarray]] = [[None] * 8 for _ in range(8)]  # type: ignore[list-item]

    for screen_r in range(8):
        y1 = int(round(screen_r * h / 8.0))
        y2 = int(round((screen_r + 1) * h / 8.0))
        for screen_c in range(8):
            x1 = int(round(screen_c * w / 8.0))
            x2 = int(round((screen_c + 1) * w / 8.0))

            raw_sq = board_bgr[y1:y2, x1:x2]
            sq = (
                crop_inner_square(raw_sq, inner_margin_ratio)
                if inner_margin_ratio > 0
                else raw_sq
            )

            if orientation == "white":
                board_r, board_c = screen_r, screen_c
            else:
                board_r, board_c = 7 - screen_r, 7 - screen_c

            grid[board_r][board_c] = sq

    return grid


def draw_grid_overlay(
    board_bgr: np.ndarray,
    orientation: Literal["white", "black"] = "white",
    detected_grid: Optional[list[list[Optional[str]]]] = None,
) -> np.ndarray:
    """Draw an 8x8 verification grid (and optional detected piece labels) on a board image."""
    vis = board_bgr.copy()
    h, w = vis.shape[:2]

    for i in range(1, 8):
        y = int(round(i * h / 8.0))
        x = int(round(i * w / 8.0))
        cv2.line(vis, (0, y), (w, y), (0, 230, 118), 1)
        cv2.line(vis, (x, 0), (x, h), (0, 230, 118), 1)

    cv2.rectangle(vis, (0, 0), (w - 1, h - 1), (0, 230, 118), 2)

    files = "abcdefgh"
    font_scale = max(0.35, min(w, h) / 1400.0)
    for screen_r in range(8):
        for screen_c in range(8):
            board_r = screen_r if orientation == "white" else 7 - screen_r
            board_c = screen_c if orientation == "white" else 7 - screen_c
            sq_name = f"{files[board_c]}{8 - board_r}"

            x1 = int(round(screen_c * w / 8.0))
            y1 = int(round(screen_r * h / 8.0))
            cv2.putText(
                vis,
                sq_name,
                (x1 + 4, y1 + int(16 * max(1.0, font_scale * 2))),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 200, 255),
                1,
                cv2.LINE_AA,
            )

            if detected_grid is not None:
                piece = detected_grid[board_r][board_c]
                if piece is not None:
                    cx = int(round((screen_c + 0.5) * w / 8.0)) - 8
                    cy = int(round((screen_r + 0.6) * h / 8.0))
                    color = (255, 255, 255) if piece.isupper() else (0, 140, 255)
                    cv2.putText(
                        vis,
                        piece,
                        (cx, cy),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale * 1.8,
                        (0, 0, 0),
                        3,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        vis,
                        piece,
                        (cx, cy),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale * 1.8,
                        color,
                        1,
                        cv2.LINE_AA,
                    )
    return vis


def _compute_edge_map(gray: np.ndarray) -> np.ndarray:
    """Compute normalized gradient magnitude map (background-color invariant)."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    max_val = float(np.max(mag))
    if max_val > 1e-5:
        mag = (mag / max_val) * 255.0
    return mag.astype(np.uint8)


class PieceClassifier(ABC):
    """Modular base interface for chess square classification (Template Matching, CNN, etc.)."""

    @abstractmethod
    def classify_square(
        self, square_bgr: np.ndarray, light_square: bool
    ) -> tuple[Optional[str], float]:
        """Classify a single square image.

        Returns:
            (fen_symbol_or_None, confidence_score)
        """

    def classify_board(
        self, squares: list[list[np.ndarray]]
    ) -> tuple[list[list[Optional[str]]], float]:
        """Classify all 64 squares. Returns (8x8 FEN symbol grid, mean confidence)."""
        result: list[list[Optional[str]]] = [[None] * 8 for _ in range(8)]
        confidences: list[float] = []
        for r in range(8):
            for c in range(8):
                sym, conf = self.classify_square(
                    squares[r][c], is_light_square(r, c)
                )
                result[r][c] = sym
                confidences.append(conf)
        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        return result, mean_conf


@dataclass
class _TemplateEntry:
    fen_symbol: Optional[str]  # None for empty square templates
    square_tone: Optional[Literal["light", "dark"]]
    gray_tpl: np.ndarray      # Smaller core crop (sliding template)
    edges_tpl: np.ndarray     # Smaller core crop of edge map
    gray_full: np.ndarray     # Full core crop for empty-square MAD check
    core_median: float


class TemplatePieceClassifier(PieceClassifier):
    """Shift-tolerant template-matching classifier combining sliding-window
    edge-map NCC, grayscale NCC, and piece-core luminance similarity.

    Matching a smaller center-cropped template inside a larger search window
    makes classification resilient to ±10-15 px manual calibration offsets,
    while edge+luminance blending stays invariant to square highlights and
    opposite square tones.
    """

    def __init__(
        self,
        templates_dir: Path,
        config: Optional[VisionConfig] = None,
    ) -> None:
        self.templates_dir = Path(templates_dir)
        self.config = config or VisionConfig()
        self.size = int(self.config.template_size)
        self._templates: list[_TemplateEntry] = []
        self.load_templates()

    @property
    def has_templates(self) -> bool:
        return any(t.fen_symbol is not None for t in self._templates)

    def _prepare(
        self, img_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(
            gray, (self.size, self.size), interpolation=cv2.INTER_AREA
        )
        # Search window: trim outer ~5% (removes border lines)
        search_pad = max(2, int(round(self.size * 0.05)))
        search_gray = resized[
            search_pad : self.size - search_pad,
            search_pad : self.size - search_pad,
        ]
        search_edges = _compute_edge_map(search_gray)

        # Template crop: trim outer ~16% -> gives ±11% sliding shift tolerance
        tpl_pad = max(search_pad + 3, int(round(self.size * 0.16)))
        tpl_gray = resized[
            tpl_pad : self.size - tpl_pad,
            tpl_pad : self.size - tpl_pad,
        ]
        tpl_edges = _compute_edge_map(tpl_gray)

        # Inner 40%x40% core captures the piece body luminance (background-independent)
        inner_pad = max(4, int(self.size * 0.30))
        inner = resized[
            inner_pad : self.size - inner_pad, inner_pad : self.size - inner_pad
        ]
        core_median = float(np.median(inner))
        return search_gray, search_edges, tpl_gray, tpl_edges, core_median

    def load_templates(self) -> int:
        self._templates.clear()
        if not self.templates_dir.exists():
            return 0

        for path in sorted(self.templates_dir.glob("*.png")):
            stem = path.stem  # e.g. "wP", "wP_light", "empty_dark"
            tone: Optional[Literal["light", "dark"]] = None
            base = stem
            if stem.endswith("_light"):
                tone = "light"
                base = stem[:-6]
            elif stem.endswith("_dark"):
                tone = "dark"
                base = stem[:-5]

            if base == "empty":
                fen_sym: Optional[str] = None
            elif base in PIECE_TO_FEN:
                fen_sym = PIECE_TO_FEN[base]
            else:
                continue

            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            search_gray, _, tpl_gray, tpl_edges, core_median = self._prepare(img)
            self._templates.append(
                _TemplateEntry(
                    fen_symbol=fen_sym,
                    square_tone=tone,
                    gray_tpl=tpl_gray,
                    edges_tpl=tpl_edges,
                    gray_full=search_gray,
                    core_median=core_median,
                )
            )
        return len(self._templates)

    @staticmethod
    def _ncc_max(search: np.ndarray, tpl: np.ndarray) -> float:
        """Peak normalized cross-correlation sliding `tpl` inside `search`."""
        if float(np.std(search)) < 1e-3 or float(np.std(tpl)) < 1e-3:
            return 0.0
        res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
        val = float(np.max(res))
        if np.isnan(val) or np.isinf(val):
            return 0.0
        return val

    def _is_visually_empty(
        self,
        search_gray: np.ndarray,
        tpl_gray: np.ndarray,
        expected_tone: Literal["light", "dark"],
    ) -> bool:
        """Fast center-variance check plus optional L1 similarity to empty square templates."""
        if float(np.std(tpl_gray)) < self.config.empty_variance_threshold:
            return True

        # Also handle textured/wood-grain boards if empty square templates were extracted
        for tpl in self._templates:
            if tpl.fen_symbol is not None:
                continue
            if tpl.square_tone is not None and tpl.square_tone != expected_tone:
                continue
            mad = float(np.mean(cv2.absdiff(tpl_gray, tpl.gray_tpl)))
            if mad < 8.0:
                return True
        return False

    def classify_square(
        self, square_bgr: np.ndarray, light_square: bool
    ) -> tuple[Optional[str], float]:
        search_gray, search_edges, tpl_gray, _, core_median = self._prepare(
            square_bgr
        )
        expected_tone: Literal["light", "dark"] = (
            "light" if light_square else "dark"
        )

        if self._is_visually_empty(search_gray, tpl_gray, expected_tone):
            return None, 1.0

        piece_templates = [t for t in self._templates if t.fen_symbol is not None]
        if not piece_templates:
            return None, 0.0

        best_symbol: Optional[str] = None
        best_score = -1.0

        for tpl in piece_templates:
            gray_score = self._ncc_max(search_gray, tpl.gray_tpl)
            core_sim = 1.0 - abs(core_median - tpl.core_median) / 255.0

            if self.config.use_edge_matching:
                edge_score = self._ncc_max(search_edges, tpl.edges_tpl)
                if tpl.square_tone == expected_tone:
                    score = (
                        0.45 * edge_score + 0.35 * gray_score + 0.20 * core_sim
                    )
                else:
                    # Background-invariant weighting for highlights & opposite tones
                    score = (
                        0.60 * edge_score + 0.15 * gray_score + 0.25 * core_sim
                    )
            else:
                score = 0.75 * gray_score + 0.25 * core_sim
                if tpl.square_tone is not None and tpl.square_tone != expected_tone:
                    score -= 0.05

            if score > best_score:
                best_score = score
                best_symbol = tpl.fen_symbol

        if best_symbol is None or best_score < self.config.match_threshold:
            return None, max(0.0, best_score)
        return best_symbol, best_score


def extract_templates_from_starting_position(
    board_bgr: np.ndarray,
    output_dir: Path,
    orientation: Literal["white", "black"] = "white",
    inner_margin_ratio: float = 0.08,
    template_size: int = 64,
) -> list[Path]:
    """Automatically slice & save templates for all 12 piece types and empty squares
    from a screenshot of the standard chess starting position.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    squares = slice_board(board_bgr, orientation, inner_margin_ratio)

    saved: list[Path] = []
    seen_keys: set[str] = set()

    for r in range(8):
        for c in range(8):
            sym = STARTING_GRID[r][c]
            tone = "light" if is_light_square(r, c) else "dark"
            base = "empty" if sym is None else FEN_TO_PIECE[sym]
            key = f"{base}_{tone}"
            if key in seen_keys:
                continue
            seen_keys.add(key)

            sq_resized = cv2.resize(
                squares[r][c],
                (template_size, template_size),
                interpolation=cv2.INTER_AREA,
            )
            out_path = output_dir / f"{key}.png"
            cv2.imwrite(str(out_path), sq_resized)
            saved.append(out_path)

    return saved


def grid_to_placement_fen(grid: list[list[Optional[str]]]) -> str:
    """Convert an 8x8 FEN symbol grid (row 0 = rank 8) to the piece-placement FEN field."""
    ranks: list[str] = []
    for r in range(8):
        empty_run = 0
        parts: list[str] = []
        for c in range(8):
            sym = grid[r][c]
            if sym is None:
                empty_run += 1
            else:
                if empty_run > 0:
                    parts.append(str(empty_run))
                    empty_run = 0
                parts.append(sym)
        if empty_run > 0:
            parts.append(str(empty_run))
        ranks.append("".join(parts))
    return "/".join(ranks)


def validate_placement_grid(grid: list[list[Optional[str]]]) -> tuple[bool, str]:
    """Basic chess validity checks before building FEN or querying engine."""
    if len(grid) != 8 or any(len(row) != 8 for row in grid):
        return False, "Grid must be 8x8"

    white_kings = 0
    black_kings = 0
    white_pieces = 0
    black_pieces = 0

    for r in range(8):
        for c in range(8):
            sym = grid[r][c]
            if sym is None:
                continue
            if sym not in FEN_TO_PIECE:
                return False, f"Invalid piece symbol: {sym}"
            if sym == "K":
                white_kings += 1
            elif sym == "k":
                black_kings += 1
            if sym in ("P", "p") and r in (0, 7):
                return False, "Pawn detected on rank 1 or 8"
            if sym.isupper():
                white_pieces += 1
            else:
                black_pieces += 1

    if white_kings != 1 or black_kings != 1:
        return (
            False,
            f"Expected 1 White King & 1 Black King, found W={white_kings}, B={black_kings}",
        )
    if white_pieces > 16 or black_pieces > 16:
        return (
            False,
            f"Too many pieces detected (W={white_pieces}, B={black_pieces})",
        )
    return True, "ok"


def _infer_castling_from_placement(board: chess.Board) -> str:
    """Infer possible castling rights purely from King & Rook home positions."""
    rights = []
    if board.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE):
        if board.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE):
            rights.append("K")
        if board.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE):
            rights.append("Q")
    if board.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK):
        if board.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK):
            rights.append("k")
        if board.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK):
            rights.append("q")
    return "".join(rights) or "-"


@dataclass
class TrackedState:
    fen: str
    placement_fen: str
    last_move_uci: Optional[str]
    valid: bool
    message: str
    synced_via_move: bool = False


class BoardStateTracker:
    """Tracks full chess state (side to move, castling rights, en passant) across frames."""

    def __init__(self) -> None:
        self.board: Optional[chess.Board] = None
        self._last_placement: Optional[str] = None

    def reset(self) -> None:
        self.board = None
        self._last_placement = None

    def flip_turn(self) -> Optional[str]:
        """Manually toggle side to move (useful when analyzing arbitrary setups)."""
        if self.board is None:
            return None
        self.board.turn = not self.board.turn
        self.board.ep_square = None
        return self.board.fen()

    def _infer_side_moved(
        self, prev_placement: str, new_placement: str
    ) -> Optional[chess.Color]:
        """Heuristic: detect which color's piece left a square between two placements."""
        prev_b = chess.Board()
        prev_b.set_board_fen(prev_placement)
        new_b = chess.Board()
        new_b.set_board_fen(new_placement)

        white_left = 0
        black_left = 0
        for sq in chess.SQUARES:
            p_old = prev_b.piece_at(sq)
            p_new = new_b.piece_at(sq)
            if p_old != p_new and p_old is not None and p_new is None:
                if p_old.color == chess.WHITE:
                    white_left += 1
                else:
                    black_left += 1

        if white_left > 0 and black_left == 0:
            return chess.WHITE
        if black_left > 0 and white_left == 0:
            return chess.BLACK
        return None

    def update_from_grid(self, grid: list[list[Optional[str]]]) -> TrackedState:
        valid, msg = validate_placement_grid(grid)
        placement = grid_to_placement_fen(grid)
        if not valid:
            return TrackedState(
                fen="",
                placement_fen=placement,
                last_move_uci=None,
                valid=False,
                message=msg,
            )

        # Standard starting position resets full state cleanly
        if placement == chess.STARTING_BOARD_FEN:
            self.board = chess.Board()
            self._last_placement = placement
            return TrackedState(
                fen=self.board.fen(),
                placement_fen=placement,
                last_move_uci=None,
                valid=True,
                message="Starting position detected",
                synced_via_move=True,
            )

        # No change from previous valid placement
        if self.board is not None and placement == self._last_placement:
            return TrackedState(
                fen=self.board.fen(),
                placement_fen=placement,
                last_move_uci=None,
                valid=True,
                message="Unchanged",
                synced_via_move=True,
            )

        # Try 1-ply legal move match from current tracked board
        if self.board is not None:
            for move in self.board.legal_moves:
                self.board.push(move)
                if self.board.board_fen() == placement:
                    self._last_placement = placement
                    return TrackedState(
                        fen=self.board.fen(),
                        placement_fen=placement,
                        last_move_uci=move.uci(),
                        valid=True,
                        message=f"Move detected: {move.uci()}",
                        synced_via_move=True,
                    )
                self.board.pop()

            # Try 2-ply legal move match (e.g., player moved and opponent replied fast)
            for m1 in self.board.legal_moves:
                self.board.push(m1)
                for m2 in self.board.legal_moves:
                    self.board.push(m2)
                    if self.board.board_fen() == placement:
                        self._last_placement = placement
                        return TrackedState(
                            fen=self.board.fen(),
                            placement_fen=placement,
                            last_move_uci=m2.uci(),
                            valid=True,
                            message=f"2-ply move detected: {m1.uci()} {m2.uci()}",
                            synced_via_move=True,
                        )
                    self.board.pop()
                self.board.pop()

        # Fallback: arbitrary position / out-of-sync recovery
        new_board = chess.Board()
        new_board.set_board_fen(placement)

        if self._last_placement is not None:
            moved_color = self._infer_side_moved(self._last_placement, placement)
            if moved_color is not None:
                new_board.turn = not moved_color
            elif self.board is not None:
                new_board.turn = not self.board.turn
        else:
            new_board.turn = chess.WHITE

        castling = _infer_castling_from_placement(new_board)
        new_board.set_castling_fen(castling)
        new_board.ep_square = None

        # Ensure opponent king is not left in check (if so, flip turn!)
        if new_board.was_into_check():
            new_board.turn = not new_board.turn

        self.board = new_board
        self._last_placement = placement
        return TrackedState(
            fen=self.board.fen(),
            placement_fen=placement,
            last_move_uci=None,
            valid=True,
            message="Position synced (direct placement)",
            synced_via_move=False,
        )


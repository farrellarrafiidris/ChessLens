"""Screen capture, frame diffing, and interactive board calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import mss
import numpy as np

from .config import BoardConfig, CaptureConfig


@dataclass
class FrameDiffResult:
    changed: bool
    ready_to_analyze: bool
    diff_score: float


class FrameDiffer:
    """Detects board visual changes while debouncing mid-drag/animation frames.

    Workflow:
    - Idle frames have `diff_score < diff_threshold` -> low CPU, no analysis.
    - When a change happens, marks board as dirty and counts consecutive stable
      frames (`stability_frames`) before signaling `ready_to_analyze=True`.
    """

    def __init__(
        self,
        diff_threshold: float = 6.0,
        stability_frames: int = 2,
        compare_size: int = 128,
    ) -> None:
        self.diff_threshold = diff_threshold
        self.stability_frames = max(1, stability_frames)
        # Ensure compare_size is divisible by 8 for exact 8x8 square block diffing
        self.compare_size = max(64, (compare_size // 8) * 8)
        self._prev_frame: Optional[np.ndarray] = None
        self._last_analyzed_frame: Optional[np.ndarray] = None
        self._pending_change: bool = False
        self._stable_count: int = 0

    def reset(self) -> None:
        self._prev_frame = None
        self._last_analyzed_frame = None
        self._pending_change = False
        self._stable_count = 0

    def _preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.resize(
            gray,
            (self.compare_size, self.compare_size),
            interpolation=cv2.INTER_AREA,
        )

    def _max_square_diff(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute the maximum mean absolute diff across the 8x8 board squares.

        Using per-square max diff makes even a single pawn move produce a strong
        signal (~15-60) while remaining near 0 when the board is idle.
        """
        diff = cv2.absdiff(a, b)
        block = self.compare_size // 8
        blocks = diff.reshape(8, block, 8, block)
        return float(blocks.mean(axis=(1, 3)).max())

    def update(self, frame_bgr: np.ndarray) -> FrameDiffResult:
        small = self._preprocess(frame_bgr)

        # First frame is always analyzed once
        if self._prev_frame is None:
            self._prev_frame = small
            self._last_analyzed_frame = small
            return FrameDiffResult(
                changed=True, ready_to_analyze=True, diff_score=255.0
            )

        frame_diff = self._max_square_diff(small, self._prev_frame)
        self._prev_frame = small

        if frame_diff >= self.diff_threshold:
            # Visual motion/change in progress
            self._pending_change = True
            self._stable_count = 0
            return FrameDiffResult(
                changed=True, ready_to_analyze=False, diff_score=frame_diff
            )

        if self._pending_change:
            self._stable_count += 1
            if self._stable_count >= self.stability_frames:
                # Confirm the stabilized board actually differs from last analyzed state
                assert self._last_analyzed_frame is not None
                net_diff = self._max_square_diff(small, self._last_analyzed_frame)
                self._pending_change = False
                self._stable_count = 0
                if net_diff >= self.diff_threshold * 0.6:
                    self._last_analyzed_frame = small
                    return FrameDiffResult(
                        changed=True,
                        ready_to_analyze=True,
                        diff_score=net_diff,
                    )

        return FrameDiffResult(
            changed=False, ready_to_analyze=False, diff_score=frame_diff
        )


def _open_mss():
    """Create an mss screen capture context without deprecation warnings."""
    cls = getattr(mss, "MSS", mss.mss)
    return cls()


class ScreenCapturer:
    """Fast cross-platform screen capture wrapper around mss."""

    def __init__(self, board_cfg: BoardConfig) -> None:
        self.board_cfg = board_cfg
        self._sct = _open_mss()

    def close(self) -> None:
        self._sct.close()

    def __enter__(self) -> "ScreenCapturer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def list_monitors(self) -> list[dict[str, int]]:
        return list(self._sct.monitors)

    def capture_monitor(self, monitor_index: Optional[int] = None) -> tuple[np.ndarray, dict[str, int]]:
        idx = (
            monitor_index
            if monitor_index is not None
            else self.board_cfg.monitor_index
        )
        monitors = self._sct.monitors
        if idx < 0 or idx >= len(monitors):
            idx = 1 if len(monitors) > 1 else 0
        mon = monitors[idx]
        raw = self._sct.grab(mon)
        bgr = cv2.cvtColor(np.array(raw), cv2.COLOR_BGRA2BGR)
        return bgr, mon

    def capture_board(self) -> np.ndarray:
        """Capture the calibrated board region as a BGR numpy array."""
        region = self.board_cfg.to_mss_region()
        raw = self._sct.grab(region)
        return cv2.cvtColor(np.array(raw), cv2.COLOR_BGRA2BGR)


def calibrate_board_interactive(
    monitor_index: int = 1,
    orientation: str = "white",
    parent=None,
) -> Optional[BoardConfig]:
    """Launch a Tkinter drag-selection window over a live monitor screenshot.

    Can run standalone (`parent=None`) or as a modal Toplevel inside an existing Tk app.
    Returns a new BoardConfig with logical mss coordinates, or None if cancelled.
    """
    import tkinter as tk
    from PIL import Image, ImageTk

    with _open_mss() as sct:
        monitors = sct.monitors
        if monitor_index < 0 or monitor_index >= len(monitors):
            monitor_index = 1 if len(monitors) > 1 else 0
        mon = monitors[monitor_index]
        raw = sct.grab(mon)
        rgb = cv2.cvtColor(np.array(raw), cv2.COLOR_BGRA2RGB)

    img_h, img_w = rgb.shape[:2]
    mon_left = mon["left"]
    mon_top = mon["top"]
    mon_w = mon["width"]
    mon_h = mon["height"]

    win = tk.Toplevel(parent) if parent is not None else tk.Tk()
    win.title(
        "Chess Board Calibration — Drag exact 8x8 board (Enter to confirm, Esc to cancel)"
    )
    win.attributes("-topmost", True)

    # Fit screenshot nicely inside 88% of screen dimensions
    max_w = int(win.winfo_screenwidth() * 0.88)
    max_h = int(win.winfo_screenheight() * 0.82)
    scale = min(max_w / img_w, max_h / img_h, 1.0)
    disp_w = max(1, int(img_w * scale))
    disp_h = max(1, int(img_h * scale))

    pil_img = Image.fromarray(rgb).resize(
        (disp_w, disp_h), Image.Resampling.LANCZOS
    )
    tk_img = ImageTk.PhotoImage(pil_img, master=win)

    info_var = tk.StringVar(
        master=win,
        value="Drag TEPAT di tepi dalam papan 8x8 (pojok a8 sampai h1). Tekan ENTER untuk simpan, ESC batal.",
    )
    header = tk.Label(
        win,
        textvariable=info_var,
        bg="#1e222a",
        fg="#f0f4f8",
        font=("Helvetica", 12, "bold"),
        pady=6,
    )
    header.pack(fill=tk.X)

    canvas = tk.Canvas(
        win, width=disp_w, height=disp_h, cursor="crosshair", highlightthickness=0
    )
    canvas.pack()
    canvas.create_image(0, 0, anchor=tk.NW, image=tk_img)
    canvas._tk_img_ref = tk_img  # type: ignore[attr-defined]

    state: dict[str, object] = {
        "start": None,
        "end": None,
        "rect_id": None,
        "grid_ids": [],
        "confirmed": False,
    }

    def draw_selection_and_grid(x0: int, y0: int, x1: int, y1: int) -> None:
        if state["rect_id"] is not None:
            canvas.delete(state["rect_id"])
        for gid in state["grid_ids"]:
            canvas.delete(gid)
        state["grid_ids"] = []

        lx, rx = sorted((x0, x1))
        ty, by = sorted((y0, y1))
        state["rect_id"] = canvas.create_rectangle(
            lx, ty, rx, by, outline="#00e676", width=2
        )
        w = rx - lx
        h = by - ty
        if w > 32 and h > 32:
            for i in range(1, 8):
                gx = lx + w * i / 8.0
                gy = ty + h * i / 8.0
                state["grid_ids"].append(
                    canvas.create_line(gx, ty, gx, by, fill="#00e676", dash=(3, 3))
                )
                state["grid_ids"].append(
                    canvas.create_line(lx, gy, rx, gy, fill="#00e676", dash=(3, 3))
                )
            info_var.set(
                f"Selection: {int(w / disp_w * mon_w)}x{int(h / disp_h * mon_h)} px — "
                "Pastikan garis hijau pas di tiap kotak. ENTER simpan, ESC batal."
            )

    def on_press(event) -> None:
        state["start"] = (event.x, event.y)
        state["end"] = (event.x, event.y)

    def on_drag(event) -> None:
        if state["start"] is None:
            return
        x0, y0 = state["start"]
        state["end"] = (event.x, event.y)
        draw_selection_and_grid(x0, y0, event.x, event.y)

    def on_confirm(_event=None) -> None:
        if state["start"] and state["end"]:
            x0, y0 = state["start"]
            x1, y1 = state["end"]
            if abs(x1 - x0) > 20 and abs(y1 - y0) > 20:
                state["confirmed"] = True
                win.destroy()

    def on_cancel(_event=None) -> None:
        state["confirmed"] = False
        win.destroy()

    btn_frame = tk.Frame(win, bg="#1e222a", pady=6)
    btn_frame.pack(fill=tk.X)
    tk.Button(
        btn_frame,
        text="Confirm Selection (Enter)",
        command=on_confirm,
        bg="#2e7d32",
        fg="#0f172a" if win.tk.call("tk", "windowingsystem") == "aqua" else "white",
        padx=12,
    ).pack(side=tk.RIGHT, padx=8)
    tk.Button(
        btn_frame,
        text="Cancel (Esc)",
        command=on_cancel,
        bg="#546e7a",
        fg="#0f172a" if win.tk.call("tk", "windowingsystem") == "aqua" else "white",
        padx=12,
    ).pack(side=tk.RIGHT, padx=4)

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    win.bind("<Return>", on_confirm)
    win.bind("<Escape>", on_cancel)
    win.focus_force()

    if parent is not None:
        win.grab_set()
        parent.wait_window(win)
    else:
        win.mainloop()

    if not state["confirmed"] or not state["start"] or not state["end"]:
        return None

    x0, y0 = state["start"]
    x1, y1 = state["end"]
    lx, rx = sorted((x0, x1))
    ty, by = sorted((y0, y1))

    # Map display coordinates back to logical mss coordinates
    logical_x1 = mon_left + int(round(lx / disp_w * mon_w))
    logical_y1 = mon_top + int(round(ty / disp_h * mon_h))
    logical_x2 = mon_left + int(round(rx / disp_w * mon_w))
    logical_y2 = mon_top + int(round(by / disp_h * mon_h))

    return BoardConfig(
        x1=logical_x1,
        y1=logical_y1,
        x2=logical_x2,
        y2=logical_y2,
        orientation="black" if orientation == "black" else "white",
        monitor_index=monitor_index,
    )


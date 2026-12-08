#!/usr/bin/env python3
"""Entry point & orchestration loop for Local Chess Vision & Analysis Assistant."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2

from src.capture import (
    FrameDiffer,
    ScreenCapturer,
    calibrate_board_interactive,
)
from src.config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    AppConfig,
    load_config,
    save_config,
)
from src.engine import EngineNotFoundError, StockfishEngine
from src.ui import AnalysisSnapshot, HudUI, TerminalUI
from src.vision import (
    BoardStateTracker,
    TemplatePieceClassifier,
    draw_grid_overlay,
    extract_templates_from_starting_position,
    slice_board,
)


def cmd_test_fen(cfg: AppConfig, fen: str) -> int:
    """Phase 1 test: send a FEN directly to local Stockfish and print evaluation."""
    try:
        with StockfishEngine(cfg.engine) as engine:
            ev = engine.analyze(fen)
    except EngineNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(f"Engine    : {engine.binary_path}")
    print(f"FEN       : {ev.fen}")
    print(f"Best Move : {ev.best_move_uci} ({ev.best_move_san})")
    print(f"Eval      : {ev.score_display} (win prob White: {ev.win_probability:.1%})")
    print(f"Depth     : {ev.depth}")
    print(f"PV        : {' '.join(ev.pv_san)}")
    print(f"Latency   : {ev.elapsed_ms:.1f} ms")
    return 0


def cmd_calibrate(
    cfg: AppConfig,
    config_path: Path,
    coords: Optional[list[int]] = None,
    orientation: Optional[str] = None,
    monitor_index: Optional[int] = None,
) -> int:
    """Phase 2: calibrate board coordinates interactively or manually, and save debug_grid.png."""
    orient = orientation or cfg.board.orientation
    mon_idx = (
        monitor_index if monitor_index is not None else cfg.board.monitor_index
    )

    if coords is not None:
        x1, y1, x2, y2 = coords
        cfg.board.x1, cfg.board.y1 = min(x1, x2), min(y1, y2)
        cfg.board.x2, cfg.board.y2 = max(x1, x2), max(y1, y2)
        cfg.board.orientation = "black" if orient == "black" else "white"
        cfg.board.monitor_index = mon_idx
    else:
        print("Opening interactive calibration window...")
        new_board = calibrate_board_interactive(
            monitor_index=mon_idx, orientation=orient
        )
        if new_board is None:
            print("Calibration cancelled.")
            return 1
        new_board.inner_margin_ratio = cfg.board.inner_margin_ratio
        cfg.board = new_board

    save_config(cfg, config_path)
    print(
        f"Saved board calibration to {config_path}: "
        f"({cfg.board.x1}, {cfg.board.y1}) -> ({cfg.board.x2}, {cfg.board.y2}), "
        f"orientation={cfg.board.orientation}"
    )

    with ScreenCapturer(cfg.board) as cap:
        frame = cap.capture_board()
    overlay = draw_grid_overlay(frame, cfg.board.orientation)
    out_path = PROJECT_ROOT / "debug_grid.png"
    cv2.imwrite(str(out_path), overlay)
    print(f"Saved 8x8 verification overlay to: {out_path}")
    return 0


def cmd_extract_templates(cfg: AppConfig) -> int:
    """Phase 3 helper: capture starting board and extract all 12 piece templates + empty squares."""
    with ScreenCapturer(cfg.board) as cap:
        frame = cap.capture_board()

    out_dir = cfg.vision.resolved_templates_dir()
    saved = extract_templates_from_starting_position(
        board_bgr=frame,
        output_dir=out_dir,
        orientation=cfg.board.orientation,
        inner_margin_ratio=cfg.board.inner_margin_ratio,
        template_size=cfg.vision.template_size,
    )
    print(f"Extracted {len(saved)} templates to {out_dir}:")
    for p in saved:
        print(f"  - {p.name}")

    overlay = draw_grid_overlay(frame, cfg.board.orientation)
    debug_path = PROJECT_ROOT / "debug_grid.png"
    cv2.imwrite(str(debug_path), overlay)
    print(f"Check {debug_path} to verify square alignment.")
    return 0


def cmd_verify_grid(cfg: AppConfig) -> int:
    """Capture current board, classify all 64 squares, and save labeled debug_grid.png."""
    with ScreenCapturer(cfg.board) as cap:
        frame = cap.capture_board()

    squares = slice_board(
        frame, cfg.board.orientation, cfg.board.inner_margin_ratio
    )
    classifier = TemplatePieceClassifier(
        cfg.vision.resolved_templates_dir(), cfg.vision
    )
    detected_grid = None
    if classifier.has_templates:
        detected_grid, conf = classifier.classify_board(squares)
        tracker = BoardStateTracker()
        state = tracker.update_from_grid(detected_grid)
        print(f"Mean confidence : {conf:.3f}")
        print(f"Valid position  : {state.valid} ({state.message})")
        print(f"Placement FEN   : {state.placement_fen}")
        if state.valid:
            print(f"Full FEN        : {state.fen}")
    else:
        print(
            "No piece templates found yet. Run --extract-templates from the starting position."
        )

    overlay = draw_grid_overlay(frame, cfg.board.orientation, detected_grid)
    out_path = PROJECT_ROOT / "debug_grid.png"
    cv2.imwrite(str(out_path), overlay)
    print(f"Saved verification image to: {out_path}")
    return 0


class AssistantRunner:
    """Coordinates capture loop, CV classification, state tracking, and Stockfish."""

    def __init__(
        self,
        cfg: AppConfig,
        publish_fn,
        config_path: Path = DEFAULT_CONFIG_PATH,
    ) -> None:
        self.cfg = cfg
        self.config_path = config_path
        self.publish = publish_fn
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.paused = False
        self.force_reanalyze = threading.Event()

        self.tracker = BoardStateTracker()
        self.differ = FrameDiffer(
            diff_threshold=cfg.capture.diff_threshold,
            stability_frames=cfg.capture.stability_frames,
        )
        self.classifier = TemplatePieceClassifier(
            cfg.vision.resolved_templates_dir(), cfg.vision
        )
        self._last_fen_analyzed: Optional[str] = None

    def calibrate_from_gui(self, parent_window) -> None:
        """Run interactive drag-calibration modal from the HUD main thread."""
        with self.lock:
            was_paused = self.paused
            self.paused = True
            mon_idx = self.cfg.board.monitor_index
            orient = self.cfg.board.orientation

        try:
            new_board = calibrate_board_interactive(
                monitor_index=mon_idx,
                orientation=orient,
                parent=parent_window,
            )
            if new_board is not None:
                with self.lock:
                    new_board.inner_margin_ratio = self.cfg.board.inner_margin_ratio
                    new_board.player_color = self.cfg.board.player_color
                    self.cfg.board = new_board
                    self.differ.reset()
                    self.tracker.reset()
                    self._last_fen_analyzed = None
                    player_color = self.cfg.board.player_color
                save_config(self.cfg, self.config_path)

                with ScreenCapturer(new_board) as cap:
                    frame = cap.capture_board()
                overlay = draw_grid_overlay(frame, new_board.orientation)
                cv2.imwrite(str(PROJECT_ROOT / "debug_grid.png"), overlay)

                status_msg = (
                    f"Grid saved ({new_board.width}x{new_board.height}). "
                    + (
                        "Watching board..."
                        if self.classifier.has_templates
                        else "Klik '2. Capture Templates' pada posisi awal."
                    )
                )
                self.publish(
                    AnalysisSnapshot(
                        status=status_msg,
                        orientation=new_board.orientation,
                        player_color=player_color,
                        paused=was_paused,
                    )
                )
                self.force_reanalyze.set()
        finally:
            with self.lock:
                self.paused = was_paused

    def extract_templates_from_gui(self) -> None:
        """Capture starting position from the calibrated region and reload classifier."""
        with self.lock:
            board_cfg = self.cfg.board
            out_dir = self.cfg.vision.resolved_templates_dir()
            tpl_size = self.cfg.vision.template_size

        with ScreenCapturer(board_cfg) as cap:
            frame = cap.capture_board()

        saved = extract_templates_from_starting_position(
            board_bgr=frame,
            output_dir=out_dir,
            orientation=board_cfg.orientation,
            inner_margin_ratio=board_cfg.inner_margin_ratio,
            template_size=tpl_size,
        )
        overlay = draw_grid_overlay(frame, board_cfg.orientation)
        cv2.imwrite(str(PROJECT_ROOT / "debug_grid.png"), overlay)

        with self.lock:
            self.classifier.load_templates()
            self.tracker.reset()
            self.differ.reset()
            self._last_fen_analyzed = None
            self.paused = False
            player_color = self.cfg.board.player_color

        self.publish(
            AnalysisSnapshot(
                status=f"Captured {len(saved)} templates! Live tracking aktif.",
                orientation=board_cfg.orientation,
                player_color=player_color,
                paused=False,
            )
        )
        self.force_reanalyze.set()

    def toggle_pause(self) -> None:
        with self.lock:
            self.paused = not self.paused
            paused = self.paused
            orient = self.cfg.board.orientation
            pcolor = self.cfg.board.player_color
        self.publish(
            AnalysisSnapshot(
                status="Paused" if paused else "Resumed — watching board",
                orientation=orient,
                player_color=pcolor,
                paused=paused,
            )
        )
        if not paused:
            self.force_reanalyze.set()

    def flip_player_color(self) -> None:
        """Switch your playing color (White <-> Black) and auto-sync board orientation."""
        with self.lock:
            new_color = (
                "black" if self.cfg.board.player_color == "white" else "white"
            )
            self.cfg.board.player_color = new_color
            self.cfg.board.orientation = new_color
            self.differ.reset()
            self._last_fen_analyzed = None
            paused = self.paused
            cur_turn = (
                "w"
                if (self.tracker.board is None or self.tracker.board.turn)
                else "b"
            )
        save_config(self.cfg, self.config_path)
        self.publish(
            AnalysisSnapshot(
                status=f"Mode: bermain sebagai {new_color.upper()} (papan otomatis dibalik)",
                turn=cur_turn,
                orientation=new_color,
                player_color=new_color,
                paused=paused,
            )
        )
        self.force_reanalyze.set()

    def flip_orientation(self) -> None:
        """Flip board view orientation (White <-> Black) immediately."""
        with self.lock:
            new_orient = (
                "black" if self.cfg.board.orientation == "white" else "white"
            )
            self.cfg.board.orientation = new_orient
            self.differ.reset()
            self._last_fen_analyzed = None
            paused = self.paused
            pcolor = self.cfg.board.player_color
            cur_turn = (
                "w"
                if (self.tracker.board is None or self.tracker.board.turn)
                else "b"
            )
        save_config(self.cfg, self.config_path)
        self.publish(
            AnalysisSnapshot(
                status=f"Orientasi papan diubah ke {new_orient.upper()} di bawah",
                turn=cur_turn,
                orientation=new_orient,
                player_color=pcolor,
                paused=paused,
            )
        )
        self.force_reanalyze.set()

    def flip_turn(self) -> None:
        with self.lock:
            new_fen = self.tracker.flip_turn()
            self._last_fen_analyzed = None
            orient = self.cfg.board.orientation
            pcolor = self.cfg.board.player_color
            paused = self.paused
        if new_fen:
            turn = new_fen.split()[1]
            self.publish(
                AnalysisSnapshot(
                    status=f"Giliran diubah ke {'WHITE' if turn == 'w' else 'BLACK'}",
                    fen=new_fen,
                    turn=turn,
                    orientation=orient,
                    player_color=pcolor,
                    paused=paused,
                )
            )
            self.force_reanalyze.set()

    def reset_game(self) -> None:
        with self.lock:
            self.tracker.reset()
            self.differ.reset()
            self._last_fen_analyzed = None
            orient = self.cfg.board.orientation
            pcolor = self.cfg.board.player_color
            paused = self.paused
        self.publish(
            AnalysisSnapshot(
                status="State permainan di-reset",
                orientation=orient,
                player_color=pcolor,
                paused=paused,
            )
        )
        self.force_reanalyze.set()

    def run_loop(self) -> None:
        try:
            engine = StockfishEngine(self.cfg.engine)
            engine.start()
        except EngineNotFoundError as exc:
            self.publish(
                AnalysisSnapshot(
                    status=str(exc),
                    orientation=self.cfg.board.orientation,
                    player_color=self.cfg.board.player_color,
                )
            )
            return

        poll_sec = max(0.05, self.cfg.capture.poll_interval_ms / 1000.0)
        warned_no_templates = False

        try:
            with ScreenCapturer(self.cfg.board) as capturer:
                while not self.stop_event.is_set():
                    with self.lock:
                        is_paused = self.paused
                        board_cfg = self.cfg.board
                        has_tpl = self.classifier.has_templates

                    capturer.board_cfg = board_cfg

                    if not has_tpl:
                        if not warned_no_templates:
                            self.publish(
                                AnalysisSnapshot(
                                    status="Belum ada template — klik '1. Calibrate Grid' lalu '2. Capture Templates' (di posisi awal).",
                                    orientation=board_cfg.orientation,
                                    player_color=board_cfg.player_color,
                                    paused=is_paused,
                                )
                            )
                            warned_no_templates = True
                        time.sleep(poll_sec)
                        continue

                    if warned_no_templates:
                        warned_no_templates = False

                    if is_paused:
                        time.sleep(poll_sec)
                        continue

                    t_start = time.perf_counter()
                    frame = capturer.capture_board()

                    forced = self.force_reanalyze.is_set()
                    if forced:
                        self.force_reanalyze.clear()
                        ready = True
                    else:
                        diff_res = self.differ.update(frame)
                        ready = diff_res.ready_to_analyze

                    if not ready:
                        time.sleep(poll_sec)
                        continue

                    # Run CV outside self.lock so GUI buttons (Flip View / Play as Color)
                    # never block waiting for image classification!
                    squares = slice_board(
                        frame,
                        board_cfg.orientation,
                        board_cfg.inner_margin_ratio,
                    )
                    grid, mean_conf = self.classifier.classify_board(squares)

                    with self.lock:
                        # Skip stale result if orientation/state changed mid-classification
                        if self.cfg.board.orientation != board_cfg.orientation:
                            continue
                        state = self.tracker.update_from_grid(grid)
                        pcolor = self.cfg.board.player_color

                    if not state.valid:
                        self.publish(
                            AnalysisSnapshot(
                                status=f"Board unclear: {state.message}",
                                orientation=board_cfg.orientation,
                                player_color=pcolor,
                                detected_grid=grid,
                                confidence=mean_conf,
                            )
                        )
                        time.sleep(poll_sec)
                        continue

                    if state.fen == self._last_fen_analyzed and not forced:
                        time.sleep(poll_sec)
                        continue

                    ev = engine.analyze(state.fen)
                    self._last_fen_analyzed = state.fen
                    total_ms = (time.perf_counter() - t_start) * 1000.0
                    turn = state.fen.split()[1]

                    self.publish(
                        AnalysisSnapshot(
                            status=state.message,
                            fen=state.fen,
                            turn=turn,
                            orientation=board_cfg.orientation,
                            player_color=pcolor,
                            evaluation=ev,
                            last_move=state.last_move_uci,
                            detected_grid=grid,
                            total_latency_ms=total_ms,
                            confidence=mean_conf,
                            paused=False,
                        )
                    )
                    time.sleep(poll_sec)
        finally:
            engine.close()


def cmd_run(
    cfg: AppConfig,
    config_path: Path = DEFAULT_CONFIG_PATH,
    mode_override: Optional[str] = None,
) -> int:
    mode = mode_override or cfg.ui.mode

    if mode == "terminal":
        ui = TerminalUI(show_pv=cfg.ui.show_pv)
        runner = AssistantRunner(cfg, ui.publish, config_path=config_path)
        print("Local Chess Vision & Analysis Assistant (Terminal Mode)")
        print("Press Ctrl+C to stop.")
        try:
            runner.run_loop()
        except KeyboardInterrupt:
            runner.stop_event.set()
            print("\nStopped.")
        return 0

    # HUD mode: Tkinter must run on the main thread
    runner_holder: dict[str, AssistantRunner] = {}

    hud = HudUI(
        config=cfg.ui,
        initial_orientation=cfg.board.orientation,
        initial_player_color=cfg.board.player_color,
        get_board_region=lambda: (
            runner_holder["runner"].cfg.board.x1,
            runner_holder["runner"].cfg.board.y1,
            runner_holder["runner"].cfg.board.x2,
            runner_holder["runner"].cfg.board.y2,
        ),
        on_calibrate=lambda root: runner_holder["runner"].calibrate_from_gui(root),
        on_extract_templates=lambda: runner_holder["runner"].extract_templates_from_gui(),
        on_flip_player_color=lambda: runner_holder["runner"].flip_player_color(),
        on_flip_orientation=lambda: runner_holder["runner"].flip_orientation(),
        on_flip_turn=lambda: runner_holder["runner"].flip_turn(),
        on_toggle_pause=lambda: runner_holder["runner"].toggle_pause(),
        on_reset_game=lambda: runner_holder["runner"].reset_game(),
        on_close=lambda: runner_holder["runner"].stop_event.set(),
    )
    runner = AssistantRunner(cfg, hud.publish, config_path=config_path)
    runner_holder["runner"] = runner

    worker = threading.Thread(target=runner.run_loop, daemon=True)
    worker.start()
    try:
        hud.run()
    finally:
        runner.stop_event.set()
        worker.join(timeout=2.0)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local Chess Vision & Analysis Assistant"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to settings.json",
    )
    parser.add_argument(
        "--wizard",
        action="store_true",
        help="Calibrate the 8x8 board first, then launch the Mirrored Board HUD immediately",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Open interactive drag-selection calibration for the 8x8 board",
    )
    parser.add_argument(
        "--coords",
        nargs=4,
        type=int,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Manually set board coordinates (x1 y1 x2 y2)",
    )
    parser.add_argument(
        "--orientation",
        choices=["white", "black"],
        help="Board orientation (white or black at the bottom)",
    )
    parser.add_argument(
        "--monitor",
        type=int,
        help="Monitor index for mss capture (default: 1)",
    )
    parser.add_argument(
        "--extract-templates",
        action="store_true",
        help="Capture starting position from calibrated board and save piece templates",
    )
    parser.add_argument(
        "--verify-grid",
        action="store_true",
        help="Capture board, run piece detection, and save debug_grid.png",
    )
    parser.add_argument(
        "--test-fen",
        type=str,
        metavar="FEN",
        help="Analyze a single FEN string with local Stockfish and exit",
    )
    parser.add_argument(
        "--mode",
        choices=["hud", "terminal"],
        help="Override UI output mode (hud or terminal)",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)

    if args.orientation:
        cfg.board.orientation = args.orientation
    if args.monitor is not None:
        cfg.board.monitor_index = args.monitor

    if args.test_fen:
        return cmd_test_fen(cfg, args.test_fen)
    if args.wizard:
        rc = cmd_calibrate(
            cfg,
            args.config,
            coords=args.coords,
            orientation=args.orientation,
            monitor_index=args.monitor,
        )
        if rc != 0:
            return rc
        return cmd_run(cfg, config_path=args.config, mode_override=args.mode)
    if args.calibrate or args.coords:
        return cmd_calibrate(
            cfg,
            args.config,
            coords=args.coords,
            orientation=args.orientation,
            monitor_index=args.monitor,
        )
    if args.extract_templates:
        return cmd_extract_templates(cfg)
    if args.verify_grid:
        return cmd_verify_grid(cfg)

    return cmd_run(cfg, config_path=args.config, mode_override=args.mode)


if __name__ == "__main__":
    raise SystemExit(main())

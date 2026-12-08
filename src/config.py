"""Configuration management for Local Chess Vision & Analysis Assistant."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.json"


@dataclass
class BoardConfig:
    x1: int = 100
    y1: int = 100
    x2: int = 740
    y2: int = 740
    orientation: Literal["white", "black"] = "white"
    player_color: Literal["white", "black"] = "white"
    monitor_index: int = 1
    inner_margin_ratio: float = 0.08

    @property
    def width(self) -> int:
        return max(1, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(1, self.y2 - self.y1)

    def to_mss_region(self) -> dict[str, int]:
        return {
            "left": int(self.x1),
            "top": int(self.y1),
            "width": int(self.width),
            "height": int(self.height),
        }


@dataclass
class CaptureConfig:
    poll_interval_ms: int = 150
    diff_threshold: float = 6.0
    stability_frames: int = 2


@dataclass
class VisionConfig:
    templates_dir: str = "assets/templates"
    template_size: int = 64
    match_threshold: float = 0.62
    use_edge_matching: bool = True
    empty_variance_threshold: float = 18.0

    def resolved_templates_dir(self, root: Path = PROJECT_ROOT) -> Path:
        p = Path(self.templates_dir)
        return p if p.is_absolute() else (root / p)


@dataclass
class EngineConfig:
    stockfish_path: str = ""
    movetime_ms: int = 400
    depth: Optional[int] = None
    threads: int = 2
    hash_mb: int = 128
    multipv: int = 1


@dataclass
class UIConfig:
    mode: Literal["hud", "terminal"] = "hud"
    always_on_top: bool = True
    alpha: float = 0.94
    show_pv: bool = True


@dataclass
class AppConfig:
    board: BoardConfig = field(default_factory=BoardConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    ui: UIConfig = field(default_factory=UIConfig)


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load application config from JSON, falling back to defaults for missing fields."""
    if not path.exists():
        return AppConfig()

    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    return AppConfig(
        board=BoardConfig(**raw.get("board", {})),
        capture=CaptureConfig(**raw.get("capture", {})),
        vision=VisionConfig(**raw.get("vision", {})),
        engine=EngineConfig(**raw.get("engine", {})),
        ui=UIConfig(**raw.get("ui", {})),
    )


def save_config(cfg: AppConfig, path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Persist application config to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)
        f.write("\n")


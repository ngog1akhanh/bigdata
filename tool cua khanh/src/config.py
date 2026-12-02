"""Shared configuration, directory paths, and meteorological domain constants."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib
import pandas as pd

DEFAULT_DATASET_SLUG = "lmt1616/bigdata-projectt6"
DEFAULT_DATASET_FOLDER = "GHCNh_SEA_2016_2025"

DEFAULT_NOTEBOOK_SLUGS: Dict[str, str] = {
    "b1": "lmt1616/bdataproject",
    "b3": "lmt1616/bdataprojectb3",
    "b4": "lmt1616/bdataprojectb4",
    "b5": "lmt1616/bdataprojectb5",
    "b6": "lmt1616/bdataprojectb6",
    "b7": "lmt1616/bdataprojectb7",
}

FIPS_TO_COUNTRY: Dict[str, str] = {
    "BM": "Myanmar",
    "BX": "Brunei",
    "CB": "Campuchia",
    "ID": "Indonesia",
    "LA": "Lào",
    "MY": "Malaysia",
    "RP": "Philippines",
    "SN": "Singapore",
    "TH": "Thái Lan",
    "TT": "Timor-Leste",
    "VM": "Việt Nam",
}

UTC_OFFSET: Dict[str, float] = {
    "Việt Nam": 7.0,
    "Thái Lan": 7.0,
    "Lào": 7.0,
    "Campuchia": 7.0,
    "Myanmar": 6.5,
    "Malaysia": 8.0,
    "Singapore": 8.0,
    "Brunei": 8.0,
    "Philippines": 8.0,
}

COUNTRY_EN: Dict[str, tuple[str, str]] = {
    "Việt Nam": ("Vietnam", "VN"),
    "Thái Lan": ("Thailand", "TH"),
    "Lào": ("Laos", "LA"),
    "Campuchia": ("Cambodia", "KH"),
    "Myanmar": ("Myanmar", "MM"),
    "Malaysia": ("Malaysia", "MY"),
    "Singapore": ("Singapore", "SG"),
    "Brunei": ("Brunei", "BN"),
    "Philippines": ("Philippines", "PH"),
    "Indonesia": ("Indonesia", "ID"),
}


@dataclass
class ProjectPaths:
    """Resolved workspace paths for data layers, models, and reports."""

    work_dir: Path
    raw_root: Path
    interim_dir: Path
    core_dir: Path
    qc_dir: Path
    processed_dir: Path
    dashboard_dir: Path
    features_dir: Path
    model_dir: Path
    reports_dir: Path
    eda_dir: Path
    quality_dir: Path
    ml_dir: Path
    fig_dir: Path
    kaggle_cache_dir: Path

    @classmethod
    def from_work_dir(cls, work_dir: Path | str | None = None) -> "ProjectPaths":
        root = Path(work_dir).resolve() if work_dir else Path(__file__).resolve().parent.parent
        interim = root / "data" / "interim"
        reports = root / "reports"
        paths = cls(
            work_dir=root,
            raw_root=root / "data" / "raw",
            interim_dir=interim,
            core_dir=interim / "ghcnh_core",
            qc_dir=interim / "ghcnh_qc",
            processed_dir=root / "data" / "processed",
            dashboard_dir=root / "data" / "dashboard",
            features_dir=root / "data" / "features",
            model_dir=root / "models",
            reports_dir=reports,
            eda_dir=reports / "eda",
            quality_dir=reports / "quality",
            ml_dir=reports / "ml",
            fig_dir=reports / "figures",
            kaggle_cache_dir=root / "data" / "kaggle_outputs",
        )
        paths.ensure_dirs()
        return paths

    def ensure_dirs(self) -> None:
        for directory in [
            self.raw_root,
            self.interim_dir,
            self.core_dir,
            self.qc_dir,
            self.processed_dir,
            self.dashboard_dir,
            self.features_dir,
            self.model_dir,
            self.reports_dir,
            self.eda_dir,
            self.quality_dir,
            self.ml_dir,
            self.fig_dir,
            self.kaggle_cache_dir,
        ]:
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def source_state_file(self) -> Path:
        return self.work_dir / "data" / ".source_state.json"

    def save_source_state(self, state: dict) -> None:
        self.source_state_file.parent.mkdir(parents=True, exist_ok=True)
        self.source_state_file.write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load_source_state(self) -> dict:
        if self.source_state_file.exists():
            try:
                return json.loads(self.source_state_file.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}


def configure_headless_matplotlib() -> None:
    """Use non-interactive Agg backend so figure exports never block execution."""
    if os.environ.get("MPLBACKEND") != "Agg":
        matplotlib.use("Agg", force=True)


def utc_offset_for_row(country: str, longitude: float) -> float:
    """Return UTC offset in hours for a station row (handles Indonesia 3 zones)."""
    if country == "Indonesia":
        if longitude < 114:
            return 7.0
        if longitude < 126:
            return 8.0
        return 9.0
    return UTC_OFFSET[country]


def add_utc_offset(stations: pd.DataFrame) -> pd.DataFrame:
    """Return copy of stations DataFrame with `utc_offset` column added."""
    out = stations.copy()
    out["utc_offset"] = [
        utc_offset_for_row(c, lon)
        for c, lon in zip(out["country"], out["LONGITUDE"])
    ]
    return out


def save_figure(fig, fig_dir: Path, name: str, dpi: int = 120) -> Path:
    """Save figure to PNG inside fig_dir and close it to free memory."""
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / f"{name}.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path

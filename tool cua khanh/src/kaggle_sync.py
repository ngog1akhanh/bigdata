"""Synchronize project inputs/outputs from Kaggle datasets, Kaggle notebooks, or local folders."""

from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

from .config import (
    DEFAULT_DATASET_FOLDER,
    DEFAULT_DATASET_SLUG,
    DEFAULT_NOTEBOOK_SLUGS,
    ProjectPaths,
)

LogFn = Callable[[str], None]


def _default_log(msg: str) -> None:
    print(msg, flush=True)


def apply_kaggle_credentials(
    username: Optional[str] = None,
    api_key: Optional[str] = None,
) -> None:
    """Apply Kaggle credentials to environment variables for the current process."""
    if username and username.strip():
        os.environ["KAGGLE_USERNAME"] = username.strip()
    if api_key and api_key.strip():
        os.environ["KAGGLE_KEY"] = api_key.strip()


def find_raw_dir(search_root: Path) -> Optional[Path]:
    """Locate the GHCNh_SEA_2016_2025 folder containing year subdirectories of .psv files."""
    if not search_root.exists():
        return None
    if search_root.name == DEFAULT_DATASET_FOLDER and next(search_root.rglob("GHCNh_*.psv"), None):
        return search_root
    found = sorted(p for p in search_root.rglob(DEFAULT_DATASET_FOLDER) if p.is_dir())
    if found:
        return found[0]
    first_psv = next(search_root.rglob("GHCNh_*.psv"), None)
    return first_psv.parent.parent if first_psv is not None else None


def resolve_local_raw_dir(
    paths: ProjectPaths,
    custom_raw_dir: Optional[Path | str] = None,
    log: LogFn = _default_log,
) -> Optional[Path]:
    """Find an already-available raw dataset folder or extract a local archive zip."""
    candidates: List[Path] = []
    if custom_raw_dir:
        candidates.append(Path(custom_raw_dir))

    state = paths.load_source_state()
    if state.get("raw_dir"):
        candidates.append(Path(state["raw_dir"]))

    candidates.extend(
        [
            paths.raw_root / DEFAULT_DATASET_FOLDER,
            paths.work_dir / "archive" / DEFAULT_DATASET_FOLDER,
            paths.raw_root,
        ]
    )

    for candidate in candidates:
        found = find_raw_dir(candidate)
        if found is not None:
            return found

    zip_candidates = [
        paths.work_dir / "archive.zip",
        paths.raw_root / "archive.zip",
        paths.raw_root / "bigdata-projectt6.zip",
    ]
    zip_path = next((p for p in zip_candidates if p.exists()), None)
    if zip_path is not None:
        log(f"Giải nén {zip_path.name} vào {paths.raw_root} ...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(paths.raw_root)
        found = find_raw_dir(paths.raw_root)
        if found is not None:
            return found
    return None


def sync_from_kaggle_dataset(
    paths: ProjectPaths,
    dataset_slug: str = DEFAULT_DATASET_SLUG,
    username: Optional[str] = None,
    api_key: Optional[str] = None,
    force_download: bool = False,
    log: LogFn = _default_log,
) -> Path:
    """Download or reuse Kaggle dataset (e.g. lmt1616/bigdata-projectt6) and return RAW_DIR."""
    apply_kaggle_credentials(username, api_key)
    dataset_slug = dataset_slug.strip().rstrip("/")
    if "kaggle.com/datasets/" in dataset_slug:
        dataset_slug = dataset_slug.split("kaggle.com/datasets/", 1)[1].strip("/")

    if not force_download:
        existing = resolve_local_raw_dir(paths, log=log)
        if existing is not None:
            log(f"Đã có dữ liệu gốc tại: {existing}")
            return existing

    log(f"Đang đồng bộ dataset Kaggle: {dataset_slug} ...")
    downloaded_root: Optional[Path] = None

    try:
        import kagglehub

        downloaded_path = kagglehub.dataset_download(dataset_slug, force_download=force_download)
        downloaded_root = Path(downloaded_path)
        log(f"kagglehub đã tải/trỏ tới cache: {downloaded_root}")
    except Exception as hub_err:
        log(f"kagglehub không tải được ({hub_err}). Thử Kaggle API CLI...")
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        target_dir = paths.raw_root / "kaggle_download"
        target_dir.mkdir(parents=True, exist_ok=True)
        api.dataset_download_files(dataset_slug, path=str(target_dir), unzip=True, quiet=False)
        downloaded_root = target_dir

    raw_dir = find_raw_dir(downloaded_root)
    if raw_dir is None:
        raise FileNotFoundError(
            f"Đã tải từ {dataset_slug} ({downloaded_root}) nhưng không tìm thấy thư mục {DEFAULT_DATASET_FOLDER} hoặc file GHCNh_*.psv."
        )

    state = paths.load_source_state()
    state["last_source"] = "dataset"
    state["dataset_slug"] = dataset_slug
    state["raw_dir"] = str(raw_dir)
    paths.save_source_state(state)
    log(f"Sẵn sàng dữ liệu gốc tại: {raw_dir}")
    return raw_dir


def _extract_notebook_slug(slug_or_url: str) -> str:
    s = slug_or_url.strip().rstrip("/")
    if "kaggle.com/code/" in s:
        s = s.split("kaggle.com/code/", 1)[1].strip("/")
    return s


def _place_downloaded_outputs(src_root: Path, paths: ProjectPaths, log: LogFn) -> int:
    """Place downloaded Kaggle notebook output files into standard workspace directories."""
    copied = 0
    for file_path in sorted(p for p in src_root.rglob("*") if p.is_file()):
        name = file_path.name
        parts_lower = [part.lower() for part in file_path.parts]

        dest: Optional[Path] = None
        if name.startswith("ghcnh_core_") and (name.endswith(".parquet") or name.endswith(".csv.gz")):
            dest = paths.core_dir / name
        elif name.startswith("ghcnh_qc_") and name.endswith(".parquet"):
            dest = paths.qc_dir / name
        elif name == "stations_qc.csv":
            dest = paths.interim_dir / name
        elif name == "stations.csv":
            if "processed" in parts_lower or "b4" in parts_lower:
                dest = paths.processed_dir / name
            else:
                dest = paths.interim_dir / name
        elif name in {"daily_station.parquet", "data_dictionary_daily.csv"}:
            dest = paths.processed_dir / name
        elif name.startswith("ls_") and name.endswith(".csv"):
            dest = paths.dashboard_dir / name
        elif name in {"ml_features.parquet", "feature_config.json", "clim_monthly_train.csv"}:
            dest = paths.features_dir / name
        elif name.endswith(".joblib") or name == "model_card.json":
            dest = paths.model_dir / name
        elif name in {"file_inventory.csv", "column_completeness.csv", "data_dictionary.csv", "01_data_overview.md"}:
            dest = paths.reports_dir / name
        elif name.startswith("eda_") and name.endswith(".csv"):
            dest = paths.eda_dir / name
        elif name in {"qc_flag_summary.csv", "station_year_full_days.csv", "station_year_rain_reports.csv"}:
            dest = paths.quality_dir / name
        elif name in {"validation_results.csv", "test_results.csv", "test_predictions.csv", "permutation_importance.csv"}:
            dest = paths.ml_dir / name
        elif name.endswith(".png"):
            dest = paths.fig_dir / name

        if dest is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file_path, dest)
            copied += 1

    # Ensure processed/stations.csv exists if stations_qc.csv was downloaded
    proc_stations = paths.processed_dir / "stations.csv"
    qc_stations = paths.interim_dir / "stations_qc.csv"
    if not proc_stations.exists() and qc_stations.exists():
        import pandas as pd

        cols = [
            "STATION", "Station_name", "country", "LATITUDE", "LONGITUDE", "ELEVATION",
            "utc_offset", "so_nam_T_tot", "so_nam_mua_tot", "dung_cho_ml", "dung_cho_dashboard", "dung_cho_mua",
        ]
        df_st = pd.read_csv(qc_stations)
        if all(c in df_st.columns for c in cols):
            df_st[cols].to_csv(proc_stations, index=False, encoding="utf-8-sig")
            log("Đã tạo data/processed/stations.csv từ stations_qc.csv.")

    return copied


def sync_from_kaggle_notebooks(
    paths: ProjectPaths,
    notebook_slugs: Optional[Iterable[str]] = None,
    username: Optional[str] = None,
    api_key: Optional[str] = None,
    log: LogFn = _default_log,
) -> Dict[str, int]:
    """Pull saved output files from one or more Kaggle notebooks into the local workspace."""
    apply_kaggle_credentials(username, api_key)
    slugs = [_extract_notebook_slug(s) for s in (notebook_slugs or DEFAULT_NOTEBOOK_SLUGS.values()) if s and s.strip()]
    if not slugs:
        raise ValueError("Danh sách Kaggle notebook slug đang trống.")

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    summary: Dict[str, int] = {}
    for slug in slugs:
        safe_name = slug.replace("/", "__")
        dl_dir = paths.kaggle_cache_dir / safe_name
        if dl_dir.exists():
            shutil.rmtree(dl_dir)
        dl_dir.mkdir(parents=True, exist_ok=True)
        log(f"Đang tải output từ Kaggle notebook: {slug} ...")
        api.kernels_output(slug, path=str(dl_dir), quiet=False)
        n_files = _place_downloaded_outputs(dl_dir, paths, log)
        summary[slug] = n_files
        log(f"  -> Đã đồng bộ {n_files} tệp từ {slug}")

    state = paths.load_source_state()
    state["last_source"] = "notebooks"
    state["notebook_slugs"] = slugs
    paths.save_source_state(state)
    return summary


def inspect_workspace_status(paths: ProjectPaths) -> dict:
    """Inspect which pipeline layers and artifacts currently exist on disk."""
    raw_dir = resolve_local_raw_dir(paths)
    core_files = sorted(paths.core_dir.glob("ghcnh_core_*.parquet"))
    qc_files = sorted(paths.qc_dir.glob("ghcnh_qc_*.parquet"))
    gold_file = paths.processed_dir / "daily_station.parquet"
    ls_files = sorted(paths.dashboard_dir.glob("ls_*.csv"))
    feat_file = paths.features_dir / "ml_features.parquet"
    model_file = paths.model_dir / "hgb_temp_next_day.joblib"
    fig_files = sorted(paths.fig_dir.glob("*.png"))
    html_report = paths.reports_dir / "bao_cao_truc_quan.html"
    ext_eval_ready = (
        (paths.ml_dir / "bootstrap_skill_ci.csv").exists()
        and (paths.ml_dir / "horizon_1_7_results.csv").exists()
        and (paths.ml_dir / "canh_bao_di_thuong.csv").exists()
    )

    return {
        "raw_available": raw_dir is not None,
        "raw_dir": str(raw_dir) if raw_dir else None,
        "core_count": len(core_files),
        "qc_count": len(qc_files),
        "gold_available": gold_file.exists(),
        "dashboard_csv_count": len(ls_files),
        "features_available": feat_file.exists(),
        "model_available": model_file.exists(),
        "extended_eval_available": ext_eval_ready,
        "figures_count": len(fig_files),
        "html_report_available": html_report.exists(),
    }

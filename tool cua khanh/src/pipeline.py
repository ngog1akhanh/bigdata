"""End-to-end orchestrator for Kaggle sync + Pipeline Steps 1..7 + HTML report."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Iterable, Optional

from .config import DEFAULT_DATASET_SLUG, DEFAULT_NOTEBOOK_SLUGS, ProjectPaths
from .kaggle_sync import (
    inspect_workspace_status,
    resolve_local_raw_dir,
    sync_from_kaggle_dataset,
    sync_from_kaggle_notebooks,
)
from .report_html import build_html_report
from .step1_ingest import run_step1
from .step2_eda import run_step2
from .step3_qc import run_step3
from .step4_clean_gold import run_step4
from .step5_dashboard_prep import run_step5
from .step6_features import run_step6
from .step7_train_eval import run_step7
from .step8_extended_eval import run_step8

LogFn = Callable[[str], None]
ProgressFn = Callable[[float, str], None]


def run_pipeline(
    work_dir: Path | str | None = None,
    source_mode: str = "dataset",
    dataset_slug: str = DEFAULT_DATASET_SLUG,
    notebook_slugs: Optional[Iterable[str]] = None,
    custom_raw_dir: Optional[str] = None,
    kaggle_username: Optional[str] = None,
    kaggle_key: Optional[str] = None,
    from_step: int = 1,
    to_step: int = 8,
    force: bool = False,
    log: LogFn = print,
    progress: Optional[ProgressFn] = None,
) -> dict:
    """Run synchronization and selected pipeline steps (1..7), then build visual HTML report."""
    paths = ProjectPaths.from_work_dir(work_dir)
    t0 = time.time()
    raw_dir: Optional[Path] = None

    def _prog(pct: float, msg: str) -> None:
        if progress is not None:
            progress(pct, msg)

    _prog(0.02, "Kiểm tra & đồng bộ nguồn dữ liệu...")
    if source_mode == "dataset":
        raw_dir = sync_from_kaggle_dataset(
            paths,
            dataset_slug=dataset_slug,
            username=kaggle_username,
            api_key=kaggle_key,
            force_download=False,
            log=log,
        )
    elif source_mode == "notebooks":
        slugs = list(notebook_slugs) if notebook_slugs else list(DEFAULT_NOTEBOOK_SLUGS.values())
        sync_from_kaggle_notebooks(
            paths,
            notebook_slugs=slugs,
            username=kaggle_username,
            api_key=kaggle_key,
            log=log,
        )
        raw_dir = resolve_local_raw_dir(paths, custom_raw_dir=custom_raw_dir, log=log)
    elif source_mode == "local":
        raw_dir = resolve_local_raw_dir(paths, custom_raw_dir=custom_raw_dir, log=log)
        if from_step == 1 and raw_dir is None:
            raise FileNotFoundError(
                "Chế độ local: không tìm thấy thư mục GHCNh_SEA_2016_2025 hoặc archive.zip trên máy."
            )
    elif source_mode == "none":
        raw_dir = resolve_local_raw_dir(paths, custom_raw_dir=custom_raw_dir, log=log)
    else:
        raise ValueError(f"source_mode không hợp lệ: {source_mode}")

    # Determine steps to run
    steps = list(range(from_step, to_step + 1))
    if source_mode == "notebooks" and 1 in steps and raw_dir is None:
        status = inspect_workspace_status(paths)
        if status["core_count"] > 0:
            log("Chế độ Kaggle Notebook Output: đã có ghcnh_core -> tự động bắt đầu từ Bước 2.")
            steps = [s for s in steps if s >= 2]
        elif status["gold_available"]:
            log("Chế độ Kaggle Notebook Output: đã có daily_station.parquet -> tự động bắt đầu từ Bước 5.")
            steps = [s for s in steps if s >= 5]
        elif status["features_available"]:
            log("Chế độ Kaggle Notebook Output: đã có ml_features.parquet -> tự động bắt đầu từ Bước 7.")
            steps = [s for s in steps if s >= 7]

    results = {}
    total_steps = max(len(steps), 1)
    for idx, step in enumerate(steps):
        pct = 0.08 + 0.85 * (idx / total_steps)
        _prog(pct, f"Đang chạy Bước {step}/8 ...")
        if step == 1:
            if raw_dir is None:
                raise FileNotFoundError("Không có RAW_DIR để chạy Bước 1.")
            results["step1"] = run_step1(paths, raw_dir=raw_dir, force=force, log=log)
        elif step == 2:
            results["step2"] = run_step2(paths, log=log)
        elif step == 3:
            results["step3"] = run_step3(paths, force=force, log=log)
        elif step == 4:
            results["step4"] = run_step4(paths, log=log)
        elif step == 5:
            results["step5"] = run_step5(paths, log=log)
        elif step == 6:
            results["step6"] = run_step6(paths, log=log)
        elif step == 7:
            results["step7"] = run_step7(paths, log=log)
        elif step == 8:
            results["step8"] = run_step8(paths, log=log)

    _prog(0.95, "Xuất báo cáo trực quan HTML...")
    report_path = build_html_report(paths, log=log)
    results["html_report"] = str(report_path)
    results["elapsed_sec"] = round(time.time() - t0, 1)
    _prog(1.0, f"Hoàn tất toàn bộ trong {results['elapsed_sec']} giây!")
    return results

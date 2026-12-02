"""CLI entrypoint to sync Kaggle data and run the 7-step GHCNh pipeline."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

from src.config import DEFAULT_DATASET_SLUG, DEFAULT_NOTEBOOK_SLUGS
from src.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GHCNh Southeast Asia Weather Pipeline (Local Visual Studio Tool)"
    )
    parser.add_argument(
        "--source",
        choices=["dataset", "notebooks", "local", "none"],
        default="dataset",
        help="Nguồn dữ liệu: dataset (lmt1616/bigdata-projectt6), notebooks (output B1..B7), local, hoặc none",
    )
    parser.add_argument(
        "--dataset-slug",
        default=DEFAULT_DATASET_SLUG,
        help=f"Kaggle dataset slug hoặc URL (mặc định: {DEFAULT_DATASET_SLUG})",
    )
    parser.add_argument(
        "--notebook-slugs",
        nargs="*",
        default=list(DEFAULT_NOTEBOOK_SLUGS.values()),
        help="Danh sách Kaggle notebook slugs khi dùng --source notebooks",
    )
    parser.add_argument(
        "--raw-dir",
        default=None,
        help="Đường dẫn thư mục GHCNh_SEA_2016_2025 trên máy (nếu dùng --source local)",
    )
    parser.add_argument("--from-step", type=int, default=1, choices=range(1, 9))
    parser.add_argument("--to-step", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--force", action="store_true", help="Bỏ qua checkpoint và chạy lại từ đầu")
    parser.add_argument("--open-report", action="store_true", help="Mở báo cáo HTML sau khi chạy xong")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.from_step > args.to_step:
        raise ValueError("--from-step phải nhỏ hơn hoặc bằng --to-step")

    work_dir = Path(__file__).resolve().parent
    res = run_pipeline(
        work_dir=work_dir,
        source_mode=args.source,
        dataset_slug=args.dataset_slug,
        notebook_slugs=args.notebook_slugs,
        custom_raw_dir=args.raw_dir,
        from_step=args.from_step,
        to_step=args.to_step,
        force=args.force,
    )
    print("\n=== KẾT QUẢ PIPELINE ===")
    for k, v in res.items():
        print(f"  {k}: {v}")

    if args.open_report and res.get("html_report"):
        webbrowser.open(Path(res["html_report"]).as_uri())


if __name__ == "__main__":
    main()

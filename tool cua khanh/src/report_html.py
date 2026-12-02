"""Generate an offline HTML visual report combining key output tables and all PNG figures."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Tuple

import pandas as pd

from .config import ProjectPaths

LogFn = Callable[[str], None]

STEP_GROUPS: List[Tuple[str, str]] = [
    ("01_", "Bước 1 — Thu nạp & Tổng quan dữ liệu"),
    ("02_", "Bước 2 — Khám phá dữ liệu (EDA)"),
    ("03_", "Bước 3 — Kiểm tra chất lượng (Data Quality)"),
    ("04_", "Bước 4 — Dữ liệu Gold theo ngày"),
    ("05_", "Bước 5 — Tổng hợp Dashboard"),
    ("06_", "Bước 6 — Kỹ thuật đặc trưng (Feature Engineering)"),
    ("07_", "Bước 7 — Huấn luyện & Đánh giá mô hình"),
    ("09_", "Bước 8 (B9) — Đánh giá mở rộng & Cảnh báo dị thường"),
]


def _csv_to_html_section(csv_path: Path, title: str, max_rows: int = 20) -> str:
    if not csv_path.exists():
        return ""
    try:
        df = pd.read_csv(csv_path).head(max_rows)
    except Exception:
        return ""
    table_html = df.to_html(index=False, border=0, classes="data-table")
    return f"<section class='card'><h3>{html.escape(title)}</h3><div class='table-wrap'>{table_html}</div></section>"


def build_html_report(paths: ProjectPaths, log: LogFn = print) -> Path:
    """Create reports/bao_cao_truc_quan.html referencing all generated PNGs and tables."""
    figures = sorted(paths.fig_dir.glob("*.png"))
    tables_html = "".join(
        [
            _csv_to_html_section(paths.ml_dir / "test_results.csv", "Kết quả mô hình dự báo (Test 2024–2025)"),
            _csv_to_html_section(paths.ml_dir / "bootstrap_skill_ci.csv", "Kiểm định Block Bootstrap (5.000 lần lặp)"),
            _csv_to_html_section(paths.ml_dir / "horizon_1_7_results.csv", "Thử nghiệm tầm dự báo 1–7 ngày (Test 2024–2025)"),
            _csv_to_html_section(paths.ml_dir / "error_by_country.csv", "Sai số dự báo HGB theo quốc gia"),
            _csv_to_html_section(paths.ml_dir / "canh_bao_di_thuong.csv", "Top cảnh báo dị thường nhiệt độ (|ΔT| ≥ 2°C)", max_rows=20),
            _csv_to_html_section(paths.quality_dir / "qc_flag_summary.csv", "Tổng hợp 8 cờ kiểm tra chất lượng (QC)"),
            _csv_to_html_section(paths.eda_dir / "eda_country_summary.csv", "Tổng hợp khí hậu theo quốc gia (EDA)"),
            _csv_to_html_section(paths.eda_dir / "eda_annual_trend.csv", "Xu hướng nhiệt độ 10 năm theo quốc gia"),
            _csv_to_html_section(paths.ml_dir / "permutation_importance.csv", "Độ quan trọng đặc trưng (HGB)", max_rows=15),
        ]
    )

    gallery_sections = []
    used = set()
    for prefix, heading in STEP_GROUPS:
        group_imgs = [p for p in figures if p.name.startswith(prefix)]
        if not group_imgs:
            continue
        used.update(group_imgs)
        cards = "".join(
            f"<div class='fig-card'><div class='fig-title'>{html.escape(p.stem)}</div>"
            f"<img src='figures/{html.escape(p.name)}' alt='{html.escape(p.name)}' loading='lazy'></div>"
            for p in group_imgs
        )
        gallery_sections.append(f"<section><h2>{html.escape(heading)}</h2><div class='fig-grid'>{cards}</div></section>")

    other_imgs = [p for p in figures if p not in used]
    if other_imgs:
        cards = "".join(
            f"<div class='fig-card'><div class='fig-title'>{html.escape(p.stem)}</div>"
            f"<img src='figures/{html.escape(p.name)}' alt='{html.escape(p.name)}' loading='lazy'></div>"
            for p in other_imgs
        )
        gallery_sections.append(f"<section><h2>Biểu đồ khác</h2><div class='fig-grid'>{cards}</div></section>")

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <title>Báo cáo Trực quan — Khí tượng Đông Nam Á (GHCNh 2016–2025)</title>
  <style>
    body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; background: #f4f6f9; color: #1f2937; }}
    header {{ background: linear-gradient(135deg, #0f172a, #1d4ed8); color: #fff; padding: 24px 32px; }}
    header h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
    header p {{ margin: 0; opacity: 0.9; font-size: 14px; }}
    main {{ max-width: 1360px; margin: 24px auto; padding: 0 20px 40px; }}
    h2 {{ border-left: 4px solid #2563eb; padding-left: 10px; margin-top: 32px; color: #0f172a; }}
    .card {{ background: #fff; border-radius: 10px; padding: 16px 20px; margin-bottom: 18px; box-shadow: 0 2px 6px rgba(0,0,0,0.06); }}
    .table-wrap {{ overflow-x: auto; }}
    .data-table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
    .data-table th, .data-table td {{ border-bottom: 1px solid #e5e7eb; padding: 7px 10px; text-align: left; }}
    .data-table th {{ background: #f8fafc; font-weight: 600; }}
    .fig-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 18px; }}
    .fig-card {{ background: #fff; border-radius: 10px; padding: 14px; box-shadow: 0 2px 6px rgba(0,0,0,0.06); }}
    .fig-title {{ font-weight: 600; margin-bottom: 8px; color: #334155; font-size: 14px; }}
    .fig-card img {{ width: 100%; height: auto; border-radius: 6px; }}
  </style>
</head>
<body>
  <header>
    <h1>Báo cáo Trực quan — Khí tượng Đông Nam Á (GHCNh 2016–2025)</h1>
    <p>Sinh tự động lúc {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Tổng số biểu đồ: {len(figures)}</p>
  </header>
  <main>
    {tables_html}
    {''.join(gallery_sections) if gallery_sections else '<p>Chưa có biểu đồ nào được xuất trong reports/figures/.</p>'}
  </main>
</body>
</html>
"""
    out_path = paths.reports_dir / "bao_cao_truc_quan.html"
    out_path.write_text(html_doc, encoding="utf-8")
    log(f"[Báo cáo HTML] Đã xuất {out_path} ({len(figures)} biểu đồ)")
    return out_path

"""Helper launcher so pressing F5 in Visual Studio starts the Streamlit Dashboard."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _ensure_streamlit_credentials() -> None:
    """Skip Streamlit's first-run interactive Email prompt by creating an empty credentials.toml if absent."""
    cred_path = Path.home() / ".streamlit" / "credentials.toml"
    if not cred_path.exists():
        cred_path.parent.mkdir(parents=True, exist_ok=True)
        cred_path.write_text('[general]\nemail = ""\n', encoding="utf-8")


def main() -> None:
    _ensure_streamlit_credentials()
    app_path = Path(__file__).resolve().parent / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    print("Đang khởi động Dashboard tại trình duyệt:", " ".join(cmd))
    subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()

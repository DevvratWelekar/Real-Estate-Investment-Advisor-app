"""Compatibility entry point for platforms that expect app.py."""

from pathlib import Path


entrypoint = Path(__file__).resolve().parent / "streamlit_app.py"
exec(
    compile(
        entrypoint.read_text(encoding="utf-8"),
        str(entrypoint),
        "exec",
    )
)

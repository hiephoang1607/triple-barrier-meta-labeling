"""Mọi trang của dashboard phải mở được từ kết quả đã lưu, và không đụng tới giai đoạn khóa."""

from __future__ import annotations

from pathlib import Path
import sys
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.mark.parametrize("page", range(5))
def test_page_opens_without_error(page):
    app = AppTest.from_file(str(APP), default_timeout=180).run()
    menu = app.sidebar.radio[0]
    app = menu.set_value(menu.options[page]).run()
    assert not app.exception
    assert not app.error
    assert app.title[0].value.split("Trang ")[1].startswith(str(page + 1))
    assert len(app.metric) > 0

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
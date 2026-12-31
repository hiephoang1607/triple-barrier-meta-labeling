"""Mọi file bước được nhắc tới trong code, cấu hình và README phải tồn tại, và mỗi số bước chỉ có một file."""

from __future__ import annotations

import re
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def test_step_numbers_are_unique_and_complete():
    numbers = sorted(int(f.name[4:6]) for f in (ROOT / "steps").glob("step*.py"))
    assert numbers == list(range(1, len(numbers) + 1))


def test_referenced_step_files_exist():
    names = {f.name for f in (ROOT / "steps").glob("*.py")}
    files = [*ROOT.glob("src/*.py"), *ROOT.glob("steps/*.py"), *ROOT.glob("*.md"), ROOT / "configs/config.yaml", ROOT / "figures/README.md"]
    missing = {(f.name, n) for f in files for n in re.findall(r"step\d{2}_[a-z0-9_]+\.py", f.read_text(encoding="utf-8")) if n not in names}
    assert not missing

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
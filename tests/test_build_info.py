import zipfile
from pathlib import Path

import sarflood


def test_wheel_hash_matches_installed_source(tmp_path):
    pkg = Path(sarflood.__file__).parent
    whl = tmp_path / "sarflood-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(whl, "w") as z:
        for f in pkg.glob("*.py"):
            z.write(f, f"sarflood/{f.name}")
        z.writestr("sarflood-0.1.0.dist-info/METADATA", "x")   # ignored
    assert sarflood.wheel_source_hash(whl) == sarflood.source_hash()


def test_wheel_hash_changes_with_source(tmp_path):
    whl = tmp_path / "w.whl"
    with zipfile.ZipFile(whl, "w") as z:
        z.writestr("sarflood/__init__.py", "a = 1\n")
    other = tmp_path / "o.whl"
    with zipfile.ZipFile(other, "w") as z:
        z.writestr("sarflood/__init__.py", "a = 2\n")
    assert sarflood.wheel_source_hash(whl) != sarflood.wheel_source_hash(other)

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from findpaper import __version__
from findpaper.cli import app

runner = CliRunner()


@pytest.fixture()
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path


def test_cli_version(isolated_env: Path) -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert f"findpaper {__version__}" in result.stdout


def test_cli_folders_empty(isolated_env: Path) -> None:
    result = runner.invoke(app, ["folders"])
    assert result.exit_code == 0
    assert "Chưa có thư mục nào được đăng ký" in result.stdout


def test_cli_add_multiple_and_duplicate(isolated_env: Path) -> None:
    d1 = isolated_env / "papers1"
    d2 = isolated_env / "papers2"
    d1.mkdir()
    d2.mkdir()
    (d1 / "a.pdf").write_bytes(b"%PDF")

    res = runner.invoke(app, ["add", str(d1), str(d2)])
    assert res.exit_code == 0
    out = " ".join(res.stdout.split())
    assert "phát hiện 1 file PDF" in out
    assert "phát hiện 0 file PDF" in out
    assert "findpaper sync" in out

    dup = runner.invoke(app, ["add", str(d1)])
    assert dup.exit_code == 0
    assert "Thư mục đã được đăng ký" in dup.stdout


def test_cli_add_nested_and_missing_fail(isolated_env: Path) -> None:
    parent = isolated_env / "papers"
    child = parent / "sub"
    child.mkdir(parents=True)

    assert runner.invoke(app, ["add", str(parent)]).exit_code == 0

    nested = runner.invoke(app, ["add", str(child)])
    assert nested.exit_code == 1
    assert "đã nằm trong thư mục gốc" in " ".join(nested.output.split())

    missing = runner.invoke(app, ["add", str(isolated_env / "nope")])
    assert missing.exit_code == 1
    assert "không tồn tại" in " ".join(missing.output.split())


def test_cli_add_parent_auto_absorbs_children(isolated_env: Path) -> None:
    parent = isolated_env / "papers"
    child = parent / "2026"
    child.mkdir(parents=True)

    assert runner.invoke(app, ["add", str(child)]).exit_code == 0

    res = runner.invoke(app, ["add", str(parent)])
    assert res.exit_code == 0
    assert "Đã tự động gộp thư mục con" in res.stdout
    assert str(child.resolve()) in res.stdout


def test_cli_folders_and_status_and_remove(isolated_env: Path) -> None:
    d1 = isolated_env / "papers1"
    d2 = isolated_env / "papers2"
    d1.mkdir()
    d2.mkdir()
    pdf = d1 / "paper.pdf"
    pdf.write_bytes(b"%PDF")

    assert runner.invoke(app, ["add", str(d1), str(d2)]).exit_code == 0
    d2.rmdir()

    folders_res = runner.invoke(app, ["folders"])
    assert folders_res.exit_code == 0
    assert "OK" in folders_res.stdout
    assert "Không tồn tại" in folders_res.stdout

    status_res = runner.invoke(app, ["status"])
    assert status_res.exit_code == 0
    assert "Trạng thái chỉ mục FindPaper" in status_res.stdout
    assert "1 không tồn tại trên đĩa" in status_res.stdout
    assert "none" in status_res.stdout

    rm_id = runner.invoke(app, ["remove", "1"])
    assert rm_id.exit_code == 0
    assert "không bị xóa" in rm_id.stdout
    assert pdf.exists()

    rm_path = runner.invoke(app, ["remove", str(d2)])
    assert rm_path.exit_code == 0

    rm_missing = runner.invoke(app, ["remove", "999"])
    assert rm_missing.exit_code == 1
    assert "Không tìm thấy thư mục" in rm_missing.output


def test_cli_broken_config_exits_with_error(isolated_env: Path) -> None:
    cfg_dir = isolated_env / "cfg" / "findpaper"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.toml").write_text("[indexing\nbroken", encoding="utf-8")

    res = runner.invoke(app, ["status"])
    assert res.exit_code == 1
    assert "Lỗi cú pháp TOML" in res.output

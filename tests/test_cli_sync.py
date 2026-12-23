from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from typer.testing import CliRunner

from findpaper.cli import app
from findpaper.config import AppPaths
from findpaper.sync import acquire_sync_lock

runner = CliRunner()


def _write_valid_pdf(path: Path, text: str) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), text)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture()
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path


def test_cli_sync_no_folders(isolated_env: Path) -> None:
    res = runner.invoke(app, ["sync"])
    assert res.exit_code == 0
    assert "Chưa có thư mục nào được đăng ký" in res.stdout
    assert "findpaper add" in res.stdout


def test_cli_sync_full_lifecycle(isolated_env: Path) -> None:
    papers = isolated_env / "papers"
    papers.mkdir()
    p1 = _write_valid_pdf(
        papers / "a.pdf",
        "Paper A Title\nAbstract: First paper with enough meaningful text for extraction.",
    )
    p2 = _write_valid_pdf(
        papers / "b.pdf",
        "Paper B Title\nAbstract: Second paper with enough meaningful text for extraction.",
    )

    assert runner.invoke(app, ["add", str(papers)]).exit_code == 0

    first = runner.invoke(app, ["sync", "--no-index"])
    assert first.exit_code == 0
    assert "Kết quả đồng bộ FindPaper" in first.stdout
    assert "Đã trích xuất" in first.stdout

    status_res = runner.invoke(app, ["status"])
    assert status_res.exit_code == 0
    assert "Indexed: 2" in status_res.stdout
    assert "Chưa sync" not in status_res.stdout

    second = runner.invoke(app, ["sync", "--no-index"])
    assert second.exit_code == 0
    assert "Không đổi" in second.stdout

    # Rename p1, modify p2, add p3
    p1_renamed = papers / "a_renamed.pdf"
    p1.rename(p1_renamed)
    _write_valid_pdf(
        p2,
        "Paper B Updated\nAbstract: Modified paper with enough meaningful text for extraction.",
    )
    p3 = _write_valid_pdf(
        papers / "c.pdf",
        "Paper C Title\nAbstract: Third paper with enough meaningful text for extraction.",
    )

    third = runner.invoke(app, ["sync", "--no-index"])
    assert third.exit_code == 0

    status_third = runner.invoke(app, ["status"])
    assert status_third.exit_code == 0
    assert "Indexed: 3" in status_third.stdout

    # Delete p3
    p3.unlink()
    fourth = runner.invoke(app, ["sync", "--no-index"])
    assert fourth.exit_code == 0
    assert "Đã xóa" in fourth.stdout


def test_cli_sync_no_extract_leaves_documents_pending(isolated_env: Path) -> None:
    papers = isolated_env / "papers"
    papers.mkdir()
    _write_valid_pdf(
        papers / "a.pdf",
        "Pending Paper\nAbstract: Enough meaningful text for extraction when enabled.",
    )

    assert runner.invoke(app, ["add", str(papers)]).exit_code == 0

    res = runner.invoke(app, ["sync", "--no-extract"])
    assert res.exit_code == 0
    assert "1 tài liệu ở trạng thái pending" in res.stdout

    status_res = runner.invoke(app, ["status"])
    assert status_res.exit_code == 0
    assert "Pending: 1" in status_res.stdout


def test_cli_sync_specific_folder_by_id_and_path(isolated_env: Path) -> None:
    d1 = isolated_env / "papers1"
    d2 = isolated_env / "papers2"
    d1.mkdir()
    d2.mkdir()
    _write_valid_pdf(
        d1 / "one.pdf",
        "Folder One Paper\nAbstract: Enough meaningful text for folder one extraction.",
    )
    _write_valid_pdf(
        d2 / "two.pdf",
        "Folder Two Paper\nAbstract: Enough meaningful text for folder two extraction.",
    )

    assert runner.invoke(app, ["add", str(d1), str(d2)]).exit_code == 0

    res_id = runner.invoke(app, ["sync", "--folder", "1", "--no-extract"])
    assert res_id.exit_code == 0
    assert "1 tài liệu ở trạng thái pending" in res_id.stdout

    res_path = runner.invoke(app, ["sync", "--folder", str(d2), "--no-extract"])
    assert res_path.exit_code == 0
    assert "1 tài liệu ở trạng thái pending" in res_path.stdout

    res_missing = runner.invoke(app, ["sync", "--folder", "999"])
    assert res_missing.exit_code == 1
    assert "Không tìm thấy thư mục" in res_missing.output


def test_cli_sync_skips_oversized_file(isolated_env: Path) -> None:
    cfg_dir = isolated_env / "cfg" / "findpaper"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.toml").write_text("[indexing]\nmax_file_size_mb = 1\n", encoding="utf-8")

    papers = isolated_env / "papers"
    papers.mkdir()
    (papers / "big.pdf").write_bytes(b"x" * (1024 * 1024 + 10))

    assert runner.invoke(app, ["add", str(papers)]).exit_code == 0

    res = runner.invoke(app, ["sync"])
    assert res.exit_code == 0
    assert "Bỏ qua" in res.stdout

    status_res = runner.invoke(app, ["status"])
    assert status_res.exit_code == 0
    assert "Skipped: 1" in status_res.stdout


def test_cli_sync_warns_missing_folder(isolated_env: Path) -> None:
    papers = isolated_env / "papers"
    papers.mkdir()
    assert runner.invoke(app, ["add", str(papers)]).exit_code == 0
    papers.rmdir()

    res = runner.invoke(app, ["sync"])
    assert res.exit_code == 0
    assert "không tồn tại trên đĩa" in res.output


def test_cli_sync_fails_when_locked(isolated_env: Path) -> None:
    papers = isolated_env / "papers"
    papers.mkdir()
    assert runner.invoke(app, ["add", str(papers)]).exit_code == 0

    lock_path = AppPaths.from_env().sync_lock_path
    with acquire_sync_lock(lock_path):
        res = runner.invoke(app, ["sync"])

    assert res.exit_code == 1
    assert "Đang có tiến trình sync khác chạy" in res.output


def test_cli_sync_broken_config_exits_with_error(isolated_env: Path) -> None:
    cfg_dir = isolated_env / "cfg" / "findpaper"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.toml").write_text("[indexing\nbroken", encoding="utf-8")

    res = runner.invoke(app, ["sync"])
    assert res.exit_code == 1
    assert "Lỗi cú pháp TOML" in res.output
